// test_kv_int8.cu: unit checks for the int8 KV cache path of q4e_kern.cuh.
//
// Plain nvcc/pytest-free executable; host checks run anywhere, the device checks use the current CUDA device (skip with
// Q4E_TEST_NO_GPU=1 or if no device is available). Build from the repo root with your CUDA 12.x toolkit and host
// compiler; use -arch=sm_60 (P100) or -arch=sm_61 (Titan Xp, GTX 1080 Ti):
//
//   CUDA=/path/to/cuda CXX=g++-13
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_kv_int8.cu -o /tmp/test_kv_int8
//   /tmp/test_kv_int8
//
// Covers: kv_q8_scale (zero, near-zero f16-subnormal floor, normal, rounding), kv_q8_store (clamps to [-127, 127], zero and
// tiny blocks, per-block scales, exactly 8 blocks a row, K and V and host rows kh/vh, null host rows, row boundaries),
// kv_ld4p<true> == kv_ld4p<false>, kv_up / kv_ld4 / kv_ld1 exact dequant, contiguous copies of a non-multiple-of-4 number of
// positions, host kv_int8() reading Q4E_KV_INT8 live, kv_int8_set_device() / c_kv8, and the f16 KV fallback path.
#include <cstdio>
#include "../src/q4e_kern.cuh"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../src/q4e_win.cuh"

using namespace q4e;

static int g_fails = 0;
#define CHECK(c)                                                                 \
    do {                                                                         \
        if (!(c)) {                                                              \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);             \
            ++g_fails;                                                           \
        }                                                                        \
    } while (0)
#define CUCHECK(c)                                                                       \
    do {                                                                                 \
        const cudaError_t e_ = (c);                                                      \
        if (e_ != cudaSuccess) {                                                         \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #c, cudaGetErrorString(e_)); \
            ++g_fails;                                                                   \
        }                                                                                \
    } while (0)

// ------------------------------------------------------------------ device helpers
__global__ void t_store_rows(uint8_t* K, uint8_t* V, uint8_t* Kh, uint8_t* Vh, const float* kf, const float* vf, int rows) {
    const int i = threadIdx.x;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const size_t off = (size_t) r * kv_row_bytes();
    kv_q8_store(K + off, V + off, Kh ? Kh + off : nullptr, Vh ? Vh + off : nullptr, i, kf[r * 256 + i], vf[r * 256 + i]);
}

// the same store with other valid block shapes: blockDim 32 / 64 / 128, i = blockIdx.y * blockDim.x + threadIdx.x
__global__ void t_store_rows_bw(uint8_t* K, uint8_t* V, const float* kf, const float* vf, int rows) {
    const int r = blockIdx.x;
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows || i >= 256) return;
    const size_t off = (size_t) r * kv_row_bytes();
    kv_q8_store(K + off, V + off, nullptr, nullptr, i, kf[r * 256 + i], vf[r * 256 + i]);
}

// loads through kv_ld4p<G>, kv_up, kv_ld4 and kv_ld1; cache-mismatch count for <true> vs <false>
__global__ void t_loads(const uint8_t* rows, int nrows, float* out4, float* out1, int* mismatches) {
    const int r = blockIdx.x, lane = threadIdx.x;   // 64 threads: one 4-value group each (256 / 4)
    if (r >= nrows) return;
    const uint8_t* row = rows + (size_t) r * kv_row_bytes();
    const int i4 = lane;
    const uint2 p0 = kv_ld4p<false>(row, i4), p1 = kv_ld4p<true>(row, i4);
    if (p0.x != p1.x || p0.y != p1.y) atomicAdd(mismatches, 1);
    const float4 a = kv_up(p0), b = kv_up(p1), c = kv_ld4(row, i4);
    if (a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) atomicAdd(mismatches, 1);
    if (a.x != c.x || a.y != c.y || a.z != c.z || a.w != c.w) atomicAdd(mismatches, 1);
    float* o = out4 + ((size_t) r * 64 + lane) * 4;
    o[0] = a.x, o[1] = a.y, o[2] = a.z, o[3] = a.w;
    for (int j = 0; j < 4; ++j) out1[(size_t) r * 256 + 4 * i4 + j] = kv_ld1(row, 4 * i4 + j);
}

// same contiguous row copies the placement code uses (npos * kv_row_bytes_h bytes, npos not necessarily a multiple of 4)
__global__ void t_probe(int* out) {
    out[0] = c_kv8;
    out[1] = (int) kv_row_bytes();
    out[2] = kv_row_u4();
}

// ------------------------------------------------------------------ host reference
static uint16_t ref_scale_bits(float amax) {
    if (!(amax > 0.f)) return 0;
    const __half h = __float2half_rn(amax * (1.f / 127.f));
    uint16_t u;
    std::memcpy(&u, &h, 2);
    if (u == 0) u = 1;
    return u;
}
static float half_from_bits(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}
static int ref_quant(float x, float s) {
    if (!(s > 0.f)) return 0;
    long q = std::lrintf(x / s);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return (int) q;
}
static uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// ------------------------------------------------------------------ host tests
static void test_scale_host() {
    uint16_t bits = 0xAAAA;
    // zero and non-positive/non-finite amax: scale 0, bits 0
    CHECK(kv_q8_scale(0.f, bits) == 0.f && bits == 0);
    CHECK(kv_q8_scale(-0.f, bits) == 0.f && bits == 0);
    CHECK(kv_q8_scale(-1.f, bits) == 0.f && bits == 0);
    bits = 0xAAAA;
    CHECK(kv_q8_scale(NAN, bits) == 0.f && bits == 0);
    // near-zero amax: the old scale rounded to half zero (amax < 127 * 2^-25 ~ 3.785e-6); now floored at bits 0x0001
    const float tiny[] = {1e-8f, 1e-7f, 1e-6f, 2e-6f, 3.0e-6f, 3.7e-6f};
    for (float a : tiny) {
        const float s = kv_q8_scale(a, bits);
        CHECK(bits == 1);
        CHECK(s == half_from_bits(1));   // 2^-24
        CHECK(s > 0.f && std::isfinite(s));
    }
    // normal range: same rounded f16 as amax * (1/127), returned exactly as f32
    const float vals[] = {1e-3f, 1.f, 2.f, 127.f, 1000.f, 65504.f};
    for (float a : vals) {
        const float s = kv_q8_scale(a, bits);
        CHECK(bits == ref_scale_bits(a));
        CHECK(bits != 0);
        CHECK(s == half_from_bits(bits));
        CHECK(s > 0.f);
        // amax / 127 rounded to half is within f16 relative resolution of the true scale
        CHECK(std::fabs(s * 127.f - a) <= a * 1e-3f + 1e-7f);
    }
    // 127.0 * (1/127) in f32 rounds to 1.0 -> half 0x3C00
    CHECK(kv_q8_scale(127.f, bits) == 1.f && bits == 0x3C00);
}

static void test_host_layout_env() {
    const char* orig = std::getenv("Q4E_KV_INT8");
    const bool had = orig != nullptr;
    std::string saved = had ? orig : "";
    // the host helpers read the environment live (no stale function-local static)
    setenv("Q4E_KV_INT8", "1", 1);
    CHECK(kv_int8());
    CHECK(kv_row_hs() == 136 && kv_row_bytes_h() == 272);
    setenv("Q4E_KV_INT8", "0", 1);
    CHECK(!kv_int8());
    CHECK(kv_row_hs() == 256 && kv_row_bytes_h() == 512);
    setenv("Q4E_KV_INT8", "7", 1);
    CHECK(kv_int8());
    unsetenv("Q4E_KV_INT8");
    CHECK(!kv_int8());
    CHECK(kv_row_hs() == 256 && kv_row_bytes_h() == 512);
    if (had)
        setenv("Q4E_KV_INT8", saved.c_str(), 1);
    else
        unsetenv("Q4E_KV_INT8");
}

// ------------------------------------------------------------------ device tests
template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    CUCHECK(cudaMalloc(&p, (n ? n : 1) * sizeof(T)));
    if (p) CUCHECK(cudaMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}

// kernel-level copy of the K/V tier (k_kv_ident + k_kv_copy on the device, int8 or f16 layout depending on c_kv8): the
// copy kernel moves blocks of 4 positions in 16-byte units (kv_row_u4) from host-tier rows to cache slots and updates bt
static void test_kv_device_copy() {
    const size_t rbytes = kv_row_bytes_h();
    const int nb = 6, cb = 4;
    const int nrows_tier = nb * 4, nrows_card = cb * 4;
    std::vector<uint8_t> hhK((size_t) nrows_tier * rbytes), hhV((size_t) nrows_tier * rbytes);
    for (int p = 0; p < nrows_tier; ++p)
        for (size_t j = 0; j < rbytes; ++j) {
            hhK[(size_t) p * rbytes + j] = (uint8_t) ((p * 131 + j * 7 + 3) & 0xFF);
            hhV[(size_t) p * rbytes + j] = (uint8_t) ((p * 197 + j * 11 + 5) & 0xFF);
        }
    uint8_t* dhK = dalloc<uint8_t>((size_t) nrows_tier * rbytes);
    uint8_t* dhV = dalloc<uint8_t>((size_t) nrows_tier * rbytes);
    uint8_t* dcK = dalloc<uint8_t>((size_t) nrows_card * rbytes + 64);
    uint8_t* dcV = dalloc<uint8_t>((size_t) nrows_card * rbytes + 64);
    CUCHECK(cudaMemcpy(dhK, hhK.data(), hhK.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dhV, hhV.data(), hhV.size(), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemset(dcK, 0xCD, (size_t) nrows_card * rbytes + 64));
    CUCHECK(cudaMemset(dcV, 0xCD, (size_t) nrows_card * rbytes + 64));
    int* dbt = dalloc<int>(nb);
    int* down = dalloc<int>(cb);
    unsigned char* dref = dalloc<unsigned char>(cb);
    unsigned* dhand = dalloc<unsigned>(1);
    int* didn = dalloc<int>(1);
    int* dfl = dalloc<int>(1 + 2 * KV_MISS);
    KvTier kt{};
    kt.Kh = (__half*) dhK, kt.Vh = (__half*) dhV;
    kt.bt = dbt, kt.own = down, kt.hand = dhand, kt.ref = dref, kt.fl = dfl, kt.idn = didn, kt.cb = cb;
    k_kv_ident<<<256, 256>>>(kt, nb);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<int> hbt(nb), hown(cb);
    std::vector<unsigned char> href(cb);
    unsigned hhand = 0;
    int hidn = 0;
    CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hown.data(), down, cb * sizeof(int), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(href.data(), dref, cb, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(&hhand, dhand, sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(&hidn, didn, sizeof(int), cudaMemcpyDeviceToHost));
    for (int b = 0; b < nb; ++b) CHECK(hbt[b] == (b < cb ? b : -1));
    for (int s = 0; s < cb; ++s) CHECK(hown[s] == s && href[s] == 0);
    CHECK(hhand == 0 && hidn == 1);
    // a k_kv_fill list (count, blocks, slots): blocks 4, 5, 2 into slots 0, 2, 3; copy with a 2-block grid
    const int fbs[3] = {4, 5, 2}, fss[3] = {0, 2, 3}, nfl = 3;
    std::vector<int> hfl(1 + 2 * KV_MISS, 0);
    hfl[0] = nfl;
    for (int i = 0; i < nfl; ++i) hfl[1 + i] = fbs[i], hfl[1 + KV_MISS + i] = fss[i];
    CUCHECK(cudaMemcpy(dfl, hfl.data(), hfl.size() * sizeof(int), cudaMemcpyHostToDevice));
    k_kv_copy<<<2, 256>>>((__half*) dcK, (__half*) dcV, kt);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hcK((size_t) nrows_card * rbytes + 64), hcV((size_t) nrows_card * rbytes + 64);
    CUCHECK(cudaMemcpy(hcK.data(), dcK, hcK.size(), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hcV.data(), dcV, hcV.size(), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hbt.data(), dbt, nb * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < nfl; ++i) {
        CHECK(hbt[fbs[i]] == fss[i]);
        for (int o = 0; o < 4; ++o) {
            const uint8_t* sk = hhK.data() + (size_t) (4 * fbs[i] + o) * rbytes;
            const uint8_t* sv = hhV.data() + (size_t) (4 * fbs[i] + o) * rbytes;
            const uint8_t* dk = hcK.data() + (size_t) (4 * fss[i] + o) * rbytes;
            const uint8_t* dv = hcV.data() + (size_t) (4 * fss[i] + o) * rbytes;
            CHECK(std::memcmp(dk, sk, rbytes) == 0);
            CHECK(std::memcmp(dv, sv, rbytes) == 0);
        }
    }
    // untouched slot (slot 1: rows 4..7) and the guard bytes keep 0xCD
    for (int o = 0; o < 4; ++o)
        for (size_t j = 0; j < rbytes; ++j) {
            CHECK(hcK[(size_t) (4 + o) * rbytes + j] == 0xCD);
            CHECK(hcV[(size_t) (4 + o) * rbytes + j] == 0xCD);
        }
    for (int j = 0; j < 64; ++j) {
        CHECK(hcK[(size_t) nrows_card * rbytes + j] == 0xCD);
        CHECK(hcV[(size_t) nrows_card * rbytes + j] == 0xCD);
    }
    // blocks not in the list keep the table entries k_kv_ident set
    CHECK(hbt[0] == 0 && hbt[1] == 1 && hbt[3] == 3);
    cudaFree(dhK), cudaFree(dhV), cudaFree(dcK), cudaFree(dcV), cudaFree(dbt), cudaFree(down), cudaFree(dref), cudaFree(dhand),
        cudaFree(didn), cudaFree(dfl);
}

static void test_device_all() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("test_kv_int8: no CUDA device, device checks skipped\n");
        cudaGetLastError();
        return;
    }
    const char* orig = std::getenv("Q4E_KV_INT8");
    const bool had = orig != nullptr;
    std::string saved = had ? orig : "";

    int* dprobe = dalloc<int>(4);
    int probe[4] = {};
    auto probe_now = [&](int want_env, int want_kv8, int want_bytes, int want_u4) {
        const char* v = want_env ? "1" : "0";
        setenv("Q4E_KV_INT8", v, 1);
        CUCHECK(kv_int8_set_device());
        CUCHECK(cudaDeviceSynchronize());
        t_probe<<<1, 1>>>(dprobe);
        CUCHECK(cudaMemcpy(probe, dprobe, 4 * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(probe[0] == want_kv8);
        CHECK(probe[1] == want_bytes);
        CHECK(probe[2] == want_u4);
    };
    probe_now(1, 1, 272, 17);
    probe_now(0, 0, 512, 32);

    // ------------------------------- int8 store and loads
    setenv("Q4E_KV_INT8", "1", 1);
    CUCHECK(kv_int8_set_device());
    const int rows = 5;
    const size_t rbytes = kv_row_bytes_h();
    CHECK(rbytes == 272);
    std::vector<float> kf((size_t) rows * 256), vf((size_t) rows * 256);
    // row 0: outliers exceeding the int8 range after scaling: clamps to +-127
    for (int i = 0; i < 256; ++i) {
        kf[i] = (i & 1) ? 1000.f : -1000.f;
        vf[i] = (i & 1) ? -500.f : 500.f;
    }
    kf[7] = 0.f, kf[70] = 123.5f;
    // row 1: all zeros (both rows): scale bits 0, q 0
    // row 2: tiny nonzero values (amax 1e-6, below the old underflow threshold 3.8e-6)
    for (int i = 0; i < 256; ++i) {
        const float pat = (float) ((i % 7) - 3) * (1e-6f / 3.f);
        kf[2 * 256 + i] = pat;
        vf[2 * 256 + i] = -pat * 0.5f;
    }
    // row 3: independent blocks: block 0 tiny, block 3 zero, block 4 single nonzero, block 7 ~1.0; rest small values
    for (int i = 0; i < 256; ++i) {
        const int b = i >> 5;
        float x = 0.01f * (float) ((i & 15) - 8);
        if (b == 0) x = (i == 5) ? 2e-6f : -1e-6f * (float) (i % 3);
        if (b == 3) x = 0.f;
        if (b == 4) x = (i == 130) ? -0.25f : 0.f;
        if (b == 7) x = (float) ((i % 11) - 5) * 0.2f;
        kf[3 * 256 + i] = x;
        vf[3 * 256 + i] = (b == 2) ? 0.f : -x * 0.75f;
    }
    // row 4: signed full-ish codes: values that quantize near +-127 with a scale of 1/2
    for (int i = 0; i < 256; ++i) {
        kf[4 * 256 + i] = (float) ((i % 255) - 127) * 0.5f;
        vf[4 * 256 + i] = (float) ((127 - (i % 255))) * 0.25f;
    }

    uint8_t *dK = dalloc<uint8_t>(rows * rbytes + 64), *dV = dalloc<uint8_t>(rows * rbytes + 64);
    uint8_t *dKh = dalloc<uint8_t>(rows * rbytes + 64), *dVh = dalloc<uint8_t>(rows * rbytes + 64);
    CUCHECK(cudaMemset(dK + rows * rbytes, 0xAB, 64));   // guard after the rows
    CUCHECK(cudaMemset(dV + rows * rbytes, 0xAB, 64));
    float *dkf = dalloc<float>((size_t) rows * 256), *dvf = dalloc<float>((size_t) rows * 256);
    CUCHECK(cudaMemcpy(dkf, kf.data(), kf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dvf, vf.data(), vf.size() * sizeof(float), cudaMemcpyHostToDevice));
    t_store_rows<<<rows, 256>>>(dK, dV, dKh, dVh, dkf, dvf, rows);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hK(rows * rbytes), hV(rows * rbytes), hKh(rows * rbytes), hVh(rows * rbytes);
    uint8_t guard[64];
    CUCHECK(cudaMemcpy(hK.data(), dK, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hV.data(), dV, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hKh.data(), dKh, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hVh.data(), dVh, rows * rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(guard, dK + rows * rbytes, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);
    CUCHECK(cudaMemcpy(guard, dV + rows * rbytes, 64, cudaMemcpyDeviceToHost));
    for (int j = 0; j < 64; ++j) CHECK(guard[j] == 0xAB);

    // null host rows: the same bytes, no crash
    uint8_t *dKn = dalloc<uint8_t>(rbytes), *dVn = dalloc<uint8_t>(rbytes);
    t_store_rows<<<1, 256>>>(dKn, dVn, nullptr, nullptr, dkf, dvf, 1);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hKn(rbytes), hVn(rbytes);
    CUCHECK(cudaMemcpy(hKn.data(), dKn, rbytes, cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(hVn.data(), dVn, rbytes, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hKn.data(), hK.data(), rbytes) == 0);
    CHECK(std::memcmp(hVn.data(), hV.data(), rbytes) == 0);

    // valid block shapes: 32, 64 and 128 threads a block (kv_q8_store's blockDim precondition is exercised, not just 256)
    for (int bw : {32, 64, 128}) {
        const int gy = 256 / bw;
        CUCHECK(cudaMemset(dK, 0x5A, rows * rbytes));
        CUCHECK(cudaMemset(dV, 0x5A, rows * rbytes));
        t_store_rows_bw<<<dim3(rows, gy), bw>>>(dK, dV, dkf, dvf, rows);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> hKb(rows * rbytes), hVb(rows * rbytes);
        CUCHECK(cudaMemcpy(hKb.data(), dK, rows * rbytes, cudaMemcpyDeviceToHost));
        CUCHECK(cudaMemcpy(hVb.data(), dV, rows * rbytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hKb.data(), hK.data(), rows * rbytes) == 0);
        CHECK(std::memcmp(hVb.data(), hV.data(), rows * rbytes) == 0);
    }
    // restore the 256-thread store output with host rows for the checks below
    t_store_rows<<<rows, 256>>>(dK, dV, dKh, dVh, dkf, dvf, rows);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());

    // reference check of every row / block / value against the host quantization
    for (int r = 0; r < rows; ++r) {
        uint8_t* krow = hK.data() + (size_t) r * rbytes;
        uint8_t* vrow = hV.data() + (size_t) r * rbytes;
        // host rows kh/vh hold the same bytes
        CHECK(std::memcmp(krow, hKh.data() + (size_t) r * rbytes, rbytes) == 0);
        CHECK(std::memcmp(vrow, hVh.data() + (size_t) r * rbytes, rbytes) == 0);
        for (int b = 0; b < 8; ++b) {
            float ak = 0.f, av = 0.f;
            for (int l = 0; l < 32; ++l) {
                const int i = 32 * b + l;
                ak = std::fmax(ak, std::fabs(kf[(size_t) r * 256 + i]));
                av = std::fmax(av, std::fabs(vf[(size_t) r * 256 + i]));
            }
            const uint16_t sbk = ref_scale_bits(ak), sbv = ref_scale_bits(av);
            CHECK(rd16(krow + 256 + 2 * b) == sbk);
            CHECK(rd16(vrow + 256 + 2 * b) == sbv);
            if (ak == 0.f)
                CHECK(sbk == 0);
            else if (ak < 3.78e-6f)
                CHECK(sbk == 1);   // the near-zero floor
            const float sk = half_from_bits(sbk), sv = half_from_bits(sbv);
            for (int l = 0; l < 32; ++l) {
                const int i = 32 * b + l;
                const int8_t qk = (int8_t) krow[i], qv = (int8_t) vrow[i];
                CHECK(qk >= -127 && qk <= 127);
                CHECK(qv >= -127 && qv <= 127);
                CHECK((int) qk == ref_quant(kf[(size_t) r * 256 + i], sk));
                CHECK((int) qv == ref_quant(vf[(size_t) r * 256 + i], sv));
                if (r == 1) {
                    CHECK(qk == 0 && qv == 0);
                }
                if (r == 0) {
                    // clamped outliers: +-1000 -> +-127, -500 / +500 on V -> +-127
                    if (i == 0) { CHECK(qk == -127); CHECK(qv == 127); }
                    if (i == 1) { CHECK(qk == 127); CHECK(qv == -127); }
                }
            }
        }
    }
    // row 2 (tiny block) is nonzero after the scale floor, with scale bits 1 in every block
    for (int b = 0; b < 8; ++b) {
        CHECK(rd16(hK.data() + 2 * rbytes + 256 + 2 * b) == 1);
        bool any = false;
        for (int l = 0; l < 32; ++l)
            if ((int8_t) hK[2 * rbytes + 32 * b + l] != 0) any = true;
        CHECK(any);
    }
    // row 3 zero block has scale 0 and all-zero q; single-nonzero block has one nonzero q
    {
        const uint8_t* row = hK.data() + 3 * rbytes;
        CHECK(rd16(row + 256 + 2 * 3) == 0);
        for (int l = 0; l < 32; ++l) CHECK(row[96 + l] == 0);
        CHECK(rd16(row + 256 + 2 * 4) != 0);
        int nz = 0;
        for (int l = 0; l < 32; ++l) nz += row[128 + l] != 0;
        CHECK(nz == 1);
    }

    // device loads: kv_ld4p<true> == <false>, kv_up == kv_ld4 == kv_ld1 == q * scale (exact f32 products)
    float* dout4 = dalloc<float>(8 * 256);   // up to 6 rows in the copy checks
    float* dout1 = dalloc<float>(8 * 256);
    int* dmis = dalloc<int>(1);
    t_loads<<<rows, 64>>>(dK, rows, dout4, dout1, dmis);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    int mis = 0;
    CUCHECK(cudaMemcpy(&mis, dmis, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(mis == 0);
    std::vector<float> out4(8 * 256), out1(8 * 256);
    CUCHECK(cudaMemcpy(out4.data(), dout4, out4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(out1.data(), dout1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* krow = hK.data() + (size_t) r * rbytes;
        for (int i = 0; i < 256; ++i) {
            const float s = half_from_bits(rd16(krow + 256 + 2 * (i >> 5)));
            const float want = (float) (int8_t) krow[i] * s;
            CHECK(out4[(size_t) r * 256 + i] == want);
            CHECK(out1[(size_t) r * 256 + i] == want);
        }
    }
    // also compare device loads against V rows
    t_loads<<<rows, 64>>>(dV, rows, dout4, dout1, dmis);
    CUCHECK(cudaDeviceSynchronize());
    CUCHECK(cudaMemcpy(out4.data(), dout4, out4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(out1.data(), dout1, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        const uint8_t* vrow = hV.data() + (size_t) r * rbytes;
        for (int i = 0; i < 256; ++i) {
            const float s = half_from_bits(rd16(vrow + 256 + 2 * (i >> 5)));
            const float want = (float) (int8_t) vrow[i] * s;
            CHECK(out4[(size_t) r * 256 + i] == want);
            CHECK(out1[(size_t) r * 256 + i] == want);
        }
    }

    // ------------------------------- row boundaries and non-multiple-of-4 contiguous copies
    // copy npos positions (npos = 1, 2, 3, 5, 6: not multiples of 4) from a source offset to a destination offset,
    // the way slot copies move rows: npos * kv_row_bytes_h bytes
    uint8_t *dSrc = dalloc<uint8_t>(7 * rbytes), *dDst = dalloc<uint8_t>(9 * rbytes + 64);
    std::vector<uint8_t> hSrc(7 * rbytes);
    for (int r = 0; r < 7; ++r) std::memcpy(hSrc.data() + (size_t) r * rbytes, hK.data() + (size_t) (r % rows) * rbytes, rbytes);
    CUCHECK(cudaMemcpy(dSrc, hSrc.data(), hSrc.size(), cudaMemcpyHostToDevice));
    for (int npos : {1, 2, 3, 5, 6}) {
        const int s0 = 1, d0 = 2;   // source rows s0.., destination rows d0..
        CUCHECK(cudaMemset(dDst, 0xCD, 9 * rbytes + 64));
        CUCHECK(cudaMemcpy(dDst + (size_t) d0 * rbytes, dSrc + (size_t) s0 * rbytes, (size_t) npos * rbytes, cudaMemcpyDeviceToDevice));
        std::vector<uint8_t> hDst(9 * rbytes + 64);
        CUCHECK(cudaMemcpy(hDst.data(), dDst, hDst.size(), cudaMemcpyDeviceToHost));
        for (int r = 0; r < 9; ++r) {
            const uint8_t* row = hDst.data() + (size_t) r * rbytes;
            const bool inside = r >= d0 && r < d0 + npos;
            if (inside)
                CHECK(std::memcmp(row, hSrc.data() + (size_t) (s0 + r - d0) * rbytes, rbytes) == 0);
            else
                for (size_t j = 0; j < rbytes; ++j) CHECK(row[j] == 0xCD);
        }
        for (int j = 0; j < 64; ++j) CHECK(hDst[9 * rbytes + j] == 0xCD);
        // device loads from the copied positions decode to the source rows' values
        t_loads<<<npos, 64>>>(dDst + (size_t) d0 * rbytes, npos, dout4, dout1, dmis);
        CUCHECK(cudaGetLastError());
        CUCHECK(cudaDeviceSynchronize());
        CUCHECK(cudaMemcpy(out4.data(), dout4, (size_t) npos * 256 * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < npos; ++r) {
            const uint8_t* row = hSrc.data() + (size_t) (s0 + r) * rbytes;
            for (int i = 0; i < 256; ++i) {
                const float s = half_from_bits(rd16(row + 256 + 2 * (i >> 5)));
                CHECK(out4[(size_t) r * 256 + i] == (float) (int8_t) row[i] * s);
            }
        }
    }
    // host->device contiguous copy of 3 rows (host staging to card, as stage_rows does)
    uint8_t* dStage = dalloc<uint8_t>(4 * rbytes);
    CUCHECK(cudaMemcpy(dStage + rbytes, hSrc.data() + 2 * rbytes, 3 * rbytes, cudaMemcpyHostToDevice));
    std::vector<uint8_t> hStage(4 * rbytes);
    CUCHECK(cudaMemcpy(hStage.data(), dStage, hStage.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hStage.data() + rbytes, hSrc.data() + 2 * rbytes, 3 * rbytes) == 0);

    // ------------------------------- kernel-level copy of the int8 K/V tier (k_kv_ident / k_kv_copy)
    test_kv_device_copy();

    // ------------------------------- f16 fallback path
    probe_now(0, 0, 512, 32);
    test_kv_device_copy();   // the same copy kernel with the f16 layout (kv_row_u4() == 32)
    const size_t f16bytes = kv_row_bytes_h();
    CHECK(f16bytes == 512);
    const int frows = 3;
    std::vector<__half> hf((size_t) frows * 256);
    for (int i = 0; i < frows * 256; ++i) hf[i] = __float2half_rn((float) ((i % 41) - 20) * 0.125f + (float) i * 0.001f);
    __half* dF = dalloc<__half>(frows * 256 + 32);
    CUCHECK(cudaMemcpy(dF, hf.data(), hf.size() * sizeof(__half), cudaMemcpyHostToDevice));
    // guard after the f16 rows: 512 bytes a row, so 32 extra halves = 64 bytes
    CUCHECK(cudaMemset(dF + frows * 256, 0x5A, 64));
    t_loads<<<frows, 64>>>((const uint8_t*) dF, frows, dout4, dout1, dmis);
    CUCHECK(cudaGetLastError());
    CUCHECK(cudaDeviceSynchronize());
    CUCHECK(cudaMemcpy(&mis, dmis, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK(mis == 0);
    CUCHECK(cudaMemcpy(out4.data(), dout4, (size_t) frows * 256 * sizeof(float), cudaMemcpyDeviceToHost));
    CUCHECK(cudaMemcpy(out1.data(), dout1, (size_t) frows * 256 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < frows; ++r) {
        for (int i = 0; i < 256; ++i) {
            const float want = __half2float(hf[(size_t) r * 256 + i]);
            CHECK(out4[(size_t) r * 256 + i] == want);
            CHECK(out1[(size_t) r * 256 + i] == want);
        }
    }
    // non-multiple-of-4 rows in the f16 layout too
    uint8_t* dFd = dalloc<uint8_t>(3 * f16bytes + 64);
    CUCHECK(cudaMemset(dFd, 0xEE, 3 * f16bytes + 64));
    CUCHECK(cudaMemcpy(dFd + f16bytes, (const uint8_t*) dF, 2 * f16bytes, cudaMemcpyDeviceToDevice));
    std::vector<uint8_t> hFd(3 * f16bytes + 64);
    CUCHECK(cudaMemcpy(hFd.data(), dFd, hFd.size(), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hFd.data() + f16bytes, hf.data(), 2 * f16bytes) == 0);
    for (size_t j = 0; j < f16bytes; ++j) CHECK(hFd[j] == 0xEE);
    for (size_t j = 0; j < 64; ++j) CHECK(hFd[3 * f16bytes + j] == 0xEE);

    // restore the environment and device symbol for any caller in the same process
    if (had)
        setenv("Q4E_KV_INT8", saved.c_str(), 1);
    else
        unsetenv("Q4E_KV_INT8");
    CUCHECK(kv_int8_set_device());

    cudaFree(dK), cudaFree(dV), cudaFree(dKh), cudaFree(dVh), cudaFree(dKn), cudaFree(dVn), cudaFree(dkf), cudaFree(dvf);
    cudaFree(dout4), cudaFree(dout1), cudaFree(dmis), cudaFree(dSrc), cudaFree(dDst), cudaFree(dStage), cudaFree(dF), cudaFree(dFd);
    cudaFree(dprobe);
}

int main() {
    test_scale_host();
    test_host_layout_env();
    const char* no_gpu = std::getenv("Q4E_TEST_NO_GPU");
    if (!(no_gpu && std::atoi(no_gpu) != 0)) test_device_all();
    if (g_fails) {
        std::printf("test_kv_int8: %d check(s) FAILED\n", g_fails);
        return 1;
    }
    std::printf("test_kv_int8: all checks passed\n");
    return 0;
}
