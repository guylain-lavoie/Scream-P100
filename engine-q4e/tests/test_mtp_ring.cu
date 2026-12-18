// test_mtp_ring.cu: unit checks for Q4E_MTP_WINDOW's draft-layer ring (q4e_win.cuh).
//
// Plain nvcc executable (no pytest); the device checks use the current CUDA device (GPU 0), freeing every allocation
// between the cases so it runs beside another model. Build from the repo root with CUDA 12.x and g++-13:
//
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_mtp_ring.cu -o /tmp/test_mtp_ring
//   /tmp/test_mtp_ring          # f16 K/V rows
//   /tmp/test_mtp_ring int8     # Q4E_KV_INT8=1 (c_kv8 set before the buffers are made)
//
// Covers (kernel level only, at window W = 4096 in both f16 and int8 K/V modes; the engine's checkpoint/park/reader paths
// are not exercised here): h_blo/qsa_ring_tiles live blocks and tile coverage; k_idx_kp and k_idx_kpq raw/pooled cell
// mapping across a ring wrap and a chunk boundary, and position 0's zero key; k_idx_score_w and k_idx_sel (single-slot and
// MS, SPtr::ring) over live blocks crossing the pooled-block wrap, top-512 among the live blocks incl. ties + tail;
// k_w_attn3<false>/k_w_attn3c over dense early positions (position 0 zero, stale cell 0) and sparse lists across the
// physical wrap, ring == linear bitwise; on f16 only, k_w_attn3<true> and k_w_attn3p<false>; k_w_attn_prep's ring cell
// writes; and MS k_w_attn3<false,true> + k_w_attn3c<true> against the single-slot runs.
#include <cstdio>
#include "../src/q4e_kern.cuh"

#include <algorithm>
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
#define CUCHECK(c)                                                                                   \
    do {                                                                                             \
        const cudaError_t e_ = (c);                                                                  \
        if (e_ != cudaSuccess) {                                                                     \
            std::printf("FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #c, cudaGetErrorString(e_));  \
            ++g_fails;                                                                               \
        }                                                                                            \
    } while (0)

static const int W = 4096;                 // logical ring window (positions), power of two >= 4096
static const int SCS = 8192;               // scores row stride (MAXPOS / 4 at the engine's default MAXPOS)
static const int CELLS = 2 * W;            // physical position cells
static const int BCELLS = W / 2;           // physical pooled blocks

static int h_blo(int r, int ring) { return qsa_blo(r, ring); }   // the production helper, not a test-local copy
static size_t h_pos_cell(int p) { return (size_t) p & (size_t) (CELLS - 1); }
static size_t h_blk_cell(int b) { return (size_t) b & (size_t) (BCELLS - 1); }

static void cf(void* p) {
    if (p) CUCHECK(cudaFree(p));
}
template <class T>
static T* dalloc(size_t n) {
    T* p = nullptr;
    CUCHECK(cudaMalloc(&p, n * sizeof(T)));
    if (p) CUCHECK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
static void hcopy(T* d, const std::vector<T>& h) {
    if (!h.empty()) CUCHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T>
static std::vector<T> dcopy(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) CUCHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

// ------------------------------------------------------------------ device helpers
__global__ void k_fill_half(__half* p, size_t n, float v) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = __float2half_rn(v);
}
// writes a position's K and V row (kv_q8_store or f16, per c_kv8) at row `row`; deterministic finite values from `pos` and seed
__global__ void k_fill_kv(__half* K, __half* V, int row, int pos, int seed) {
    const int i = threadIdx.x;
    if (i >= 256) return;
    const float k = sinf((float) pos * 0.013f + (float) i * 0.17f + (float) seed * 0.37f);
    const float v = cosf((float) pos * 0.011f - (float) i * 0.19f + (float) seed * 0.53f);
    if (c_kv8) {
        kv_q8_store(kv_row(K, (size_t) row), kv_row(V, (size_t) row), nullptr, nullptr, i, k, v);
    } else {
        ((__half*) kv_row(K, (size_t) row))[i] = __float2half_rn(k);
        ((__half*) kv_row(V, (size_t) row))[i] = __float2half_rn(v);
    }
}
static void fill_kv_row(__half* K, __half* V, int row, int pos, int seed = 0) {
    k_fill_kv<<<1, 256>>>(K, V, row, pos, seed);
}

// ------------------------------------------------------------------ host reference
static std::vector<int> ref_top512(const std::vector<uint32_t>& sc, int blo, int nv) {
    // blocks blo .. nv-1, by score bits descending, ties lower block first; the first 512, in block order
    std::vector<int> b;
    for (int j = blo; j < nv; ++j) b.push_back(j);
    std::sort(b.begin(), b.end(), [&](int x, int y) {
        const uint32_t ux = sc[(size_t) x], uy = sc[(size_t) y];
        return ux != uy ? ux > uy : x < y;
    });
    b.resize(QSA_TOP);
    std::sort(b.begin(), b.end());
    std::vector<int> out;
    for (int j : b)
        for (int m = 0; m < 4; ++m) out.push_back(4 * j + m);
    return out;
}

// ------------------------------------------------------------------ host helpers
static void test_host_helpers() {
    CHECK(h_blo(0, 0) == 0 && h_blo(100000, 0) == 0);
    CHECK(h_blo(0, W) == 0 && h_blo(3, W) == 0 && h_blo(4095, W) == 0);
    CHECK(h_blo(4096, W) == 1 && h_blo(4099, W) == 1 && h_blo(4100, W) == 2);
    CHECK(h_blo(8191, W) == 1024 && h_blo(8192, W) == 1025);
    CHECK(qsa_ring_tiles(W) == 18 && qsa_ring_tiles(32768) == 130);
    // a ring's live complete blocks are at most ring / 4, and > QSA_TOP wherever QSA selects
    for (int ring : {4096, 8192, 32768}) {
        const int bw = ring / 4;
        for (int r = 0; r <= ring * 3; ++r) {
            const int blo = h_blo(r, ring), nv = (r + 1) >> 2;
            const int nc = nv - blo;
            if (r < ring + 4) CHECK(nc <= bw);
            if (nv > QSA_TOP) CHECK(nc > QSA_TOP);
        }
        for (int r0 = 0; r0 <= ring * 2 + 64; r0 += 37) {
            for (int T = 1; T <= 16; ++T) {
                const int nvl = (r0 + T) >> 2, tile0 = h_blo(r0, ring) / 64;
                const int need = nvl > tile0 * 64 ? (nvl - tile0 * 64 + 63) / 64 : 0;
                CHECK(need <= qsa_ring_tiles(ring));
                for (int t = 0; t < T; ++t) {
                    const int r = r0 + t, blo = h_blo(r, ring), nv = (r + 1) >> 2;
                    if (nv > blo) CHECK(nv - blo <= bw);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ k_idx_kp / k_idx_kpq
static void test_idx_kp() {
    const int T0 = 3, T1 = 20, P0 = 8184, P1 = 8187, PLAST = P1 + T1 - 1;   // 8206: blocks 2046 .. 2051, cells cross 8192
    const int LROWS = 8400, LBLK = 2200;
    __half *rK = dalloc<__half>((size_t) CELLS * IDX_D), *rP = dalloc<__half>((size_t) BCELLS * IDX_D);
    __half *lK = dalloc<__half>((size_t) LROWS * IDX_D), *lP = dalloc<__half>((size_t) LBLK * IDX_D);
    k_fill_half<<<64, 256>>>(rK, (size_t) CELLS * IDX_D, 123.f);
    k_fill_half<<<64, 256>>>(rP, (size_t) BCELLS * IDX_D, -77.f);
    const int maxT = std::max(T0, T1);
    std::vector<float> ik((size_t) maxT * IDX_D), kn(IDX_D, 0.01f);
    for (size_t i = 0; i < ik.size(); ++i) ik[i] = std::sin((float) i * 0.071f) * 0.8f;
    float* d_ik = dalloc<float>(ik.size());
    float* d_kn = dalloc<float>(IDX_D);
    hcopy(d_ik, ik), hcopy(d_kn, kn);
    int *d_pos = dalloc<int>(1), *d_T = dalloc<int>(1);
    auto run = [&](__half* K, __half* P, int pos0, int T, int ring) {
        CUCHECK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(d_T, &T, 4, cudaMemcpyHostToDevice));
        k_idx_kp<<<T, IDX_D>>>(d_ik, d_kn, d_pos, 1e7f, 1e-6f, K, P, d_T, nullptr, nullptr, ring);
        CUCHECK(cudaDeviceSynchronize());
    };
    // linear reference chunks (ring 0)
    run(lK, lP, P0, T0, 0);
    run(lK, lP, P1, T1, 0);
    CUCHECK(cudaDeviceSynchronize());
    // ring chunks
    run(rK, rP, P0, T0, W);
    run(rK, rP, P1, T1, W);
    CUCHECK(cudaDeviceSynchronize());
    auto lkv = dcopy(lK, (size_t) LROWS * IDX_D), lpv = dcopy(lP, (size_t) LBLK * IDX_D);
    auto rkv = dcopy(rK, (size_t) CELLS * IDX_D), rpv = dcopy(rP, (size_t) BCELLS * IDX_D);
    for (int p = P0; p <= PLAST; ++p) {
        const size_t lc = (size_t) p * IDX_D, rc = h_pos_cell(p) * IDX_D;
        for (int i = 0; i < IDX_D; ++i) CHECK(rkv[rc + i] == lkv[lc + i]);
    }
    const int blast = PLAST >> 2;
    for (int b = (P0 >> 2); b <= blast; ++b) {   // complete blocks in the chunks (last partial block's cell not written)
        const bool complete = 4 * b + 3 <= PLAST && 4 * b + 3 >= P0;
        if (!complete) continue;
        const size_t lc = (size_t) b * IDX_D, rc = h_blk_cell(b) * IDX_D;
        for (int i = 0; i < IDX_D; ++i) CHECK(rpv[rc + i] == lpv[lc + i]);
    }
    // k_idx_kpq: block 4 writes the same Kraw / Kpool as k_idx_kp (k at iqk + 512 * 128, ld 640)
    {
        const int T = 8, pos0 = 8188, LD = 640;
        std::vector<float> iqk((size_t) T * LD);
        for (size_t i = 0; i < iqk.size(); ++i) iqk[i] = std::cos((float) i * 0.053f) * 0.7f;
        std::vector<float> iks((size_t) T * IDX_D);
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < IDX_D; ++i) iks[(size_t) t * IDX_D + i] = iqk[(size_t) t * LD + IDX_H * IDX_D + i];
        __half *rK2 = dalloc<__half>((size_t) CELLS * IDX_D), *rP2 = dalloc<__half>((size_t) BCELLS * IDX_D);
        __half *rK3 = dalloc<__half>((size_t) CELLS * IDX_D), *rP3 = dalloc<__half>((size_t) BCELLS * IDX_D);
        k_fill_half<<<64, 256>>>(rK2, (size_t) CELLS * IDX_D, 11.f);
        k_fill_half<<<64, 256>>>(rP2, (size_t) BCELLS * IDX_D, 11.f);
        k_fill_half<<<64, 256>>>(rK3, (size_t) CELLS * IDX_D, 11.f);
        k_fill_half<<<64, 256>>>(rP3, (size_t) BCELLS * IDX_D, 11.f);
        float* d_iqk = dalloc<float>(iqk.size());
        hcopy(d_iqk, iqk);
        float* d_iks = dalloc<float>(iks.size());
        hcopy(d_iks, iks);
        int* d_pt = dalloc<int>(1);
        CUCHECK(cudaMemcpy(d_pt, &T, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        float* d_iq = dalloc<float>((size_t) T * IDX_H * IDX_D);   // (q output, not checked)
        k_idx_kpq<<<dim3(5, T), IDX_D>>>(d_iqk, LD, d_kn, d_kn, d_pos, 1e7f, 1e-6f, d_iq, rK2, rP2, d_pt, W);
        k_idx_kp<<<T, IDX_D>>>(d_iks, d_kn, d_pos, 1e7f, 1e-6f, rK3, rP3, d_pt, nullptr, nullptr, W);
        CUCHECK(cudaDeviceSynchronize());
        auto a = dcopy(rK2, (size_t) CELLS * IDX_D), b = dcopy(rK3, (size_t) CELLS * IDX_D);
        CHECK(a == b);
        auto c = dcopy(rP2, (size_t) BCELLS * IDX_D), d = dcopy(rP3, (size_t) BCELLS * IDX_D);
        CHECK(c == d);
        cf(rK2); cf(rP2); cf(rK3); cf(rP3);
        cf(d_iqk); cf(d_iks); cf(d_pt); cf(d_iq);
    }
    // position 0 is zero in a block's pooled key even when the ring's cell 0 holds a later position (stale / unwrapped)
    {
        __half *sK = dalloc<__half>((size_t) CELLS * IDX_D), *sP = dalloc<__half>((size_t) BCELLS * IDX_D);
        k_fill_half<<<64, 256>>>(sK, (size_t) CELLS * IDX_D, 321.f);   // cell 0 garbage, cells 1..3 written below
        k_fill_half<<<64, 256>>>(sP, (size_t) BCELLS * IDX_D, -321.f);
        __half *zK = dalloc<__half>((size_t) LROWS * IDX_D), *zP = dalloc<__half>((size_t) LBLK * IDX_D);   // zeroed
        const int pos0 = 1, T = 3;   // positions 1,2,3; block 0 completes at 3 and reads position 0 (zero)
        CUCHECK(cudaMemcpy(d_pos, &pos0, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(d_T, &T, 4, cudaMemcpyHostToDevice));
        k_idx_kp<<<T, IDX_D>>>(d_ik, d_kn, d_pos, 1e7f, 1e-6f, sK, sP, d_T, nullptr, nullptr, W);
        k_idx_kp<<<T, IDX_D>>>(d_ik, d_kn, d_pos, 1e7f, 1e-6f, zK, zP, d_T, nullptr, nullptr, 0);
        CUCHECK(cudaDeviceSynchronize());
        auto rp = dcopy(sP, (size_t) BCELLS * IDX_D), zp = dcopy(zP, (size_t) LBLK * IDX_D);
        for (int i = 0; i < IDX_D; ++i) CHECK(rp[i] == zp[i]);
        auto rk = dcopy(sK, (size_t) CELLS * IDX_D), zk = dcopy(zK, (size_t) LROWS * IDX_D);
        for (int p = 1; p <= 3; ++p)
            for (int i = 0; i < IDX_D; ++i) CHECK(rk[h_pos_cell(p) * IDX_D + i] == zk[(size_t) p * IDX_D + i]);
        cf(sK); cf(sP); cf(zK); cf(zP);
    }
    cf(rK); cf(rP); cf(lK); cf(lP);
    cf(d_ik); cf(d_kn); cf(d_pos); cf(d_T);
}

// ------------------------------------------------------------------ k_idx_score_w / k_idx_sel
static void test_idx_score_sel() {
    // blocks cross the pooled-block wrap (BCELLS = 2048): live blocks 2045 .. 3069, cells 2045 .. 2047 and 0 .. 1021
    const int NBLK = 3100, T = 8, r0 = 12272;
    std::vector<__half> lin((size_t) NBLK * IDX_D);
    for (int b = 0; b < NBLK; ++b)
        for (int i = 0; i < IDX_D; ++i) {
            const float v = std::sin((float) b * 0.37f + (float) i * 0.11f) * 1.3f;
            lin[(size_t) b * IDX_D + i] = __float2half_rn(v);
        }
    // ring cells: blocks written in ascending order (as the model writes them), blocks beyond the last query's visible are absent
    std::vector<__half> ring((size_t) BCELLS * IDX_D, __float2half_rn(-5.f));
    for (int b = 0; b < (r0 + T) / 4; ++b)
        for (int i = 0; i < IDX_D; ++i) ring[h_blk_cell(b) * IDX_D + i] = lin[(size_t) b * IDX_D + i];
    __half *d_lin = dalloc<__half>(lin.size()), *d_ring = dalloc<__half>(ring.size());
    hcopy(d_lin, lin), hcopy(d_ring, ring);
    std::vector<float> iq((size_t) T * IDX_H * IDX_D);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < IDX_H * IDX_D; ++i)
            iq[(size_t) t * IDX_H * IDX_D + i] = std::cos((float) (r0 + t) * 0.19f + (float) i * 0.043f + (float) (i >> 7) * 0.9f);
    float* d_iq = dalloc<float>(iq.size());
    hcopy(d_iq, iq);
    float *sc_l = dalloc<float>((size_t) T * SCS), *sc_r = dalloc<float>((size_t) T * SCS);
    int *d_pos = dalloc<int>(1), *d_T = dalloc<int>(1);
    CUCHECK(cudaMemcpy(d_pos, &r0, 4, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(d_T, &T, 4, cudaMemcpyHostToDevice));
    const size_t smem = (size_t) T * IDX_H * IDX_D * 4;
    // linear reference (one tile a block: a grid over all tiles)
    k_idx_score_w<<<dim3((NBLK + 63) / 64), 256, smem>>>(d_iq, d_lin, d_pos, sc_l, SCS, d_T);
    // ring over its live tiles
    k_idx_score_w<<<dim3(qsa_ring_tiles(W)), 256, smem>>>(d_iq, d_ring, d_pos, sc_r, SCS, d_T, nullptr, nullptr, nullptr, W);
    CUCHECK(cudaDeviceSynchronize());
    auto sl = dcopy(sc_l, (size_t) T * SCS), sr = dcopy(sc_r, (size_t) T * SCS);
    for (int t = 0; t < T; ++t) {
        const int r = r0 + t, blo = h_blo(r, W), nv = (r + 1) >> 2;
        CHECK(nv > QSA_TOP);
        for (int j = blo; j < nv; ++j) {
            const uint32_t ul = *(const uint32_t*) &sl[(size_t) t * SCS + j];
            const uint32_t ur = *(const uint32_t*) &sr[(size_t) t * SCS + j];
            if (ul != ur) { CHECK(ul == ur); break; }
        }
    }
    // k_idx_sel ring: top 512 live blocks + tail, against the reference from the same (linear == ring) score bits
    int *pl = dalloc<int>((size_t) T * QSA_PL), *pln = dalloc<int>(T);
    k_idx_sel<<<T, 1024>>>(sc_r, SCS, d_pos, pl, pln, d_T, 0, 0, nullptr, 0, W);
    CUCHECK(cudaDeviceSynchronize());
    auto l = dcopy(pl, (size_t) T * QSA_PL), ln = dcopy(pln, T);
    for (int t = 0; t < T; ++t) {
        const int r = r0 + t, blo = h_blo(r, W), nv = (r + 1) >> 2;
        std::vector<uint32_t> bits((size_t) nv);
        for (int j = blo; j < nv; ++j) bits[(size_t) j] = *(const uint32_t*) &sr[(size_t) t * SCS + j];
        auto want = ref_top512(bits, blo, nv);
        const int ntail = (r + 1) & 3;
        for (int i = 0; i < ntail; ++i) want.push_back(r - ntail + 1 + i);
        CHECK(ln[(size_t) t] == (int) want.size());
        for (int i = 0; i < (int) want.size() && i < QSA_PL; ++i) {
            if (l[(size_t) t * QSA_PL + i] != want[(size_t) i]) { CHECK(false); break; }
        }
    }
    // ties: every live score equal -> the lowest 512 blocks in block order; then two score levels
    {
        const int T1 = 1, rt = 8150;
        std::vector<float> scs((size_t) SCS, 0.f);
        const int blo = h_blo(rt, W), nv = (rt + 1) >> 2;
        for (int j = blo; j < nv; ++j) scs[(size_t) j] = 1.0f;
        CUCHECK(cudaMemcpy(sc_l, scs.data(), scs.size() * 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(d_pos, &rt, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(d_T, &T1, 4, cudaMemcpyHostToDevice));
        k_idx_sel<<<1, 1024>>>(sc_l, SCS, d_pos, pl, pln, d_T, 0, 0, nullptr, 0, W);
        CUCHECK(cudaDeviceSynchronize());
        auto ls = dcopy(pl, QSA_PL), lns = dcopy(pln, 1);
        std::vector<uint32_t> bits((size_t) nv);
        for (int j = blo; j < nv; ++j) bits[(size_t) j] = *(const uint32_t*) &scs[(size_t) j];
        auto want = ref_top512(bits, blo, nv);
        const int ntail = (rt + 1) & 3;
        for (int i = 0; i < ntail; ++i) want.push_back(rt - ntail + 1 + i);
        CHECK(lns[0] == (int) want.size());
        bool eq = true;
        for (int i = 0; i < (int) want.size(); ++i) eq = eq && ls[(size_t) i] == want[(size_t) i];
        CHECK(eq);
        // half the live blocks 2.0, quarter 1.0, the rest 0.5 (ties within each level)
        for (int j = blo; j < nv; ++j) {
            const int k = j - blo, span = nv - blo;
            scs[(size_t) j] = k < span / 2 ? 2.0f : k < span * 3 / 4 ? 1.0f : 0.5f;
        }
        CUCHECK(cudaMemcpy(sc_l, scs.data(), scs.size() * 4, cudaMemcpyHostToDevice));
        k_idx_sel<<<1, 1024>>>(sc_l, SCS, d_pos, pl, pln, d_T, 0, 0, nullptr, 0, W);
        CUCHECK(cudaDeviceSynchronize());
        ls = dcopy(pl, QSA_PL), lns = dcopy(pln, 1);
        for (int j = blo; j < nv; ++j) bits[(size_t) j] = *(const uint32_t*) &scs[(size_t) j];
        want = ref_top512(bits, blo, nv);
        for (int i = 0; i < ntail; ++i) want.push_back(rt - ntail + 1 + i);
        CHECK(lns[0] == (int) want.size());
        eq = true;
        for (int i = 0; i < (int) want.size(); ++i) eq = eq && ls[(size_t) i] == want[(size_t) i];
        CHECK(eq);
    }
    // multi-slot MS: two slots at different positions with their own Kpool rings, MS == the single-slot runs
    {
        const int r1 = 8170, T2 = 1;
        const int nvl1 = (r1 + T2) / 4;
        std::vector<__half> ring1((size_t) BCELLS * IDX_D, __float2half_rn(-6.f));
        for (int b = 0; b < nvl1; ++b)
            for (int i = 0; i < IDX_D; ++i) ring1[h_blk_cell(b) * IDX_D + i] = lin[(size_t) b * IDX_D + i];
        __half* d_ring1 = dalloc<__half>(ring1.size());
        hcopy(d_ring1, ring1);
        // slot 0: pos r0 T=8; slot 1: pos r1 T=1 (rows: entry 0 row 0, entry 1 row 1)
        std::vector<float> iq2((size_t) (T + T2) * IDX_H * IDX_D);
        std::memcpy(iq2.data(), iq.data(), (size_t) T * IDX_H * IDX_D * 4);
        for (int i = 0; i < IDX_H * IDX_D; ++i) iq2[(size_t) T * IDX_H * IDX_D + i] = iq[(size_t) 3 * IDX_H * IDX_D + i] * 0.7f;
        float* d_iq2 = dalloc<float>(iq2.size());
        hcopy(d_iq2, iq2);
        MTab mt;
        std::memset(&mt, 0, sizeof mt);
        mt.n = 2;
        for (int e = 0; e < 2; ++e) {
            mt.slot[e] = e, mt.o[e] = e ? T : 0, mt.r[e] = e ? T2 : T, mt.pos[e] = e ? r1 : r0;
        }
        for (int t = 0; t < T; ++t) mt.re[t] = 0;
        mt.re[T] = 1;
        MTab* d_mt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(d_mt, &mt, sizeof mt, cudaMemcpyHostToDevice));
        SPtr hs[2];
        hs[0].Kpool = d_ring, hs[0].ring = W;
        hs[1].Kpool = d_ring1, hs[1].ring = W;
        SPtr* d_sp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(d_sp, hs, sizeof hs, cudaMemcpyHostToDevice));
        float* sc_m = dalloc<float>((size_t) (T + T2) * SCS);
        int* pl_m = dalloc<int>((size_t) (T + T2) * QSA_PL);
        int* pln_m = dalloc<int>(T + T2);
        int Trow = T + T2;
        int* d_Trow = dalloc<int>(1);
        CUCHECK(cudaMemcpy(d_Trow, &Trow, 4, cudaMemcpyHostToDevice));
        k_idx_score_w<true><<<dim3(qsa_ring_tiles(W), 2), 256, (size_t) TMAX * IDX_H * IDX_D * 4>>>(d_iq2, nullptr, d_pos, sc_m, SCS,
                                                                                                        d_Trow, nullptr, d_mt, d_sp, W);
        k_idx_sel<true><<<Trow, 1024>>>(sc_m, SCS, d_pos, pl_m, pln_m, d_Trow, 0, 0, d_mt, 0, W);
        CUCHECK(cudaDeviceSynchronize());
        auto sm = dcopy(sc_m, (size_t) (T + T2) * SCS);
        auto lm = dcopy(pl_m, (size_t) (T + T2) * QSA_PL), lnm = dcopy(pln_m, T + T2);
        // row 0..T-1 vs slot 0's earlier ring scores; row T vs a single-slot ring run at r1 with iq row
        for (int t = 0; t < T; ++t) {
            const int r = r0 + t, blo = h_blo(r, W), nv = (r + 1) >> 2;
            for (int j = blo; j < nv; ++j) {
                const uint32_t a = *(const uint32_t*) &sm[(size_t) t * SCS + j];
                const uint32_t b = *(const uint32_t*) &sr[(size_t) t * SCS + j];
                if (a != b) { CHECK(a == b); break; }
            }
            for (int i = 0; i < ln[(size_t) t]; ++i) CHECK(lm[(size_t) t * QSA_PL + i] == l[(size_t) t * QSA_PL + i]);
            CHECK(lnm[(size_t) t] == ln[(size_t) t]);
        }
        {
            float *s1 = dalloc<float>(SCS);
            int *p1 = dalloc<int>(QSA_PL), *n1 = dalloc<int>(1);
            float* iq1 = dalloc<float>(IDX_H * IDX_D);
            CUCHECK(cudaMemcpy(iq1, d_iq2 + (size_t) T * IDX_H * IDX_D, IDX_H * IDX_D * 4, cudaMemcpyDeviceToDevice));
            int* dp1 = dalloc<int>(1);
            CUCHECK(cudaMemcpy(dp1, &r1, 4, cudaMemcpyHostToDevice));
            CUCHECK(cudaMemcpy(d_T, &T2, 4, cudaMemcpyHostToDevice));
            k_idx_score_w<<<dim3(qsa_ring_tiles(W)), 256, (size_t) T2 * IDX_H * IDX_D * 4>>>(iq1, d_ring1, dp1, s1, SCS, d_T, nullptr, nullptr, nullptr, W);
            k_idx_sel<<<1, 1024>>>(s1, SCS, dp1, p1, n1, d_T, 0, 0, nullptr, 0, W);
            CUCHECK(cudaDeviceSynchronize());
            auto sb = dcopy(s1, SCS);
            for (int j = h_blo(r1, W); j < (r1 + 1) >> 2; ++j) {
                const uint32_t a = *(const uint32_t*) &sb[(size_t) j];
                const uint32_t b = *(const uint32_t*) &sm[(size_t) T * SCS + j];
                if (a != b) { CHECK(a == b); break; }
            }
            auto pp = dcopy(p1, QSA_PL), nn = dcopy(n1, 1);
            CHECK(nn[0] == lnm[(size_t) T]);
            for (int i = 0; i < nn[0]; ++i) CHECK(pp[(size_t) i] == lm[(size_t) T * QSA_PL + i]);
            cf(s1); cf(p1); cf(n1); cf(iq1); cf(dp1);
        }
        cf(d_ring1); cf(d_iq2); cf(d_mt); cf(d_sp);
        cf(sc_m); cf(pl_m); cf(pln_m); cf(d_Trow);
    }
    cf(d_lin); cf(d_ring); cf(d_iq); cf(sc_l); cf(sc_r);
    cf(d_pos); cf(d_T); cf(pl); cf(pln);
}

// ------------------------------------------------------------------ attention kernels
static bool part_equal(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&a[i], &b[i], 4) != 0) return false;
    }
    return true;
}
static const int LKVROWS = 8400;

// fills a ring / linear context pair for a list of true positions: ring cells get row `pos` (cell 0 always garbage: position 0 is
// never written by the MTP layer); the linear rows get them, row 0 zero. seed a per-position offset for variety.
static void fill_context(__half* rK, __half* rV, __half* lK, __half* lV, const std::vector<int>& pos, int seed = 0) {
    k_fill_kv<<<1, 256>>>(rK, rV, 0, 99999, 77);   // stale cell 0 (position 0's cell, or 2*W's)
    for (int p : pos) {
        if (p <= 0) continue;
        fill_kv_row(rK, rV, (int) h_pos_cell(p), p, seed);
        if (lK) fill_kv_row(lK, lV, p, p, seed);
    }
}
__global__ void k_zero_kv_row(__half* K, __half* V, int row) {
    const int i = threadIdx.x;
    if (i >= 256) return;
    if (c_kv8) kv_q8_store(kv_row(K, (size_t) row), kv_row(V, (size_t) row), nullptr, nullptr, i, 0.f, 0.f);
    else {
        ((__half*) kv_row(K, (size_t) row))[i] = __float2half_rn(0.f);
        ((__half*) kv_row(V, (size_t) row))[i] = __float2half_rn(0.f);
    }
}
static void zero_kv_row(__half* K, __half* V, int row) { k_zero_kv_row<<<1, 256>>>(K, V, row); }

static std::vector<float> make_qkv(int T, int seed = 0) {
    std::vector<float> q((size_t) T * 4608);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < 8; ++h) {
            for (int d = 0; d < 256; ++d) {
                q[(size_t) t * 4608 + h * 512 + d] = std::sin((float) (t * 7 + h * 13 + d + seed) * 0.031f) * 1.7f;
                q[(size_t) t * 4608 + h * 512 + 256 + d] = std::cos((float) (t * 3 + h * 5 + d + seed) * 0.017f) * 0.9f;
            }
        }
    return q;
}

// ring vs linear parts and outputs for one attention setup. lists[t]: token t's sparse list (empty: dense).
static void check_attn_case(const char* name, int r0, int T, const std::vector<std::vector<int>>& lists,
                            const std::vector<int>& pos_data, int seed = 0) {
    // pos_data: true positions to fill (ring cell 0 stays garbage; linear row 0 is zeroed)
    const bool any_sparse = !lists.empty();
    const int* dpl = nullptr;
    int* dpl_d = nullptr, *dpln_d = nullptr;
    std::vector<int> pl_all((size_t) T * QSA_PL), pln_all((size_t) T, 0);
    if (any_sparse) {
        for (int t = 0; t < T; ++t) {
            const std::vector<int>& li = lists[(size_t) t];
            CHECK(li.size() <= QSA_PL);
            pln_all[(size_t) t] = (int) li.size();
            for (size_t i = 0; i < li.size(); ++i) pl_all[(size_t) t * QSA_PL + i] = li[i];
        }
        dpl_d = dalloc<int>(pl_all.size());
        hcopy(dpl_d, pl_all);
        dpln_d = dalloc<int>(pln_all.size());
        hcopy(dpln_d, pln_all);
        dpl = dpl_d;
    }
    __half *rK = dalloc<__half>((size_t) CELLS * kv_row_hs()), *rV = dalloc<__half>((size_t) CELLS * kv_row_hs());
    __half *lK = dalloc<__half>((size_t) LKVROWS * kv_row_hs()), *lV = dalloc<__half>((size_t) LKVROWS * kv_row_hs());
    fill_context(rK, rV, lK, lV, pos_data, seed);
    zero_kv_row(lK, lV, 0);
    std::vector<float> qkv = make_qkv(T, seed);
    float *dq_r = dalloc<float>(qkv.size()), *dq_l = dalloc<float>(qkv.size());
    hcopy(dq_r, qkv), hcopy(dq_l, qkv);
    int *dpos = dalloc<int>(1), *dT = dalloc<int>(1);
    CUCHECK(cudaMemcpy(dpos, &r0, 4, cudaMemcpyHostToDevice));
    CUCHECK(cudaMemcpy(dT, &T, 4, cudaMemcpyHostToDevice));
    const size_t partn = (size_t) T * ATT_G * 8 * 258, outn = (size_t) T * 2048;
    float *pr_f = dalloc<float>(partn), *pl_f = dalloc<float>(partn), *pr_t = dalloc<float>(partn), *pl_t = dalloc<float>(partn),
          *pr_p = dalloc<float>(partn), *pl_p = dalloc<float>(partn);
    float *out_r = dalloc<float>(outn), *out_l = dalloc<float>(outn);
    KvTier kr{}, kl{};
    kr.ring = W;
    // k_w_attn3<false>, f16 and int8
    k_w_attn3<false><<<dim3(ATT_G, T), 256>>>(dq_r, rK, rV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pr_f, dT, kr);
    k_w_attn3<false><<<dim3(ATT_G, T), 256>>>(dq_l, lK, lV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pl_f, dT, kl);
    // k_w_attn3c and output
    k_w_attn3c<false><<<dim3(8, T), 256>>>(pr_f, ATT_G, dpos, dpl, dpln_d, dq_r, out_r, dT);
    k_w_attn3c<false><<<dim3(8, T), 256>>>(pl_f, ATT_G, dpos, dpl, dpln_d, dq_l, out_l, dT);
    CUCHECK(cudaDeviceSynchronize());
    auto a = dcopy(pr_f, partn), b = dcopy(pl_f, partn);
    if (!part_equal(a, b, partn)) { std::printf("FAIL attn3<false> parts ring != linear (%s)\n", name); ++g_fails; }
    auto oa = dcopy(out_r, outn), ob = dcopy(out_l, outn);
    if (!part_equal(oa, ob, outn)) { std::printf("FAIL attn3c out ring != linear (%s)\n", name); ++g_fails; }
    if (!kv_int8()) {
        // k_w_attn3<true> (f16 K/V staged as f16)
        k_w_attn3<true><<<dim3(ATT_G, T), 256>>>(dq_r, rK, rV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pr_t, dT, kr);
        k_w_attn3<true><<<dim3(ATT_G, T), 256>>>(dq_l, lK, lV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pl_t, dT, kl);
        // k_w_attn3p<false> (a3p's path for f16 K/V)
        k_w_attn3p<false><<<dim3(ATT_G, T), 256>>>(dq_r, rK, rV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pr_p, dT, kr);
        k_w_attn3p<false><<<dim3(ATT_G, T), 256>>>(dq_l, lK, lV, dpos, dpl, dpln_d, QSA_PL, 1.f / 16.f, pl_p, dT, kl);
        CUCHECK(cudaDeviceSynchronize());
        auto c = dcopy(pr_t, partn), d = dcopy(pl_t, partn);
        if (!part_equal(c, d, partn)) { std::printf("FAIL attn3<true> parts ring != linear (%s)\n", name); ++g_fails; }
        auto e = dcopy(pr_p, partn), f = dcopy(pl_p, partn);
        if (!part_equal(e, f, partn)) { std::printf("FAIL attn3p<false> parts ring != linear (%s)\n", name); ++g_fails; }
    }
    cf(dpl_d); cf(dpln_d);
    cf(rK); cf(rV); cf(lK); cf(lV);
    cf(dq_r); cf(dq_l); cf(dpos); cf(dT);
    cf(pr_f); cf(pl_f); cf(pr_t); cf(pl_t); cf(pr_p);
        cf(pl_p); cf(out_r); cf(out_l);
}

static void test_attention() {
    // dense early position (r = 100 < QSA_LONG): positions 0 .. r, position 0 zero even with cell 0 garbage
    {
        std::vector<int> pos;
        for (int p = 1; p <= 100; ++p) pos.push_back(p);
        check_attn_case("dense r100", 100, 1, {}, pos, 1);
    }
    // sparse, early (blo 0: block 0 selectable, so position 0 is in the list; no wrap): r = 3000, live blocks 0 .. 749
    {
        const int r = 3000, blo = h_blo(r, W), nv = (r + 1) >> 2;
        CHECK(blo == 0 && nv == 750);
        std::vector<int> plist;
        // take block 0 and every other block up to the tail
        for (int j = 0; j < nv; j += 2)
            for (int m = 0; m < 4; ++m) plist.push_back(4 * j + m);
        const int ntail = (r + 1) & 3;
        for (int i = 0; i < ntail; ++i) plist.push_back(r - ntail + 1 + i);
        CHECK(plist.size() <= QSA_PL);
        std::vector<int> pos;
        for (int p = 1; p <= r; ++p) pos.push_back(p);
        check_attn_case("sparse r3000", r, 1, {plist}, pos, 2);
    }
    // sparse, long across the physical wrap: r = 8206 (blo 1028, oldest position 4112; cells 4112..8191 then 0..14)
    {
        const int r = 8206, blo = h_blo(r, W), nv = (r + 1) >> 2;
        CHECK(blo == 1028 && nv == 2051);
        std::vector<int> plist;
        for (int j = blo; j < nv; j += 3)
            for (int m = 0; m < 4; ++m) plist.push_back(4 * j + m);
        const int ntail = (r + 1) & 3;
        for (int i = 0; i < ntail; ++i) plist.push_back(r - ntail + 1 + i);
        CHECK(plist.size() <= QSA_PL);
        std::vector<int> pos;
        for (int i = 0; i < (int) plist.size(); ++i)
            if (plist[i] >= 1) pos.push_back(plist[i]);
        // also a multi-token window over the wrap, same list for 3 tokens (positions r, r+1, r+2)
        std::vector<int> posm = pos;
        posm.push_back(r + 1);
        posm.push_back(r + 2);
        check_attn_case("sparse r8206", r, 1, {plist}, pos, 3);
        // multi-token window whose later positions are already written into the ring when the earlier ones attend (doubled cells keep
        // them from overwriting the oldest live positions: r + 2 = 8208 would share position 4112's cell in a single-window ring)
        {
            std::vector<int> l0 = plist, l1 = plist, l2 = plist;
            l1.push_back(r + 1);
            l2.push_back(r + 1), l2.push_back(r + 2);
            check_attn_case("sparse wrap T3", r, 3, {l0, l1, l2}, posm, 4);
        }
    }
    // k_w_attn_prep ring cells: T positions across the physical wrap, K/V rows equal to the linear prep's at the true positions
    {
        const int p0 = 8188, T = 8;
        std::vector<float> qkv = make_qkv(T, 5);
        __half *rK = dalloc<__half>((size_t) CELLS * kv_row_hs()), *rV = dalloc<__half>((size_t) CELLS * kv_row_hs());
        __half *lK = dalloc<__half>((size_t) LKVROWS * kv_row_hs()), *lV = dalloc<__half>((size_t) LKVROWS * kv_row_hs());
        k_fill_half<<<64, 256>>>(rK, (size_t) CELLS * kv_row_hs(), 7.f);
        k_fill_half<<<64, 256>>>(rV, (size_t) CELLS * kv_row_hs(), 7.f);
        float *dr = dalloc<float>(qkv.size()), *dl = dalloc<float>(qkv.size());
        hcopy(dr, qkv), hcopy(dl, qkv);
        std::vector<float> qn(256, 0.02f), kn(256, 0.03f);
        float *dqn = dalloc<float>(256), *dkn = dalloc<float>(256);
        hcopy(dqn, qn), hcopy(dkn, kn);
        int *dpos = dalloc<int>(1), *dT = dalloc<int>(1);
        CUCHECK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &T, 4, cudaMemcpyHostToDevice));
        KvTier kr{}, kl{};
        kr.ring = W;
        k_w_attn_prep<<<dim3(9, T), 256>>>(dr, dqn, dkn, rK, rV, dpos, 1e7f, 1e-6f, dT, kr);
        k_w_attn_prep<<<dim3(9, T), 256>>>(dl, dqn, dkn, lK, lV, dpos, 1e7f, 1e-6f, dT, kl);
        CUCHECK(cudaDeviceSynchronize());
        const size_t rb = kv_row_bytes_h();
        const std::vector<uint8_t> rr[2] = {dcopy((const uint8_t*) rK, (size_t) CELLS * rb), dcopy((const uint8_t*) rV, (size_t) CELLS * rb)};
        const std::vector<uint8_t> ll[2] = {dcopy((const uint8_t*) lK, (size_t) LKVROWS * rb), dcopy((const uint8_t*) lV, (size_t) LKVROWS * rb)};
        for (int kv = 0; kv < 2; ++kv)
            for (int t = 0; t < T; ++t) {
                const int p = p0 + t;
                const size_t ro = h_pos_cell(p) * rb, lo = (size_t) p * rb;
                for (size_t i = 0; i < rb; ++i) {
                    if (rr[kv][ro + i] != ll[kv][lo + i]) { CHECK(rr[kv][ro + i] == ll[kv][lo + i]); break; }
                }
            }
        cf(rK); cf(rV); cf(lK); cf(lV);
        cf(dr); cf(dl); cf(dqn); cf(dkn);
        cf(dpos); cf(dT);
    }
    // MS attention: two slots at different dense positions with their own K/V rings; compare the rows with single-slot runs
    {
        const int r_a = 100, r_b = 50;
        __half *rKa = dalloc<__half>((size_t) CELLS * kv_row_hs()), *rVa = dalloc<__half>((size_t) CELLS * kv_row_hs());
        __half *rKb = dalloc<__half>((size_t) CELLS * kv_row_hs()), *rVb = dalloc<__half>((size_t) CELLS * kv_row_hs());
        std::vector<int> pa, pb;
        for (int p = 1; p <= r_a; ++p) pa.push_back(p);
        for (int p = 1; p <= r_b; ++p) pb.push_back(p);
        fill_context(rKa, rVa, nullptr, nullptr, pa, 11);
        fill_context(rKb, rVb, nullptr, nullptr, pb, 12);
        std::vector<float> qkv = make_qkv(2, 6);
        float *dr = dalloc<float>(qkv.size());
        hcopy(dr, qkv);
        int *dpos = dalloc<int>(1), *dT = dalloc<int>(1);
        int posa = r_a, posb = r_b;
        int Trow = 2;
        CUCHECK(cudaMemcpy(dpos, &posa, 4, cudaMemcpyHostToDevice));
        CUCHECK(cudaMemcpy(dT, &Trow, 4, cudaMemcpyHostToDevice));
        MTab mt;
        std::memset(&mt, 0, sizeof mt);
        mt.n = 2, mt.r0 = 0, mt.p0 = 0;
        mt.slot[0] = 0, mt.o[0] = 0, mt.r[0] = 1, mt.pos[0] = r_a;
        mt.slot[1] = 1, mt.o[1] = 1, mt.r[1] = 1, mt.pos[1] = r_b;
        mt.re[0] = 0, mt.re[1] = 1;
        MTab* dmt = dalloc<MTab>(1);
        CUCHECK(cudaMemcpy(dmt, &mt, sizeof mt, cudaMemcpyHostToDevice));
        SPtr hs[2];
        hs[0].Kc = rKa, hs[0].Vc = rVa, hs[0].ring = W;
        hs[1].Kc = rKb, hs[1].Vc = rVb, hs[1].ring = W;
        SPtr* dsp = dalloc<SPtr>(2);
        CUCHECK(cudaMemcpy(dsp, hs, sizeof hs, cudaMemcpyHostToDevice));
        const size_t partn = (size_t) 2 * ATT_G * 8 * 258;
        float *pm = dalloc<float>(partn), *p1a = dalloc<float>(partn), *p1b = dalloc<float>(partn);
        float *om = dalloc<float>((size_t) 2 * 2048), *o1 = dalloc<float>((size_t) 2048);
        KvTier kr{};
        kr.ring = W;
        k_w_attn3<false, true><<<dim3(ATT_G, 2), 256>>>(dr, nullptr, nullptr, dpos, nullptr, nullptr, QSA_PL, 1.f / 16.f, pm, dT, kr, dmt, dsp);
        k_w_attn3c<true><<<dim3(8, 2), 256>>>(pm, ATT_G, dpos, nullptr, nullptr, dr, om, dT, dmt);
        k_w_attn3<false><<<dim3(ATT_G, 1), 256>>>(dr, rKa, rVa, dpos, nullptr, nullptr, QSA_PL, 1.f / 16.f, p1a, dT, kr);
        k_w_attn3c<false><<<dim3(8, 1), 256>>>(p1a, ATT_G, dpos, nullptr, nullptr, dr, o1, dT);
        CUCHECK(cudaDeviceSynchronize());
        auto a1 = dcopy(p1a, partn / 2), oa1 = dcopy(o1, 2048);
        CUCHECK(cudaMemcpy(dpos, &posb, 4, cudaMemcpyHostToDevice));
        k_w_attn3<false><<<dim3(ATT_G, 1), 256>>>(dr + 4608, rKb, rVb, dpos, nullptr, nullptr, QSA_PL, 1.f / 16.f, p1b, dT, kr);
        k_w_attn3c<false><<<dim3(8, 1), 256>>>(p1b, ATT_G, dpos, nullptr, nullptr, dr + 4608, o1, dT);
        CUCHECK(cudaDeviceSynchronize());
        auto b1 = dcopy(p1b, partn / 2), ob1 = dcopy(o1, 2048);
        auto mm = dcopy(pm, partn), omm = dcopy(om, (size_t) 2 * 2048);
        const size_t rowp = (size_t) ATT_G * 8 * 258;
        CHECK(part_equal(std::vector<float>(mm.begin(), mm.begin() + rowp), a1, rowp));
        CHECK(part_equal(std::vector<float>(mm.begin() + rowp, mm.begin() + 2 * rowp), b1, rowp));
        CHECK(part_equal(std::vector<float>(omm.begin(), omm.begin() + 2048), oa1, 2048));
        CHECK(part_equal(std::vector<float>(omm.begin() + 2048, omm.end()), ob1, 2048));
        cf(rKa); cf(rVa); cf(rKb); cf(rVb);
        cf(dr); cf(dpos); cf(dT);
        cf(dmt); cf(dsp); cf(pm); cf(p1a); cf(p1b);
        cf(om); cf(o1);
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "int8") setenv("Q4E_KV_INT8", "1", 1);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("FAIL: no CUDA device; the ring kernels were not tested\n");
        return 1;
    }
    CUCHECK(cudaSetDevice(0));
    CUCHECK(kv_int8_set_device());
    test_host_helpers();
    test_idx_kp();
    CUCHECK(cudaDeviceSynchronize());
    test_idx_score_sel();
    CUCHECK(cudaDeviceSynchronize());
    test_attention();
    CUCHECK(cudaDeviceSynchronize());
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(le));
        ++g_fails;
    }
    std::printf("%s: %d failure(s), K/V %s, ring window %d (%d cells)\n", g_fails ? "FAIL" : "ok", g_fails, kv_int8() ? "int8" : "f16", W, CELLS);
    return g_fails ? 1 : 0;
}
