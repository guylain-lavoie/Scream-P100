// test_iq_dec32.cu: numerical checks for q4e's IQ / K-quant decoders.
//
// Plain nvcc executable (no pytest). Build from the repo root with your CUDA 12.x toolkit and host compiler;
// Q4E_TITAN is required because iq_dec32 and the q4e_pf.cuh/q4e_win.cuh helpers are compiled under it. Use
// -arch=sm_60 (P100) or -arch=sm_61 (Titan Xp, GTX 1080 Ti):
//
//   CUDA=/path/to/cuda CXX=g++-13
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_iq_dec32.cu -o /tmp/test_iq_dec32
//   /tmp/test_iq_dec32
//
// Covers: iq_dec32 vs iq_dec (random packed superblocks of every IQ type), fixed analytical reference vectors (all-zero
// packed superblocks with known table entries), edge f16 scales d (0, negative, smallest subnormal, linearity),
// kq_dec32 / kq_dot / Q6_KX (padded vs unpadded superblocks, kq_dot vs an independent host Q6_K reference), and the
// production repack functions (raw GGUF superblocks -> card layout -> inverse mapping round-trip).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/q4e_pf.cuh"
#include "../src/q4e_repack.cuh"

using namespace q4e;
using namespace q4e::pf;
#define CK(x) do { cudaError_t e_=(x); if(e_!=cudaSuccess){ printf("CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e_)); exit(1);} } while(0)

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fails; } } while (0)

static uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
static void wr16(uint8_t* p, uint16_t v) { p[0] = (uint8_t) (v & 0xFF); p[1] = (uint8_t) (v >> 8); }
static float half_bits_f32(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

// simpler: one thread per j,h that copies arrays
template <int TY>
__global__ void k_cmp(const uint8_t* sb, float* d32, float* d16) {
    if (threadIdx.x != 0) return;
    for (int j = 0; j < 4; ++j) for (int h = 0; h < 2; ++h) {
        Raw r; iq_load<TY>(sb, j, r);
        float o32[32]; iq_dec32<TY>(r, j, h, o32);
        uint4 u[4]; iq_dec<TY>(r, j, h, u);
        const uint32_t* uw = (const uint32_t*) u;
        for (int i = 0; i < 32; ++i) {
            const float2 f = __half22float2(u2h(uw[i >> 1]));
            int base = (j * 2 + h) * 32 + i;
            d32[base] = o32[i];
            d16[base] = (i & 1) ? f.y : f.x;
        }
    }
}

template <int TY>
bool run(const char* name, std::mt19937& rng, uint8_t* dsb, float* dd32, float* dd16) {
    int sb_sz = iq_sb_bytes(TY);
    std::vector<uint8_t> hsb(sb_sz);
    bool ok = true;
    for (int trial = 0; trial < 40; ++trial) {
        for (auto& x : hsb) x = (uint8_t) rng();
        auto setd = [&](int off) { hsb[off] = 0x00; hsb[off + 1] = 0x30; }; // 0.125
        switch (TY) {
            case T_IQ4_XS: setd(0); break;
            case T_IQ3_S: setd(IQ3S_D); break;
            case T_IQ3_XXS: setd(96); break;
            case T_IQ2_XXS: setd(64); break;
            case T_IQ2_XS: setd(72); break;
            case T_IQ2_S: setd(80); break;
            case T_IQ1_M: for (int jj = 0; jj < 4; ++jj) setd(16 * jj + 14); break;
        }
        CK(cudaMemcpy(dsb, hsb.data(), sb_sz, cudaMemcpyHostToDevice));
        k_cmp<TY><<<1, 1>>>(dsb, dd32, dd16);
        CK(cudaDeviceSynchronize());
        std::vector<float> h32(256), h16(256);
        CK(cudaMemcpy(h32.data(), dd32, 256 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h16.data(), dd16, 256 * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 256; ++i) {
            float a = h32[i], b = h16[i];
            if (!std::isfinite(a) || !std::isfinite(b)) { printf("%s trial %d i %d nonfinite %g %g\n", name, trial, i, a, b); ok = false; break; }
            float diff = std::fabs(a - b), tol = 0.0025f * std::fabs(a) + 0.0025f;
            if (diff > tol) { printf("%s trial %d i %d (j=%d h=%d k=%d) a=%g b=%g diff=%g\n", name, trial, i, i/64, (i/32)&1, i&31, a, b, diff); ok = false; break; }
        }
        if (!ok) break;
    }
    printf("%s: %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;
    return ok;
}

// ---------------------------------------------------------------- fixed analytical reference vectors
// One all-zero packed superblock (except d = 1.0 and, for IQ3_S, the scale bytes) gives a known constant value from the
// first entry of each ggml table / LUT: an independent reference for the packed layouts, not just iq_dec32 vs iq_dec.
template <int TY>
static void golden_case(const char* name, std::vector<uint8_t> hsb, float expect, uint8_t* dsb, float* dd32, float* dd16) {
    CHECK((int) hsb.size() == iq_sb_bytes(TY));
    CK(cudaMemcpy(dsb, hsb.data(), hsb.size(), cudaMemcpyHostToDevice));
    k_cmp<TY><<<1, 1>>>(dsb, dd32, dd16);
    CK(cudaDeviceSynchronize());
    std::vector<float> h32(256), h16(256);
    CK(cudaMemcpy(h32.data(), dd32, 256 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h16.data(), dd16, 256 * 4, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < 256; ++i) {
        if (h32[i] != expect || h16[i] != expect) {
            printf("%s golden i %d: iq_dec32 %g iq_dec %g expected %g\n", name, i, h32[i], h16[i], expect);
            ok = false;
            ++g_fails;
            break;
        }
    }
    printf("%s golden: %s\n", name, ok ? "ok" : "FAIL");
}

static void test_golden(uint8_t* dsb, float* dd32, float* dd16) {
    {
        std::vector<uint8_t> b(IQ4XS_SB, 0);
        wr16(b.data(), 0x3C00);   // d = 1.0; scales = 0 -> (0 - 32) * d = -32; LUT[0] = -127 -> 4064
        golden_case<T_IQ4_XS>("IQ4_XS", b, 4064.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ3S_SB, 0);
        for (int i = 0; i < 4; ++i) b[IQ3S_SC + i] = 0x11;   // both 4-bit scales = 1 -> d * (1 + 2) = 3
        wr16(b.data() + IQ3S_D, 0x3C00);
        golden_case<T_IQ3_S>("IQ3_S", b, 3.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ3XXS_SB, 0);
        wr16(b.data() + 96, 0x3C00);   // grid[0] = 0x04040404 (4) * 0.25 = 1
        golden_case<T_IQ3_XXS>("IQ3_XXS", b, 1.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ2XXS_SB, 0);
        wr16(b.data() + 64, 0x3C00);   // grid[0] = 8 * 0.125 = 1
        golden_case<T_IQ2_XXS>("IQ2_XXS", b, 1.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ2XS_SB, 0);
        wr16(b.data() + 72, 0x3C00);   // grid[0] = 8 * 0.125 = 1
        golden_case<T_IQ2_XS>("IQ2_XS", b, 1.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ2S_SB, 0);
        wr16(b.data() + 80, 0x3C00);   // grid[0] = 8 * 0.125 = 1
        golden_case<T_IQ2_S>("IQ2_S", b, 1.f, dsb, dd32, dd16);
    }
    {
        std::vector<uint8_t> b(IQ1M_SB, 0);
        for (int q = 0; q < 4; ++q) wr16(b.data() + 16 * q + 14, 0x3C00);   // g_iq1s_grid_gpu[0] = 0 -> (-1 + 0.125) * 1
        golden_case<T_IQ1_M>("IQ1_M", b, -0.875f, dsb, dd32, dd16);
    }
}

// ---------------------------------------------------------------- edge f16 scales (0, negative, subnormal, linearity)
template <int TY>
static bool run_edges(const char* name, std::mt19937& rng, uint8_t* dsb, float* dd32, float* dd16) {
    const int sb_sz = iq_sb_bytes(TY);
    std::vector<int> doffs;
    switch (TY) {
        case T_IQ4_XS: doffs = {0}; break;
        case T_IQ3_S: doffs = {IQ3S_D}; break;
        case T_IQ3_XXS: doffs = {96}; break;
        case T_IQ2_XXS: doffs = {64}; break;
        case T_IQ2_XS: doffs = {72}; break;
        case T_IQ2_S: doffs = {80}; break;
        case T_IQ1_M: for (int q = 0; q < 4; ++q) doffs.push_back(16 * q + 14); break;
    }
    auto dec_with_d = [&](std::vector<uint8_t> b, uint16_t dbits, std::vector<float>& out) {
        for (int o : doffs) wr16(b.data() + o, dbits);
        CK(cudaMemcpy(dsb, b.data(), sb_sz, cudaMemcpyHostToDevice));
        k_cmp<TY><<<1, 1>>>(dsb, dd32, dd16);
        CK(cudaDeviceSynchronize());
        out.assign(256, 0.f);
        CK(cudaMemcpy(out.data(), dd32, 256 * 4, cudaMemcpyDeviceToHost));
    };
    bool ok = true;
    std::vector<uint8_t> hsb(sb_sz);
    for (int trial = 0; trial < 4; ++trial) {
        for (auto& x : hsb) x = (uint8_t) rng();
        std::vector<float> zero, pos, neg, one, sub;
        dec_with_d(hsb, 0x0000, zero);
        dec_with_d(hsb, 0x3000, pos);   // +0.125
        dec_with_d(hsb, 0xB000, neg);   // -0.125
        dec_with_d(hsb, 0x3C00, one);   // +1.0
        dec_with_d(hsb, 0x0001, sub);   // smallest positive f16 subnormal 2^-24
        bool any_sub = false;
        for (int i = 0; i < 256; ++i) {
            if (!std::isfinite(zero[i]) || !std::isfinite(pos[i]) || !std::isfinite(neg[i]) || !std::isfinite(one[i]) || !std::isfinite(sub[i])) ok = false;
            if (zero[i] != 0.f) ok = false;
            if (neg[i] != -pos[i]) ok = false;
            if (sub[i] != one[i] * std::ldexp(1.f, -24)) ok = false;
            if (sub[i] != 0.f) any_sub = true;
        }
        if (!any_sub) ok = false;
        if (!ok) break;
    }
    printf("%s edge d: %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;
    return ok;
}

// ---------------------------------------------------------------- kq_dec32 / kq_dot / Q6_KX
// independent Q6_K dequant (ggml block_q6_K layout, 210-byte superblock, padded here to 224)
static void ref_q6k(const uint8_t* b, float y[256]) {
    const float d = half_bits_f32(rd16(b + 208));
    for (int n2 = 0; n2 < 2; ++n2) {
        const uint8_t* ql = b + 64 * n2;
        const uint8_t* qh = b + 128 + 32 * n2;
        const int8_t* sc = (const int8_t*) (b + 192 + 8 * n2);
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[128 * n2 + l] = d * sc[is] * q1;
            y[128 * n2 + 32 + l] = d * sc[is + 2] * q2;
            y[128 * n2 + 64 + l] = d * sc[is + 4] * q3;
            y[128 * n2 + 96 + l] = d * sc[is + 6] * q4;
        }
    }
}

// pf kq_load + kq_dec32 for Q6_K (padded row) and Q6_KX (unpadded + d apart), 8 superblocks x 4 quarters x 2 halves x 32
__global__ void k_pf_q6_dec(const uint8_t* rowpad, const uint8_t* rowkx, float* outp, float* outx, int* ptr_ok) {
    if (threadIdx.x != 0) return;
    int ok = 1;
    for (int sb = 0; sb < 8; ++sb) {
        const uint8_t* dq = q6x_dgu(rowkx + (size_t) sb * Q6X_SB, sb);
        if (dq != rowkx + 8 * Q6X_SB + 2 * sb) ok = 0;
        for (int q = 0; q < 4; ++q) {
            const int k0 = sb * 256 + 64 * q;
            for (int h = 0; h < 2; ++h) {
                const int base = ((sb * 4 + q) * 2 + h) * 32;
                Raw rp, rx;
                q4e::pf::kq_load<T_Q6_K>(rowpad, k0, h, rp, nullptr);
                q4e::pf::kq_dec32<T_Q6_K>(rp, k0, h, outp + base);
                q4e::pf::kq_load<T_Q6_KX>(rowkx, k0, h, rx, dq);
                q4e::pf::kq_dec32<T_Q6_KX>(rx, k0, h, outx + base);
            }
        }
    }
    ptr_ok[0] = ok;
}

// win kq_load + kq_dot for Q6_K (padded sb) and Q6_KX (unpadded sb + d apart), one superblock; xpieces: 4 quarters x 64 floats
template <int TY>
__global__ void k_kq_q6_dot(const uint8_t* sbp, const uint8_t* dq, const float* xpieces, float* out) {
    if (threadIdx.x != 0) return;
    for (int q = 0; q < 4; ++q) {
        KQ<TY> r;
        q4e::kq_load<TY>(sbp, q, r, dq);
        out[q] = q4e::kq_dot<TY>(r, q, xpieces + 64 * q, 0.f, 0.f);
    }
}

static void test_q6k() {
    const int nsb = 8;
    std::mt19937 rng(4242);
    std::vector<uint8_t> pad((size_t) nsb * Q6K_SB, 0), kx((size_t) nsb * Q6X_SB + 2 * nsb, 0);
    for (int sb = 0; sb < nsb; ++sb) {
        uint8_t* p = pad.data() + (size_t) sb * Q6K_SB;
        for (int i = 0; i < 208; ++i) p[i] = (uint8_t) rng();
        // keep scales small int8 in [-8, 7]
        for (int i = 192; i < 208; ++i) p[i] = (uint8_t) (int8_t) ((int) (rng() % 16) - 8);
        const uint16_t d = (uint16_t) (0x3000 + (rng() % 8) * 0x0400);   // positive normal f16 values
        wr16(p + 208, d);
        std::memcpy(kx.data() + (size_t) sb * Q6X_SB, p, Q6X_SB);
        wr16(kx.data() + (size_t) nsb * Q6X_SB + 2 * sb, d);
    }
    uint8_t *dpad = nullptr, *dkx = nullptr;
    float *outp = nullptr, *outx = nullptr;
    int* dptr = nullptr;
    const int nvals = nsb * 4 * 2 * 32;
    CK(cudaMalloc(&dpad, pad.size()));
    CK(cudaMalloc(&dkx, kx.size()));
    CK(cudaMalloc(&outp, nvals * sizeof(float)));
    CK(cudaMalloc(&outx, nvals * sizeof(float)));
    CK(cudaMalloc(&dptr, sizeof(int)));
    CK(cudaMemcpy(dpad, pad.data(), pad.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkx, kx.data(), kx.size(), cudaMemcpyHostToDevice));
    k_pf_q6_dec<<<1, 1>>>(dpad, dkx, outp, outx, dptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> hp(nvals), hx(nvals);
    int ptr_ok = 0;
    CK(cudaMemcpy(hp.data(), outp, nvals * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hx.data(), outx, nvals * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ptr_ok, dptr, sizeof(int), cudaMemcpyDeviceToHost));
    bool ok = ptr_ok == 1;
    for (int i = 0; i < nvals; ++i)
        if (!(hp[i] == hx[i]) || !std::isfinite(hp[i])) { ok = false; break; }
    // also check non-trivial values and a known constant: set d=0 on one block later? (edge handled for IQ types)
    bool any_nz = false;
    for (float v : hp) any_nz |= v != 0.f;
    ok = ok && any_nz;
    printf("Q6_K/Q6_KX kq_dec32: %s\n", ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;

    // kq_dot vs host reference from ref_q6k; Q6_K and Q6_KX must produce identical numbers
    std::vector<float> xp(4 * 64);
    for (auto& v : xp) v = ((float) (rng() % 2001) - 1000.f) * 0.002f;
    float *dxp = nullptr, *ddk = nullptr, *ddx = nullptr;
    CK(cudaMalloc(&dxp, xp.size() * sizeof(float)));
    CK(cudaMalloc(&ddk, 4 * sizeof(float)));
    CK(cudaMalloc(&ddx, 4 * sizeof(float)));
    CK(cudaMemcpy(dxp, xp.data(), xp.size() * sizeof(float), cudaMemcpyHostToDevice));
    bool dok = true, anyref = false;
    for (int sb = 0; sb < nsb; ++sb) {
        float refy[256];
        ref_q6k(pad.data() + (size_t) sb * Q6K_SB, refy);
        const uint8_t* dqx = kx.data() + (size_t) nsb * Q6X_SB + 2 * sb;
        uint8_t* ddq = nullptr;
        CK(cudaMalloc(&ddq, 2));
        CK(cudaMemcpy(ddq, dqx, 2, cudaMemcpyHostToDevice));
        k_kq_q6_dot<T_Q6_K><<<1, 1>>>(dpad + (size_t) sb * Q6K_SB, nullptr, dxp, ddk);
        k_kq_q6_dot<T_Q6_KX><<<1, 1>>>(dkx + (size_t) sb * Q6X_SB, ddq, dxp, ddx);
        CK(cudaDeviceSynchronize());
        float hk[4], hx4[4];
        CK(cudaMemcpy(hk, ddk, 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hx4, ddx, 4 * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaFree(ddq));
        for (int q = 0; q < 4; ++q) {
            const int n = q >> 1, o = q & 1;
            const int cA = 128 * n + 32 * o, cB = 128 * n + 64 + 32 * o;
            double exp = 0.0;
            for (int l = 0; l < 32; ++l) {
                exp += (double) refy[cA + l] * xp[64 * q + l];
                exp += (double) refy[cB + l] * xp[64 * q + 32 + l];
            }
            const float e = (float) exp;
            const float tol = 1e-4f * std::fabs(e) + 1e-3f;
            if (std::fabs(hk[q] - e) > tol) {
                printf("kq_dot Q6_K sb %d q %d: got %g want %g\n", sb, q, hk[q], e);
                dok = false;
            }
            if (hk[q] != hx4[q]) {
                printf("kq_dot Q6_KX differs sb %d q %d: %g vs %g\n", sb, q, hk[q], hx4[q]);
                dok = false;
            }
            if (hk[q] != 0.f) anyref = true;
        }
    }
    dok = dok && anyref;
    printf("Q6_K/Q6_KX kq_dot: %s\n", dok ? "ok" : "FAIL");
    if (!dok) ++g_fails;
    cudaFree(dpad), cudaFree(dkx), cudaFree(outp), cudaFree(outx), cudaFree(dptr);
    cudaFree(dxp), cudaFree(ddk), cudaFree(ddx);
}

// ---------------------------------------------------------------- repack round-trip
static std::vector<uint8_t> unpack_iq3s(const std::vector<uint8_t>& p) {
    const size_t n = p.size() / IQ3S_SB;
    std::vector<uint8_t> raw(n * 110, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* d = p.data() + i * IQ3S_SB;
        uint8_t* s = raw.data() + i * 110;
        std::memcpy(s + 0, d + IQ3S_D, 2);
        std::memcpy(s + 2, d + IQ3S_QS, 64);
        std::memcpy(s + 66, d + IQ3S_QH, 8);
        std::memcpy(s + 74, d + IQ3S_SG, 32);
        std::memcpy(s + 106, d + IQ3S_SC, 4);
        for (int j = 110; j < IQ3S_SB; ++j) CHECK(d[j] == 0);
    }
    return raw;
}
static std::vector<uint8_t> unpack_iq(int ty, const std::vector<uint8_t>& p) {
    const int sb = iq_sb_bytes(ty);
    const size_t n = p.size() / sb;
    const int raws = ty == T_IQ3_XXS ? 98 : ty == T_IQ2_XXS ? 66 : ty == T_IQ2_XS ? 74 : ty == T_IQ2_S ? 82 : 56;
    std::vector<uint8_t> raw(n * raws, 0);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* o = p.data() + i * sb;
        uint8_t* s = raw.data() + i * raws;
        if (ty == T_IQ1_M) {
            uint16_t d16 = rd16(o + 14);
            for (int q = 0; q < 4; ++q) {
                const uint8_t* r = o + 16 * q;
                CHECK(rd16(r + 14) == d16);
                std::memcpy(s + 8 * q, r, 8);
                std::memcpy(s + 32 + 4 * q, r + 8, 4);
                const uint16_t scq = rd16(r + 12) & 0x0FFF;
                wr16(s + 48 + 2 * q, (uint16_t) (scq | (((d16 >> (4 * q)) & 0xF) << 12)));
            }
        } else if (ty == T_IQ3_XXS) {
            wr16(s, rd16(o + 96));
            std::memcpy(s + 2, o, 64);
            std::memcpy(s + 66, o + 64, 32);
        } else if (ty == T_IQ2_XXS) {
            wr16(s, rd16(o + 64));
            std::memcpy(s + 2, o, 64);
        } else if (ty == T_IQ2_XS) {
            wr16(s, rd16(o + 72));
            std::memcpy(s + 2, o, 64);
            std::memcpy(s + 66, o + 64, 8);
        } else {   // IQ2_S
            wr16(s, rd16(o + 80));
            for (int q = 0; q < 4; ++q) {
                const uint8_t* r = o + 16 * q;
                std::memcpy(s + 2 + 8 * q, r, 4);
                std::memcpy(s + 2 + 8 * q + 4, r + 4, 4);
                std::memcpy(s + 34 + 8 * q, r + 8, 4);
                std::memcpy(s + 34 + 8 * q + 4, r + 12, 4);
            }
            std::memcpy(s + 66, o + 64, 8);
            std::memcpy(s + 74, o + 72, 8);
        }
    }
    return raw;
}

static void test_repack() {
    std::mt19937 rng(777);
    bool ok = true;
    {
        std::vector<uint8_t> raw(3 * 110);
        for (auto& x : raw) x = (uint8_t) rng();
        auto p = repack_iq3s(raw);
        ok = ok && p.size() == (size_t) 3 * IQ3S_SB && unpack_iq3s(p) == raw;
        bool threw = false;
        try { repack_iq3s(std::vector<uint8_t>(111)); } catch (const std::exception&) { threw = true; }
        ok = ok && threw;
    }
    for (int ty : {T_IQ3_XXS, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ1_M}) {
        const int raws = ty == T_IQ3_XXS ? 98 : ty == T_IQ2_XXS ? 66 : ty == T_IQ2_XS ? 74 : ty == T_IQ2_S ? 82 : 56;
        std::vector<uint8_t> raw(2 * raws);
        for (auto& x : raw) x = (uint8_t) rng();
        auto p = repack_iq(ty, raw);
        if (p.size() != (size_t) 2 * iq_sb_bytes(ty) || unpack_iq(ty, p) != raw) ok = false;
        bool threw = false;
        try { repack_iq(ty, std::vector<uint8_t>(raws + 1)); } catch (const std::exception&) { threw = true; }
        ok = ok && threw;
    }
    bool threw = false;
    try { repack_iq(T_IQ3_S, std::vector<uint8_t>(110)); } catch (const std::exception&) { threw = true; }
    ok = ok && threw;
    printf("repack round-trip: %s\n", ok ? "ok" : "FAIL");
    if (!ok) ++g_fails;
}

int main() {
    if (std::getenv("Q4E_TEST_NO_GPU") || cudaFree(0) != cudaSuccess) { printf("test_iq_dec32: no GPU, skipped\n"); return 0; }
    uint8_t* dsb; float *dd32, *dd16;
    CK(cudaMalloc(&dsb, 300)); CK(cudaMalloc(&dd32, 256*4)); CK(cudaMalloc(&dd16, 256*4));
    std::mt19937 rng(12345);
    bool ok = true;
    ok &= run<T_IQ4_XS>("IQ4_XS", rng, dsb, dd32, dd16);
    ok &= run<T_IQ3_S>("IQ3_S", rng, dsb, dd32, dd16);
    ok &= run<T_IQ3_XXS>("IQ3_XXS", rng, dsb, dd32, dd16);
    ok &= run<T_IQ2_XXS>("IQ2_XXS", rng, dsb, dd32, dd16);
    ok &= run<T_IQ2_XS>("IQ2_XS", rng, dsb, dd32, dd16);
    ok &= run<T_IQ2_S>("IQ2_S", rng, dsb, dd32, dd16);
    ok &= run<T_IQ1_M>("IQ1_M", rng, dsb, dd32, dd16);
    test_golden(dsb, dd32, dd16);
    ok &= run_edges<T_IQ4_XS>("IQ4_XS", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ3_S>("IQ3_S", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ3_XXS>("IQ3_XXS", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ2_XXS>("IQ2_XXS", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ2_XS>("IQ2_XS", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ2_S>("IQ2_S", rng, dsb, dd32, dd16);
    ok &= run_edges<T_IQ1_M>("IQ1_M", rng, dsb, dd32, dd16);
    test_q6k();
    test_repack();
    printf("%s\n", (ok && g_fails == 0) ? "test_iq_dec32: all passed" : "test_iq_dec32: FAILED");
    return (ok && g_fails == 0) ? 0 : 1;
}
