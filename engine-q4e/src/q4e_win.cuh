// q4e_win.cuh: q4e's window kernels (4 Dec 2026): up to TMAX tokens through a layer at once, for drafts (the model's MTP and
// prompt lookup, checked in one window) and for reading a prompt a window at a time. The weights are read once a window; the
// tokens' vectors go through shared memory in chunks of 512 columns. The window's size T and first position are in device memory,
// so one CUDA graph serves every T <= TMAX. Every sum is f32; a token's sums run in the same order as in the single-token kernels'
// lanes, the lanes' partial sums may be added in another order.
#pragma once
#include "q4e_fast.cuh"
#ifdef F6_TS
__device__ unsigned long long g_f6_ts[16];
#define F6_MARK(i) do { if (blockIdx.x == 0 && threadIdx.x == 0) { unsigned long long _t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(_t)); g_f6_ts[i] = _t; } } while (0)
#else
#define F6_MARK(i) do {} while (0)
#endif

namespace q4e {

constexpr int TMAX = 16, KC = 512;

// images (7 Dec): token ids at or above IMAGE_TOK are image cells (Strata's ids: IMAGE_TOK | the picture's hash). With an image in
// the conversation its rotary positions are a table: int32 [cells][3] (t, h, w), pair p of a rotation takes stream p % 3 (sections
// 11/11/10 interleaved: llama.cpp's IMROPE); text t = h = w, an image's cell (x, y) t = p, h = p + y, w = p + x, the text after it
// from p + max(nx, ny). Off (no image, every other slot): a cell's position is the cell, the same values as before the table
#ifndef Q4E_IMAGE_TOK
#define Q4E_IMAGE_TOK
constexpr int IMAGE_TOK = 1 << 30;
#endif
struct RotTab {
    int on;
    const int* tab;
};
__constant__ RotTab c_rot;   // engine slot 0's (the one-conversation graphs); the slots' windows take SPtr::rtab
__device__ __forceinline__ const int* rot_tab() { return c_rot.on ? c_rot.tab : nullptr; }
__device__ __forceinline__ int rot_pos(int cell, int pair, const int* rt) { return rt ? rt[(size_t) cell * 3 + pair % 3] : cell; }

// Y[t][r] (+)= scale * W[r] . X[t] for Q8_0 rows (values and scales apart), t < T; a block of 8 warps, RPW rows a warp.
// VPL values a lane a chunk (16: chunks of 512 columns; 8: K = 256). gs: per-token gate logits (Y += sigmoid(gs[t * gstride]) ...)
template <int RPW, int VPL, int TT = TMAX>
__global__ void __launch_bounds__(256) k_bq8(const int8_t* __restrict__ q, const __half* __restrict__ d, int K, const float* __restrict__ X, int ldx,
                                             float* __restrict__ Y, int ldy, int M, const int* __restrict__ pT, float scale, int acc,
                                             const float* __restrict__ gs, int gstride, int ldw = 0, size_t ysplit = 0) {
    constexpr int CH = 32 * VPL;   // columns a chunk
    // x staged with 4 pad floats after every 32 (as k_gq8's: a lane's VPL columns read without bank conflicts; 5 Dec, the same bits)
    constexpr int CHP = CH + CH / 8;
    __shared__ __align__(16) float xs[TT * CHP];
    const int T = pT[0];
    // a column split (blockIdx.y): part y takes columns y K .. y K + K - 1 of rows ldw long and writes Y + y ysplit
    if (!ldw) ldw = K;
    q += (size_t) blockIdx.y * K;
    d += (size_t) blockIdx.y * (K >> 5);
    X += (size_t) blockIdx.y * K;
    Y += (size_t) blockIdx.y * ysplit;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float a[RPW][TT];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
    for (int c0 = 0; c0 < K; c0 += CH) {
        __syncthreads();
#pragma unroll
        for (int e0 = 0; e0 < TT * CH / 4; e0 += 256) {
            const int e = e0 + threadIdx.x;
            if (e < T * CH / 4) {
                const int t = e / (CH / 4), c = 4 * (e % (CH / 4));
                *(float4*) (xs + t * CHP + c + 4 * (c >> 5)) = *(const float4*) (X + (size_t) t * ldx + c0 + c);
            }
        }
        __syncthreads();
        // the warp's RPW rows' weights for this chunk in registers, then each token's x read once for all of them
        float wf[RPW][VPL], sc[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(blockIdx.x * 8 * RPW + i * 8 + warp, M - 1);
            const int8_t* qr = q + (size_t) r * ldw + c0 + VPL * lane;
            int wv[VPL / 4];
            if constexpr (VPL == 16) {
                const int4 w4 = __ldg((const int4*) qr);
                wv[0] = w4.x, wv[1] = w4.y, wv[2] = w4.z, wv[3] = w4.w;
            } else {
                const int2 w2 = __ldg((const int2*) qr);
                wv[0] = w2.x, wv[1] = w2.y;
            }
#pragma unroll
            for (int u = 0; u < VPL / 4; ++u) {   // exact, without I2F (u8x4 / s8x4 in q4e_kern.cuh)
                const float4 f = s8x4((uint32_t) wv[u]);
                wf[i][4 * u] = f.x, wf[i][4 * u + 1] = f.y, wf[i][4 * u + 2] = f.z, wf[i][4 * u + 3] = f.w;
            }
            sc[i] = __half2float(d[(size_t) r * (ldw >> 5) + ((c0 + VPL * lane) >> 5)]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float xv[VPL];
#pragma unroll
            for (int v = 0; v < VPL; v += 4) *(float4*) &xv[v] = *(const float4*) (xs + t * CHP + VPL * lane + 4 * ((VPL * lane) >> 5) + v);
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                float s = 0.f;
#pragma unroll
                for (int v = 0; v < VPL; ++v) s += wf[i][v] * xv[v];
                a[i][t] += sc[i] * s;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = blockIdx.x * 8 * RPW + i * 8 + warp;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float s = warp_sum(a[i][t]);
            if (lane == 0 && r < M) {
                const float g = gs ? sigm(gs[t * gstride]) : 1.f;
                float* y = Y + (size_t) t * ldy + r;
                *y = (acc ? *y : 0.f) + g * scale * s;
            }
        }
    }
}

// the small windows (T <= TS) have a graph each, their kernels know T at compile time; k_gq8, k_hcA and k_router (a window's x
// whole in shared memory) take T <= TG
constexpr int TS = 16, TG = 5;   // TS: every window size has its own graph (4 Dec 23:40: 8 -> 16)

// k_bq8's sums (the same bits) for a window of exactly TT tokens, KK columns: x staged once a block with 4 pad floats after every
// 32 (conflict-free 16-byte reads of a lane's 16 columns), each warp takes RPW whole rows at a time with all their 16-byte loads
// issued at once; the grid may be smaller than the rows (the warps loop). Dynamic shared memory: TT * (KK + KK / 8) floats.
// WPB (8 Dec, Q4E_ON=gq8w): warps a block; 16 for T >= 3, where x leaves room for one or two blocks an SM (T 4: 37 KB, 8 warps)
// and the warps wait on their rows. A row is still one warp's, its sums the same
template <int RPW, int KK, int TT, bool ZG = false, int WPB = 8>
__global__ void __launch_bounds__(WPB * 32) k_gq8(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X, int ldx,
                                             float* __restrict__ Y, int ldy, int M, float scale, int acc, const float* __restrict__ gs,
                                             int gstride, int ldw = 0, size_t ysplit = 0) {
    constexpr int NC = KK / 512, KP = KK + KK / 8;
    extern __shared__ float xs[];
    if (!ldw) ldw = KK;
    if constexpr (ZG) {   // token group blockIdx.z (6 Dec, gq8z): tokens z TT .. z TT + TT - 1 of the window
        X += (size_t) blockIdx.z * TT * ldx;
        Y += (size_t) blockIdx.z * TT * ldy;
        if (gs) gs += (size_t) blockIdx.z * TT * gstride;
    }
    q += (size_t) blockIdx.y * KK;
    d += (size_t) blockIdx.y * (KK >> 5);
    X += (size_t) blockIdx.y * KK;
    Y += (size_t) blockIdx.y * ysplit;
    for (int e = threadIdx.x; e < TT * KK / 4; e += WPB * 32) {
        const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
        *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = *(const float4*) (X + (size_t) t * ldx + c);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r0 = (blockIdx.x * WPB + warp) * RPW; r0 < M; r0 += gridDim.x * WPB * RPW) {
        int4 w[RPW][NC];
        float sc[RPW][NC];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(r0 + i, M - 1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                w[i][j] = __ldg((const int4*) (q + (size_t) r * ldw + 512 * j + 16 * lane));
                sc[i][j] = __half2float(d[(size_t) r * (ldw >> 5) + 16 * j + (lane >> 1)]);
            }
        }
        float a[RPW][TT];
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float wf[RPW][16];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const uint32_t u[4] = {(uint32_t) w[i][j].x, (uint32_t) w[i][j].y, (uint32_t) w[i][j].z, (uint32_t) w[i][j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4(u[k]);
                    wf[i][4 * k] = f.x, wf[i][4 * k + 1] = f.y, wf[i][4 * k + 2] = f.z, wf[i][4 * k + 3] = f.w;
                }
            }
            const float* xb = xs + 512 * j + 16 * lane + 4 * (16 * j + (lane >> 1));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xv[16];
#pragma unroll
                for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + t * KP + v);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; ++v) s += wf[i][v] * xv[v];
                    a[i][t] += sc[i][j] * s;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = r0 + i;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum(a[i][t]);
                if (lane == 0 && r < M) {
                    const float g = gs ? sigm(gs[t * gstride]) : 1.f;
                    float* y = Y + (size_t) t * ldy + r;
                    *y = (acc ? *y : 0.f) + g * scale * s;
                }
            }
        }
    }
}

// k_gq8's sums, chunk-outer with x in a packed, conflict-free shared layout (16 Dec, finding 5): the same rows, loads and
// accumulation order as k_gq8 (the same bits). A row of X is 512 float4 groups mapped by gq8_swz, a permutation of bits 0..2
// (no padding: TT * KK floats, T 4 32 KB, so three 256-thread or two 384-thread blocks fit an SM). Each warp takes RPW rows a
// chunk at a time, loading its int4 weights and scales for that chunk only (4 chunks of 512 columns), converting them once
// and reading each token's 16 x floats once for all RPW rows; the row groups are spread over the warps as
// warp * gridDim.x + blockIdx.x so the blocks that do one more loop iteration are spread evenly over the SMs. The chunk loop
// is not unrolled (16 Dec): each call runs after other kernels and fetches the kernel's code cold, and the 4x smaller body
// runs faster there than the unrolled one. Dynamic shared memory: TT * KK floats. Register bound MINB keeps the occupancy.
__device__ __forceinline__ int gq8_swz(int g) {
    return (g & ~7) | (g & 4) | ((g ^ (g >> 4)) & 1) | ((((g >> 1) ^ (g >> 3)) & 1) << 1);
}
template <int RPW, int KK, int TT, int WPB, int MINB = 1, bool ZG = false>
__global__ void __launch_bounds__(WPB * 32, MINB) k_gq8r(const int8_t* __restrict__ q, const __half* __restrict__ d, const float* __restrict__ X,
                                                         int ldx, float* __restrict__ Y, int ldy, int M, float scale, int acc,
                                                         const float* __restrict__ gs, int gstride) {
    static_assert(KK == 2048, "k_gq8r: the swizzled X layout is for 2048 columns");
    constexpr int NC = KK / 512;
    extern __shared__ float xs[];
    if constexpr (ZG) {
        X += (size_t) blockIdx.z * TT * ldx;
        Y += (size_t) blockIdx.z * TT * ldy;
        if (gs) gs += (size_t) blockIdx.z * TT * gstride;
    }
    for (int e = threadIdx.x; e < TT * 512; e += WPB * 32) {
        const int t = e >> 9, f = e & 511;
        *(float4*) (xs + t * KK + 4 * gq8_swz(f)) = *(const float4*) (X + (size_t) t * ldx + 4 * f);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lb = 4 * (lane & 1) | ((lane >> 2) & 1) | (((lane >> 1) & 1) << 1);
    for (int rg = warp * gridDim.x + blockIdx.x; rg * RPW < M; rg += gridDim.x * WPB) {
        const int r0 = rg * RPW;
        float a[RPW][TT];
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
        int rows[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) rows[i] = min(r0 + i, M - 1);
#pragma unroll 1
        for (int j = 0; j < NC; ++j) {
            int4 w[RPW];
            float sc[RPW];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                w[i] = __ldg((const int4*) (q + (size_t) rows[i] * KK + 512 * j + 16 * lane));
                sc[i] = __half2float(d[(size_t) rows[i] * (KK >> 5) + 16 * j + (lane >> 1)]);
            }
            float wf[RPW][16];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const uint32_t u[4] = {(uint32_t) w[i].x, (uint32_t) w[i].y, (uint32_t) w[i].z, (uint32_t) w[i].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4(u[k]);
                    wf[i][4 * k] = f.x, wf[i][4 * k + 1] = f.y, wf[i][4 * k + 2] = f.z, wf[i][4 * k + 3] = f.w;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xv[16];
                const float* xb = xs + t * KK + 512 * j + 32 * (lane >> 1);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const float4 v = *(const float4*) (xb + ((4 * lb) ^ (4 * q4)));
                    xv[4 * q4] = v.x, xv[4 * q4 + 1] = v.y, xv[4 * q4 + 2] = v.z, xv[4 * q4 + 3] = v.w;
                }
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; ++v) s += wf[i][v] * xv[v];
                    a[i][t] += sc[i] * s;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = r0 + i;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum(a[i][t]);
                if (lane == 0 && r < M) {
                    const float g = gs ? sigm(gs[t * gstride]) : 1.f;
                    float* y = Y + (size_t) t * ldy + r;
                    *y = (acc ? *y : 0.f) + g * scale * s;
                }
            }
        }
    }
}

// k_bf32 for BF16 rows (PLE's key and value, 5 Dec): the same f32 values (a bf16 is the high half of its f32) and the same sums,
// half the bytes
template <int RPW, int TT = TMAX>
__global__ void __launch_bounds__(256) k_bbf16(const uint16_t* __restrict__ W, int K, const float* __restrict__ X, int ldx, float* __restrict__ Y,
                                               int ldy, int M, const int* __restrict__ pT) {
    __shared__ float xs[TT * KC];
    const int T = pT[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float a[RPW][TT];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
    for (int c0 = 0; c0 < K; c0 += KC) {
        __syncthreads();
#pragma unroll
        for (int e0 = 0; e0 < TT * KC / 4; e0 += 256) {
            const int e = e0 + threadIdx.x;
            if (e < T * KC / 4) ((float4*) xs)[e] = *(const float4*) (X + (size_t) (e / (KC / 4)) * ldx + c0 + 4 * (e % (KC / 4)));
        }
        __syncthreads();
        float4 wv[RPW][4];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(blockIdx.x * 8 * RPW + i * 8 + warp, M - 1);
            const uint2* w = (const uint2*) (W + (size_t) r * K + c0);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint2 b = __ldg(w + 32 * u + lane);
                wv[i][u] = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16),
                                       __uint_as_float(b.y & 0xFFFF0000u));
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float4 x0[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xs + t * KC + 128 * u + 4 * lane);
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < 4; ++u) s += wv[i][u].x * x0[u].x + wv[i][u].y * x0[u].y + wv[i][u].z * x0[u].z + wv[i][u].w * x0[u].w;
                a[i][t] += s;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = blockIdx.x * 8 * RPW + i * 8 + warp;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float s = warp_sum(a[i][t]);
            if (lane == 0 && r < M) Y[(size_t) t * ldy + r] = s;
        }
    }
}

// Y[t][r] = W[r] . X[t] for F32 rows (the router), chunks of 512, 4 values a lane twice
template <int RPW, int TT = TMAX>
__global__ void __launch_bounds__(256) k_bf32(const float* __restrict__ W, int K, const float* __restrict__ X, int ldx, float* __restrict__ Y, int ldy,
                                              int M, const int* __restrict__ pT) {
    __shared__ float xs[TT * KC];
    const int T = pT[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float a[RPW][TT];
#pragma unroll
    for (int i = 0; i < RPW; ++i)
#pragma unroll
        for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
    for (int c0 = 0; c0 < K; c0 += KC) {
        __syncthreads();
#pragma unroll
        for (int e0 = 0; e0 < TT * KC / 4; e0 += 256) {
            const int e = e0 + threadIdx.x;
            if (e < T * KC / 4) ((float4*) xs)[e] = *(const float4*) (X + (size_t) (e / (KC / 4)) * ldx + c0 + 4 * (e % (KC / 4)));
        }
        __syncthreads();
        float4 wv[RPW][4];   // a chunk of 512: four float4 a lane a row, kept while every token's x is read once
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(blockIdx.x * 8 * RPW + i * 8 + warp, M - 1);
            const float4* w = (const float4*) (W + (size_t) r * K + c0);
#pragma unroll
            for (int u = 0; u < 4; ++u) wv[i][u] = __ldg(w + 32 * u + lane);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float4 x0[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xs + t * KC + 128 * u + 4 * lane);
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < 4; ++u) s += wv[i][u].x * x0[u].x + wv[i][u].y * x0[u].y + wv[i][u].z * x0[u].z + wv[i][u].w * x0[u].w;
                a[i][t] += s;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = blockIdx.x * 8 * RPW + i * 8 + warp;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            const float s = warp_sum(a[i][t]);
            if (lane == 0 && r < M) Y[(size_t) t * ldy + r] = s;
        }
    }
}

// the router for a window of exactly TT tokens (k_bf32 + k_route3, the same bits): x staged once a block, a warp a row of 2048
// F32 with all its 16 float4 loads at once; the block that finishes last (cnt) picks each token's 8 experts, a warp a token
// (WPB warps a block, a row each; x staged with all its float4 loads in flight)
// B16 (8 Dec, Q4E_ON=rbf): W the rows' high halves (BF16), loaded only when every F32 of the router is a BF16 (its low halves 0):
// the same values in the same places, half the bytes
__device__ __forceinline__ float4 bf4(uint2 b) {
    return make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u));
}
template <int TT, int WPB = 4, bool B16 = false>
__global__ void __launch_bounds__(WPB * 32) k_router(const float* __restrict__ W, const float* __restrict__ X, int ldx, float* Y, int ldy, int M,
                                                     unsigned* cnt, int* __restrict__ sel, float* __restrict__ wsel) {
    constexpr int KK = 2048, NT = WPB * 32, NE = TT * KK / 4;
    __shared__ float xs[TT * KK];
    __shared__ bool last;
#pragma unroll
    for (int j = 0; j < (NE + NT - 1) / NT; ++j) {
        const int e = threadIdx.x + j * NT;
        if (e < NE) {
            const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
            *(float4*) (xs + t * KK + c) = *(const float4*) (X + (size_t) t * ldx + c);
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * WPB + warp;
    if (r < M) {
        const float4* w = (const float4*) (W + (size_t) r * KK);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        // 16 Dec (I-cache): one chunk at a time in a runtime loop (a quarter of the unrolled body: 21 KB -> ~8 KB at T 4; the same
        // chunk sums in the same order, a chunk's 16 float4 loaded as before)
#pragma unroll 1
        for (int c = 0; c < KK / KC; ++c) {
            float4 wv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) wv[u] = B16 ? bf4(__ldg((const uint2*) W + (size_t) r * (KK / 4) + (KC / 4) * c + 32 * u + lane))
                                      : __ldg(w + (KC / 4) * c + 32 * u + lane);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float4 x0[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xs + t * KK + KC * c + 128 * u + 4 * lane);
                float s = 0.f;
#pragma unroll
                for (int u = 0; u < 4; ++u) s += wv[u].x * x0[u].x + wv[u].y * x0[u].y + wv[u].z * x0[u].z + wv[u].w * x0[u].w;
                a[t] += s;
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(a[t]);
            if (lane == 0) Y[(size_t) t * ldy + r] = s;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = warp; t < TT; t += WPB) {   // k_route3's picks
        const float* lg = Y + (size_t) t * ldy;
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __ldcg(lg + lane + 32 * j);
            mx = fmaxf(mx, v[j]);
        }
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        float pk[8];
        int ik[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = -1.f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
            }
            pk[k] = bv;
            ik[k] = bi;
            if ((bi & 31) == lane) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j == (bi >> 5)) v[j] = -1.f;
            }
        }
        if (lane == 0) {
            float ws = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws += pk[k];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sel[t * 8 + k] = ik[k];
                wsel[t * 8 + k] = pk[k] / ws;
            }
        }
    }
    if (threadIdx.x == 0) *cnt = 0;
}

// the router for the windows of TG + 1 .. TS tokens (6 Dec): k_bf32<1, TT>'s sums (x in chunks of 512: TT x 8 KB does not fit) and,
// in the block that finishes last, k_router's picks (k_route3's): one launch instead of two, the same bits. Blocks of 8 warps, a row
// a warp
template <int TT>
__global__ void __launch_bounds__(256) k_routerP(const float* __restrict__ W, const float* __restrict__ X, int ldx, float* Y, int ldy, int M,
                                                 unsigned* cnt, int* __restrict__ sel, float* __restrict__ wsel) {
    constexpr int KK = 2048;
    __shared__ float xs[TT * KC];
    __shared__ bool last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = min(blockIdx.x * 8 + warp, M - 1);
    float a[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) a[t] = 0.f;
    for (int c0 = 0; c0 < KK; c0 += KC) {
        __syncthreads();
#pragma unroll
        for (int e0 = 0; e0 < TT * KC / 4; e0 += 256) {
            const int e = e0 + threadIdx.x;
            if (e < TT * KC / 4) ((float4*) xs)[e] = *(const float4*) (X + (size_t) (e / (KC / 4)) * ldx + c0 + 4 * (e % (KC / 4)));
        }
        __syncthreads();
        float4 wv[4];
        const float4* w = (const float4*) (W + (size_t) r * KK + c0);
#pragma unroll
        for (int u = 0; u < 4; ++u) wv[u] = __ldg(w + 32 * u + lane);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float4 x0[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xs + t * KC + 128 * u + 4 * lane);
            float s = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) s += wv[u].x * x0[u].x + wv[u].y * x0[u].y + wv[u].z * x0[u].z + wv[u].w * x0[u].w;
            a[t] += s;
        }
    }
    {
        const int rr = blockIdx.x * 8 + warp;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float s = warp_sum(a[t]);
            if (lane == 0 && rr < M) Y[(size_t) t * ldy + rr] = s;
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = warp; t < TT; t += 8) {   // k_route3's picks (k_router's)
        const float* lg = Y + (size_t) t * ldy;
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __ldcg(lg + lane + 32 * j);
            mx = fmaxf(mx, v[j]);
        }
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        float pk[8];
        int ik[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = -1.f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
            }
            pk[k] = bv;
            ik[k] = bi;
            if ((bi & 31) == lane) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j == (bi >> 5)) v[j] = -1.f;
            }
        }
        if (lane == 0) {
            float ws = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws += pk[k];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sel[t * 8 + k] = ik[k];
                wsel[t * 8 + k] = pk[k] / ws;
            }
        }
    }
    if (threadIdx.x == 0) *cnt = 0;
}

// the router and the shared expert's gate|up + swiglu in one kernel for a window of exactly TT tokens (k_router<TT, 8> + k_gq8<1,
// 2048, TT> + k_w_swiglu, the same bits; no second stream): blocks 0 .. RB - 1 are k_router's (RB of them count for its last
// block), the others take the shared rows, a warp gate row i and up row FFH + i with k_gq8's sums, then h[t][i] = silu(gate) up.
// Dynamic shared memory: TT x (2048 + 256) floats (the router's x unpadded, the shared rows' padded as k_gq8's).
// RPB: the router's rows a block, 8 (a warp a row) or 4 (a warp pair a row: the first warp's chunks 0, 1, the second goes on from
// its sums with chunks 2, 3: the same sum; after JahadTK's FNX_RR_RQ1, TK-P100)
template <int TT, int RPB = 8, bool B16 = false>
__global__ void __launch_bounds__(256) k_router_sh(const float* __restrict__ W, const float* __restrict__ X, int ldx, float* Y, int ldy, int M,
                                                    unsigned* cnt, int* __restrict__ sel, float* __restrict__ wsel, int RB,
                                                    const int8_t* __restrict__ q, const __half* __restrict__ d, int ffh, float* __restrict__ hsh) {
    constexpr int KK = 2048, NT = 256, NE = TT * KK / 4, KP = KK + KK / 8, NC = KK / 512;
    static_assert(!B16 || RPB == 8, "k_router_sh: BF16 rows a warp a row only");
    extern __shared__ float xsd[];
    __shared__ bool last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((int) blockIdx.x >= RB) {   // the shared expert: k_gq8<1, 2048, TT>'s staging and sums for rows i and ffh + i
#pragma unroll
        for (int j = 0; j < (NE + NT - 1) / NT; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
                *(float4*) (xsd + t * KP + c + 4 * (c >> 5)) = *(const float4*) (X + (size_t) t * ldx + c);
            }
        }
        __syncthreads();
        const int i = (blockIdx.x - RB) * 8 + warp;
        if (i >= ffh) return;
        float a[2][TT];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[g][t] = 0.f;
        // 16 Dec (I-cache): one 512-column block at a time in a runtime loop (a quarter of the unrolled body; the same sums in the
        // same block order)
#pragma unroll 1
        for (int j = 0; j < NC; ++j) {
            int4 w[2];
            float sc[2];
            float wf[2][16];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int r = i + g * ffh;
                w[g] = __ldg((const int4*) (q + (size_t) r * KK + 512 * j + 16 * lane));
                sc[g] = __half2float(d[(size_t) r * (KK >> 5) + 16 * j + (lane >> 1)]);
                const uint32_t u[4] = {(uint32_t) w[g].x, (uint32_t) w[g].y, (uint32_t) w[g].z, (uint32_t) w[g].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4(u[k]);
                    wf[g][4 * k] = f.x, wf[g][4 * k + 1] = f.y, wf[g][4 * k + 2] = f.z, wf[g][4 * k + 3] = f.w;
                }
            }
            const float* xb = xsd + 512 * j + 16 * lane + 4 * (16 * j + (lane >> 1));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xv[16];
#pragma unroll
                for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + t * KP + v);
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    float s = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; ++v) s += wf[g][v] * xv[v];
                    a[g][t] += sc[g] * s;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float sg = warp_sum(a[0][t]), su = warp_sum(a[1][t]);
            if (lane == 0) {
                const float gv = 0.f + 1.f * 1.f * sg, uv = 0.f + 1.f * 1.f * su;   // k_gq8's y (g 1, scale 1, no acc)
                hsh[t * ffh + i] = silu(gv) * uv;
            }
        }
        return;
    }
    // the router: k_router<TT, 8>'s blocks
#pragma unroll
    for (int j = 0; j < (NE + NT - 1) / NT; ++j) {
        const int e = threadIdx.x + j * NT;
        if (e < NE) {
            const int t = e / (KK / 4), c = 4 * (e % (KK / 4));
            *(float4*) (xsd + t * KK + c) = *(const float4*) (X + (size_t) t * ldx + c);
        }
    }
    __syncthreads();
    if constexpr (RPB == 8) {
        const int r = blockIdx.x * 8 + warp;
        if (r < M) {
            const float4* w = (const float4*) (W + (size_t) r * KK);
            float a[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = 0.f;
#pragma unroll 1
            for (int c = 0; c < KK / KC; ++c) {   // (16 Dec, I-cache: runtime chunk loop, k_router's)
                float4 wv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) wv[u] = B16 ? bf4(__ldg((const uint2*) W + (size_t) r * (KK / 4) + (KC / 4) * c + 32 * u + lane))
                                          : __ldg(w + (KC / 4) * c + 32 * u + lane);
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float4 x0[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xsd + t * KK + KC * c + 128 * u + 4 * lane);
                    float s = 0.f;
#pragma unroll
                    for (int u = 0; u < 4; ++u) s += wv[u].x * x0[u].x + wv[u].y * x0[u].y + wv[u].z * x0[u].z + wv[u].w * x0[u].w;
                    a[t] += s;
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum(a[t]);
                if (lane == 0) Y[(size_t) t * ldy + r] = s;
            }
        }
    } else {   // a warp pair a row: warp 2q takes chunks 0, 1, warp 2q + 1 chunks 2, 3 and goes on from the first's lane sums
        constexpr int HK = KK / KC / 2;
        __shared__ float pa[4][TT][32];
        const int q2 = warp >> 1, hf = warp & 1, r = blockIdx.x * 4 + q2;
        float4 wv[HK][4];
        if (r < M) {
            const float4* w = (const float4*) (W + (size_t) r * KK);
#pragma unroll
            for (int c = 0; c < HK; ++c)
#pragma unroll
                for (int u = 0; u < 4; ++u) wv[c][u] = __ldg(w + (KC / 4) * (c + HK * hf) + 32 * u + lane);
        }
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        auto chunks = [&] {
#pragma unroll
            for (int c = 0; c < HK; ++c)
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float4 x0[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) x0[u] = *(const float4*) (xsd + t * KK + KC * (c + HK * hf) + 128 * u + 4 * lane);
                    float s = 0.f;
#pragma unroll
                    for (int u = 0; u < 4; ++u) s += wv[c][u].x * x0[u].x + wv[c][u].y * x0[u].y + wv[c][u].z * x0[u].z + wv[c][u].w * x0[u].w;
                    a[t] += s;
                }
        };
        if (hf == 0 && r < M) {
            chunks();
#pragma unroll
            for (int t = 0; t < TT; ++t) pa[q2][t][lane] = a[t];
        }
        __syncthreads();
        if (hf == 1 && r < M) {
#pragma unroll
            for (int t = 0; t < TT; ++t) a[t] = pa[q2][t][lane];
            chunks();
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float s = warp_sum(a[t]);
                if (lane == 0) Y[(size_t) t * ldy + r] = s;
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == (unsigned) RB - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = warp; t < TT; t += 8) {   // k_route3's picks
        const float* lg = Y + (size_t) t * ldy;
        float v[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __ldcg(lg + lane + 32 * j);
            mx = fmaxf(mx, v[j]);
        }
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = __expf(v[j] - mx);
            s += v[j];
        }
        s = warp_sum(s);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] /= s;
        float pk[8];
        int ik[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = -1.f;
            int bi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (v[j] > bv) bv = v[j], bi = lane + 32 * j;
            for (int o = 16; o; o >>= 1) {
                const float v2 = __shfl_xor_sync(0xffffffffu, bv, o);
                const int i2 = __shfl_xor_sync(0xffffffffu, bi, o);
                if (v2 > bv || (v2 == bv && i2 < bi)) bv = v2, bi = i2;
            }
            pk[k] = bv;
            ik[k] = bi;
            if ((bi & 31) == lane) {
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (j == (bi >> 5)) v[j] = -1.f;
            }
        }
        if (lane == 0) {
            float ws = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) ws += pk[k];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sel[t * 8 + k] = ik[k];
                wsel[t * 8 + k] = pk[k] / ws;
            }
        }
    }
    if (threadIdx.x == 0) *cnt = 0;
}

// Y[t][r] = W[r] . X[t] for K-quant rows (the output head): a chunk of 512 columns is 2 superblocks; lane = row-in-4 * 8 + sb * 4 +
// quarter, so a warp does 4 rows at once, G groups of 4 rows a warp; X staged padded (65 a chunk of 64)
template <int TY, int G, int TT = TMAX>
__global__ void __launch_bounds__(256) k_bk(const uint8_t* __restrict__ W, size_t rb, int K, const float* __restrict__ X, int ldx,
                                            float* __restrict__ Y, int ldy, int M, const int* __restrict__ pT) {
    __shared__ float xs[TT * (KC + KC / 64)];
    const int T = pT[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rsub = lane >> 3, sb = (lane >> 2) & 1, qq = lane & 3;
    // 16 Dec (I-cache): one row group at a time in a runtime loop. The G unrolled copies of the body were G times the SASS
    // (k_bk<Q6_K, 4, 16> 97 KB) and overslept the instruction cache; each group stages X again and keeps its own sums in the
    // same order (the same bits).
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int r = min((blockIdx.x * 8 + warp) * 4 * G + g * 4 + rsub, M - 1);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        for (int c0 = 0; c0 < K; c0 += KC) {
            __syncthreads();
            for (int e = threadIdx.x; e < T * KC; e += blockDim.x) {
                const int t = e / KC, i = e % KC;
                xs[t * (KC + KC / 64) + i + (i >> 6)] = X[(size_t) t * ldx + c0 + i];
            }
            __syncthreads();
            const uint8_t* b = W + (size_t) r * rb + (size_t) (c0 / 256 + sb) * KSB<TY>::B;
            if constexpr (TY == T_Q6_K) {
                // the quarter's 64 values decoded once (as dotq2 does, the same sums for every token)
                const int n = qq >> 1, o = qq & 1;
                uint32_t wl[8], wh[8];
                *(uint4*) &wl[0] = __ldg((const uint4*) (b + 64 * n + 32 * o));
                *(uint4*) &wl[4] = __ldg((const uint4*) (b + 64 * n + 32 * o + 16));
                *(uint4*) &wh[0] = __ldg((const uint4*) (b + 128 + 32 * n));
                *(uint4*) &wh[4] = __ldg((const uint4*) (b + 128 + 32 * n + 16));
                const uint4 sv = __ldg((const uint4*) (b + 192));
                const int8_t* scb = (const int8_t*) &sv;
                const float dd = h2f(b + 208);
                const int r0 = 8 * n + 2 * o, r1 = 8 * n + 2 * (o + 2);
                const float s00 = scb[r0], s01 = scb[r0 + 1], s10 = scb[r1], s11 = scb[r1 + 1];
                const int sh0 = 2 * o, sh1 = 2 * o + 4;
                float w0[32], w1[32];
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    const float4 f0 = u8x4((wl[wi] & 0x0F0F0F0Fu) | (((wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
                    const float4 f1 = u8x4(((wl[wi] >> 4) & 0x0F0F0F0Fu) | (((wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
                    w0[4 * wi] = f0.x, w0[4 * wi + 1] = f0.y, w0[4 * wi + 2] = f0.z, w0[4 * wi + 3] = f0.w;
                    w1[4 * wi] = f1.x, w1[4 * wi + 1] = f1.y, w1[4 * wi + 2] = f1.z, w1[4 * wi + 3] = f1.w;
                }
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t >= T) break;
                    const float* xc = xs + t * (KC + KC / 64) + 260 * sb;
                    const float* xr0 = xc + 65 * (2 * n) + 32 * o;
                    const float* xr1 = xc + 65 * (2 * n + 1) + 32 * o;
                    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll
                    for (int l = 0; l < 32; ++l) {
                        if (l < 16) {
                            a00 += w0[l] * xr0[l];
                            a10 += w1[l] * xr1[l];
                        } else {
                            a01 += w0[l] * xr0[l];
                            a11 += w1[l] * xr1[l];
                        }
                    }
                    a[t] += dd * (s00 * a00 + s01 * a01 + s10 * a10 + s11 * a11);
                }
            } else {
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t >= T) break;
                    a[t] += dotq2<TY>(b, qq, xs + t * (KC + KC / 64) + 260 * sb);
                }
            }
        }
        const int rout = (blockIdx.x * 8 + warp) * 4 * G + g * 4 + rsub;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float s = a[t];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            if ((lane & 7) == 0 && rout < M) Y[(size_t) t * ldy + rout] = s;
        }
    }
}
// Q6_K head with fewer registers than k_bk (16 Dec): k_bk holds the quarter's 64 decoded weights (w0 + w1, 64 floats) while it dots
// every token; here the weights are decoded 4 at a time (wi) and dotted for the tokens as they go, into k_bk's a00 / a01 / a10 / a11
// in its l order (the same bits), so only 8 weights are live at once (k_bk<Q6_K, 4>: 124 registers, 2 blocks an SM; Q4E_ON=bk2)
template <int G, int TT>
__global__ void __launch_bounds__(256) k_bk_q6r(const uint8_t* __restrict__ W, size_t rb, int K, const float* __restrict__ X, int ldx,
                                               float* __restrict__ Y, int ldy, int M, const int* __restrict__ pT) {
    __shared__ float xs[TT * (KC + KC / 64)];
    const int T = pT[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rsub = lane >> 3, sb = (lane >> 2) & 1, qq = lane & 3;
    // 16 Dec (I-cache): one row group at a time in a runtime loop (1/G the SASS: 36 KB -> ~9 KB at G 4, T 4; the same sums and
    // chunk order for every output, X staged again a group).
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int r = min((blockIdx.x * 8 + warp) * 4 * G + g * 4 + rsub, M - 1);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        for (int c0 = 0; c0 < K; c0 += KC) {
            __syncthreads();
            for (int e = threadIdx.x; e < T * KC; e += blockDim.x) {
                const int t = e / KC, i = e % KC;
                xs[t * (KC + KC / 64) + i + (i >> 6)] = X[(size_t) t * ldx + c0 + i];
            }
            __syncthreads();
            const uint8_t* b = W + (size_t) r * rb + (size_t) (c0 / 256 + sb) * KSB<T_Q6_K>::B;
            const int n = qq >> 1, o = qq & 1;
            uint32_t wl[8], wh[8];
            *(uint4*) &wl[0] = __ldg((const uint4*) (b + 64 * n + 32 * o));
            *(uint4*) &wl[4] = __ldg((const uint4*) (b + 64 * n + 32 * o + 16));
            *(uint4*) &wh[0] = __ldg((const uint4*) (b + 128 + 32 * n));
            *(uint4*) &wh[4] = __ldg((const uint4*) (b + 128 + 32 * n + 16));
            const uint4 sv = __ldg((const uint4*) (b + 192));
            const int8_t* scb = (const int8_t*) &sv;
            const float dd = h2f(b + 208);
            const int r0 = 8 * n + 2 * o, r1 = 8 * n + 2 * (o + 2);
            const float s00 = scb[r0], s01 = scb[r0 + 1], s10 = scb[r1], s11 = scb[r1 + 1];
            const int sh0 = 2 * o, sh1 = 2 * o + 4;
            float a00[TT], a01[TT], a10[TT], a11[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a00[t] = a01[t] = a10[t] = a11[t] = 0.f;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const float4 f0 = u8x4((wl[wi] & 0x0F0F0F0Fu) | (((wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
                const float4 f1 = u8x4(((wl[wi] >> 4) & 0x0F0F0F0Fu) | (((wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
                const int l0 = 4 * wi;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t >= T) break;
                    const float* xc = xs + t * (KC + KC / 64) + 260 * sb;
                    const float* xr0 = xc + 65 * (2 * n) + 32 * o + l0;
                    const float* xr1 = xc + 65 * (2 * n + 1) + 32 * o + l0;
                    if (l0 < 16) {
                        a00[t] += f0.x * xr0[0]; a00[t] += f0.y * xr0[1]; a00[t] += f0.z * xr0[2]; a00[t] += f0.w * xr0[3];
                        a10[t] += f1.x * xr1[0]; a10[t] += f1.y * xr1[1]; a10[t] += f1.z * xr1[2]; a10[t] += f1.w * xr1[3];
                    } else {
                        a01[t] += f0.x * xr0[0]; a01[t] += f0.y * xr0[1]; a01[t] += f0.z * xr0[2]; a01[t] += f0.w * xr0[3];
                        a11[t] += f1.x * xr1[0]; a11[t] += f1.y * xr1[1]; a11[t] += f1.z * xr1[2]; a11[t] += f1.w * xr1[3];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= T) break;
                a[t] += dd * (s00 * a00[t] + s01 * a01[t] + s10 * a10[t] + s11 * a11[t]);
            }
        }
        const int rout = (blockIdx.x * 8 + warp) * 4 * G + g * 4 + rsub;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float s = a[t];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            if ((lane & 7) == 0 && rout < M) Y[(size_t) t * ldy + rout] = s;
        }
    }
}

// Q6_K head, full-K X staged once per block (16 Dec): k_bk_q6r stages each KC 512 chunk again for every group (32 barriers a
// block) and reads X through 65-float half rows (bank conflicts, scalar loads). Here a 512-thread block stages all K 2048 of X
// once (1 barrier) in a padded layout (32-float half rows at 36, superblock 296, chunk 592, token 2368 = 4 chunks) so every
// compute lane reads float4 at 16-byte aligned, conflict-free shared addresses; scales come from shifts/selects of sv (no local
// stack). Same g / c0 / wi order and per-lane sums (the same bits as k_bk_q6r<G, TT>; K 2048, TT <= 4, Q4E_ON=bk2).
template <int G, int TT>
__global__ void __launch_bounds__(512, 2) k_bk_q6r_512(const uint8_t* __restrict__ W, size_t rb, const float* __restrict__ X, int ldx,
                                                      float* __restrict__ Y, int ldy, int M, const int* __restrict__ pT) {
    static_assert(TT >= 1 && TT <= 4, "k_bk_q6r_512: shared X holds up to 4 tokens");
    constexpr int TOKS = TT * 4 * 592;   // token stride 2368 floats (9472 B); TT 4: 37,888 B
    constexpr int NW = 16;
    __shared__ __align__(16) float xs[TOKS];
    const int T = pT[0];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rsub = lane >> 3, sb = (lane >> 2) & 1, qq = lane & 3;
    for (int e = threadIdx.x; e < T * 2048; e += 512) {
        const int t = e >> 11, i = e & 2047;
        const int ch = i >> 9, j = i & 511, sbs = j >> 8, h = (j >> 5) & 7, off = j & 31;
        xs[t * 2368 + ch * 592 + sbs * 296 + h * 36 + off] = X[(size_t) t * ldx + i];
    }
    __syncthreads();
#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        const int row0 = (blockIdx.x * NW + warp) * 4 * G + g * 4;
        const int r = min(row0 + rsub, M - 1);
        float a[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) a[t] = 0.f;
        for (int c0 = 0; c0 < 2048; c0 += KC) {
            const int ch = c0 >> 9;
            const uint8_t* b = W + (size_t) r * rb + (size_t) (c0 / 256 + sb) * KSB<T_Q6_K>::B;
            const int n = qq >> 1, o = qq & 1;
            uint32_t wl[8], wh[8];
            *(uint4*) &wl[0] = __ldg((const uint4*) (b + 64 * n + 32 * o));
            *(uint4*) &wl[4] = __ldg((const uint4*) (b + 64 * n + 32 * o + 16));
            *(uint4*) &wh[0] = __ldg((const uint4*) (b + 128 + 32 * n));
            *(uint4*) &wh[4] = __ldg((const uint4*) (b + 128 + 32 * n + 16));
            const uint4 sv = __ldg((const uint4*) (b + 192));
            const float dd = h2f(b + 208);
            const uint32_t sv0 = n ? sv.z : sv.x, sv1 = n ? sv.w : sv.y;
            const uint32_t sa = sv0 >> (16 * o), sc = sv1 >> (16 * o);
            const float s00 = (float) (int8_t) (sa & 0xff), s01 = (float) (int8_t) ((sa >> 8) & 0xff);
            const float s10 = (float) (int8_t) (sc & 0xff), s11 = (float) (int8_t) ((sc >> 8) & 0xff);
            const int sh0 = 2 * o, sh1 = 2 * o + 4;
            float a00[TT], a01[TT], a10[TT], a11[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t) a00[t] = a01[t] = a10[t] = a11[t] = 0.f;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) {
                const float4 f0 = u8x4((wl[wi] & 0x0F0F0F0Fu) | (((wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
                const float4 f1 = u8x4(((wl[wi] >> 4) & 0x0F0F0F0Fu) | (((wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
                const int l0 = 4 * wi;
#pragma unroll
                for (int t = 0; t < TT; ++t) {
                    if (t >= T) break;
                    const float* xc = xs + t * 2368 + ch * 592 + 296 * sb;
                    const float4 x0 = *(const float4*) (xc + (4 * n + o) * 36 + l0);
                    const float4 x1 = *(const float4*) (xc + (4 * n + 2 + o) * 36 + l0);
                    if (l0 < 16) {
                        a00[t] += f0.x * x0.x; a00[t] += f0.y * x0.y; a00[t] += f0.z * x0.z; a00[t] += f0.w * x0.w;
                        a10[t] += f1.x * x1.x; a10[t] += f1.y * x1.y; a10[t] += f1.z * x1.z; a10[t] += f1.w * x1.w;
                    } else {
                        a01[t] += f0.x * x0.x; a01[t] += f0.y * x0.y; a01[t] += f0.z * x0.z; a01[t] += f0.w * x0.w;
                        a11[t] += f1.x * x1.x; a11[t] += f1.y * x1.y; a11[t] += f1.z * x1.z; a11[t] += f1.w * x1.w;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t >= T) break;
                a[t] += dd * (s00 * a00[t] + s01 * a01[t] + s10 * a10[t] + s11 * a11[t]);
            }
        }
        const int rout = row0 + rsub;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= T) break;
            float s = a[t];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            if ((lane & 7) == 0 && rout < M) Y[(size_t) t * ldy + rout] = s;
        }
    }
}

// ---------------------------------------------------------------- per-token pieces over the window (blockIdx.y = t)
__global__ void k_w_init(const float* __restrict__ e, float* __restrict__ res, float* __restrict__ sqp, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = e[t * N + i % N];
    res[t * D + i] = r;
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) sqp[t * 32 + blockIdx.x] = s;
}
__global__ void k_w_part(const float* __restrict__ res, float* __restrict__ sqp, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = res[t * D + i];
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) sqp[t * 32 + blockIdx.x] = s;
}
// li: [t][LR + HC] (inject at LR)
__global__ void k_w_combine(float* __restrict__ res, const float* __restrict__ out, const float* __restrict__ li, float* __restrict__ sqp,
                            const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float r = res[t * D + i] + out[t * N + i % N] * 2.f * sigm(li[t * (LR + HC) + LR + i / N]);
    res[t * D + i] = r;
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) sqp[t * 32 + blockIdx.x] = s;
}
__global__ void k_w_xn(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float* __restrict__ xn,
                       float* __restrict__ rs, float eps, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    __shared__ float rsq;
    const int s = blockIdx.x / 8;
    if (threadIdx.x == 0) {
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq = rsqrtf(a / N + eps);
        if (blockIdx.x % 8 == 0) rs[t * HC + s] = rsq;
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    xn[t * D + i] = res[t * D + i] * rsq * w[i];
}
// the 4 streams' partial sums of li (k_bq8's column split) added in order: li[t][r] = p0 + p1 + p2 + p3
__global__ void k_w_lisum(const float* __restrict__ p, float* __restrict__ li, int nrows, const int* __restrict__ pT) {
    const int n = pT[0] * (LR + HC);
    const size_t st = (size_t) TMAX * (LR + HC);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
        if (e % (LR + HC) >= nrows) continue;
        li[e] = ((p[e] + p[st + e]) + p[2 * st + e]) + p[3 * st + e];
    }
}
// HC part 2 over the window: a warp a column i, its 4 rows' 256 weights kept in registers, then each token's
// mixed[t][i] = mean_s xn_s sigmoid(up_s . silu(li[t]))
template <int TT = TMAX>
__global__ void __launch_bounds__(256) k_w_hc2(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ rs,
                                               const float* __restrict__ li, const int8_t* __restrict__ q, const __half* __restrict__ d,
                                               float* __restrict__ mixed, const int* __restrict__ pT) {
    __shared__ float lo[TT * LR];
    const int T = pT[0];
    for (int e = threadIdx.x; e < T * LR; e += blockDim.x) lo[e] = silu(li[(e / LR) * (LR + HC) + e % LR]);
    __syncthreads();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= N) return;
    float wf[HC][8], sc[HC];
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const int r = s * N + i;
        const int2 wv = __ldg((const int2*) (q + (size_t) r * LR + 8 * lane));
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float4 f = s8x4((uint32_t) (u ? wv.y : wv.x));
            wf[s][4 * u] = f.x, wf[s][4 * u + 1] = f.y, wf[s][4 * u + 2] = f.z, wf[s][4 * u + 3] = f.w;
        }
        sc[s] = __half2float(d[(size_t) r * (LR >> 5) + (lane >> 2)]);
    }
    for (int t = 0; t < T; ++t) {
        const float* lv = lo + t * LR + 8 * lane;
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            float a = 0.f;
#pragma unroll
            for (int v = 0; v < 8; ++v) a += wf[s][v] * lv[v];
            a = warp_sum(a * sc[s]);
            const int r = s * N + i;
            m += res[t * D + r] * rs[t * HC + s] * w[r] * sigm(a);
        }
        if (lane == 0) mixed[t * N + i] = m * (1.f / HC);
    }
}

// HC part 2, 4 lanes a column (64 of the 256 low-rank values each), 8 columns a warp, the 4 x T sums added in two steps;
// lo staged with a pad float after every 64 (the 4 quarters in 4 banks)
template <int TT = TMAX>
__global__ void __launch_bounds__(256) k_w_hc2b(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ rs,
                                                const float* __restrict__ li, const int8_t* __restrict__ q, const __half* __restrict__ d,
                                                float* __restrict__ mixed, const int* __restrict__ pT) {
    __shared__ float lo[TT * (LR + 4)];
    const int T = pT[0];
    for (int e = threadIdx.x; e < T * LR; e += blockDim.x) {
        const int t = e / LR, k = e % LR;
        lo[t * (LR + 4) + k + (k >> 6)] = silu(li[t * (LR + HC) + k]);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qq = lane & 3, i = blockIdx.x * 64 + warp * 8 + (lane >> 2);
    float p[HC][TT];
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        const int r = s4 * N + i;
        const int8_t* wr = q + (size_t) r * LR + 64 * qq;
        float wf[64];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int4 w4 = __ldg((const int4*) (wr + 16 * u));
            const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
            wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
            wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
            wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
            wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
        }
        const float sc0 = __half2float(d[(size_t) r * (LR >> 5) + 2 * qq]), sc1 = __half2float(d[(size_t) r * (LR >> 5) + 2 * qq + 1]);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            p[s4][t] = 0.f;
            if (t >= T) continue;
            const float* lv = lo + t * (LR + 4) + 65 * qq;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                a0 += wf[l] * lv[l];
                a1 += wf[32 + l] * lv[32 + l];
            }
            p[s4][t] = sc0 * a0 + sc1 * a1;
        }
    }
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = p[s4][t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            p[s4][t] = v;
        }
    if (qq != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= T) break;
        float m = 0.f;
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            const int r = s4 * N + i;
            m += res[t * D + r] * rs[t * HC + s4] * w[r] * sigm(p[s4][t]);
        }
        mixed[t * N + i] = m * (1.f / HC);
    }
}

// HC part 2, 8 lanes a column (32 of the 256 low-rank values each), 4 columns a warp, the 4 x T sums added in three steps;
// lo staged with a pad float after every 32 (the 8 parts in 8 banks)
template <int TT = TMAX>
__global__ void __launch_bounds__(256) k_w_hc2c(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ rs,
                                                const float* __restrict__ li, const int8_t* __restrict__ q, const __half* __restrict__ d,
                                                float* __restrict__ mixed, const int* __restrict__ pT) {
    constexpr int LP = LR + LR / 32;   // 264
    __shared__ float lo[TT * LP];
    const int T = pT[0];
    for (int e = threadIdx.x; e < T * LR; e += blockDim.x) {
        const int t = e / LR, k = e % LR;
        lo[t * LP + k + (k >> 5)] = silu(li[t * (LR + HC) + k]);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int part = lane & 7, i = blockIdx.x * 32 + warp * 4 + (lane >> 3);
    float p[HC][TT];
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        const int r = s4 * N + i;
        const int8_t* wr = q + (size_t) r * LR + 32 * part;
        float wf[32];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int4 w4 = __ldg((const int4*) (wr + 16 * u));
            const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
            wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
            wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
            wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
            wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
        }
        const float sc = __half2float(d[(size_t) r * (LR >> 5) + part]);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            p[s4][t] = 0.f;
            if (t >= T) continue;
            const float* lv = lo + t * LP + 33 * part;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; ++l) a += wf[l] * lv[l];
            p[s4][t] = sc * a;
        }
    }
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = p[s4][t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            p[s4][t] = v;
        }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= T) break;
        float m = 0.f;
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            const int r = s4 * N + i;
            m += res[t * D + r] * rs[t * HC + s4] * w[r] * sigm(p[s4][t]);
        }
        mixed[t * N + i] = m * (1.f / HC);
    }
}

// HC part 1 for a window of exactly TT tokens (k_w_xn + k_bq8 over the streams' columns, the same bits): block (row group, stream
// s) stages xn_s = res_s r_s w_s, its warps take RPW rows of di over the stream's N columns; out lip[s][t][r] = di_s . xn_s / HC
// CB: the exchange's combine first (k_w_combine's bits, res not written here: k_hcB writes it): r = res + out 2 sigmoid(inject),
// each 256-value chunk's sum of squares as k_w_combine's blocks make it; block x 0 leaves them in sqp_w and the inject in injp
// PW (7 Dec): a warp's first rows of di loaded before the staging (in flight while xs is made; the same sums). mb_hc: slower (T 1
// 8.9 against 7.2 us), the windows do not use it
template <int RPW, int TT, bool CB = false, int WPB = 8, bool ZG = false, bool PW = false>
__global__ void __launch_bounds__(WPB * 32) k_hcA(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                             const int8_t* __restrict__ q, const __half* __restrict__ d, int M, float* __restrict__ lip,
                                             const float* __restrict__ out = nullptr, const float* __restrict__ li = nullptr,
                                             float* __restrict__ sqp_w = nullptr, float* __restrict__ injp = nullptr, unsigned* done = nullptr,
                                             float* __restrict__ lo_g = nullptr, float* __restrict__ li_g = nullptr) {
    static_assert(!CB || WPB == 8, "k_hcA<CB>: blocks of 256");
    if constexpr (ZG) {   // token group blockIdx.z (6 Dec, hcz): tokens z TT .. z TT + TT - 1 of the window
        res += (size_t) blockIdx.z * TT * D;
        sqp += (size_t) blockIdx.z * TT * 32;
        lip += (size_t) blockIdx.z * TT * (LR + HC);
    }
    constexpr int NC = N / 512, KP = N + N / 8;
    extern __shared__ float xs[];
    __shared__ float rsq[TT];
    const int s = blockIdx.y;
    int4 wq[RPW][NC];
    float sc[RPW][NC];
    // the rows r0 .. r0 + RPW - 1 of stream s's columns into wq / sc
    auto ldw = [&](int r0) {
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min(r0 + i, M - 1);
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                wq[i][j] = __ldg((const int4*) (q + (size_t) s * N + (size_t) r * D + 512 * j + 16 * (threadIdx.x & 31)));
                sc[i][j] = __half2float(d[(size_t) s * (N >> 5) + (size_t) r * (D >> 5) + 16 * j + ((threadIdx.x & 31) >> 1)]);
            }
        }
    };
    const int rfirst = (blockIdx.x * WPB + (threadIdx.x >> 5)) * RPW;
    if (PW && rfirst < M) ldw(rfirst);
    if constexpr (CB) {
        __shared__ float part[TT * 8][8];
        __shared__ float csum[TT * 8];
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int t = 0; t < TT; ++t) {
            const float sg = sigm(li[t * (LR + HC) + LR + s]);   // the stream's gate, once (the same value k_w_combine takes)
#pragma unroll
            for (int cb = 0; cb < 8; ++cb) {
                const int c = cb * 256 + threadIdx.x, i = s * N + c;
                const float r = res[t * D + i] + out[t * N + c] * 2.f * sg;
                xs[t * KP + c + 4 * (c >> 5)] = r;
                const float v = warp_sum(r * r);
                if (lane == 0) part[t * 8 + cb][warp] = v;
            }
        }
        __syncthreads();
        for (int ch = warp; ch < TT * 8; ch += 8) {   // block_sum's last step: the 8 warps' parts in order
            float v = lane < 8 ? part[ch][lane] : 0.f;
            v = warp_sum(v);
            if (lane == 0) csum[ch] = v;
        }
        __syncthreads();
        if (threadIdx.x < TT) {
            const int t = threadIdx.x;
            float a = 0.f;
            for (int b = 0; b < 8; ++b) a += csum[t * 8 + b];
            rsq[t] = rsqrtf(a / N + eps);
            if (blockIdx.x == 0) injp[t * HC + s] = li[t * (LR + HC) + LR + s];
        }
        if (blockIdx.x == 0 && threadIdx.x < TT * 8) sqp_w[(threadIdx.x >> 3) * 32 + 8 * s + (threadIdx.x & 7)] = csum[threadIdx.x];
        __syncthreads();
        for (int e = threadIdx.x; e < TT * N; e += 256) {
            const int t = e / N, c = e % N;
            float* p = xs + t * KP + c + 4 * (c >> 5);
            *p = *p * rsq[t] * w[s * N + c];
        }
    } else {
        // res and w first, all their loads in flight, while threads < TT add sqp (the same bits)
        constexpr int NT = WPB * 32, NE = TT * N / 4, NI = (NE + NT - 1) / NT;
        float4 rv[NI], wv4[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / (N / 4), c = 4 * (e % (N / 4));
                rv[j] = *(const float4*) (res + (size_t) t * D + s * N + c);
                wv4[j] = *(const float4*) (w + s * N + c);
            }
        }
        if (threadIdx.x < TT) {
            const int t = threadIdx.x;
            float a = 0.f;
            for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
            rsq[t] = rsqrtf(a / N + eps);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / (N / 4), c = 4 * (e % (N / 4));
                const float4 r = rv[j], ww = wv4[j];
                const float rq = rsq[t];
                *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = make_float4(r.x * rq * ww.x, r.y * rq * ww.y, r.z * rq * ww.z, r.w * rq * ww.w);
            }
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    for (int r0 = rfirst; r0 < M; r0 += gridDim.x * WPB * RPW) {
        if (!PW || r0 != rfirst) ldw(r0);
        float a[RPW][TT];
#pragma unroll
        for (int i = 0; i < RPW; ++i)
#pragma unroll
            for (int t = 0; t < TT; ++t) a[i][t] = 0.f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float wf[RPW][16];
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                const uint32_t u[4] = {(uint32_t) wq[i][j].x, (uint32_t) wq[i][j].y, (uint32_t) wq[i][j].z, (uint32_t) wq[i][j].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 f = s8x4(u[k]);
                    wf[i][4 * k] = f.x, wf[i][4 * k + 1] = f.y, wf[i][4 * k + 2] = f.z, wf[i][4 * k + 3] = f.w;
                }
            }
            const float* xb = xs + 512 * j + 16 * lane + 4 * (16 * j + (lane >> 1));
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xv[16];
#pragma unroll
                for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + t * KP + v);
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    float acc = 0.f;
#pragma unroll
                    for (int v = 0; v < 16; ++v) acc += wf[i][v] * xv[v];
                    a[i][t] += sc[i][j] * acc;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = r0 + i;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float v = warp_sum(a[i][t]);
                if (lane == 0 && r < M) lip[((size_t) s * TMAX + t) * (LR + HC) + r] = 0.f + 1.f * (1.f / HC) * v;
            }
        }
    }
    if (!done) return;
    // the last block: li = the 4 partials added in order (k_w_lisum's / k_hcB's sums), silu(li) for k_hcB, li's inject for the combine
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    for (int e = threadIdx.x; e < TT * (LR + HC); e += blockDim.x) {
        const int t = e / (LR + HC), kk = e % (LR + HC);
        if (kk >= M) continue;
        const size_t o = (size_t) t * (LR + HC) + kk;
        const float v = ((__ldcg(lip + o) + __ldcg(lip + PS + o)) + __ldcg(lip + 2 * PS + o)) + __ldcg(lip + 3 * PS + o);
        if (kk < LR) lo_g[t * (LR + LR / 8) + kk + 4 * (kk >> 5)] = silu(v);
        else li_g[o] = v;
    }
    if (threadIdx.x == 0) *done = 0;
}
// 16 Dec: silu(li) and li's inject from the 4 partials (one block a token, 256 threads), for k_hcBsl: the same sums and order as
// k_hcB's staging, once a layer instead of once a block (mb_hcb_chk: the same bits T 1..5)
template <int TT>
__global__ void k_w_lo(const float* __restrict__ lip, float* __restrict__ li, float* __restrict__ lo_g) {
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    constexpr int LP = LR + LR / 8;
    const int t = blockIdx.x, k = threadIdx.x;
    const size_t o = (size_t) t * (LR + HC) + k;
    const float v = ((__ldcg(lip + o) + __ldcg(lip + PS + o)) + __ldcg(lip + 2 * PS + o)) + __ldcg(lip + 3 * PS + o);
    lo_g[t * LP + k + 4 * (k >> 5)] = silu(v);
    if (k < HC) {
        const size_t oi = o + LR;
        li[oi] = ((__ldcg(lip + oi) + __ldcg(lip + PS + oi)) + __ldcg(lip + 2 * PS + oi)) + __ldcg(lip + 3 * PS + oi);
    }
}
// 16 Dec: k_hcB with lo_g (k_w_lo) the only staging and the 4 streams a runtime loop: 6.5 KB of SASS against k_hcB's 20 KB, which
// the model's other kernels evict from the instruction caches (mb_hcb11/12: its in-model 21.5 us is instruction fetch, ~+15k
// cycles a call); with junk code between the calls k_hcBsl takes ~22k cycles against ~35k (the same bits; mb_hcb_chk)
template <int TT, int CPB>
__global__ void __launch_bounds__(CPB * 8) k_hcBsl(float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                  const float* __restrict__ lo_g, float* __restrict__ li, const int8_t* __restrict__ q,
                                                  const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8;
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int lane = threadIdx.x & 31;
    const int part = lane & 7, i = blockIdx.x * CPB + (threadIdx.x >> 3);
    for (int e = threadIdx.x; e < TT * LP / 4; e += blockDim.x) ((float4*) lo)[e] = __ldcg((const float4*) lo_g + e);
    if (threadIdx.x < TT * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
    }
    __syncthreads();
    float m[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) m[t] = 0.f;
#pragma unroll 1
    for (int s4 = 0; s4 < HC; ++s4) {
        const int8_t* wr = q + (size_t) (s4 * N + i) * LR + 32 * part;
        const int4 wv0 = __ldg((const int4*) wr);
        const int4 wv1 = __ldg((const int4*) (wr + 16));
        const float sc = __half2float(d[(size_t) (s4 * N + i) * (LR >> 5) + part]);
        float wf[32];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int4 w4 = u ? wv1 : wv0;
            const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
            wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
            wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
            wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
            wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
        }
        float p[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* lv = lo + t * LP + 36 * part;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 x4 = *(const float4*) (lv + l);
                a += wf[l] * x4.x;
                a += wf[l + 1] * x4.y;
                a += wf[l + 2] * x4.z;
                a += wf[l + 3] * x4.w;
            }
            p[t] = sc * a;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = p[t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            p[t] = v;
        }
        if (part == 0) {
            const float wc = w[s4 * N + i];
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float rv = res[t * D + s4 * N + i];
                m[t] += rv * rsq[t * HC + s4] * wc * sigm(p[t]);
            }
        }
    }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) mixed[t * N + i] = m[t] * (1.f / HC);
}
// HC part 2 for a window of exactly TT tokens (k_w_lisum + k_w_hc2c, the same bits): li = the 4 partials added in order, r_s from
// sqp; block 0 also leaves li's inject (LR..LR + HC) in li for k_w_combine. CPB columns a block (8 lanes a column).
// (CB: res = res + out 2 sigmoid(injp) made here, the same bits as k_w_combine, and written back: one lane a (t, stream, column))
// (lo_g: silu(li) made by k_hcA's last block, 36 floats a 32 (float4 reads); nullptr: made here from the 4 partials)
// PW (7 Dec): the rows of up loaded before lo is staged (in flight while it is made; the same sums; mb_hc: no faster, not used)
template <int TT, int CPB, bool CB = false, bool ZG = false, bool PW = false>
__global__ void __launch_bounds__(CPB * 8) k_hcB(float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                 const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                                 const __half* __restrict__ d, float* __restrict__ mixed, const float* __restrict__ out = nullptr,
                                                 const float* __restrict__ injp = nullptr, const float* __restrict__ lo_g = nullptr) {
    constexpr int LP = LR + LR / 8;   // 288: 4 floats after every 32
    if constexpr (ZG) {   // token group blockIdx.z (6 Dec, hcz)
        res += (size_t) blockIdx.z * TT * D;
        sqp += (size_t) blockIdx.z * TT * 32;
        lip += (size_t) blockIdx.z * TT * (LR + HC);
        li += (size_t) blockIdx.z * TT * (LR + HC);
        mixed += (size_t) blockIdx.z * TT * N;
    }
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int lane = threadIdx.x & 31;
    const int part = lane & 7, i = blockIdx.x * CPB + (threadIdx.x >> 3);
    // the final sums' res and w (part 0 lanes) loaded first for windows of up to 5 (their registers), and the partials with all
    // their loads in flight (the same bits)
    constexpr bool PRE = TT <= 5;
    float rr[PRE ? TT : 1][HC], wcol[HC];
    int4 wv[HC][2];
    float sc[HC];
    auto ldw = [&] {
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            const int8_t* wr = q + (size_t) (s4 * N + i) * LR + 32 * part;
            wv[s4][0] = __ldg((const int4*) wr);
            wv[s4][1] = __ldg((const int4*) (wr + 16));
            sc[s4] = __half2float(d[(size_t) (s4 * N + i) * (LR >> 5) + part]);
        }
    };
    if (PW) ldw();
    if (PRE && part == 0) {
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            wcol[s4] = w[s4 * N + i];
#pragma unroll
            for (int t = 0; t < (PRE ? TT : 0); ++t) rr[t][s4] = res[t * D + s4 * N + i];
        }
    }
    if (lo_g) {
        for (int e = threadIdx.x; e < TT * LP / 4; e += blockDim.x) ((float4*) lo)[e] = __ldcg((const float4*) lo_g + e);
    } else {
        constexpr int NT = CPB * 8, NE = TT * LR, NI = (NE + NT - 1) / NT;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / LR, k = e % LR;
                const size_t o = (size_t) t * (LR + HC) + k;
                lo[t * LP + k + 4 * (k >> 5)] = silu(((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o]);
            }
        }
    }
    if (threadIdx.x < TT * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0 && !lo_g) {
            const size_t o = (size_t) t * (LR + HC) + LR + s;
            li[o] = ((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o];
        }
    }
    __syncthreads();
    float p[HC][TT];
    if (!PW) ldw();
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        float wf[32];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int4 w4 = wv[s4][u];
            const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
            wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
            wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
            wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
            wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float* lv = lo + t * LP + 36 * part;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 x4 = *(const float4*) (lv + l);
                a += wf[l] * x4.x;
                a += wf[l + 1] * x4.y;
                a += wf[l + 2] * x4.z;
                a += wf[l + 3] * x4.w;
            }
            p[s4][t] = sc[s4] * a;
        }
    }
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float v = p[s4][t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            p[s4][t] = v;
        }
    if (part != 0) return;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float m = 0.f;
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            const int r = s4 * N + i;
            float rv = PRE ? rr[PRE ? t : 0][s4] : res[t * D + r];
            if constexpr (CB) {
                rv = rv + out[t * N + r % N] * 2.f * sigm(injp[t * HC + r / N]);
                res[t * D + r] = rv;
            }
            m += rv * rsq[t * HC + s4] * (PRE ? wcol[s4] : w[r]) * sigm(p[s4][t]);
        }
        mixed[t * N + i] = m * (1.f / HC);
    }
}

// k_hcB with a lane a (column, part, stream) (7 Dec, mb_hc only): k_hcB's thread takes the 4 streams' rows one after the other (32
// weights x T tokens each, few warps an SM: its time grows with T); here warp w of a block is column blockIdx.x CPB + w, lane l its
// stream l / 8's part l % 8 (k_hcB's parts, the same 8-lane sums), lane 0 adds the 4 streams' sums in k_hcB's order: the same bits.
// mb_hc: slower at every T (T 4 21.2 against 16.0 us, 8 columns a block the best of 4 / 8 / 16): k_hcB's time is not its threads' work;
// the windows do not use it
template <int TT, int CPB>
__global__ void __launch_bounds__(CPB * 32) k_hcB4(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                                   const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                                   const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8;
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
    const int lane = threadIdx.x & 31, part = lane & 7, s4 = lane >> 3;
    const int i = blockIdx.x * CPB + (threadIdx.x >> 5);
    const int8_t* wr = q + (size_t) (s4 * N + i) * LR + 32 * part;
    const int4 wv0 = __ldg((const int4*) wr), wv1 = __ldg((const int4*) (wr + 16));
    const float sc = __half2float(d[(size_t) (s4 * N + i) * (LR >> 5) + part]);
    float rr[TT][HC], wcol[HC];
    if (lane == 0) {
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            wcol[s] = w[s * N + i];
#pragma unroll
            for (int t = 0; t < TT; ++t) rr[t][s] = res[t * D + s * N + i];
        }
    }
    {
        constexpr int NT = CPB * 32, NE = TT * LR, NI = (NE + NT - 1) / NT;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / LR, k = e % LR;
                const size_t o = (size_t) t * (LR + HC) + k;
                lo[t * LP + k + 4 * (k >> 5)] = silu(((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o]);
            }
        }
    }
    if (threadIdx.x < TT * HC) {
        const int t = threadIdx.x / HC, s = threadIdx.x % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[threadIdx.x] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0) {
            const size_t o = (size_t) t * (LR + HC) + LR + s;
            li[o] = ((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o];
        }
    }
    __syncthreads();
    float wf[32];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int4 w4 = u ? wv1 : wv0;
        const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
        wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
        wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
        wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
        wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
    }
    float p[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float* lv = lo + t * LP + 36 * part;
        float a = 0.f;
#pragma unroll
        for (int l = 0; l < 32; l += 4) {
            const float4 x4 = *(const float4*) (lv + l);
            a += wf[l] * x4.x;
            a += wf[l + 1] * x4.y;
            a += wf[l + 2] * x4.z;
            a += wf[l + 3] * x4.w;
        }
        float v = sc * a;
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        p[t] = v;
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float ps[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) ps[s] = __shfl_sync(0xffffffffu, p[t], 8 * s);
        if (lane == 0) {
            float m = 0.f;
#pragma unroll
            for (int s = 0; s < HC; ++s) m += rr[t][s] * rsq[t * HC + s] * wcol[s] * sigm(ps[s]);
            mixed[t * N + i] = m * (1.f / HC);
        }
    }
}

// the HC mixer of the windows of TG + 1 .. TS tokens in one launch for each part (6 Dec): the window in passes of the sizes hc_part's
// parts have (NP of them, even), each pass exactly k_hcA<1, n, false, 32>'s or k_hcB<n, 16>'s work on its n tokens (its own loads of
// the weights after a barrier: weights kept across passes spilled or took 174 registers). Each token's sums are the parts': the same
// bits, NP - 1 launches fewer a kernel; k_hcBP stages silu(li) of the whole window once
template <int TT>
struct HcParts {
    static constexpr int NP = (TT + TG - 1) / TG, PB = TT / NP, PR = TT % NP, PM = PB + (PR != 0);
    template <int P>
    static constexpr int n = PB + (P < PR);
};
template <int TT, int P>
__device__ __forceinline__ void hcap_pass(const float* __restrict__ res, const float* __restrict__ w, const float* rsq, const int8_t* __restrict__ q,
                                          const __half* __restrict__ d, int M, float* __restrict__ lip, float* xs, int t0) {
    constexpr int NC = N / 512, KP = N + N / 8, NT = 1024, NTOK = HcParts<TT>::template n<P>, NE = NTOK * N / 4, NI = (NE + NT - 1) / NT;
    const int s = blockIdx.y;
    __syncthreads();   // rsq (the first pass), the pass before's reads of xs
    {
        float4 rv[NI], wv4[NI];
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / (N / 4), c = 4 * (e % (N / 4));
                rv[j] = *(const float4*) (res + (size_t) (t0 + t) * D + s * N + c);
                wv4[j] = *(const float4*) (w + s * N + c);
            }
        }
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int e = threadIdx.x + j * NT;
            if (e < NE) {
                const int t = e / (N / 4), c = 4 * (e % (N / 4));
                const float4 r = rv[j], ww = wv4[j];
                const float rq = rsq[t0 + t];
                *(float4*) (xs + t * KP + c + 4 * (c >> 5)) = make_float4(r.x * rq * ww.x, r.y * rq * ww.y, r.z * rq * ww.z, r.w * rq * ww.w);
            }
        }
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = blockIdx.x * 32 + warp;
    if (r0 < M) {
        int4 wq[NC];
        float sc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            wq[j] = __ldg((const int4*) (q + (size_t) r0 * D + 512 * j + 16 * lane));
            sc[j] = __half2float(d[(size_t) r0 * (D >> 5) + 16 * j + (lane >> 1)]);
        }
        float a[NTOK];
#pragma unroll
        for (int t = 0; t < NTOK; ++t) a[t] = 0.f;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            float wf[16];
            const uint32_t u[4] = {(uint32_t) wq[j].x, (uint32_t) wq[j].y, (uint32_t) wq[j].z, (uint32_t) wq[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 f = s8x4(u[k]);
                wf[4 * k] = f.x, wf[4 * k + 1] = f.y, wf[4 * k + 2] = f.z, wf[4 * k + 3] = f.w;
            }
            const float* xb = xs + 512 * j + 16 * lane + 4 * (16 * j + (lane >> 1));
#pragma unroll
            for (int t = 0; t < NTOK; ++t) {
                float xv[16];
#pragma unroll
                for (int v = 0; v < 16; v += 4) *(float4*) &xv[v] = *(const float4*) (xb + t * KP + v);
                float acc = 0.f;
#pragma unroll
                for (int v = 0; v < 16; ++v) acc += wf[v] * xv[v];
                a[t] += sc[j] * acc;
            }
        }
#pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            const float v = warp_sum(a[t]);
            if (lane == 0) lip[((size_t) s * TMAX + t0 + t) * (LR + HC) + r0] = 0.f + 1.f * (1.f / HC) * v;
        }
    }
    if constexpr (P + 1 < HcParts<TT>::NP) hcap_pass<TT, P + 1>(res, w, rsq, q, d, M, lip, xs, t0 + NTOK);
}
// blocks of 32 warps, (M + 31) / 32 a stream (blockIdx.y), a warp a row; dynamic shared memory PM x (N + N / 8) floats
template <int TT>
__global__ void __launch_bounds__(1024) k_hcAP(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                              const int8_t* __restrict__ q, const __half* __restrict__ d, int M, float* __restrict__ lip) {
    extern __shared__ float xs[];
    __shared__ float rsq[TT];
    const int s = blockIdx.y;
    if (threadIdx.x < TT) {
        const int t = threadIdx.x;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[t] = rsqrtf(a / N + eps);
    }
    hcap_pass<TT, 0>(res, w, rsq, q + (size_t) s * N, d + (size_t) s * (N >> 5), M, lip, xs, 0);
}
// a 16-byte load the compiler may not merge with the same load of another pass (volatile)
__device__ __forceinline__ int4 ld4_pass(const void* p) {
    int4 r;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ float ld1_pass(const float* p) {
    float r;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ float ldh_pass(const __half* p) {
    unsigned short r;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return __half2float(__ushort_as_half(r));
}
template <int TT, int P>
__device__ __forceinline__ void hcbp_pass(const float* __restrict__ res, const float* __restrict__ w, const float* rsq, const float* lo,
                                          const int8_t* __restrict__ q, const __half* __restrict__ d, float* __restrict__ mixed, int t0) {
    constexpr int LP = LR + LR / 8, NTOK = HcParts<TT>::template n<P>;
    const int lane = threadIdx.x & 31;
    const int part = lane & 7, i = blockIdx.x * 16 + (threadIdx.x >> 3);
    __syncthreads();   // the weights loaded again after it (not kept across passes)
    float rr[NTOK][HC], wcol[HC];
    if (part == 0) {
#pragma unroll
        for (int s4 = 0; s4 < HC; ++s4) {
            wcol[s4] = ld1_pass(w + s4 * N + i);
#pragma unroll
            for (int t = 0; t < NTOK; ++t) rr[t][s4] = ld1_pass(res + (t0 + t) * D + s4 * N + i);
        }
    }
    float p[HC][NTOK];
    int4 wv[HC][2];
    float sc[HC];
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        const int8_t* wr = q + (size_t) (s4 * N + i) * LR + 32 * part;
        wv[s4][0] = ld4_pass(wr);
        wv[s4][1] = ld4_pass(wr + 16);
        sc[s4] = ldh_pass(d + (size_t) (s4 * N + i) * (LR >> 5) + part);
    }
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4) {
        float wf[32];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int4 w4 = wv[s4][u];
            const float4 f0 = s8x4((uint32_t) w4.x), f1 = s8x4((uint32_t) w4.y), f2 = s8x4((uint32_t) w4.z), f3 = s8x4((uint32_t) w4.w);
            wf[16 * u + 0] = f0.x, wf[16 * u + 1] = f0.y, wf[16 * u + 2] = f0.z, wf[16 * u + 3] = f0.w;
            wf[16 * u + 4] = f1.x, wf[16 * u + 5] = f1.y, wf[16 * u + 6] = f1.z, wf[16 * u + 7] = f1.w;
            wf[16 * u + 8] = f2.x, wf[16 * u + 9] = f2.y, wf[16 * u + 10] = f2.z, wf[16 * u + 11] = f2.w;
            wf[16 * u + 12] = f3.x, wf[16 * u + 13] = f3.y, wf[16 * u + 14] = f3.z, wf[16 * u + 15] = f3.w;
        }
#pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            const float* lv = lo + (t0 + t) * LP + 36 * part;
            float a = 0.f;
#pragma unroll
            for (int l = 0; l < 32; l += 4) {
                const float4 x4 = *(const float4*) (lv + l);
                a += wf[l] * x4.x;
                a += wf[l + 1] * x4.y;
                a += wf[l + 2] * x4.z;
                a += wf[l + 3] * x4.w;
            }
            p[s4][t] = sc[s4] * a;
        }
    }
#pragma unroll
    for (int s4 = 0; s4 < HC; ++s4)
#pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            float v = p[s4][t];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            p[s4][t] = v;
        }
    if (part == 0) {
#pragma unroll
        for (int t = 0; t < NTOK; ++t) {
            float m = 0.f;
#pragma unroll
            for (int s4 = 0; s4 < HC; ++s4) m += rr[t][s4] * rsq[(t0 + t) * HC + s4] * wcol[s4] * sigm(p[s4][t]);
            mixed[(t0 + t) * N + i] = m * (1.f / HC);
        }
    }
    if constexpr (P + 1 < HcParts<TT>::NP) hcbp_pass<TT, P + 1>(res, w, rsq, lo, q, d, mixed, t0 + NTOK);
}
// blocks of 16 columns (8 lanes a column), N / 16 of them; li's inject by block 0
template <int TT>
__global__ void __launch_bounds__(128) k_hcBP(const float* __restrict__ res, const float* __restrict__ w, const float* __restrict__ sqp, float eps,
                                              const float* __restrict__ lip, float* __restrict__ li, const int8_t* __restrict__ q,
                                              const __half* __restrict__ d, float* __restrict__ mixed) {
    constexpr int LP = LR + LR / 8;
    constexpr size_t PS = (size_t) TMAX * (LR + HC);
    __shared__ __align__(16) float lo[TT * LP];
    __shared__ float rsq[TT * HC];
#pragma unroll 4   // (fully unrolled, its loads in flight took 188 registers at T 16)
    for (int e = threadIdx.x; e < TT * LR; e += 128) {
        const int t = e / LR, k = e % LR;
        const size_t o = (size_t) t * (LR + HC) + k;
        lo[t * LP + k + 4 * (k >> 5)] = silu(((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o]);
    }
    for (int e = threadIdx.x; e < TT * HC; e += 128) {
        const int t = e / HC, s = e % HC;
        float a = 0.f;
        for (int b = 0; b < 8; ++b) a += sqp[t * 32 + 8 * s + b];
        rsq[e] = rsqrtf(a / N + eps);
        if (blockIdx.x == 0) {
            const size_t o = (size_t) t * (LR + HC) + LR + s;
            li[o] = ((lip[o] + lip[PS + o]) + lip[2 * PS + o]) + lip[3 * PS + o];
        }
    }
    hcbp_pass<TT, 0>(res, w, rsq, lo, q, d, mixed, 0);
}

// GDN over the window: conv + silu + L2 norm, token after token (blocks as k_gdn_conv_l2); x [t][ldx], y [t][4096]
// with psnap[0], the state after token t < T - 1 also goes to snap + t * (3 x 4096) (k_commit takes one back)
__global__ void k_w_gdn_conv(const float* __restrict__ x, int ldx, const float* __restrict__ w, float* __restrict__ st, float* __restrict__ y, float eps,
                             const int* __restrict__ pT, float* __restrict__ snap, const int* __restrict__ psnap) {
    const int T = pT[0];
    const bool sn = psnap[0];
    const int c = blockIdx.x * 128 + threadIdx.x;
    const float* wc = w + 4 * c;
    float* sc = st + 3 * c;
    float s0 = sc[0], s1 = sc[1], s2 = sc[2];
    for (int t = 0; t < T; ++t) {
        const float v = x[t * ldx + c];
        const float o = silu(wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * v);
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (sn && t < T - 1) {
            float* sp = snap + (size_t) t * 3 * 4096 + 3 * c;
            sp[0] = s0, sp[1] = s1, sp[2] = s2;
        }
        if (blockIdx.x < 16) {
            const float s = block_sum(o * o);
            y[t * 4096 + c] = o * rsqrtf(s + eps);
        } else {
            y[t * 4096 + c] = o;
        }
    }
    sc[0] = s0;
    sc[1] = s1;
    sc[2] = s2;
}
// GDN step over the window, the head's state column in registers: Sin -> Sout (a copy, so a rejected draft keeps Sin)
__global__ void __launch_bounds__(128) k_w_gdn_core(const float* __restrict__ Sin, float* __restrict__ Sout, const float* __restrict__ cy,
                                                   const float* __restrict__ qkvz, int ldq, const float* __restrict__ dt_bias,
                                                   const float* __restrict__ ssm_a, const float* __restrict__ nw, float* __restrict__ o, int nvh,
                                                   float eps, const int* __restrict__ pT, float* __restrict__ snap, const int* __restrict__ psnap) {
    const int T = pT[0];
    const bool sn = psnap[0];
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % (nvh / 2);
    __shared__ float ks[128], qs[128];
    float S[128];
    const float* Sh = Sin + (size_t) h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < 128; ++i) S[i] = Sh[i * 128];
    for (int t = 0; t < T; ++t) {
        __syncthreads();
        ks[j] = cy[t * 4096 + 1024 + kh * 128 + j];
        qs[j] = cy[t * 4096 + kh * 128 + j];
        __syncthreads();
        const float* ba = qkvz + (size_t) t * ldq + 6144;
        const float beta = sigm(ba[h]);
        const float a = ba[nvh + h] + dt_bias[h];
        const float sp = a > 20.f ? a : log1pf(__expf(a));
        const float g = __expf(sp * ssm_a[h]);
        float sk = 0.f;
#pragma unroll
        for (int i = 0; i < 128; ++i) {
            S[i] *= g;
            sk += S[i] * ks[i];
        }
        const float dlt = (cy[t * 4096 + 2048 + h * 128 + j] - sk) * beta;
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 128; ++i) {
            S[i] += ks[i] * dlt;
            sq += S[i] * qs[i];
        }
        const float ov = sq * 0.08838834764831845f;
        const float ss = block_sum(ov * ov);
        o[t * 2048 + h * 128 + j] = ov * rsqrtf(ss / 128.f + eps) * nw[j] * sigm(qkvz[(size_t) t * ldq + 4096 + h * 128 + j]);
        if (sn && t < T - 1) {   // the state after token t (a layer's state: nvh x 128 x 128)
            float* sp = snap + (size_t) t * nvh * 128 * 128 + (size_t) h * 128 * 128 + j;
#pragma unroll
            for (int i = 0; i < 128; ++i) sp[i * 128] = S[i];
        }
    }
    float* So = Sout + (size_t) h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < 128; ++i) So[i * 128] = S[i];
}

// k_w_gdn_conv + k_w_gdn_core for a window of exactly TT tokens (the same bits): block h (a v-head) makes the conv of its k-head's
// q and k (the two v-heads of a k-head both make them, the first keeps their state) and of its own v, the q / k L2 norms, then the
// recurrence; no conv output goes through memory. RR: the state column's rows in registers, the rest in shared memory (the same
// order of every sum; 4 Dec: all 128 in registers took 255 registers and spilled)
// a window of several conversations (Engine::window_lay; a device copy a card, written before each window): entry e is a slot with
// rows in it, the rows slot after slot. The kernels that depend on the conversation take it (mt, and sp: the slots' states in the
// layer) and do for each row what the one conversation's kernels do for it, in one launch for all slots: the same sums
struct MTab {
    int n;                 // entries
    int r0, p0;            // engine slot 0's rows (0: not in the window), its first position: its two tiers' kernels
    int slot[TMAX], o[TMAX], r[TMAX], b[TMAX], pos[TMAX];   // entry e: its slot, first row, rows, first snapshot row, first position
    int re[TMAX];          // row t's entry
};
// a slot's state in a layer (slot 0's: the Layer's fields)
struct SPtr {
    float *S = nullptr, *conv = nullptr, *ple = nullptr;
    __half *Kc = nullptr, *Vc = nullptr, *Kraw = nullptr, *Kpool = nullptr;
    const int* rtab = nullptr;   // the slot's rotary table while its conversation holds a picture (else null: a cell's position)
    int ring = 0;                // Q4E_MTP_WINDOW: the draft layer's ring window (0: linear); set for the MTP layer's slots
};
__device__ __forceinline__ int mt_pos(const MTab* mt, int t) {
    const int e = mt->re[t];
    return mt->pos[e] + t - mt->o[e];
}

template <int TT, int RR = 128, bool MS = false>
__global__ void __launch_bounds__(128) k_w_gdn(const float* __restrict__ qkvz, int ldq, const float* __restrict__ cw, float* __restrict__ cst,
                                              float* __restrict__ csnap, float* __restrict__ S_, const float* __restrict__ dt_bias,
                                              const float* __restrict__ ssm_a, const float* __restrict__ nw, float* __restrict__ o, int nvh, float eps,
                                              float* __restrict__ snap, const int* __restrict__ psnap, const MTab* __restrict__ mt = nullptr,
                                              const SPtr* __restrict__ sp = nullptr) {
    const bool sn = psnap[0];
    int nr = TT;   // the rows (MS: the layout entry's, blockIdx.y)
    if constexpr (MS) {
        const int e = blockIdx.y;
        if (e >= mt->n) return;
        const int ro = mt->o[e], s = mt->slot[e];
        nr = mt->r[e];
        qkvz += (size_t) ro * ldq, o += (size_t) ro * 2048;
        cst = sp[s].conv, S_ = sp[s].S;
        csnap += (size_t) mt->b[e] * 3 * 4096, snap += (size_t) mt->b[e] * nvh * 128 * 128;
    }
    const int h = blockIdx.x, j = threadIdx.x;
    const int kh = h % (nvh / 2);
    const bool own_qk = h < nvh / 2;
    const int ch[3] = {kh * 128 + j, 1024 + kh * 128 + j, 2048 + h * 128 + j};
    float st[3][3];
#pragma unroll
    for (int u = 0; u < 3; ++u)
#pragma unroll
        for (int e = 0; e < 3; ++e) st[u][e] = cst[3 * ch[u] + e];
    __shared__ float ks[128], qs[128];
    __shared__ float Ss[(128 - RR > 0 ? 128 - RR : 1)][128];   // rows RR..127 of the columns, [row][column]
    float S[RR];
    float* Sh = S_ + (size_t) h * 128 * 128 + j;
#pragma unroll
    for (int i = 0; i < RR; ++i) S[i] = Sh[i * 128];
#pragma unroll
    for (int i = RR; i < 128; ++i) Ss[i - RR][j] = Sh[i * 128];
    // every token's inputs (the conv's 3, the output gate; beta and a by threads < TT) loaded at once with the state, into shared
    // memory, instead of each token's in turn (the same bits); 6 Dec: for every window (5 Dec: up to 5), from 13 tokens on without
    // the output gate (PU 3: the static shared memory's 48 KB)
    constexpr bool PRE = MS ? TT <= 5 : TT <= 16;   // (MS, 6 Dec: over 5 one answer of 4 changed with lookup 15, not found yet)
    constexpr int PU = TT <= 12 ? 4 : 3;
    __shared__ float pin[PRE ? TT : 1][PU][128];
    __shared__ float pba[PRE ? TT : 1][2];
    float cwv[3][4];
#pragma unroll
    for (int u = 0; u < 3; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) cwv[u][e] = cw[4 * ch[u] + e];
    if constexpr (PRE) {
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t >= nr) break;
#pragma unroll
            for (int u = 0; u < 3; ++u) pin[t][u][j] = qkvz[t * ldq + ch[u]];
            if constexpr (PU > 3) pin[t][PU > 3 ? 3 : 0][j] = qkvz[(size_t) t * ldq + 4096 + h * 128 + j];
        }
        if (j < nr) {
            pba[j][0] = qkvz[(size_t) j * ldq + 6144 + h];
            pba[j][1] = qkvz[(size_t) j * ldq + 6144 + nvh + h];
        }
    }
    const float dtb = dt_bias[h], sa = ssm_a[h], nwj = nw[j];
#pragma unroll 1
    for (int t = 0; t < TT; ++t) {
        if (t >= nr) break;
        float cv[3];
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float v = PRE ? pin[PRE ? t : 0][u][j] : qkvz[t * ldq + ch[u]];
            cv[u] = silu(cwv[u][0] * st[u][0] + cwv[u][1] * st[u][1] + cwv[u][2] * st[u][2] + cwv[u][3] * v);
            st[u][0] = st[u][1];
            st[u][1] = st[u][2];
            st[u][2] = v;
            if (sn && t < nr - 1 && (u == 2 || own_qk)) {
                float* sp = csnap + (size_t) t * 3 * 4096 + 3 * ch[u];
                sp[0] = st[u][0], sp[1] = st[u][1], sp[2] = st[u][2];
            }
        }
        const float sq = block_sum(cv[0] * cv[0]);
        const float qn = cv[0] * rsqrtf(sq + eps);
        const float sk2 = block_sum(cv[1] * cv[1]);
        const float kn = cv[1] * rsqrtf(sk2 + eps);
        __syncthreads();
        ks[j] = kn;
        qs[j] = qn;
        __syncthreads();
        const float* ba = qkvz + (size_t) t * ldq + 6144;
        const float beta = sigm(PRE ? pba[PRE ? t : 0][0] : ba[h]);
        const float a = (PRE ? pba[PRE ? t : 0][1] : ba[nvh + h]) + dtb;
        const float sp = a > 20.f ? a : log1pf(__expf(a));
        const float g = __expf(sp * sa);
        float sk = 0.f;
#pragma unroll
        for (int i = 0; i < RR; ++i) {
            S[i] *= g;
            sk += S[i] * ks[i];
        }
#pragma unroll 8
        for (int i = RR; i < 128; ++i) {
            const float v = Ss[i - RR][j] * g;
            Ss[i - RR][j] = v;
            sk += v * ks[i];
        }
        const float dlt = (cv[2] - sk) * beta;
        float sqq = 0.f;
#pragma unroll
        for (int i = 0; i < RR; ++i) {
            S[i] += ks[i] * dlt;
            sqq += S[i] * qs[i];
        }
#pragma unroll 8
        for (int i = RR; i < 128; ++i) {
            const float v = Ss[i - RR][j] + ks[i] * dlt;
            Ss[i - RR][j] = v;
            sqq += v * qs[i];
        }
        const float ov = sqq * 0.08838834764831845f;
        const float ss = block_sum(ov * ov);
        o[t * 2048 + h * 128 + j] = ov * rsqrtf(ss / 128.f + eps) * nwj * sigm(PRE && PU > 3 ? pin[PRE ? t : 0][PU > 3 ? 3 : 0][j] : qkvz[(size_t) t * ldq + 4096 + h * 128 + j]);
        if (sn && t < nr - 1) {
            float* sp = snap + (size_t) t * nvh * 128 * 128 + (size_t) h * 128 * 128 + j;
#pragma unroll
            for (int i = 0; i < RR; ++i) sp[i * 128] = S[i];
#pragma unroll 8
            for (int i = RR; i < 128; ++i) sp[i * 128] = Ss[i - RR][j];
        }
    }
#pragma unroll
    for (int i = 0; i < RR; ++i) Sh[i * 128] = S[i];
#pragma unroll 8
    for (int i = RR; i < 128; ++i) Sh[i * 128] = Ss[i - RR][j];
#pragma unroll
    for (int u = 0; u < 3; ++u)
        if (u == 2 || own_qk)
#pragma unroll
            for (int e = 0; e < 3; ++e) cst[3 * ch[u] + e] = st[u][e];
}

// attention over the window, flash-decoding with the card's 8 q heads together (they share its kv head): blocks (ATT_G, T), a warp
// takes 32 positions at a time (a chunk), a lane 8 of the 256 dims; K / V rows read once for the 8 heads. Each block keeps a running
// max / sum / output per head over its chunks (in chunk order), k_w_attn2c adds the blocks in block order. pl: the positions to
// attend (QSA's), nullptr: 0 .. pos0 + t. Every sum's order depends only on the token's positions, not on T.
constexpr int ATT_G = 56;
__global__ void __launch_bounds__(256) k_w_attn2(const float* __restrict__ qkv, const float* __restrict__ K, const float* __restrict__ V,
                                                 const int* __restrict__ ppos, const int* __restrict__ pl, const int* __restrict__ pln, int plstride,
                                                 float scale, float* __restrict__ part, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = pl ? pln[t] : ppos[0] + t + 1;
    const int* plist = pl ? pl + (size_t) t * plstride : nullptr;
    __shared__ float sc[8][8][33];   // a warp's chunk scores: [warp][head][position] (padded)
    // the lane's 8 dims of the 8 heads' q (roped by k_w_attn_prep)
    float q[8][8];
    const float* qt = qkv + (size_t) t * 4608;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float4 a = *(const float4*) (qt + h * 512 + 8 * lane), b = *(const float4*) (qt + h * 512 + 8 * lane + 4);
        q[h][0] = a.x, q[h][1] = a.y, q[h][2] = a.z, q[h][3] = a.w, q[h][4] = b.x, q[h][5] = b.y, q[h][6] = b.z, q[h][7] = b.w;
    }
    float m[8], l[8], acc[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        m[h] = -INFINITY, l[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
    }
    const int nch = (n + 31) / 32;
    for (int c = blockIdx.x * 8 + warp; c < nch; c += gridDim.x * 8) {
        const int j0 = c * 32, jn = min(32, n - j0);
        // scores: a position at a time, the 8 heads' partial dots reduced across the lanes (9 shuffles for 8 values)
        for (int j = 0; j < jn; ++j) {
            const int p = plist ? plist[j0 + j] : j0 + j;
            const float4 ka = __ldg((const float4*) (K + (size_t) p * 256 + 8 * lane)), kb = __ldg((const float4*) (K + (size_t) p * 256 + 8 * lane + 4));
            const float kv[8] = {ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w};
            float d[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < 8; ++i) a += q[h][i] * kv[i];
                d[h] = a;
            }
            // xor 16: lanes < 16 keep heads 0..3, others 4..7
            const bool up16 = lane & 16;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float send = up16 ? d[h] : d[h + 4];
                const float got = __shfl_xor_sync(0xffffffffu, send, 16);
                d[h] = (up16 ? d[h + 4] : d[h]) + got;
            }
            const bool up8 = lane & 8;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float send = up8 ? d[h] : d[h + 2];
                const float got = __shfl_xor_sync(0xffffffffu, send, 8);
                d[h] = (up8 ? d[h + 2] : d[h]) + got;
            }
            const bool up4 = lane & 4;
            {
                const float send = up4 ? d[0] : d[1];
                const float got = __shfl_xor_sync(0xffffffffu, send, 4);
                d[0] = (up4 ? d[1] : d[0]) + got;
            }
            d[0] += __shfl_xor_sync(0xffffffffu, d[0], 2);
            d[0] += __shfl_xor_sync(0xffffffffu, d[0], 1);
            // lane bits 4, 3, 2 name the head: 4 (lane & 16) + 2 (lane & 8) + (lane & 4)
            const int hh = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
            if ((lane & 3) == 0) sc[warp][hh][j] = d[0] * scale;
        }
        __syncwarp();
        // the chunk's max and exp per head, merged into the running max / sum; then the V rows
        float cm[8], ce[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float v = lane < jn ? sc[warp][h][lane] : -INFINITY;
            float mx = v;
#pragma unroll
            for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float e = lane < jn ? __expf(v - mx) : 0.f;
            __syncwarp();
            sc[warp][h][lane] = e;
            float se = e;
#pragma unroll
            for (int o = 16; o; o >>= 1) se += __shfl_xor_sync(0xffffffffu, se, o);
            const float nm = fmaxf(m[h], mx);
            const float fo = __expf(m[h] - nm), fc = __expf(mx - nm);
            l[h] = l[h] * fo + se * fc;
            m[h] = nm;
            cm[h] = fo, ce[h] = fc;
        }
        __syncwarp();
        float ca[8][8];
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) ca[h][i] = 0.f;
        for (int j = 0; j < jn; ++j) {
            const int p = plist ? plist[j0 + j] : j0 + j;
            const float4 va = __ldg((const float4*) (V + (size_t) p * 256 + 8 * lane)), vb = __ldg((const float4*) (V + (size_t) p * 256 + 8 * lane + 4));
            const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float e = sc[warp][h][j];
#pragma unroll
                for (int i = 0; i < 8; ++i) ca[h][i] += e * vv[i];
            }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = acc[h][i] * cm[h] + ca[h][i] * ce[h];
        __syncwarp();
    }
    // each warp's part: [t][slot = block * 8 + warp][head][m, l, 256 outputs]; only the slots < the chunks are written (k_w_attn2c)
    if (blockIdx.x * 8 + warp < nch) {
        float* pp = part + ((size_t) t * gridDim.x * 8 + blockIdx.x * 8 + warp) * 8 * 258;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int i = 0; i < 8; ++i) pp[h * 258 + 2 + 8 * lane + i] = acc[h][i];
            if (lane == 0) pp[h * 258] = m[h], pp[h * 258 + 1] = l[h];
        }
    }
}

// ---- QSA (Qwen4's sparse attention, llama.cpp 72a780e): an indexer of 4 heads x 128 scores blocks of 4 positions; a token at
// position r sees the nv = (r + 1) / 4 complete blocks; with nv > 512 it attends to the top 512 blocks' positions plus its own
// incomplete block's ("the tail"), else to every position (QSA is then dense). Raw and pooled keys are rounded to f16 as in
// llama.cpp's f16 cache.
constexpr int QSA_TOP = 512, QSA_PL = 4 * QSA_TOP + 4, IDX_D = 128, IDX_H = 4;
__device__ __forceinline__ float f16r(float v) { return __half2float(__float2half_rn(v)); }
// Q4E_MTP_WINDOW: the first live complete block of a token at position r under a ring of ring cells (ring / 4 pooled blocks); 0: linear
__host__ __device__ __forceinline__ int qsa_blo(int r, int ring) {
    if (!ring) return 0;
    const int v = (r >> 2) - (ring >> 2) + 1;
    return v > 0 ? v : 0;
}
// Q4E_MTP_WINDOW: the ring's physical cells: 2 * ring positions and ring / 2 pooled blocks (2 * ring / 4). The doubled cells keep a
// window's later tokens, written by k_w_attn_prep / k_idx_kp before its attention and indexer run, from overwriting the oldest live
// positions of the same window (the last ring positions before the window); ring 0: linear, the position / block itself
__device__ __forceinline__ size_t ring_pos_cell(int p, int ring) {
    return ring ? ((size_t) p & (size_t) (2 * ring - 1)) : (size_t) p;
}
__device__ __forceinline__ size_t ring_blk_cell(int b, int ring) {
    return ring ? ((size_t) b & (size_t) ((ring >> 1) - 1)) : (size_t) b;
}
// k_idx_score_w's grid blocks a ring needs: the live blocks of a window (ring / 4 plus alignment and tokens; +2 covers the worst
// alignment and T <= 16)
inline int qsa_ring_tiles(int ring) { return ring ? ((ring >> 2) + 63) / 64 + 2 : 0; }
// the windows from this position on attend to QSA's selection (a token r with (r + 1) / 4 > QSA_TOP visible blocks); the graphs of
// shorter windows leave the indexer's q and the selection out (only its keys are kept)
constexpr int QSA_LONG = 4 * QSA_TOP + 3;
// the windows and deep reads select with k_sel_* from this many visible blocks on (5 Dec: at 7.5k blocks k_idx_sel, one block a
// token, was 0.2 ms a window faster; at 196k it would take ~1.5 ms a layer)
constexpr int SEL_DEEP = 16384;
constexpr int SEL_G = 16;   // k_sel_bound: blocks a group
// Q4E_SEL_BOUND=0: QSA's deep selection by the histogram passes (k_sel_hist, k_sel_cand) instead of k_sel_bound (the same lists)
inline bool bound_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_SEL_BOUND"); return !(e && std::string(e) == "0"); }();
    return v;
}
// Q4E_SELR=1 (off by default): the tokens before the deep selection select with k_idx_selr (a run of blocks a thread, the scores
// read once; the same lists as k_idx_sel); Q4E_SELR=2: with k_idx_selq (k_idx_selr's runs, three passes into one histogram)
inline int selr_mode() {
    static const int v = [] { const char* e = std::getenv("Q4E_SELR"); return e ? std::atoi(e) : 0; }();
    return v;
}
inline bool selr_on() { return selr_mode() > 0; }
constexpr int SELR_MAX = 32768;   // k_idx_selr<32>: blocks a token at most
// Q4E_SEL_DEEP=n: the windows' tokens select with k_sel_* from n visible blocks on (default SEL_DEEP; 2048 at least; the same
// lists wherever the line is: where fewer than 512 groups hold a visible block k_sel_fin selects over all the scores). A token of
// more than SELR_MAX blocks before the line is k_idx_sel's with Q4E_SELR=1 too (idx_sel1)
inline int sel_deep() {
    static const int v = [] {
        const char* e = std::getenv("Q4E_SEL_DEEP");
        return e ? std::max(std::atoi(e), 4 * QSA_TOP) : SEL_DEEP;
    }();
    return v;
}
// Q4E_OFF=selfu: the deep bound path keeps the old pair k_sel_bound + k_sel_fin<true> (the same lists); k_sel_fused<true> otherwise
inline bool sel_fused_on() {
    static const bool v = [] {
        const char *eo = std::getenv("Q4E_OFF"), *en = std::getenv("Q4E_ON");
        const std::string o = eo ? eo : "", n = en ? en : "";
        auto has = [](const std::string& s, const char* w) {
            return ("," + s + ",").find("," + std::string(w) + ",") != std::string::npos;
        };
        const bool selfast = has(n, "selfast") || !has(o, "selfast");
        return selfast && !has(o, "selfu") && bound_on() && !has(o, "idxw") && sel_deep() >= SEL_DEEP;
    }();
    return v;
}
// iqr [t][512]: the indexer's q (4 x 128, its projection of the attention's input). Blocks (4, T) of 128: block h makes q head h
// (rms norm with qn, NEOX RoPE on dims 0..63 at the token's position) into iq [t][512]
// one q head of one token (k_idx_prep's block; row: the token's projection, ld apart)
__device__ __forceinline__ void idx_prep_head(const float* __restrict__ row, const float* __restrict__ qn, int pos, int h, float base, float eps,
                                              float* __restrict__ out, const int* rt) {
    const int i = threadIdx.x;
    const float v = row[h * IDX_D + i];
    const float s = block_sum(v * v);
    __shared__ float tt[IDX_D];
    tt[i] = v * rsqrtf(s / (float) IDX_D + eps) * qn[i];
    __syncthreads();
    float r = tt[i];
    if (i < 64) {
        const int p = i & 31;
        const float th = (float) rot_pos(pos, p, rt) * powf(base, -(float) (2 * p) / 64.f);
        float sn, cs;
        sincosf(th, &sn, &cs);
        r = i < 32 ? tt[i] * cs - tt[i + 32] * sn : tt[i - 32] * sn + tt[i] * cs;
    }
    out[h * IDX_D + i] = r;
}
template <bool MS = false>
__global__ void __launch_bounds__(128) k_idx_prep(const float* __restrict__ iqr, const float* __restrict__ qn, const int* __restrict__ ppos, float base,
                                                  float eps, float* __restrict__ iq, const int* __restrict__ pT, const MTab* __restrict__ mt = nullptr,
                                                  const SPtr* __restrict__ sp = nullptr) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int pos = MS ? mt_pos(mt, t) : ppos[0] + t;
    idx_prep_head(iqr + (size_t) t * IDX_H * IDX_D, qn, pos, blockIdx.x, base, eps, iq + (size_t) t * IDX_H * IDX_D,
                  MS ? sp[mt->slot[mt->re[t]]].rtab : rot_tab());
}
// ik [t][128]: the indexer's k_raw a token, stored (f16) at Kraw; a token that completes a block (position % 4 == 3) makes its pooled
// key: ((k0 + k1) + k2) + k3 of the f16 raw keys (the window's own from ik, earlier ones from Kraw), times 1/4, rms norm with kn, RoPE
// at the block's first position, rounded to f16. Blocks (T) of 128. idx_kp_token: one token's block (ik's rows ld apart).
// ring: Q4E_MTP_WINDOW's window (0: linear): raw key p at cell p & (2 * ring - 1), pooled block b at block b & (ring / 2 - 1)
__device__ __forceinline__ void idx_kp_token(const float* __restrict__ ik, int ld, const float* __restrict__ kn, int pos0, int t, float base, float eps,
                                             __half* __restrict__ Kraw, __half* __restrict__ Kpool, const int* rt, int ring = 0) {
    const int pos = pos0 + t, i = threadIdx.x;
    const size_t rcell = ring_pos_cell(pos, ring);
    Kraw[rcell * IDX_D + i] = __float2half_rn(ik[(size_t) t * ld + i]);
    if ((pos & 3) != 3) return;
    const int b = pos >> 2;
    float kr[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int p = 4 * b + m;
        // position 0 is never written in the MTP layer's cache (its pairs are at positions 1 ..): it is zero, as in linear memory,
        // even when a ring's cell 0 was written by position ring
        kr[m] = p >= pos0 ? f16r(ik[(size_t) (p - pos0) * ld + i])
                          : (ring && p == 0) ? 0.f
                                             : __half2float(Kraw[ring_pos_cell(p, ring) * IDX_D + i]);
    }
    const float v = (((kr[0] + kr[1]) + kr[2]) + kr[3]) * 0.25f;
    const float s = block_sum(v * v);
    __shared__ float tt[IDX_D];
    tt[i] = v * rsqrtf(s / (float) IDX_D + eps) * kn[i];
    __syncthreads();
    float r = tt[i];
    if (i < 64) {
        const int p = i & 31;
        const float th = (float) rot_pos(4 * b, p, rt) * powf(base, -(float) (2 * p) / 64.f);
        float sn, cs;
        sincosf(th, &sn, &cs);
        r = i < 32 ? tt[i] * cs - tt[i + 32] * sn : tt[i - 32] * sn + tt[i] * cs;
    }
    const size_t bcell = ring_blk_cell(b, ring);
    Kpool[bcell * IDX_D + i] = __float2half_rn(r);
}
template <bool MS = false>
__global__ void __launch_bounds__(128) k_idx_kp(const float* __restrict__ ik, const float* __restrict__ kn, const int* __restrict__ ppos, float base,
                                                float eps, __half* __restrict__ Kraw, __half* __restrict__ Kpool, const int* __restrict__ pT,
                                                const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr, int ring = 0) {
    int t = blockIdx.x;
    if (t >= pT[0]) return;
    int pos0;
    const int* rt;
    if constexpr (MS) {   // row t of its entry's slot (t from here: its row there)
        const int e = mt->re[t], s = mt->slot[e];
        ik += (size_t) mt->o[e] * IDX_D, t -= mt->o[e], pos0 = mt->pos[e];
        Kraw = sp[s].Kraw, Kpool = sp[s].Kpool;
        rt = sp[s].rtab;
        ring = sp[s].ring;
    } else {
        pos0 = ppos[0];
        rt = rot_tab();
    }
    idx_kp_token(ik, IDX_D, kn, pos0, t, base, eps, Kraw, Kpool, rt, ring);
}
// Q4E_OFF=i1 turns it off (7 Dec, I1): the windows' indexer q and keys from one projection (iqk [t][ld]: q 0..511, k 512..639) in one
// launch: blocks (5, T) of 128, block h < 4 is k_idx_prep's q head h, block 4 k_idx_kp's token (the same code, the same values)
__global__ void __launch_bounds__(128) k_idx_kpq(const float* __restrict__ iqk, int ld, const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const int* __restrict__ ppos, float base, float eps, float* __restrict__ iq, __half* __restrict__ Kraw,
                                                 __half* __restrict__ Kpool, const int* __restrict__ pT, int ring = 0) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int pos0 = ppos[0];
    if (blockIdx.x < IDX_H) idx_prep_head(iqk + (size_t) t * ld, qn, pos0 + t, blockIdx.x, base, eps, iq + (size_t) t * IDX_H * IDX_D, rot_tab());
    else idx_kp_token(iqk + IDX_H * IDX_D, ld, kn, pos0, t, base, eps, Kraw, Kpool, rot_tab(), ring);
}
// a block-wide exclusive scan of a flag (1024 threads): returns the flags before this thread, total: all of them
__device__ __forceinline__ int scan1024(bool f, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned b = __ballot_sync(0xffffffffu, f);
    const int in = __popc(b & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    if (warp == 0) {
        int v = wsum[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += u;
        }
        wsum[32 + lane] = v;   // inclusive
    }
    __syncthreads();
    total = wsum[32 + 31];
    return (warp ? wsum[32 + warp - 1] : 0) + in;
}
// QSA's block scores: sum over heads of relu(q_h . k_b) / sqrt(128). Four threads a visible block, one a head (its dot in the order
// it always had); the block's first thread adds the four in head order. Blocks (MAXPOS / 256, T) of 256: 64 blocks of keys each (the
// ones past a token's visible blocks return); sc [t][scs]
__global__ void __launch_bounds__(256) k_idx_score(const float* __restrict__ iq, const __half* __restrict__ Kpool, const int* __restrict__ ppos,
                                                   float* __restrict__ sc, int scs, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int r = ppos[0] + t, nv = (r + 1) >> 2;
    if (nv <= QSA_TOP) return;
    if ((int) blockIdx.x * 64 >= nv) return;
    __shared__ __align__(16) float qs[IDX_H * IDX_D];
    for (int e = threadIdx.x; e < IDX_H * IDX_D; e += blockDim.x) qs[e] = iq[(size_t) t * IDX_H * IDX_D + e];
    __syncthreads();
    const int j = (int) blockIdx.x * 64 + (threadIdx.x >> 2), h = threadIdx.x & 3;
    const bool live = j < nv;
    float d = 0.f;
    if (live) {
        const __half* kp = Kpool + (size_t) j * IDX_D;
#pragma unroll 8
        for (int c = 0; c < IDX_D / 4; ++c) {
            const float4 kk = ldh4(kp + 4 * c);
            const float4 qq = *(const float4*) &qs[h * IDX_D + 4 * c];
            d += qq.x * kk.x + qq.y * kk.y + qq.z * kk.z + qq.w * kk.w;
        }
    }
    const int l0 = (threadIdx.x & 31) & ~3;
    float dh[IDX_H];
#pragma unroll
    for (int i = 0; i < IDX_H; ++i) dh[i] = __shfl_sync(0xffffffffu, d, l0 + i);
    if (h == 0 && live) {
        float score = 0.f;
#pragma unroll
        for (int i = 0; i < IDX_H; ++i) score += fmaxf(dh[i], 0.f) * 0.08838834764831845f;
        sc[(size_t) t * scs + j] = score;
    }
}
// k_idx_score for every token of a window from one read of the keys (5 Dec, long contexts: the keys are 256 B a block, read once a
// window, not once a token): blocks (MAXPOS / 256) of 256, thread (block j, head h) keeps its dots of all T tokens, each made as
// k_idx_score makes it (the same products, order and bits); q of the T tokens in shared memory (dynamic: T x 2 KB)
template <bool MS = false, bool LP = false>
__global__ void __launch_bounds__(256) k_idx_score_w(const float* __restrict__ iq, const __half* __restrict__ Kpool, const int* __restrict__ ppos,
                                                     float* __restrict__ sc, int scs, const int* __restrict__ pT, float* __restrict__ gm = nullptr,
                                                     const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr, int ring = 0) {
    int T, r0;
    if constexpr (MS) {   // entry blockIdx.y's rows over its slot's keys
        const int e = blockIdx.y;
        if (e >= mt->n) return;
        T = mt->r[e], r0 = mt->pos[e];
        iq += (size_t) mt->o[e] * IDX_H * IDX_D, sc += (size_t) mt->o[e] * scs;
        Kpool = sp[mt->slot[e]].Kpool;
        ring = sp[mt->slot[e]].ring;
    } else {
        T = pT[0], r0 = ppos[0];
    }
    const int nvl = (r0 + T) >> 2;   // the last token's visible blocks
    const int tile0 = ring ? (qsa_blo(r0, ring) / 64) : 0;   // the first ring tile (0: linear)
    if (nvl <= QSA_TOP || (tile0 + (int) blockIdx.x) * 64 >= nvl) return;
    extern __shared__ __align__(16) float qw[];   // [t][IDX_H * IDX_D]
    for (int e = threadIdx.x; e < T * IDX_H * IDX_D; e += blockDim.x) qw[e] = iq[e];
    __syncthreads();
    // the tile's 64 keys staged in shared memory a half (64 dims) at a time, 8-byte loads in order (6 Dec: each thread read its key
    // row alone, 8 rows 256 B apart a warp access, ~1/8 of the bandwidth); rows 68 halves apart (no bank conflicts). The same sums
    __shared__ __align__(16) __half ks[64][68];
    // MS: a block takes tiles blockIdx.x, + gridDim.x, .. (a grid of a few blocks an entry: most entries see few tiles); else its own
    // (LP, Q4E_IDX_GRID=n: one conversation's windows over a grid of n blocks the same way, instead of MAXPOS / 256 blocks of
    // which all past the visible tiles only start and return; each tile's scores are made as before). ring: the tiles over the
    // live blocks only, from tile0 to the last token's visible blocks, one pass a block (the grid covers them)
    for (int bx = blockIdx.x + tile0;; bx += gridDim.x) {
    const int j = bx * 64 + (threadIdx.x >> 2), h = threadIdx.x & 3;
    float d[TMAX];
#pragma unroll
    for (int t = 0; t < TMAX; ++t) d[t] = 0.f;
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
        __syncthreads();   // the half or tile before read
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int e = threadIdx.x + 256 * u, row = e >> 4, part = e & 15, jr = bx * 64 + row;
            const uint2 v = jr < nvl ? __ldg((const uint2*) (Kpool + ring_blk_cell(jr, ring) * IDX_D + 64 * hf + 4 * part))
                                     : make_uint2(0u, 0u);
            *(uint2*) &ks[row][4 * part] = v;
        }
        __syncthreads();
        if (j < nvl) {
            const __half* kp = &ks[threadIdx.x >> 2][0];
#pragma unroll 4
            for (int c = 0; c < IDX_D / 8; ++c) {
                const float4 kk = h4f(*(const uint2*) (kp + 4 * c));
#pragma unroll
                for (int t = 0; t < TMAX; ++t)
                    if (t < T) {
                        const float4 qq = *(const float4*) &qw[t * IDX_H * IDX_D + h * IDX_D + 64 * hf + 4 * c];
                        d[t] += qq.x * kk.x + qq.y * kk.y + qq.z * kk.z + qq.w * kk.w;
                    }
            }
        }
    }
    const int l0 = (threadIdx.x & 31) & ~3;
    __shared__ int gmx[TMAX][4];   // k_sel_bound's group maxima of this tile of 64 blocks (score bits; -1: none visible)
    if (gm) {
        for (int e = threadIdx.x; e < TMAX * 4; e += blockDim.x) gmx[e >> 2][e & 3] = -1;
        __syncthreads();
    }
    const int jl = threadIdx.x >> 2, q = (jl >> 2) & 3;   // the block's place in the tile, its group's quarter
#pragma unroll
    for (int t = 0; t < TMAX; ++t) {
        if (t >= T) break;
        float dh[IDX_H];
#pragma unroll
        for (int i = 0; i < IDX_H; ++i) dh[i] = __shfl_sync(0xffffffffu, d[t], l0 + i);
        const int nv = (r0 + t + 1) >> 2;
        const bool live = j < nv && (!ring || j >= qsa_blo(r0 + t, ring));
        if (h == 0 && live && nv > QSA_TOP) {
            float score = 0.f;
#pragma unroll
            for (int i = 0; i < IDX_H; ++i) score += fmaxf(dh[i], 0.f) * 0.08838834764831845f;
            sc[(size_t) t * scs + j] = score;
            if (gm) atomicMax(&gmx[t][q], __float_as_int(score));   // scores are >= +0: their bits order as ints
        }
    }
    if (gm) {
        __syncthreads();
        const int gms = scs / SEL_G;
        for (int e = threadIdx.x; e < T * 4; e += blockDim.x) {
            const int v = gmx[e >> 2][e & 3];
            gm[(size_t) (e >> 2) * gms + bx * 4 + (e & 3)] = v < 0 ? -1.f : __int_as_float(v);
        }
    }
    if (ring || !(MS || LP) || (bx + (int) gridDim.x) * 64 >= nvl) break;
    }
}
// Q4E_ON=scorep (7 Dec; on by default since 8 Dec): k_idx_score_w's scores (and group maxima) for windows of exactly TT tokens,
// one conversation. A block keeps tiles blockIdx.x, + gridDim.x, .. (a grid of the blocks that fit at once) and loads its next
// tile's 16 KB into registers while it scores the current one from shared memory: k_idx_score_w's blocks staged a half tile,
// waited for it, then scored it, so each SM had little in flight (7 Dec, 137k: 137 us a layer for 8.8 MB of keys). A whole tile a
// pass. Each dot, each score and each group maximum is made as k_idx_score_w makes it (the same products, order and bits).
// 16 Dec: 128 threads, each taking 2 keys a quad (4 heads): one shared q load (float4 per token and chunk) serves both keys,
// halving q's LDS.128 instructions (the kernel's bottleneck: ~49 vs 69 us at 126k, 84 vs 128 us at T8 on one card). Shared
// memory is exactly 24576 B at TT 4 (4 blocks/SM instead of 3): ks rows 128 halves apart with chunks xor-swizzled by row
// (chunk ch at ch ^ (row & 7)), q columns xor-swizzled by head (c ^ h), and gmx overlaid on ks after the compute barrier.
// MS (7 Dec, Q4E_ON=mscore, step 4): the several conversations' windows, entry blockIdx.y's rows (at most TT, the window's) over its
// slot's keys, as k_idx_score_w<true> takes them (the same dots, scores and bits); no group maxima
template <int TT, bool MS = false>
__global__ void __launch_bounds__(128) k_idx_score_p(const float* __restrict__ iq, const __half* __restrict__ Kpool, const int* __restrict__ ppos,
                                                     float* __restrict__ sc, int scs, float* __restrict__ gm, const MTab* __restrict__ mt = nullptr,
                                                     const SPtr* __restrict__ sp = nullptr) {
    constexpr int KEYS = 64, F = 2, Q = KEYS / F, THREADS = 128, NPRE = 8;
    constexpr int KSB = KEYS * IDX_D * (int) sizeof(__half), QB = TT * IDX_H * IDX_D * (int) sizeof(float);
    __shared__ __align__(16) unsigned char smem[KSB + QB];   // ks[64][128] halves, then qw[TT][IDX_H][128] floats
    __half (*ks)[IDX_D] = reinterpret_cast<__half (*)[IDX_D]>(smem);
    float4* q4 = reinterpret_cast<float4*>(smem + KSB);
    int T = TT, r0;
    if constexpr (MS) {
        const int e = blockIdx.y;
        if (e >= mt->n) return;
        T = mt->r[e], r0 = mt->pos[e];
        iq += (size_t) mt->o[e] * IDX_H * IDX_D, sc += (size_t) mt->o[e] * scs;
        Kpool = sp[mt->slot[e]].Kpool;
    } else {
        r0 = ppos[0];
    }
    const int nvl = (r0 + T) >> 2;
    int bx = blockIdx.x;
    if (nvl <= QSA_TOP || bx * KEYS >= nvl) return;
    // q rows [t][h] of 32 float4 columns; column c at c ^ h: a warp's 4 heads read 4 bank groups (no padding)
    for (int e = threadIdx.x; e < T * IDX_H * IDX_D; e += THREADS) {
        const int row = e >> 7, d = e & 127, h = row & 3, c = d >> 2;
        reinterpret_cast<float*>(q4)[row * 128 + 4 * (c ^ h) + (d & 3)] = iq[e];
    }
    uint4 pre[NPRE];   // thread's 128 bytes of a tile: rows e / 16, 16 bytes (part e % 16) each, e = threadIdx.x + 128 u
    auto load = [&](int b) {
#pragma unroll
        for (int u = 0; u < NPRE; ++u) {
            const int e = threadIdx.x + THREADS * u, jr = b * KEYS + (e >> 4);
            pre[u] = jr < nvl ? __ldg((const uint4*) (Kpool + (size_t) jr * IDX_D + 8 * (e & 15))) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    load(bx);
    const int quad = threadIdx.x >> 2, h = threadIdx.x & 3, l0 = (threadIdx.x & 31) & ~3;
    const int jlf[F] = {quad, Q + quad};
    for (;;) {
        __syncthreads();   // the tile before read, q staged
#pragma unroll
        for (int u = 0; u < NPRE; ++u) {
            const int e = threadIdx.x + THREADS * u, row = e >> 4, part = e & 15;
            *(uint4*) &ks[row][8 * (part ^ (row & 7))] = pre[u];
        }
        __syncthreads();
        const int nb = bx + (int) gridDim.x;
        if (nb * KEYS < nvl) load(nb);   // in flight while this tile is scored
        const bool ok0 = (bx * KEYS + jlf[0]) < nvl, ok1 = (bx * KEYS + jlf[1]) < nvl;
        const int sw0 = jlf[0] & 7, sw1 = jlf[1] & 7;
        float d[F][TT];
#pragma unroll
        for (int f = 0; f < F; ++f)
#pragma unroll
            for (int t = 0; t < TT; ++t) d[f][t] = 0.f;
#pragma unroll 4
        for (int cc = 0; cc < 16; ++cc) {   // 8 halves (2 chunks of 4) a key and pass; each dot keeps c's order
            const uint4 kv0 = *(const uint4*) &ks[jlf[0]][8 * (cc ^ sw0)];
            const uint4 kv1 = *(const uint4*) &ks[jlf[1]][8 * (cc ^ sw1)];
            const float4 kkA = h4f(make_uint2(kv0.x, kv0.y)), kkB = h4f(make_uint2(kv1.x, kv1.y));
            const int c0 = 2 * cc;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 qq = q4[(t * IDX_H + h) * 32 + (c0 ^ h)];
                if (ok0) d[0][t] += qq.x * kkA.x + qq.y * kkA.y + qq.z * kkA.z + qq.w * kkA.w;
                if (ok1) d[1][t] += qq.x * kkB.x + qq.y * kkB.y + qq.z * kkB.z + qq.w * kkB.w;
            }
            const float4 kkA1 = h4f(make_uint2(kv0.z, kv0.w)), kkB1 = h4f(make_uint2(kv1.z, kv1.w));
            const int c1 = 2 * cc + 1;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float4 qq = q4[(t * IDX_H + h) * 32 + (c1 ^ h)];
                if (ok0) d[0][t] += qq.x * kkA1.x + qq.y * kkA1.y + qq.z * kkA1.z + qq.w * kkA1.w;
                if (ok1) d[1][t] += qq.x * kkB1.x + qq.y * kkB1.y + qq.z * kkB1.z + qq.w * kkB1.w;
            }
        }
        int* gmx = reinterpret_cast<int*>(ks);   // the tile's 64 keys are no longer read: reuse their shared block
        if (gm) {
            __syncthreads();
            for (int e = threadIdx.x; e < TT * 4; e += THREADS) gmx[e] = -1;
            __syncthreads();
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            const int nv = (r0 + t + 1) >> 2;
#pragma unroll
            for (int f = 0; f < F; ++f) {
                float dh[IDX_H];
#pragma unroll
                for (int i = 0; i < IDX_H; ++i) dh[i] = __shfl_sync(0xffffffffu, d[f][t], l0 + i);
                const int jj = jlf[f], j = bx * KEYS + jj;
                if (h == 0 && t < T && j < nv && nv > QSA_TOP) {
                    float score = 0.f;
#pragma unroll
                    for (int i = 0; i < IDX_H; ++i) score += fmaxf(dh[i], 0.f) * 0.08838834764831845f;
                    sc[(size_t) t * scs + j] = score;
                    if (gm) atomicMax(&gmx[t * 4 + ((jj >> 2) & 3)], __float_as_int(score));
                }
            }
        }
        if (gm) {
            __syncthreads();
            const int gms = scs / SEL_G;
            for (int e = threadIdx.x; e < TT * 4; e += THREADS) {
                const int v = gmx[e];
                gm[(size_t) (e >> 2) * gms + bx * 4 + (e & 3)] = v < 0 ? -1.f : __int_as_float(v);
            }
        }
        if (nb * KEYS >= nvl) break;
        bx = nb;
    }
}
// k_idx_score_p's launch for a window of T (1 .. 8) tokens: a grid of the blocks that fit on the card at once, at most maxtiles
// (Q4E_SCOREP_GRID=n: n blocks); false for other T
template <int TT>
inline void idx_score_p_t(const float* iq, const __half* Kpool, const int* ppos, float* sc, int scs, float* gm, int maxtiles, cudaStream_t st) {
    static const int grid = [] {
        if (const char* e = std::getenv("Q4E_SCOREP_GRID")) return std::atoi(e) > 0 ? std::atoi(e) : 1;
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_idx_score_p<TT>, 128, 0);
        return sms * (per > 0 ? per : 1);
    }();
    k_idx_score_p<TT><<<grid < maxtiles ? grid : maxtiles, 128, 0, st>>>(iq, Kpool, ppos, sc, scs, gm);
}
// the several conversations' windows of T (1 .. 8) rows: blocks (the ones that fit / nsl, the layout's entries)
template <int TT>
inline void idx_score_pm_t(const float* iq, float* sc, int scs, int nsl, const MTab* mt, const SPtr* sp, cudaStream_t st) {
    static const int grid = [] {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_idx_score_p<TT, true>, 128, 0);
        return sms * (per > 0 ? per : 1);
    }();
    k_idx_score_p<TT, true><<<dim3(grid / nsl > 1 ? grid / nsl : 1, nsl), 128, 0, st>>>(iq, nullptr, nullptr, sc, scs, nullptr, mt, sp);
}
inline bool idx_score_pm(int T, const float* iq, float* sc, int scs, int nsl, const MTab* mt, const SPtr* sp, cudaStream_t st) {
    switch (T) {
        case 1: idx_score_pm_t<1>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 2: idx_score_pm_t<2>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 3: idx_score_pm_t<3>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 4: idx_score_pm_t<4>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 5: idx_score_pm_t<5>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 6: idx_score_pm_t<6>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 7: idx_score_pm_t<7>(iq, sc, scs, nsl, mt, sp, st); return true;
        case 8: idx_score_pm_t<8>(iq, sc, scs, nsl, mt, sp, st); return true;
        default: return false;
    }
}
inline bool idx_score_p(int T, const float* iq, const __half* Kpool, const int* ppos, float* sc, int scs, float* gm, int maxtiles, cudaStream_t st) {
    switch (T) {
        case 1: idx_score_p_t<1>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 2: idx_score_p_t<2>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 3: idx_score_p_t<3>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 4: idx_score_p_t<4>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 5: idx_score_p_t<5>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 6: idx_score_p_t<6>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 7: idx_score_p_t<7>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        case 8: idx_score_p_t<8>(iq, Kpool, ppos, sc, scs, gm, maxtiles, st); return true;
        default: return false;
    }
}
// a token's selection from k_idx_score's scores: the top 512 (ties: the lower block first) by a radix select on the scores' bits (they
// are >= 0; a histogram a warp, then their sum), then its positions ascending: the blocks' 4 each and the tail. pl [t][QSA_PL],
// pln [t] (0: dense). Blocks (T) of 1024
template <bool MS = false>
__global__ void __launch_bounds__(1024) k_idx_sel(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, int* __restrict__ pl,
                                                  int* __restrict__ pln, const int* __restrict__ pT, int toff = 0, int deep = 0,
                                                  const MTab* __restrict__ mt = nullptr, int from = 0, int ring = 0) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = MS ? mt_pos(mt, t) : ppos[0] + toff + t, nv = (r + 1) >> 2;   // toff: the tokens before this launch's (the read's parts)
    if (deep && nv >= deep) return;   // k_sel_* take it
    if (nv < from) return;            // (msel: k_idx_selq took the rows of fewer blocks)
    if (nv <= QSA_TOP) {
        if (threadIdx.x == 0) pln[t] = 0;
        return;
    }
    // ring: the live complete blocks are blo .. nv - 1 (QSA_TOP selected among them); their positions are still 4 j + m
    const int blo = qsa_blo(r, ring), nc = nv - blo;
    if (ring) Q4E_ASSERT(nc > QSA_TOP, "q4e chk: k_idx_sel ring r %d: %d live blocks\n", r, nc);
    __shared__ int wh[32][256];
    __shared__ int wsum[64];
    __shared__ unsigned pfx_s;
    __shared__ int kth_s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* st = sc + (size_t) t * scs;
    // radix select: the key of the 512th largest score, and how many of the keys equal to it are taken
    unsigned prefix = 0, mask = 0;
    int kth = QSA_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int e = threadIdx.x; e < 32 * 256; e += blockDim.x) (&wh[0][0])[e] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < nc; i += blockDim.x) {
            const unsigned u = __float_as_uint(st[blo + i]);
            if ((u & mask) == prefix) atomicAdd(&wh[warp][(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            int c = 0;
            for (int w = 0; w < 32; ++w) c += wh[w][threadIdx.x];
            wh[0][threadIdx.x] = c;
        }
        __syncthreads();
        if (warp == 0) {   // lane l: bins 255 - 8 l down to 248 - 8 l; the first lane (from the top) where the count reaches kth
            int cnt[8], ls = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) cnt[i] = wh[0][255 - 8 * lane - i], ls += cnt[i];
            int inc = ls;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += u;
            }
            const unsigned hit = __ballot_sync(0xffffffffu, inc >= kth);
            if (lane == __ffs(hit) - 1) {
                int cum = inc - ls, i = 0;
                for (; i < 7; ++i) {
                    if (cum + cnt[i] >= kth) break;
                    cum += cnt[i];
                }
                kth_s = kth - cum;
                pfx_s = prefix | ((unsigned) (255 - 8 * lane - i) << shift);
            }
        }
        __syncthreads();
        kth = kth_s;
        prefix = pfx_s;
        mask |= 255u << shift;
        __syncthreads();
    }
    // the taken blocks in block order: every key above the threshold, and the first kth equal to it
    int run_eq = 0, run_sel = 0;
    int* out = pl + (size_t) t * QSA_PL;
    for (int base = blo; base < nv; base += blockDim.x) {
        const int j = base + threadIdx.x;
        const bool in = j < nv;
        const unsigned u = in ? __float_as_uint(st[j]) : 0u;
        const bool eq = in && u == prefix, gt = in && u > prefix;
        int teq;
        const int eqr = run_eq + scan1024(eq, wsum, teq);
        const bool take = gt || (eq && eqr < kth);
        int tsel;
        const int sr = run_sel + scan1024(take, wsum, tsel);
        if (take)
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                Q4E_ASSERT(sr < QSA_TOP, "q4e chk: k_idx_sel r %d: taken %d of block %d\n", r, sr, j);
                out[4 * sr + m] = 4 * j + m;
            }
        run_eq += teq;
        run_sel += tsel;
    }
    const int ntail = (r + 1) & 3;
    if (threadIdx.x < ntail) out[4 * QSA_TOP + threadIdx.x] = r - ntail + 1 + threadIdx.x;
    if (threadIdx.x == 0) pln[t] = 4 * QSA_TOP + ntail;
}
// a block-wide exclusive scan of a count (1024 threads): returns the counts before this thread, total: all of them
__device__ __forceinline__ int scan1024i(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += u;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += u;
        }
        wsum[32 + lane] = w;   // inclusive
    }
    __syncthreads();
    total = wsum[32 + 31];
    return (warp ? wsum[32 + warp - 1] : 0) + inc - v;
}
// Q4E_SCDUMP=file (8 Dec, a measurement for selecting by the last window's bound; off by default): each row's block scores in
// every indexer layer into host memory, a record of rec floats a row and layer: position, layer, visible blocks, row + 256 T, the scores.
// Rows before from or of more than rec - 4 blocks, and records past nrec, are left out
__global__ void k_sc_dump(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, const int* __restrict__ pT, int layer,
                          float* __restrict__ out, unsigned* __restrict__ cnt, int nrec, int rec, int from) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = ppos[0] + t, nv = (r + 1) >> 2;
    if (r < from || nv <= QSA_TOP || nv > rec - 4) return;
    __shared__ unsigned slot;
    if (threadIdx.x == 0) slot = atomicAdd(cnt, 1u);
    __syncthreads();
    if (slot >= (unsigned) nrec) return;
    float* o = out + (size_t) slot * rec;
    if (threadIdx.x == 0) {
        reinterpret_cast<int*>(o)[0] = r;
        reinterpret_cast<int*>(o)[1] = layer;
        reinterpret_cast<int*>(o)[2] = nv;
        reinterpret_cast<int*>(o)[3] = t | (pT[0] << 8);
    }
    const float* st = sc + (size_t) t * scs;
    for (int j = threadIdx.x; j < nv; j += blockDim.x) o[4 + j] = st[j];
}
// k_idx_sel with the scores read once (6 Dec, Q4E_SELR=1; k_idx_sel reads them from the card's memory in each of its four passes
// and again 1024 at a time for the lists, two scans a time: ~58 us a layer at 30k). Thread i keeps the bits of the blocks i * per ..
// + per - 1 (per: the visible blocks over the 1024 threads, PER at most): the passes count from those, and the lists take two
// scans of the threads' counts (a thread's blocks are a run in block order, the threads in order). The same keys, the same
// threshold, ties to the lower blocks: the same lists. A pass whose threshold bin is taken whole ends the passes (the lists are
// decided). Tokens of up to 1024 * PER visible blocks; blocks (T) of 1024
template <int PER>
__global__ void __launch_bounds__(1024) k_idx_selr(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, int* __restrict__ pl,
                                                   int* __restrict__ pln, const int* __restrict__ pT, int toff = 0, int deep = 0) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = ppos[0] + toff + t, nv = (r + 1) >> 2;
    if (deep && nv >= deep) return;   // k_sel_* take it
    if (nv <= QSA_TOP) {
        if (threadIdx.x == 0) pln[t] = 0;
        return;
    }
    Q4E_ASSERT(nv <= 1024 * PER, "q4e chk: k_idx_selr r %d: %d blocks, %d a thread\n", r, nv, PER);
    __shared__ int wh[32][256];
    __shared__ int wsum[64];
    __shared__ unsigned pfx_s;
    __shared__ int kth_s, done_s;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int per = (nv + 1023) >> 10, j0 = threadIdx.x * per, n = max(min(nv - j0, per), 0);   // this thread's run
    const float* st = sc + (size_t) t * scs + j0;
    unsigned u[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) u[i] = i < n ? __float_as_uint(st[i]) : 0u;
    // radix select: the key of the 512th largest score, and how many of the keys equal to it are taken
    unsigned prefix = 0, mask = 0;
    int kth = QSA_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int e = threadIdx.x; e < 32 * 256; e += blockDim.x) (&wh[0][0])[e] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (i < n && (u[i] & mask) == prefix) atomicAdd(&wh[warp][(u[i] >> shift) & 255], 1);
        __syncthreads();
        if (threadIdx.x < 256) {
            int c = 0;
            for (int w = 0; w < 32; ++w) c += wh[w][threadIdx.x];
            wh[0][threadIdx.x] = c;
        }
        __syncthreads();
        if (warp == 0) {   // as k_idx_sel: the first lane (from the top) where the count reaches kth, then its bin
            int cnt[8], ls = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) cnt[i] = wh[0][255 - 8 * lane - i], ls += cnt[i];
            int inc = ls;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += v;
            }
            const unsigned hit = __ballot_sync(0xffffffffu, inc >= kth);
            if (lane == __ffs(hit) - 1) {
                int cum = inc - ls, i = 0;
                for (; i < 7; ++i) {
                    if (cum + cnt[i] >= kth) break;
                    cum += cnt[i];
                }
                kth_s = kth - cum;
                pfx_s = prefix | ((unsigned) (255 - 8 * lane - i) << shift);
                done_s = cnt[i] == kth - cum;   // every key of the bin is taken: the bits below decide nothing
            }
        }
        __syncthreads();
        kth = kth_s;
        prefix = pfx_s;
        mask |= 255u << shift;
        if (done_s) break;
    }
    // the taken blocks in block order: every key above the threshold, and the first kth equal to it (keys: the bits under mask)
    int ngt = 0, neq = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const unsigned um = u[i] & mask;
        ngt += i < n && um > prefix;
        neq += i < n && um == prefix;
    }
    int teq, tsel;
    const int eq0 = scan1024i(neq, wsum, teq);                // the equal keys before this thread's
    const int eqt = min(max(kth - eq0, 0), neq);              // of its own, the first eqt are taken
    int s = scan1024i(ngt + eqt, wsum, tsel), e = eq0;        // the taken before this thread's
    int* out = pl + (size_t) t * QSA_PL;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const unsigned um = u[i] & mask;
        const bool eq = i < n && um == prefix, take = (i < n && um > prefix) || (eq && e < kth);
        e += eq;
        if (take) {
            Q4E_ASSERT(s < QSA_TOP, "q4e chk: k_idx_selr r %d: taken %d of block %d\n", r, s, j0 + i);
#pragma unroll
            for (int m = 0; m < 4; ++m) out[4 * s + m] = 4 * (j0 + i) + m;
            ++s;
        }
    }
    Q4E_ASSERT(tsel == QSA_TOP, "q4e chk: k_idx_selr r %d: %d taken\n", r, tsel);
    const int ntail = (r + 1) & 3;
    if (threadIdx.x < ntail) out[4 * QSA_TOP + threadIdx.x] = r - ntail + 1 + threadIdx.x;
    if (threadIdx.x == 0) pln[t] = 4 * QSA_TOP + ntail;
}
// k_idx_selr with three passes of 12, 12 and 8 bits into one histogram (7 Dec, Q4E_SELR=2): k_idx_selr's first pass (the sign and 7
// of the exponent's bits) decides almost nothing on these scores, and its histogram a warp takes a sum of 32 a bin. Thread x counts
// bins nb - 1 - 4 x down to nb - 4 - 4 x (from the top) and one scan (scan1024i) finds the thread with the threshold's bin. The keys
// are the same 32 bits, the same threshold, ties to the lower blocks: the same lists. Tokens of up to 1024 * PER visible blocks;
// blocks (T) of 1024
// MS (7 Dec, Q4E_ON=msel): the several conversations' windows, a row's position from the layout (as k_idx_sel<true>)
template <int PER, bool MS = false>
__global__ void __launch_bounds__(1024) k_idx_selq(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, int* __restrict__ pl,
                                                   int* __restrict__ pln, const int* __restrict__ pT, int toff = 0, int deep = 0,
                                                   const MTab* __restrict__ mt = nullptr) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = MS ? mt_pos(mt, t) : ppos[0] + toff + t, nv = (r + 1) >> 2;
    if (deep && nv >= deep) return;   // k_sel_* take it
    if (nv <= QSA_TOP) {
        if (threadIdx.x == 0) pln[t] = 0;
        return;
    }
    Q4E_ASSERT(nv <= 1024 * PER, "q4e chk: k_idx_selq r %d: %d blocks, %d a thread\n", r, nv, PER);
    __shared__ int hb[4096];
    __shared__ int wsum[64];
    __shared__ unsigned pfx_s;
    __shared__ int kth_s, done_s;
    const int per = (nv + 1023) >> 10, j0 = threadIdx.x * per, n = max(min(nv - j0, per), 0);   // this thread's run
    const float* st = sc + (size_t) t * scs + j0;
    unsigned u[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) u[i] = i < n ? __float_as_uint(st[i]) : 0u;
    // radix select: the key of the 512th largest score, and how many of the keys equal to it are taken
    unsigned prefix = 0, mask = 0;
    int kth = QSA_TOP;
#pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        const int sh = p == 0 ? 20 : p == 1 ? 8 : 0, nb = p == 2 ? 256 : 4096;
        for (int e = threadIdx.x; e < nb; e += blockDim.x) hb[e] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (i < n && (u[i] & mask) == prefix) atomicAdd(&hb[(u[i] >> sh) & (nb - 1)], 1);
        __syncthreads();
        int c[4], ls = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = nb - 1 - 4 * (int) threadIdx.x - i;
            c[i] = b >= 0 ? hb[b] : 0;
            ls += c[i];
        }
        int tot;
        int cum = scan1024i(ls, wsum, tot);   // the keys in the bins above this thread's
        if (cum < kth && cum + ls >= kth) {   // the one thread with the threshold's bin
            int i = 0;
            for (; i < 3; ++i) {
                if (cum + c[i] >= kth) break;
                cum += c[i];
            }
            kth_s = kth - cum;
            pfx_s = prefix | ((unsigned) (nb - 1 - 4 * (int) threadIdx.x - i) << sh);
            done_s = c[i] == kth - cum;   // every key of the bin is taken: the bits below decide nothing
        }
        __syncthreads();
        kth = kth_s;
        prefix = pfx_s;
        mask |= (unsigned) (nb - 1) << sh;
        if (done_s) break;
    }
    // the taken blocks in block order (as k_idx_selr)
    int ngt = 0, neq = 0;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const unsigned um = u[i] & mask;
        ngt += i < n && um > prefix;
        neq += i < n && um == prefix;
    }
    int teq, tsel;
    const int eq0 = scan1024i(neq, wsum, teq);
    const int eqt = min(max(kth - eq0, 0), neq);
    int s = scan1024i(ngt + eqt, wsum, tsel), e = eq0;
    int* out = pl + (size_t) t * QSA_PL;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const unsigned um = u[i] & mask;
        const bool eq = i < n && um == prefix, take = (i < n && um > prefix) || (eq && e < kth);
        e += eq;
        if (take) {
            Q4E_ASSERT(s < QSA_TOP, "q4e chk: k_idx_selq r %d: taken %d of block %d\n", r, s, j0 + i);
#pragma unroll
            for (int m = 0; m < 4; ++m) out[4 * s + m] = 4 * (j0 + i) + m;
            ++s;
        }
    }
    Q4E_ASSERT(tsel == QSA_TOP, "q4e chk: k_idx_selq r %d: %d taken\n", r, tsel);
    const int ntail = (r + 1) & 3;
    if (threadIdx.x < ntail) out[4 * QSA_TOP + threadIdx.x] = r - ntail + 1 + threadIdx.x;
    if (threadIdx.x == 0) pln[t] = 4 * QSA_TOP + ntail;
}
// the launch of the one-block selection for tn tokens: k_idx_selr (k_idx_selq) where it is on and its threads hold every block of a
// token the launch selects for (nvmax: the most visible blocks a token of the launch can have; deep: k_idx_sel's), else k_idx_sel
inline void idx_sel1(int tn, cudaStream_t st, const float* sc, int scs, const int* ppos, int* pl, int* pln, const int* pT, int toff, int deep,
                     int nvmax) {
    const int cap = deep ? std::min(deep - 1, nvmax) : nvmax;
    const bool q = selr_mode() == 2;
    if (q && cap <= 1024 * 16) k_idx_selq<16><<<tn, 1024, 0, st>>>(sc, scs, ppos, pl, pln, pT, toff, deep);
    else if (q && cap <= SELR_MAX) k_idx_selq<32><<<tn, 1024, 0, st>>>(sc, scs, ppos, pl, pln, pT, toff, deep);
    else if (selr_on() && cap <= 1024 * 16) k_idx_selr<16><<<tn, 1024, 0, st>>>(sc, scs, ppos, pl, pln, pT, toff, deep);
    else if (selr_on() && cap <= SELR_MAX) k_idx_selr<32><<<tn, 1024, 0, st>>>(sc, scs, ppos, pl, pln, pT, toff, deep);
    else k_idx_sel<<<tn, 1024, 0, st>>>(sc, scs, ppos, pl, pln, pT, toff, deep);
}

// ---- QSA's selection for the windows at depth (5 Dec, long contexts): k_idx_sel is one block a token, which at 768k reads 196k scores
// five times on one SM (~1.5 ms a layer). k_sel_hist (SEL_NB blocks a token) counts the scores' top 12 bits (u >> 19: the exponent
// and 4 bits more; the scores are >= +0), k_sel_cand finds the bin of the 512th largest (every block alike), lists the blocks above
// it (taken) and in it (candidates); k_sel_fin selects among the candidates by their other bits as k_idx_sel does (the same threshold,
// ties to the lower blocks) and writes the positions ascending. More than SEL_CAP candidates: k_sel_fin selects over all the scores.
// The same selection as k_idx_sel
constexpr int SEL_NB = 64, SEL_BINS = 4096, SEL_CAP = 4096;   // SEL_DEEP: from there on (blocks) k_sel_*, before it k_idx_sel
struct SelBuf {
    int* h = nullptr;      // [TMAX][SEL_BINS] (zero between windows: k_sel_fin clears its token's)
    int* cnt = nullptr;    // [TMAX][4]: taken, candidates, the bin, the count above it
    int* gt = nullptr;     // [TMAX][QSA_TOP]
    int2* cand = nullptr;  // [TMAX][SEL_CAP]: block, score bits
    float* gm = nullptr;   // k_sel_bound: [rows][row's blocks / SEL_G] the groups' largest scores (-1: none visible)
    int deep = SEL_DEEP;   // a token of that many visible blocks or more is k_sel_*'s (the windows: sel_deep())
};
__global__ void __launch_bounds__(256) k_sel_hist(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, const int* __restrict__ pT,
                                                  SelBuf sb, int toff = 0) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int nv = (ppos[0] + toff + t + 1) >> 2;
    if (nv < sb.deep) return;
    if (nv <= QSA_TOP) return;
    __shared__ int hs[SEL_BINS];
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x) hs[i] = 0;
    __syncthreads();
    const int per = (nv + SEL_NB - 1) / SEL_NB, j0 = blockIdx.x * per, j1 = min(nv, j0 + per);
    const float* st = sc + (size_t) t * scs;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) atomicAdd(&hs[__float_as_uint(st[j]) >> 19], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x)
        if (hs[i]) atomicAdd(&sb.h[t * SEL_BINS + i], hs[i]);
}
__global__ void __launch_bounds__(256) k_sel_cand(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, const int* __restrict__ pT,
                                                  SelBuf sb, int toff = 0) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int nv = (ppos[0] + toff + t + 1) >> 2;
    if (nv < sb.deep) return;
    if (nv <= QSA_TOP) return;
    __shared__ int cum[256];
    __shared__ int bstar_s, above_s;
    const int* h = sb.h + t * SEL_BINS;
    const int tid = threadIdx.x;   // bins SEL_BINS - 1 - 16 tid - k, k = 0..15 (from the top)
    int s = 0;
    for (int k = 0; k < 16; ++k) s += h[SEL_BINS - 1 - 16 * tid - k];
    cum[tid] = s;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = tid >= o ? cum[tid - o] : 0;
        __syncthreads();
        cum[tid] += v;
        __syncthreads();
    }
    const int incl = cum[tid], excl = tid ? cum[tid - 1] : 0;
    if (excl < QSA_TOP && incl >= QSA_TOP) {
        int c = excl;
        for (int k = 0; k < 16; ++k) {
            const int b = SEL_BINS - 1 - 16 * tid - k;
            if (c + h[b] >= QSA_TOP) {
                bstar_s = b, above_s = c;
                break;
            }
            c += h[b];
        }
    }
    __syncthreads();
    const int bstar = bstar_s;
    if (blockIdx.x == 0 && tid == 0) sb.cnt[t * 4 + 2] = bstar, sb.cnt[t * 4 + 3] = above_s;
    const int per = (nv + SEL_NB - 1) / SEL_NB, j0 = blockIdx.x * per, j1 = min(nv, j0 + per);
    const float* st = sc + (size_t) t * scs;
    for (int j = j0 + tid; j < j1; j += blockDim.x) {
        const unsigned u = __float_as_uint(st[j]);
        const int b = (int) (u >> 19);
        if (b > bstar) {
            sb.gt[t * QSA_TOP + atomicAdd(&sb.cnt[t * 4], 1)] = j;
        } else if (b == bstar) {
            const int i = atomicAdd(&sb.cnt[t * 4 + 1], 1);
            if (i < SEL_CAP) sb.cand[t * SEL_CAP + i] = make_int2(j, (int) u);
        }
    }
}
// a radix pass over n keys u(i) that match prefix under mask: the bin (u >> shift) & 255, counted from the top, where kth is reached;
// prefix and kth updated (k_idx_sel's warp-0 rule). All threads of the block; hist: 256 ints of shared memory
template <class U>
__device__ void sel_pass(U u, int n, int shift, unsigned& prefix, unsigned& mask, int& kth, int* hist, unsigned* pfx_s, int* kth_s) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned v = u(i);
        if ((v & mask) == prefix) atomicAdd(&hist[(v >> shift) & 255], 1);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        int cnt[8], ls = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) cnt[i] = hist[255 - 8 * lane - i], ls += cnt[i];
        int inc = ls;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        const unsigned hit = __ballot_sync(0xffffffffu, inc >= kth);
        if (lane == __ffs(hit) - 1) {
            int c = inc - ls, i = 0;
            for (; i < 7; ++i) {
                if (c + cnt[i] >= kth) break;
                c += cnt[i];
            }
            *kth_s = kth - c;
            *pfx_s = prefix | ((unsigned) (255 - 8 * lane - i) << shift);
        }
    }
    __syncthreads();
    kth = *kth_s;
    prefix = *pfx_s;
    mask |= 255u << shift;
    __syncthreads();
}
// ascending sort of a[0..n) (n a power of 2) by the whole block
__device__ void sort_block(int* a, int n) {
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int x = a[i], y = a[ixj];
                    if ((x > y) == ((i & k) == 0)) a[i] = y, a[ixj] = x;
                }
            }
            __syncthreads();
        }
}
// QSA's selection from a bound (5 Dec): the visible blocks' scores in groups of SEL_G = 16 (group 4 g' + q: the blocks
// 64 g' + 4 q + l + 16 i of tile g' of 64, quarter q, as k_pf_idx_score's threads hold them), each group's largest score written with
// the scores (gm; -1 when no block of it is visible). The 512th largest group maximum L is no more than the 512th largest score
// (512 groups hold a score >= L each), so every block the selection takes scores >= L and lies in a group whose maximum is >= L.
// k_sel_bound lists those blocks as k_sel_fin's candidates (none taken ahead: cnt [0] 0, [1] how many, [2] -1), reading only those
// groups' scores; k_sel_fin selects among them by all 32 bits, as k_idx_sel does over all the scores (the same threshold, ties to the
// lower blocks): the same lists. More than SEL_CAP groups or candidates: k_sel_fin selects over all the scores
__host__ __device__ __forceinline__ int sel_member(int g, int m) { return (g >> 2) * 64 + (g & 3) * 4 + (m & 3) + 16 * (m >> 2); }
__global__ void __launch_bounds__(1024) k_sel_bound(const float* __restrict__ sc, int scs, const float* __restrict__ gm, int gms,
                                                    const int* __restrict__ ppos, const int* __restrict__ pT, SelBuf sb, int toff = 0) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = ppos[0] + toff + t, nv = (r + 1) >> 2;
    if (nv < sb.deep) return;
    F6_MARK(12);
    __shared__ int hist[256], gl[SEL_CAP];
    __shared__ unsigned pfx_s;
    __shared__ int kth_s, ngl_s, nc_s;
    const float* gt = gm + (size_t) t * gms;
    const float* st = sc + (size_t) t * scs;
    const int ng = 4 * ((nv + 63) >> 6);   // the groups of the visible blocks' tiles
    // a group's key: its maximum's bits + 1, 0 for none (scores are >= +0, so the bits order as the values)
    auto key = [&](int g) { const float v = gt[g]; return v >= 0.f ? __float_as_uint(v) + 1u : 0u; };
    unsigned prefix = 0, mask = 0;
    int kth = QSA_TOP;
    for (int shift = 24; shift >= 0; shift -= 8) sel_pass(key, ng, shift, prefix, mask, kth, hist, &pfx_s, &kth_s);
    int* cnt = sb.cnt + t * 4;
    if (prefix == 0u) {   // fewer than QSA_TOP groups hold a visible block: k_sel_fin over all the scores
        if (threadIdx.x == 0) cnt[0] = 0, cnt[1] = SEL_CAP + 1, cnt[2] = -1, cnt[3] = 0;
        return;
    }
    const unsigned K = prefix, L = prefix - 1u;   // the 512th largest key; the bound's bits
    if (threadIdx.x == 0) ngl_s = 0, nc_s = 0;
    __syncthreads();
    for (int g = threadIdx.x; g < ng; g += blockDim.x)
        if (key(g) >= K) {
            const int i = atomicAdd(&ngl_s, 1);
            if (i < SEL_CAP) gl[i] = g;
        }
    __syncthreads();
    const int ngl = ngl_s;
    if (ngl > SEL_CAP) {
        if (threadIdx.x == 0) cnt[0] = 0, cnt[1] = SEL_CAP + 1, cnt[2] = -1, cnt[3] = 0;
        return;
    }
    int2* C = sb.cand + (size_t) t * SEL_CAP;
    for (int i = threadIdx.x; i < ngl * SEL_G; i += blockDim.x) {
        const int j = sel_member(gl[i >> 4], i & 15);
        if (j >= nv) continue;
        const unsigned u = __float_as_uint(st[j]);
        if (u >= L) {
            const int c = atomicAdd(&nc_s, 1);
            if (c < SEL_CAP) C[c] = make_int2(j, (int) u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = 0, cnt[1] = nc_s, cnt[2] = -1, cnt[3] = 0;
    F6_MARK(13);
}
// BM (Q4E_ON=selfast, 7 Dec; tokens of up to SEL_BMW * 32 visible blocks): the taken blocks marked in a bitmap of the visible
// blocks and written in the bitmap's order (one scan) instead of gathered and put in order by sort_block (45 steps of the whole
// block, each ending in a barrier): the same blocks ascending, the same lists
constexpr int SEL_BMW = 6144;   // 196,608 blocks: 768k positions
template <bool BM = false>
__global__ void __launch_bounds__(1024) k_sel_fin(const float* __restrict__ sc, int scs, const int* __restrict__ ppos, int* __restrict__ pl,
                                                  int* __restrict__ pln, const int* __restrict__ pT, SelBuf sb, int toff = 0) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = ppos[0] + toff + t, nv = (r + 1) >> 2;
    if (nv < sb.deep) return;
    F6_MARK(14);   // k_idx_sel's (dense ones included)
    __shared__ int hist[256], E[SEL_CAP], S[QSA_TOP];
    __shared__ unsigned bm[BM ? SEL_BMW : 1];
    const bool bmo = BM && nv <= SEL_BMW * 32;
    __shared__ unsigned pfx_s;
    __shared__ int kth_s, ne_s, ns_s;
    __shared__ int wsum[64];
    const int ng = sb.cnt[t * 4], nc = sb.cnt[t * 4 + 1], bstar = sb.cnt[t * 4 + 2];
    int* out = pl + (size_t) t * QSA_PL;
    const float* st = sc + (size_t) t * scs;
    if (nc > SEL_CAP) {   // too many in the bin: k_idx_sel's selection over all the scores
        unsigned prefix = 0, mask = 0;
        int kth = QSA_TOP;
        auto u = [&](int j) { return __float_as_uint(st[j]); };
        for (int shift = 24; shift >= 0; shift -= 8) sel_pass(u, nv, shift, prefix, mask, kth, hist, &pfx_s, &kth_s);
        int run_eq = 0, run_sel = 0;
        for (int base = 0; base < nv; base += blockDim.x) {
            const int j = base + threadIdx.x;
            const unsigned v = j < nv ? u(j) : 0u;
            const bool eq = j < nv && v == prefix, gt = j < nv && v > prefix;
            int teq;
            const int eqr = run_eq + scan1024(eq, wsum, teq);
            const bool take = gt || (eq && eqr < kth);
            int tsel;
            const int sr = run_sel + scan1024(take, wsum, tsel);
            if (take)
#pragma unroll
                for (int m = 0; m < 4; ++m) out[4 * sr + m] = 4 * j + m;
            run_eq += teq;
            run_sel += tsel;
        }
    } else {
        const int2* C = sb.cand + t * SEL_CAP;
        auto u = [&](int i) { return (unsigned) C[i].y; };
        unsigned prefix, mask;
        int kth = QSA_TOP - ng;
        if (bstar < 0) {   // k_sel_bound's candidates: every bit
            prefix = 0, mask = 0;
            for (int shift = 24; shift >= 0; shift -= 8) sel_pass(u, nc, shift, prefix, mask, kth, hist, &pfx_s, &kth_s);
        } else {
            prefix = (unsigned) bstar << 19, mask = 0xFFF80000u;
            sel_pass(u, nc, 11, prefix, mask, kth, hist, &pfx_s, &kth_s);
            sel_pass(u, nc, 3, prefix, mask, kth, hist, &pfx_s, &kth_s);
            sel_pass(u, nc, 0, prefix, mask, kth, hist, &pfx_s, &kth_s);
        }
        // the taken: those above the bin, the candidates above the threshold, the kth lowest blocks equal to it
        const int nw = (nv + 31) >> 5;
        if (bmo)
            for (int w = threadIdx.x; w < nw; w += blockDim.x) bm[w] = 0u;
        if (threadIdx.x == 0) ne_s = 0, ns_s = ng;
        __syncthreads();
        auto take = [&](int j) { atomicOr(&bm[j >> 5], 1u << (j & 31)); };
        if (bmo) {
            for (int i = threadIdx.x; i < ng; i += blockDim.x) take(sb.gt[t * QSA_TOP + i]);
        } else {
            for (int i = threadIdx.x; i < ng; i += blockDim.x) S[i] = sb.gt[t * QSA_TOP + i];
            __syncthreads();
        }
        for (int i = threadIdx.x; i < nc; i += blockDim.x) {
            const unsigned v = u(i);
            if (v > prefix) {
                if (bmo) take(C[i].x);
                else S[atomicAdd(&ns_s, 1)] = C[i].x;
            } else if (v == prefix) E[atomicAdd(&ne_s, 1)] = C[i].x;
        }
        __syncthreads();
        const int ne = ne_s;
        int np = 1;
        while (np < ne) np <<= 1;
        for (int i = ne + threadIdx.x; i < np; i += blockDim.x) E[i] = 0x7FFFFFFF;
        __syncthreads();
        sort_block(E, np);
        if (bmo) {   // the bitmap's words a run a thread, in order: a word's blocks ascending
            for (int i = threadIdx.x; i < kth; i += blockDim.x) take(E[i]);
            __syncthreads();
            const int per = (nw + 1023) >> 10, w0 = threadIdx.x * per, w1 = min(nw, w0 + per);
            int c = 0;
            for (int w = w0; w < w1; ++w) c += __popc(bm[w]);
            int total;
            int o = scan1024i(c, wsum, total);
            Q4E_ASSERT(threadIdx.x || total == QSA_TOP, "q4e chk: k_sel_fin r %d: %d taken of %d blocks, ng %d nc %d\n", r, total, nv, ng, nc);
            for (int w = w0; w < w1; ++w)
                for (unsigned b = bm[w]; b; b &= b - 1u, ++o) {
                    const int j = 32 * w + __ffs(b) - 1;
#pragma unroll
                    for (int m = 0; m < 4; ++m) out[4 * o + m] = 4 * j + m;
                }
        } else {
            const int s0 = ns_s;
            for (int i = threadIdx.x; i < kth; i += blockDim.x) S[s0 + i] = E[i];
            __syncthreads();
            sort_block(S, QSA_TOP);
            for (int i = threadIdx.x; i < QSA_TOP; i += blockDim.x) {
                Q4E_ASSERT(S[i] >= 0 && S[i] < nv && (i == 0 || S[i] > S[i - 1]), "q4e chk: k_sel_fin r %d block %d of %d: %d (before %d) ng %d nc %d\n",
                           r, i, nv, S[i], i ? S[i - 1] : -1, ng, nc);
#pragma unroll
                for (int m = 0; m < 4; ++m) out[4 * i + m] = 4 * S[i] + m;
            }
        }
    }
    const int ntail = (r + 1) & 3;
    if (threadIdx.x < ntail) out[4 * QSA_TOP + threadIdx.x] = r - ntail + 1 + threadIdx.x;
    if (threadIdx.x == 0) pln[t] = 4 * QSA_TOP + ntail;
    for (int i = threadIdx.x; i < SEL_BINS; i += blockDim.x) sb.h[t * SEL_BINS + i] = 0;   // for the next window
    if (threadIdx.x < 4) sb.cnt[t * 4 + threadIdx.x] = 0;
    F6_MARK(15);
}

// ---- K/V in two tiers (5 Dec, long contexts): every position's K and V (f16, this card's head) in mapped host memory, and on the card
// a cache of blocks of 4 positions. bt [MAXPOS / 4]: a block's slot in the cache (-1: host memory only, -2: being filled), own [cb]: a
// slot's block, hand: the slot looked at next, ref [cb]: a window's attention read the slot since the hand passed it (a clock: such
// a slot is passed over once; 5 Dec: first in first out evicted the blocks every token picks, and the windows deep in a
// conversation read them from host memory again and again). Without bt the card holds every position at its own row.
// idn (6 Dec, one int a card for all its layers): 1 while the cache is the identity, block b in slot b for every b < cb, with the
// card's rows the same as host memory's (k_kv_ident, Engine::kv_reident): the windows read the card's rows as in one tier (k_w_attn3
// had been 2.4x slower through bt at pos 200), k_kv_claim and k_kv_fill do nothing until a window needs a slot past the cache
// (k_kv_claim sets 0 then; the clock's hand at slot 0 evicts the oldest blocks first)
struct KvTier {
    __half *Kh = nullptr, *Vh = nullptr;
    int *bt = nullptr, *own = nullptr;
    unsigned* hand = nullptr;
    unsigned char* ref = nullptr;
    int* fl = nullptr;   // k_kv_fill's list for k_kv_copy: the count, then KV_MISS blocks and their slots (nullptr: k_kv_fill copies)
    int* idn = nullptr;
    int cb = 0;
    // Q4E_ON=kvrows (6 Dec; a window's own copy of the tier, never the layer's): [TMAX][plstride], k_kv_fill leaves every entry of the
    // window's lists resolved for k_w_attn3, r >= 0: row r of the card's, else position ~r in host memory
    int* rl = nullptr;
    // Q4E_MTP_WINDOW: the MTP draft layer's K/V and QSA keys in a ring over its last ring positions (power of two, 0: linear, the
    // whole context); positions map to 2 * ring physical cells (ring_pos_cell), pooled blocks to ring / 2 blocks (ring_blk_cell),
    // and the layer attends to the last ring / 4 complete blocks plus its incomplete tail (ring - 3 .. ring positions depending on
    // the query's r % 4; exactly ring when r % 4 == 3)
    int ring = 0;
};
// the cache as the identity: block b in slot b for b < cb, the rest in host memory, every slot unreferenced, the hand at slot 0, idn 1
// (the rows of the slots must be host memory's already, or be written before they are read)
__global__ void k_kv_ident(KvTier kt, int nb) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += gridDim.x * blockDim.x) {
        kt.bt[i] = i < kt.cb ? i : -1;
        if (i < kt.cb) kt.own[i] = i, kt.ref[i] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) *kt.hand = 0, *kt.idn = 1;
}
// K or V row of position p: c the card's rows, h the host's (row bytes per c_kv8: kv_row)
__device__ __forceinline__ const uint8_t* kv_at(const __half* c, const __half* h, const int* bt, int p) {
    Q4E_ASSERT(p >= 0 && p < (1 << 21), "q4e chk: kv_at position %d\n", p);
    if (!bt) return kv_row(c, (size_t) p);
    const int s = bt[p >> 2];
    Q4E_ASSERT(s >= -2 && s < (1 << 20), "q4e chk: kv_at position %d slot %d\n", p, s);
    return s >= 0 ? kv_row(c, (size_t) s * 4 + (p & 3)) : kv_row(h, (size_t) p);
}
// Q4E_MTP_WINDOW: a ring position's cell (2 * ring cells); ring 0: linear, p
__device__ __forceinline__ size_t kv_pos_cell(int p, int ring) { return ring_pos_cell(p, ring); }
// slot s of the cache for block b (its old block, if any, falls back to host memory); one thread. Slots of the blocks blo .. bhi
// are passed over: a window's block that still had a slot (from before, kept by k_kv_claim) would otherwise lose it to one of the
// window's own new blocks when its slot is the next in line (5 Dec: K/V written to slot -1 on reading over the end of the
// conversation before)
__device__ __forceinline__ int kv_take(const KvTier& kt, int b, int blo = 1, int bhi = 0) {
    unsigned s;
    int old;
    for (int tries = 0;; ++tries) {   // the clock: a slot read since the hand passed it gets one more round (at most one full turn)
        s = *kt.hand % (unsigned) kt.cb;
        *kt.hand += 1;
        old = kt.own[s];
        if (old >= blo && old <= bhi) continue;
        if (kt.ref && kt.ref[s] && tries < kt.cb) {
            kt.ref[s] = 0;
            continue;
        }
        break;
    }
    if (old >= 0) kt.bt[old] = -1;
    kt.own[s] = b;
    if (kt.ref) kt.ref[s] = 0;
    return (int) s;
}
// kv_take for n blocks blk[0..n) by one warp (5 Dec: one thread took the slots one after another, ~3 us each, and a cold cache after a
// long read asked for hundreds a layer and window): 32 slots looked at a step, by kv_take's rule (a slot of a block in [blo, bhi] is
// passed, a referenced one is passed once with its mark cleared, the others taken in order); slot[i] gets block i's. Where the cache
// puts a block changes no result. All 32 lanes of the warp. fill (k_kv_fill, whose blocks are -2 in the block table until their rows
// are copied): a slot whose block is -2 is one this call gave to another of its blocks, and is passed too (6 Dec: with fewer
// unmarked slots than blocks the hand came round and gave such a slot to a second block, both then read the same rows)
__device__ void kv_take_warp(const KvTier& kt, const int* blk, int* slot, int n, int blo, int bhi, bool fill = false) {
    const int lane = threadIdx.x & 31;
    unsigned hand = *(volatile unsigned*) kt.hand;
    int got = 0;
    for (int seen = 0; got < n; seen += 32) {
        const unsigned s = (hand + lane) % (unsigned) kt.cb;
        const int old = kt.own[s];
        const bool inwin = (old >= blo && old <= bhi) || (fill && old >= 0 && ((volatile int*) kt.bt)[old] == -2);
        const bool refd = !inwin && kt.ref && kt.ref[s] && seen < kt.cb;
        const unsigned el = __ballot_sync(0xffffffffu, !inwin && !refd);
        const int need = n - got;
        int last = 31;   // the last slot this step looks at: the need-th eligible one, or all 32
        if (__popc(el) >= need) {
            unsigned m = el;
            for (int k = 1; k < need; ++k) m &= m - 1;
            last = __ffs(m) - 1;
        }
        if (lane <= last) {
            if (refd) kt.ref[s] = 0;
            else if (el >> lane & 1u) {
                const int i = got + __popc(el & ((1u << lane) - 1u));
                if (old >= 0) kt.bt[old] = -1;
                kt.own[s] = blk[i];
                if (kt.ref) kt.ref[s] = 0;
                slot[i] = (int) s;
            }
        }
        got += __popc(last == 31 ? el : el & ((2u << last) - 1u));
        hand += (unsigned) last + 1u;
    }
    __syncwarp();
    if (lane == 0) *kt.hand = hand;
    __syncwarp();
}
// the window's blocks (positions pos0 .. pos0 + T - 1) get slots where they have none (kv_take_warp, the window's blocks passed
// over); such a block begun before pos0 gets its earlier positions from host memory. One warp, before k_w_attn_prep writes the
// window's K and V
__global__ void k_kv_claim(__half* __restrict__ K, __half* __restrict__ V, KvTier kt, const int* __restrict__ ppos, const int* __restrict__ pT) {
    const int pos0 = ppos[0], T = pT[0], lane = threadIdx.x;
    if (T <= 0) return;   // a window of several conversations without slot 0's
    const int b0 = pos0 >> 2, b1 = (pos0 + T - 1) >> 2;
    if (*(volatile int*) kt.idn && b1 < kt.cb) return;   // the identity holds the window's blocks
    __shared__ int nb[1100], sl[1100];   // the blocks without a slot (a read's half: up to 1,026), their new slots
    int n = 0;
    for (int base = b0; base <= b1; base += 32) {   // in block order
        const int b = base + lane;
        const bool need = b <= b1 && ((volatile int*) kt.bt)[b] < 0;
        const unsigned m = __ballot_sync(0xffffffffu, need);
        if (need) nb[n + __popc(m & ((1u << lane) - 1u))] = b;
        n += __popc(m);
    }
    __syncwarp();
    if (n == 0) return;
    if (lane == 0) *(volatile int*) kt.idn = 0;   // a block past the cache: the clock from here on (the card's other layers too)
    kv_take_warp(kt, nb, sl, n, b0, b1);
    for (int i = lane; i < n; i += 32) kt.bt[nb[i]] = sl[i];
    __syncwarp();
    if (nb[0] == b0 && 4 * b0 < pos0) {   // the first block begun before the window: its earlier rows
        const int s = sl[0];
        const int n4 = kv_row_u4();
        for (int p = 4 * b0; p < pos0; ++p)
            for (int i = lane; i < n4; i += 32) {
                const size_t o = (size_t) s * 4 + (p & 3);
                ((uint4*) kv_row(K, o))[i] = ((const uint4*) kv_row(kt.Kh, (size_t) p))[i];
                ((uint4*) kv_row(V, o))[i] = ((const uint4*) kv_row(kt.Vh, (size_t) p))[i];
            }
    }
}
// the window's selected blocks that were read from host memory are copied into the cache (at most maxmiss a launch, the rest stay in
// host memory): blocks marked -2 once (atomicCAS), slots taken in order by one thread, then a warp a block copies its 4 positions'
// K and V. One block of 1024 after the window's attention
constexpr int KV_MISS = 1024;
__global__ void __launch_bounds__(1024) k_kv_fill(__half* __restrict__ K, __half* __restrict__ V, KvTier kt, const int* __restrict__ pl,
                                                  const int* __restrict__ pln, int plstride, const int* __restrict__ pT, int maxmiss) {
    __shared__ int miss[KV_MISS], slot[KV_MISS];
    __shared__ int nmiss;
    if (*(volatile int*) kt.idn) {   // the identity: every picked block is on the card
        if (kt.fl && threadIdx.x == 0) kt.fl[0] = 0;
        return;
    }
    if (threadIdx.x == 0) nmiss = 0;
    __syncthreads();
    const int T = pT[0];
    for (int t = 0; t < T; ++t) {
        if (pln[t] <= 0) continue;
        for (int k = threadIdx.x; k < QSA_TOP; k += blockDim.x) {
            const int b = pl[(size_t) t * plstride + 4 * k] >> 2;
            const int sb = ((volatile int*) kt.bt)[b];
            if (sb >= 0 && kt.ref) kt.ref[sb] = 1;   // picked and on the card: the clock passes it over (the fill runs first: Q4E_KV_FIRST)
            if (sb != -1 || atomicCAS(kt.bt + b, -1, -2) != -1) continue;
            const int i = atomicAdd(&nmiss, 1);
            if (i < maxmiss) miss[i] = b;
            else kt.bt[b] = -1;
        }
    }
    __syncthreads();
    const int n = min(nmiss, maxmiss);
    if (threadIdx.x < 32) kv_take_warp(kt, miss, slot, n, 1, 0, true);
    __syncthreads();
    if (kt.fl) {   // k_kv_copy copies them
        for (int i = threadIdx.x; i < n; i += blockDim.x) kt.fl[1 + i] = miss[i], kt.fl[1 + KV_MISS + i] = slot[i];
        if (threadIdx.x == 0) kt.fl[0] = n;
        if (!kt.rl) return;   // (kvrows: the block table points at the slots already; k_kv_copy, next on the stream, writes their rows)
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int n4 = 4 * kv_row_u4();   // 4 positions
        for (int i = warp; i < n; i += 32) {
            const int b = miss[i], s = slot[i];
            const uint4* kh = (const uint4*) kv_row(kt.Kh, (size_t) b * 4);
            const uint4* vh = (const uint4*) kv_row(kt.Vh, (size_t) b * 4);
            uint4* kc = (uint4*) kv_row(K, (size_t) s * 4);
            uint4* vc = (uint4*) kv_row(V, (size_t) s * 4);
            for (int e = lane; e < n4; e += 32) kc[e] = kh[e], vc[e] = vh[e];
        }
        __threadfence();
        __syncthreads();
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) kt.bt[miss[i]] = slot[i];
    if (!kt.rl) return;
    // kvrows: the lists' rows resolved once a window, with the clock's marks the attention would make. Where a block is after the
    // slots were taken is where the attention would find it: the same rows in the same order
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        const int nt = pln[t];
        if (nt <= 0) continue;
        const int* pt = pl + (size_t) t * plstride;
        int* rt = kt.rl + (size_t) t * plstride;
        for (int j = threadIdx.x; j < nt; j += blockDim.x) {
            const int p = pt[j], s = ((volatile int*) kt.bt)[p >> 2];
            rt[j] = s >= 0 ? 4 * s + (p & 3) : ~p;
            if (s >= 0 && kt.ref) kt.ref[s] = 1;
        }
    }
}

// k_kv_fill's blocks from host memory into their slots, a warp a block (4 positions of K and V, 16-byte loads), then
// the block table points at them (5 Dec: k_kv_fill alone copied with one block of 8-byte loads; the same rows land in the same slots)
__global__ void __launch_bounds__(256) k_kv_copy(__half* __restrict__ K, __half* __restrict__ V, KvTier kt) {
    const int n = kt.fl[0], lane = threadIdx.x & 31;
    const int n4 = 4 * kv_row_u4();   // 4 positions (f16: 128, int8: 68)
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; i < n; i += (gridDim.x * blockDim.x) >> 5) {
        const int b = kt.fl[1 + i], s = kt.fl[1 + KV_MISS + i];
        const uint4* kh = (const uint4*) kv_row(kt.Kh, (size_t) b * 4);
        const uint4* vh = (const uint4*) kv_row(kt.Vh, (size_t) b * 4);
        uint4* kc = (uint4*) kv_row(K, (size_t) s * 4);
        uint4* vc = (uint4*) kv_row(V, (size_t) s * 4);
        for (int u = lane; u < n4; u += 32) kc[u] = kh[u], vc[u] = vh[u];
        __threadfence();
        __syncwarp();
        if (lane == 0) kt.bt[b] = s;
    }
}

// attention over the window by tiles of 32 positions (the 8 q heads together): blocks (ATT_G, T); a tile's K rows staged in shared
// memory (stride 257: no bank conflicts), thread (head, position) makes a score, the tile's softmax per head merged into the block's
// running max / sum, then its V rows: thread (head, lane) keeps dims lane + 32 i. Tiles a block in tile order, k_w_attn2c adds the
// blocks (slots of one) in block order. pl: QSA's positions (nullptr: 0 .. pos0 + t); kt: the rows' tiers (none: K, V hold all)
// KH (5 Dec): the K and V tiles staged as f16 (their values are f16 already: the same products), 25 KB of shared memory a block
// instead of 42, so an SM runs two blocks (a window's attention at depth is mostly waiting on its rows). KH requires f16 K/V rows:
// with int8 K/V (dequantized f32 values, not f16-exact) the launcher w_attn3 picks KH=false (att_kh() is false) so the tiles
// stay f32, matching prompt dense attention (Q4E_ATT_KH does not round int8 values)
template <bool KH, bool MS = false>
__global__ void __launch_bounds__(256, KH ? 2 : 1) k_w_attn3(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                 const int* __restrict__ ppos, const int* __restrict__ pl, const int* __restrict__ pln, int plstride,
                                                 float scale, float* __restrict__ part, const int* __restrict__ pT, KvTier kt = KvTier{},
                                                 const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    Q4E_CHECK(!(KH && c_kv8), "q4e chk: k_w_attn3<true> with int8 K/V (f16 staging would round the dequantized values)\n");
    int pos, ring;
    if constexpr (MS) {   // the row's slot's K / V (slot 0's in two tiers when it has them)
        const int e = mt->re[t], s = mt->slot[e];
        pos = mt->pos[e] + t - mt->o[e];
        K = sp[s].Kc, V = sp[s].Vc;
        if (s != 0) kt = KvTier{};
        ring = sp[s].ring;
    } else {
        pos = ppos[0] + t;
        ring = kt.ring;
    }
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool sparse = pl && pln[t] > 0;
    const int n = sparse ? pln[t] : pos + 1;
    const int* plist = sparse ? pl + (size_t) t * plstride : nullptr;
    const int ntile = (n + 31) / 32;
    if ((int) blockIdx.x >= ntile) return;
    const int* bt = kt.bt && !*(volatile int*) kt.idn ? kt.bt : nullptr;   // the identity: the card's rows as in one tier
    // kvrows: the list's rows as k_kv_fill resolved them, no block table on the way to a row (the same rows)
    const int* rl = bt && sparse && kt.rl ? kt.rl + (size_t) t * plstride : nullptr;
    __shared__ __align__(16) float qs[8][256];
    __shared__ __align__(16) float kvf[KH ? 32 * 129 : 32 * 257];   // KH: __half [32][258], else float [32][257]
    float (*kv)[257] = (float (*)[257]) kvf;
    __half (*kvh)[258] = (__half (*)[258]) kvf;
    __shared__ float es[8][32];
    const float* qt = qkv + (size_t) t * 4608;
    for (int e = threadIdx.x; e < 8 * 64; e += 256) ((float4*) qs)[e] = *(const float4*) (qt + (e >> 6) * 512 + 4 * (e & 63));
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
        const int j0 = tile * 32, jn = min(32, n - j0);
        // the tile's K and V rows: 8 float4 a thread each, all loads issued at once (V's kept in registers until the scores are done)
        float4 kr[8], vr[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            if (rl) {   // (a position's 64 threads are two whole warps: the branch is one a warp)
                const int r = j < jn ? rl[j0 + j] : 0;
                if (j >= jn) kr[u] = vr[u] = make_float4(0.f, 0.f, 0.f, 0.f);
                else if (r >= 0) {
                    kr[u] = kv_ld4(kv_row(K, (size_t) r), d4), vr[u] = kv_ld4(kv_row(V, (size_t) r), d4);
                } else {
                    kr[u] = kv_ld4(kv_row(kt.Kh, (size_t) ~r), d4), vr[u] = kv_ld4(kv_row(kt.Vh, (size_t) ~r), d4);
                }
                continue;
            }
            const int p = j < jn ? (plist ? plist[j0 + j] : j0 + j) : 0;
            if (bt) {   // (the clock: a row's slot marked as read)
                if (j < jn && d4 == 0 && kt.ref) {
                    const int s = bt[p >> 2];
                    if (s >= 0) kt.ref[s] = 1;
                }
                kr[u] = j < jn ? kv_ld4(kv_at(K, kt.Kh, bt, p), d4) : make_float4(0.f, 0.f, 0.f, 0.f);
                vr[u] = j < jn ? kv_ld4(kv_at(V, kt.Vh, bt, p), d4) : make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                const size_t cell = kv_pos_cell(p, ring);
                // position 0 is never written in the MTP layer's cache: zero, even when a ring's cell 0 holds a later position
                const bool ld = j < jn && !(ring && p == 0);
                kr[u] = ld ? kv_ld4(kv_row(K, cell), d4) : make_float4(0.f, 0.f, 0.f, 0.f);
                vr[u] = ld ? kv_ld4(kv_row(V, cell), d4) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            if (KH) {
                *(half2*) &kvh[j][d] = __floats2half2_rn(kr[u].x, kr[u].y);
                *(half2*) &kvh[j][d + 2] = __floats2half2_rn(kr[u].z, kr[u].w);
            } else kv[j][d] = kr[u].x, kv[j][d + 1] = kr[u].y, kv[j][d + 2] = kr[u].z, kv[j][d + 3] = kr[u].w;
        }
        __syncthreads();
        float sv = 0.f;
#pragma unroll 8
        for (int d = 0; d < 256; d += 4) {
            const float4 q4 = *(const float4*) &qs[h][d];
            float4 k4;
            if (KH) {
                const float2 a = __half22float2(*(const half2*) &kvh[lane][d]), b = __half22float2(*(const half2*) &kvh[lane][d + 2]);
                k4 = make_float4(a.x, a.y, b.x, b.y);
            } else k4 = make_float4(kv[lane][d], kv[lane][d + 1], kv[lane][d + 2], kv[lane][d + 3]);
            sv += q4.x * k4.x;
            sv += q4.y * k4.y;
            sv += q4.z * k4.z;
            sv += q4.w * k4.w;
        }
        sv = lane < jn ? sv * scale : -INFINITY;
        float mt = sv;
#pragma unroll
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float ev = lane < jn ? __expf(sv - mt) : 0.f;
        float lt = ev;
#pragma unroll
        for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
        const float nm = fmaxf(m, mt), fo = __expf(m - nm), fc = __expf(mt - nm);
        l = l * fo + lt * fc;
        m = nm;
        es[h][lane] = ev * fc;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            if (KH) {
                *(half2*) &kvh[j][d] = __floats2half2_rn(vr[u].x, vr[u].y);
                *(half2*) &kvh[j][d + 2] = __floats2half2_rn(vr[u].z, vr[u].w);
            } else kv[j][d] = vr[u].x, kv[j][d + 1] = vr[u].y, kv[j][d + 2] = vr[u].z, kv[j][d + 3] = vr[u].w;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= fo;
        for (int j = 0; j < jn; ++j) {
            const float e = es[h][j];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += e * (KH ? __half2float(kvh[j][lane + 32 * i]) : kv[j][lane + 32 * i]);
        }
    }
    float* pp = part + ((size_t) t * gridDim.x + blockIdx.x) * 8 * 258;   // [t][block][head][m, l, 256]
#pragma unroll
    for (int i = 0; i < 8; ++i) pp[h * 258 + 2 + lane + 32 * i] = acc[i];
    if (lane == 0) pp[h * 258] = m, pp[h * 258 + 1] = l;
}
// Q4E_ON=a3p (8 Dec, off by default): k_w_attn3<true> with the next tile's K and V rows loaded (as they are, f16, into registers)
// while the current one is scored and summed, so a block of two tiles (QSA's 2,051 positions over ATT_G blocks: 9 of them) waits
// on its rows once (nvprof, 36k: k_w_attn3 36 us a layer at T 1, 49 at T 2, the largest step of the attention sublayer). The
// same tiles a block, the same products and sums in the same order: the same parts. F: the tile staged as floats (each value
// converted once, as k_w_attn3<false>; 42 KB of shared memory, one block an SM) instead of f16 (converted again by each of the
// 8 heads that reads it: Pascal converts 16 a clock an SM)
template <bool F, bool MS = false>
__global__ void __launch_bounds__(256, F ? 1 : 2) k_w_attn3p(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V,
                                                    const int* __restrict__ ppos, const int* __restrict__ pl, const int* __restrict__ pln, int plstride,
                                                    float scale, float* __restrict__ part, const int* __restrict__ pT, KvTier kt = KvTier{},
                                                    const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    Q4E_CHECK(!(!F && c_kv8), "q4e chk: k_w_attn3p<false> with int8 K/V (f16 staging would round the dequantized values)\n");
    int pos, ring;
    if constexpr (MS) {
        const int e = mt->re[t], s = mt->slot[e];
        pos = mt->pos[e] + t - mt->o[e];
        K = sp[s].Kc, V = sp[s].Vc;
        if (s != 0) kt = KvTier{};
        ring = sp[s].ring;
    } else {
        pos = ppos[0] + t;
        ring = kt.ring;
    }
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool sparse = pl && pln[t] > 0;
    const int n = sparse ? pln[t] : pos + 1;
    const int* plist = sparse ? pl + (size_t) t * plstride : nullptr;
    const int ntile = (n + 31) / 32;
    if ((int) blockIdx.x >= ntile) return;
    const int* bt = kt.bt && !*(volatile int*) kt.idn ? kt.bt : nullptr;
    const int* rl = bt && sparse && kt.rl ? kt.rl + (size_t) t * plstride : nullptr;
    __shared__ __align__(16) float qs[8][256];
    __shared__ __align__(16) float kvf[F ? 32 * 260 : 32 * 129];   // F: float [32][260] (16-byte rows: a quarter warp over all banks), else __half [32][258]
    float (*kv)[260] = (float (*)[260]) kvf;
    __half (*kvh)[258] = (__half (*)[258]) kvf;
    __shared__ float es[8][32];
    const float* qt = qkv + (size_t) t * 4608;
    for (int e = threadIdx.x; e < 8 * 64; e += 256) ((float4*) qs)[e] = *(const float4*) (qt + (e >> 6) * 512 + 4 * (e & 63));
    // a tile's rows as k_w_attn3 finds them (zeros past the list)
    auto fetch = [&](int tile, uint2* kr, uint2* vr) {
        const int j0 = tile * 32, jn = min(32, n - j0);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d4 = e & 63;
            kr[u] = vr[u] = make_uint2(0u, 0u);
            if (j >= jn) continue;
            if (rl) {
                const int r = rl[j0 + j];
                if (r >= 0) {
                    kr[u] = kv_ld4p<true>(kv_row(K, (size_t) r), d4), vr[u] = kv_ld4p<true>(kv_row(V, (size_t) r), d4);
                } else {
                    kr[u] = kv_ld4p<false>(kv_row(kt.Kh, (size_t) ~r), d4), vr[u] = kv_ld4p<false>(kv_row(kt.Vh, (size_t) ~r), d4);
                }
                continue;
            }
            const int p = plist ? plist[j0 + j] : j0 + j;
            if (bt) {
                if (d4 == 0 && kt.ref) {
                    const int s = bt[p >> 2];
                    if (s >= 0) kt.ref[s] = 1;
                }
                kr[u] = kv_ld4p<false>(kv_at(K, kt.Kh, bt, p), d4);
                vr[u] = kv_ld4p<false>(kv_at(V, kt.Vh, bt, p), d4);
            } else {
                if (ring && p == 0) continue;
                const size_t cell = kv_pos_cell(p, ring);
                kr[u] = kv_ld4p<true>(kv_row(K, cell), d4), vr[u] = kv_ld4p<true>(kv_row(V, cell), d4);
            }
        }
    };
    float m = -INFINITY, l = 0.f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    uint2 kc[8], vc[8], kn[8], vn[8];
    fetch(blockIdx.x, kc, vc);
    for (int tile = blockIdx.x; tile < ntile; tile += gridDim.x) {
        const int jn = min(32, n - tile * 32);
        if (tile + (int) gridDim.x < ntile) fetch(tile + gridDim.x, kn, vn);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            if (F) *(float4*) &kv[j][d] = kv_up(kc[u]);
            else *(unsigned*) &kvh[j][d] = kc[u].x, *(unsigned*) &kvh[j][d + 2] = kc[u].y;
        }
        __syncthreads();
        float sv = 0.f;
#pragma unroll 8
        for (int d = 0; d < 256; d += 4) {
            const float4 q4 = *(const float4*) &qs[h][d];
            float2 a, b;
            if (F) {
                const float4 k4 = *(const float4*) &kv[lane][d];
                a = make_float2(k4.x, k4.y), b = make_float2(k4.z, k4.w);
            }
            else a = __half22float2(*(const half2*) &kvh[lane][d]), b = __half22float2(*(const half2*) &kvh[lane][d + 2]);
            sv += q4.x * a.x;
            sv += q4.y * a.y;
            sv += q4.z * b.x;
            sv += q4.w * b.y;
        }
        sv = lane < jn ? sv * scale : -INFINITY;
        float mt = sv;
#pragma unroll
        for (int o = 16; o; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
        const float ev = lane < jn ? __expf(sv - mt) : 0.f;
        float lt = ev;
#pragma unroll
        for (int o = 16; o; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
        const float nm = fmaxf(m, mt), fo = __expf(m - nm), fc = __expf(mt - nm);
        l = l * fo + lt * fc;
        m = nm;
        es[h][lane] = ev * fc;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = threadIdx.x + 256 * u, j = e >> 6, d = 4 * (e & 63);
            if (F) *(float4*) &kv[j][d] = kv_up(vc[u]);
            else *(unsigned*) &kvh[j][d] = vc[u].x, *(unsigned*) &kvh[j][d + 2] = vc[u].y;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= fo;
        for (int j = 0; j < jn; ++j) {
            const float e = es[h][j];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += e * (F ? kv[j][lane + 32 * i] : __half2float(kvh[j][lane + 32 * i]));
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) kc[u] = kn[u], vc[u] = vn[u];
    }
    float* pp = part + ((size_t) t * gridDim.x + blockIdx.x) * 8 * 258;
#pragma unroll
    for (int i = 0; i < 8; ++i) pp[h * 258 + 2 + lane + 32 * i] = acc[i];
    if (lane == 0) pp[h * 258] = m, pp[h * 258 + 1] = l;
}
// k_w_attn3 with the tiles in f16 unless Q4E_ATT_KH=0 (the same sums: f16 K/V rows are f16 already, but int8 K/V's dequantized
// values are f32 and rounding them to f16 in staging would change the sums, so int8 K/V always stages as f32 (KH=false):
// the same products as prompt dense attention, k_pf_attn)
inline bool att_kh() {
    return env_on("Q4E_ATT_KH") && !kv_int8();
}
template <bool MS = false, class... A>
inline void w_attn3(dim3 grid, cudaStream_t st, A... a) {
    if (att_kh()) k_w_attn3<true, MS><<<grid, 256, 0, st>>>(a...);
    else k_w_attn3<false, MS><<<grid, 256, 0, st>>>(a...);
}
// k_w_attn3's blocks added in block order (its slots are the first ntile of a token's); ST: the parts' m, l staged first (Q4E_OFF=a3cs:
// the loop of 6 Dec)
template <bool MS = false, bool ST = true>
__global__ void __launch_bounds__(256) k_w_attn3c(const float* __restrict__ part, int G, const int* __restrict__ ppos, const int* __restrict__ pl,
                                                  const int* __restrict__ pln, const float* __restrict__ qkv, float* __restrict__ out,
                                                  const int* __restrict__ pT, const MTab* __restrict__ mt = nullptr) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    if (t >= pT[0]) return;
    const int n = pl && pln[t] > 0 ? pln[t] : (MS ? mt_pos(mt, t) : ppos[0] + t) + 1;
    const int S = min(G, (n + 31) / 32);
    const float* pp = part + (size_t) t * G * 8 * 258 + h * 258;
    float M = -INFINITY, L = 0.f, o = 0.f;
    if (ST && G <= 256) {   // (7 Dec) the blocks' m, l and factors staged once (thread b: block b), the sums from them
        // in block order with the o loads 8 ahead (k_w_attn3c's loop waited on a load a block: the same values, the same order)
        __shared__ float ms[256], ls[256], fs[256];
        if (d < S) ms[d] = pp[(size_t) d * 8 * 258], ls[d] = pp[(size_t) d * 8 * 258 + 1];
        __syncthreads();
        for (int b = 0; b < S; ++b) M = fmaxf(M, ms[b]);
        if (d < S) fs[d] = __expf(ms[d] - M);
        __syncthreads();
        for (int b = 0; b < S; ++b) L += ls[b] * fs[b];
#pragma unroll 8
        for (int b = 0; b < S; ++b) o += pp[(size_t) b * 8 * 258 + 2 + d] * fs[b];
    } else {
        for (int b = 0; b < S; ++b) M = fmaxf(M, pp[(size_t) b * 8 * 258]);
        for (int b = 0; b < S; ++b) {
            const float mb = pp[(size_t) b * 8 * 258];
            const float f = __expf(mb - M);
            L += pp[(size_t) b * 8 * 258 + 1] * f;
            o += pp[(size_t) b * 8 * 258 + 2 + d] * f;
        }
    }
    const float* qh = qkv + (size_t) t * 4608 + (size_t) h * 512;
    out[t * 2048 + h * 256 + d] = o / L * sigm(qh[256 + d]);
}

// the warps' parts added in slot order: out[t][h * 256 + d] = sum_s o_s e^(m_s - M) / sum_s l_s e^(m_s - M), times sigmoid(gate)
__global__ void __launch_bounds__(256) k_w_attn2c(const float* __restrict__ part, int G, const int* __restrict__ ppos, const int* __restrict__ pl,
                                                  const int* __restrict__ pln, const float* __restrict__ qkv, float* __restrict__ out,
                                                  const int* __restrict__ pT) {
    const int t = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    if (t >= pT[0]) return;
    const int n = pl ? pln[t] : ppos[0] + t + 1;
    const int S = min(G * 8, (n + 31) / 32);
    const float* pp = part + (size_t) t * G * 8 * 8 * 258 + h * 258;
    float M = -INFINITY;
    for (int b = 0; b < S; ++b) M = fmaxf(M, pp[(size_t) b * 8 * 258]);
    float L = 0.f, o = 0.f;
    for (int b = 0; b < S; ++b) {
        const float mb = pp[(size_t) b * 8 * 258];
        if (mb == -INFINITY) continue;
        const float f = __expf(mb - M);
        L += pp[(size_t) b * 8 * 258 + 1] * f;
        o += pp[(size_t) b * 8 * 258 + 2 + d] * f;
    }
    const float* qh = qkv + (size_t) t * 4608 + (size_t) h * 512;
    out[t * 2048 + h * 256 + d] = o / L * sigm(qh[256 + d]);
}

// attention over the window: blocks (9, T): 0..7 rope the query heads at pos0 + t, 8 the key (K, V stored at pos0 + t); qkv [t][4608]
template <bool MS = false>
__global__ void k_w_attn_prep(float* __restrict__ qkv, const float* __restrict__ qn, const float* __restrict__ kn, __half* __restrict__ K,
                              __half* __restrict__ V, const int* __restrict__ ppos, float base, float eps, const int* __restrict__ pT,
                              KvTier kt = KvTier{}, const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    int pos, ring;
    const int* rt;
    if constexpr (MS) {   // the row's slot's K / V (slot 0's in two tiers when it has them)
        const int e = mt->re[t], s = mt->slot[e];
        pos = mt->pos[e] + t - mt->o[e];
        K = sp[s].Kc, V = sp[s].Vc;
        if (s != 0) kt = KvTier{};
        rt = sp[s].rtab;
        ring = sp[s].ring;
    } else {
        pos = ppos[0] + t;
        rt = rot_tab();
        ring = kt.ring;
    }
    const int i = threadIdx.x;
    const bool isk = blockIdx.x == 8;
    float* row = qkv + (size_t) t * 4608;
    float* h = isk ? row + 8 * 512 : row + blockIdx.x * 512;
    const float* wn = isk ? kn : qn;
    const float v = h[i];
    const float s = block_sum(v * v);
    __shared__ float tt[256];
    tt[i] = v * rsqrtf(s / 256.f + eps) * wn[i];
    __syncthreads();
    float r = tt[i];
    if (i < 64) {
        const int p = i & 31;
        const float th = (float) rot_pos(pos, p, rt) * powf(base, -(float) (2 * p) / 64.f);
        float sn, cs;
        sincosf(th, &sn, &cs);
        r = i < 32 ? tt[i] * cs - tt[i + 32] * sn : tt[i - 32] * sn + tt[i] * cs;
    }
    if (isk) {   // in two tiers: host memory and the block's slot (k_kv_claim gave it one)
        if (c_kv8) {
            size_t card_row = kv_pos_cell(pos, ring);
            uint8_t* kh = nullptr;
            uint8_t* vh = nullptr;
            if (kt.bt) {
                kh = kv_row(kt.Kh, (size_t) pos), vh = kv_row(kt.Vh, (size_t) pos);
                Q4E_ASSERT(kt.bt[pos >> 2] >= 0 && kt.bt[pos >> 2] < kt.cb, "q4e chk: attn_prep position %d slot %d of %d\n", pos, kt.bt[pos >> 2],
                           kt.cb);
                card_row = (size_t) kt.bt[pos >> 2] * 4 + (pos & 3);
            }
            kv_q8_store(kv_row(K, card_row), kv_row(V, card_row), kh, vh, i, r, row[8 * 512 + 256 + i]);
        } else {
            const __half kv = __float2half_rn(r), vv = __float2half_rn(row[8 * 512 + 256 + i]);
            size_t o = kv_pos_cell(pos, ring) * 256 + i;
            if (kt.bt) {
                kt.Kh[o] = kv, kt.Vh[o] = vv;
                Q4E_ASSERT(kt.bt[pos >> 2] >= 0 && kt.bt[pos >> 2] < kt.cb, "q4e chk: attn_prep position %d slot %d of %d\n", pos, kt.bt[pos >> 2],
                           kt.cb);
                o = ((size_t) kt.bt[pos >> 2] * 4 + (pos & 3)) * 256 + i;
            }
            K[o] = kv, V[o] = vv;
        }
    } else {
        h[i] = r;
    }
}
// blocks (8 heads, T): keys 0..pos0 + t
__global__ void k_w_attn(const float* __restrict__ qkv, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ ppos,
                         int maxpos, float scale, float* __restrict__ sc, float* __restrict__ out, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int h = blockIdx.x, th = threadIdx.x;
    const int n = ppos[0] + t + 1;
    const float* qh = qkv + (size_t) t * 4608 + (size_t) h * 512;
    float* s = sc + ((size_t) t * 8 + h) * maxpos;
    __shared__ float qs[256];
    qs[th] = qh[th];
    __syncthreads();
    float mx = -INFINITY;
    for (int p = th; p < n; p += blockDim.x) {
        const uint8_t* kp = kv_row(K, (size_t) p);
        float a = 0.f;
        for (int i = 0; i < 64; ++i) {
            const float4 kk = kv_ld4(kp, i);
            a += qs[4 * i] * kk.x + qs[4 * i + 1] * kk.y + qs[4 * i + 2] * kk.z + qs[4 * i + 3] * kk.w;
        }
        a *= scale;
        s[p] = a;
        mx = fmaxf(mx, a);
    }
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((th & 31) == 0) red[th >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    float sum = 0.f;
    for (int p = th; p < n; p += blockDim.x) {
        const float e = __expf(s[p] - mx);
        s[p] = e;
        sum += e;
    }
    sum = block_sum(sum);
    __syncthreads();
    float acc = 0.f;
    for (int p = 0; p < n; ++p) acc += s[p] * kv_ld1(kv_row(V, (size_t) p), th);
    out[t * 2048 + h * 256 + th] = acc / sum * sigm(qh[256 + th]);
}

// MoE over the window: route each token (blocks T), its experts (blockIdx.y = t)
__global__ void k_w_route(const float* __restrict__ logit, int ld, int* __restrict__ sel, float* __restrict__ wsel, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float red[8];
    __shared__ int redi[8];
    __shared__ float pk[8];
    const int th = threadIdx.x;
    const float l = logit[t * ld + th];
    float mx = l;
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((th & 31) == 0) red[th >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    const float e = __expf(l - mx);
    const float s = block_sum(e);
    float p = e / s;
    for (int k = 0; k < 8; ++k) {
        float v = p;
        int ix = th;
        for (int o = 16; o; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
            if (v2 > v || (v2 == v && i2 < ix)) v = v2, ix = i2;
        }
        __syncthreads();
        if ((th & 31) == 0) red[th >> 5] = v, redi[th >> 5] = ix;
        __syncthreads();
        v = red[0];
        ix = redi[0];
        for (int w = 1; w < 8; ++w)
            if (red[w] > v || (red[w] == v && redi[w] < ix)) v = red[w], ix = redi[w];
        if (th == 0) sel[t * 8 + k] = ix, pk[k] = v;
        if (th == ix) p = -1.f;
    }
    __syncthreads();
    if (th == 0) {
        float ws = 0.f;
        for (int k = 0; k < 8; ++k) ws += pk[k];
        for (int k = 0; k < 8; ++k) wsel[t * 8 + k] = pk[k] / ws;
    }
}
// (blocks (t, row group): a row group's blocks of every token run together, an expert two tokens share is read once from memory)
template <int TY>
__global__ void k_w_moe_gu(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes, const int* __restrict__ sel,
                           const float* __restrict__ x, float* __restrict__ h, int rows, int rpw, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float xs[N + N / 64];
    stage_padded(x + t * N, xs, N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3;
    for (int rr = 0; rr < rpw; ++rr) {
        const int w = (blockIdx.y * rpw + rr) * 8 + warp;
        if (w >= 8 * rows) return;
        const int k = w / rows, r = w % rows;
        const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        const bool x6 = TY == T_Q6_KX;
        float a = dotq2<TY>(G + off, qq, xs + 260 * sb, x6 ? q6x_dgu(G + off, sb) : nullptr),
              b = dotq2<TY>(U + off, qq, xs + 260 * sb, x6 ? q6x_dgu(U + off, sb) : nullptr);
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) h[t * 8 * rows + w] = silu(a) * b;
    }
}
template <int TY>
__global__ void k_w_moe_down(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel, const float* __restrict__ wsel,
                             const float* __restrict__ h, float* __restrict__ y, int rpw, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float hs[8 * 256 + 32];
    stage_padded(h + t * 8 * 256, hs, 8 * 256);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = lane >> 2;
    const float wk = wsel[t * 8 + k];
    const size_t eoff = (size_t) sel[t * 8 + k] * ebytes;
    for (int rr = 0; rr < rpw; ++rr) {
        const int r = (blockIdx.y * rpw + rr) * 8 + warp;
        if (r >= N) return;
        float s = wk * dotq2<TY>(Dw + eoff + (size_t) r * rb, lane & 3, hs + 260 * k, TY == T_Q6_KX ? q6x_ddn(Dw + eoff, r) : nullptr);
        s = warp_sum(s);
        if (lane == 0) y[t * N + r] += s;
    }
}
// ---- the MoE for the exact-T graphs: the same bits as k_w_moe_gu / k_w_moe_down, fewer instructions. x in shared memory as
// 64-value pieces 68 floats apart (a lane's quarter in 16-byte reads, no bank conflicts), the K-quant mins' sums of x (each 32
// values, in order) made once a block, a warp's RPW rows loaded before any is used.

// x (n floats, n a multiple of 256) -> xs: piece c (64 values) at 68 c. Q6_K order (PERM6): superblock k's quarter q (n = q / 2,
// o = q % 2) gets the halves o of chunks 2n and 2n + 1 as its piece 4 k + q. sx: the sum of each 32 values of a piece, in order.
template <bool PERM6>
__device__ __forceinline__ void stage68(const float* __restrict__ x, float* xs, float* sx, int n) {
    for (int j = threadIdx.x; j < n / 4; j += blockDim.x) {
        const float4 v = *(const float4*) (x + 4 * j);
        const int i = 4 * j;
        int dst;
        if constexpr (PERM6) {
            const int sbk = i >> 8, w = i & 255, ch = w >> 6, hf = (w >> 5) & 1;
            dst = 68 * (4 * sbk + 2 * (ch >> 1) + hf) + 32 * (ch & 1) + (w & 31);
        } else {
            dst = 68 * (i >> 6) + (i & 63);
        }
        *(float4*) (xs + dst) = v;
    }
    if (sx) {
        __syncthreads();
        for (int c = threadIdx.x; c < n / 32; c += blockDim.x) {
            const float* p = xs + 68 * (c >> 1) + 32 * (c & 1);
            float a = 0.f;
            for (int l = 0; l < 32; ++l) a += p[l];
            sx[c] = a;
        }
    }
}
// a quarter of a K-quant superblock as loaded (Q4_K / Q5_K: header, nibbles, high bits; Q6_K: low, high, scales, d)
template <int TY>
struct KQ {
    uint4 hd;
    uint32_t w[8];
    uint32_t hh[TY == T_Q5_K ? 8 : 1];
};
template <>
struct KQ<T_Q6_K> {
    uint32_t wl[8], wh[8];
    uint4 sv;
    float d;
};
template <> struct KQ<T_Q6_KX> : KQ<T_Q6_K> {};   // the experts' Q6_K without the pad (d apart: kq_load's dq)
template <> struct KQ<T_IQ4_XS> : IQQ<T_IQ4_XS> {};   // UD-Q3_K_XL's gate/up experts (q4e_iq.cuh)
template <> struct KQ<T_IQ3_S> : IQQ<T_IQ3_S> {};
template <> struct KQ<T_IQ3_XXS> : IQQ<T_IQ3_XXS> {};
template <> struct KQ<T_IQ2_XXS> : IQQ<T_IQ2_XXS> {};
template <> struct KQ<T_IQ2_XS> : IQQ<T_IQ2_XS> {};
template <> struct KQ<T_IQ2_S> : IQQ<T_IQ2_S> {};
template <> struct KQ<T_IQ1_M> : IQQ<T_IQ1_M> {};
template <int TY>
__device__ __forceinline__ void kq_load(const uint8_t* __restrict__ b, int q, KQ<TY>& r, const uint8_t* dq = nullptr) {
    if constexpr (iq_type(TY)) {
        iq_qload<TY>(b, q, r);
    } else if constexpr (q6t(TY)) {
        const int n = q >> 1, o = q & 1;
        *(uint4*) &r.wl[0] = __ldg((const uint4*) (b + 64 * n + 32 * o));
        *(uint4*) &r.wl[4] = __ldg((const uint4*) (b + 64 * n + 32 * o + 16));
        *(uint4*) &r.wh[0] = __ldg((const uint4*) (b + 128 + 32 * n));
        *(uint4*) &r.wh[4] = __ldg((const uint4*) (b + 128 + 32 * n + 16));
        r.sv = __ldg((const uint4*) (b + 192));
        r.d = h2f(TY == T_Q6_KX ? dq : b + 208);
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        r.hd = __ldg((const uint4*) b);
        const uint8_t* qs = b + (TY == T_Q4_K ? 16 : 48) + 32 * q;
        *(uint4*) &r.w[0] = __ldg((const uint4*) qs);
        *(uint4*) &r.w[4] = __ldg((const uint4*) (qs + 16));
        if constexpr (TY == T_Q5_K) {
            *(uint4*) &r.hh[0] = __ldg((const uint4*) (b + 16));
            *(uint4*) &r.hh[4] = __ldg((const uint4*) (b + 32));
        }
    } else {
        static_assert(iq_type(TY) || q6t(TY) || TY == T_Q4_K || TY == T_Q5_K, "kq_load: unsupported tensor type");
    }
}
// byte i (0..15) of v, from registers (an address of a loaded quarter would put it in local memory)
__device__ __forceinline__ int byte_u4(const uint4& v, int i) {
    const uint32_t w = i < 8 ? (i < 4 ? v.x : v.y) : (i < 12 ? v.z : v.w);
    return (w >> (8 * (i & 3))) & 0xFF;
}
// k_scale_min on the scales in bytes 4..15 of a Q4_K / Q5_K header
__device__ __forceinline__ void kq_scale_min(int j, const uint4& hd, int& sc, int& m) {
    if (j < 4) {
        sc = byte_u4(hd, 4 + j) & 63;
        m = byte_u4(hd, 8 + j) & 63;
    } else {
        sc = (byte_u4(hd, 8 + j) & 0xF) | ((byte_u4(hd, j) >> 6) << 4);
        m = (byte_u4(hd, 8 + j) >> 4) | ((byte_u4(hd, 4 + j) >> 6) << 4);
    }
}
// dotq2's sum for a loaded quarter: xq the quarter's piece (stage68), s0 / s1 its two sums (Q4_K / Q5_K)
template <int TY>
__device__ __forceinline__ float kq_dot(const KQ<TY>& r, int q, const float* xq, float s0, float s1) {
    if constexpr (iq_type(TY)) {   // the values in order (stage68<false>), no mins
        return iq_qdot<TY, false, true>(r, q, xq);
    } else if constexpr (q6t(TY)) {
        const int n = q >> 1, o = q & 1;
        const int sh0 = 2 * o, sh1 = 2 * o + 4;
        float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const float4 f0 = u8x4((r.wl[wi] & 0x0F0F0F0Fu) | (((r.wh[wi] >> sh0) & 0x03030303u) << 4), 32.f);
            const float4 f1 = u8x4(((r.wl[wi] >> 4) & 0x0F0F0F0Fu) | (((r.wh[wi] >> sh1) & 0x03030303u) << 4), 32.f);
            const float4 xa = *(const float4*) (xq + 4 * wi), xb = *(const float4*) (xq + 32 + 4 * wi);
            if (wi < 4) {
                a00 += f0.x * xa.x, a10 += f1.x * xb.x;
                a00 += f0.y * xa.y, a10 += f1.y * xb.y;
                a00 += f0.z * xa.z, a10 += f1.z * xb.z;
                a00 += f0.w * xa.w, a10 += f1.w * xb.w;
            } else {
                a01 += f0.x * xa.x, a11 += f1.x * xb.x;
                a01 += f0.y * xa.y, a11 += f1.y * xb.y;
                a01 += f0.z * xa.z, a11 += f1.z * xb.z;
                a01 += f0.w * xa.w, a11 += f1.w * xb.w;
            }
        }
        const int r0 = 8 * n + 2 * o, r1 = 8 * n + 2 * (o + 2);
        const int c0 = (int8_t) byte_u4(r.sv, r0), c1 = (int8_t) byte_u4(r.sv, r0 + 1), c2 = (int8_t) byte_u4(r.sv, r1),
                  c3 = (int8_t) byte_u4(r.sv, r1 + 1);
        return r.d * (c0 * a00 + c1 * a01 + c2 * a10 + c3 * a11);
    } else if constexpr (TY == T_Q4_K || TY == T_Q5_K) {
        int sc0, m0, sc1, m1;
        kq_scale_min(2 * q, r.hd, sc0, m0);
        kq_scale_min(2 * q + 1, r.hd, sc1, m1);
        __half_raw h0, h1;
        h0.x = (unsigned short) (r.hd.x & 0xFFFF);
        h1.x = (unsigned short) (r.hd.x >> 16);
        const float d = __half2float(__half(h0)), dm = __half2float(__half(h1));
        float a0 = 0.f, a1 = 0.f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            uint32_t lo = r.w[wi] & 0x0F0F0F0Fu, hi = (r.w[wi] >> 4) & 0x0F0F0F0Fu;
            if constexpr (TY == T_Q5_K) {
                lo |= ((r.hh[wi] >> (2 * q)) & 0x01010101u) << 4;
                hi |= ((r.hh[wi] >> (2 * q + 1)) & 0x01010101u) << 4;
            }
            const float4 fl = u8x4(lo, 0.f), fh = u8x4(hi, 0.f);
            const float4 xa = *(const float4*) (xq + 4 * wi), xb = *(const float4*) (xq + 32 + 4 * wi);
            a0 += fl.x * xa.x, a1 += fh.x * xb.x;
            a0 += fl.y * xa.y, a1 += fh.y * xb.y;
            a0 += fl.z * xa.z, a1 += fh.z * xb.z;
            a0 += fl.w * xa.w, a1 += fh.w * xb.w;
        }
        return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
    } else {
        static_assert(iq_type(TY) || q6t(TY) || TY == T_Q4_K || TY == T_Q5_K, "kq_dot: unsupported tensor type");
        return 0.f;
    }
}
// gate|up: blocks (t, row group), RPW rows a warp. GS (IQ3_S only, 12 Dec): the block copies IQ3_S's grid (2 KB) into shared
// memory first and reads it there (the same values)
template <int TY, int RPW, bool GS = false>
__global__ void __launch_bounds__(256) k_w_moe_gu3(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                   const int* __restrict__ sel, const float* __restrict__ x, float* __restrict__ h, int rows) {
    constexpr bool G3 = GS && TY == T_IQ3_S;
    constexpr bool nosx = q6t(TY) || iq_type(TY);   // the K-quant mins' sums only for Q4_K / Q5_K
    const int t = blockIdx.x;
    __shared__ __align__(16) float xs[(N / 64) * 68];
    __shared__ float sx[nosx ? 1 : N / 32];
    static_assert(!GS || TY == T_IQ3_S, "k_w_moe_gu3: GS is only for IQ3_S");
    __shared__ uint32_t gsm[G3 ? 512 : 1];
    if constexpr (G3)
        for (int i = threadIdx.x; i < 512; i += blockDim.x) gsm[i] = g_iq3s_grid[i];
    stage68<q6t(TY)>(x + t * N, xs, nosx ? nullptr : sx, N);   // Q6_K gate/up (UD-Q5_K_XL): kq_dot's order, as down's
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    const float* xq = xs + 68 * pc;
    float s0 = 0.f, s1 = 0.f;
    if constexpr (!nosx) s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    const int nby = (8 * rows + 8 * RPW - 1) / (8 * RPW);
    for (int by = blockIdx.y; by < nby; by += gridDim.y) {
        // 16 Dec (I-cache): one row a time in a runtime RPW loop, the next row's loads issued before the dot of this one (the same
        // sums a row; the unrolled copies of load + dot were 25 KB of SASS for RPW 2)
        KQ<TY> gc, uc, gn, un;
#pragma unroll 1
        for (int i = 0; i <= RPW; ++i) {
            if (i < RPW) {
                const int w = min((by * RPW + i) * 8 + warp, 8 * rows - 1);
                const int k = w / rows, r = w % rows;
                const size_t off = (size_t) sel[t * 8 + k] * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
                kq_load<TY>(G + off, qq, gn, TY == T_Q6_KX ? q6x_dgu(G + off, sb) : nullptr);
                kq_load<TY>(U + off, qq, un, TY == T_Q6_KX ? q6x_dgu(U + off, sb) : nullptr);
            }
            if (i > 0) {
                const int w = (by * RPW + i - 1) * 8 + warp;
                float a, b;
                if constexpr (G3) {
                    a = iq_qdot<TY, true, true>(gc, qq, xq, gsm), b = iq_qdot<TY, true, true>(uc, qq, xq, gsm);
                } else {
                    a = kq_dot<TY>(gc, qq, xq, s0, s1), b = kq_dot<TY>(uc, qq, xq, s0, s1);
                }
                a = warp_sum(a);
                b = warp_sum(b);
                if (lane == 0 && w < 8 * rows) h[t * 8 * rows + w] = silu(a) * b;
            }
            if (i < RPW) {
                gc = gn;
                uc = un;
            }
        }
    }
}
// gate|up over jobs for the big windows (5 Dec, after TK-P100's FNX_ROUTE_SPLIT): an expert picked by several tokens is read once
// for up to MJ of them. k_moe_jobs (one block) puts pick p = t 8 + k of expert sel[p] in that expert's job rank / MJ (rank: the
// expert's earlier picks), the jobs numbered by their first picks' order; k_w_moe_guj's block (job, row group) stages the job's
// tokens' x and dots each warp's rows, loaded once, with each token's x as k_w_moe_gu3 does (the same sums a token, h by pick)
constexpr int MJ = 4;
__global__ void k_moe_jobs(const int* __restrict__ sel, int np, int* __restrict__ jexp, int* __restrict__ jn, int* __restrict__ jp,
                           int* __restrict__ njob) {
    __shared__ int ss[TMAX * 8], lead[TMAX * 8];
    const int p = threadIdx.x;
    if (p < np) ss[p] = sel[p];
    __syncthreads();
    int rank = 0;
    if (p < np) {
        for (int q = 0; q < p; ++q) rank += ss[q] == ss[p];
        lead[p] = rank % MJ == 0;
    }
    __syncthreads();
    if (p < np) {
        const int want = (rank / MJ) * MJ;   // the rank of my job's first pick
        int L = p, r = 0;
        for (int q = 0; q <= p; ++q)
            if (ss[q] == ss[p]) {
                if (r == want) {
                    L = q;
                    break;
                }
                ++r;
            }
        int id = 0;
        for (int q = 0; q < L; ++q) id += lead[q];
        jp[id * MJ + rank % MJ] = p;
        if (rank % MJ == 0) {
            int tot = 0;
            for (int q = 0; q < np; ++q) tot += ss[q] == ss[p];
            jexp[id] = ss[p];
            jn[id] = min(MJ, tot - want);
        }
    }
    if (p == 0) {
        int n = 0;
        for (int q = 0; q < np; ++q) n += lead[q];
        *njob = n;
    }
}
template <int TY, int RPW>
__global__ void __launch_bounds__(256) k_w_moe_guj(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                   const int* __restrict__ jexp, const int* __restrict__ jn, const int* __restrict__ jp,
                                                   const int* __restrict__ njob, const float* __restrict__ x, float* __restrict__ h, int rows) {
    const int j = blockIdx.x;
    if (j >= *njob) return;
    const int e = jexp[j], n = jn[j];
    constexpr bool nosx = q6t(TY) || iq_type(TY);
    __shared__ __align__(16) float xs[MJ][(N / 64) * 68];
    __shared__ float sx[MJ][nosx ? 1 : N / 32];
    int pk[MJ];
#pragma unroll
    for (int s = 0; s < MJ; ++s) pk[s] = s < n ? jp[j * MJ + s] : 0;
    for (int s = 0; s < n; ++s) stage68<q6t(TY)>(x + (size_t) (pk[s] >> 3) * N, xs[s], nosx ? nullptr : sx[s], N);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    const int nby = (rows + 8 * RPW - 1) / (8 * RPW);
    for (int by = blockIdx.y; by < nby; by += gridDim.y) {
        KQ<TY> g[RPW], u[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = min((by * RPW + i) * 8 + warp, rows - 1);
            const size_t off = (size_t) e * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
            kq_load<TY>(G + off, qq, g[i], TY == T_Q6_KX ? q6x_dgu(G + off, sb) : nullptr);
            kq_load<TY>(U + off, qq, u[i], TY == T_Q6_KX ? q6x_dgu(U + off, sb) : nullptr);
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = (by * RPW + i) * 8 + warp;
#pragma unroll
            for (int s = 0; s < MJ; ++s) {
                if (s >= n) break;
                const float* xq = xs[s] + 68 * pc;
                float s0 = 0.f, s1 = 0.f;
                if constexpr (!nosx) s0 = sx[s][2 * pc], s1 = sx[s][2 * pc + 1];
                float a = kq_dot<TY>(g[i], qq, xq, s0, s1), b = kq_dot<TY>(u[i], qq, xq, s0, s1);
                a = warp_sum(a);
                b = warp_sum(b);
                if (lane == 0 && r < rows) h[(size_t) pk[s] * rows + r] = silu(a) * b;
            }
        }
    }
}
// gate|up over jobs with each row decoded once (5 Dec, the big windows; after the Scream-P100 kernel patches' rows_w2): k_moe_jobs'
// job (an expert, up to MJ of its picks) in blocks (job, row group), a warp a row; the lane's quarter of the gate row is turned into
// its 64 floats once, then each pick's dot is made as kq_dot makes it (the same products, order and bits), then the same for up.
// x read from global memory (a lane's 64 values in a row), the 32-value sums from k_w_sx (stage68's order)
__global__ void k_w_sx(const float* __restrict__ x, float* __restrict__ sx, const int* __restrict__ pT) {
    const int t = blockIdx.x, c = threadIdx.x;   // blocks (T) of N / 32
    if (t >= pT[0]) return;
    const float* p = x + (size_t) t * N + 32 * c;
    float a = 0.f;
    for (int l = 0; l < 32; ++l) a += p[l];
    sx[t * (N / 32) + c] = a;
}
template <int TY>
__device__ __forceinline__ void kq_decode(const KQ<TY>& r, int q, float4* fl, float4* fh, float& d, float& dm, int& sc0, int& sc1, int& m0, int& m1) {
    kq_scale_min(2 * q, r.hd, sc0, m0);
    kq_scale_min(2 * q + 1, r.hd, sc1, m1);
    __half_raw h0, h1;
    h0.x = (unsigned short) (r.hd.x & 0xFFFF);
    h1.x = (unsigned short) (r.hd.x >> 16);
    d = __half2float(__half(h0)), dm = __half2float(__half(h1));
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        uint32_t lo = r.w[wi] & 0x0F0F0F0Fu, hi = (r.w[wi] >> 4) & 0x0F0F0F0Fu;
        if constexpr (TY == T_Q5_K) {
            lo |= ((r.hh[wi] >> (2 * q)) & 0x01010101u) << 4;
            hi |= ((r.hh[wi] >> (2 * q + 1)) & 0x01010101u) << 4;
        }
        fl[wi] = u8x4(lo, 0.f), fh[wi] = u8x4(hi, 0.f);
    }
}
// kq_dot's sum from decoded values
__device__ __forceinline__ float kq_dotd(const float4* fl, const float4* fh, float d, float dm, int sc0, int sc1, int m0, int m1, const float* xq,
                                         float s0, float s1) {
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        const float4 xa = __ldg((const float4*) (xq + 4 * wi)), xb = __ldg((const float4*) (xq + 32 + 4 * wi));
        a0 += fl[wi].x * xa.x, a1 += fh[wi].x * xb.x;
        a0 += fl[wi].y * xa.y, a1 += fh[wi].y * xb.y;
        a0 += fl[wi].z * xa.z, a1 += fh[wi].z * xb.z;
        a0 += fl[wi].w * xa.w, a1 += fh[wi].w * xb.w;
    }
    return d * (sc0 * a0 + sc1 * a1) - dm * (m0 * s0 + m1 * s1);
}
template <int TY>
__global__ void __launch_bounds__(256) k_w_moe_gue(const uint8_t* __restrict__ G, const uint8_t* __restrict__ U, size_t rb, size_t ebytes,
                                                   const int* __restrict__ jexp, const int* __restrict__ jn, const int* __restrict__ jp,
                                                   const int* __restrict__ njob, const float* __restrict__ x, const float* __restrict__ sxg,
                                                   float* __restrict__ h, int rows) {
    const int j = blockIdx.x;
    if (j >= *njob) return;
    const int e = jexp[j], n = jn[j];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sb = lane >> 2, qq = lane & 3, pc = 4 * sb + qq;
    int pk[MJ];
#pragma unroll
    for (int s = 0; s < MJ; ++s) pk[s] = s < n ? jp[j * MJ + s] : 0;
    for (int r = blockIdx.y * 8 + warp; r < rows; r += gridDim.y * 8) {
        const size_t off = (size_t) e * ebytes + (size_t) r * rb + (size_t) sb * KSB<TY>::B;
        float av[MJ];
        {
            KQ<TY> g;
            kq_load<TY>(G + off, qq, g);
            float4 fl[8], fh[8];
            float d, dm;
            int sc0, sc1, m0, m1;
            kq_decode<TY>(g, qq, fl, fh, d, dm, sc0, sc1, m0, m1);
#pragma unroll
            for (int s = 0; s < MJ; ++s) {
                if (s >= n) break;
                const int t = pk[s] >> 3;
                av[s] = kq_dotd(fl, fh, d, dm, sc0, sc1, m0, m1, x + (size_t) t * N + 64 * pc, sxg[t * (N / 32) + 2 * pc],
                                sxg[t * (N / 32) + 2 * pc + 1]);
            }
        }
        KQ<TY> u;
        kq_load<TY>(U + off, qq, u);
        float4 fl[8], fh[8];
        float d, dm;
        int sc0, sc1, m0, m1;
        kq_decode<TY>(u, qq, fl, fh, d, dm, sc0, sc1, m0, m1);
#pragma unroll
        for (int s = 0; s < MJ; ++s) {
            if (s >= n) break;
            const int t = pk[s] >> 3;
            float b = kq_dotd(fl, fh, d, dm, sc0, sc1, m0, m1, x + (size_t) t * N + 64 * pc, sxg[t * (N / 32) + 2 * pc], sxg[t * (N / 32) + 2 * pc + 1]);
            const float a = warp_sum(av[s]);
            b = warp_sum(b);
            if (lane == 0) h[(size_t) pk[s] * rows + r] = silu(a) * b;
        }
    }
}
// down (one superblock a row): blocks (t, row group), lane = expert * 4 + quarter, RPW rows a warp
// (y = 0 + the experts' sum: no k_w_zero; SH: the shared expert's down row too, k_bq8<1, 8>'s sums, y + sigmoid(gate) s as before)
template <int TY, int RPW, bool SH>
__global__ void __launch_bounds__(256) k_w_moe_down3(const uint8_t* __restrict__ Dw, size_t rb, size_t ebytes, const int* __restrict__ sel,
                                                     const float* __restrict__ wsel, const float* __restrict__ h, float* __restrict__ y,
                                                     const int8_t* __restrict__ shq, const __half* __restrict__ shd, const float* __restrict__ shh,
                                                     const float* __restrict__ gs, int gstride) {
    const int t = blockIdx.x;
    constexpr bool nosx = q6t(TY) || iq_type(TY);
    __shared__ __align__(16) float hs[32 * 68];
    __shared__ float sx[nosx ? 1 : 64];
    stage68<q6t(TY)>(h + t * 8 * 256, hs, nosx ? nullptr : sx, 8 * 256);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k = lane >> 2, qq = lane & 3, pc = 4 * k + qq;
    const float* xq = hs + 68 * pc;
    float s0 = 0.f, s1 = 0.f;
    if constexpr (!nosx) s0 = sx[2 * pc], s1 = sx[2 * pc + 1];
    const float wk = wsel[t * 8 + k];
    const size_t eoff = (size_t) sel[t * 8 + k] * ebytes;
    // the row groups blockIdx.y, + gridDim.y, ... (Q4E_ON=dwave, 7 Dec: big windows' grid capped to the blocks that fit at once, each
    // staging h once for its groups; the full grid: one group a block, as before)
    for (int yb = blockIdx.y; yb < N / (8 * RPW); yb += gridDim.y) {
    // 16 Dec (I-cache): one row a time in a runtime RPW loop (1/RPW the SASS; one row's registers so the blocks an SM holds stay)
#pragma unroll 1
    for (int i = 0; i < RPW; ++i) {
        const int r = (yb * RPW + i) * 8 + warp;
        KQ<TY> dq;
        kq_load<TY>(Dw + eoff + (size_t) r * rb, qq, dq, TY == T_Q6_KX ? q6x_ddn(Dw + eoff, r) : nullptr);
        float v = wk * kq_dot<TY>(dq, qq, xq, s0, s1);
        v = warp_sum(v);
        if constexpr (SH) {
            const int2 w2 = __ldg((const int2*) (shq + (size_t) r * 256 + 8 * lane));
            const float4 f0 = s8x4((uint32_t) w2.x), f1 = s8x4((uint32_t) w2.y);
            const float wf[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            const float sc = __half2float(shd[(size_t) r * 8 + (lane >> 2)]);
            const float4 x0 = *(const float4*) (shh + t * 256 + 8 * lane), x1 = *(const float4*) (shh + t * 256 + 8 * lane + 4);
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            float sv = 0.f;
#pragma unroll
            for (int u = 0; u < 8; ++u) sv += wf[u] * xv[u];
            float a = 0.f;
            a += sc * sv;
            a = warp_sum(a);
            if (lane == 0) {
                const float ym = 0.f + v;
                const float g = sigm(gs[t * gstride]);
                const float scale = 1.f;
                y[t * N + r] = ym + g * scale * a;
            }
        } else if (lane == 0) {
            y[t * N + r] = 0.f + v;
        }
    }
    }
}

__global__ void k_w_swiglu(const float* __restrict__ a, float* __restrict__ h, int n, int lda, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[t * n + i] = silu(a[t * lda + i]) * a[t * lda + n + i];
}
__global__ void k_w_zero(float* __restrict__ y, int n, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[t * n + i] = 0.f;
}

// the exchange of a window's partial sums (T x N)
__global__ void k_w_put(const float* __restrict__ part, float* slot, volatile unsigned* flag, const unsigned* __restrict__ cnt,
                        const int* __restrict__ pT) {
    const unsigned k = cnt[0];
    const int n = pT[0] * N;
    float* s = slot + (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = part[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *flag = k + 1;
}
__global__ void k_w_get(const float* __restrict__ part, const float* other_slot, volatile unsigned* other_flag, unsigned* cnt, float* __restrict__ full,
                        int c, const int* __restrict__ pT) {
    const unsigned k = cnt[0];
    const int n = pT[0] * N;
    if (threadIdx.x == 0) {
        long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float* o = other_slot + (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float mine = part[i], theirs = __ldcv(o + i);
        full[i] = c == 0 ? mine + theirs : theirs + mine;
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}
// k_w_put + k_w_get in one block (one launch less an exchange; the same bits): the partials out, then the other card's in
__global__ void __launch_bounds__(1024) k_w_xchg(const float* __restrict__ part, float* slot, volatile unsigned* flag, const float* other_slot, volatile unsigned* other_flag,
                         unsigned* cnt, float* __restrict__ full, int c, const int* __restrict__ pT) {
    const unsigned k = cnt[0];
    const int n4 = (pT[0] * N) >> 2;
    float* s = slot + (size_t) (k % XR) * TMAX * N;
    const float4* p4 = (const float4*) part;
    float4* s4 = (float4*) s;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) s4[i] = p4[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag = k + 1;
        long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float4* o4 = (const float4*) (other_slot + (size_t) (k % XR) * TMAX * N);
    float4* f4 = (float4*) full;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 mine = p4[i], th = __ldcv(o4 + i);
        f4[i] = c == 0 ? make_float4(mine.x + th.x, mine.y + th.y, mine.z + th.z, mine.w + th.w)
                       : make_float4(th.x + mine.x, th.y + mine.y, th.z + mine.z, th.w + mine.w);
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}
// k_w_xchg8 + k_w_combine in one block for a window of exactly TT tokens (the same bits): thread x keeps the full sums of columns x and
// x + 1024 it makes, which are all the columns its 8 residual values a token (D-index j 1024 + x, j = 0..7) take; their res loaded
// before the wait. A 256-value chunk's sum of squares as k_w_combine's block makes it: warp sums, then a warp a chunk over its 8
template <int TT>
__global__ void __launch_bounds__(1024) k_w_xchg8c(const float* __restrict__ part, unsigned long long* slot, const unsigned long long* other,
                                                   unsigned* cnt, int c, float* __restrict__ res, const float* __restrict__ li,
                                                   float* __restrict__ sqp) {
    constexpr int n = TT * N;
    const unsigned k = cnt[0];
    const int x = threadIdx.x, warp = x >> 5, lane = x & 31;
    float rv[TT][8], sg[TT][HC];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) rv[t][j] = res[t * D + j * 1024 + x];
#pragma unroll
        for (int s = 0; s < HC; ++s) sg[t][s] = li[t * (LR + HC) + LR + s];
    }
    unsigned long long* sl = slot + (size_t) (k % XR) * TMAX * N;
#pragma unroll
    for (int j = 0; j < 2 * TT; ++j) sl[x + j * 1024] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(part[x + j * 1024]);
    __threadfence_system();   // the other card reads our slot words (system scope, not just this GPU)
    const volatile unsigned long long* o = other + (size_t) (k % XR) * TMAX * N;
    unsigned long long w[2 * TT];
#pragma unroll
    for (int j = 0; j < 2 * TT; ++j) w[j] = o[x + j * 1024];
    {   // reload all the words together: a stale one is fetched beside the others, not after them
        const long long t0 = clock64();
        for (;;) {
            bool ok = true;
#pragma unroll
            for (int j = 0; j < 2 * TT; ++j)
                if ((unsigned) (w[j] >> 32) != k + 1) ok = false;
            if (ok) break;
#pragma unroll
            for (int j = 0; j < 2 * TT; ++j) w[j] = o[x + j * 1024];
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u (8-byte words, combine) waits too long\n", k);
                __trap();
            }
        }
    }
    float full[2 * TT];   // column (j % 2) 1024 + x of token j / 2
#pragma unroll
    for (int j = 0; j < 2 * TT; ++j) {
        const int i = x + j * 1024;
        const float mine = part[i], theirs = __uint_as_float((unsigned) w[j]);
        full[j] = c == 0 ? mine + theirs : theirs + mine;
    }
    static_assert(n <= 8 * 1024, "k_w_xchg8c: T <= 4");
    __shared__ float parts[32][8];   // [chunk][warp of the chunk]
#pragma unroll
    for (int t = 0; t < TT; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // D-index j 1024 + x: stream j / 2, column (j % 2) 1024 + x
            const int i = j * 1024 + x;
            const float r = rv[t][j] + full[2 * t + (j & 1)] * 2.f * sigm(sg[t][j >> 1]);
            res[t * D + i] = r;
            const float v = warp_sum(r * r);
            if (lane == 0) parts[i >> 8][(x & 255) >> 5] = v;
        }
        __syncthreads();
        {   // warp b: chunk b's 8 warp sums (block_sum's last step)
            float sm = lane < 8 ? parts[warp][lane] : 0.f;
            sm = warp_sum(sm);
            if (lane == 0) sqp[t * 32 + warp] = sm;
        }
        __syncthreads();
    }
    if (x == 0) cnt[0] = k + 1;
}
// k_w_put8 + k_w_get8 in one block
__global__ void __launch_bounds__(1024) k_w_xchg8(const float* __restrict__ part, unsigned long long* slot, const unsigned long long* other, unsigned* cnt, float* __restrict__ full,
                          int c, const int* __restrict__ pT, long long* xt = nullptr) {
    const long long c0 = clock64();
    const unsigned k = cnt[0];
    const int n = pT[0] * N;
    unsigned long long* s = slot + (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(part[i]);
    __threadfence_system();   // the other card reads our slot words (system scope, not just this GPU)
    const long long c1 = clock64();
    long long c2 = 0;
    const volatile unsigned long long* o = other + (size_t) (k % XR) * TMAX * N;
    for (int base = threadIdx.x; base < n; base += blockDim.x * 8) {
        unsigned long long w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x;
            w[j] = i < n ? o[i] : 0ull;
        }
        const long long t0 = clock64();
        for (;;) {
            bool ok = true;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = base + j * blockDim.x;
                if (i < n && (unsigned) (w[j] >> 32) != k + 1) ok = false;
            }
            if (ok) break;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = base + j * blockDim.x;
                if (i < n) w[j] = o[i];
            }
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u (8-byte words) waits too long\n", k);
                __trap();
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x;
            if (i >= n) break;
            if (i == 0) c2 = clock64();
            const float mine = part[i], theirs = __uint_as_float((unsigned) w[j]);
            full[i] = c == 0 ? mine + theirs : theirs + mine;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        cnt[0] = k + 1;
        if (xt) {
            long long* x = xt + (size_t) (k & 8191) * 3;
            x[0] = c1 - c0, x[1] = c2 - c1, x[2] = clock64() - c0;
        }
    }
}
// k_w_get + k_w_combine for the exact-T graphs (the same bits): blocks (D / 256, T) each wait for the other card's slot, add their
// 256 partial sums and combine; the last block to finish (done) moves the exchange's counter
__global__ void k_w_getc(const float* __restrict__ part, const float* other_slot, volatile unsigned* other_flag, unsigned* cnt, unsigned* done,
                         int c, float* __restrict__ res, const float* __restrict__ li, float* __restrict__ sqp) {
    const int t = blockIdx.y;
    const unsigned k = cnt[0];
    __shared__ bool last;
    if (threadIdx.x == 0) {
        long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float* o = other_slot + (size_t) (k % XR) * TMAX * N;
    const float mine = part[t * N + i % N], theirs = __ldcv(o + t * N + i % N);
    const float out = c == 0 ? mine + theirs : theirs + mine;
    const float r = res[t * D + i] + out * 2.f * sigm(li[t * (LR + HC) + LR + i / N]);
    res[t * D + i] = r;
    const float s = block_sum(r * r);
    if (threadIdx.x == 0) {
        sqp[t * 32 + blockIdx.x] = s;
        last = atomicAdd(done, 1u) == gridDim.x * gridDim.y - 1;
    }
    __syncthreads();
    if (last && threadIdx.x == 0) {
        *done = 0;
        cnt[0] = k + 1;
    }
}
// k_w_get + k_w_combine in one block for a window of exactly TT tokens (the same bits): one wait on the other card's flag, its
// T x N partials read once into shared memory beside this card's, then res += out 2 sigmoid(inject) and each 256-value chunk's
// sum of squares made as k_w_combine's blocks make it (a group of 8 warps a chunk, 4 chunks at a time)
template <int TT>
__global__ void __launch_bounds__(1024) k_w_getc1(const float* __restrict__ part, const float* other_slot, volatile unsigned* other_flag,
                                                  unsigned* cnt, int c, float* __restrict__ res, const float* __restrict__ li,
                                                  float* __restrict__ sqp) {
    __shared__ float out[TT * N];
    __shared__ float parts[32];
    const unsigned k = cnt[0];
    if (threadIdx.x == 0) {
        long long t0 = clock64();
        while ((int) (*other_flag - (k + 1)) < 0) {
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: window exchange %u waits too long\n", k);
                __trap();
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    const float* o = other_slot + (size_t) (k % XR) * TMAX * N;
    for (int e = threadIdx.x; e < TT * N; e += 1024) {
        const float mine = part[e], theirs = __ldcv(o + e);
        out[e] = c == 0 ? mine + theirs : theirs + mine;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = threadIdx.x >> 8, tg = threadIdx.x & 255;
    for (int t = 0; t < TT; ++t)
        for (int b0 = 0; b0 < D / 256; b0 += 4) {
            const int b = b0 + g, i = b * 256 + tg;
            const float r = res[t * D + i] + out[t * N + i % N] * 2.f * sigm(li[t * (LR + HC) + LR + i / N]);
            res[t * D + i] = r;
            const float v = warp_sum(r * r);
            __syncthreads();
            if (lane == 0) parts[warp] = v;
            __syncthreads();
            if ((warp & 7) == 0) {
                float sm = lane < 8 ? parts[warp + lane] : 0.f;
                sm = warp_sum(sm);
                if (lane == 0) sqp[t * 32 + b] = sm;
            }
        }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}
// the exchange in 8-byte words (Inkling p52): a value with its exchange's number in the high half, so the reader waits on each word
// it reads (no fence, no flag); the ring of XR slots keeps an old word's number from matching
__global__ void __launch_bounds__(1024) k_w_put8(const float* __restrict__ part, unsigned long long* slot, const unsigned* __restrict__ cnt, const int* __restrict__ pT) {
    const unsigned k = cnt[0];
    const int n = pT[0] * N;
    unsigned long long* s = slot + (size_t) (k % XR) * TMAX * N;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] = ((unsigned long long) (k + 1) << 32) | __float_as_uint(part[i]);
}
__global__ void __launch_bounds__(1024) k_w_get8(const float* __restrict__ part, const unsigned long long* other, unsigned* cnt, float* __restrict__ full, int c,
                         const int* __restrict__ pT) {
    const unsigned k = cnt[0];
    const int n = pT[0] * N;
    const volatile unsigned long long* o = other + (size_t) (k % XR) * TMAX * N;
    // 8 words a thread read at once, then each one waited on (a lone wait a word reads them one after another over PCIe)
    for (int base = threadIdx.x; base < n; base += blockDim.x * 8) {
        unsigned long long w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x;
            w[j] = i < n ? o[i] : 0ull;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = base + j * blockDim.x;
            if (i >= n) break;
            const long long t0 = clock64();
            while ((unsigned) (w[j] >> 32) != k + 1) {
                w[j] = o[i];
                if (clock64() - t0 > 30000000000LL) {
                    printf("q4e: window exchange %u (8-byte words) waits too long\n", k);
                    __trap();
                }
            }
            const float mine = part[i], theirs = __uint_as_float((unsigned) w[j]);
            full[i] = c == 0 ? mine + theirs : theirs + mine;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) cnt[0] = k + 1;
}
// rms norm of each (stream, token) of N values with the stream's weight row: blocks (HC, T); x, y [t][D]
__global__ void k_w_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, float eps, const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const float* xs = x + (size_t) t * D + blockIdx.x * N;
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += xs[i] * xs[i];
    s = block_sum(s);
    const float r = rsqrtf(s / N + eps);
    const float* ws = w + blockIdx.x * N;
    float* ys = y + (size_t) t * D + blockIdx.x * N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) ys[i] = xs[i] * r * ws[i];
}
// PLE's gate over the window: blocks (HC, T); key, qn [t][D], value [t][N] -> gated [t][D]
__global__ void k_w_ple_gate(const float* __restrict__ key, const float* __restrict__ qn, const float* __restrict__ value, float* __restrict__ gated,
                             const int* __restrict__ pT) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int c = blockIdx.x;
    const float* kk = key + (size_t) t * D + c * N;
    const float* qq = qn + (size_t) t * D + c * N;
    float s = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) s += kk[i] * qq[i];
    s = block_sum(s) * rsqrtf((float) N);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float g = sigm(s > 0.f ? mag : (s < 0.f ? -mag : 0.f));
    for (int i = threadIdx.x; i < N; i += blockDim.x) gated[(size_t) t * D + c * N + i] = value[(size_t) t * N + i] * g;
}
// PLE's conv over the window, token after token (a channel's 9-deep history in registers); res [t][D] += gated + silu(conv)
template <bool MS = false>
__global__ void k_w_ple_conv(const float* __restrict__ xn, const float* __restrict__ w, float* __restrict__ hist, const float* __restrict__ gated,
                             float* __restrict__ res, const int* __restrict__ pT, float* __restrict__ snap, const int* __restrict__ psnap,
                             const MTab* __restrict__ mt = nullptr, const SPtr* __restrict__ sp = nullptr) {
    int T = pT[0];
    if constexpr (MS) {   // entry blockIdx.y's rows over its slot's history
        const int e = blockIdx.y;
        if (e >= mt->n) return;
        const size_t ro = (size_t) mt->o[e] * D;
        T = mt->r[e];
        xn += ro, gated += ro, res += ro;
        hist = sp[mt->slot[e]].ple;
        snap += (size_t) mt->b[e] * 9 * D;
    }
    const bool sn = psnap[0];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const float w0 = w[4 * c], w1 = w[4 * c + 1], w2 = w[4 * c + 2], w3 = w[4 * c + 3];
    float h[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) h[k] = hist[k * D + c];
    for (int t = 0; t < T; ++t) {
        const float x = xn[(size_t) t * D + c];
        const float o = w0 * h[8] + w1 * h[5] + w2 * h[2] + w3 * x;
#pragma unroll
        for (int k = 8; k > 0; --k) h[k] = h[k - 1];
        h[0] = x;
        res[(size_t) t * D + c] += gated[(size_t) t * D + c] + silu(o);
        if (sn && t < T - 1)
#pragma unroll
            for (int k = 0; k < 9; ++k) snap[(size_t) t * 9 * D + k * D + c] = h[k];
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) hist[k * D + c] = h[k];
}

// the MTP layer's input: blocks (HC + 1, T): block s < HC: x[s][t][N..2N) = rms(h[t] stream s) * hnorm[s]; block HC: x[s][t][0..N) =
// rms(e[t]) * enorm for every stream (eh_proj reads [e_norm ; h_norm_s] a stream); tmaj: rows [t][s] (row t HC + s) instead of [s][t]
__global__ void k_mtp_in(const float* __restrict__ e, const float* __restrict__ h, const float* __restrict__ enorm, const float* __restrict__ hnorm,
                         float* __restrict__ x, float eps, const int* __restrict__ pT, int tmaj = 0) {
    const int t = blockIdx.y;
    if (t >= pT[0]) return;
    const int b = blockIdx.x;
    const float* src = b < HC ? h + (size_t) t * D + b * N : e + (size_t) t * N;
    float sq = 0.f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) sq += src[i] * src[i];
    sq = block_sum(sq);
    const float r = rsqrtf(sq / N + eps);
    if (b < HC) {
        float* o = x + (tmaj ? (size_t) t * HC + b : (size_t) b * TMAX + t) * 2 * N + N;
        for (int i = threadIdx.x; i < N; i += blockDim.x) o[i] = src[i] * r * hnorm[b * N + i];
    } else {
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            const float v = src[i] * r * enorm[i];
            for (int c = 0; c < HC; ++c) x[(tmaj ? (size_t) t * HC + c : (size_t) c * TMAX + t) * 2 * N + i] = v;
        }
    }
}

// a draft window's commit: the recurrent states as they were after token keep (blockIdx.y: the table's entry)
struct SnapCopy {
    const float* snap;   // the entry's snapshots, one every n floats
    float* dst;          // its state
    int n;
};
__global__ void k_commit(const SnapCopy* __restrict__ tab, int keep) {
    const SnapCopy e = tab[blockIdx.y];
    const float4* s = (const float4*) (e.snap + (size_t) keep * e.n);
    float4* d = (float4*) e.dst;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < e.n / 4; i += gridDim.x * blockDim.x) d[i] = s[i];
}

// argmax of each token's half of the vocabulary (blocks T)
__global__ void k_w_argmax(const float* __restrict__ l, int n, int ld, int base, float* __restrict__ out, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float bv[32];
    __shared__ int bi[32];
    const float* lt = l + (size_t) t * ld;
    float v = -INFINITY;
    int ix = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (lt[i] > v) v = lt[i], ix = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
        if (v2 > v || (v2 == v && i2 < ix)) v = v2, ix = i2;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = ix;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (bv[w] > v || (bv[w] == v && bi[w] < ix)) v = bv[w], ix = bi[w];
        out[2 * t] = v;
        out[2 * t + 1] = __int_as_float(base + ix);
    }
}

// the fold (the MTP layer right after a verify window, 5 Dec): each row's (value, index) of this card's half to the other card as two
// 8-byte words tagged with the fold's number, then each row's token made as the host makes it (card 1's index when its value is
// larger); a warp, a lane a row
__global__ void k_fold_tok(const float* __restrict__ am, unsigned long long* peer, const unsigned long long* own, unsigned* cnt, int c, int T,
                           int* __restrict__ tok) {
    const int t = threadIdx.x;
    const unsigned k = cnt[0];
    const unsigned long long tag = (unsigned long long) (k + 1) << 32;
    if (t < T) {
        const float v = am[2 * t];
        const unsigned ix = __float_as_uint(am[2 * t + 1]);
        unsigned long long* ps = peer + (size_t) (k % XR) * TMAX * 2;
        ps[2 * t] = tag | __float_as_uint(v);
        ps[2 * t + 1] = tag | ix;
        const volatile unsigned long long* os = own + (size_t) (k % XR) * TMAX * 2;
        unsigned long long a = os[2 * t], b = os[2 * t + 1];
        const long long t0 = clock64();
        while ((unsigned) (a >> 32) != k + 1 || (unsigned) (b >> 32) != k + 1) {
            a = os[2 * t], b = os[2 * t + 1];
            if (clock64() - t0 > 30000000000LL) {
                printf("q4e: fold %u waits too long\n", k);
                __trap();
            }
        }
        const float vo = __uint_as_float((unsigned) a);
        const int io = (int) (unsigned) b;
        const float v0 = c == 0 ? v : vo, v1 = c == 0 ? vo : v;
        const int i0 = c == 0 ? (int) ix : io, i1 = c == 0 ? io : (int) ix;
        tok[t] = v1 > v0 ? i1 : i0;
    }
    __syncwarp();
    if (t == 0) cnt[0] = k + 1;
}
// a token row of the IQ4_NL table (page-locked host memory, mapped) to f32 as the host's iq4nl_row makes it; blocks T. Q6: the
// Q6_K table of UD-Q5_K_XL (12 Dec) as the host's deq_k_row makes it: (d * sc) * (q - 32), the same two roundings. BF16: the
// BF16 table (Qwen4 ISTA) as the host's table_row makes it: the high half of each f32 (the same bits)
template <bool Q6 = false, bool BF16 = false>
__global__ void __launch_bounds__(256) k_fold_emb(const uint8_t* __restrict__ tab, size_t rb, const int* __restrict__ tok, float* __restrict__ e) {
    const int t = blockIdx.x;
    const uint8_t* row = tab + (size_t) tok[t] * rb;
    if constexpr (BF16) {
        const uint16_t* r = (const uint16_t*) row;
        for (int j = threadIdx.x; j < N; j += 256) e[(size_t) t * N + j] = __uint_as_float((uint32_t) r[j] << 16);
        return;
    }
    if constexpr (Q6) {
        for (int j = threadIdx.x; j < N; j += 256) {
            const uint8_t* b = row + 210 * (j >> 8);
            const int i = j & 255, n2 = i >> 7, part = (i >> 5) & 3, l = i & 31, is = l >> 4;
            const uint8_t* ql = b + 64 * n2;
            const uint8_t* qh = b + 128 + 32 * n2;
            const int8_t* sc = (const int8_t*) (b + 192 + 8 * n2);
            __half_raw r;
            r.x = (unsigned short) (b[208] | (b[209] << 8));
            const float d = __half2float(__half(r));
            const int lo = part & 1 ? ql[l + 32] : ql[l];
            const int q = ((part & 2 ? lo >> 4 : lo & 0xF) | (((qh[l] >> (2 * part)) & 3) << 4)) - 32;
            const float ds = d * (float) sc[is + 2 * part];
            e[(size_t) t * N + j] = ds * (float) q;
        }
        return;
    }
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int j = threadIdx.x; j < N; j += 256) {
        const int b = j >> 5, l = j & 31;
        const uint8_t* p = row + 18 * b;
        __half_raw r;
        r.x = (unsigned short) (p[0] | (p[1] << 8));
        const float d = __half2float(__half(r));
        const int q = l < 16 ? p[2 + l] & 0xF : p[2 + l - 16] >> 4;
        e[(size_t) t * N + j] = d * kv[q];
    }
}

// the next kernel's weights into L2 while the card waits (the exchange, the recurrence's few blocks): a prefetch a 128-byte line
__global__ void k_l2(const char* __restrict__ p, size_t n) {
    for (size_t o = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 128; o < n; o += (size_t) gridDim.x * blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
}

// k_w_argmax for the drafter: also the sum of exp(l - max) over this card's half (out: max, index, sum), for the draft's probability
__global__ void k_w_argmax_p(const float* __restrict__ l, int n, int ld, float* __restrict__ out, const int* __restrict__ pT) {
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ float vmax;
    const float* lt = l + (size_t) t * ld;
    float v = -INFINITY;
    int ix = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (lt[i] > v) v = lt[i], ix = i;
    for (int o = 16; o; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, ix, o);
        if (v2 > v || (v2 == v && i2 < ix)) v = v2, ix = i2;
    }
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = v, bi[threadIdx.x >> 5] = ix;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (bv[w] > v || (bv[w] == v && bi[w] < ix)) v = bv[w], ix = bi[w];
        vmax = v;
        out[3 * t] = v;
        out[3 * t + 1] = __int_as_float(ix);
    }
    __syncthreads();
    const float m = vmax;
    float sm = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sm += __expf(lt[i] - m);
    sm = warp_sum(sm);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) bv[threadIdx.x >> 5] = sm;
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) a += bv[w];
        out[3 * t + 2] = a;
    }
}

}  // namespace q4e
// ---- Finding 6 (16 Dec): k_sel_fused: k_sel_bound and k_sel_fin in one kernel, float-value linear bins over the group keys and
// candidates, warp-0 bin scans and exact selection, bitmap output; the same lists as k_idx_sel (fallback sel_pass over all
// scores when a bin, the groups or the candidates overflow)
namespace q4e {
constexpr int SELF_CAP = 2560, SELF_BINS = 1024, SELF_HS = 32 * 33;
__device__ __forceinline__ int self_hp(int b) { return (b & 31) * 33 + (b >> 5); }   // hist tucked (stride 33): both bin scans conflict-free
__device__ __forceinline__ int self_warp_append(int pred, int* cnt_s, int* arr, int cap, int val) {
    const int lane = threadIdx.x & 31;
    const unsigned m = __ballot_sync(0xffffffffu, pred != 0);
    if (!m) return -1;
    const int leader = __ffs(m) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(cnt_s, __popc(m));
    base = __shfl_sync(0xffffffffu, base, leader);
    const int pos = base + __popc(m & ((1u << lane) - 1u));
    if (pred && pos < cap) arr[pos] = val;
    return pos;
}
__device__ __forceinline__ unsigned self_bin_f(float v, float lo, float scale) {
    const float x = (v - lo) * scale;
    return x < (float) (SELF_BINS - 1) ? (unsigned) x : (unsigned) (SELF_BINS - 1);
}
// warp 0: the bin of the QSA_TOP-th largest count (bins descending), writing its bin and the count above it
__device__ __forceinline__ void self_scan_bins(const int* hist, int* hs, int* as) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) *hs = -1;
    __syncwarp();
    int ls = 0;
#pragma unroll 8
    for (int i = 0; i < 32; ++i) ls += hist[(31 - i) * 33 + (31 - lane)];
    int inc = ls;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, inc >= QSA_TOP);
    if (hit) {
        const int leader = __ffs(hit) - 1;
        const int excl = __shfl_sync(0xffffffffu, inc - ls, leader);
        const int c = hist[(31 - lane) * 33 + (31 - leader)];   // lane's bin (descending) of the leader's 32
        int pref = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, pref, o);
            if (lane >= o) pref += v;
        }
        const unsigned hit2 = __ballot_sync(0xffffffffu, pref >= QSA_TOP - excl);
        if (lane == __ffs(hit2) - 1) {
            *hs = SELF_BINS - 1 - 32 * leader - lane;
            *as = excl + pref - c;
        }
    }
}
// warp 0 alone: rank-th largest (1-based) of arr[0..n), unsigned bit patterns; Tout the value, eqout how many of the equal take
// (n <= 32: callers fall back to sel_pass for more survivors)
__device__ __forceinline__ void self_warp_select(const int* arr, int n, int rank, int* hist, unsigned& Tout, int& eqout) {
    (void) hist;
    if (n <= 1) { Tout = (unsigned) arr[0]; eqout = rank; return; }
    const int lane = threadIdx.x & 31;
    const unsigned v = lane < n ? (unsigned) arr[lane] : 0u;
    int gt = 0, eq = 0;
#pragma unroll 1
    for (int i = 0; i < n; ++i) {
        const unsigned x = __shfl_sync(0xffffffffu, v, i);
        gt += lane < n && x > v;
        eq += lane < n && v == x;
    }
    const int src = __ffs(__ballot_sync(0xffffffffu, lane < n && gt < rank && gt + eq >= rank)) - 1;
    Tout = __shfl_sync(0xffffffffu, v, src);
    eqout = rank - __shfl_sync(0xffffffffu, gt, src);
}
template <bool BM = true>
__global__ void __launch_bounds__(1024, 2) k_sel_fused(const float* __restrict__ sc, int scs, const float* __restrict__ gm, int gms,
                                                    const int* __restrict__ ppos, int* __restrict__ pl, int* __restrict__ pln,
                                                    const int* __restrict__ pT, SelBuf sb, int toff = 0) {
    constexpr int CAP = SELF_CAP, BINS = SELF_BINS;
    const int t = blockIdx.x;
    if (t >= pT[0]) return;
    const int r = ppos[0] + toff + t, nv = (r + 1) >> 2;
    if (nv < sb.deep) return;
    F6_MARK(0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int gl[CAP], Earr[CAP], Cs[CAP], hist[SELF_HS];
    __shared__ int S[BM ? 1 : QSA_TOP];
    __shared__ int wsum[64], wlo[32], whi[32];
    __shared__ unsigned pfx_s;
    __shared__ int kth_s;
    __shared__ int hit_s, above_s, ngl_s, nc_s, m_s, m2_s, K_s, T_s, eq_s, ne_s, ns_s;
    __shared__ float gflo_s, gfhi_s;
    extern __shared__ int dyn[];
    unsigned* bm = reinterpret_cast<unsigned*>(dyn);   // nw words of the bitmap (the launch sizes the shared memory)
    const int ng = 4 * ((nv + 63) >> 6);
    const float* gt = gm + (size_t) t * gms;
    const float* st = sc + (size_t) t * scs;
    int* out = pl + (size_t) t * QSA_PL;
    const int nw = (nv + 31) >> 5;
    // ---- A: the 512th largest group key (key = bits + 1, 0 for no visible block), by a float-value linear histogram
    float a = INFINITY, b = -INFINITY;
#pragma unroll 1
    for (int g = tid; g < ng; g += 1024) {
        const float v = __ldg(&gt[g]);
        if (v >= 0.f) {
            if (v < a) a = v;
            if (v > b) b = v;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float x = __shfl_down_sync(0xffffffffu, a, o);
        if (x < a) a = x;
        const float y = __shfl_down_sync(0xffffffffu, b, o);
        if (y > b) b = y;
    }
    if (lane == 0) wlo[warp] = __float_as_int(a), whi[warp] = __float_as_int(b);
#pragma unroll 1
    for (int i = tid; i < SELF_HS; i += 1024) hist[i] = 0;
    if constexpr (BM) {
#pragma unroll 1
        for (int w = tid; w < nw; w += 1024) bm[w] = 0u;
    }
    if (tid == 0) hit_s = -1, ngl_s = 0, nc_s = 0, m_s = 0, m2_s = 0, ne_s = 0, ns_s = 0;
    __syncthreads();
    F6_MARK(1);
    if (tid < 32) {
        float x = __int_as_float(wlo[tid]), y = __int_as_float(whi[tid]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float a = __shfl_down_sync(0xffffffffu, x, o);
            if (a < x) x = a;
            const float b = __shfl_down_sync(0xffffffffu, y, o);
            if (b > y) y = b;
        }
        if (tid == 0) gflo_s = x, gfhi_s = y;
    }
    __syncthreads();
    const float gflo = gflo_s, gfhi = gfhi_s;
    const float gscale = gfhi > gflo ? (float) (BINS - 1) / (gfhi - gflo) : 0.f;
#pragma unroll 1
    for (int g = tid; g < ng; g += 1024) {
        const float v = __ldg(&gt[g]);
        if (v >= 0.f) atomicAdd(&hist[self_hp(self_bin_f(v, gflo, gscale))], 1);
    }
    __syncthreads();
    F6_MARK(2);
    if (tid < 32) self_scan_bins(hist, &hit_s, &above_s);
    __syncthreads();
    F6_MARK(3);
    unsigned K = 0;
    bool fallback = hit_s < 0;
    int bstar = hit_s;
    if (!fallback) {
        // survivors of the bin (in gl), warp 0's exact selection of the 512th key
        const int ng_iter = (ng + 1023) >> 10;
#pragma unroll 1
        for (int it = 0; it < ng_iter; ++it) {
            const int g = it * 1024 + tid;
            const float v = g < ng ? __ldg(&gt[g]) : -1.f;
            bool hit = false;
            int k = 0;
            if (g < ng && v >= 0.f) {
                hit = gscale <= 0.f || (int) self_bin_f(v, gflo, gscale) == bstar;
                k = (int) (__float_as_uint(v) + 1u);
            }
            self_warp_append(hit, &m_s, gl, CAP, k);
        }
        __syncthreads();
        if (m_s > CAP || m_s > 32) fallback = true;
        else {
            if (tid < 32) {
                unsigned kk;
                int eq;
                self_warp_select(gl, m_s, QSA_TOP - above_s, hist, kk, eq);
                if (tid == 0) K_s = (int) kk;
            }
            __syncthreads();
            K = (unsigned) K_s;
            if (K == 0u) fallback = true;
        }
    }
    F6_MARK(4);
    int ngl = 0, nc = 0;
    if (!fallback) {
        const unsigned L = K - 1u;
        const float Lf = __uint_as_float(L), Uf = gfhi;
        const float cscale = Uf > Lf ? (float) (BINS - 1) / (Uf - Lf) : 0.f;
        // ---- B: the groups with key >= K (in gl), the candidates with score bits >= L (in Earr/Cs) and their histogram
        const int ng_iter = (ng + 1023) >> 10;
#pragma unroll 1
        for (int it = 0; it < ng_iter; ++it) {
            const int g = it * 1024 + tid;
            const float v = g < ng ? __ldg(&gt[g]) : -1.f;
            const bool hit = g < ng && v >= 0.f && __float_as_uint(v) + 1u >= K;
            self_warp_append(hit, &ngl_s, gl, CAP, g);
        }
#pragma unroll 1
        for (int i = tid; i < SELF_HS; i += 1024) hist[i] = 0;
        __syncthreads();
        F6_MARK(5);
        ngl = ngl_s;
        if (ngl > CAP) fallback = true;
        else {
            const int tot = ngl * SEL_G;
            nc = 0;
            for (int base = 0; base < tot; base += 4096) {
                int js[4];
                float fv[4];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int i = base + kk * 1024 + tid;
                    int j = -1;
                    if (i < tot) {
                        j = sel_member(gl[i >> 4], i & 15);
                        if (j >= nv) j = -1;
                    }
                    js[kk] = j;
                }
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int j = js[kk];
                    fv[kk] = __ldg(&st[j >= 0 ? j : 0]);
                }
                int lc = 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int j = js[kk];
                    if (j >= 0 && __float_as_uint(fv[kk]) >= L) ++lc;
                }
                int ct;
                const int off = scan1024i(lc, wsum, ct);
                int idx = 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int j = js[kk];
                    const float v = fv[kk];
                    const unsigned u = __float_as_uint(v);
                    if (j >= 0 && u >= L) {
                        const int c = nc + off + idx++;
                        if (c < CAP) Earr[c] = j, Cs[c] = (int) u;
                        atomicAdd(&hist[self_hp(self_bin_f(v, Lf, cscale))], 1);
                    }
                }
                nc += ct;
            }
            __syncthreads();
            F6_MARK(6);
            if (nc > CAP) fallback = true;
            else {
                // ---- C: the 512th largest candidate score bits
                if (tid < 32) self_scan_bins(hist, &hit_s, &above_s);
                __syncthreads();
                F6_MARK(7);
                const int cstar = hit_s;
                if (cstar < 0) fallback = true;
                else {
                    for (int base = 0; base < nc; base += 1024) {
                        const int i = base + tid;
                        int v = 0;
                        bool hit = false;
                        if (i < nc) {
                            v = Cs[i];
                            hit = cscale <= 0.f || (int) self_bin_f(__uint_as_float((unsigned) v), Lf, cscale) == cstar;
                        }
                        self_warp_append(hit, &m2_s, gl, CAP, v);
                    }
                    __syncthreads();
                    if (m2_s == 0 || m2_s > 32) fallback = true;
                    else {
                        if (tid < 32) {
                            unsigned tt;
                            int eq;
                            self_warp_select(gl, m2_s, QSA_TOP - above_s, hist, tt, eq);
                            if (tid == 0) T_s = (int) tt, eq_s = eq, ne_s = 0, ns_s = 0;
                        }
                        __syncthreads();
                    }
                }
            }
        }
    }
    F6_MARK(8);
    if (fallback) {
        unsigned prefix = 0, mask = 0;
        int kth = QSA_TOP;
        auto u = [&](int j) { return __float_as_uint(st[j]); };
        for (int shift = 24; shift >= 0; shift -= 8) sel_pass(u, nv, shift, prefix, mask, kth, hist, &pfx_s, &kth_s);
        int run_eq = 0, run_sel = 0;
        for (int base = 0; base < nv; base += 1024) {
            const int j = base + tid;
            const unsigned v = j < nv ? u(j) : 0u;
            const bool eq = j < nv && v == prefix, gtv = j < nv && v > prefix;
            int teq;
            const int eqr = run_eq + scan1024(eq, wsum, teq);
            const bool takeb = gtv || (eq && eqr < kth);
            int tsel;
            const int sr = run_sel + scan1024(takeb, wsum, tsel);
            if (takeb)
#pragma unroll
                for (int m = 0; m < 4; ++m) out[4 * sr + m] = 4 * j + m;
            run_eq += teq;
            run_sel += tsel;
        }
    } else {
        const unsigned T = (unsigned) T_s;
        const int eqtake = eq_s;
        // ---- D: the taken blocks (score > T) into the bitmap, the equal ones (score == T) into gl
        for (int base = 0; base < nc; base += 1024) {
            const int i = base + tid;
            int j = 0;
            unsigned v = 0;
            bool gt = false, eq = false;
            if (i < nc) {
                j = Earr[i];
                v = (unsigned) Cs[i];
                gt = v > T;
                eq = v == T;
            }
            if constexpr (BM) {
                if (gt || eq) atomicOr(&bm[j >> 5], 1u << (j & 31));
                self_warp_append(eq, &ne_s, gl, CAP, j);
            } else {
                const unsigned mg = __ballot_sync(0xffffffffu, gt);
                if (mg) {
                    const int leader = __ffs(mg) - 1;
                    int s0 = 0;
                    if (lane == leader) s0 = atomicAdd(&ns_s, __popc(mg));
                    s0 = __shfl_sync(0xffffffffu, s0, leader);
                    if (gt) S[s0 + __popc(mg & ((1u << lane) - 1u))] = j;
                }
                self_warp_append(eq, &ne_s, gl, CAP, j);
            }
        }
        __syncthreads();
        F6_MARK(9);
        const int ne = ne_s;
        if constexpr (BM) {
            if (ne > eqtake) {   // ties past the take: the lowest block indices are the ones taken
                int np = 1;
                while (np < ne) np <<= 1;
#pragma unroll 1
                for (int i = ne + tid; i < np; i += 1024) gl[i] = 0x7FFFFFFF;
                __syncthreads();
                sort_block(gl, np);
                for (int i = eqtake + tid; i < ne; i += 1024) {
                    const int j = gl[i];
                    atomicAnd(&bm[j >> 5], ~(1u << (j & 31)));
                }
                __syncthreads();
            }
            F6_MARK(10);
            const int per = (nw + 1023) >> 10, w0 = tid * per, w1 = min(nw, w0 + per);
            int c = 0;
#pragma unroll 1
            for (int w = w0; w < w1; ++w) c += __popc(bm[w]);
            int total;
            int o = scan1024i(c, wsum, total);
            Q4E_ASSERT(tid || total == QSA_TOP, "q4e chk: k_sel_fused r %d: %d taken of %d blocks, ng %d nc %d\n", r, total, nv, ng, nc);
            for (int w = w0; w < w1; ++w)
                for (unsigned b = bm[w]; b; b &= b - 1u, ++o) {
                    const int j = 32 * w + __ffs(b) - 1;
                    reinterpret_cast<int4*>(out)[o] = make_int4(4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3);
                }
        } else {
            int np = 1;
            while (np < ne) np <<= 1;
            if (np > 1) {
                for (int i = ne + tid; i < np; i += 1024) gl[i] = 0x7FFFFFFF;
                __syncthreads();
                sort_block(gl, np);
            }
            const int s0 = ns_s;
            for (int i = tid; i < eqtake; i += 1024) S[s0 + i] = gl[i];
            __syncthreads();
            sort_block(S, QSA_TOP);
            for (int i = tid; i < QSA_TOP; i += 1024) {
                const int j = S[i];
                reinterpret_cast<int4*>(out)[i] = make_int4(4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3);
            }
        }
    }
    const int ntail = (r + 1) & 3;
    if (tid < ntail) out[4 * QSA_TOP + tid] = r - ntail + 1 + tid;
    if (tid == 0) pln[t] = 4 * QSA_TOP + ntail;
    if (tid < 4) sb.cnt[t * 4 + tid] = 0;
#ifdef F6_TS
    __syncthreads();
    F6_MARK(11);
#endif
}
}  // namespace q4e
#ifdef F6_TS
static void f6_ts_print(const char* tag) {
    unsigned long long h[16];
    cudaDeviceSynchronize();
    cudaMemcpyFromSymbol(h, g_f6_ts, sizeof(h));
    double base = (double) h[0];
    std::fprintf(stderr, "F6TS %s:", tag);
    for (int i = 1; i < 12; ++i) std::fprintf(stderr, " p%d %.0f", i, (double) h[i] - base);
    std::fprintf(stderr, " | old bound %.0f fin %.0f\n", (double) ((long long) (h[13] - h[12])), (double) ((long long) (h[15] - h[14])));
}
#endif

