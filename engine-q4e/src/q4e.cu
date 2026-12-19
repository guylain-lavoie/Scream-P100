// q4e: our own engine for Qwen4-35B-A3B on two Tesla P100 16 GB (4 Dec 2026). Phase 1: correctness.
//
// Every layer runs on both cards at once, each with half of it:
//   - GDN: value heads {8c..8c+7, 16+8c..16+8c+7} and key heads 8c..8c+7;
//   - attention: query heads 8c..8c+7 and KV head c;
//   - MoE: rows 256c..256c+255 of every expert's gate and up, the same columns of its down; the shared expert likewise;
//   - the output head: vocabulary rows by halves.
// The token mixer's output projection and the MoE's down give each card a partial sum; the two are added on the host
// (card 0's + card 1's, the same bits on both) and sent back. The hyper-connection mixers, the router and PLE run on
// both cards on the full residual, so the two cards' residuals stay the same bits.
//
//   q4e --model FIRST_SHARD.gguf --prompts TOKENS.json --dump PREFIX [--greedy N]
// TOKENS.json: [[ids of prompt 0], [ids of prompt 1], ...]; writes PREFIX.<n> (the first answer token's logits, f32, the whole
// vocabulary) and, with --greedy, PREFIX.<n>.tok (N greedy tokens).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gguf_min.hpp"
#include "q4e_fast.cuh"
#include "q4e_kern.cuh"
#include "q4e_repack.cuh"
#include "q4e_win.cuh"
#include "q4e_serve.hpp"

namespace q4e {

#define CK(x)                                                                                                       \
    do {                                                                                                            \
        cudaError_t e_ = (x);                                                                                       \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + cudaGetErrorString(e_) + " at " #x); \
    } while (0)

constexpr int NL = 40, NEXP = 256, TOPK = 8, FF = 512, FFH = FF / 2, NVH = 32, NKH = 16, HS = 128, NQH = 16, HD = 256;
constexpr int VOCAB = 248320;
constexpr float EPS = 1e-6f, ROPE_BASE = 1e7f;
#ifndef Q4E_MAXPOS
#define Q4E_MAXPOS 32768
#endif
// positions a conversation, set before an Engine is made (Q4E_CTX, serve --max-context; a multiple of 256, default Q4E_MAXPOS). K/V is
// f16 (5 Dec: 11 attention layers x 1 KB a position a card, 0.37 GB at 32768; was f32), QSA's pooled keys f16 (their values were f16
// already), the raw keys in mapped host memory; QSA from 2051 on
inline int MAXPOS = Q4E_MAXPOS;
// context sizes are positions of a slot's K/V: positive, a multiple of 256, and at most CTX_MAX (a hard sanity bound well
// below INT_MAX, so rounding and every byte computation stay in range; allocations still check the cards' memory)
constexpr long long CTX_MAX = 1LL << 24;
inline long long parse_ctx_long(const char* s, const char* what) {
    if (!s || !*s) throw std::runtime_error(std::string("q4e: ") + what + ": empty context size");
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != 0)
        throw std::runtime_error(std::string("q4e: ") + what + ": not a context size: " + s);
    if (n <= 0 || n > CTX_MAX)
        throw std::runtime_error(std::string("q4e: ") + what + ": context size " + std::to_string(n) + " outside 1 .. " + std::to_string(CTX_MAX));
    return n;
}
inline int ctx_round(long long n) {
    if (n <= 0 || n > CTX_MAX) throw std::runtime_error("q4e: context size " + std::to_string(n) + " outside 1 .. " + std::to_string(CTX_MAX));
    const long long r = std::max(4096LL, (n + 255) / 256 * 256);
    return (int) r;
}
// conversation slots the K/V's allocation leaves room for (serve --batch, set before an Engine is made): KV_SLOTS - 1 extra slots,
// extra slot s of slot_ctx_of(KV_SLOT_CTXS, s) positions (their K/V, pooled keys and recurrent states on the cards)
inline int KV_SLOTS = 1;
inline std::vector<int> KV_SLOT_CTXS{16384};
// extra slot s's positions (s >= 1) from a list of sizes, one a slot from slot 1 on (the last for every slot past the list)
inline int slot_ctx_of(const std::vector<int>& v, int s) {
    if (v.empty()) return 16384;
    return v[(size_t) std::min(std::max(s, 1), (int) v.size()) - 1];
}
// Q4E_SLOT_CTX (10 Dec): one size for every extra slot ("8192"), or a size a slot from slot 1 on ("40960,8192"; the last one
// for the slots past the list), so one extra slot can hold a long conversation (an agent's) beside short ones. Each a multiple
// of 256, at least 4096
inline std::vector<int> slot_ctx_env(int def) {
    std::vector<int> v;
    if (const char* e = std::getenv("Q4E_SLOT_CTX")) {
        const char* p = e;
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (!*p) break;
            char* end = nullptr;
            errno = 0;
            const long long n = std::strtoll(p, &end, 10);
            if (errno == ERANGE || end == p || (*end != 0 && *end != ',' && *end != ' '))
                throw std::runtime_error(std::string("q4e: Q4E_SLOT_CTX: sizes separated by commas, not ") + e);
            if (n <= 0 || n > CTX_MAX)
                throw std::runtime_error(std::string("q4e: Q4E_SLOT_CTX: context size ") + std::to_string(n) + " outside 1 .. " + std::to_string(CTX_MAX));
            v.push_back((int) std::max(4096LL, n / 256 * 256));
            p = end;
        }
    }
    if (v.empty()) v.push_back(def);
    return v;
}
// strict boolean environment setting (0/1, true/false, yes/no, on/off; anything else is an error, not silently true or false)
inline bool env_bool(const char* name, bool def = false) {
    const char* e = std::getenv(name);
    if (!e) return def;
    std::string v = e;
    for (char& c : v) c = (char) std::tolower((unsigned char) c);
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    throw std::runtime_error(std::string("q4e: ") + name + ": not a boolean (0/1, true/false, yes/no, on/off): " + e);
}
inline bool no_mtp_layer() { return env_bool("Q4E_NO_MTP_LAYER", false); }
// strict integer environment setting: decimal, whole string, within [lo, hi]; unset gives def, anything else throws
inline long long env_int64(const char* name, long long def, long long lo, long long hi) {
    const char* e = std::getenv(name);
    if (!e) return def;
    char* end = nullptr;
    errno = 0;
    const long long n = std::strtoll(e, &end, 10);
    if (errno == ERANGE || end == e || *end != 0)
        throw std::runtime_error(std::string("q4e: ") + name + ": not an integer: " + e);
    if (n < lo || n > hi)
        throw std::runtime_error(std::string("q4e: ") + name + ": " + std::to_string(n) + " outside " + std::to_string(lo) + " .. " +
                                 std::to_string(hi));
    return n;
}
inline int env_int(const char* name, int def, int lo, int hi) { return (int) env_int64(name, def, lo, hi); }
// a MiB setting converted to bytes without shifting a negative or huge value (0 .. 1 TiB)
inline size_t env_mib(const char* name, long long def, long long lo = 0, long long hi = 1LL << 20) {
    return (size_t) env_int64(name, def, lo, hi) << 20;
}
// pictures (serve --vision, set before an Engine is made): slot 0's rotary table on each card, MAXPOS x 3 ints (9.4 MB at 768k)
inline bool VISION = false;
// the dense attention kernels without QSA (k_attn_dec2 without graphs, k_w_attn with Q4E_OFF=attn3) keep scores for this many positions
constexpr int DENSE_MAX = 32768;

// ------------------------------------------------------------------ host side: slicing GGUF tensors
struct Mat {
    uint8_t* d = nullptr;
    size_t rb = 0;   // bytes a row
    int ncols = 0, nrows = 0, type = -1;
    int8_t* q8 = nullptr;    // Q8_0 repacked: the values (nrows x ncols)
    __half* q8d = nullptr;   // and the scales (nrows x ncols / 32)
};

size_t row_bytes(int type, int64_t ncols) {
    const GTypeInfo ti = gtype_info((uint32_t) type);
    if (!ti.block || !ti.bytes)
        throw std::runtime_error("q4e: row_bytes: unknown tensor type " + std::to_string(type));
    if (ncols < 0 || ncols % ti.block)
        throw std::runtime_error("q4e: row_bytes: " + std::to_string(ncols) + " columns is not whole blocks of " + std::to_string(ti.block) +
                                 " (type " + std::to_string(type) + ")");
    return (size_t) (ncols / ti.block) * ti.bytes;
}

// rows [r0, r0 + n) for each range, of expert e (or the whole 2-D tensor)
std::vector<uint8_t> take_rows(const GTensor& t, const std::vector<std::pair<int, int>>& ranges, int e = 0) {
    const size_t rb = t.row_bytes();
    if (t.ne[0] <= 0 || t.ne[1] <= 0 || t.ne[1] > INT32_MAX)
        throw std::runtime_error("take_rows: " + t.name + ": bad shape");
    if (e < 0 || (long long) e >= t.ne[2])
        throw std::runtime_error("take_rows: " + t.name + ": expert " + std::to_string(e) + " outside 0 .. " + std::to_string(t.ne[2]));
    const uint8_t* base = t.data + (size_t) e * t.ne[1] * rb;
    std::vector<uint8_t> out;
    for (auto [r0, n] : ranges) {
        if (r0 < 0 || n < 0 || (long long) r0 + n > t.ne[1])
            throw std::runtime_error("take_rows: " + t.name + ": rows [" + std::to_string(r0) + ", " + std::to_string(r0) + " + " +
                                     std::to_string(n) + ") outside 0 .. " + std::to_string(t.ne[1]));
        out.insert(out.end(), base + (size_t) r0 * rb, base + (size_t) (r0 + n) * rb);
    }
    return out;
}
// the loader's tensor shape contract (ggml order: ne0 columns, ne1 rows, ne2 experts)
void want_shape(const GTensor& t, const char* what, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1) {
    if (t.ne[0] != ne0 || t.ne[1] != ne1 || t.ne[2] != ne2 || t.ne[3] != 1)
        throw std::runtime_error("q4e: " + std::string(what) + " (" + t.name + "): shape [" + std::to_string(t.ne[0]) + ", " +
                                 std::to_string(t.ne[1]) + ", " + std::to_string(t.ne[2]) + ", " + std::to_string(t.ne[3]) +
                                 "], expected [" + std::to_string(ne0) + ", " + std::to_string(ne1) + ", " + std::to_string(ne2) + ", 1]");
}
// columns of every row: the column ranges (whole blocks) one after another
std::vector<uint8_t> take_cols(const GTensor& t, const std::vector<std::pair<int, int>>& ranges0, int e = 0) {
    // adjacent ranges merged (ggml-org's Q4_K ssm_out: 128-column heads, in groups of 8 = whole blocks)
    std::vector<std::pair<int, int>> ranges;
    for (auto [c0, n] : ranges0)
        if (!ranges.empty() && ranges.back().first + ranges.back().second == c0) ranges.back().second += n;
        else ranges.push_back({c0, n});
    const size_t rb = t.row_bytes();
    const GTypeInfo ti = gtype_info(t.type);
    if (t.ne[0] <= 0 || t.ne[1] <= 0 || t.ne[1] > INT32_MAX)
        throw std::runtime_error("take_cols: " + t.name + ": bad shape");
    if (e < 0 || (long long) e >= t.ne[2])
        throw std::runtime_error("take_cols: " + t.name + ": expert " + std::to_string(e) + " outside 0 .. " + std::to_string(t.ne[2]));
    const uint8_t* base = t.data + (size_t) e * t.ne[1] * rb;
    std::vector<uint8_t> out;
    for (int64_t r = 0; r < t.ne[1]; ++r)
        for (auto [c0, n] : ranges) {
            if (c0 < 0 || n < 0 || (long long) c0 + n > t.ne[0])
                throw std::runtime_error("take_cols: " + t.name + ": columns [" + std::to_string(c0) + ", " + std::to_string(c0) + " + " +
                                         std::to_string(n) + ") outside 0 .. " + std::to_string(t.ne[0]));
            if (c0 % ti.block || n % ti.block) throw std::runtime_error("take_cols: " + t.name + ": not whole blocks");
            const uint8_t* p = base + (size_t) r * rb + (size_t) (c0 / ti.block) * ti.bytes;
            out.insert(out.end(), p, p + (size_t) (n / ti.block) * ti.bytes);
        }
    return out;
}

uint8_t* upload(const void* p, size_t n) {
    uint8_t* d;
    CK(cudaMalloc(&d, n ? n : 1));
    if (n) CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
    return d;
}
float* upload_f(const std::vector<float>& v) { return (float*) upload(v.data(), v.size() * 4); }
void deq_k_row(int type, const uint8_t* row, int n, float* y);   // below
std::vector<float> f32_of(const GTensor& t) {
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2];
    std::vector<float> v(n);
    if (t.type == G_F32) {
        std::memcpy(v.data(), t.data, n * 4);
    } else if (t.type == G_F16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, t.data + 2 * i, 2);
            __half_raw r;
            r.x = h;
            v[i] = __half2float(__half(r));
        }
    } else if (t.type == G_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, t.data + 2 * i, 2);
            const uint32_t u = (uint32_t) h << 16;
            std::memcpy(&v[i], &u, 4);
        }
    } else if (t.type == G_Q4_K || t.type == G_Q5_K || t.type == G_Q6_K || t.type == G_IQ4_XS) {   // ggml-org's GGUF
        const int64_t nr = n / t.ne[0];
        for (int64_t r = 0; r < nr; ++r) deq_k_row((int) t.type, t.data + r * t.row_bytes(), (int) t.ne[0], v.data() + r * t.ne[0]);
    } else if (t.type == G_Q8_0) {
        for (int64_t b = 0; b < n / 32; ++b) {
            uint16_t h;
            std::memcpy(&h, t.data + 34 * b, 2);
            __half_raw r;
            r.x = h;
            const float d = __half2float(__half(r));
            for (int j = 0; j < 32; ++j) v[32 * b + j] = d * (float) (int8_t) t.data[34 * b + 2 + j];
        }
    } else {
        throw std::runtime_error("f32_of: " + t.name + " is type " + std::to_string(t.type));
    }
    return v;
}
// Q6_K superblocks of 210 bytes -> 224 (16-byte aligned loads, q4e_fast.cuh)
std::vector<uint8_t> pad_q6k(const std::vector<uint8_t>& b) {
    const size_t n = b.size() / 210;
    std::vector<uint8_t> o(n * Q6K_SB, 0);
    for (size_t i = 0; i < n; ++i) std::memcpy(o.data() + i * Q6K_SB, b.data() + i * 210, 210);
    return o;
}
// Q6_KX (12 Dec, q4e_fast.cuh): the experts' Q6_K without the pad. Rows of nsb superblocks: each superblock's first 208 bytes, then
// the row's nsb d (gate|up); q6x_down: experts of `rows` rows of one superblock, each expert's rows' 208 bytes then their d
std::vector<uint8_t> q6x_rows(const std::vector<uint8_t>& b, int nsb) {
    const size_t rb = (size_t) nsb * 210, n = b.size() / rb;
    std::vector<uint8_t> o(b.size());
    for (size_t r = 0; r < n; ++r)
        for (int s = 0; s < nsb; ++s) {
            const uint8_t* src = b.data() + r * rb + (size_t) s * 210;
            uint8_t* row = o.data() + r * rb;
            std::memcpy(row + (size_t) Q6X_SB * s, src, Q6X_SB);
            std::memcpy(row + (size_t) Q6X_SB * nsb + 2 * s, src + Q6X_SB, 2);
        }
    return o;
}
std::vector<uint8_t> q6x_down(const std::vector<uint8_t>& b, int rows) {
    const size_t eb = (size_t) rows * 210, ne = b.size() / eb;
    std::vector<uint8_t> o(b.size());
    for (size_t e = 0; e < ne; ++e)
        for (int r = 0; r < rows; ++r) {
            const uint8_t* src = b.data() + e * eb + (size_t) r * 210;
            uint8_t* ex = o.data() + e * eb;
            std::memcpy(ex + (size_t) Q6X_SB * r, src, Q6X_SB);
            std::memcpy(ex + (size_t) Q6X_SB * rows + 2 * r, src + Q6X_SB, 2);
        }
    return o;
}
// Q4E_OFF=q6x: the experts' Q6_K padded to 224 as before
inline bool q6x_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_OFF"); return !(e && ("," + std::string(e) + ",").find(",q6x,") != std::string::npos); }();
    return v;
}

float h2f_host(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}
void kq_scale_min(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) sc = q[j] & 63, m = q[j + 4] & 63;
    else sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
}
// one row of a K-quant (Q4_K, Q5_K, Q6_K as in the file) to floats
void deq_k_row(int type, const uint8_t* row, int n, float* y) {
    for (int sb = 0; sb < n / 256; ++sb, y += 256) {
        if (type == T_Q4_K || type == T_Q5_K) {
            const uint8_t* b = row + sb * (type == T_Q4_K ? 144 : 176);
            const float d = h2f_host(b), dm = h2f_host(b + 2);
            const uint8_t* qh = b + 16;
            const uint8_t* qs = b + (type == T_Q4_K ? 16 : 48);
            for (int j = 0; j < 4; ++j) {
                int sc0, m0, sc1, m1;
                kq_scale_min(2 * j, b + 4, sc0, m0);
                kq_scale_min(2 * j + 1, b + 4, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    int lo = qs[32 * j + l] & 0xF, hi = qs[32 * j + l] >> 4;
                    if (type == T_Q5_K) lo |= ((qh[l] >> (2 * j)) & 1) << 4, hi |= ((qh[l] >> (2 * j + 1)) & 1) << 4;
                    y[64 * j + l] = d * sc0 * lo - dm * m0;
                    y[64 * j + 32 + l] = d * sc1 * hi - dm * m1;
                }
            }
        } else if (type == T_IQ4_XS) {
            static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            const uint8_t* b = row + sb * 136;
            const float d = h2f_host(b);
            const uint32_t sh = (uint32_t) b[2] | ((uint32_t) b[3] << 8);
            const uint8_t* qs = b + 8;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3u) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[32 * ib + j] = dl * kv[qs[16 * ib + j] & 0xF];
                    y[32 * ib + j + 16] = dl * kv[qs[16 * ib + j] >> 4];
                }
            }
        } else if (type == T_Q6_K) {
            const uint8_t* b = row + sb * 210;
            const float d = h2f_host(b + 208);
            for (int n2 = 0; n2 < 2; ++n2) {
                const uint8_t* ql = b + 64 * n2;
                const uint8_t* qh = b + 128 + 32 * n2;
                const int8_t* sc = (const int8_t*) (b + 192 + 8 * n2);
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    y[128 * n2 + l] = d * sc[is] * (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    y[128 * n2 + 32 + l] = d * sc[is + 2] * (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    y[128 * n2 + 64 + l] = d * sc[is + 4] * (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    y[128 * n2 + 96 + l] = d * sc[is + 6] * (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                }
            }
        } else {
            throw std::runtime_error("q4e: deq_k_row: dense/head/router tensor type " + std::to_string(type) +
                                     " has no host decoder (supported dense types: F16, BF16, F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, "
                                     "IQ4_NL, Q5_0, Q5_1; the other IQ types are expert-only)");
        }
    }
}
// rows of a K-quant matrix (ncols a row) as Q8_0 rows: amax / 127 a block of 32, round to nearest (the drafter's layer only)
std::vector<uint8_t> k_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols) {
    if (ncols <= 0 || ncols % 256 != 0) throw std::runtime_error("q4e: k_to_q8: columns not a multiple of 256");
    const size_t rb = row_bytes(type, ncols);
    if (!rb || bytes.size() % rb) throw std::runtime_error("q4e: k_to_q8: bytes not whole rows");
    const size_t nr = bytes.size() / rb;
    std::vector<uint8_t> o(nr * (ncols / 32) * 34);
    std::vector<float> y(ncols);
    for (size_t r = 0; r < nr; ++r) {
        deq_k_row(type, bytes.data() + r * rb, ncols, y.data());
        for (int b = 0; b < ncols / 32; ++b) {
            float amax = 0.f;
            for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(y[32 * b + l]));
            const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            uint8_t* blk = o.data() + (r * (ncols / 32) + b) * 34;
            const __half hd = __float2half(dd);
            std::memcpy(blk, &hd, 2);
            for (int l = 0; l < 32; ++l) blk[2 + l] = (uint8_t) (int8_t) std::lround(y[32 * b + l] * id);
        }
    }
    return o;
}
bool g_dense_q8 = false;   // while the MTP layer loads: its K-quant dense matrices become Q8_0 (q4e's window kernels are Q8_0)

// dense matrices outside dense_as_q8's exclusions (PLE, indexer, experts, routers, embeddings, output) are converted to Q8_0 for
// the window kernels: BF16, F16, F32, the K-quants and IQ4_XS (e.g. ISTA's attn_q); g_dense_q8 also converts the MTP layer's
// K-quants. The excluded names keep their native types (router F32, PLE tables, indexer projections, output head)
std::vector<uint8_t> any_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols);
inline bool dense_as_q8(const std::string& n) {
    for (const char* x : {"ple_", "indexer", "_exps", "gate_inp", "token_embd"})
        if (n.find(x) != std::string::npos) return false;
    return n != "output.weight";
}
Mat mat(const GTensor& t, const std::vector<uint8_t>& bytes, int ncols) {
    if (ncols <= 0) throw std::runtime_error("q4e: mat: " + t.name + ": no columns");
    const GTypeInfo ti = gtype_info((uint32_t) t.type);
    if (!ti.block || !ti.bytes) throw std::runtime_error("q4e: mat: " + t.name + ": unknown type " + std::to_string(t.type));
    if (ncols % ti.block)
        throw std::runtime_error("q4e: mat: " + t.name + ": " + std::to_string(ncols) + " columns is not whole blocks of " + std::to_string(ti.block));
    const bool conv = (t.type == G_BF16 || t.type == G_F16 || t.type == G_F32 || t.type == G_Q4_K || t.type == G_Q5_K ||
                       t.type == G_Q6_K || t.type == G_IQ4_XS);
    // the router rows (gate_inp / gate_inp_shexp) stay F32 even while the MTP layer loads (g_dense_q8):
    // k_router / k_router_sh read them as float, and converting them to Q8_0 leaves router.d null.
    // The other excluded names keep their native types under g_dense_q8 too: the MTP layer's QSA indexer
    // projections must stay BF16 (idx_qk.d/q8), not become a Q8_0 mat whose .d is null
    const bool router = t.name.find("gate_inp") != std::string::npos;
    if (!bytes.empty() && dense_as_q8(t.name) && !router && conv && ncols % 32 == 0) {
        GTensor q = t;
        q.type = G_Q8_0;
        return mat(q, any_to_q8((int) t.type, bytes, ncols), ncols);
    }
    Mat m;
    m.type = (int) t.type;
    m.ncols = ncols;
    m.rb = row_bytes(m.type, ncols);
    if (!m.rb || bytes.size() % m.rb)
        throw std::runtime_error("q4e: mat: " + t.name + ": bytes " + std::to_string(bytes.size()) + " not whole rows of " + std::to_string(m.rb));
    m.nrows = (int) (bytes.size() / m.rb);
    if (m.nrows <= 0) throw std::runtime_error("q4e: mat: " + t.name + ": no rows");
    switch (m.type) {
        case T_F32: case T_F16: case T_BF16: case T_Q8_0: case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_IQ4_NL: break;
        default: throw std::runtime_error("q4e: mat: " + t.name + ": unsupported dense type " + std::to_string(m.type));
    }
    if (m.type == T_Q6_K) {
        const std::vector<uint8_t> pb = pad_q6k(bytes);
        m.rb = (size_t) (ncols / 256) * Q6K_SB;
        m.d = upload(pb.data(), pb.size());
        return m;
    }
    if (m.type == T_Q8_0) {   // values and scales apart (k_mv_q8)
        const size_t nb = bytes.size() / 34;
        std::vector<int8_t> q(nb * 32);
        std::vector<__half> d(nb);
        for (size_t b = 0; b < nb; ++b) {
            std::memcpy(&d[b], bytes.data() + 34 * b, 2);
            std::memcpy(&q[32 * b], bytes.data() + 34 * b + 2, 32);
        }
        m.q8 = (int8_t*) upload(q.data(), q.size());
        m.q8d = (__half*) upload(d.data(), d.size() * 2);
        return m;
    }
    m.d = upload(bytes.data(), bytes.size());
    return m;
}
Mat mat_all(const GTensor& t) { return mat(t, take_rows(t, {{0, (int) t.ne[1]}}), (int) t.ne[0]); }

// host dequantization of one IQ4_NL row (token embeddings, PLE rows)
void iq4nl_row(const uint8_t* row, int n, float* y) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 18 * b;
        uint16_t hb;
        std::memcpy(&hb, p, 2);
        __half_raw r;
        r.x = hb;
        const float d = __half2float(__half(r));
        for (int l = 0; l < 16; ++l) {
            y[32 * b + l] = d * kv[p[2 + l] & 0xF];
            y[32 * b + l + 16] = d * kv[p[2 + l] >> 4];
        }
    }
}

// ------------------------------------------------------------------ ggml-org's GGUF (Dec 8, 2026)
// table rows in Q5_0 (ggml-org's PLE) and Q4_K (ggml-org's token_embd), besides IQ4_NL (Unsloth)
void q5_0_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 22 * b;
        const float d = h2f_host(p);
        uint32_t qh;
        std::memcpy(&qh, p + 2, 4);
        const uint8_t* qs = p + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = ((qs[j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16;
            const int x1 = ((qs[j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16;
            y[32 * b + j] = d * x0;
            y[32 * b + j + 16] = d * x1;
        }
    }
}
// Unsloth's UD-Q5_K_XL: the PLE table in Q5_1 (x * d + m, as ggml's dequantize_row_q5_1), the token table in Q6_K
void q5_1_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* p = row + 24 * b;
        const float d = h2f_host(p), m = h2f_host(p + 2);
        uint32_t qh;
        std::memcpy(&qh, p + 4, 4);
        const uint8_t* qs = p + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10);
            const int x1 = (qs[j] >> 4) | ((qh >> (j + 12)) & 0x10);
            y[32 * b + j] = x0 * d + m;
            y[32 * b + j + 16] = x1 * d + m;
        }
    }
}
void q8_0_row(const uint8_t* row, int n, float* y) {
    for (int b = 0; b < n / 32; ++b) {
        const float d = h2f_host(row + 34 * b);
        for (int l = 0; l < 32; ++l) y[32 * b + l] = d * (float) (int8_t) row[34 * b + 2 + l];
    }
}
void table_row(int type, const uint8_t* row, int n, float* y) {
    if (type == T_IQ4_NL) iq4nl_row(row, n, y);
    else if (type == (int) G_Q5_0) q5_0_row(row, n, y);
    else if (type == (int) G_Q5_1) q5_1_row(row, n, y);
    else if (type == T_Q8_0) q8_0_row(row, n, y);
    else if (type == T_BF16 || type == T_F16) {
        for (int i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, row + 2 * i, 2);
            if (type == T_F16) {
                __half_raw r;
                r.x = h;
                y[i] = __half2float(__half(r));
            } else {
                const uint32_t u = (uint32_t) h << 16;
                std::memcpy(&y[i], &u, 4);
            }
        }
    } else if (type == T_F32) {
        std::memcpy(y, row, (size_t) n * 4);
    } else deq_k_row(type, row, n, y);
}
// one row of any type in the file (BF16, F16, F32, Q8_0, K-quants, IQ4_XS, IQ4_NL, Q5_0, Q5_1) as floats; the other IQ
// types (IQ3_XXS, IQ2_*, IQ1_M, and IQ3_S outside its expert path) are rejected here with a clear error, not misdecoded
void row_f32(int st, const uint8_t* row, int ncols, float* f) {
    table_row(st, row, ncols, f);
}
// rows of any type -> Q8_0: K-quants with k_to_q8, BF16/F16/F32 the same way (amax / 127 per block of 32)
std::vector<uint8_t> any_to_q8(int type, const std::vector<uint8_t>& bytes, int ncols) {
    if (ncols <= 0 || ncols % 32 != 0) throw std::runtime_error("q4e: any_to_q8: columns not a multiple of 32");
    if (type == T_Q8_0) return bytes;
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) return k_to_q8(type, bytes, ncols);
    const GTypeInfo ti = gtype_info((uint32_t) type);
    if (!ti.block || !ti.bytes) throw std::runtime_error("q4e: any_to_q8: unknown type " + std::to_string(type));
    if (ncols % ti.block) throw std::runtime_error("q4e: any_to_q8: columns not whole blocks of " + std::to_string(ti.block));
    const size_t rb = row_bytes(type, ncols);
    if (!rb || bytes.size() % rb) throw std::runtime_error("q4e: any_to_q8: bytes not whole rows");
    const size_t nr = bytes.size() / rb;
    std::vector<uint8_t> o(nr * (ncols / 32) * 34);
    std::vector<float> y(ncols);
    for (size_t r = 0; r < nr; ++r) {
        row_f32(type, bytes.data() + r * rb, ncols, y.data());
        for (int b = 0; b < ncols / 32; ++b) {
            float amax = 0.f;
            for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(y[32 * b + l]));
            const float dd = amax / 127.f, id = dd ? 1.f / dd : 0.f;
            uint8_t* blk = o.data() + (r * (ncols / 32) + b) * 34;
            const __half hd = __float2half(dd);
            std::memcpy(blk, &hd, 2);
            for (int l = 0; l < 32; ++l) blk[2 + l] = (uint8_t) (int8_t) std::lround(y[32 * b + l] * id);
        }
    }
    return o;
}
// rows of any type -> F32 (router rows)
std::vector<uint8_t> any_to_f32(int type, const std::vector<uint8_t>& bytes, int ncols) {
    if (type == T_F32) return bytes;
    if (ncols <= 0) throw std::runtime_error("q4e: any_to_f32: no columns");
    const GTypeInfo ti = gtype_info((uint32_t) type);
    if (!ti.block || !ti.bytes) throw std::runtime_error("q4e: any_to_f32: unknown type " + std::to_string(type));
    if (ncols % ti.block) throw std::runtime_error("q4e: any_to_f32: columns not whole blocks of " + std::to_string(ti.block));
    const size_t rb = row_bytes(type, ncols);
    if (!rb || bytes.size() % rb) throw std::runtime_error("q4e: any_to_f32: bytes not whole rows");
    const size_t nr = bytes.size() / rb;
    if (nr > (size_t) -1 / ((size_t) ncols * 4)) throw std::runtime_error("q4e: any_to_f32: size overflow");
    std::vector<uint8_t> o(nr * (size_t) ncols * 4);
    for (size_t r = 0; r < nr; ++r) row_f32(type, bytes.data() + r * rb, ncols, (float*) (o.data() + r * (size_t) ncols * 4));
    return o;
}
// the output head and the drafter's head: K-quants go to k_bk as they are; every other type becomes Q8_0
Mat mat_head(const GTensor& t, const std::vector<uint8_t>& bytes, int ncols) {
    if (t.type == T_Q4_K || t.type == G_Q5_K || t.type == G_Q6_K) return mat(t, bytes, ncols);
    if (ncols <= 0 || ncols % 32 != 0) throw std::runtime_error("q4e: mat_head: " + t.name + ": columns not a multiple of 32");
    GTensor q = t;
    q.type = G_Q8_0;
    return mat(q, any_to_q8((int) t.type, bytes, ncols), ncols);
}
#ifdef Q4E_TITAN
// ------------------------------------------------------------------ Titan Xp: sm_61, 12 GB cards (Dec 8-9, 2026; ARCH=sm_61)
// draft windows of at most Q4E_SNAP_T tokens (GDN snapshots are written only there); with prompt lookup
// (Q4E_LOOKUP, drafts up to 15) back to TMAX
inline int titan_graph_t() {   // Q4E_GRAPH_T: graphs for windows up to this size
    static const int v = [] {
        const char* e = std::getenv("Q4E_GRAPH_T");
        return e ? std::max(1, std::min(TS, std::atoi(e))) : TS;
    }();
    return v;
}
inline int titan_moe_shape() {   // Q4E_PF32_MOE: the f32 expert tile shape
    static const int v = [] { const char* e = std::getenv("Q4E_PF32_MOE"); return e ? std::max(0, std::min(3, std::atoi(e))) : 0; }();
    return v;
}
inline bool titan_pf32() {   // Q4E_PF32: the prompt-path product in f32 (on by default; 0: the f16 one)
    static const bool v = [] { const char* e = std::getenv("Q4E_PF32"); return !(e && std::string(e) == "0"); }();
    return v;
}
inline int titan_snap_t() {
    static const int v = [] {
        const char* e = std::getenv("Q4E_SNAP_T");
        if (!e || std::getenv("Q4E_LOOKUP")) return TMAX;
        return std::max(2, std::min(TMAX, std::atoi(e)));
    }();
    return v;
}
// Q6_K -> Q5_K (rows of ncols values)
// Q5_K as llama.cpp's quantize_row_q5_K_ref (ggml-quants.c, MIT): each block of 32 gets its scale and minimum from
// make_qkx2_quants (a search over 16 scales, error weighted by av_x + |x|), then 6-bit scales and minimums
static inline int q5k_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}
static float q5k_make_qkx2(int n, int nmax, const float* x, const float* weights, uint8_t* L, float* the_min, uint8_t* Laux,
                           float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0], sum_w = weights[0], sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        const float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0) min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min), scale = 1 / iscale, best_error = 0;
    for (int i = 0; i < n; ++i) {
        const int l = q5k_nearest_int(iscale * (x[i] - min));
        L[i] = (uint8_t) std::max(0, std::min(nmax, l));
        const float diff = scale * L[i] + min - x[i];
        best_error += weights[i] * diff * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = q5k_nearest_int(iscale * (x[i] - min));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = (uint8_t) l;
            const float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        const float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D, this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                const float diff = this_scale * Laux[i] + this_min - x[i];
                cur_error += weights[i] * diff * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i) L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}
void q5k_quant_row(const float* x, int n, uint8_t* out) {
    for (int sb = 0; sb < n / 256; ++sb, x += 256, out += 176) {
        uint8_t L[256], Laux[32];
        float mins[8], scales[8], weights[32], max_scale = 0, max_min = 0;
        for (int j = 0; j < 8; ++j) {
            float sum_x2 = 0;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            const float av_x = std::sqrt(sum_x2 / 32);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = q5k_make_qkx2(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15);
            max_scale = std::max(max_scale, scales[j]);
            max_min = std::max(max_min, mins[j]);
        }
        std::memset(out, 0, 176);
        uint8_t* s = out + 4;
        const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f, inv_min = max_min > 0 ? 63.f / max_min : 0.f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t ls = (uint8_t) std::min(63, q5k_nearest_int(inv_scale * scales[j]));
            const uint8_t lm = (uint8_t) std::min(63, q5k_nearest_int(inv_min * mins[j]));
            if (j < 4) {
                s[j] = ls;
                s[j + 4] = lm;
            } else {
                s[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                s[j - 4] |= (ls >> 4) << 6;
                s[j] |= (lm >> 4) << 6;
            }
        }
        const __half hd = __float2half(max_scale / 63.f), hm = __float2half(max_min / 63.f);
        std::memcpy(out, &hd, 2);
        std::memcpy(out + 2, &hm, 2);
        const float d0 = __half2float(hd), dm0 = __half2float(hm);
        for (int j = 0; j < 8; ++j) {
            int sc, m;
            kq_scale_min(j, s, sc, m);
            const float d = d0 * sc;
            if (!d) continue;
            const float dm = dm0 * m;
            for (int ii = 0; ii < 32; ++ii) L[32 * j + ii] = (uint8_t) std::max(0, std::min(31, q5k_nearest_int((x[32 * j + ii] + dm) / d)));
        }
        uint8_t *qh = out + 16, *ql = out + 48;
        uint8_t m1 = 1, m2 = 2;
        for (int nn = 0; nn < 256; nn += 64) {
            for (int j = 0; j < 32; ++j) {
                int l1 = L[nn + j], l2 = L[nn + j + 32];
                if (l1 > 15) l1 -= 16, qh[j] |= m1;
                if (l2 > 15) l2 -= 16, qh[j] |= m2;
                ql[j] = (uint8_t) (l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
            ql += 32;
        }
    }
}
std::vector<uint8_t> q6k_to_q5k(const std::vector<uint8_t>& src, int ncols, float* err) {
    const size_t nr = src.size() / row_bytes(T_Q6_K, ncols), sb = row_bytes(T_Q6_K, ncols), rb = row_bytes(T_Q5_K, ncols);
    std::vector<uint8_t> out(nr * rb);
    std::vector<float> es(8, 0.f), ms(8, 0.f);
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&, t] {
            std::vector<float> f(ncols), g(ncols);
            for (size_t r = t; r < nr; r += 8) {
                deq_k_row(T_Q6_K, src.data() + r * sb, ncols, f.data());
                q5k_quant_row(f.data(), ncols, out.data() + r * rb);
                if (err) {
                    deq_k_row(T_Q5_K, out.data() + r * rb, ncols, g.data());
                    for (int i = 0; i < ncols; ++i) es[t] = std::max(es[t], std::fabs(g[i] - f[i])), ms[t] = std::max(ms[t], std::fabs(f[i]));
                }
            }
        });
    for (auto& x : th) x.join();
    if (err) *err = *std::max_element(es.begin(), es.end()) / std::max(*std::max_element(ms.begin(), ms.end()), 1e-20f);
    return out;
}
#endif  // Q4E_TITAN
// the largest window size with a fold graph (Q4E_GRAPH_T limits the per-T graphs on Titan; the general graph handles bigger T)
inline int mtp_graph_max() {
#ifdef Q4E_TITAN
    return std::min(TS, titan_graph_t());
#else
    return TS;
#endif
}
// rows of GDN snapshots one draft window may keep (Titan: Q4E_SNAP_T - 1; other builds: TMAX - 1)
inline int snap_rows_max() {
#ifdef Q4E_TITAN
    return titan_snap_t() - 1;
#else
    return TMAX - 1;
#endif
}

// ------------------------------------------------------------------ the model on one card
struct Layer {
    bool attn = false;
    float *hca_norm = nullptr, *hcf_norm = nullptr;
    Mat hca_di, hca_up, hcf_di, hcf_up;
    // GDN (qkvzba: the q | k | v | z rows and then the beta | alpha rows, one matrix)
    Mat qkvz, ba, ssm_out, qkvzba;
    float *conv_w = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float *conv_st = nullptr, *S = nullptr;
    float *snapS = nullptr, *snapC = nullptr, *snapP = nullptr;   // the recurrent states after each token of a draft window but its last
    // attention (wqkv: [q | gate] of the 8 heads, k, v in one matrix)
    Mat wq, wk, wv, wo, wqkv;
    float *q_norm = nullptr, *k_norm = nullptr;
    __half *Kc = nullptr, *Vc = nullptr;   // Engine::alloc_kv: every position, or a cache of blocks (kt: host memory, the slots)
    KvTier kt;
    // QSA's indexer: q 512 and k 128 rows (BF16 as F32), its norms; the raw keys a position (mapped host memory) and the pooled keys
    // a block
    Mat idx_q, idx_k;
    Mat idx_qk;   // I1 (7 Dec): BF16 weights kept as one matrix, q's 512 rows then k's 128 (idx_q and idx_k are views of it; F32 if not BF16)
    float *idx_qn = nullptr, *idx_kn = nullptr;
    __half *Kraw = nullptr, *Kpool = nullptr;
    // PLE
    bool ple = false;
    Mat ple_key, ple_value, ple_key_f, ple_value_f;   // _f: F32 copies, only of weights that are not BF16 (I1)
    float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv = nullptr, *ple_hist = nullptr;
    // MoE
    Mat router, sh_gate_inp, sh_gate, sh_up, sh_down, sh_gu;   // sh_gu: gate rows then up rows (the window's one matmul)
    uint16_t* router_bf = nullptr;   // Q4E_ON=rbf: the router's rows as BF16, when every F32 of them is one (else nullptr)
    uint8_t *gate_e = nullptr, *up_e = nullptr, *down_e = nullptr;
    size_t gu_rb = 0, gu_eb = 0, d_rb = 0, d_eb = 0;
    int gu_type = -1, d_type = -1;
};

struct Card {
    int dev = 0, c = 0;
    cudaStream_t st{};
    cudaStream_t st2{};             // the window graphs' second branch (the shared expert's gate|up beside the routed experts)
    cudaEvent_t evf{}, evj{};
    cudaEvent_t evf2{}, evj2{};     // the L2 prefetches on the second stream (Engine::l2_side)
    cudaEvent_t evf3{}, evj3{};     // QSA's indexer on the second stream, beside the attention's projections
    cudaStream_t st3{};             // two tiers: k_kv_claim beside the attention's projections (6 Dec)
    cudaEvent_t evf4{}, evj4{};
    cudaEvent_t evj5{};             // Q4E_ON=idxpar: the indexer's keys on the third stream, beside its q on the second
    int* kv_idn = nullptr;         // two tiers: KvTier::idn, the card's layers' one
    std::vector<Layer> L;
    float *head_norm = nullptr;
    Mat head_down, head_up, out;
    // activations
    float *res, *xn, *li, *lo, *gate, *mixed, *part, *full, *emb, *ple_emb, *rs, *sqp;
    float *qkvz_y, *ba_y, *conv_y, *gdn_o;
    float *qf, *kv, *att, *att_sc;
    float *rlog, *wsel, *moe_h, *sh_a, *sh_b, *sh_h, *sh_y, *sh_g;
    int* sel;
    float *ple_k, *ple_kn, *ple_qn, *ple_v, *ple_g, *ple_gn;
    float* logits;
    // the token's inputs and the exchange
    int* d_pos = nullptr;          // this token's position
    int* rtab = nullptr;           // slot 0's rotary table with an image (q4e_win.cuh RotTab; --vision: MAXPOS x 3 ints)
    unsigned* cnt = nullptr;       // this card's exchange count
    float* am = nullptr;           // its half's argmax: value, index (as float bits)
    float* x_slot = nullptr;       // where its partials go (host: mapped; p2p: in the other card)
    volatile unsigned* x_flag = nullptr;
    float* r_slot = nullptr;       // where the other card's land, as this card reads them
    volatile unsigned* r_flag = nullptr;
    unsigned long long *x_slot8 = nullptr, *r_slot8 = nullptr;   // the 8-byte words' slots (mapped host memory)
    long long* xt = nullptr;        // Q4E_XT=1: k_w_xchg8's cycle stamps a exchange (put, the wait, the kernel)
    cudaGraphExec_t gexec = nullptr;
    // the window (up to TMAX tokens): d_T its size; buffers [t][...]
    int* d_T = nullptr;
    unsigned* d_rcnt = nullptr;     // k_router's count of finished blocks
    float* ck = nullptr;            // a copy of the recurrent states (Engine::save_ckpt)
    uint8_t* ring_ck = nullptr;     // a copy of the MTP draft layer's ring (K, V, raw keys, pooled keys; Engine::save_ckpt)
    float* tail_h = nullptr;        // the last target residual row a slot has (Engine::tail_pos), and its checkpoint's (tail_ck)
    float* tail_ck = nullptr;       // (two card copies of the same row)
    unsigned* d_gcnt = nullptr;     // k_w_getc's
    int* d_snap = nullptr;          // 1: the window keeps snapshots of the recurrent states (a draft window)
    int* h_snap = nullptr;
    SnapCopy* d_ctab = nullptr;     // k_commit's table: every GDN layer's S and conv state, PLE's history
    int n_ctab = 0;
    cudaGraphExec_t wexec = nullptr, wexec_t[TS + 1] = {};   // T <= TMAX; exactly T (1..TS)
    cudaGraphExec_t wexecL = nullptr, wexecL_t[TS + 1] = {};   // the same with QSA's selection (windows that reach QSA_LONG)
    // conversation slots (Q4E_SLOTS > 1, the windows of several conversations): a slot's state a layer (nullptr where the layer
    // has none); slot 0 is the Layer fields, the others their own (K/V for Q4E_SLOT_CTX positions). A multi window has rows of
    // slot after slot, its layout in d_mt (the MTP layer's, positions one on: d_mtm); its kernels find each row's slot's state in
    // d_sp. mtex / mtmex: the graphs of multi windows of T rows (any layout), the window's and the MTP layer's (the fold, a chain step)
    int nsl = 1;                      // slots
    SPtr* d_sp = nullptr;             // [(NL + 1) x nsl]: each layer's slots' states, the MTP layer's last
    std::vector<SPtr> h_sp;           // d_sp's host copy
    std::vector<int*> srt;            // slot s >= 1's rotary table (--vision: its positions x 3 ints; slot 0's is rtab)
    MTab *d_mt = nullptr, *d_mtm = nullptr, *h_mt = nullptr, *h_mtm = nullptr;
    cudaGraphExec_t mtex[TS + 1] = {}, mtmex[TS + 1] = {};
    struct Slot {
        std::vector<__half*> Kc, Vc, Kraw, Kpool;
        std::vector<float*> S, conv, ple;
        __half *mKc = nullptr, *mVc = nullptr, *mKraw = nullptr, *mKpool = nullptr;   // the MTP layer's
        int ctx = 0;                    // its positions
        SnapCopy* ctab = nullptr;       // k_commit's table for its states (the snapshots' rows from its base in the window)
        int nctab = 0;
    };
    std::vector<Slot> slots;
    int *d_one = nullptr, *d_zero = nullptr;
    // the drafter: the GGUF's MTP layer (blk.40) on both cards as a layer, its input projection and head; the draft vocabulary's half
    Layer mtp;
    Mat eh, hh_down, hh_up, dout;   // eh: [e_norm ; h_norm_s] (4096) -> 2048 a stream; dout: the draft vocabulary's output rows (Q6_K)
    float *enorm = nullptr, *hnorm = nullptr, *hh_norm = nullptr;
    std::vector<int> dids;          // the draft vocabulary ids this card's dout rows stand for
    int nd = 0;
    float *m_e, *m_h, *m_x, *m_out, *m_logits, *m_am;   // [t][N] embeddings, [t][D] h rows, [s][t][2N] the projection's input, [t][D] its residual out
    cudaGraphExec_t mexec = nullptr, mexec_t[TS + 1] = {};
    cudaGraphExec_t mexecL = nullptr, mexecL_t[TS + 1] = {};
    float* h_me = nullptr;
    float* h_mam = nullptr;
    // the fold (the MTP layer right after a verify window, on the card): the argmax rows' exchange slots (this card's, the other's:
    // XR x TMAX x 2 words), its count, each row's token, the token table through the mapping, the MTP layer's position
    unsigned long long *f_own = nullptr, *f_peer = nullptr;
    unsigned* f_cnt = nullptr;
    int* f_tok = nullptr;
    int* h_ftok = nullptr;
    const uint8_t* d_tokt = nullptr;
    int* h_pos1 = nullptr;
    int* h_zero = nullptr;
    int* d_iota = nullptr;   // 0, 1, .. HC TMAX: a kernel's token count where it differs from d_T (eh_proj over T x HC rows)
    int *j_exp = nullptr, *j_n = nullptr, *j_p = nullptr, *j_num = nullptr;   // k_moe_jobs' jobs (the big windows' gate|up)
    float* w_sx = nullptr;   // the window tokens' 32-value sums of mixed (k_w_sx, for k_w_moe_gue)
    float *w_emb, *w_ple, *w_res, *w_sqp, *w_xn, *w_li, *w_lip, *w_rs, *w_mixed, *w_part, *w_full;
    float* w_injp = nullptr;   // the inject of the mixer before (k_hcA<CB> -> k_hcB<CB>)
    float* w_lo = nullptr;     // silu(li), made by k_hcA's last block for k_hcB
    float* w_apart = nullptr;  // k_w_attn3's blocks' parts [t][block][head][m, l, 256]
    SelBuf selb;               // QSA's selection over many blocks (k_sel_*)
    float *w_iqk = nullptr, *w_ik = nullptr, *w_iq = nullptr, *w_isc = nullptr;   // QSA: the indexer's q, k a token, q roped, the blocks' scores
    float* w_iqkk = nullptr;   // I1: the indexer's q | k a token [t][640] from one projection
    int *w_pl = nullptr, *w_pln = nullptr;                       // QSA: a token's positions, their count (0: dense)
    int* w_rl = nullptr;                                         // Q4E_ON=kvrows: the lists' rows as k_kv_fill resolved them
    unsigned* d_hcnt = nullptr;
    float *w_qkvz, *w_cy, *w_go, *w_qkv, *w_att, *w_sc;
    float *w_rlog, *w_wsel, *w_h, *w_shgu, *w_shh;
    int* w_sel;
    int* w_seldump = nullptr;   // Q4E_SELDUMP: every layer's picks of the last window (NL x TMAX x TOPK)
    float *w_pk, *w_pkn, *w_pqn, *w_pv, *w_pg, *w_pgn;
    float *w_logits, *w_am;
    float *h_wemb = nullptr, *h_wple = nullptr, *h_wam = nullptr;
    int* h_wT = nullptr;
    // page-locked host staging
    float *h_emb = nullptr, *h_pe = nullptr, *h_am = nullptr;
    int* h_pos = nullptr;
};

template <class F>
void dispatch(int type, F&& f) {
    switch (type) {
        case T_F32: f(std::integral_constant<int, T_F32>{}); break;
        case T_F16: f(std::integral_constant<int, T_F16>{}); break;
        case T_BF16: f(std::integral_constant<int, T_BF16>{}); break;
        case T_Q8_0: f(std::integral_constant<int, T_Q8_0>{}); break;
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_IQ4_NL: f(std::integral_constant<int, T_IQ4_NL>{}); break;
        default: throw std::runtime_error("q4e: no kernel for type " + std::to_string(type));
    }
}
// the gate/up experts' types: the K-quants, and IQ3_S / IQ4_XS (Unsloth's UD-Q3_K_XL, 12 Dec 2026)
template <class F>
void dispatch_exp(int type, F&& f) {
    switch (type) {
        case T_Q4_K: f(std::integral_constant<int, T_Q4_K>{}); break;
        case T_Q5_K: f(std::integral_constant<int, T_Q5_K>{}); break;
        case T_Q6_K: f(std::integral_constant<int, T_Q6_K>{}); break;
        case T_Q6_KX: f(std::integral_constant<int, T_Q6_KX>{}); break;
        case T_IQ3_S: f(std::integral_constant<int, T_IQ3_S>{}); break;
        case T_IQ4_XS: f(std::integral_constant<int, T_IQ4_XS>{}); break;
        case T_IQ3_XXS: f(std::integral_constant<int, T_IQ3_XXS>{}); break;   // ISTA GSQ-RCO's experts (15 Dec 2026)
        case T_IQ2_XXS: f(std::integral_constant<int, T_IQ2_XXS>{}); break;
        case T_IQ2_XS: f(std::integral_constant<int, T_IQ2_XS>{}); break;
        case T_IQ2_S: f(std::integral_constant<int, T_IQ2_S>{}); break;
        case T_IQ1_M: f(std::integral_constant<int, T_IQ1_M>{}); break;
        default: throw std::runtime_error("q4e: no expert kernel for type " + std::to_string(type));
    }
}
// the down experts' types: the expert types above, and any other type dispatch() has a kernel for (15 Dec: restore the fallback)
template <class F>
void dispatch_dn(int type, F&& f) {
    switch (type) {
        case T_Q6_KX: case T_IQ3_S: case T_IQ4_XS: case T_IQ3_XXS: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ1_M:
            dispatch_exp(type, f); break;
        default: dispatch(type, f); break;
    }
}
// rows a warp so that a matrix takes about 160 blocks of 8 warps (the vector is staged once a block)
int rows_per_warp(int nrows) { return std::max(1, nrows / (8 * 160)); }
int blocks_for(int nrows, int rpw) { return (nrows + 8 * rpw - 1) / (8 * rpw); }

void mv(const Card& k, const Mat& m, const float* x, float* y, float scale = 1.f, bool acc = false) {
    const int rpw = rows_per_warp(m.nrows), nb = blocks_for(m.nrows, rpw);
    if (m.q8 && m.ncols % 128 == 0) {
        k_mv_q8s<<<nb, 256, m.ncols * 4, k.st>>>(m.q8, m.q8d, m.ncols, x, y, m.nrows, rpw, scale, acc ? 1 : 0);
        return;
    }
    if (m.q8) {
        k_mv_q8<<<(m.nrows + 7) / 8, 256, 0, k.st>>>(m.q8, m.q8d, m.ncols, x, y, m.nrows, scale, acc ? 1 : 0);
        return;
    }
    if (m.type == T_F32 && scale == 1.f && !acc && m.ncols % 4 == 0) {
        k_mv_f32s<<<nb, 256, m.ncols * 4, k.st>>>((const float*) m.d, m.ncols, x, y, m.nrows, rpw);
        return;
    }
    if ((m.type == T_Q4_K || m.type == T_Q5_K || m.type == T_Q6_K) && m.ncols % 256 == 0) {
        dispatch(m.type, [&](auto ty) {
            constexpr int TY = decltype(ty)::value;
            if constexpr (TY == T_Q4_K || TY == T_Q5_K || TY == T_Q6_K)
                k_mv_k2<TY><<<nb, 256, (m.ncols + m.ncols / 64) * 4, k.st>>>(m.d, m.rb, m.ncols, x, y, m.nrows, rpw, scale, acc ? 1 : 0);
        });
        return;
    }
    if (m.type == T_Q6_K) throw std::runtime_error("q4e: a Q6_K matrix needs whole superblocks a row");
    dispatch(m.type, [&](auto ty) {
        k_mv<decltype(ty)::value><<<(m.nrows + 7) / 8, 256, 0, k.st>>>(m.d, m.rb, m.ncols, x, y, m.nrows, scale, acc ? 1 : 0);
    });
}

// a failed allocation says who asked, how much, and what the card had left (13 Dec, issue #56: "out of memory at
// cudaMalloc(&p, n * 4)" did not say which of 45 allocations it was)
void dev_malloc(void** p, size_t bytes, const char* who) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e == cudaSuccess) return;
    cudaGetLastError();
    int dev = -1;
    size_t f = 0, t = 0;
    cudaGetDevice(&dev);
    cudaMemGetInfo(&f, &t);
    char b[256];
    std::snprintf(b, sizeof b, "cuda: %s: %.1f MB for %s on card %d, %.1f MB free", cudaGetErrorString(e), bytes / 1e6, who, dev, f / 1e6);
    throw std::runtime_error(b);
}
float* dalloc(size_t n, const char* who = __builtin_FUNCTION()) {
    float* p;
    dev_malloc((void**) &p, n * 4, who);
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
__half* halloc(size_t n, const char* who = __builtin_FUNCTION()) {
    __half* p;
    dev_malloc((void**) &p, n * 2, who);
    CK(cudaMemset(p, 0, n * 2));
    return p;
}
// Q4E_MEMLOG=1 (13 Dec): the cards' free memory at a few points of a request, on stderr
inline bool memlog_on() {
    static const bool v = [] { const char* e = std::getenv("Q4E_MEMLOG"); return e && std::string(e) == "1"; }();
    return v;
}
inline void memlog(const char* what) {
    if (!memlog_on()) return;
    int cur = 0;
    cudaGetDevice(&cur);
    std::string s;
    for (int d = 0; d < 2; ++d) {
        size_t f = 0, t = 0;
        if (cudaSetDevice(d) != cudaSuccess || cudaMemGetInfo(&f, &t) != cudaSuccess) continue;
        char b[48];
        std::snprintf(b, sizeof b, "%s card %d %.1f MB", s.empty() ? "" : ",", d, f / 1e6);
        s += b;
    }
    cudaSetDevice(cur);
    std::fprintf(stderr, "q4e: memory free (%s):%s\n", what, s.c_str());
}
// Q4E_NUMA=1 (7 Dec, N1; off by default): a card's own page-locked host memory (the K/V's host tier, QSA's raw keys, the parked
// conversations) on the NUMA node the card hangs off (its PCI device's numa_node), as most two-socket P100 boards have one card a
// socket: the card's reads and writes there do not cross the sockets' link, and a node does not fill while the other stays free.
// Pages asked for that node (MPOL_PREFERRED: elsewhere when it is full), then pinned. -1: no node known (one socket, or off)
inline int card_node() {
    static const bool on = [] { const char* e = std::getenv("Q4E_NUMA"); return e && std::string(e) == "1"; }();
    if (!on) return -1;
    int dev = 0;
    char bus[32] = {};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) return -1;
    for (char& ch : bus) ch = (char) std::tolower((unsigned char) ch);
    std::ifstream f(std::string("/sys/bus/pci/devices/") + bus + "/numa_node");
    int node = -1;
    return f >> node ? node : -1;
}
// page-locked host memory (cudaHostAlloc's flags: Portable, Mapped) of the current card, on its node with Q4E_NUMA=1
void* host_alloc(size_t bytes, unsigned flags) {
    void* h = nullptr;
    const int node = card_node();
    if (node < 0 || node >= 256) {
        CK(cudaHostAlloc(&h, bytes, flags));
        return h;
    }
    h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (h == MAP_FAILED) throw std::runtime_error("q4e: no host memory for " + std::to_string(bytes) + " bytes");
    unsigned long mask[4] = {};
    mask[node / 64] |= 1ul << (node % 64);
    syscall(SYS_mbind, h, bytes, 1 /* MPOL_PREFERRED */, mask, 256ul, 0u);
    CK(cudaHostRegister(h, bytes, cudaHostRegisterPortable | ((flags & cudaHostAllocMapped) ? cudaHostRegisterMapped : 0u)));
    return h;
}
// f16 in mapped page-locked host memory, the device's pointer (QSA's raw keys: written a position, read back at most 3 a block)
__half* hmapped(size_t n) {
    void* h = host_alloc(n * 2, cudaHostAllocMapped | cudaHostAllocPortable);
    std::memset(h, 0, n * 2);
    void* d;
    CK(cudaHostGetDevicePointer(&d, h, 0));
    return (__half*) d;
}

std::string blk(int il, const char* name) { return "blk." + std::to_string(il) + "." + name; }

// one layer's weights for card k (il = NL: the MTP layer, blk.40)
void load_layer(Card& k, const GgufMin& g, Layer& L, int il, const std::vector<int>& vh, const std::vector<int>& kh) {
    const int c = k.c;
    L.attn = (il + 1) % 4 == 0 || il == NL;   // the MTP layer (blk.40) is attention
    want_shape(g.t(blk(il, "hc_attn_norm.weight")), "hc_attn_norm", D, 1);
    want_shape(g.t(blk(il, "hc_ffn_norm.weight")), "hc_ffn_norm", D, 1);
    L.hca_norm = upload_f(f32_of(g.t(blk(il, "hc_attn_norm.weight"))));
    L.hcf_norm = upload_f(f32_of(g.t(blk(il, "hc_ffn_norm.weight"))));
    // ISTA's GGUF: hc_*_down [8192, 256] and hc_*_inject [8192, 4] separate (the combined tensor as before otherwise)
    auto hc_di = [&](const char* stem) {
        const std::string comb = blk(il, (std::string(stem) + "_down_inject.weight").c_str());
        if (g.find(comb)) {
            want_shape(g.t(comb), "hc down+inject", D, LR + HC);
            return mat_all(g.t(comb));
        }
        const GTensor& dn = g.t(blk(il, (std::string(stem) + "_down.weight").c_str()));
        const GTensor& inj = g.t(blk(il, (std::string(stem) + "_inject.weight").c_str()));
        want_shape(dn, "hc down", D, LR);
        want_shape(inj, "hc inject", D, HC);
        const int ncols = (int) dn.ne[0];
        if ((int) inj.ne[0] != ncols) throw std::runtime_error("q4e: hc down/inject widths differ");
        std::vector<uint8_t> db = take_rows(dn, {{0, (int) dn.ne[1]}}), ib = take_rows(inj, {{0, (int) inj.ne[1]}});
        if (dn.type != G_Q8_0) db = any_to_q8((int) dn.type, db, ncols);
        if (inj.type != G_Q8_0) ib = any_to_q8((int) inj.type, ib, ncols);
        db.insert(db.end(), ib.begin(), ib.end());
        GTensor synth = dn;
        synth.name = std::string(stem) + "_down_inject.weight";
        synth.type = G_Q8_0;
        synth.ne[1] = dn.ne[1] + inj.ne[1];
        return mat(synth, db, ncols);
    };
    L.hca_di = hc_di("hc_attn");
    want_shape(g.t(blk(il, "hc_attn_up.weight")), "hc_attn_up", LR, D);
    L.hca_up = mat_all(g.t(blk(il, "hc_attn_up.weight")));
    L.hcf_di = hc_di("hc_ffn");
    want_shape(g.t(blk(il, "hc_ffn_up.weight")), "hc_ffn_up", LR, D);
    L.hcf_up = mat_all(g.t(blk(il, "hc_ffn_up.weight")));
    if (!L.attn) {
        const bool split_qg = !g.find(blk(il, "attn_qkv_gate.weight"));
        const GTensor& w = g.t(blk(il, split_qg ? "attn_qkv.weight" : "attn_qkv_gate.weight"));   // rows: q 2048 | k 2048 | v 4096 (| z 4096)
        want_shape(w, "attn_qkv", N, split_qg ? (2 * NKH + NVH) * HS : (2 * NKH + 2 * NVH) * HS);
        const GTensor* wg = split_qg ? &g.t(blk(il, "attn_gate.weight")) : nullptr;   // rows: z 4096
        if (wg) want_shape(*wg, "attn_gate", N, NVH * HS);
        std::vector<std::pair<int, int>> r;
        for (int h : kh) r.push_back({h * HS, HS});
        for (int h : kh) r.push_back({NKH * HS + h * HS, HS});
        for (int h : vh) r.push_back({2 * NKH * HS + h * HS, HS});
        if (!split_qg)
            for (int h : vh) r.push_back({2 * NKH * HS + NVH * HS + h * HS, HS});
        std::vector<uint8_t> both = take_rows(w, r);
        if (split_qg) {
            std::vector<std::pair<int, int>> rz;
            for (int h : vh) rz.push_back({h * HS, HS});
            std::vector<uint8_t> zb = take_rows(*wg, rz);
            both = any_to_q8((int) w.type, both, N);
            zb = any_to_q8((int) wg->type, zb, N);
            both.insert(both.end(), zb.begin(), zb.end());
        }
        const bool split_ba = !g.find(blk(il, "ssm_beta_alpha.weight"));
        const GTensor* ba = split_ba ? nullptr : &g.t(blk(il, "ssm_beta_alpha.weight"));   // rows: beta 32 | alpha 32
        if (ba) want_shape(*ba, "ssm_beta_alpha", N, 2 * NVH);
        std::vector<uint8_t> bab;
        if (!split_ba) {
            std::vector<std::pair<int, int>> rb;
            for (int h : vh) rb.push_back({h, 1});
            for (int h : vh) rb.push_back({NVH + h, 1});
            bab = take_rows(*ba, rb);
            bab = any_to_q8((int) ba->type, bab, N);
        } else {
            const GTensor& bt = g.t(blk(il, "ssm_beta.weight"));
            const GTensor& al = g.t(blk(il, "ssm_alpha.weight"));
            want_shape(bt, "ssm_beta", N, NVH);
            want_shape(al, "ssm_alpha", N, NVH);
            std::vector<std::pair<int, int>> rb;
            for (int h : vh) rb.push_back({h, 1});
            std::vector<uint8_t> bb = take_rows(bt, rb), ab = take_rows(al, rb);
            bb = any_to_q8((int) bt.type, bb, N);
            ab = any_to_q8((int) al.type, ab, N);
            bab = bb;
            bab.insert(bab.end(), ab.begin(), ab.end());
        }
        {   // ggml-org's qkv_gate (Q4_K/Q6_K) and beta|alpha (BF16), each from its own type to Q8_0
            if (!split_qg) both = any_to_q8((int) w.type, both, N);
            both.insert(both.end(), bab.begin(), bab.end());
            GTensor wq8 = w;
            wq8.type = G_Q8_0;
            L.qkvzba = mat(wq8, both, N);
        }
        // conv weights [8192 channels][4] -> this card's q | k | v channels
        want_shape(g.t(blk(il, "ssm_conv1d.weight")), "ssm_conv1d", 4, D);
        const std::vector<float> cw = f32_of(g.t(blk(il, "ssm_conv1d.weight")));
        std::vector<float> cl;
        auto addch = [&](int ch0) { cl.insert(cl.end(), cw.begin() + 4 * ch0, cw.begin() + 4 * (ch0 + HS)); };
        for (int h : kh) addch(h * HS);
        for (int h : kh) addch(NKH * HS + h * HS);
        for (int h : vh) addch(2 * NKH * HS + h * HS);
        L.conv_w = upload_f(cl);
        want_shape(g.t(blk(il, "ssm_dt.bias")), "ssm_dt", NVH, 1);
        want_shape(g.t(blk(il, "ssm_a")), "ssm_a", NVH, 1);
        want_shape(g.t(blk(il, "ssm_norm.weight")), "ssm_norm", HS, 1);
        const std::vector<float> dt = f32_of(g.t(blk(il, "ssm_dt.bias"))), sa = f32_of(g.t(blk(il, "ssm_a")));
        std::vector<float> dl, al;
        for (int h : vh) dl.push_back(dt[h]), al.push_back(sa[h]);
        L.dt_bias = upload_f(dl);
        L.ssm_a = upload_f(al);
        L.ssm_norm = upload_f(f32_of(g.t(blk(il, "ssm_norm.weight"))));
        const GTensor& so = g.t(blk(il, "ssm_out.weight"));   // [4096 in] -> 2048 out: this card's heads' columns
        want_shape(so, "ssm_out", NVH * HS, N);
        std::vector<std::pair<int, int>> cr;
        for (int h : vh) cr.push_back({h * HS, HS});
        L.ssm_out = mat(so, take_cols(so, cr), 16 * HS);
        L.conv_st = dalloc((size_t) 3 * (2 * 8 * HS + 16 * HS));
        L.S = dalloc((size_t) 16 * HS * HS);
#ifdef Q4E_TITAN
        L.snapS = dalloc((size_t) (titan_snap_t() - 1) * 16 * HS * HS);   // Q4E_SNAP_T
#else
        L.snapS = dalloc((size_t) (TMAX - 1) * 16 * HS * HS);
#endif
#ifdef Q4E_TITAN
        L.snapC = dalloc((size_t) (titan_snap_t() - 1) * 3 * 4096);   // Q4E_SNAP_T
#else
        L.snapC = dalloc((size_t) (TMAX - 1) * 3 * 4096);
#endif
    } else {
        const GTensor& wq = g.t(blk(il, "attn_q.weight"));   // [q | gate] a head: 512 rows
        const GTensor& wk = g.t(blk(il, "attn_k.weight"));
        const GTensor& wv = g.t(blk(il, "attn_v.weight"));
        want_shape(wq, "attn_q", N, 2 * HD * NQH);
        want_shape(wk, "attn_k", N, 2 * HD);
        want_shape(wv, "attn_v", N, 2 * HD);
        std::vector<uint8_t> qkv = take_rows(wq, {{c * 8 * 2 * HD, 8 * 2 * HD}}), kb = take_rows(wk, {{c * HD, HD}}),
                             vb = take_rows(wv, {{c * HD, HD}});
        // ggml-org's q (Q4_K), k (Q4_K), v (Q6_K in 6 layers of 10), each from its own type to Q8_0
        qkv = any_to_q8((int) wq.type, qkv, N);
        kb = any_to_q8((int) wk.type, kb, N);
        vb = any_to_q8((int) wv.type, vb, N);
        qkv.insert(qkv.end(), kb.begin(), kb.end());
        qkv.insert(qkv.end(), vb.begin(), vb.end());
        GTensor wq8 = wq;
        wq8.type = G_Q8_0;
        L.wqkv = mat(wq8, qkv, N);
        const GTensor& wo = g.t(blk(il, "attn_output.weight"));
        want_shape(wo, "attn_output", NQH * HD, N);
        L.wo = mat(wo, take_cols(wo, {{c * 8 * HD, 8 * HD}}), 8 * HD);
        want_shape(g.t(blk(il, "attn_q_norm.weight")), "attn_q_norm", HD, 1);
        want_shape(g.t(blk(il, "attn_k_norm.weight")), "attn_k_norm", HD, 1);
        L.q_norm = upload_f(f32_of(g.t(blk(il, "attn_q_norm.weight"))));
        L.k_norm = upload_f(f32_of(g.t(blk(il, "attn_k_norm.weight"))));
        if (g.find(blk(il, "indexer.q_proj.weight"))) {
            auto f32mat = [&](const std::vector<float>& f) {
                Mat m;
                m.type = T_F32;
                m.ncols = N;
                m.nrows = (int) (f.size() / N);
                m.rb = (size_t) N * 4;
                m.d = (uint8_t*) upload_f(f);
                return m;
            };
            const GTensor& tq = g.t(blk(il, "indexer.q_proj.weight"));
            const GTensor& tk = g.t(blk(il, "indexer.k_proj.weight"));
            want_shape(tq, "indexer.q_proj", N, IDX_H * IDX_D);
            want_shape(tk, "indexer.k_proj", N, IDX_D);
            want_shape(g.t(blk(il, "indexer.q_norm.weight")), "indexer.q_norm", IDX_D, 1);
            want_shape(g.t(blk(il, "indexer.k_norm.weight")), "indexer.k_norm", IDX_D, 1);
            if ((int) tq.type == T_BF16 && (int) tk.type == T_BF16 && tq.ne[0] == N && tk.ne[0] == N) {
                std::vector<uint8_t> b = take_rows(tq, {{0, (int) tq.ne[1]}});
                const std::vector<uint8_t> bk = take_rows(tk, {{0, (int) tk.ne[1]}});
                b.insert(b.end(), bk.begin(), bk.end());
                L.idx_qk = mat(tq, b, N);
                L.idx_q = L.idx_qk;
                L.idx_q.nrows = (int) tq.ne[1];
                L.idx_k = L.idx_qk;
                L.idx_k.d += (size_t) tq.ne[1] * L.idx_qk.rb;
                L.idx_k.nrows = (int) tk.ne[1];
            } else {
                L.idx_q = f32mat(f32_of(tq));
                L.idx_k = f32mat(f32_of(tk));
            }
            L.idx_qn = upload_f(f32_of(g.t(blk(il, "indexer.q_norm.weight"))));
            L.idx_kn = upload_f(f32_of(g.t(blk(il, "indexer.k_norm.weight"))));
        }
    }
    if (g.find(blk(il, "ple_key.weight"))) {
        L.ple = true;
        L.ple_key = mat_all(g.t(blk(il, "ple_key.weight")));
        // F32 copies only for weights that are not BF16 (I1, 7 Dec: the reader reads BF16 rows too; 80 MB a card more for the K/V)
        for (int which = 0; which < 2; ++which) {
            const GTensor& t = g.t(blk(il, which ? "ple_value.weight" : "ple_key.weight"));
            if ((int) t.type == T_BF16) continue;
            const std::vector<float> f = f32_of(t);
            Mat& m = which ? L.ple_value_f : L.ple_key_f;
            m.type = T_F32;
            m.ncols = (int) t.ne[0];
            m.nrows = (int) t.ne[1];
            m.rb = (size_t) t.ne[0] * 4;
            m.d = (uint8_t*) upload_f(f);
        }
        L.ple_value = mat_all(g.t(blk(il, "ple_value.weight")));
        L.ple_nk = upload_f(f32_of(g.t(blk(il, "ple_norm_key.weight"))));
        L.ple_nq = upload_f(f32_of(g.t(blk(il, "ple_norm_query.weight"))));
        L.ple_nc = upload_f(f32_of(g.t(blk(il, "ple_norm_conv.weight"))));
        L.ple_conv = upload_f(f32_of(g.t(blk(il, "ple_conv1d.weight"))));
        L.ple_hist = dalloc((size_t) 9 * D);
#ifdef Q4E_TITAN
        L.snapP = dalloc((size_t) (titan_snap_t() - 1) * 9 * D);   // Q4E_SNAP_T
#else
        L.snapP = dalloc((size_t) (TMAX - 1) * 9 * D);
#endif
    }
    // MoE
    {
        // the router's 256 rows and the shared expert's gate as row 256 (both F32)
        const GTensor& r = g.t(blk(il, "ffn_gate_inp.weight"));
        const GTensor& sgi = g.t(blk(il, "ffn_gate_inp_shexp.weight"));
        want_shape(r, "ffn_gate_inp", N, NEXP);
        want_shape(sgi, "ffn_gate_inp_shexp", N, 1);
        std::vector<uint8_t> rr = any_to_f32((int) r.type, take_rows(r, {{0, NEXP}}), N);
        const std::vector<uint8_t> sr = any_to_f32((int) sgi.type, take_rows(sgi, {{0, 1}}), N);
        rr.insert(rr.end(), sr.begin(), sr.end());
        GTensor rrouter = r;
        rrouter.type = G_F32;
        L.router = mat(rrouter, rr, N);
        // Q4E_ON=rbf (8 Dec, off by default): k_router / k_router_sh read the rows' high halves when all the low halves are 0 (the
        // GGUF's F32 router is BF16 widened: the same values, 1 MB a layer instead of 2)
        static const bool rbf = [] {   // (on by default as Engine::on's DEF_ON: Q4E_OFF=rbf turns it off)
            auto has = [](const char* n) { const char* e = std::getenv(n); return e && ("," + std::string(e) + ",").find(",rbf,") != std::string::npos; };
            return has("Q4E_ON") || !has("Q4E_OFF");
        }();
        if (rbf && L.router.type == T_F32) {
            const uint32_t* f = (const uint32_t*) rr.data();
            const size_t n = rr.size() / 4;
            std::vector<uint16_t> hb(n);
            bool exact = true;
            for (size_t i = 0; i < n && exact; ++i) exact = !(f[i] & 0xFFFFu), hb[i] = (uint16_t) (f[i] >> 16);
            if (exact) {
                CK(cudaMalloc(&L.router_bf, n * 2));
                CK(cudaMemcpy(L.router_bf, hb.data(), n * 2, cudaMemcpyHostToDevice));
            } else if (il == 0)
                std::fprintf(stderr, "q4e: Q4E_ON=rbf: the router is not BF16 exactly, F32 kept\n");
        }
        const GTensor& sg = g.t(blk(il, "ffn_gate_shexp.weight"));
        const GTensor& su = g.t(blk(il, "ffn_up_shexp.weight"));
        const GTensor& sd = g.t(blk(il, "ffn_down_shexp.weight"));
        want_shape(sg, "ffn_gate_shexp", N, FF);
        want_shape(su, "ffn_up_shexp", N, FF);
        want_shape(sd, "ffn_down_shexp", FF, N);
        L.sh_gate = mat(sg, take_rows(sg, {{c * FFH, FFH}}), N);
        L.sh_up = mat(su, take_rows(su, {{c * FFH, FFH}}), N);
        L.sh_down = mat(sd, take_cols(sd, {{c * FFH, FFH}}), FFH);
        {
            std::vector<uint8_t> gu = take_rows(sg, {{c * FFH, FFH}}), ub = take_rows(su, {{c * FFH, FFH}});
            if (sg.type == su.type) {
                gu.insert(gu.end(), ub.begin(), ub.end());
                L.sh_gu = mat(sg, gu, N);
            } else {   // gate and up of different types: both as Q8_0, then one matrix
                gu = any_to_q8((int) sg.type, gu, N);
                ub = any_to_q8((int) su.type, ub, N);
                gu.insert(gu.end(), ub.begin(), ub.end());
                GTensor q = sg;
                q.type = G_Q8_0;
                L.sh_gu = mat(q, gu, N);
            }
        }
        if (!L.sh_gate.q8 || !L.sh_up.q8 || !L.sh_down.q8 || !L.sh_gu.q8)
            throw std::runtime_error("q4e: layer " + std::to_string(il) +
                                     ": shared-expert matrices must convert to Q8_0 for the window kernels (gate/up/down types " +
                                     std::to_string((int) sg.type) + "/" + std::to_string((int) su.type) + "/" + std::to_string((int) sd.type) + ")");
        const GTensor& ge = g.t(blk(il, "ffn_gate_exps.weight"));
        const GTensor& ue = g.t(blk(il, "ffn_up_exps.weight"));
        const GTensor& de = g.t(blk(il, "ffn_down_exps.weight"));
        want_shape(ge, "ffn_gate_exps", N, FF, NEXP);
        want_shape(ue, "ffn_up_exps", N, FF, NEXP);
        want_shape(de, "ffn_down_exps", FF, N, NEXP);
        L.gu_type = (int) ge.type;
        if (ue.type != ge.type) throw std::runtime_error("gate and up experts of different types");
        // Q6_K gate/up (UD-Q5_K_XL: 8 layers): superblocks padded to Q6K_SB like down's, as every expert kernel reads them; IQ3_S
        // (UD-Q3_K_XL) moved into 112-byte superblocks (repack_iq3s)
        // (12 Dec) Q6_K as T_Q6_KX unless Q4E_OFF=q6x: no pad, d apart (q6x_rows / q6x_down; ~0.4 GB a card in UD-Q5_K_XL)
        if (L.gu_type == T_Q6_K && q6x_on()) L.gu_type = T_Q6_KX;
        L.gu_rb = L.gu_type == T_Q6_KX ? ge.row_bytes() : L.gu_type == T_Q6_K ? (size_t) (N / 256) * Q6K_SB
                : iq_type(L.gu_type) ? (size_t) (N / 256) * iq_sb_bytes(L.gu_type) : ge.row_bytes();
        L.gu_eb = L.gu_rb * FFH;
#ifdef Q4E_TITAN
        // Q6_K down experts (ggml-org: 20 layers) as Q5_K: memory (Q4E_KEEP_Q6K=1: keep Q6_K)
        const bool titan_q5 = de.type == G_Q6_K && !std::getenv("Q4E_KEEP_Q6K");
        L.d_type = titan_q5 ? (int) T_Q5_K : (int) de.type;
#else
        L.d_type = (int) de.type;
#endif
        if (L.d_type == T_Q6_K && q6x_on()) L.d_type = T_Q6_KX;
        {
            auto known_exp = [](int t) {
                switch (t) {
                    case T_Q4_K: case T_Q5_K: case T_Q6_K: case T_Q6_KX: case T_IQ3_S: case T_IQ4_XS: case T_IQ3_XXS:
                    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ1_M: return true;
                    default: return false;
                }
            };
            if (!known_exp(L.gu_type))
                throw std::runtime_error("q4e: layer " + std::to_string(il) + ": unsupported gate/up expert type " + std::to_string(L.gu_type));
            if (!known_exp(L.d_type))
                throw std::runtime_error("q4e: layer " + std::to_string(il) + ": unsupported down expert type " + std::to_string(L.d_type));
        }
        L.d_rb = L.d_type == T_Q6_KX ? Q6X_SB : L.d_type == T_Q6_K ? Q6K_SB
               : iq_type(L.d_type) ? (size_t) iq_sb_bytes(L.d_type) : row_bytes(L.d_type, FFH);
        L.d_eb = L.d_type == T_Q6_KX ? (size_t) N * 210 : L.d_rb * N;
        std::vector<uint8_t> gb, ub, db;
        gb.reserve(L.gu_eb * NEXP);
        ub.reserve(L.gu_eb * NEXP);
        db.reserve(L.d_eb * NEXP);
        for (int e = 0; e < NEXP; ++e) {
            auto a = take_rows(ge, {{c * FFH, FFH}}, e);
            gb.insert(gb.end(), a.begin(), a.end());
            auto b = take_rows(ue, {{c * FFH, FFH}}, e);
            ub.insert(ub.end(), b.begin(), b.end());
            auto d = take_cols(de, {{c * FFH, FFH}}, e);
#ifdef Q4E_TITAN
            if (titan_q5) {
                float err = 0.f;
                d = q6k_to_q5k(d, FFH, e == 0 ? &err : nullptr);
                if (e == 0 && c == 0) std::fprintf(stderr, "q4e titan: layer %d down experts Q6_K -> Q5_K, max error %.4f of max |w|\n", il, err);
            }
#endif
            db.insert(db.end(), d.begin(), d.end());
        }
        if (L.gu_type == T_Q6_K) gb = pad_q6k(gb), ub = pad_q6k(ub);
        if (L.gu_type == T_Q6_KX) gb = q6x_rows(gb, N / 256), ub = q6x_rows(ub, N / 256);
        if (L.gu_type == T_IQ3_S) gb = repack_iq3s(gb), ub = repack_iq3s(ub);
        else if (iq_type(L.gu_type) && L.gu_type != T_IQ4_XS) gb = repack_iq(L.gu_type, gb), ub = repack_iq(L.gu_type, ub);
        L.gate_e = upload(gb.data(), gb.size());
        L.up_e = upload(ub.data(), ub.size());
        if (L.d_type == T_Q6_K) db = pad_q6k(db);
        if (L.d_type == T_Q6_KX) db = q6x_down(db, N);
        if (L.d_type == T_IQ3_S) db = repack_iq3s(db);
        else if (iq_type(L.d_type) && L.d_type != T_IQ4_XS) db = repack_iq(L.d_type, db);
        L.down_e = upload(db.data(), db.size());
    }
}

// Q4E_ON=ipri (7 Dec, P2a): the second stream (the indexer's chain at depth, the shared expert, the L2 prefetches) at the highest
// priority, and the graphs run their nodes at their streams' priorities: the indexer's projection, scores and selection go ahead of
// the main stream's q k v projection instead of sharing the card with it (the chain waited on, ~90 against ~35 us a layer at
// 137k). The same kernels and values: the same bits
inline bool ipri() {
    static const bool v = [] { const char* e = std::getenv("Q4E_ON"); return e && ("," + std::string(e) + ",").find(",ipri,") != std::string::npos; }();
    return v;
}
inline unsigned long long graph_flags() { return ipri() ? cudaGraphInstantiateFlagUseNodePriority : 0ull; }

// Q4E_SCDUMP=file (8 Dec, a measurement; off by default): the first card's block scores of every window row and indexer layer
// (k_sc_dump), written at exit. Q4E_SCDUMP_FROM: rows from that position on; _NV: the most visible blocks a record holds (36,864);
// _N: records (1,280)
struct ScDump {
    const char* path = nullptr;
    int dev = -1, nrec = 0, rec = 0, from = 0;
    float* h = nullptr;
    unsigned* cnt = nullptr;
};
static ScDump g_scd;
static void scd_write() {
    CK(cudaSetDevice(g_scd.dev));
    CK(cudaDeviceSynchronize());
    unsigned n = 0;
    CK(cudaMemcpy(&n, g_scd.cnt, 4, cudaMemcpyDeviceToHost));
    n = std::min(n, (unsigned) g_scd.nrec);
    FILE* f = std::fopen(g_scd.path, "wb");
    if (!f) return;
    for (unsigned i = 0; i < n; ++i) {
        const float* o = g_scd.h + (size_t) i * g_scd.rec;
        std::fwrite(o, 4, 4 + (size_t) reinterpret_cast<const int*>(o)[2], f);
    }
    std::fclose(f);
    std::fprintf(stderr, "q4e: Q4E_SCDUMP: %u records to %s\n", n, g_scd.path);
#ifdef F6_TS
    f6_ts_print("engine_lastcall");
#endif
}
static void scd_open(int dev) {
    const char* p = std::getenv("Q4E_SCDUMP");
    if (!p || g_scd.path) return;
    auto env = [](const char* n, int d) { const char* e = std::getenv(n); return e ? std::atoi(e) : d; };
    g_scd.path = p;
    g_scd.dev = dev;
    g_scd.from = env("Q4E_SCDUMP_FROM", 0);
    g_scd.rec = env("Q4E_SCDUMP_NV", 36864) + 4;
    g_scd.nrec = env("Q4E_SCDUMP_N", 1280);
    CK(cudaHostAlloc((void**) &g_scd.h, (size_t) g_scd.nrec * g_scd.rec * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaMalloc((void**) &g_scd.cnt, 4));
    CK(cudaMemset(g_scd.cnt, 0, 4));
    std::atexit(scd_write);
}

void load_card(Card& k, const GgufMin& g) {
    CK(cudaSetDevice(k.dev));
    CK(cudaStreamCreateWithFlags(&k.st, cudaStreamNonBlocking));
    if (ipri()) {
        int lo = 0, hi = 0;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&k.st2, cudaStreamNonBlocking, hi));
    } else {
        CK(cudaStreamCreateWithFlags(&k.st2, cudaStreamNonBlocking));
    }
    CK(cudaEventCreateWithFlags(&k.evf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evf2, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj2, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evf3, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj3, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&k.st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&k.evf4, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj4, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&k.evj5, cudaEventDisableTiming));
    const int c = k.c;
    k.L.resize(NL);
    // this card's GDN heads: value heads (global) and key heads
    std::vector<int> vh, kh;
    for (int j = 0; j < 8; ++j) vh.push_back(8 * c + j);
    for (int j = 0; j < 8; ++j) vh.push_back(16 + 8 * c + j);
    for (int j = 0; j < 8; ++j) kh.push_back(8 * c + j);
    for (int il = 0; il < NL; ++il) {
        load_layer(k, g, k.L[il], il, vh, kh);
        if (k.c == 0 && il % 8 == 7) std::fprintf(stderr, "q4e: layers 0-%d loaded\n", il);
    }
    // the MTP layer: its dense K-quant matrices as Q8_0 (they make drafts only: the window checks every one)
    g_dense_q8 = true;
    const bool mtp_layer = !no_mtp_layer();   // Q4E_NO_MTP_LAYER=1: without the MTP layer (memory)
    if (mtp_layer) load_layer(k, g, k.mtp, NL, vh, kh);
    if (mtp_layer) {
        auto f = [&](const char* nm) { return blk(NL, nm); };
        const GTensor& eh = g.t(f("nextn.eh_proj.weight"));   // [4096 in] -> 2048
        want_shape(eh, "nextn.eh_proj", 2 * N, N);
        k.eh = mat_all(eh);
        want_shape(g.t(f("nextn.hc_head_down.weight")), "nextn.hc_head_down", D, LR);
        k.hh_down = mat_all(g.t(f("nextn.hc_head_down.weight")));
        want_shape(g.t(f("nextn.hc_head_up.weight")), "nextn.hc_head_up", LR, D);
        k.hh_up = mat_all(g.t(f("nextn.hc_head_up.weight")));
        want_shape(g.t(f("nextn.enorm.weight")), "nextn.enorm", N, 1);
        want_shape(g.t(f("nextn.hnorm.weight")), "nextn.hnorm", D, 1);
        want_shape(g.t(f("nextn.hc_head_norm.weight")), "nextn.hc_head_norm", D, 1);
        k.enorm = upload_f(f32_of(g.t(f("nextn.enorm.weight"))));
        k.hnorm = upload_f(f32_of(g.t(f("nextn.hnorm.weight"))));
        k.hh_norm = upload_f(f32_of(g.t(f("nextn.hc_head_norm.weight"))));
    }
    g_dense_q8 = false;
    want_shape(g.t("output_hc_norm.weight"), "output_hc_norm", D, 1);
    want_shape(g.t("output_hc_down.weight"), "output_hc_down", D, LR);
    want_shape(g.t("output_hc_up.weight"), "output_hc_up", LR, D);
    want_shape(g.t("output.weight"), "output", N, VOCAB);
    k.head_norm = upload_f(f32_of(g.t("output_hc_norm.weight")));
    k.head_down = mat_all(g.t("output_hc_down.weight"));
    k.head_up = mat_all(g.t("output_hc_up.weight"));
    const GTensor& o = g.t("output.weight");
    k.out = mat_head(o, take_rows(o, {{c * VOCAB / 2, VOCAB / 2}}), N);
#ifdef Q4E_TITAN
    {   // how much VRAM is left after the weights
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "q4e titan: card %d after the weights: %.0f MiB free of %.0f\n", c, fr / 1048576.0, tot / 1048576.0);
    }
#endif
    // activations
    k.res = dalloc(D); k.xn = dalloc(D); k.li = dalloc(LR + HC); k.lo = dalloc(LR); k.gate = dalloc(D); k.mixed = dalloc(N);
    k.part = dalloc(N); k.full = dalloc(N); k.emb = dalloc(N); k.ple_emb = dalloc(N);
    k.qkvz_y = dalloc(6 * 1024 + 2 * 2048); k.ba_y = dalloc(32); k.conv_y = dalloc(4096); k.gdn_o = dalloc(2048);
    k.qf = dalloc(4096 + 2 * HD); k.kv = dalloc(2 * HD); k.rs = dalloc(HC); k.sqp = dalloc(32); k.att = dalloc(8 * HD); k.att_sc = dalloc((size_t) 8 * DENSE_MAX);
    k.rlog = dalloc(NEXP + 1); k.wsel = dalloc(TOPK); k.moe_h = dalloc(TOPK * FFH);
    k.sh_a = dalloc(FFH); k.sh_b = dalloc(FFH); k.sh_h = dalloc(FFH); k.sh_y = dalloc(N); k.sh_g = dalloc(1);
    CK(cudaMalloc(&k.sel, TOPK * sizeof(int)));
    k.ple_k = dalloc(D); k.ple_kn = dalloc(D); k.ple_qn = dalloc(D); k.ple_v = dalloc(N); k.ple_g = dalloc(D); k.ple_gn = dalloc(D);
    k.logits = dalloc(VOCAB / 2);
    // the window's buffers
    k.w_emb = dalloc(TMAX * N); k.w_ple = dalloc(TMAX * N); k.w_res = dalloc(TMAX * D); k.w_sqp = dalloc(TMAX * 32);
    k.w_xn = dalloc(TMAX * D); k.w_li = dalloc(TMAX * (LR + HC)); k.w_lip = dalloc(HC * TMAX * (LR + HC)); k.w_rs = dalloc(TMAX * HC); k.w_mixed = dalloc(TMAX * N);
    k.w_part = dalloc(TMAX * N); k.w_full = dalloc(TMAX * N); k.w_injp = dalloc(TMAX * HC); k.w_lo = dalloc(TMAX * (LR + LR / 8));
    k.w_apart = dalloc((size_t) TMAX * ATT_G * 8 * 258);
    k.w_iqk = dalloc((size_t) TMAX * IDX_H * IDX_D);
    k.w_ik = dalloc((size_t) TMAX * IDX_D);
    k.w_iq = dalloc((size_t) TMAX * IDX_H * IDX_D);
    k.w_iqkk = dalloc((size_t) TMAX * (IDX_H * IDX_D + IDX_D));
    k.w_isc = dalloc((size_t) TMAX * (MAXPOS / 4));
    scd_open(k.dev);
    k.selb.h = (int*) dalloc((size_t) TMAX * SEL_BINS);
    k.selb.cnt = (int*) dalloc((size_t) TMAX * 4);
    k.selb.gt = (int*) dalloc((size_t) TMAX * QSA_TOP);
    k.selb.cand = (int2*) dalloc((size_t) TMAX * SEL_CAP * 2);
    k.selb.gm = dalloc((size_t) TMAX * (MAXPOS / 4 / SEL_G));
    k.selb.deep = sel_deep();
    CK(cudaMalloc(&k.w_pl, (size_t) TMAX * QSA_PL * 4));
    CK(cudaMalloc(&k.w_rl, (size_t) TMAX * QSA_PL * 4));
    CK(cudaMalloc(&k.w_pln, TMAX * 4));
    CK(cudaMemset(k.w_pln, 0, TMAX * 4));
    CK(cudaMalloc(&k.d_hcnt, 4));
    CK(cudaMemset(k.d_hcnt, 0, 4));
    k.w_qkvz = dalloc(TMAX * 6176); k.w_cy = dalloc(TMAX * 4096); k.w_go = dalloc(TMAX * 2048); k.w_qkv = dalloc(TMAX * 4608);
    k.w_att = dalloc(TMAX * 2048); k.w_sc = dalloc((size_t) TMAX * 8 * DENSE_MAX);
    k.w_rlog = dalloc(TMAX * (NEXP + 1)); k.w_wsel = dalloc(TMAX * TOPK); k.w_h = dalloc(TMAX * TOPK * FFH); k.w_shgu = dalloc(TMAX * 2 * FFH);
    k.w_shh = dalloc(TMAX * FFH);
    CK(cudaMalloc(&k.w_sel, TMAX * TOPK * sizeof(int)));
    if (std::getenv("Q4E_SELDUMP")) CK(cudaMalloc(&k.w_seldump, (size_t) NL * TMAX * TOPK * sizeof(int)));
    k.w_pk = dalloc(TMAX * D); k.w_pkn = dalloc(TMAX * D); k.w_pqn = dalloc(TMAX * D); k.w_pv = dalloc(TMAX * N); k.w_pg = dalloc(TMAX * D);
    k.w_pgn = dalloc(TMAX * D);
    k.w_logits = dalloc((size_t) TMAX * (VOCAB / 2)); k.w_am = dalloc(2 * TMAX);
    k.m_e = dalloc(TMAX * N); k.m_h = dalloc(TMAX * D); k.m_x = dalloc((size_t) HC * TMAX * 2 * N); k.m_out = dalloc(TMAX * D);
    k.m_am = dalloc(3 * TMAX);
    k.tail_h = dalloc((size_t) TMAX * D); k.tail_ck = dalloc(D);
    CK(cudaHostAlloc(&k.h_me, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_mam, 3 * TMAX * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&k.f_own, (size_t) XR * TMAX * 2 * 8));
    CK(cudaMemset(k.f_own, 0, (size_t) XR * TMAX * 2 * 8));
    CK(cudaMalloc(&k.f_cnt, 4));
    CK(cudaMalloc(&k.j_exp, TMAX * TOPK * 4));
    CK(cudaMalloc(&k.j_n, TMAX * TOPK * 4));
    CK(cudaMalloc(&k.j_p, TMAX * TOPK * MJ * 4));
    CK(cudaMalloc(&k.j_num, 4));
    k.w_sx = dalloc((size_t) TMAX * (N / 32));
    CK(cudaMemset(k.f_cnt, 0, 4));
    CK(cudaMalloc(&k.f_tok, TMAX * 4));
    CK(cudaHostAlloc(&k.h_ftok, TMAX * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_pos1, 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_zero, 4, cudaHostAllocDefault));
    *k.h_zero = 0;
    {
        std::vector<int> io(HC * TMAX + 1);
        for (int i = 0; i <= HC * TMAX; ++i) io[i] = i;
        CK(cudaMalloc(&k.d_iota, io.size() * 4));
        CK(cudaMemcpy(k.d_iota, io.data(), io.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&k.d_T, 4));
    CK(cudaMalloc(&k.d_rcnt, 4));
    CK(cudaMemset(k.d_rcnt, 0, 4));
    if (const char* xe = std::getenv("Q4E_XT"); xe && std::string(xe) == "1") {
        CK(cudaMalloc(&k.xt, (size_t) 8192 * 3 * 8));
        CK(cudaMemset(k.xt, 0, (size_t) 8192 * 3 * 8));
    }
    CK(cudaMalloc(&k.d_gcnt, 4));
    CK(cudaMemset(k.d_gcnt, 0, 4));
    CK(cudaMalloc(&k.d_snap, 4));
    CK(cudaMemset(k.d_snap, 0, 4));
    CK(cudaHostAlloc(&k.h_snap, 4, cudaHostAllocDefault));
    {
        std::vector<SnapCopy> tab;
        for (auto& L : k.L) {
            if (L.snapS) tab.push_back({L.snapS, L.S, 16 * HS * HS});
            if (L.snapC) tab.push_back({L.snapC, L.conv_st, 3 * 4096});
            if (L.snapP) tab.push_back({L.snapP, L.ple_hist, 9 * D});
        }
        k.n_ctab = (int) tab.size();
        k.d_ctab = (SnapCopy*) upload(tab.data(), tab.size() * sizeof(SnapCopy));
    }
    CK(cudaHostAlloc(&k.h_wemb, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wple, TMAX * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wam, 2 * TMAX * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&k.h_wT, 4, cudaHostAllocDefault));
}

// ------------------------------------------------------------------ section timing (Q4E_PROF=1: no graphs, card 0's events)
// Q4E_PROF=2: the attention sublayer's steps too (a:qkv, a:claim, a:prep, a:fill, a:attn, a:c, then w_attn: the output projection),
// and the indexer's (i:kproj, i:kp, i:qproj, i:prep, i:score, i:sel) where it runs in line (Q4E_OFF=idxside; with it beside the
// projections its time shows as the wait in a:fill or a:attn). Q4E_OFF=claimside for a:claim
struct Prof {
    bool on = false, fine = false;
    std::vector<std::pair<const char*, cudaEvent_t>> ev;
    std::vector<std::pair<std::string, double>> sum;
    int tokens = 0;
};
Prof g_prof;
void mark(const Card& kc, const char* name) {
    if (!g_prof.on || kc.c != 0) return;
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, kc.st));
    g_prof.ev.push_back({name, e});
}
inline void fmark(const Card& kc, const char* name) {
    if (g_prof.fine) mark(kc, name);
}
void prof_collect() {
    if (!g_prof.on || g_prof.ev.size() < 2) return;
    CK(cudaEventSynchronize(g_prof.ev.back().second));
    for (size_t i = 1; i < g_prof.ev.size(); ++i) {
        float ms;
        CK(cudaEventElapsedTime(&ms, g_prof.ev[i - 1].second, g_prof.ev[i].second));
        const std::string n = g_prof.ev[i].first;
        auto it = std::find_if(g_prof.sum.begin(), g_prof.sum.end(), [&](auto& x) { return x.first == n; });
        if (it == g_prof.sum.end()) g_prof.sum.push_back({n, ms});
        else it->second += ms;
    }
    for (auto& e : g_prof.ev) CK(cudaEventDestroy(e.second));
    g_prof.ev.clear();
    ++g_prof.tokens;
}
void prof_print() {
    if (!g_prof.on || !g_prof.tokens) return;
    double t = 0;
    for (auto& x : g_prof.sum) t += x.second;
    std::fprintf(stderr, "q4e: card 0, %d tokens, ms a token:", g_prof.tokens);
    for (auto& x : g_prof.sum) std::fprintf(stderr, " %s %.3f", x.first.c_str(), x.second / g_prof.tokens);
    std::fprintf(stderr, " | total %.3f\n", t / g_prof.tokens);
}

// ------------------------------------------------------------------ one token through the model
namespace pf {
struct Reader;   // q4e_pf_read.cuh: a prompt but its last token in chunks

// Some boards report peer access yet deliver nothing: with the IOMMU translating DMA (Ubuntu's default DMA-FQ, no
// iommu=pt), peer copies and peer stores land as zeros with no CUDA error; a board that drops peer traffic would too. p2p_probe turns peer access on, sends a
// pattern each way by copy and by a kernel's stores into the other card's memory, and checks every word; on a mismatch
// it turns peer access off again so cudaMemcpyPeer falls back to host memory (the same bits).
__global__ void k_p2p_store(unsigned* dst, const unsigned* src, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
static bool p2p_probe(int d0, int d1) {
    if (const char* e = std::getenv("Q4E_P2P_PROBE"); e && std::string(e) == "0") return true;
    const int n = 1 << 18;   // 1 MiB
    std::vector<unsigned> h(n), back(n);
    for (int i = 0; i < n; ++i) h[i] = (unsigned) i * 2654435761u ^ 0x5bd1e995u;
    const int dev[2] = {d0, d1};
    unsigned *src[2], *dst[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        const cudaError_t pe = cudaDeviceEnablePeerAccess(dev[1 - c], 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return false; }
        CK(cudaMalloc(&src[c], (size_t) n * 4));
        CK(cudaMalloc(&dst[c], (size_t) n * 4));
        CK(cudaMemcpy(src[c], h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    }
    bool ok = true;
    for (int c = 0; c < 2 && ok; ++c) {
        const int o = 1 - c;
        CK(cudaSetDevice(dev[o]));
        CK(cudaMemset(dst[o], 0, (size_t) n * 4));
        CK(cudaMemcpyPeer(dst[o], dev[o], src[c], dev[c], (size_t) n * 4));   // a copy c -> o
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(back.data(), dst[o], (size_t) n * 4, cudaMemcpyDeviceToHost));
        ok = back == h;
        if (!ok) break;
        CK(cudaMemset(dst[o], 0, (size_t) n * 4));
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(dev[c]));
        k_p2p_store<<<64, 256>>>(dst[o], src[c], n);   // card c's stores into card o's memory
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(dev[o]));
        CK(cudaMemcpy(back.data(), dst[o], (size_t) n * 4, cudaMemcpyDeviceToHost));
        ok = back == h;
    }
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(dev[c]));
        CK(cudaFree(src[c]));
        CK(cudaFree(dst[c]));
        if (!ok) cudaDeviceDisablePeerAccess(dev[1 - c]);
    }
    cudaGetLastError();
    return ok;
}

// ---- the P2P check in a child process (13 Dec 2026). In a virtual machine or behind some PCIe switches, peer access can be
// reported and then fault (a CUDA error that ends the process: CK), hang (a copy or a store that never arrives) or deliver
// zeros (p2p_probe, #49). Users set Q4E_XCHG=host by hand for it (#56). Now a child process, forked before this process
// touches CUDA, runs p2p_probe and a ping-pong between the cards through each card's memory (P2P) and through mapped host
// memory, each with a time limit; the engine takes P2P only when the child says it worked, and goes through host memory
// when P2P is much slower there (a round trip over 1.25x host memory's and 1 us more; Q4E_XCHG=p2p keeps P2P anyway).
// Q4E_P2P_PROBE=0: no check (as before #49); Q4E_P2P_CHECK=0: the in-process probe only (as before today);
// Q4E_P2P_FAKE=crash|hang|zeros|slow (tests): the child acts out that failure.
struct P2PCheck {
    int status = -1;   // -1 not run, 0 P2P works, 1 the cards report no peer access, 2 zeros, 3 stores never arrived, 4 the
                       // child crashed, 5 it timed out, 6 it could not run, 7 a CUDA error while using peer access
    double p2p_us = 0, host_us = 0;   // a round trip (one 4-byte store each way)
    std::string why;
};
inline P2PCheck g_p2pchk;
// one thread a card: R rounds of a store into the other's flag and a wait for its answer (first: card 0 stores first). A wait
// longer than ~2 s ends the kernel with *fail set (no trap: the child reports it)
__global__ void k_pingpong(volatile unsigned* mine, volatile unsigned* theirs, int rounds, int first, unsigned* fail) {
    if (threadIdx.x || blockIdx.x) return;
    for (int r = 1; r <= rounds; ++r) {
        if (first) theirs[0] = (unsigned) r, __threadfence_system();
        const long long t0 = clock64();
        while (mine[0] != (unsigned) r)
            if (clock64() - t0 > 2500000000LL) { *fail = (unsigned) r; return; }
        if (!first) theirs[0] = (unsigned) r, __threadfence_system();
    }
}
// the child's work; returns its exit code (0: P2P works; the round trips written to fd)
static int p2p_child(int fd) {
    const char* fake = std::getenv("Q4E_P2P_FAKE");
    const std::string fk = fake ? fake : "";
    if (fk == "crash") std::abort();
    if (fk == "hang") for (;;) pause();
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 6;
    int a = 0, b = 0;
    if (cudaDeviceCanAccessPeer(&a, 0, 1) != cudaSuccess || cudaDeviceCanAccessPeer(&b, 1, 0) != cudaSuccess || !a || !b) return 1;
    if (fk == "zeros" || !p2p_probe(0, 1)) return 2;
    auto pingpong = [&](unsigned* f0, unsigned* f1, unsigned* g0, unsigned* g1, double& us) -> bool {
        // f0 / f1: card 0's / card 1's flag as each card writes the other's; g: the same flags as each card reads its own
        unsigned* fl[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMalloc(&fl[c], 4));
            CK(cudaMemset(fl[c], 0, 4));
        }
        const int R = 2000;
        for (int pass = 0; pass < 2; ++pass) {   // a warm-up, then the measured one
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemset(c ? g1 : g0, 0, 4));
                CK(cudaDeviceSynchronize());
            }
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaSetDevice(1));
            k_pingpong<<<1, 32>>>(g1, f0, R, 0, fl[1]);
            CK(cudaSetDevice(0));
            k_pingpong<<<1, 32>>>(g0, f1, R, 1, fl[0]);
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaDeviceSynchronize());
            }
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
            unsigned bad[2];
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(&bad[c], fl[c], 4, cudaMemcpyDeviceToHost));
            }
            if (bad[0] || bad[1]) return false;
        }
        return true;
    };
    // P2P: each card's flag in its own memory, the other card stores into it (peer access is on after p2p_probe)
    unsigned *d0, *d1;
    CK(cudaSetDevice(0));
    CK(cudaMalloc(&d0, 4));
    CK(cudaSetDevice(1));
    CK(cudaMalloc(&d1, 4));
    double pus = 0, hus = 0;
    if (!pingpong(d0, d1, d0, d1, pus)) return 3;
    // host memory: both flags in one mapped allocation
    unsigned* h;
    CK(cudaHostAlloc(&h, 256, cudaHostAllocMapped | cudaHostAllocPortable));
    unsigned *h0[2], *h1[2];
    for (int c = 0; c < 2; ++c) {
        CK(cudaSetDevice(c));
        uint8_t* dp;
        CK(cudaHostGetDevicePointer((void**) &dp, h, 0));
        h0[c] = (unsigned*) dp, h1[c] = (unsigned*) (dp + 128);
    }
    // card 0 reads h0 and stores h1; card 1 reads h1 and stores h0 (each card through its own device pointer)
    {
        unsigned* fl[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMalloc(&fl[c], 4));
            CK(cudaMemset(fl[c], 0, 4));
        }
        const int R = 2000;
        for (int pass = 0; pass < 2; ++pass) {
            h[0] = 0, h[32] = 0;
            const auto t0 = std::chrono::steady_clock::now();
            CK(cudaSetDevice(1));
            k_pingpong<<<1, 32>>>(h1[1], h0[1], R, 0, fl[1]);
            CK(cudaSetDevice(0));
            k_pingpong<<<1, 32>>>(h0[0], h1[0], R, 1, fl[0]);
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaDeviceSynchronize());
            }
            hus = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
            unsigned bad[2];
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(c));
                CK(cudaMemcpy(&bad[c], fl[c], 4, cudaMemcpyDeviceToHost));
            }
            if (bad[0] || bad[1]) {   // (host memory's round trip unknown: no comparison, P2P stays)
                hus = 0;
                break;
            }
        }
    }
    if (fk == "slow") pus = 4 * hus + 5;
    char buf[64];
    const int len = std::snprintf(buf, sizeof buf, "%.3f %.3f\n", pus, hus);
    if (write(fd, buf, (size_t) len) != len) return 6;
    return 0;
}
// forks the child (before any CUDA call in this process) and waits for it (45 s at most); the answer in g_p2pchk
static void p2p_check() {
    if (const char* x = std::getenv("Q4E_XCHG"); x && std::string(x) == "host") return;
    if (const char* e = std::getenv("Q4E_P2P_PROBE"); e && std::string(e) == "0") return;
    if (const char* e = std::getenv("Q4E_P2P_CHECK"); e && std::string(e) == "0") return;
    int p[2];
    if (pipe(p) != 0) return;
    std::fflush(stdout);
    std::fflush(stderr);
    const auto t0 = std::chrono::steady_clock::now();
    const pid_t pid = fork();
    if (pid < 0) {
        close(p[0]);
        close(p[1]);
        return;
    }
    if (pid == 0) {
        close(p[0]);
        int code = 6;
        try {
            code = p2p_child(p[1]);
        } catch (const std::exception& e) {   // a CUDA error while using peer access: its text for the parent
            const std::string m = std::string("err ") + e.what() + "\n";
            if (write(p[1], m.data(), m.size()) < 0) {}
            code = 7;
        }
        std::_Exit(code);
    }
    close(p[1]);
    int st = 0;
    bool done = false;
    const int lim = std::getenv("Q4E_P2P_TIMEOUT") ? std::max(2, std::atoi(std::getenv("Q4E_P2P_TIMEOUT"))) : 45;   // seconds
    while (!done && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(lim)) {
        const pid_t w = waitpid(pid, &st, WNOHANG);
        if (w == pid) done = true;
        else std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    P2PCheck& r = g_p2pchk;
    if (!done) {
        kill(pid, SIGKILL);
        waitpid(pid, &st, 0);
        r.status = 5, r.why = "the check did not finish in " + std::to_string(lim) + " s (a peer copy or store hung)";
    } else if (WIFSIGNALED(st)) {
        r.status = 4, r.why = "the check's process died (signal " + std::to_string(WTERMSIG(st)) + ") while using peer access";
    } else {
        const int code = WIFEXITED(st) ? WEXITSTATUS(st) : 6;
        r.status = code >= 0 && code <= 7 ? code : 6;
        if (code == 7) {
            char buf[512] = {};
            const ssize_t got = read(p[0], buf, sizeof buf - 1);
            std::string m = got > 4 ? std::string(buf + 4, (size_t) got - 4) : "?";
            while (!m.empty() && m.back() == '\n') m.pop_back();
            r.why = "a CUDA error while using peer access (" + m + ")";
        } else if (code == 0) {
            char buf[64] = {};
            const ssize_t got = read(p[0], buf, sizeof buf - 1);
            if (got <= 0 || std::sscanf(buf, "%lf %lf", &r.p2p_us, &r.host_us) != 2) r.status = 6, r.why = "no answer from the check";
        } else if (code == 1) {
            r.why = "the cards report no peer access";
        } else if (code == 2) {
            r.why = "a test copy between the cards came back as zeros (with an Intel IOMMU translating DMA, iommu=pt on the kernel command "
                    "line usually fixes P2P)";
        } else if (code == 3) {
            r.why = "a card's stores into the other card's memory never arrived";
        } else {
            r.why = "the check could not run (exit " + std::to_string(code) + ")";
        }
    }
    close(p[0]);
    char ok[128];
    std::snprintf(ok, sizeof ok, "works, a round trip %.2f us card to card, %.2f us through host memory", r.p2p_us, r.host_us);
    std::fprintf(stderr, "q4e: P2P check (a child process, %.1f s): %s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), r.status == 0 ? ok : r.why.c_str());
}
}
// --mtp / Q4E_MTP_DIR: a Strata native MTP pack directory (dense.txt + experts.txt), or "" for the GGUF's own blk.40
// (--mtp nextn, the Unsloth / ggml-org files)
static std::string mtp_pack_dir(const std::string& arg) {
    std::string s = arg;
    if (s.empty()) {
        if (const char* e = std::getenv("Q4E_MTP_DIR")) s = e;
    }
    if (s == "nextn") return "";
    return s;
}
struct Engine {
    GgufMin g;
    Card k[2];
    const GTensor* tok_embd;
    const GTensor* ple_tab;
    const uint8_t *tok_data = nullptr, *ple_data = nullptr;   // the two tables' bytes (own memory, or the mapping)
    std::unique_ptr<uint8_t[]> tok_own, ple_own;
    std::vector<uint64_t> ple_mult, ple_off, ple_voc;
    int ple_eos = 248044;
    int ple_image = 248056;   // the image token: PLE's n-grams read an image cell as it (Strata, llama.cpp)
    std::vector<int> hist;   // the tokens so far (PLE's n-grams)
    // each slot's pictures (7 Dec; ids at or above IMAGE_TOK in its tokens): their cells, grids and, while a read needs them, rows.
    // They go where the slot's conversation goes (copy_slot, park_slot / unpark)
    std::vector<std::vector<Image>> sgeo = std::vector<std::vector<Image>>(1);
    bool p2p = false, use_graph = true;
    bool fold_ok = false;   // the fold can run: card to card, the token table registered for the cards
    // the fold's token rows to f32 on the card (k_fold_emb: IQ4_NL, Q6_K for UD-Q5_K_XL's table, or BF16 for Qwen4 ISTA's)
    void fold_emb(Card& kc, int T) {
        if (tok_embd->type == G_Q6_K) k_fold_emb<true><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
        else if (tok_embd->type == G_BF16) k_fold_emb<false, true><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
        else k_fold_emb<false><<<T, 256, 0, kc.st>>>(kc.d_tokt, tok_embd->row_bytes(), kc.f_tok, kc.m_e);
    }
    pf::Reader* pf = nullptr;   // prompts of more than pf_min tokens: all but the last in chunks (nullptr: Q4E_PF=0)
    int pf_min = 32;

    // a tensor's bytes copied into the process's own memory (8 threads): the page cache gives the mapping's pages to other work on
    // the server, and a token reads 16 random rows of PLE's 10.7 GB table (4 Dec: decode 61 instead of 107 tok/s with cold pages)
    static const uint8_t* own_copy(const GTensor* t, std::unique_ptr<uint8_t[]>& own) {
        own.reset(new uint8_t[t->nbytes]);
        const size_t n = t->nbytes, part = (n + 7) / 8;
        std::vector<std::thread> th;
        for (size_t o = 0; o < n; o += part)
            th.emplace_back([&, o] { std::memcpy(own.get() + o, t->data + o, std::min(part, n - o)); });
        for (auto& x : th) x.join();
        return own.get();
    }

    explicit Engine(const std::string& path, const std::string& mtp = "", const std::string& pack = "", bool mtp_wanted_ = false)
        : g(path), mtp_wanted(mtp_wanted_) {
        std::string pk = pack;
        if (pk.empty()) {
            if (const char* e = std::getenv("Q4E_PACK_DIR")) pk = e;
        }
        if (!pk.empty()) g.load_pack(pk);
        const std::string md = mtp_pack_dir(mtp);
        if (!md.empty() && !no_mtp_layer()) g.load_mtp_pack(md);
        tok_embd = &g.t("token_embd.weight");
        ple_tab = &g.t("per_layer_token_embd.weight");
        tok_data = tok_embd->data;
        ple_data = ple_tab->data;
        const char* fv = std::getenv("Q4E_FOLD");
        const bool fold_tab = tok_embd->type == G_IQ4_NL || tok_embd->type == G_Q6_K || tok_embd->type == G_BF16;
        if (const char* tr = std::getenv("Q4E_TABLES_RAM"); !tr || std::string(tr) != "0") {   // Q4E_TABLES_RAM=0: read the mapping
            const auto t0 = std::chrono::steady_clock::now();
            tok_data = own_copy(tok_embd, tok_own);
            ple_data = own_copy(ple_tab, ple_own);
            std::fprintf(stderr, "q4e: token and PLE tables in own memory (%.1f GB) in %.1f s\n", (tok_embd->nbytes + ple_tab->nbytes) / 1e9,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else if (fold_tab && !(fv && std::string(fv) == "0")) {
            // the fold reads token rows on the cards: page-lock an own copy of the token table alone (bounded RAM, unlike the
            // 11.8 GB token + PLE pair); the PLE table (read by the host) stays the mapping
            const auto t0 = std::chrono::steady_clock::now();
            tok_data = own_copy(tok_embd, tok_own);
            std::fprintf(stderr, "q4e: token table in own memory for the fold (%.2f GB) in %.2f s; PLE table stays the mapping\n",
                         tok_embd->nbytes / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        ple_mult = g.ua("qwen4exp.ple.layer_multipliers");
        ple_off = g.ua("qwen4exp.ple.head_offsets");
        ple_voc = g.ua("qwen4exp.ple.head_vocab_sizes");
        ple_eos = (int) g.i("qwen4exp.ple.eos_token_id");
        if (g.has("qwen4exp.ple.image_token_id")) ple_image = (int) g.i("qwen4exp.ple.image_token_id");
        const char* xm = std::getenv("Q4E_XCHG");
        // card to card by default (5 Dec: 8-byte words, the same bits, T 1 8.85 against 9.08 ms, T 3 13.51 / 13.96); Q4E_XCHG=host:
        // through page-locked host memory
        p2p = !(xm && std::string(xm) == "host");
        const char* gm = std::getenv("Q4E_GRAPH");
        use_graph = !(gm && std::string(gm) == "0");
        const char* pm = std::getenv("Q4E_PROF");
        g_prof.fine = pm && std::string(pm) == "2";
        g_prof.on = g_prof.fine || (pm && std::string(pm) == "1");
        if (g_prof.on) use_graph = false;
        // Q4E_PROF runs the windows' parts in turn, QSA's selection as in the long graphs: any depth (6 Dec); step() stays dense
        const char* wv0 = std::getenv("Q4E_WIN");
        dense_token = wv0 && std::atoi(wv0) <= 0;   // Q4E_WIN=0: the dense token graph (k_attn_dec2)
        if (dense_token && MAXPOS > DENSE_MAX)
            throw std::runtime_error("q4e: Q4E_WIN=0 (the dense token graph) needs a context of at most " + std::to_string(DENSE_MAX));
        if (MAXPOS > DENSE_MAX && ((!use_graph && !g_prof.on) || off("attn3")))
            throw std::runtime_error("q4e: without graphs or with Q4E_OFF=attn3 the context is at most " + std::to_string(DENSE_MAX));
        for (int c = 0; c < 2; ++c) {
            k[c].c = c;
            k[c].dev = c;
            load_card(k[c], g);
            CK(cudaMalloc(&k[c].d_pos, 4));
            if (VISION) CK(cudaMalloc(&k[c].rtab, (size_t) MAXPOS * 3 * 4));   // before the K/V takes what is left
            CK(cudaMalloc(&k[c].cnt, 4));
            CK(cudaMemset(k[c].cnt, 0, 4));
            CK(cudaMalloc(&k[c].am, 8));
            CK(cudaHostAlloc(&k[c].h_emb, N * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_pe, N * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_am, 8, cudaHostAllocDefault));
            CK(cudaHostAlloc(&k[c].h_pos, 4, cudaHostAllocDefault));
        }
        setup_exchange();
        if (const char* e = std::getenv("Q4E_CKP_LOAD"); !(e && std::string(e) == "0")) alloc_ckpt();
        alloc_kv();
        if (kv_tier && (off("attn3") || dense_token))
            throw std::runtime_error(std::string("q4e: ") + (dense_token ? "Q4E_WIN=0 (the dense token graph)" : "Q4E_OFF=attn3 (dense attention)") +
                                     " needs one-tier K/V (the context fits the cards)");
        std::fprintf(stderr, "q4e: exchange through %s, %s\n", p2p ? "card to card (p2p)" : "page-locked host memory",
                     use_graph ? "one CUDA graph a card a token" : "no graphs");
        // the fold reads token rows on the card: the own copy of the token table page-locked and mapped (Q4E_FOLD=0: no fold).
        // Its row reader takes IQ4_NL (Unsloth), Q6_K (Unsloth's UD-Q5_K_XL, 12 Dec) and BF16 (Qwen4 ISTA); another table
        // (ggml-org's Q4_K token_embd): no fold
        if (tok_own && use_graph && fold_tab && !(fv && std::string(fv) == "0")) {
            if (cudaHostRegister((void*) tok_data, tok_embd->nbytes, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    void* dp;
                    CK(cudaHostGetDevicePointer(&dp, (void*) tok_data, 0));
                    kc.d_tokt = (const uint8_t*) dp;
                }
                fold_ok = true;
            } else {
                cudaGetLastError();
                std::fprintf(stderr, "q4e: the token table could not be page-locked: no fold\n");
            }
        }
    }

    // K/V (f16) and QSA's keys of the attention layers (and the MTP layer's) for MAXPOS positions. The pooled keys always on the cards
    // (every token scores them all), the raw keys in mapped host memory. K/V on the cards when MAXPOS positions fit beside
    // Q4E_KV_KEEP_MIB (1500: the reader of 2048, its staging, the graphs, a checkpoint, room; 1200 left 0.02 GB at 768k); else two
    // tiers (5 Dec): every position in mapped host memory and a cache of blocks on the cards of as many positions as fit
    // (Q4E_KV_CACHE: at most that many, for tests)
    int kv_cache = 0;
    bool kv_tier = false;
    int mtp_ring = 0;   // Q4E_MTP_WINDOW: cells of the MTP draft layer's K/V ring (0: linear, the whole context)
    bool mtp_wanted = false;   // the MTP layer is loaded for drafting (serve --spec > 0 / Q4E_MTP > 0)
    bool dense_token = false;// Q4E_WIN=0: the dense token graph (k_attn_dec2)
    bool tail_on = false;      // track the last target residual row a slot has (for the MTP pair at a prompt's boundary)
    bool target_mh = false;    // the last window folded: the target residual rows are in m_h (w_res is the MTP layer's scratch)
    std::vector<int> tail_pos; // slot s's tail row is the residual at tail_pos[s] - 1 (tail_h + s * D)
    int ck_tail_pos = -1;      // the device checkpoint's tail row position (tail_ck)
    void alloc_kv() {
        size_t fr = SIZE_MAX;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(kv_int8_set_device());   // the K/V row layout on this card (Q4E_KV_INT8)
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        int na = 0, ni = 0;
        for (Layer* L : layers_with_attn(k[0])) na += 1, ni += L->idx_k.d != nullptr;
        const bool mtp_attn = k[0].mtp.attn;
        const bool mtp_idx = mtp_attn && k[0].mtp.idx_k.d != nullptr;
        tail_on = mtp_wanted && mtp_attn;
        int ring = 0;
        {
            const char* envw = std::getenv("Q4E_MTP_WINDOW");
            const long long w = env_int64("Q4E_MTP_WINDOW", 32768, 0, CTX_MAX);
            if (w != 0) {
                if (w < 4096 || (w & (w - 1)) != 0)
                    throw std::runtime_error("q4e: Q4E_MTP_WINDOW must be 0 or a power of two >= 4096 (got " + std::to_string(w) + ")");
                if (w < MAXPOS) {   // w >= MAXPOS: the whole context, linear
                    // The ring is only allocated for an active drafter that can use it: drafting off, no MTP layer, no indexer or
                    // QSA off disable the default; an explicit Q4E_MTP_WINDOW with drafting on but an unsupported layer is rejected.
                    if (!mtp_wanted || !mtp_attn) {
                        ring = 0;
                    } else if (!mtp_idx) {
                        if (envw) throw std::runtime_error("q4e: Q4E_MTP_WINDOW needs the MTP layer's QSA indexer");
                    } else if (off("qsa") || off("attn3")) {
                        if (envw) throw std::runtime_error("q4e: Q4E_MTP_WINDOW needs QSA's window attention (not Q4E_OFF=qsa/attn3)");
                    } else {
                        ring = (int) w;
                    }
                }
            }
            if (ring && dense_token)
                throw std::runtime_error("q4e: Q4E_MTP_WINDOW needs the window graphs (not Q4E_WIN=0)");
        }
        mtp_ring = ring;
        for (auto& kc : k) kc.mtp.kt.ring = ring;
        const int na_other = na - (mtp_attn ? 1 : 0);
        const int ni_other = ni - (mtp_idx ? 1 : 0);
        const size_t rowb = 2 * kv_row_bytes_h();   // K and V rows a position, a layer
        const size_t per_other = rowb * (size_t) na_other;
        // Q4E_MTP_WINDOW: a ring has 2 * ring position cells and ring / 2 pooled blocks (ring_pos_cell / ring_blk_cell)
        const size_t mtp_pool_b = mtp_idx ? (ring ? (size_t) (ring / 2) * IDX_D * 2 : ((size_t) (MAXPOS / 4) + 1) * IDX_D * 2) : 0;
        const size_t pool_base = (size_t) (MAXPOS / 4) * IDX_D * 2 * (size_t) ni_other + mtp_pool_b;
        // the extra slots' room (Engine::slot_bytes, with 48 MB for the recurrent states); fewer slots when the cache would be smaller
        // than Q4E_KV_MIN_CACHE positions (65536) with them
        auto slot_b = [&](int c) {
            const size_t mrows = mtp_attn ? (ring ? std::min((size_t) 2 * ring, (size_t) c + 1) : (size_t) c + 1) : 0;
            const size_t mblocks = mtp_idx ? (ring ? std::min((size_t) (ring / 2), (size_t) (c / 4 + 1)) : (size_t) (c / 4 + 1)) : 0;
            return (size_t) c * per_other + (size_t) (c / 4) * IDX_D * 2 * (size_t) ni_other + mrows * rowb + mblocks * IDX_D * 2 +
                   (VISION ? (size_t) c * 3 * 4 : 0) + (48u << 20);
        };
        const long minc = (long) env_int64("Q4E_KV_MIN_CACHE", 65536, 0, CTX_MAX);
        const size_t keep = env_mib("Q4E_KV_KEEP_MIB", 1500);
        // two tiers: room for the reader of 4096 too (Q4E_KV_KEEP_TIER_MIB, 2000; 5 Dec: at 529k the read's copies from host memory
        // were ~0.38 ms a token with halves of 1024)
        const size_t kt = env_mib("Q4E_KV_KEEP_TIER_MIB", 2000);
        // the MTP ring's rows stay on the cards in both tiers; without a ring its cache rows follow the other layers' (cap) plus one
        const size_t mtp_fixed = (mtp_attn && ring) ? (size_t) (2 * ring) * rowb : 0;
        // the ring's device snapshot with the checkpoints (save_ckpt): K and V, raw keys, pooled keys
        const size_t mtp_ck = (mtp_attn && ring) ? mtp_fixed + (mtp_idx ? ((size_t) (2 * ring) + (size_t) (ring / 2)) * IDX_D * 2 : 0) : 0;
        const size_t mtp_row0 = (mtp_attn && !ring) ? rowb : 0;
        const size_t per_all = per_other + ((mtp_attn && !ring) ? rowb : 0);
        long cap = 0;
        size_t slots = 0;
        auto fit_cap = [&](size_t budget) -> long {
            const size_t used = pool_base + slots + mtp_fixed + mtp_ck + mtp_row0 + budget;
            if (fr <= used || per_all == 0) return 0;
            return (long) std::min<size_t>((fr - used) / per_all, (size_t) CTX_MAX);
        };
        for (;;) {   // (the last extra slot goes first)
            slots = 0;
            for (int s = 1; s < KV_SLOTS; ++s) slots += slot_b(std::min(slot_ctx_of(KV_SLOT_CTXS, s), MAXPOS));
            cap = fit_cap(keep);
            if (cap < MAXPOS) cap = fit_cap(kt);
            if (cap >= std::min<long>(minc, MAXPOS) || KV_SLOTS <= 1) break;
            --KV_SLOTS;
        }
        if (KV_SLOTS > 1 || cap < MAXPOS)
            std::fprintf(stderr, "q4e: K/V: %.2f GB free on the cards, %.2f GB pooled keys, %d slots (%.2f GB the extra ones beside slot 0), %.2f GB kept\n",
                         fr / 1e9, pool_base / 1e9, KV_SLOTS, slots / 1e9, (cap < MAXPOS ? kt : keep) / 1e9);
        cap = std::min(cap, (long) env_int64("Q4E_KV_CACHE", cap, 0, CTX_MAX));
        cap = cap / 4 * 4;
        kv_tier = cap < MAXPOS;
        kv_cache = kv_tier ? (int) cap : MAXPOS;
        // the threshold with the real prompt chunk (Q4E_PF_CHUNK, 256..8192; 4096 by default as before; 12 Dec: in every build, as the
        // titan build had it, so UD-Q5_K_XL's small cache with chunks of 1024 is allowed)
        const int pfc = env_int("Q4E_PF_CHUNK", 4096, 256, 8192);
        // Q4E_MTP_WINDOW: a prompt chunk's pairs are written by one k_idx_kp launch, its pooled blocks 2 * ring / 4 apart sharing a
        // ring cell (ring / 2 cells); a chunk of 2 * ring - 2 or more positions could race two blocks of the ring's live window
        // (a deliberately conservative bound: it may reject a chunk size that would still fit)
        const char* pfe = std::getenv("Q4E_PF");
        const bool pf_on = !(pfe && std::string(pfe) == "0");
        if (ring && pf_on && pfc >= 2 * ring - 2)
            throw std::runtime_error("q4e: Q4E_MTP_WINDOW " + std::to_string(ring) + " is too small for prompt chunks of " +
                                     std::to_string(pfc) + " (need Q4E_PF_CHUNK < " + std::to_string(2 * ring - 2) + ")");
        if (kv_tier && cap < 4 * (KV_MISS + pfc))
            throw std::runtime_error("q4e: room on the cards for " + std::to_string(cap) + " positions of K/V only (--max-context " +
                                     std::to_string(MAXPOS) + ")");
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (kv_tier) CK(cudaMalloc(&kc.kv_idn, 4));
            for (Layer* L : layers_with_attn(kc)) {
                const bool is_mtp = L == &kc.mtp;
                const bool mring = is_mtp && ring != 0;
                const size_t kv_rows = mring ? (size_t) (2 * ring) : (size_t) kv_cache + (is_mtp ? 1 : 0);
                const size_t max_rows = mring ? (size_t) (2 * ring) : (size_t) MAXPOS + (is_mtp ? 1 : 0);
                const size_t max_blocks = mring ? (size_t) (ring / 2) : (size_t) (MAXPOS / 4) + (is_mtp ? 1 : 0);
                L->Kc = halloc(kv_rows * kv_row_hs());
                L->Vc = halloc(kv_rows * kv_row_hs());
                if (L->idx_k.d) {
                    L->Kraw = hmapped(max_rows * IDX_D);
                    L->Kpool = halloc(max_blocks * IDX_D);
                }
                if (mring || !kv_tier) continue;
                KvTier& t = L->kt;
                t.Kh = hmapped(max_rows * kv_row_hs());
                t.Vh = hmapped(max_rows * kv_row_hs());
                t.cb = kv_cache / 4;
                t.idn = kc.kv_idn;
                CK(cudaMalloc(&t.bt, max_blocks * 4));
                CK(cudaMalloc(&t.own, (size_t) t.cb * 4));
                CK(cudaMalloc(&t.hand, 4));
                CK(cudaMalloc(&t.ref, (size_t) t.cb));
                k_kv_ident<<<256, 256>>>(t, (int) max_blocks);   // the identity (an empty conversation)
                // the fill's copies by k_kv_copy, a grid of 16-byte loads (Q4E_KV_COPY=0: k_kv_fill's own block copies them)
                static const bool kvc = [] { const char* e = std::getenv("Q4E_KV_COPY"); return !(e && std::string(e) == "0"); }();
                if (kvc) CK(cudaMalloc(&t.fl, (size_t) (1 + 2 * KV_MISS) * 4));
            }
            if (ring) dev_malloc((void**) &kc.ring_ck, mtp_ck, "MTP ring checkpoint");
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaDeviceSynchronize());
        }
        std::fprintf(stderr, "q4e: K/V for %d positions (%d layers): %s\n", MAXPOS, na,
                     kv_tier ? ("in host memory, a cache of " + std::to_string(kv_cache) + " on the cards").c_str() : "on the cards");
        if (ring)
            std::fprintf(stderr, "q4e: MTP ring: window %d positions (%d cells, %d pooled blocks), %.1f MB K+V and %.1f MB pooled keys a card\n",
                         ring, 2 * ring, ring / 2, 2.0 * (2 * ring) * kv_row_bytes_h() / 1e6, (double) (ring / 2) * IDX_D * 2 / 1e6);
        if (kv_int8())
            std::fprintf(stderr, "q4e: K/V int8 (blocks of 32, %zu bytes a row, %zu bytes a position a layer)\n", kv_row_bytes_h(),
                         2 * kv_row_bytes_h());
    }
    // two tiers (6 Dec): the caches the identity again (KvTier::idn) for a conversation of npos positions, its rows copied from host
    // memory into their own blocks' slots; false (nothing done) without two tiers or when the conversation outgrew the cache
    bool kv_reident(int npos) {
        if (!kv_tier || npos > kv_cache) return false;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (Layer* L : layers_with_attn(kc)) {
                const bool is_mtp = L == &kc.mtp;
                if (is_mtp && mtp_ring) continue;   // the draft layer's ring is not in the two tiers
                const int rows = npos + (is_mtp ? 1 : 0);
                if (npos > 0) {
                    // the cache holds positions 0 .. kv_cache - 1; the MTP layer's allocation has one more row (kv_cache)
                    const int copy_rows = std::min(rows, kv_cache + (is_mtp ? 1 : 0));
                    const size_t nbytes = (size_t) copy_rows * kv_row_bytes_h();
                    CK(cudaMemcpyAsync(L->Kc, L->kt.Kh, nbytes, cudaMemcpyHostToDevice, kc.st));
                    CK(cudaMemcpyAsync(L->Vc, L->kt.Vh, nbytes, cudaMemcpyHostToDevice, kc.st));
                }
                k_kv_ident<<<256, 256, 0, kc.st>>>(L->kt, MAXPOS / 4 + (is_mtp ? 1 : 0));
            }
        }
        sync();
        return true;
    }
    // two tiers: every block in host memory only, the cache empty (a conversation longer than the cache came in)
    void kv_empty() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (Layer* L : layers_with_attn(kc)) {
                const KvTier& t = L->kt;
                if (!t.bt) continue;
                const size_t nb = (size_t) (MAXPOS / 4) + (L == &kc.mtp ? 1 : 0);
                CK(cudaMemsetAsync(t.bt, 0xFF, nb * 4, kc.st));
                CK(cudaMemsetAsync(t.own, 0xFF, (size_t) t.cb * 4, kc.st));
                CK(cudaMemsetAsync(t.ref, 0, (size_t) t.cb, kc.st));
                CK(cudaMemsetAsync(t.hand, 0, 4, kc.st));
            }
            if (kc.kv_idn) CK(cudaMemsetAsync(kc.kv_idn, 0, 4, kc.st));
        }
    }
    // two tiers: the caches still the identity (a sync)
    bool kv_ident() {
        if (!kv_tier) return false;
        sync();
        bool ok = true;
        for (auto& kc : k) {
            if (!kc.kv_idn) {
                ok = false;
                continue;
            }
            int v = 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(&v, kc.kv_idn, 4, cudaMemcpyDeviceToHost));
            ok = ok && v != 0;
        }
        return ok;
    }
    // the window's misses filled before its attention (Q4E_KV_FIRST=0: after it, as before 5 Dec)
    static bool kv_first() {
        static const bool v = [] { const char* e = std::getenv("Q4E_KV_FIRST"); return !(e && std::string(e) == "0"); }();
        return v;
    }
    // blocks k_kv_fill copies into the cache a window and layer at most (Q4E_KV_FILL; up to KV_MISS): KV_MISS when the fill runs
    // before the attention (the attention would read them from host memory anyway), 256 after it
    static int kv_fill_max() {
        static const int v = [] {
            const char* e = std::getenv("Q4E_KV_FILL");
            return std::min(KV_MISS, e ? std::atoi(e) : kv_first() ? KV_MISS : 256);
        }();
        return v;
    }
    static std::vector<Layer*> layers_with_attn(Card& kc) {
        std::vector<Layer*> v;
        for (auto& L : kc.L)
            if (L.attn) v.push_back(&L);
        if (kc.mtp.attn) v.push_back(&kc.mtp);
        return v;
    }
    void setup_exchange() {
        const size_t sb = (size_t) XR * TMAX * N * 4;   // a window's partials (the single-token kernels use the first N of a slot)
        if (p2p && pf::g_p2pchk.status > 0) {   // the child's check (pf::p2p_check) found peer access unusable: not even turned on here
            p2p = false;
            std::fprintf(stderr, "q4e: no P2P (%s): exchanges through host memory\n", pf::g_p2pchk.why.c_str());
        }
        if (p2p) {   // card to card only where each card can reach the other's memory; else through host memory (the same bits)
            int a = 0, b = 0;
            CK(cudaDeviceCanAccessPeer(&a, k[0].dev, k[1].dev));
            CK(cudaDeviceCanAccessPeer(&b, k[1].dev, k[0].dev));
            const char* xm = std::getenv("Q4E_XCHG");
            const bool keep = xm && std::string(xm) == "p2p";   // Q4E_XCHG=p2p: card to card even when slower than host memory
            const pf::P2PCheck& chk = pf::g_p2pchk;
            if (a && b && !keep && chk.status == 0 && chk.host_us > 0 && chk.p2p_us > 1.25 * chk.host_us + 1.0) {
                p2p = false;
                std::fprintf(stderr, "q4e: P2P works but is slower than host memory here (a round trip %.2f against %.2f us): exchanges "
                                     "through host memory (Q4E_XCHG=p2p keeps P2P)\n", chk.p2p_us, chk.host_us);
            } else if (!a || !b) {
                p2p = false;
                std::fprintf(stderr, "q4e: the cards cannot reach each other's memory (no P2P): exchanges through host memory\n");
            } else if (!pf::p2p_probe(k[0].dev, k[1].dev)) {
                p2p = false;
                std::fprintf(stderr, "q4e: the cards report P2P but a test copy between them came back as zeros: exchanges through host "
                                     "memory (with an Intel IOMMU translating DMA, iommu=pt on the kernel command line usually fixes P2P)\n");
            }
        }
        if (!p2p) {
            // one mapped block: card 0's slots, card 1's slots, the two counters (each on its own 128 bytes)
            uint8_t* h;
            CK(cudaHostAlloc((void**) &h, 2 * sb + 256, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(h, 0, 2 * sb + 256);
            {   // the 8-byte words' slots: card 0's, card 1's
                const size_t s8 = (size_t) XR * TMAX * N * 8;
                uint8_t* h8;
                CK(cudaHostAlloc((void**) &h8, 2 * s8, cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset(h8, 0, 2 * s8);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(k[c].dev));
                    uint8_t* dp8;
                    CK(cudaHostGetDevicePointer((void**) &dp8, h8, 0));
                    k[c].x_slot8 = (unsigned long long*) (dp8 + c * s8);
                    k[c].r_slot8 = (unsigned long long*) (dp8 + (1 - c) * s8);
                }
            }
            for (int c = 0; c < 2; ++c) {
                CK(cudaSetDevice(k[c].dev));
                uint8_t* dp;
                CK(cudaHostGetDevicePointer((void**) &dp, h, 0));
                k[c].x_slot = (float*) (dp + c * sb);
                k[c].x_flag = (volatile unsigned*) (dp + 2 * sb + 128 * c);
                k[c].r_slot = (float*) (dp + (1 - c) * sb);
                k[c].r_flag = (volatile unsigned*) (dp + 2 * sb + 128 * (1 - c));
            }
            {   // the fold's argmax rows (13 Dec): each card's in mapped host memory, which the other card writes and it reads, as the
                // 8-byte words' slots above (before, the fold ran only card to card: without P2P the MTP layer ran after each window,
                // a host step between them; Q4E_FOLD=0 still turns the fold off)
                const size_t fb = (size_t) XR * TMAX * 2 * 8;
                uint8_t* hf;
                CK(cudaHostAlloc((void**) &hf, 2 * fb, cudaHostAllocMapped | cudaHostAllocPortable));
                std::memset(hf, 0, 2 * fb);
                for (int c = 0; c < 2; ++c) {
                    CK(cudaSetDevice(k[c].dev));
                    uint8_t* dp;
                    CK(cudaHostGetDevicePointer((void**) &dp, hf, 0));
                    k[c].f_own = (unsigned long long*) (dp + c * fb);
                    k[c].f_peer = (unsigned long long*) (dp + (1 - c) * fb);
                }
            }
            return;
        }
        // p2p: each card's receive slots and counter in its own memory; the other card writes there (and the 8-byte words' slots)
        float* rs[2];
        unsigned* rf[2];
        unsigned long long* r8[2];
        for (int c = 0; c < 2; ++c) {
            CK(cudaSetDevice(k[c].dev));
            {   // p2p_probe may have turned it on already
                const cudaError_t pe = cudaDeviceEnablePeerAccess(k[1 - c].dev, 0);
                if (pe != cudaErrorPeerAccessAlreadyEnabled) CK(pe);
                cudaGetLastError();
            }
            CK(cudaMalloc(&rs[c], sb));
            CK(cudaMalloc(&rf[c], 128));
            CK(cudaMemset(rf[c], 0, 128));
            CK(cudaMalloc(&r8[c], (size_t) XR * TMAX * N * 8));
            CK(cudaMemset(r8[c], 0, (size_t) XR * TMAX * N * 8));
        }
        for (int c = 0; c < 2; ++c) {
            k[c].x_slot8 = r8[1 - c];
            k[c].r_slot8 = r8[c];
        }
        for (int c = 0; c < 2; ++c) {
            k[c].x_slot = rs[1 - c];
            k[c].x_flag = rf[1 - c];
            k[c].r_slot = rs[c];
            k[c].r_flag = rf[c];
            k[c].f_peer = k[1 - c].f_own;   // the fold's argmax rows go straight to the other card
        }
    }

    // a checkpoint of the recurrent states (GDN S and conv, PLE's history) and the MTP draft layer's ring after ck_pos tokens: a
    // request that repeats or extends the conversation up to there reads on from it (the target's K/V rows are kept by position
    // anyway; the ring's cells alias positions and must be restored with the checkpoint)
    int ck_pos = -1;
    template <class F>
    void each_state(Card& kc, F f) {
        size_t o = 0;
        for (auto& L : kc.L) {
            if (L.conv_st) f(L.conv_st, o, (size_t) 3 * 4096), o += (size_t) 3 * 4096;
            if (L.S) f(L.S, o, (size_t) 16 * HS * HS), o += (size_t) 16 * HS * HS;
            if (L.ple_hist) f(L.ple_hist, o, (size_t) 9 * D), o += (size_t) 9 * D;
        }
    }
    // the MTP draft layer's ring (K and V cells, raw keys, pooled keys) of card kc: f(ptr, offset in the snapshot, bytes)
    template <class F>
    void each_ring(Card& kc, F f) {
        Layer& L = kc.mtp;
        if (!L.kt.ring || !L.Kc) return;
        const size_t cells = (size_t) 2 * L.kt.ring;
        const size_t kb = cells * kv_row_bytes_h();
        size_t o = 0;
        f((void*) L.Kc, o, kb), o += kb;
        f((void*) L.Vc, o, kb), o += kb;
        if (L.Kraw) {
            const size_t rb = cells * IDX_D * 2;
            f((void*) L.Kraw, o, rb), o += rb;
        }
        if (L.Kpool) {
            const size_t pb = (size_t) (L.kt.ring / 2) * IDX_D * 2;
            f((void*) L.Kpool, o, pb), o += pb;
        }
    }
    void set_tail_pos(int s, int pos) {
        if ((int) tail_pos.size() <= s) tail_pos.resize((size_t) s + 1, 0);
        tail_pos[(size_t) s] = pos;
    }
    // slot s's last target residual row (of the token at pos - 1) is src's row; queued on the cards' streams
    void capture_tail(int s, float* Card::*src, int row, int pos) {
        if (!tail_on) return;
        set_tail_pos(s, pos);
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.tail_h + (size_t) s * D, kc.*src + (size_t) row * D, (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
    }
    // the same from the prompt reader's device pointers (a card's residual row is src[card])
    void set_tail(int s, const float* const src[2], int pos) {
        if (!tail_on) return;
        set_tail_pos(s, pos);
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.tail_h + (size_t) s * D, src[kc.c], (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
    }
    // the checkpoint's room (~33 MB a card) is taken at load, before alloc_kv gives the rest to the K/V (13 Dec, issue #56: taken at
    // the end of the first prompt read it found no room on a card the K/V and the slots had filled; Q4E_CKP_LOAD=0: at first use)
    void alloc_ckpt() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (kc.ck) continue;
            size_t n = 0;
            each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
            kc.ck = dalloc(n);
        }
    }
    void save_ckpt() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (!kc.ck) {
                size_t n = 0;
                each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
                kc.ck = dalloc(n);
            }
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(kc.ck + o, st, m * 4, cudaMemcpyDeviceToDevice, kc.st)); });
            if (kc.ring_ck)
                each_ring(kc, [&](void* p, size_t o, size_t m) {
                    CK(cudaMemcpyAsync(kc.ring_ck + o, p, m, cudaMemcpyDefault, kc.st));
                });
        }
        ck_tail_pos = -1;
        if (tail_on && !tail_pos.empty() && tail_pos[0] == (int) hist.size() && !hist.empty()) {
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                CK(cudaMemcpyAsync(kc.tail_ck, kc.tail_h, (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
            }
            ck_tail_pos = (int) hist.size();
        }
        ck_pos = (int) hist.size();
    }
    void load_ckpt() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(st, kc.ck + o, m * 4, cudaMemcpyDeviceToDevice, kc.st)); });
            if (kc.ring_ck)
                each_ring(kc, [&](void* p, size_t o, size_t m) {
                    CK(cudaMemcpyAsync(p, kc.ring_ck + o, m, cudaMemcpyDefault, kc.st));
                });
        }
        if (tail_on && ck_tail_pos == ck_pos && ck_pos > 0) {
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                CK(cudaMemcpyAsync(kc.tail_h, kc.tail_ck, (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
            }
            set_tail_pos(0, ck_pos);
        } else set_tail_pos(0, 0);
        hist.resize(ck_pos);
    }
    // checkpoints in page-locked host memory (5 Dec, long contexts): a chunked read leaves one every Q4E_CKP_EVERY (65536) positions
    // (~33 MB a card; the ring snapshot adds ~57 MB a card int8, ~88 MB f16), so a request that shares only the start of a long
    // conversation reads on from the last one before it differs
    struct HostCkpt {
        int pos = 0;
        float* h[2] = {};
        float* th[2] = {};        // the target residual tail row at pos (tail_ck's snapshot)
        uint8_t* r[2] = {};       // the MTP ring snapshot (same bytes as Card::ring_ck)
        int tpos = -1;            // pos with a tail row, -1: none
    };
    std::vector<HostCkpt> hck;
    static int ckp_every() {
        static const int v = [] { const char* e = std::getenv("Q4E_CKP_EVERY"); return e ? std::atoi(e) : 65536; }();
        return v;
    }
    // queued on each card's stream: the states as they are when the stream gets there (after hist.size() tokens)
    void save_hckpt() {
        HostCkpt c;
        c.pos = (int) hist.size();
        for (int i = 0; i < 2; ++i) {
            Card& kc = k[i];
            CK(cudaSetDevice(kc.dev));
            size_t n = 0;
            each_state(kc, [&](float*, size_t o, size_t m) { n = o + m; });
            CK(cudaHostAlloc(&c.h[i], n * 4, cudaHostAllocPortable));
            each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(c.h[i] + o, st, m * 4, cudaMemcpyDeviceToHost, kc.st)); });
            size_t rb = 0;
            each_ring(kc, [&](void*, size_t o, size_t m) { rb = std::max(rb, o + m); });
            if (rb) {
                CK(cudaHostAlloc(&c.r[i], rb, cudaHostAllocPortable));
                each_ring(kc, [&](void* p, size_t o, size_t m) {
                    // every ring pointer is a device pointer (Kraw's is the device alias of its mapped host allocation):
                    // explicit D2H keeps the copy stream-ordered behind the chunk's GPU writes (Default sees H2H and
                    // performs a host copy that is not ordered against the still-running chunk)
                    CK(cudaMemcpyAsync(c.r[i] + o, p, m, cudaMemcpyDeviceToHost, kc.st));
                });
            }
            if (tail_on && !tail_pos.empty() && tail_pos[0] == c.pos && c.pos > 0) {
                CK(cudaHostAlloc(&c.th[i], (size_t) D * 4, cudaHostAllocPortable));
                CK(cudaMemcpyAsync(c.th[i], kc.tail_h, (size_t) D * 4, cudaMemcpyDeviceToHost, kc.st));
                c.tpos = c.pos;
            }
        }
        hck.push_back(c);
    }
    // drop the host checkpoints past position p
    void drop_hckpt(int p) {
        if (hck.empty() || hck.back().pos <= p) return;
        sync();
        while (!hck.empty() && hck.back().pos > p) {
            for (float* h : hck.back().h) CK(cudaFreeHost(h));
            for (float* h : hck.back().th)
                if (h) CK(cudaFreeHost(h));
            for (uint8_t* r : hck.back().r)
                if (r) CK(cudaFreeHost(r));
            hck.pop_back();
        }
    }
    // the latest checkpoint at or before p, as load_best_ckpt would go back to it (0: none), without going there
    int best_ckpt(int p) const {
        int best = ck_pos >= 0 && ck_pos <= p ? ck_pos : 0;
        for (const auto& c : hck)
            if (c.pos <= p && c.pos > best) best = c.pos;
        return best;
    }
    // back to the latest checkpoint at or before p (the device's before the last prompt token, or a host one); its position, -1: none
    int load_best_ckpt(int p) {
        int best = ck_pos >= 0 && ck_pos <= p ? ck_pos : -1;
        const HostCkpt* hb = nullptr;
        for (const auto& c : hck)
            if (c.pos <= p && c.pos > best) best = c.pos, hb = &c;
        if (best < 0) return -1;
        if (kv_tier && !kv_ident()) kv_reident(best);   // a shorter conversation goes on: the identity back if it fits the cache
        if (hb) {
            for (int i = 0; i < 2; ++i) {
                Card& kc = k[i];
                CK(cudaSetDevice(kc.dev));
                each_state(kc, [&](float* st, size_t o, size_t m) { CK(cudaMemcpyAsync(st, hb->h[i] + o, m * 4, cudaMemcpyHostToDevice, kc.st)); });
                if (hb->r[i])
                    each_ring(kc, [&](void* p, size_t o, size_t m) {
                        // explicit H2D for the same reason as save_hckpt: p is a device pointer (Kraw's mapped alias)
                        CK(cudaMemcpyAsync(p, hb->r[i] + o, m, cudaMemcpyHostToDevice, kc.st));
                    });
                if (hb->tpos == best && best > 0)
                    CK(cudaMemcpyAsync(kc.tail_h, hb->th[i], (size_t) D * 4, cudaMemcpyHostToDevice, kc.st));
            }
            set_tail_pos(0, hb->tpos == best && best > 0 ? best : 0);
            hist.resize(best);
            if (ck_pos > best) ck_pos = -1;
        } else {
            load_ckpt();
        }
        drop_hckpt(best);
        return best;
    }
    // extra slot s (not 0) empty: its tokens and recurrent states (K/V rows are written before they are read)
    void reset_slot(int s) {
        if (s == 0) throw std::runtime_error("q4e: reset_slot is for the extra slots");
        slot_hist(s).clear();
        set_slot_images(s, {});
        if (s < (int) tail_pos.size()) tail_pos[(size_t) s] = 0;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            const Card::Slot& S = kc.slots[(size_t) s];
            for (size_t l = 0; l < S.S.size(); ++l) {
                if (S.S[l]) CK(cudaMemsetAsync(S.S[l], 0, (size_t) 16 * HS * HS * 4, kc.st));
                if (S.conv[l]) CK(cudaMemsetAsync(S.conv[l], 0, (size_t) 3 * 4096 * 4, kc.st));
                if (S.ple[l]) CK(cudaMemsetAsync(S.ple[l], 0, (size_t) 9 * D * 4, kc.st));
            }
        }
        sync();
    }
    // slot 0 holds another conversation now (Engine::copy_slot into it): its checkpoints are not of it
    void adopted() {
        ck_pos = -1;
        ck_tail_pos = -1;
        drop_hckpt(-1);
    }
    void reset() {
        hist.clear();
        set_slot_images(0, {});
        ck_pos = -1;
        ck_tail_pos = -1;
        set_tail_pos(0, 0);
        drop_hckpt(-1);
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            for (auto& L : kc.L) {
                if (L.conv_st) CK(cudaMemset(L.conv_st, 0, (size_t) 3 * 4096 * 4));
                if (L.S) CK(cudaMemset(L.S, 0, (size_t) 16 * HS * HS * 4));
                if (L.ple_hist) CK(cudaMemset(L.ple_hist, 0, (size_t) 9 * D * 4));
            }
        }
        if (kv_tier && !kv_ident()) kv_reident(0);
    }

    // this card's partial sum -> card 0's + card 1's in full
    static void exchange(const Card& kc) {
        k_put<<<1, 256, 0, kc.st>>>(kc.part, kc.x_slot, kc.x_flag, kc.cnt);
        k_get<<<1, 1024, 0, kc.st>>>(kc.part, kc.r_slot, kc.r_flag, kc.cnt, kc.full, kc.c);
    }

    // a hyper-connection mixer: res -> xn, mixed (and the inject logits in li[LR..LR+HC) when di has them)
    static void hc_mix(const Card& kc, const float* norm, const Mat& di, const Mat& up) {
        if (di.q8 && up.q8) {   // two kernels (q4e_fast.cuh)
            k_hc_xn<<<D / 256, 256, 0, kc.st>>>(kc.res, norm, kc.sqp, kc.xn, kc.rs, EPS);
            k_hc1g<<<(di.nrows + 1) / 2, 256, 0, kc.st>>>(kc.xn, di.q8, di.q8d, kc.li, di.nrows);
            mark(kc, "hc1");
            k_hc2<<<N / 8, 256, 0, kc.st>>>(kc.res, norm, kc.rs, kc.li, up.q8, up.q8d, kc.mixed);
            return;
        }
        k_rms<<<HC, 256, 0, kc.st>>>(kc.res, norm, kc.xn, N, N, EPS);
        mv(kc, di, kc.xn, kc.li, 1.f / HC);
        k_hc_lo<<<1, LR, 0, kc.st>>>(kc.li, kc.lo);
        mv(kc, up, kc.lo, kc.gate);
        k_hc_mixed<<<N / 256, 256, 0, kc.st>>>(kc.xn, kc.gate, kc.mixed);
    }

    // one card's token in parts: 0 the embedding (emb, ple_emb, d_pos already there), 1 + 2 il layer il's token mixer and its
    // exchange, 2 + 2 il its MoE and exchange, NPART - 1 the head (the half's logits and argmax). Without graphs the host puts the
    // two cards' parts in turn: a card's queue of launches is not deep enough for a whole token ahead of the other's.
    static constexpr int NPART = 2 * NL + 2;
    static void enqueue(const Card& kc) {
        for (int p = 0; p < NPART; ++p) enqueue_part(kc, p);
    }
    static void enqueue_part(const Card& kc, int p) {
        if (p == 0) {
            mark(kc, "start");
            k_res_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.emb, kc.sqp);
            return;
        }
        if (p == NPART - 1) {
            hc_mix(kc, kc.head_norm, kc.head_down, kc.head_up);
            mark(kc, "hc_mix");
            mv(kc, kc.out, kc.mixed, kc.logits);
            k_argmax<<<1, 1024, 0, kc.st>>>(kc.logits, VOCAB / 2, kc.c * (VOCAB / 2), kc.am);
            mark(kc, "head");
            return;
        }
        const int il = (p - 1) / 2;
        const Layer& L = kc.L[il];
        if ((p - 1) % 2 == 0) {
            if (L.ple) {
                mv(kc, L.ple_key, kc.ple_emb, kc.ple_k);
                mv(kc, L.ple_value, kc.ple_emb, kc.ple_v);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.ple_k, L.ple_nk, kc.ple_kn, N, N, EPS);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.res, L.ple_nq, kc.ple_qn, N, N, EPS);
                k_ple_gate<<<HC, 256, 0, kc.st>>>(kc.ple_kn, kc.ple_qn, kc.ple_v, kc.ple_g);
                k_rms<<<HC, 256, 0, kc.st>>>(kc.ple_g, L.ple_nc, kc.ple_gn, N, N, EPS);
                k_ple_conv<<<D / 256, 256, 0, kc.st>>>(kc.ple_gn, L.ple_conv, L.ple_hist, kc.ple_g, kc.res);
                k_res_part<<<D / 256, 256, 0, kc.st>>>(kc.res, nullptr, kc.sqp);
            }
            mark(kc, "init_ple");
            hc_mix(kc, L.hca_norm, L.hca_di, L.hca_up);
            mark(kc, "hc_mix");
            if (!L.attn) {
                mv(kc, L.qkvzba, kc.mixed, kc.qkvz_y);   // q 1024 | k 1024 | v 2048 | z 2048 | beta 16 | alpha 16
                mark(kc, "gdn_in");
                k_gdn_conv_l2<<<32, 128, 0, kc.st>>>(kc.qkvz_y, L.conv_w, L.conv_st, kc.conv_y, EPS);
                k_gdn_core<<<16, 128, 0, kc.st>>>(L.S, kc.conv_y, kc.conv_y + 1024, kc.conv_y + 2048, kc.qkvz_y + 6144, L.dt_bias, L.ssm_a,
                                                  L.ssm_norm, kc.qkvz_y + 4096, kc.gdn_o, 16, EPS);
                mark(kc, "gdn_core");
                mv(kc, L.ssm_out, kc.gdn_o, kc.part);
                mark(kc, "gdn_out");
            } else {
                mv(kc, L.wqkv, kc.mixed, kc.qf);   // [q | gate] x 8 | k | v
                k_attn_prep<<<9, 256, 0, kc.st>>>(kc.qf, L.q_norm, L.k_norm, L.Kc, L.Vc, kc.d_pos, ROPE_BASE, EPS);
                k_attn_dec2<<<8, 256, 0, kc.st>>>(kc.qf, L.Kc, L.Vc, kc.d_pos, DENSE_MAX, 1.f / 16.f, kc.att_sc, kc.att);
                mv(kc, L.wo, kc.att, kc.part);
                mark(kc, "attn");
            }
            exchange(kc);
            mark(kc, "xchg");
            k_combine_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.full, kc.li + LR, kc.sqp);
        } else {
            hc_mix(kc, L.hcf_norm, L.hcf_di, L.hcf_up);
            mark(kc, "hc_mix");
            mv(kc, L.router, kc.mixed, kc.rlog);
            k_route3<<<1, 32, 0, kc.st>>>(kc.rlog, NEXP + 1, kc.sel, kc.wsel);
            mark(kc, "route");
            dispatch_exp(L.gu_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY))
                    k_moe_gu2<TY><<<blocks_for(TOPK * FFH, 2), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.sel, kc.mixed, kc.moe_h, FFH,
                                                                                TOPK, 2);
                else
                    k_moe_gu<TY><<<(TOPK * FFH + 7) / 8, 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.sel, kc.mixed, kc.moe_h, FFH,
                                                                          TOPK);
            });
            mark(kc, "moe_gu");
            CK(cudaMemsetAsync(kc.part, 0, N * 4, kc.st));
            dispatch_dn(L.d_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY))
                    k_moe_down2<TY><<<blocks_for(N, 2), 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.sel, kc.wsel, kc.moe_h, kc.part, 2);
                else
                    k_moe_down<TY><<<N / 8, 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.sel, kc.wsel, kc.moe_h, kc.part, FFH, TOPK);
            });
            mark(kc, "moe_down");
            if (L.sh_gate.q8 && L.sh_up.q8 && L.sh_down.q8) {
                k_sh_gu<<<FFH / 8, 256, 0, kc.st>>>(L.sh_gate.q8, L.sh_gate.q8d, L.sh_up.q8, L.sh_up.q8d, kc.mixed, kc.sh_h, FFH);
                k_mv_q8_gated<<<N / 8, 256, FFH * 4, kc.st>>>(L.sh_down.q8, L.sh_down.q8d, FFH, kc.sh_h, kc.part, N, kc.rlog + NEXP);
            } else {
                mv(kc, L.sh_gate, kc.mixed, kc.sh_a);
                mv(kc, L.sh_up, kc.mixed, kc.sh_b);
                k_swiglu<<<1, FFH, 0, kc.st>>>(kc.sh_a, kc.sh_b, kc.sh_h, FFH);
                mv(kc, L.sh_down, kc.sh_h, kc.sh_y);
                k_add_gated<<<N / 256, 256, 0, kc.st>>>(kc.part, kc.sh_y, kc.rlog + NEXP, N);
            }
            mark(kc, "shared");
            exchange(kc);
            mark(kc, "xchg");
            k_combine_part<<<D / 256, 256, 0, kc.st>>>(kc.res, kc.full, kc.li + LR, kc.sqp);
        }
    }


    // ---------------------------------------------------------------- the window: up to TMAX tokens at once (q4e_win.cuh)
    static inline bool s_side = false;   // gq8 launches on the card's second stream
    static inline bool s_side3 = false;  // bf32 launches on the card's third stream (Q4E_ON=idxpar)
    static inline int s_T = 0;   // capturing the graph of windows of exactly s_T tokens (1..TS); 0: the graph of any T <= TMAX
    static inline bool s_long = false;   // capturing the graphs of windows that reach QSA_LONG (the indexer's q and selection in)
    static inline int s_multi = 0;       // capturing a window of several conversations (its layout in the card's d_mt; 0: one)
    static inline bool s_mpos = false;   // ... the MTP layer's (d_mtm)
    static const MTab* mtab(const Card& kc) { return s_mpos ? kc.d_mtm : kc.d_mt; }
    static int nsm() {
        static const int n = [] {
            int v = 0;
            CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0));
            return v;
        }();
        return n;
    }
    template <class K>
    static int occupancy(K kern, int threads, size_t sm) {
        int b = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kern, threads, sm));
        return std::max(b, 1);
    }
    template <class F>
    static void with_T(F f) {
        switch (s_T) {
            case 1: f(std::integral_constant<int, 1>{}); break;
            case 2: f(std::integral_constant<int, 2>{}); break;
            case 3: f(std::integral_constant<int, 3>{}); break;
            case 4: f(std::integral_constant<int, 4>{}); break;
            case 5: f(std::integral_constant<int, 5>{}); break;
            case 6: f(std::integral_constant<int, 6>{}); break;
            case 7: f(std::integral_constant<int, 7>{}); break;
            case 8: f(std::integral_constant<int, 8>{}); break;
            case 9: f(std::integral_constant<int, 9>{}); break;
            case 10: f(std::integral_constant<int, 10>{}); break;
            case 11: f(std::integral_constant<int, 11>{}); break;
            case 12: f(std::integral_constant<int, 12>{}); break;
            case 13: f(std::integral_constant<int, 13>{}); break;
            case 14: f(std::integral_constant<int, 14>{}); break;
            case 15: f(std::integral_constant<int, 15>{}); break;
            case 16: f(std::integral_constant<int, 16>{}); break;
            default: throw std::runtime_error("q4e: no small graph for this window size");
        }
    }
    // with_T for a count n of 1..TS other than the window's
    template <class F>
    static void with_n(int n, F f) {
        const int s = s_T;
        s_T = n;
        with_T(f);
        s_T = s;
    }
    // k_gq8 (mb_bq8.cu, 4 Dec: 1 row a warp, 2 at T = 5; at most the blocks that fit at once, the warps loop)
    template <int T>
    static void gq8(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale, int acc, const float* gs, int gstride) {
        constexpr int RPW = T == 5 ? 2 : 1;
        const size_t sm = (size_t) T * (2048 + 256) * 4;
        if constexpr (T >= 3 && T <= 4) {   // Q4E_ON=gq8r (16 Dec, finding 5): chunk-outer, two rows a warp, packed swizzled X
            if (on("gq8r")) {
                constexpr int RPR = 2, WPB = 12;   // 2 rows a warp, 12 warps a block: two blocks an SM at T 3, 4
                const size_t smr = (size_t) T * 2048 * 4;
                static const int bpsr = occupancy(k_gq8r<RPR, 2048, T, WPB, 2, false>, WPB * 32, smr);
                const int grid = std::min((m.nrows + WPB * RPR - 1) / (WPB * RPR), nsm() * bpsr);
                k_gq8r<RPR, 2048, T, WPB, 2, false><<<grid, WPB * 32, smr, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows,
                                                                                                      scale, acc, gs, gstride);
                return;
            }
        }
        if constexpr (T >= 3) {   // Q4E_ON=gq8w (8 Dec, off by default): blocks of 16 warps (the same rows a warp, the same sums)
            if (on("gq8w")) {
                static const int bps16 = occupancy(k_gq8<RPW, 2048, T, false, 16>, 512, sm);
                const int grid = std::min((m.nrows + 16 * RPW - 1) / (16 * RPW), nsm() * bps16);
                k_gq8<RPW, 2048, T, false, 16><<<grid, 512, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs,
                                                                                         gstride);
                return;
            }
        }
        static const int bps = occupancy(k_gq8<RPW, 2048, T>, 256, sm);
        const int grid = std::min((m.nrows + 8 * RPW - 1) / (8 * RPW), nsm() * bps);
        k_gq8<RPW, 2048, T><<<grid, 256, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs, gstride);
    }
    // gq8 on NG groups of T tokens at once (6 Dec): blocks (x, 1, group), as many of each group's at once as the SMs hold together,
    // so the groups read the same rows at about the same time (from memory once, the others from L2)
    template <int T>
    static void gq8z(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale, int acc, const float* gs, int gstride,
                     int NG) {
        constexpr int RPW = T == 5 ? 2 : 1;
        const size_t sm = (size_t) T * (2048 + 256) * 4;
        if constexpr (T >= 3 && T <= 4) {   // (Q4E_ON=gq8r, as gq8)
            if (on("gq8r")) {
                constexpr int RPR = 2, WPB = 12;
                const size_t smr = (size_t) T * 2048 * 4;
                static const int bpsr = occupancy(k_gq8r<RPR, 2048, T, WPB, 2, true>, WPB * 32, smr);
                const int grid = std::min((m.nrows + WPB * RPR - 1) / (WPB * RPR), std::max(1, nsm() * bpsr / NG));
                k_gq8r<RPR, 2048, T, WPB, 2, true><<<dim3(grid, 1, NG), WPB * 32, smr, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows,
                                                                                                     scale, acc, gs, gstride);
                return;
            }
        }
        if constexpr (T >= 3) {   // (Q4E_ON=gq8w, as gq8)
            if (on("gq8w")) {
                static const int bps16 = occupancy(k_gq8<RPW, 2048, T, true, 16>, 512, sm);
                const int grid = std::min((m.nrows + 16 * RPW - 1) / (16 * RPW), std::max(1, nsm() * bps16 / NG));
                k_gq8<RPW, 2048, T, true, 16><<<dim3(grid, 1, NG), 512, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale,
                                                                                                   acc, gs, gstride);
                return;
            }
        }
        static const int bps = occupancy(k_gq8<RPW, 2048, T, true>, 256, sm);
        const int grid = std::min((m.nrows + 8 * RPW - 1) / (8 * RPW), std::max(1, nsm() * bps / NG));
        k_gq8<RPW, 2048, T, true><<<dim3(grid, 1, NG), 256, sm, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, X, ldx, Y, ldy, m.nrows, scale, acc, gs, gstride);
    }
    // a window of T tokens as NG equal groups of TN <= TG (0: none); else ZN groups of TB (hc_part's largest parts) and one of ZR
    template <int T>
    struct GqZ {
        static constexpr int NG = T % 2 == 0 && T / 2 <= TG ? 2 : T % 3 == 0 && T / 3 <= TG ? 3 : T % 4 == 0 && T / 4 <= TG ? 4 : 0;
        static constexpr int TN = NG ? T / NG : 1;
        static constexpr int NP = (T + TG - 1) / TG, TB = (T + NP - 1) / NP, ZN = T / TB, ZR = T - ZN * TB;
    };
    static void bq8(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy, float scale = 1.f, int acc = 0,
                    const float* gs = nullptr, int gstride = 0) {
        if (!m.q8) throw std::runtime_error("q4e: the window needs Q8_0 here");
        if (s_T && m.ncols == 2048) {
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= TG) {
                    gq8<T>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride);
                } else if (GqZ<T>::NG && T >= envn("Q4E_GQ8Z_MIN", 6) && !off("gq8z")) {   // equal groups in one launch (gq8z; the same sums)
                    gq8z<GqZ<T>::TN>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride, GqZ<T>::NG);
                } else if (!GqZ<T>::NG && GqZ<T>::ZN >= 2 && T >= envn("Q4E_GQ8Z_MIN", 6) && !off("gq8z")) {   // 11, 13, 14: ZN groups at once, then the rest
                    if constexpr (!GqZ<T>::NG && GqZ<T>::ZN >= 2 && GqZ<T>::ZR >= 1) {
                        constexpr int t0 = GqZ<T>::ZN * GqZ<T>::TB;
                        gq8z<GqZ<T>::TB>(kc, m, X, ldx, Y, ldy, scale, acc, gs, gstride, GqZ<T>::ZN);
                        gq8<GqZ<T>::ZR>(kc, m, X + (size_t) t0 * ldx, ldx, Y + (size_t) t0 * ldy, ldy, scale, acc, gs ? gs + (size_t) t0 * gstride : nullptr,
                                        gstride);
                    }
                } else if (T >= envn("Q4E_GQ8P_MIN", 7)) {   // 6 Dec: k_gq8 on even parts of <= TG tokens, as hc_part (the same sums a
                    // token; k_bq8<4, 16, 16> took 161 us a call at T 16: one block an SM and a barrier pair a chunk of 512). po99, ms:
                    // T 7 27.18 -> 26.06, 8 29.13 -> 27.90, 10 37.96 -> 35.59, 12 45.67 -> 43.41, 16 54.24 -> 53.61; T 6 lost 0.8
                    constexpr int NP = HcParts<T>::NP;
                    for (int i = 0, t0 = 0; i < NP; ++i) {
                        const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                        with_n(n, [&](auto nn) {
                            constexpr int TN = decltype(nn)::value;
                            if constexpr (TN <= TG)
                                gq8<TN>(kc, m, X + (size_t) t0 * ldx, ldx, Y + (size_t) t0 * ldy, ldy, scale, acc, gs ? gs + (size_t) t0 * gstride : nullptr,
                                        gstride);
                        });
                        t0 += n;
                    }
                } else {   // k_bq8 (the same sums) with T known
                    if (m.nrows >= 2048)
                        k_bq8<4, 16, T><<<(m.nrows + 31) / 32, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                               scale, acc, gs, gstride);
                    else if (m.nrows >= 512)
                        k_bq8<2, 16, T><<<(m.nrows + 15) / 16, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                               scale, acc, gs, gstride);
                    else
                        k_bq8<1, 16, T><<<(m.nrows + 7) / 8, 256, 0, s_side ? kc.st2 : kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T,
                                                                                             scale, acc, gs, gstride);
                }
            });
            return;
        }
        const bool small = s_T > 0;
        if (m.ncols % 512 == 0) {
            if (small) {   // T exact (the same sums as any T)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if (m.nrows >= 2048)
                        k_bq8<4, 16, T><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                    else if (m.nrows >= 512)
                        k_bq8<2, 16, T><<<(m.nrows + 15) / 16, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                    else
                        k_bq8<1, 16, T><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                });
            } else if (m.nrows >= 2048)
                k_bq8<4, 16><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
            else if (m.nrows >= 512)
                k_bq8<2, 16><<<(m.nrows + 15) / 16, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
            else
                k_bq8<1, 16><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
        } else if (m.ncols == 256) {
            if (small)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    k_bq8<1, 8, T><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
                });
            else
                k_bq8<1, 8><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(m.q8, m.q8d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T, scale, acc, gs, gstride);
        } else {
            throw std::runtime_error("q4e: no window kernel for Q8_0 with " + std::to_string(m.ncols) + " columns");
        }
    }
    static void bf32(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.ncols % KC) throw std::runtime_error("q4e: F32 window matrix columns");
        if (s_T) {   // T exact
            cudaStream_t st = s_side3 ? kc.st3 : s_side ? kc.st2 : kc.st;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if (m.nrows >= 2048) k_bf32<4, T><<<(m.nrows + 31) / 32, 256, 0, st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
                else k_bf32<1, T><<<(m.nrows + 7) / 8, 256, 0, st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
            });
        } else if (m.nrows >= 2048) {
            k_bf32<4><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        } else {
            k_bf32<1><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>((const float*) m.d, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        }
    }
    // the indexer's projections: BF16 rows by bbf16, F32 rows by bf32 (I1: the same values and sums)
    static void ibf(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.type == T_BF16) bbf16(kc, m, X, ldx, Y, ldy);
        else bf32(kc, m, X, ldx, Y, ldy);
    }
    // bf32's products for a BF16 matrix (k_bbf16: the same values and sums, half the bytes)
    static void bbf16(const Card& kc, const Mat& m, const float* X, int ldx, float* Y, int ldy) {
        if (m.type != T_BF16 || m.ncols % KC) throw std::runtime_error("q4e: a BF16 window matrix");
        const uint16_t* W = (const uint16_t*) m.d;
        if (s_T) {   // (on the indexer's streams when they are on: I1)
            cudaStream_t st = s_side3 ? kc.st3 : s_side ? kc.st2 : kc.st;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if (m.nrows >= 2048) k_bbf16<4, T><<<(m.nrows + 31) / 32, 256, 0, st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
                else k_bbf16<1, T><<<(m.nrows + 7) / 8, 256, 0, st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
            });
        } else if (m.nrows >= 2048) {
            k_bbf16<4><<<(m.nrows + 31) / 32, 256, 0, kc.st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        } else {
            k_bbf16<1><<<(m.nrows + 7) / 8, 256, 0, kc.st>>>(W, m.ncols, X, ldx, Y, ldy, m.nrows, kc.d_T);
        }
    }
    static void w_exchange(const Card& kc) {
        static const bool none = [] { const char* e = std::getenv("Q4E_NOXCHG"); return e && std::string(e) == "1"; }();
        if (none) {   // Q4E_NOXCHG=1: timing only (wrong answers): no exchange, each card's own partials
            CK(cudaMemcpyAsync(kc.w_full, kc.w_part, (size_t) TMAX * N * 4, cudaMemcpyDeviceToDevice, kc.st));
            return;
        }
        k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
        k_w_get<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
    }
    // the exchange, then res += out 2 sigmoid(inject) and the sums of squares (k_w_getc in the exact-T graphs)
    // the small graphs: a weight range prefetched into L2 on the second stream from here on (Q4E_ON=l2 turns it on); joined at
    // the part's end (l2_join), so nothing waits for it before then
    static inline bool s_l2 = false;
    static void l2_side(const Card& kc, const void* p, size_t n) {
        if (!s_T || !p || !on("l2")) return;   // Q4E_ON=l2 (4 Dec: 10.1 against 9.2 ms at T = 1, off by default)
        CK(cudaEventRecord(kc.evf2, kc.st));
        CK(cudaStreamWaitEvent(kc.st2, kc.evf2, 0));
        k_l2<<<64, 256, 0, kc.st2>>>((const char*) p, n);
        CK(cudaEventRecord(kc.evj2, kc.st2));
        s_l2 = true;
    }
    static void l2_join(const Card& kc) {
        if (!s_l2) return;
        CK(cudaStreamWaitEvent(kc.st, kc.evj2, 0));
        s_l2 = false;
    }
    static void w_exchange_combine(const Card& kc, const Mat* next = nullptr, bool mixer_next = false) {
        static const bool none = [] { const char* e = std::getenv("Q4E_NOXCHG"); return e && std::string(e) == "1"; }();
        if (s_T && s_T <= TG && !none && !skip("combine") && on("getc1")) {   // Q4E_ON=getc1: k_w_put + k_w_getc1 (one block; slower, 4 Dec)
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T <= TG) k_w_getc1<T><<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
            });
            return;
        }
        if (s_T && !none && !skip("combine") && on("getc")) {   // Q4E_ON=getc: k_w_getc (D / 256 x T blocks, slower: 4 Dec)
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            k_w_getc<<<dim3(D / 256, s_T), 256, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.d_gcnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
            return;
        }
        if (none) {
            w_exchange(kc);
        } else if (kc.x_slot8 && s_T >= 1 && s_T <= envn("Q4E_XW8_MAX", 1) && !off("xw8")) {
            // 8-byte words only at T 1, fused with the combine (16 Dec: GPU 0 is on a PCIe 3 x2 link, ~1.6 GB/s card to card, so the
            // tag's second 4 bytes double the exchange's bytes: T 3 17.19 against 16.13 ms with the float slots and flag, T 2 13.84
            // against 13.39; T 1 fused still beats 10.47 ms float. Q4E_XW8_MAX=3 restores the tagged windows 1..3; Q4E_OFF=xw8: float
            // slots and the flag everywhere)
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);
            const bool cb_next = mixer_next && s_T <= TG && !skip("combine") && !skip("hc") && on("cb");
            // the exchange and the combine in one kernel at T 1 (5 Dec, the same bits: T 1 8.48-8.55 against 8.64-8.66 ms; at T 2 / 3 one
            // block makes the combine too slowly: +0.17 / +0.64 ms); Q4E_OFF=xc: k_w_xchg8 + k_w_combine
            if (s_T == 1 && !off("xone") && !off("xc") && !skip("combine") && !cb_next) {
                k_w_xchg8c<1><<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.r_slot8, kc.cnt, kc.c, kc.w_res, kc.w_li, kc.w_sqp);
                mark(kc, "w_xchg");
                return;
            }
            if (!off("xone")) {   // put and get in one kernel (Q4E_OFF=xone: two)
                k_w_xchg8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.r_slot8, kc.cnt, kc.w_full, kc.c, kc.d_T, kc.xt);
            } else {
                k_w_put8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot8, kc.cnt, kc.d_T);
                k_w_get8<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot8, kc.cnt, kc.w_full, kc.c, kc.d_T);
            }
        } else if (s_T && !off("xone")) {
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);
            k_w_xchg<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
        } else {
            k_w_put<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.x_slot, kc.x_flag, kc.cnt, kc.d_T);
            if (next) l2_side(kc, next->q8, (size_t) next->nrows * next->ncols);   // the next mixer's di, while k_w_get waits
            k_w_get<<<1, 1024, 0, kc.st>>>(kc.w_part, kc.r_slot, kc.r_flag, kc.cnt, kc.w_full, kc.c, kc.d_T);
        }
        mark(kc, "w_xchg");
        // Q4E_ON=cb: the combine inside the next mixer (k_hcA / k_hcB <CB>, the same bits; 4 Dec: slower, every k_hcA block makes
        // its stream's combine: T = 5 21.6 against 20.4 ms)
        if (mixer_next && s_T && s_T <= TG && !none && !skip("combine") && !skip("hc") && on("cb")) {
            s_cb = true;
            return;
        }
        if (!skip("combine")) k_w_combine<<<dim3(D / 256, tg()), 256, 0, kc.st>>>(kc.w_res, kc.w_full, kc.w_li, kc.w_sqp, kc.d_T);
    }
    static inline bool s_cb = false;   // the exchange left its combine to the next mixer (k_hcA / k_hcB <CB>)
    // k_hcA + k_hcB (blocks of 32 warps) on tokens t0 .. t0 + TT - 1 of the window: their sums are every token's own, so a window cut
    // in parts gives the same bits
    template <int TT>
    static void hc_part(const Card& kc, const float* norm, const Mat& di, const Mat& up, int t0) {
        const size_t sm = (size_t) TT * (N + N / 8) * 4;
        k_hcA<1, TT, false, 32><<<dim3(14, HC), 1024, sm, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS, di.q8, di.q8d, di.nrows,
                                                                   kc.w_lip + (size_t) t0 * (LR + HC));
        k_hcB<TT, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS, kc.w_lip + (size_t) t0 * (LR + HC),
                                                 kc.w_li + (size_t) t0 * (LR + HC), up.q8, up.q8d, kc.w_mixed + (size_t) t0 * N);
    }
    template <int TT>
    static void hca_part(const Card& kc, const float* norm, const Mat& di, int t0) {   // hc_part's k_hcA alone
        const size_t sm = (size_t) TT * (N + N / 8) * 4;
        k_hcA<1, TT, false, 32><<<dim3(14, HC), 1024, sm, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS, di.q8, di.q8d, di.nrows,
                                                                   kc.w_lip + (size_t) t0 * (LR + HC));
    }
    static void w_hc_mix(const Card& kc, const float* norm, const Mat& di, const Mat& up) {
        const bool cb = s_cb;
        s_cb = false;
        if (s_T > TG && s_T <= TS && !cb && !off("hcz") && s_T >= envn("Q4E_HCZ_MIN", 6)) {   // 6 Dec: a window of NG equal groups (GqZ):
            // k_hcA and k_hcB each one launch over the groups (blockIdx.z), the groups reading di / up at about the same time (the same
            // bits as the parts; Q4E_OFF=hcz)
            bool done = false;
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T > TG && GqZ<T>::NG > 0) {
                    constexpr int TN = GqZ<T>::TN, NG = GqZ<T>::NG;
                    const size_t sm = (size_t) TN * (N + N / 8) * 4;
                    k_hcA<1, TN, false, 32, true><<<dim3((di.nrows + 31) / 32, HC, NG), 1024, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows,
                                                                                                kc.w_lip);
                    k_hcB<TN, 16, false, true><<<dim3(N / 16, 1, NG), 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    done = true;
                } else if constexpr (T > TG && GqZ<T>::ZN >= 2 && GqZ<T>::ZR >= 1) {   // 11, 13, 14: ZN groups of TB at once, then the rest
                    constexpr int TB = GqZ<T>::TB, ZN = GqZ<T>::ZN, ZR = GqZ<T>::ZR, t0 = ZN * TB;
                    k_hcA<1, TB, false, 32, true><<<dim3((di.nrows + 31) / 32, HC, ZN), 1024, (size_t) TB * (N + N / 8) * 4, kc.st>>>(
                        kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                    hca_part<ZR>(kc, norm, di, t0);
                    k_hcB<TB, 16, false, true><<<dim3(N / 16, 1, ZN), 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    k_hcB<ZR, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS, kc.w_lip + (size_t) t0 * (LR + HC),
                                                          kc.w_li + (size_t) t0 * (LR + HC), up.q8, up.q8d, kc.w_mixed + (size_t) t0 * N);
                    done = true;
                }
            });
            if (done) return;
        }
        if (s_T > TG && s_T <= TS && !cb && !off("hcp")) {   // 6 Dec: k_hcAP + k_hcBP, the parts below as passes of one launch each
            // (the same bits; Q4E_OFF=hcp: the parts). po99: k_hcAP up to Q4E_HCPA_MAX (8; T 6 / 7 -0.3 / -0.4 ms, from 10 +0.2),
            // k_hcBP up to Q4E_HCPB_MAX (7: 145-189 registers a thread; T 7 -0.8 ms, T 16 +4.7)
            const bool pa = s_T <= envn("Q4E_HCPA_MAX", 8), pb = s_T <= envn("Q4E_HCPB_MAX", 7);
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                if constexpr (T > TG) {
                    constexpr int NP = HcParts<T>::NP;
                    if (pa) {
                        const size_t sm = (size_t) HcParts<T>::PM * (N + N / 8) * 4;
                        k_hcAP<T><<<dim3((di.nrows + 31) / 32, HC), 1024, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                    } else {
                        for (int i = 0, t0 = 0; i < NP; ++i) {
                            const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                            with_n(n, [&](auto nn) {
                                constexpr int TN = decltype(nn)::value;
                                if constexpr (TN <= TG) hca_part<TN>(kc, norm, di, t0);
                            });
                            t0 += n;
                        }
                    }
                    if (pb) {
                        k_hcBP<T><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    } else {
                        for (int i = 0, t0 = 0; i < NP; ++i) {
                            const int n = HcParts<T>::PB + (i < HcParts<T>::PR);
                            with_n(n, [&](auto nn) {
                                constexpr int TN = decltype(nn)::value;
                                if constexpr (TN <= TG)
                                    k_hcB<TN, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS,
                                                                             kc.w_lip + (size_t) t0 * (LR + HC), kc.w_li + (size_t) t0 * (LR + HC), up.q8,
                                                                             up.q8d, kc.w_mixed + (size_t) t0 * N);
                            });
                            t0 += n;
                        }
                    }
                }
            });
            return;
        }
        if (s_T > TG && s_T <= TS && !cb && !off("hcparts")) {   // windows of TG + 1 .. TS in even parts of <= TG (Q4E_OFF=hcparts)
            const int np = (s_T + TG - 1) / TG, base = s_T / np, rem = s_T % np;
            // k_hcA in the parts (its x is T x 9 KB of shared memory), then one k_hcB over the whole window: up read once, not once
            // a part (5 Dec, the same bits: each token's sums are its own; after TK-P100's look at the big windows); Q4E_ON=hcbone (5 Dec:
            // slower, T 16 58.1 against 56.7 ms, T 12 50.2 / 46.8: one block's 16 tokens are too much work a thread)
            // Q4E_HCB_MAX=b (6..16): k_hcB in its own even parts of <= b tokens (up read T / b times instead of T / 5)
            static const int hb = [] { const char* v = std::getenv("Q4E_HCB_MAX"); return v ? std::max(1, std::min(TS, std::atoi(v))) : TG; }();
            const bool bone = on("hcbone"), bsplit = !bone && hb > TG, aonly = bone || bsplit;
            for (int i = 0, t0 = 0; i < np; ++i) {
                const int n = base + (i < rem);
                switch (n) {
                    case 1: aonly ? hca_part<1>(kc, norm, di, t0) : hc_part<1>(kc, norm, di, up, t0); break;
                    case 2: aonly ? hca_part<2>(kc, norm, di, t0) : hc_part<2>(kc, norm, di, up, t0); break;
                    case 3: aonly ? hca_part<3>(kc, norm, di, t0) : hc_part<3>(kc, norm, di, up, t0); break;
                    case 4: aonly ? hca_part<4>(kc, norm, di, t0) : hc_part<4>(kc, norm, di, up, t0); break;
                    default: aonly ? hca_part<5>(kc, norm, di, t0) : hc_part<5>(kc, norm, di, up, t0); break;
                }
                t0 += n;
            }
            if (bsplit) {
                const int nb = (s_T + hb - 1) / hb, bb = s_T / nb, br = s_T % nb;
                for (int i = 0, t0 = 0; i < nb; ++i) {
                    const int n = bb + (i < br);
                    with_n(n, [&](auto tt) {
                        constexpr int TT = decltype(tt)::value;
                        k_hcB<TT, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res + (size_t) t0 * D, norm, kc.w_sqp + t0 * 32, EPS,
                                                                 kc.w_lip + (size_t) t0 * (LR + HC), kc.w_li + (size_t) t0 * (LR + HC), up.q8, up.q8d,
                                                                 kc.w_mixed + (size_t) t0 * N);
                    });
                    t0 += n;
                }
            }
            if (bone)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T > TG)
                        k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                });
            return;
        }
        if (s_T && s_T <= TG) {   // k_hcA + k_hcB: the same bits as below (mb_hc.cu, 4 Dec: 31 -> 20 us at T = 1, 55 -> 37 at T = 4)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value, RA = T == 3 ? 2 : 1;
                if constexpr (T <= TG) {
                    const size_t sm = (size_t) T * (N + N / 8) * 4;
                    static const int bps = occupancy(k_hcA<RA, T>, 256, sm);
                    const int full = (di.nrows + 8 * RA - 1) / (8 * RA);
                    const int gx = T >= 4 ? std::min(full, std::max(1, nsm() * bps / HC)) : full;
                    if (cb) {
                        static const int bpc = occupancy(k_hcA<RA, T, true>, 256, sm);
                        const int gxc = T >= 4 ? std::min(full, std::max(1, nsm() * bpc / HC)) : full;
                        k_hcA<RA, T, true><<<dim3(gxc, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip,
                                                                               kc.w_full, kc.w_li, kc.w_sqp, kc.w_injp);
                        k_hcB<T, 16, true><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                                      kc.w_full, kc.w_injp);
                    } else if (on("hclo")) {   // Q4E_ON=hclo: k_hcA's last block makes silu(li) once (4 Dec: no faster)
                        k_hcA<RA, T><<<dim3(gx, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip, nullptr,
                                                                        nullptr, nullptr, nullptr, kc.d_hcnt, kc.w_lo, kc.w_li);
                        k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed,
                                                                nullptr, nullptr, kc.w_lo);
                    } else if ((T >= 2 || on("hca32t1")) && !off("hca32")) {   // Q4E_ON=hca32t1: these blocks at T 1 too   // blocks of 32 warps, 14 a stream (mb_hc, 4 Dec: T = 5 23.5 -> 15.4 us)
                        k_hcA<1, T, false, 32><<<dim3(14, HC), 1024, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                        if (!off("hcb2")) {   // 16 Dec: k_hcB's code is evicted from the instruction caches between calls; k_w_lo + the smaller k_hcBsl
                            k_w_lo<T><<<T, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, kc.w_lo);
                            k_hcBsl<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lo, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                        } else
                            k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    } else {
                        k_hcA<RA, T><<<dim3(gx, HC), 256, sm, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, di.q8, di.q8d, di.nrows, kc.w_lip);
                        if (!off("hcb2")) {
                            k_w_lo<T><<<T, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, kc.w_lo);
                            k_hcBsl<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lo, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                        } else
                            k_hcB<T, 16><<<N / 16, 128, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, EPS, kc.w_lip, kc.w_li, up.q8, up.q8d, kc.w_mixed);
                    }
                }
            });
            return;
        }
        if (cb) throw std::runtime_error("q4e: a combine left to a mixer without k_hcA");
        k_w_xn<<<dim3(D / 256, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_res, norm, kc.w_sqp, kc.w_xn, kc.w_rs, EPS, kc.d_T);
        // li: the 4 streams' columns apart (4 x more blocks, rows of N), then added in order
        if (s_T) {   // the windows of TG + 1 .. TS: T known
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                k_bq8<1, 16, T><<<dim3((di.nrows + 7) / 8, HC), 256, 0, kc.st>>>(di.q8, di.q8d, N, kc.w_xn, D, kc.w_lip, LR + HC, di.nrows, kc.d_T,
                                                                                  1.f / HC, 0, nullptr, 0, D, (size_t) TMAX * (LR + HC));
                k_w_lisum<<<8, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, di.nrows, kc.d_T);
                k_w_hc2c<T><<<N / 32, 256, 0, kc.st>>>(kc.w_res, norm, kc.w_rs, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.d_T);
            });
            return;
        }
        k_bq8<1, 16><<<dim3((di.nrows + 7) / 8, HC), 256, 0, kc.st>>>(di.q8, di.q8d, N, kc.w_xn, D, kc.w_lip, LR + HC, di.nrows, kc.d_T, 1.f / HC, 0,
                                                                       nullptr, 0, D, (size_t) TMAX * (LR + HC));
        k_w_lisum<<<8, 256, 0, kc.st>>>(kc.w_lip, kc.w_li, di.nrows, kc.d_T);
        k_w_hc2c<<<N / 32, 256, 0, kc.st>>>(kc.w_res, norm, kc.w_rs, kc.w_li, up.q8, up.q8d, kc.w_mixed, kc.d_T);
    }
    // Q4E_SKIP=moe,shared,route,gdn,attn,head,hc,combine: timing only (wrong answers), those pieces left out of the window graphs
    // Q4E_OFF=getc,gdn,shdown: the small graphs without that fused kernel (the same bits either way)
    static bool off(const char* what) {
        static const std::string v = [] { const char* e = std::getenv("Q4E_OFF"); return std::string(e ? e : ""); }();
        return !v.empty() && ("," + v + ",").find("," + std::string(what) + ",") != std::string::npos;
    }
    // 8 Dec: the exact levers measured faster are on by default (DEF_ON; Q4E_OFF=name turns one off), Q4E_ON lists the others
    static constexpr const char* DEF_ON = ",scorep,kvrows,selfast,msel,mscore,nosync,dwave,rbf,gq8w,gq8r,a3p,hcb2,bk2,";
    static bool on(const char* what) {
        static const std::string v = [] { const char* e = std::getenv("Q4E_ON"); return std::string(e ? e : ""); }();
        const std::string w = "," + std::string(what) + ",";
        if (!v.empty() && ("," + v + ",").find(w) != std::string::npos) return true;
        return std::string(DEF_ON).find(w) != std::string::npos && !off(what);
    }
    // the per-token kernels' rows of blocks: TMAX (a block past T returns), or with Q4E_ON=tgrid (7 Dec, P1) a graph of exactly T
    // rows launches T (an exact T graph: 480 empty blocks of k_w_combine less at T 1 .. 30 at T 15, 80 times a window). The same
    // blocks do the work: the same bits
    static int tg() { return s_T && on("tgrid") ? s_T : TMAX; }
    static int envn(const char* name, int def) {   // an integer setting read where a graph is made
        return env_int(name, def, 0, 1 << 20);
    }
    static bool skip(const char* what) {
        static const std::string v = [] { const char* e = std::getenv("Q4E_SKIP"); return std::string(e ? e : ""); }();
        return !v.empty() && ("," + v + ",").find("," + std::string(what) + ",") != std::string::npos;
    }
    // the output/drafter head's matvec (k_bk), by the head's type
    template <int G, int TT>
    static void bk_head(const Card& kc, const Mat& m, int K, const float* X, int ldx, float* Y, int ldy, int M, const int* pT) {
        const int grid = (M + 127) / 128;
        switch (m.type) {
            case T_Q4_K: k_bk<T_Q4_K, G, TT><<<grid, 256, 0, kc.st>>>(m.d, m.rb, K, X, ldx, Y, ldy, M, pT); break;
            case T_Q5_K: k_bk<T_Q5_K, G, TT><<<grid, 256, 0, kc.st>>>(m.d, m.rb, K, X, ldx, Y, ldy, M, pT); break;
            case T_Q6_K:
                if (on("bk2")) {
                    if constexpr (TT <= 4) {
                        if (K == 2048) {   // full-K staged, 512-thread block (16 warps x 4 rows x G groups)
                            const int grid512 = (M + 16 * 4 * G - 1) / (16 * 4 * G);
                            k_bk_q6r_512<G, TT><<<grid512, 512, 0, kc.st>>>(m.d, m.rb, X, ldx, Y, ldy, M, pT);
                        } else
                            k_bk_q6r<G, TT><<<grid, 256, 0, kc.st>>>(m.d, m.rb, K, X, ldx, Y, ldy, M, pT);
                        break;
                    }
                }
                k_bk<T_Q6_K, G, TT><<<grid, 256, 0, kc.st>>>(m.d, m.rb, K, X, ldx, Y, ldy, M, pT);
                break;
            default: throw std::runtime_error("q4e: unsupported output head type " + std::to_string(m.type));
        }
    }
    static void enqueue_wpart(const Card& kc, int p, const Layer* Lover = nullptr) {
        const dim3 g32(D / 256, tg());
        if (p == 0) {
            mark(kc, "start");
            k_w_init<<<g32, 256, 0, kc.st>>>(kc.w_emb, kc.w_res, kc.w_sqp, kc.d_T);
            return;
        }
        if (p == NPART - 1) {
            if (!skip("hc")) w_hc_mix(kc, kc.head_norm, kc.head_down, kc.head_up);
            mark(kc, "w_hc_mix");
            const int M = VOCAB / 2;
            if (skip("head")) return;
            if (kc.out.q8)   // a Q8_0 head (UD-Q5_K_XL): the window's Q8_0 product
                bq8(kc, kc.out, kc.w_mixed, N, kc.w_logits, M);
            else if (s_T >= 3 && !off("bkexact"))   // 5 Dec: the exact T from 3 on (T 3 / 5 -0.07 / -0.2 ms); T 1 lost 0.09 ms with it
                with_T([&](auto tt) {   // T exact: G x T sums a lane (Q4E_OFF=bkexact: room for 8)
                    constexpr int T = decltype(tt)::value;
                    bk_head<4, T>(kc, kc.out, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
                });
            else if (s_T && s_T <= 8)
                bk_head<4, 8>(kc, kc.out, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
            else bk_head<4, TMAX>(kc, kc.out, N, kc.w_mixed, N, kc.w_logits, M, M, kc.d_T);
            k_w_argmax<<<tg(), 1024, 0, kc.st>>>(kc.w_logits, M, M, kc.c * M, kc.w_am, kc.d_T);
            mark(kc, "w_head");
            return;
        }
        const int il = (p - 1) / 2;
        const Layer& L = Lover ? *Lover : kc.L[il];
        const int lring = L.kt.ring;   // Q4E_MTP_WINDOW: the MTP layer's draft ring (0: linear)
        if ((p - 1) % 2 == 0) {
            if (L.ple) {
                // the BF16 rows read as they are (5 Dec; the same bits; Q4E_OFF=pbf: the F32 copies)
                if (L.ple_key.type == T_BF16 && L.ple_value.type == T_BF16 && (!off("pbf") || !L.ple_key_f.d)) {
                    bbf16(kc, L.ple_key, kc.w_ple, N, kc.w_pk, D);
                    bbf16(kc, L.ple_value, kc.w_ple, N, kc.w_pv, N);
                } else {
                    bf32(kc, L.ple_key_f, kc.w_ple, N, kc.w_pk, D);
                    bf32(kc, L.ple_value_f, kc.w_ple, N, kc.w_pv, N);
                }
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pk, L.ple_nk, kc.w_pkn, EPS, kc.d_T);
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_res, L.ple_nq, kc.w_pqn, EPS, kc.d_T);
                k_w_ple_gate<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pkn, kc.w_pqn, kc.w_pv, kc.w_pg, kc.d_T);
                k_w_rms<<<dim3(HC, tg()), 256, 0, kc.st>>>(kc.w_pg, L.ple_nc, kc.w_pgn, EPS, kc.d_T);
                if (s_multi)   // each slot's rows over its history (blocks y: the layout's entries)
                    k_w_ple_conv<true><<<dim3(D / 256, kc.nsl), 256, 0, kc.st>>>(kc.w_pgn, L.ple_conv, nullptr, kc.w_pg, kc.w_res, kc.d_T, L.snapP, kc.d_snap,
                                                                            mtab(kc), kc.d_sp + (size_t) il * kc.nsl);
                else
                    k_w_ple_conv<<<D / 256, 256, 0, kc.st>>>(kc.w_pgn, L.ple_conv, L.ple_hist, kc.w_pg, kc.w_res, kc.d_T, L.snapP, kc.d_snap);
                k_w_part<<<g32, 256, 0, kc.st>>>(kc.w_res, kc.w_sqp, kc.d_T);
            }
            mark(kc, "w_ple");
            if (!skip("hc")) w_hc_mix(kc, L.hca_norm, L.hca_di, L.hca_up);
            mark(kc, "w_hc_mix");
            if (!L.attn) {
                bq8(kc, L.qkvzba, kc.w_mixed, N, kc.w_qkvz, 6176);
                mark(kc, "w_gdn_in");
                const bool gdnf = s_T && !off("gdn") && !s_multi;
                if (s_multi && !skip("gdn"))   // each slot's rows over its state and conv (blocks y: the layout's entries; T: at most)
                    with_T([&](auto tt) {
                        constexpr int T = decltype(tt)::value;
                        k_w_gdn<T, 96, true><<<dim3(16, kc.nsl), 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, nullptr, L.snapC, nullptr, L.dt_bias, L.ssm_a,
                                                                               L.ssm_norm, kc.w_go, 16, EPS, L.snapS, kc.d_snap, mtab(kc),
                                                                               kc.d_sp + (size_t) il * kc.nsl);
                    });
                l2_side(kc, L.ssm_out.q8, (size_t) L.ssm_out.nrows * L.ssm_out.ncols);   // while the recurrence runs on 16 blocks
                if (gdnf && !skip("gdn"))   // k_w_gdn: conv + recurrence in one kernel, the same bits
                    with_T([&](auto tt) {
                        constexpr int T = decltype(tt)::value;
                        if (!off("gdnsm"))   // 96 of the state column's rows in registers, 32 in shared memory (Q4E_OFF=gdnsm: all 128)
                            k_w_gdn<T, 96><<<16, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, L.snapC, L.S, L.dt_bias, L.ssm_a, L.ssm_norm,
                                                                  kc.w_go, 16, EPS, L.snapS, kc.d_snap);
                        else
                            k_w_gdn<T><<<16, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, L.snapC, L.S, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go,
                                                              16, EPS, L.snapS, kc.d_snap);
                    });
                if (!gdnf && !s_multi && !skip("gdn")) k_w_gdn_conv<<<32, 128, 0, kc.st>>>(kc.w_qkvz, 6176, L.conv_w, L.conv_st, kc.w_cy, EPS, kc.d_T, L.snapC, kc.d_snap);
                if (!gdnf && !s_multi && !skip("gdn")) k_w_gdn_core<<<16, 128, 0, kc.st>>>(L.S, L.S, kc.w_cy, kc.w_qkvz, 6176, L.dt_bias, L.ssm_a, L.ssm_norm, kc.w_go, 16, EPS, kc.d_T,
                                                    L.snapS, kc.d_snap);
                mark(kc, "w_gdn_core");
                bq8(kc, L.ssm_out, kc.w_go, 2048, kc.w_part, N);
                mark(kc, "w_gdn_out");
            } else {
                // two tiers: the window's blocks' slots (k_kv_claim) on a third stream beside the projections, joined before attn_prep
                // (6 Dec: one warp in line before it; with the cache the identity it only looks; Q4E_OFF=claimside: in line)
                const bool cside = L.kt.bt && !skip("attn") && !s_multi && !off("claimside");
                if (cside) {
                    CK(cudaEventRecord(kc.evf4, kc.st));
                    CK(cudaStreamWaitEvent(kc.st3, kc.evf4, 0));
                    k_kv_claim<<<1, 32, 0, kc.st3>>>(L.Kc, L.Vc, L.kt, kc.d_pos, kc.d_T);
                    CK(cudaEventRecord(kc.evj4, kc.st3));
                }
                const bool qsa = L.idx_k.d && !off("qsa") && !off("attn3");
                // QSA's keys always; its q and each token's positions in the long graphs (dense up to 2051). In the small graphs on the
                // second stream beside the attention's projections (Q4E_OFF=idxside: in line): joined before k_w_attn3 (long graphs) or
                // before the exchange (the keys are for the next windows)
                const bool iside = qsa && !skip("attn") && s_T && !s_multi && !off("idxside");
                // Q4E_ON=idxpar (off by default): in the long graphs the keys (their projection and k_idx_kp) on the third stream beside
                // the q's projection and k_idx_prep on the second, joined before the scores (the same kernels and values)
                // I1 (7 Dec; Q4E_OFF=i1: as before): in the long graphs of one conversation the indexer's q and keys from one BF16
                // projection (k_bbf16 over idx_qk's 640 rows) and their norms and RoPE in one launch (k_idx_kpq): two launches instead
                // of four on the indexer's chain, half the bytes (the same values)
                const bool fuse = qsa && s_long && !s_multi && L.idx_qk.d && !off("i1") && !skip("attn");
                const bool ipar = iside && s_long && on("idxpar") && !fuse;
                // Q4E_PROF=2: the indexer's steps where it runs in line
                auto imark = [&](const char* n) { if (!iside) fmark(kc, n); };
                if (qsa && !skip("attn")) {
                    cudaStream_t ist = iside ? kc.st2 : kc.st;
                    // Q4E_ON=ifirst (8 Dec, off by default): I1's projection on the main stream before the fork, alone on the card, then the
                    // rest of the chain beside the q k v projection (nvprof, 36k: it started ~15 us after the q k v projection had taken the
                    // SMs and took 15 / 33 us at T 1 / 2 beside it, while the main stream then waited ~56 us for the selection). The same
                    // kernels and values
                    const bool ifirst = fuse && iside && on("ifirst");
                    if (ifirst) ibf(kc, L.idx_qk, kc.w_mixed, N, kc.w_iqkk, IDX_H * IDX_D + IDX_D);
                    if (iside) {
                        CK(cudaEventRecord(kc.evf3, kc.st));
                        CK(cudaStreamWaitEvent(kc.st2, kc.evf3, 0));
                        s_side = true;
                    }
                    if (ipar) {
                        CK(cudaStreamWaitEvent(kc.st3, kc.evf3, 0));
                        s_side3 = true;
                    }
                    if (fuse) {
                        if (!ifirst) ibf(kc, L.idx_qk, kc.w_mixed, N, kc.w_iqkk, IDX_H * IDX_D + IDX_D);
                        imark("i:kproj");
                        k_idx_kpq<<<dim3(IDX_H + 1, s_T ? s_T : TMAX), IDX_D, 0, ist>>>(kc.w_iqkk, IDX_H * IDX_D + IDX_D, L.idx_qn, L.idx_kn, kc.d_pos,
                                                                                        ROPE_BASE, EPS, kc.w_iq, L.Kraw, L.Kpool, kc.d_T, lring);
                        imark("i:kp");
                    } else {
                        ibf(kc, L.idx_k, kc.w_mixed, N, kc.w_ik, IDX_D);
                        imark("i:kproj");
                    }
                    if (s_multi) {   // each row's keys, q and selection at its slot's position (the scores of a slot's rows from one read of its keys)
                        ibf(kc, L.idx_q, kc.w_mixed, N, kc.w_iqk, IDX_H * IDX_D);
                        const MTab* mt = mtab(kc);
                        const SPtr* sp = kc.d_sp + (size_t) (Lover ? NL : il) * kc.nsl;
                        k_idx_kp<true><<<s_T, IDX_D, 0, kc.st>>>(kc.w_ik, L.idx_kn, kc.d_pos, ROPE_BASE, EPS, nullptr, nullptr, kc.d_T, mt, sp);
                        k_idx_prep<true><<<dim3(IDX_H, s_T), IDX_D, 0, kc.st>>>(kc.w_iqk, L.idx_qn, kc.d_pos, ROPE_BASE, EPS, kc.w_iq, kc.d_T, mt, sp);
                        // Q4E_MTP_WINDOW (lring): the ring's live blocks only, one pass over its tiles; the deep selection is not needed
                        // (a ring's live blocks are ring / 4, 1024 at 4096 and 8192 at the default 32768)
                        if (lring) {
                            k_idx_score_w<true><<<dim3(qsa_ring_tiles(lring), kc.nsl), 256, (size_t) TMAX * IDX_H * IDX_D * 4, kc.st>>>(
                                kc.w_iq, nullptr, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, nullptr, mt, sp, lring);
                            k_idx_sel<true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt, 0, lring);
                        } else {
                        // Q4E_ON=mscore (7 Dec, step 4): k_idx_score_p<T, true> (the next tile in flight, scorep's; the same scores)
                        if (!(on("mscore") && idx_score_pm(s_T, kc.w_iq, kc.w_isc, MAXPOS / 4, kc.nsl, mt, sp, kc.st)))
                            k_idx_score_w<true><<<dim3(std::max(MAXPOS / 256 / kc.nsl, 1), kc.nsl), 256, (size_t) TMAX * IDX_H * IDX_D * 4, kc.st>>>(
                                kc.w_iq, nullptr, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, nullptr, mt, sp);
                        // Q4E_ON=msel (7 Dec, step 4): k_idx_selq's three passes from registers (SELR=2's, the same lists) for rows of
                        // up to SELR_MAX visible blocks, the cap from the deepest a row can be (slot 0's context); else k_idx_sel
                        // (a deeper slot 0, 768k: its rows past SELR_MAX in a second launch of k_idx_sel, which skips the others)
                        const int vmax = MAXPOS / 4;
                        if (on("msel") && vmax <= 1024 * 16)
                            k_idx_selq<16, true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt);
                        else if (on("msel")) {
                            k_idx_selq<32, true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, SELR_MAX + 1, mt);
                            if (vmax > SELR_MAX)
                                k_idx_sel<true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt, SELR_MAX + 1);
                        } else
                            k_idx_sel<true><<<s_T, 1024, 0, kc.st>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, mt);
                        }
                    } else {
                        if (!fuse) {
                            k_idx_kp<<<s_T ? s_T : TMAX, IDX_D, 0, ipar ? kc.st3 : ist>>>(kc.w_ik, L.idx_kn, kc.d_pos, ROPE_BASE, EPS, L.Kraw, L.Kpool, kc.d_T,
                                                                                          nullptr, nullptr, lring);
                            imark("i:kp");
                        }
                        if (ipar) {
                            s_side3 = false;
                            CK(cudaEventRecord(kc.evj5, kc.st3));
                        }
                        if (s_long) {
                            if (!fuse) {
                                ibf(kc, L.idx_q, kc.w_mixed, N, kc.w_iqk, IDX_H * IDX_D);
                                imark("i:qproj");
                                k_idx_prep<<<dim3(IDX_H, s_T ? s_T : TMAX), IDX_D, 0, ist>>>(kc.w_iqk, L.idx_qn, kc.d_pos, ROPE_BASE, EPS, kc.w_iq, kc.d_T);
                                imark("i:prep");
                            }
                            if (ipar) CK(cudaStreamWaitEvent(kc.st2, kc.evj5, 0));   // the scores read this window's keys
                            // the keys read once a window (k_idx_score_w, the same scores; Q4E_OFF=idxw: once a token).
                            // Q4E_IDX_GRID=n (off by default): over a grid of n blocks instead of MAXPOS / 256, of which all past the
                            // visible tiles only start and return (a block holds 25 to 41 KB of shared memory: one or two run on an SM
                            // at once, so 112 blocks already fill the card)
                            const int ig = envn("Q4E_IDX_GRID", 0);
                            if (lring) {   // Q4E_MTP_WINDOW: the ring's live blocks only, one pass over its tiles
                                if (!skip("iscore"))
                                    k_idx_score_w<<<dim3(qsa_ring_tiles(lring)), 256, (size_t) (s_T ? s_T : TMAX) * IDX_H * IDX_D * 4, ist>>>(
                                        kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, nullptr, nullptr, nullptr, lring);
                            } else if (skip("iscore"))   // (timing only, 8 Dec: Q4E_SKIP=iscore / isel / a3, the depth's parts in the graphs)
                                ;
                            else if (off("idxw"))
                                k_idx_score<<<dim3(MAXPOS / 256, s_T ? s_T : TMAX), 256, 0, ist>>>(kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T);
                            // Q4E_ON=scorep (off by default): windows of 1 .. 8 tokens with k_idx_score_p (its next tile in flight; the same scores)
                            else if (on("scorep") && idx_score_p(s_T, kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, bound_on() ? kc.selb.gm : nullptr,
                                                                 MAXPOS / 256, ist))
                                ;
                            else if (ig > 0)
                                k_idx_score_w<false, true><<<std::min(ig, MAXPOS / 256), 256, (size_t) (s_T ? s_T : TMAX) * IDX_H * IDX_D * 4, ist>>>(
                                    kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc, MAXPOS / 4, kc.d_T, bound_on() ? kc.selb.gm : nullptr);
                            else
                                k_idx_score_w<<<MAXPOS / 256, 256, (size_t) (s_T ? s_T : TMAX) * IDX_H * IDX_D * 4, ist>>>(kc.w_iq, L.Kpool, kc.d_pos, kc.w_isc,
                                                                                                                  MAXPOS / 4, kc.d_T,
                                                                                                                  bound_on() ? kc.selb.gm : nullptr);
                            imark("i:score");
                            // the one-block selection: k_idx_sel, with Q4E_SELR=1 k_idx_selr (idx_sel1; the same lists)
                            if (lring) {
                                if (!skip("isel"))
                                    k_idx_sel<<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, nullptr, 0, lring);
                            } else if (skip("isel"))
                                ;
                            else if (off("selmb")) {   // one block a token (Q4E_OFF=selmb)
                                idx_sel1(s_T ? s_T : TMAX, ist, kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, 0, MAXPOS / 4);
                            } else {   // tokens before sel_deep() blocks one block each, deeper ones over many blocks (the same selection)
                                idx_sel1(s_T ? s_T : TMAX, ist, kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, 0, kc.selb.deep, MAXPOS / 4);
                                const dim3 gs(SEL_NB, s_T ? s_T : TMAX);
                                // Q4E_OFF=selfu (off by default): k_sel_bound and k_sel_fin<true> in one kernel (the same lists); the old
                                // pair for the other settings, low Q4E_SEL_DEEP lines and contexts past the bitmap's shared budget
                                const int sel_nw = (((MAXPOS / 4) + 31) >> 5);
                                const bool sel_fused = sel_fused_on() && (size_t) sel_nw * 4 + 35584 <= 49152;
                                if (skip("deep"))   // (timing only, 8 Dec: the deep path's launches, which return at once before sel_deep())
                                    ;
                                else if (sel_fused)
                                    k_sel_fused<true><<<s_T ? s_T : TMAX, 1024, (size_t) sel_nw * 4, ist>>>(
                                        kc.w_isc, MAXPOS / 4, kc.selb.gm, MAXPOS / 4 / SEL_G, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, kc.selb);
                                else if (bound_on() && !off("idxw"))   // from the score kernel's group maxima (k_sel_bound: the same lists)
                                    k_sel_bound<<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.selb.gm, MAXPOS / 4 / SEL_G, kc.d_pos, kc.d_T, kc.selb);
                                else {
                                    k_sel_hist<<<gs, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, kc.selb);
                                    k_sel_cand<<<gs, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, kc.selb);
                                }
                                // Q4E_ON=selfast (off by default): the lists written from a bitmap of the taken blocks (the same lists)
                                if (skip("deep") || sel_fused)
                                    ;
                                else if (on("selfast"))
                                    k_sel_fin<true><<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, kc.selb);
                                else
                                    k_sel_fin<<<s_T ? s_T : TMAX, 1024, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.w_pl, kc.w_pln, kc.d_T, kc.selb);
                            }
                            imark("i:sel");
                            if (!lring && g_scd.path && kc.dev == g_scd.dev)
                                k_sc_dump<<<s_T ? s_T : TMAX, 256, 0, ist>>>(kc.w_isc, MAXPOS / 4, kc.d_pos, kc.d_T, Lover ? NL : il, g_scd.h, g_scd.cnt,
                                                                            g_scd.nrec, g_scd.rec, g_scd.from);
                        }
                    }
                    if (iside) {
                        s_side = false;
                        CK(cudaEventRecord(kc.evj3, kc.st2));
                    }
                }
                bq8(kc, L.wqkv, kc.w_mixed, N, kc.w_qkv, 4608);
                fmark(kc, "a:qkv");
                l2_side(kc, L.wo.q8, (size_t) L.wo.nrows * L.wo.ncols);   // while the attention runs on 8 blocks a token
                // several conversations: each row's slot's K / V (slot 0's: the Layer's, its two tiers too; its rows come first)
                const MTab* mt = s_multi ? mtab(kc) : nullptr;
                const SPtr* msp = s_multi ? kc.d_sp + (size_t) (Lover ? NL : il) * kc.nsl : nullptr;
                if (!skip("attn") && s_multi) {
                    if (L.kt.bt) k_kv_claim<<<1, 32, 0, kc.st>>>(L.Kc, L.Vc, L.kt, &mt->p0, &mt->r0);
                    k_w_attn_prep<true><<<dim3(9, s_T), 256, 0, kc.st>>>(kc.w_qkv, L.q_norm, L.k_norm, nullptr, nullptr, kc.d_pos, ROPE_BASE, EPS, kc.d_T, L.kt,
                                                                   mt, msp);
                } else if (!skip("attn")) {
                    if (cside) CK(cudaStreamWaitEvent(kc.st, kc.evj4, 0));
                    else if (L.kt.bt) k_kv_claim<<<1, 32, 0, kc.st>>>(L.Kc, L.Vc, L.kt, kc.d_pos, kc.d_T);   // two tiers: the blocks' slots first
                    fmark(kc, "a:claim");
                    k_w_attn_prep<<<dim3(9, tg()), 256, 0, kc.st>>>(kc.w_qkv, L.q_norm, L.k_norm, L.Kc, L.Vc, kc.d_pos, ROPE_BASE, EPS, kc.d_T, L.kt);
                    fmark(kc, "a:prep");
                }
                const bool sel = qsa && s_long;
                if (iside && sel) CK(cudaStreamWaitEvent(kc.st, kc.evj3, 0));
                if (!skip("attn") && s_multi) {   // each row over its slot's K / V and its selection
                    int* pl = qsa ? kc.w_pl : nullptr;
                    int* pln = qsa ? kc.w_pln : nullptr;
                    // two tiers (slot 0's rows, the first r0): the selected blocks into the cache first, as one conversation's windows do
                    auto fill = [&] {
                        if (!L.kt.bt || !qsa) return;
                        k_kv_fill<<<1, 1024, 0, kc.st>>>(L.Kc, L.Vc, L.kt, pl, pln, QSA_PL, &mt->r0, kv_fill_max());
                        if (L.kt.fl) k_kv_copy<<<32, 256, 0, kc.st>>>(L.Kc, L.Vc, L.kt);
                    };
                    if (kv_first()) fill();
                    if (on("a3p") && att_kh())
                        k_w_attn3p<false, true><<<dim3(ATT_G, s_T), 256, 0, kc.st>>>(kc.w_qkv, nullptr, nullptr, kc.d_pos, pl, pln, QSA_PL, 1.f / 16.f,
                                                                                    kc.w_apart, kc.d_T, L.kt, mt, msp);
                    else
                        w_attn3<true>(dim3(ATT_G, s_T), kc.st, kc.w_qkv, nullptr, nullptr, kc.d_pos, pl, pln, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, L.kt,
                                      mt, msp);
                    k_w_attn3c<true><<<dim3(8, s_T), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, pl, pln, kc.w_qkv, kc.w_att, kc.d_T, mt);
                    if (!kv_first()) fill();
                } else if (!skip("attn") && !off("attn3")) {   // k_w_attn3: the 8 heads together, tiles of 32 positions over the blocks
                    // two tiers: the selected blocks read from host memory into the cache (the next windows mostly pick the same); with
                    // Q4E_KV_FIRST (default; 5 Dec) before this window's attention, which then reads them from the card once
                    // instead of from host memory for every token that picked them (the same rows: the same sums)
                    // Q4E_ON=kvrows (6 Dec, off by default; the same bits): past the identity the fill, when it runs first, leaves every
                    // row of the lists resolved (the card's row or host memory's), and the attention reads the card's rows as in one
                    // tier instead of looking each one up in the block table (131k lookups a token)
                    KvTier akt = L.kt;
                    if (on("kvrows") && sel && L.kt.bt && kv_first()) akt.rl = kc.w_rl;
                    auto fill = [&] {
                        if (!L.kt.bt || !sel || skip("fill")) return;   // (Q4E_SKIP=fill: timing only, 8 Dec)
                        k_kv_fill<<<1, 1024, 0, kc.st>>>(L.Kc, L.Vc, akt, kc.w_pl, kc.w_pln, QSA_PL, kc.d_T, kv_fill_max());
                        if (L.kt.fl) k_kv_copy<<<32, 256, 0, kc.st>>>(L.Kc, L.Vc, L.kt);
                    };
                    if (kv_first()) fill();
                    fmark(kc, "a:fill");   // with the indexer on the second stream the wait for it too
                    // Q4E_ON=a3p (8 Dec, off by default): k_w_attn3p, the next tile's rows loaded while the current one is summed (the same parts)
                    if (skip("a3"))
                        ;
                    else if (on("a3p") && att_kh())
                        k_w_attn3p<false><<<dim3(ATT_G, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_qkv, L.Kc, L.Vc, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                        sel ? kc.w_pln : nullptr, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, akt);
                    else
                        w_attn3(dim3(ATT_G, s_T ? s_T : TMAX), kc.st, kc.w_qkv, L.Kc, L.Vc, kc.d_pos, sel ? kc.w_pl : nullptr,
                                sel ? kc.w_pln : nullptr, QSA_PL, 1.f / 16.f, kc.w_apart, kc.d_T, akt);
                    fmark(kc, "a:attn");
                    if (skip("a3"))
                        ;
                    else if (off("a3cs"))
                        k_w_attn3c<false, false><<<dim3(8, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                            sel ? kc.w_pln : nullptr, kc.w_qkv, kc.w_att, kc.d_T);
                    else
                        k_w_attn3c<<<dim3(8, s_T ? s_T : TMAX), 256, 0, kc.st>>>(kc.w_apart, ATT_G, kc.d_pos, sel ? kc.w_pl : nullptr,
                                                                                 sel ? kc.w_pln : nullptr, kc.w_qkv, kc.w_att, kc.d_T);
                    if (!kv_first()) fill();
                    fmark(kc, "a:c");
                } else if (!skip("attn")) {
                    k_w_attn<<<dim3(8, TMAX), 256, 0, kc.st>>>(kc.w_qkv, L.Kc, L.Vc, kc.d_pos, DENSE_MAX, 1.f / 16.f, kc.w_sc, kc.w_att, kc.d_T);
                }
                bq8(kc, L.wo, kc.w_att, 2048, kc.w_part, N);
                if (iside && !sel) CK(cudaStreamWaitEvent(kc.st, kc.evj3, 0));
                mark(kc, "w_attn");
            }
            w_exchange_combine(kc, &L.hcf_di, true);   // the MoE half starts with its mixer
            l2_join(kc);
        } else {
            if (!skip("hc")) w_hc_mix(kc, L.hcf_norm, L.hcf_di, L.hcf_up);
            mark(kc, "w_hc_mix");
            // the shared expert's gate|up and swiglu on the second stream, beside the router and the routed experts (small graphs;
            // its down stays after the experts' down, so the sums are the same)
            static const bool side_on = [] { const char* e = std::getenv("Q4E_SIDE"); return !e || std::string(e) != "0"; }();
            static const int rw = [] { const char* v = std::getenv("Q4E_ROUTER_W"); return v ? std::atoi(v) : 0; }();
            const bool krouter = s_T && s_T <= TG;
            // the windows of up to TG: the router and the shared expert's gate|up + swiglu in one kernel, no second stream (5 Dec;
            // the same bits; Q4E_OFF=rsh: k_router and the second stream)
            const bool rsh = krouter && s_T <= 3 && rw != 4 && !skip("route") && !skip("shared") && !off("rsh") && L.sh_gu.q8;
            const bool side = side_on && s_T > 0 && !skip("shared") && !rsh && L.sh_gu.q8;
            if (rsh)
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T <= TG) {
                        const size_t sm = (size_t) T * (2048 + 256) * 4;
                        // a warp pair a router row (65 blocks of 4 rows, the same sums; Q4E_ON=rpair; 5 Dec: no faster than a warp a row,
                        // 33 blocks of 8: T 1 8.42-8.45 both, T 2 10.56 against 10.54)
                        if (on("rpair")) {
                            const int rb = (NEXP + 1 + 3) / 4;
                            k_router_sh<T, 4><<<rb + FFH / 8, 256, sm, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d,
                                                                                FFH, kc.w_shh);
                        } else {
                            const int rb = (NEXP + 1 + 7) / 8;
                            auto go = [&](auto b16) {   // Q4E_ON=rbf: the router's BF16 rows when the layer has them (the same sums)
                                constexpr bool B = decltype(b16)::value;
                                k_router_sh<T, 8, B><<<rb + FFH / 8, 256, sm, kc.st>>>(B ? (const float*) L.router_bf : (const float*) L.router.d,
                                                                                   kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel,
                                                                                   kc.w_wsel, rb, L.sh_gu.q8, L.sh_gu.q8d, FFH, kc.w_shh);
                            };
                            if (L.router_bf) go(std::true_type{});
                            else go(std::false_type{});
                        }
                    }
                });
            if (side) {
                CK(cudaEventRecord(kc.evf, kc.st));
                CK(cudaStreamWaitEvent(kc.st2, kc.evf, 0));
                s_side = true;
                bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                s_side = false;
                k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st2>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                CK(cudaEventRecord(kc.evj, kc.st2));
            }
            if (krouter && !rsh && !skip("route"))   // k_router: the same bits as k_bf32 + k_route3
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    // Q4E_ROUTER_W=4: 4 warps (rows) a block; 8 by default (one wave of blocks even with T x 8 KB of x each; 5 Dec: T 5
                    // 18.98 against 19.94 ms, T 4 16.38 / 16.68, T 1 8.78 / 8.83)
                    if constexpr (T <= TG) {
                        if (rw != 4 && L.router_bf)   // (Q4E_ON=rbf)
                            k_router<T, 8, true><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router_bf, kc.w_mixed, N, kc.w_rlog,
                                                                                       NEXP + 1, NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                        else if (rw != 4)
                            k_router<T, 8><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                 NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                        else
                            k_router<T, 4><<<(NEXP + 1 + 3) / 4, 128, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1,
                                                                                 NEXP + 1, kc.d_rcnt, kc.w_sel, kc.w_wsel);
                    }
                });
            // the windows of TG + 1 .. Q4E_ROUTERP_MAX (8): k_routerP, k_bf32's sums and the picks in one kernel (6 Dec, the same bits;
            // po99: T 6..8 -0.4..-0.5 ms; from 10 on +0.2..+0.5: 128 registers at T 16)
            const bool krp = !krouter && s_T > TG && s_T <= std::min(TS, envn("Q4E_ROUTERP_MAX", 8)) && L.router.type == T_F32;
            if (krp && !skip("route"))
                with_T([&](auto tt) {
                    constexpr int T = decltype(tt)::value;
                    if constexpr (T > TG)
                        k_routerP<T><<<(NEXP + 1 + 7) / 8, 256, 0, kc.st>>>((const float*) L.router.d, kc.w_mixed, N, kc.w_rlog, NEXP + 1, NEXP + 1,
                                                                          kc.d_rcnt, kc.w_sel, kc.w_wsel);
                });
            if (!krouter && !krp && !skip("route")) bf32(kc, L.router, kc.w_mixed, N, kc.w_rlog, NEXP + 1);
            if (!krouter && !krp && !skip("route")) k_route3<<<tg(), 32, 0, kc.st>>>(kc.w_rlog, NEXP + 1, kc.w_sel, kc.w_wsel);   // rows past T: harmless picks
            mark(kc, "w_route");
            if (kc.w_seldump && !Lover)
                CK(cudaMemcpyAsync(kc.w_seldump + (size_t) il * TMAX * TOPK, kc.w_sel, TMAX * TOPK * sizeof(int), cudaMemcpyDeviceToDevice, kc.st));
            if (!skip("moe")) dispatch_exp(L.gu_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY)) {
                    // the row groups of a token cut to the blocks that fit on the card at once (each block loops over its groups: no
                    // second wave of a few blocks; 126 registers, 2 blocks an SM at RPW 2); Q4E_OFF=moewave: the full grid
                    auto gy = [&](auto kern, int rpw) {
                        static const int bps = occupancy(kern, 256, 0);
                        const int full = blocks_for(TOPK * FFH, rpw);
                        // only the big windows gain (5 Dec: T 8 31.5 against 32.1 ms, T 16 58.9 / 60.3; T 3..5 lost 0.2-0.5 ms)
                        // Q4E_MOEWAVE_T: the least window with the capped grid (7 since 6 Dec, po99: T 7 27.18 -> 26.54 ms; at 6 T 6 lost 0.6)
                        static const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                        return off("moewave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                    };
                    if (!q6t(TY) && s_T >= 6 && on("moee")) {   // big windows: jobs, each row decoded once (k_w_moe_gue: the same bits)
                        if constexpr (!q6t(TY)) {
                            k_moe_jobs<<<1, TMAX * TOPK, 0, kc.st>>>(kc.w_sel, s_T * TOPK, kc.j_exp, kc.j_n, kc.j_p, kc.j_num);
                            k_w_sx<<<s_T, N / 32, 0, kc.st>>>(kc.w_mixed, kc.w_sx, kc.d_T);
                            k_w_moe_gue<TY><<<dim3(s_T * TOPK, FFH / 8), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n, kc.j_p,
                                                                                         kc.j_num, kc.w_mixed, kc.w_sx, kc.w_h, FFH);
                        }
                    } else if (s_T >= 6 && on("moejobs")) {   // the big windows: an expert read once for up to MJ of its tokens (5 Dec, the
                        // same sums a token; after TK-P100's FNX_ROUTE_SPLIT; Q4E_ON=moejobs; 5 Dec: slower, T 16 60.9 against 58.2 ms,
                        // T 8 32.8 / 30.9: a job's block holds an SM with 36 KB and stages its tokens for each of 16 row groups)
                        k_moe_jobs<<<1, TMAX * TOPK, 0, kc.st>>>(kc.w_sel, s_T * TOPK, kc.j_exp, kc.j_n, kc.j_p, kc.j_num);
                        if (TY == T_Q5_K)
                            k_w_moe_guj<TY, 1><<<dim3(s_T * TOPK, (FFH + 7) / 8), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n,
                                                                                                kc.j_p, kc.j_num, kc.w_mixed, kc.w_h, FFH);
                        else
                            k_w_moe_guj<TY, 2><<<dim3(s_T * TOPK, (FFH + 15) / 16), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.j_exp, kc.j_n,
                                                                                                 kc.j_p, kc.j_num, kc.w_mixed, kc.w_h, FFH);
                    } else if (s_T && TY == T_Q5_K)   // k_w_moe_gu3, the same bits; a row a warp for Q5_K (mb_moe.cu, 4 Dec: 28.3 -> 23.2 us at T = 1)
                        k_w_moe_gu3<TY, 1><<<dim3(s_T, gy(k_w_moe_gu3<TY, 1>, 1)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                                 kc.w_mixed, kc.w_h, FFH);
                    else if (s_T)
                        k_w_moe_gu3<TY, 2><<<dim3(s_T, gy(k_w_moe_gu3<TY, 2>, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                                 kc.w_mixed, kc.w_h, FFH);
                    else
                        k_w_moe_gu<TY><<<dim3(TMAX, blocks_for(TOPK * FFH, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                             kc.w_mixed, kc.w_h, FFH, 2, kc.d_T);
                } else if (s_T) {   // IQ3_S / IQ4_XS (UD-Q3_K_XL): k_w_moe_gu3's rows, the grid capped as the K-quants' from Q4E_MOEWAVE_T;
                    // Q4E_IQ_RPW=1|2|4 rows a warp (default: 1 in windows of one token, 2 in bigger ones; 12 Dec, two P100: T 1 8.32 /
                    // 8.44 ms with 1 / 2, T 16 49.15 / 47.87; 4 spills), IQ3_S's grid in shared memory unless Q4E_OFF=iqsmem (the same
                    // bits every way: 32 of 32 files)
                    static const int iqe = [] { const char* v = std::getenv("Q4E_IQ_RPW"); const int r = v ? std::atoi(v) : 0; return r == 1 || r == 2 || r == 4 ? r : 0; }();
                    const int iqr = iqe ? iqe : (s_T == 1 ? 1 : 2);
                    static const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                    const bool gs = !off("iqsmem");
                    auto go = [&](auto kern, int rpw) {
                        static const int bps = occupancy(kern, 256, 0);
                        const int full = blocks_for(TOPK * FFH, rpw);
                        const int gyn = off("moewave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                        kern<<<dim3(s_T, gyn), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel, kc.w_mixed, kc.w_h, FFH);
                    };
                    auto run_iq = [&](auto iqtag, int rpw) {   // GS=true only for IQ3_S (none of the other types reads the grid)
                        constexpr int RPW = decltype(iqtag)::value;
                        if constexpr (TY == T_IQ3_S) {
                            if (gs) go(k_w_moe_gu3<TY, RPW, true>, RPW);
                            else go(k_w_moe_gu3<TY, RPW, false>, RPW);
                        } else {
                            go(k_w_moe_gu3<TY, RPW, false>, RPW);
                        }
                    };
                    if (iqr == 1) run_iq(std::integral_constant<int, 1>{}, 1);
                    else if (iqr == 4) run_iq(std::integral_constant<int, 4>{}, 4);
                    else run_iq(std::integral_constant<int, 2>{}, 2);
                } else {   // the T-agnostic graph: the same sums a token (iq_qdot)
                    k_w_moe_gu<TY><<<dim3(TMAX, blocks_for(TOPK * FFH, 2)), 256, 0, kc.st>>>(L.gate_e, L.up_e, L.gu_rb, L.gu_eb, kc.w_sel,
                                                                                         kc.w_mixed, kc.w_h, FFH, 2, kc.d_T);
                }
            });
            mark(kc, "w_moe_gu");
            // the small graphs: no k_w_zero, the shared expert's down inside k_w_moe_down3 (after the second stream's gate|up)
            const bool fused = s_T && !skip("moe") && !skip("shared") && !off("shdown") && L.sh_down.q8;
            if (!fused) k_w_zero<<<dim3(N / 256, tg()), 256, 0, kc.st>>>(kc.w_part, N, kc.d_T);
            if (fused) {
                if (side) {
                    CK(cudaStreamWaitEvent(kc.st, kc.evj, 0));
                } else if (!rsh) {
                    bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                    k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                }
            }
            if (!skip("moe")) dispatch_dn(L.d_type, [&](auto ty) {
                constexpr int TY = decltype(ty)::value;
                if constexpr (TY == T_Q4_K || TY == T_Q5_K || q6t(TY)) {
                    // Q4E_ON=dwave (7 Dec, P1b): windows of Q4E_MOEWAVE_T (7) and more cap the row groups to the blocks that fit at once,
                    // as k_w_moe_gu3's (each block loops over its groups: no second wave)
                    auto dgy = [&](auto kern) {
                        static const int bps = occupancy(kern, 256, 0);
                        static const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                        const int full = blocks_for(N, 2);
                        return !on("dwave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                    };
                    if (fused)   // k_w_moe_down3: the same bits
                        k_w_moe_down3<TY, 2, true><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, true>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, L.sh_down.q8, L.sh_down.q8d, kc.w_shh, kc.w_rlog + NEXP,
                            NEXP + 1);
                    else if (s_T)
                        k_w_moe_down3<TY, 2, false><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, false>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, nullptr, nullptr, nullptr, nullptr, 0);
                    else
                        k_w_moe_down<TY><<<dim3(TMAX, blocks_for(N, 2)), 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h,
                                                                                         kc.w_part, 2, kc.d_T);
                } else if constexpr (iq_type(TY)) {
                    auto dgy = [&](auto kern) {
                        static const int bps = occupancy(kern, 256, 0);
                        static const int wt = [] { const char* v = std::getenv("Q4E_MOEWAVE_T"); return v ? std::atoi(v) : 7; }();
                        const int full = blocks_for(N, 2);
                        return !on("dwave") || s_T < wt ? full : std::min(full, std::max(1, (nsm() * bps + s_T - 1) / s_T));
                    };
                    if (fused)
                        k_w_moe_down3<TY, 2, true><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, true>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, L.sh_down.q8, L.sh_down.q8d, kc.w_shh, kc.w_rlog + NEXP,
                            NEXP + 1);
                    else if (s_T)
                        k_w_moe_down3<TY, 2, false><<<dim3(s_T, dgy(k_w_moe_down3<TY, 2, false>)), 256, 0, kc.st>>>(
                            L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h, kc.w_part, nullptr, nullptr, nullptr, nullptr, 0);
                    else
                        k_w_moe_down<TY><<<dim3(TMAX, blocks_for(N, 2)), 256, 0, kc.st>>>(L.down_e, L.d_rb, L.d_eb, kc.w_sel, kc.w_wsel, kc.w_h,
                                                                                         kc.w_part, 2, kc.d_T);
                } else
                    throw std::runtime_error("q4e: window experts must be K-quants");
            });
            mark(kc, "w_moe_down");
            if (!skip("shared") && !fused) {
                if (side) {
                    CK(cudaStreamWaitEvent(kc.st, kc.evj, 0));
                } else if (!rsh) {
                    bq8(kc, L.sh_gu, kc.w_mixed, N, kc.w_shgu, 2 * FFH);
                    k_w_swiglu<<<dim3(1, tg()), FFH, 0, kc.st>>>(kc.w_shgu, kc.w_shh, FFH, 2 * FFH, kc.d_T);
                }
                bq8(kc, L.sh_down, kc.w_shh, FFH, kc.w_part, N, 1.f, 1, kc.w_rlog + NEXP, NEXP + 1);
            }
            mark(kc, "w_shared");
            // the next part starts with its mixer, but for PLE's layer (PLE reads res first) and the MTP layer (m_out copies res first)
            w_exchange_combine(kc, Lover ? &kc.hh_down : il + 1 < NL ? &kc.L[il + 1].hca_di : &kc.head_down,
                               !Lover && (il + 1 >= NL || !kc.L[il + 1].ple));
            l2_join(kc);
        }
    }
    // ---- conversation slots (the windows of several conversations; one conversation runs the graphs above, unchanged)
    int nslot = 1;
    std::vector<int> sctx{MAXPOS};         // slot s's positions (slot 0: MAXPOS; the extra slots' can differ, Q4E_SLOT_CTX)
    int scap(int s) const { return s == 0 ? MAXPOS : sctx[(size_t) s]; }
    std::vector<std::vector<int>> shist;   // slot s >= 1's tokens (slot 0's: hist)
    std::vector<int>& slot_hist(int s) { return s == 0 ? hist : shist[s]; }
    const std::vector<int>& slot_hist(int s) const { return s == 0 ? hist : shist[s]; }
    // a slot's bytes on a card (its K/V for ctx positions, the indexer's keys, the recurrent states)
    size_t slot_bytes(int ctx) const {
        size_t b = 0;
        const size_t kvpair = 2 * kv_row_bytes_h() / 4;   // K and V, a position a layer, in b's units (4 bytes each)
        for (const auto& L : k[0].L) {
            if (L.Kc) b += (size_t) ctx * kvpair;
            if (L.Kraw) b += (size_t) (ctx / 4) * IDX_D / 2;   // the pooled keys f16 (the raw ones in host memory)
            if (L.S) b += (size_t) 16 * HS * HS;
            if (L.conv_st) b += (size_t) 3 * 4096;
            if (L.ple_hist) b += (size_t) 9 * D;
        }
        if (k[0].mtp.Kc) {   // the MTP layer's: one more linear K/V row (positions 1 .. ctx) and one more pooled block; ring: only its cells
            const int mr = k[0].mtp.kt.ring;
            const size_t rows = mr ? std::min((size_t) 2 * mr, (size_t) ctx + 1) : (size_t) ctx + 1;
            const size_t blocks = k[0].mtp.Kpool ? (mr ? std::min((size_t) (mr / 2), (size_t) (ctx / 4 + 1)) : (size_t) (ctx / 4 + 1)) : 0;
            b += rows * kvpair + blocks * IDX_D / 2;
        }
        if (VISION) b += (size_t) ctx * 3;   // each extra slot's rtab (srt): 3 ints a position = 3 four-byte units
        // the slot's small fixed allocations: its snapshot-copy table and its extra row in every card's SPtr table
        size_t fixed = (size_t) (NL + 1) * sizeof(SPtr);
        for (const auto& L : k[0].L) fixed += (size_t) (!!L.snapS + !!L.snapC + !!L.snapP) * sizeof(SnapCopy);
        return 4 * b + (fixed + 3) / 4 * 4;
    }
    // n slots, extra slot s with K/V for slot_ctx_of(ctxs, s) positions (slot 0: the Layer fields, the two tiers' when K/V has them;
    // the others on the cards)
    void setup_slots(int n, const std::vector<int>& ctxs) {
        nslot = std::max(1, std::min(n, TMAX));
        sctx.assign((size_t) nslot, MAXPOS);
        for (int s = 1; s < nslot; ++s) sctx[(size_t) s] = std::min(slot_ctx_of(ctxs, s), MAXPOS) / 256 * 256;
        shist.assign(nslot, {});
        tail_pos.assign((size_t) nslot, 0);
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            kc.slots.assign(nslot, {});
            for (int s = 0; s < nslot; ++s) {
                Card::Slot& S = kc.slots[s];
                const bool own = s == 0;
                const int slot_ctx = scap(s);
                S.ctx = slot_ctx;
                for (auto& L : kc.L) {
                    S.Kc.push_back(L.Kc ? (own ? L.Kc : halloc((size_t) slot_ctx * kv_row_hs())) : nullptr);
                    S.Vc.push_back(L.Vc ? (own ? L.Vc : halloc((size_t) slot_ctx * kv_row_hs())) : nullptr);
                    S.Kraw.push_back(L.Kraw ? (own ? L.Kraw : hmapped((size_t) slot_ctx * IDX_D)) : nullptr);
                    S.Kpool.push_back(L.Kpool ? (own ? L.Kpool : halloc((size_t) (slot_ctx / 4) * IDX_D)) : nullptr);
                    S.S.push_back(L.S ? (own ? L.S : dalloc((size_t) 16 * HS * HS)) : nullptr);
                    S.conv.push_back(L.conv_st ? (own ? L.conv_st : dalloc((size_t) 3 * 4096)) : nullptr);
                    S.ple.push_back(L.ple_hist ? (own ? L.ple_hist : dalloc((size_t) 9 * D)) : nullptr);
                }
                if (kc.mtp.Kc) {
                    const int mr = kc.mtp.kt.ring;
                    const size_t mrows = mr ? std::min((size_t) 2 * mr, (size_t) slot_ctx + 1) : (size_t) slot_ctx + 1;
                    const size_t mblocks = mr ? std::min((size_t) (mr / 2), (size_t) (slot_ctx / 4 + 1)) : (size_t) slot_ctx / 4 + 1;
                    S.mKc = own ? kc.mtp.Kc : halloc(mrows * kv_row_hs());
                    S.mVc = own ? kc.mtp.Vc : halloc(mrows * kv_row_hs());
                    if (kc.mtp.Kraw) S.mKraw = own ? kc.mtp.Kraw : hmapped(mrows * IDX_D);
                    if (kc.mtp.Kpool) S.mKpool = own ? kc.mtp.Kpool : halloc(mblocks * IDX_D);
                }
                if (own) {
                    S.ctab = kc.d_ctab, S.nctab = kc.n_ctab;
                } else {   // the snapshots' buffers are the window's (a slot's rows from its base), the states its own
                    std::vector<SnapCopy> tab;
                    for (size_t l = 0; l < kc.L.size(); ++l) {
                        const Layer& L = kc.L[l];
                        if (L.snapS) tab.push_back({L.snapS, S.S[l], 16 * HS * HS});
                        if (L.snapC) tab.push_back({L.snapC, S.conv[l], 3 * 4096});
                        if (L.snapP) tab.push_back({L.snapP, S.ple[l], 9 * D});
                    }
                    S.nctab = (int) tab.size();
                    S.ctab = (SnapCopy*) upload(tab.data(), tab.size() * sizeof(SnapCopy));
                }
            }
            kc.nsl = nslot;
            std::vector<SPtr> tab((size_t) (NL + 1) * nslot);
            for (int s = 0; s < nslot; ++s) {
                const Card::Slot& S = kc.slots[s];
                for (int l = 0; l < NL; ++l)
                    tab[(size_t) l * nslot + s] = {S.S[l], S.conv[l], S.ple[l], S.Kc[l], S.Vc[l], S.Kraw[l], S.Kpool[l]};
                tab[(size_t) NL * nslot + s] = {nullptr, nullptr, nullptr, S.mKc, S.mVc, S.mKraw, S.mKpool};
                tab[(size_t) NL * nslot + s].ring = kc.mtp.kt.ring;
            }
            kc.d_sp = (SPtr*) upload(tab.data(), tab.size() * sizeof(SPtr));
            kc.h_sp = tab;   // (set_slot_images points a slot's rtab at its table)
            sgeo.resize((size_t) nslot);
            kc.srt.assign((size_t) nslot, nullptr);
            for (int s = 1; s < nslot && VISION; ++s) CK(cudaMalloc(&kc.srt[(size_t) s], (size_t) scap(s) * 3 * 4));
            CK(cudaMalloc(&kc.d_mt, sizeof(MTab)));
            CK(cudaMalloc(&kc.d_mtm, sizeof(MTab)));
            CK(cudaMemset(kc.d_mt, 0, sizeof(MTab)));
            CK(cudaMemset(kc.d_mtm, 0, sizeof(MTab)));
            CK(cudaHostAlloc(&kc.h_mt, sizeof(MTab), cudaHostAllocDefault));
            CK(cudaHostAlloc(&kc.h_mtm, sizeof(MTab), cudaHostAllocDefault));
            const int one = 1, zero = 0;
            CK(cudaMalloc(&kc.d_one, 4));
            CK(cudaMalloc(&kc.d_zero, 4));
            CK(cudaMemcpy(kc.d_one, &one, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(kc.d_zero, &zero, 4, cudaMemcpyHostToDevice));
        }
        if (nslot > 1) {
            size_t fr, tot;
            CK(cudaMemGetInfo(&fr, &tot));
            std::string sizes;
            for (int s = 1; s < nslot; ++s) sizes += (s > 1 ? "," : "") + std::to_string(scap(s));
            std::fprintf(stderr, "q4e: %d conversation slots (the extra ones %s positions), %.2f GB left on card 1\n", nslot, sizes.c_str(), fr / 1e9);
        }
    }
    // slot `from`'s state (its first npos positions) into slot `to` (npos within both), and its tokens
    void copy_slot(int from, int to, int npos) {
        if (from < 0 || to < 0 || from >= nslot || to >= nslot || from >= (int) k[0].slots.size() || to >= (int) k[0].slots.size())
            throw std::runtime_error("q4e: copy_slot: slot outside 0 .. " + std::to_string(nslot - 1));
        if (npos < 0 || npos > scap(from) || npos > scap(to))
            throw std::runtime_error("q4e: copy_slot: " + std::to_string(npos) + " positions do not fit slot " + std::to_string(from) + "/" +
                                     std::to_string(to));
        if (npos > (int) slot_hist(from).size())
            throw std::runtime_error("q4e: copy_slot: slot " + std::to_string(from) + " has " + std::to_string(slot_hist(from).size()) +
                                     " tokens, not " + std::to_string(npos));
        if (from == to) return;
        if ((int) tail_pos.size() < nslot) tail_pos.resize((size_t) nslot, 0);
        const int tp = tail_on && npos > 0 && tail_pos[(size_t) from] == npos ? npos : 0;
        const int mring = k[0].mtp.kt.ring;
        const int mrows = mring ? (int) std::min((size_t) 2 * mring, (size_t) npos + 1) : npos + 1;
        const int mblocks = mring ? (int) std::min((size_t) (mring / 2), (size_t) (npos / 4 + 1)) : npos / 4 + 1;   // ring: its cells
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            const Card::Slot &A = kc.slots[from], &B = kc.slots[to];
            auto cp = [&](auto* d, const auto* sr, size_t n) {
                if (d && sr && n) CK(cudaMemcpyAsync(d, sr, n * sizeof(*d), cudaMemcpyDefault, kc.st));
            };
            // K / V rows 0 .. rows-1: slot 0 with two tiers has every row in host memory (attn_prep writes them through), so they come
            // from there; into it they go there and, when they fit the cache, into their own blocks' slots too (the identity, 6 Dec),
            // else its cache is emptied (every block read from host memory until a window takes it)
            auto kv = [&](__half* dK, __half* dV, const KvTier& dt, const __half* sK, const __half* sV, const KvTier& st, int rows, int nb,
                          int cache_rows) {
                const size_t n = (size_t) rows * kv_row_hs();
                cp(dt.bt ? dt.Kh : dK, st.bt ? st.Kh : sK, n);
                cp(dt.bt ? dt.Vh : dV, st.bt ? st.Vh : sV, n);
                if (!dt.bt) return;
                if (rows <= cache_rows) {
                    const int cr = std::min(rows, cache_rows);
                    const size_t nc = (size_t) cr * kv_row_hs();
                    cp(dK, st.bt ? st.Kh : sK, nc);
                    cp(dV, st.bt ? st.Vh : sV, nc);
                    k_kv_ident<<<256, 256, 0, kc.st>>>(dt, nb);
                    return;
                }
                CK(cudaMemsetAsync(dt.bt, 0xFF, (size_t) nb * 4, kc.st));
                CK(cudaMemsetAsync(dt.own, 0xFF, (size_t) dt.cb * 4, kc.st));
                CK(cudaMemsetAsync(dt.ref, 0, (size_t) dt.cb, kc.st));
                CK(cudaMemsetAsync(dt.hand, 0, 4, kc.st));
                CK(cudaMemsetAsync(dt.idn, 0, 4, kc.st));
            };
            const KvTier none{};
            kv(B.mKc, B.mVc, (to == 0 && !mring) ? kc.mtp.kt : none, A.mKc, A.mVc, (from == 0 && !mring) ? kc.mtp.kt : none, mrows,
               MAXPOS / 4 + 1, kv_cache + 1);
            cp(B.mKraw, A.mKraw, (size_t) mrows * IDX_D);
            cp(B.mKpool, A.mKpool, (size_t) mblocks * IDX_D);
            for (size_t l = 0; l < A.Kc.size(); ++l) {
                if (A.Kc[l])
                    kv(B.Kc[l], B.Vc[l], to == 0 ? kc.L[l].kt : none, A.Kc[l], A.Vc[l], from == 0 ? kc.L[l].kt : none, npos,
                       MAXPOS / 4, kv_cache);
                cp(B.Kraw[l], A.Kraw[l], (size_t) npos * IDX_D);
                cp(B.Kpool[l], A.Kpool[l], (size_t) (npos / 4) * IDX_D);
                cp(B.S[l], A.S[l], (size_t) 16 * HS * HS);
                cp(B.conv[l], A.conv[l], (size_t) 3 * 4096);
                cp(B.ple[l], A.ple[l], (size_t) 9 * D);
            }
            if (tp) CK(cudaMemcpyAsync(kc.tail_h + (size_t) to * D, kc.tail_h + (size_t) from * D, (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
            CK(cudaStreamSynchronize(kc.st));
        }
        tail_pos[(size_t) to] = tp;
        slot_hist(to) = slot_hist(from);
        set_slot_images(to, geo_upto(from, npos));   // its pictures' positions go with it
    }
    // ---- parked conversations (6 Dec; Q4E_PARK_MIB a card, 4000): a slot's conversation copied to page-locked host memory before
    // something writes over it, and back into a slot when a prompt starts with all of it (Strata's conversation cache does this for
    // its engine). A card's bytes in the order each_slot_buf visits them, in a pool of page-locked memory a card (made at the first
    // park: page-locking each one's own took ~125 ms of its ~130), first fit
    struct Parked {
        std::vector<int> toks;
        std::vector<Image> geo;   // its pictures (no rows)
        uint8_t* h[2] = {};
        size_t off = 0, bytes = 0;   // its place in the pools, its size (a card's)
        long used = 0;               // the last park or bring back (the oldest goes first)
        long conv = 0;               // its conversation (exact-prefix chain; Q4E_PARK_MAX_CONV)
        bool pin = false;            // never thrown out to make room (a decoding conversation parked for a moment)
        bool prompt = false;         // a prompt as read (park_slot at_ckpt), not a whole conversation
        std::vector<float> tail[2];  // the target residual tail row (at tpos - 1), a card
        int tpos = 0;                // tpos positions parked (0: no tail row)
    };
    std::vector<Parked> park;
    uint8_t* park_pool[2] = {};
    size_t park_used = 0;
    long park_clock = 0;
    long park_next_conv = 1;
    std::map<long, std::vector<int>> park_convs;   // conversation id -> shortest exact-prefix snapshot ever parked for it (survives trimming)
    long park_guard = -1;   // the used stamp of the parked conversation park_touch marked: the next park_slot does not throw it out
    // --conversation-cache-mib (serve_main sets it from the args before the first park_cap()): q4e's conversation cache IS the
    // park pool, so a flag above 0 sets its budget. The templates pass 0 ("not given": the flag used to be ignored, and a 0
    // here must not turn parking off); Q4E_PARK_MIB wins when both are set (said once); neither: 4000 a card, as before
    static inline long cache_flag_mib = -1;
    static void set_cache_mib(long mib) { cache_flag_mib = mib; }
    static size_t park_cap() {
        static const size_t v = [] {
            if (std::getenv("Q4E_PARK_MIB")) {
                const long m = (long) env_int64("Q4E_PARK_MIB", 0, 0, 1LL << 20);
                if (cache_flag_mib > 0 && m != cache_flag_mib)
                    std::fprintf(stderr, "q4e serve: --conversation-cache-mib %ld ignored: Q4E_PARK_MIB=%ld wins\n", cache_flag_mib, m);
                return (size_t) m << 20;
            }
            return (size_t) (cache_flag_mib > 0 ? cache_flag_mib : 4000) << 20;
        }();
        return v;
    }
    // Q4E_PARK_MAX_CONV, validated at startup (serve_main calls this before loading) rather than at the first park
    static int park_max_conv() {
        static const int v = env_int("Q4E_PARK_MAX_CONV", 0, 0, 1 << 20);   // 0: keep as many as fit (LRU by bytes)
        return v;
    }
    // Q4E_PARK_MAX_SNAP, validated at startup the same way: most snapshots kept for one conversation (0: unlimited)
    static int park_max_snap() {
        static const int v = env_int("Q4E_PARK_MAX_SNAP", 0, 0, 1 << 20);
        return v;
    }
    // the first gap of bytes in the pools (SIZE_MAX: none)
    size_t park_fit(size_t bytes) const {
        std::vector<std::pair<size_t, size_t>> u;
        for (const Parked& p : park) u.push_back({p.off, p.off + p.bytes});
        std::sort(u.begin(), u.end());
        size_t at = 0;
        for (const auto& r : u) {
            if (r.first >= at + bytes) return at;
            at = std::max(at, r.second);
        }
        return at + bytes <= park_cap() ? at : SIZE_MAX;
    }
    // f(pointer, bytes, state, host) for slot s's state for its first npos positions on card kc: each layer's K and V rows (slot 0 in
    // two tiers: its host rows, which hold every row), raw and pooled keys, recurrent states (state: true), PLE's history (too); then
    // the MTP layer's. host: the bytes are in (mapped) host memory (the copies of those go by the CPU: 6 Dec, through cudaMemcpy a
    // conversation of 1.4k tokens took ~150 ms)
    template <class F>
    void each_slot_buf(Card& kc, int s, int npos, F f) {
        const Card::Slot& S = kc.slots[(size_t) s];
        const KvTier none{};
        auto kv = [&](__half* K, __half* V, const KvTier& t) {
            if (!K) return;
            f((void*) (t.bt ? t.Kh : K), (size_t) npos * kv_row_bytes_h(), false, t.bt != nullptr);
            f((void*) (t.bt ? t.Vh : V), (size_t) npos * kv_row_bytes_h(), false, t.bt != nullptr);
        };
        for (size_t l = 0; l < kc.L.size(); ++l) {
            kv(S.Kc[l], S.Vc[l], s == 0 ? kc.L[l].kt : none);
            if (S.Kraw[l]) f((void*) S.Kraw[l], (size_t) npos * IDX_D * 2, false, true);
            if (S.Kpool[l]) f((void*) S.Kpool[l], (size_t) (npos / 4) * IDX_D * 2, false, false);
            if (S.S[l]) f((void*) S.S[l], (size_t) 16 * HS * HS * 4, true, false);
            if (S.conv[l]) f((void*) S.conv[l], (size_t) 3 * 4096 * 4, true, false);
            if (S.ple[l]) f((void*) S.ple[l], (size_t) 9 * D * 4, true, false);
        }
        const int mring = kc.mtp.kt.ring;
        const int mrows = mring ? (int) std::min((size_t) 2 * mring, (size_t) npos + 1) : npos + 1;
        const int mblocks = mring ? (int) std::min((size_t) (mring / 2), (size_t) (npos / 4 + 1)) : npos / 4 + 1;   // ring: its cells
        if (S.mKc) {
            const KvTier& t = (s == 0 && !mring) ? kc.mtp.kt : none;
            f((void*) (t.bt ? t.Kh : S.mKc), (size_t) mrows * kv_row_bytes_h(), false, t.bt != nullptr);
            f((void*) (t.bt ? t.Vh : S.mVc), (size_t) mrows * kv_row_bytes_h(), false, t.bt != nullptr);
        }
        if (S.mKraw) f((void*) S.mKraw, (size_t) mrows * IDX_D * 2, false, true);
        if (S.mKpool) f((void*) S.mKpool, (size_t) mblocks * IDX_D * 2, false, false);
    }
    // slot s's conversation into the parked ones (none shorter than Q4E_PARK_MIN, 256; not twice; the oldest go to make room).
    // at_ckpt (slot 0): as it was at its checkpoint (ck_pos: a prompt read's last token but one; its rows up to there and the
    // recurrent states the checkpoint holds), so the same prompt sent again reads only its last token
    void park_slot(int s, bool at_ckpt = false) {
        // Validate the knobs before consuming the guard: a malformed value throws without disarming park_guard.
        static const int pmin = env_int("Q4E_PARK_MIN", 256, 0, MAXPOS);
        static const size_t extra_budget = (size_t) env_int("Q4E_PARK_EXTRA_MIB", 384, 0, 4096) * 1024 * 1024;
        static const int max_conv = park_max_conv();
        static const int max_snap = park_max_snap();
        const long guard = park_guard;   // (one park_slot only, whatever it does)
        park_guard = -1;
        if (at_ckpt && (s != 0 || ck_pos < 0 || ck_pos > (int) hist.size())) return;
        const std::vector<int> h(slot_hist(s).begin(), slot_hist(s).begin() + (at_ckpt ? ck_pos : (long) slot_hist(s).size()));
        const int npos = (int) h.size();
        if (npos < pmin || !park_cap()) return;
        long dup = -1;
        for (size_t i = 0; i < park.size(); ++i)
            if (park[i].toks == h) { dup = (long) i; break; }
        size_t bytes = 0;
        if (dup < 0) {
            each_slot_buf(k[0], s, npos, [&](void*, size_t n, bool, bool) { bytes += n; });
            if (bytes > park_cap()) {
                std::fprintf(stderr, "q4e: slot %d's conversation (%d tokens, %.1f MB a card) not parked: larger than the park pool\n",
                             s, npos, (double) bytes / 1e6);
                return;
            }
        }
        const auto pt0 = std::chrono::steady_clock::now();
        // Room (11 Dec, two Hermes agents at once: of 9 prompts of the agent with the shorter conversation, 7 were read again
        // whole, ~35-49 s each, and once the longer one's 128k, 78 s, both thrown out of a pool they fitted in together: first
        // fit left gaps a growing conversation no longer fit in, its turn parking a little more than the last turn took). When
        // no gap fits and the room is there in all, the pool is compacted (~0.15 ms a MB moved, a thread a card). When it is
        // not, the oldest unpinned snapshot goes (never the park_touch guard, and never one kept below). A prompt parked as
        // read (at_ckpt) can be the retry checkpoint for a reply cut at the thinking budget or rewritten (tool call in another
        // form): the same prompt sent again goes on from the turn's prompt only, not from the whole conversation
        auto common = [&](const Parked& q) {
            const size_t m = std::min(q.toks.size(), h.size());
            return (size_t) (std::mismatch(q.toks.begin(), q.toks.begin() + (long) m, h.begin()).first - q.toks.begin());
        };
        // Q4E_PARK_MAX_CONV: a snapshot's conversation is its exact-prefix chain. park_convs keeps each conversation's
        // shortest parked prefix, so the chain survives trimming (a branch still joins after its linking ancestor was
        // evicted). h extending a root joins the conversation with the longest matching root; a shorter retry checkpoint
        // h joins a single conversation whose root it is a prefix of (if it is a prefix of several roots it is ambiguous:
        // a new conversation, never merging the others). Distinct conversations sharing only a preamble stay separate.
        auto is_prefix = [](const std::vector<int>& a, const std::vector<int>& b) {
            return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
        };
        long hconv = 0;
        bool hconv_new = false;
        bool root_shorter = false;
        if (dup >= 0) {
            hconv = park[(size_t) dup].conv;
            if (!hconv) park[(size_t) dup].conv = hconv = park_next_conv++;
            if (park_convs.find(hconv) == park_convs.end()) park_convs[hconv] = h;
        } else {
            long best = -1;
            size_t best_len = 0;
            long rev = -1;
            int rev_n = 0;
            for (const auto& kv : park_convs) {
                const std::vector<int>& root = kv.second;
                if (h.empty() || root.empty()) continue;
                if (is_prefix(root, h)) {
                    if (best < 0 || root.size() > best_len || (root.size() == best_len && kv.first < best))
                        best = kv.first, best_len = root.size();
                } else if (h.size() < root.size() && is_prefix(h, root)) {
                    ++rev_n;
                    rev = kv.first;
                }
            }
            if (best >= 0) {
                hconv = best;
            } else if (rev_n == 1) {
                hconv = rev, root_shorter = true;
            } else {
                hconv = park_next_conv++;   // reserved now so a failed park never reuses the id
                hconv_new = true;
            }
        }
        // A snapshot is superseded only by an exact prefix extension (non-empty q, q.toks is a prefix of h) in the same
        // conversation. No fuzzy similarity: distinct conversations sharing a preamble/branch are not erased early (they stay
        // until pool pressure); a shorter snapshot never erases a longer one (h.size() >= q.toks.size())
        auto lineage = [&](const Parked& q) {
            return q.conv == hconv && !q.toks.empty() && q.toks.size() <= h.size() && common(q) == q.toks.size();
        };
        // (17 Dec: the 12 GiB pool filled with ~34 snapshots of 3 conversations, older forms and prompt checkpoints piling up
        // until parking evicted one and compacted ~12 GB, ~2 s a park). A newer snapshot of a conversation drops its exact
        // prefix ancestors at once. It keeps one primary prompt checkpoint (longest, newest) as a hard-protected snapshot
        // against supersession drops and byte-pressure eviction (Q4E_PARK_MAX_SNAP trim can still evict it as an ordinary
        // snapshot) and, as best-effort soft retention within Q4E_PARK_EXTRA_MIB a card, extra prompt checkpoints first and
        // old full bases only if they fit what is left (full bases larger than the leftover budget are dropped); 100k-token
        // prompts are not parked at_ckpt anyway (Q4E_PARK_PROMPT_MAX). Soft extras use idle headroom: under pool pressure
        // they are evicted before unrelated snapshots and the primary (the max-snap trim may also count them). Pinned/guard
        // entries stay. Extras count toward Q4E_PARK_MAX_SNAP.
        // (Earlier: one prompt checkpoint per lineage left CP1 lost when CP2, CP3 parked; an ancestor CP1 is needed by a retry
        // going back to P1. The extra budget keeps the recent chain without retaining every turn's full prompt forever.)
        std::vector<long> keep;
        long primary = -1;
        {
            std::vector<long> cand;
            for (size_t i = 0; i < park.size(); ++i) {
                const Parked& q = park[i];
                if (q.pin || q.used == guard || !lineage(q) || (long) i == dup) continue;
                cand.push_back((long) i);
                if (q.prompt && (primary < 0 || q.toks.size() > park[(size_t) primary].toks.size() ||
                                 (q.toks.size() == park[(size_t) primary].toks.size() && q.used > park[(size_t) primary].used)))
                    primary = (long) i;
            }
            if (primary >= 0) keep.push_back(primary);
            std::sort(cand.begin(), cand.end(), [&](long a, long b) {
                const Parked& A = park[(size_t) a], &B = park[(size_t) b];
                if (A.prompt != B.prompt) return A.prompt;   // prompt checkpoints first
                if (A.toks.size() != B.toks.size()) return A.toks.size() > B.toks.size();
                return A.used > B.used;
            });
            size_t extra = 0;
            for (long i : cand) {
                if (i == primary) continue;
                if (extra + park[(size_t) i].bytes <= extra_budget) {
                    keep.push_back(i);
                    extra += park[(size_t) i].bytes;
                }
            }
        }
        auto kept = [&](long i) {
            for (long k : keep) if (k == i) return true;
            return false;
        };
        auto hard = [&](long i) { return i == primary; };
        auto may_drop = [&](long i) {
            const Parked& q = park[(size_t) i];
            return !q.pin && q.used != guard && !kept(i) && i != dup && lineage(q);
        };
        int dropped = 0;
        size_t dropped_bytes = 0, dropped_toks = 0;
        for (size_t i = 0; i < park.size(); ++i)
            if (may_drop((long) i)) ++dropped, dropped_bytes += park[i].bytes, dropped_toks += park[i].toks.size();
        // Never prune or evict when even dropping these and every evictable entry (soft extras included) cannot make room
        // for the new snapshot (pinned snapshots and the retained prompt checkpoint filling the pool): the park fails and the
        // snapshots stay. With Q4E_PARK_MAX_SNAP the trim below can also evict the primary when the quota forces it; count
        // its bytes here only when the simulated trim would actually pick it.
        if (dup < 0) {
            size_t evictable = 0;
            for (size_t i = 0; i < park.size(); ++i) {
                const Parked& q = park[i];
                if (!q.pin && q.used != guard && !hard((long) i) && !may_drop((long) i)) evictable += q.bytes;
            }
            if (max_snap > 0 && primary >= 0) {
                long in_conv = 0;
                std::vector<long> cand;
                for (size_t i = 0; i < park.size(); ++i) {
                    if (may_drop((long) i)) continue;
                    const Parked& q = park[i];
                    if (q.conv != hconv) continue;
                    ++in_conv;
                    if (!q.pin && q.used != guard) cand.push_back((long) i);
                }
                const long need = in_conv + 1 - (long) max_snap;
                if (need > 0) {
                    auto sim_used = [&](long i) -> long long {
                        const long long base = 1000000000000LL;   // keep restamps below make all kept newer than non-kept
                        for (size_t k = 0; k < keep.size(); ++k)
                            if (keep[k] == i) return base + (long long) (keep.size() - k);   // primary (first) newest
                        return park[(size_t) i].used;
                    };
                    std::sort(cand.begin(), cand.end(), [&](long a, long b) {
                        const Parked& A = park[(size_t) a], &B = park[(size_t) b];
                        const int ra = A.prompt == at_ckpt ? 1 : 0, rb = B.prompt == at_ckpt ? 1 : 0;
                        if (ra != rb) return ra > rb;
                        return sim_used(a) < sim_used(b);
                    });
                    for (size_t k = 0; k < cand.size() && (long) k < need; ++k)
                        if (cand[k] == primary) {
                            evictable += park[(size_t) primary].bytes;
                            break;
                        }
                }
            }
            if (park_used - dropped_bytes - evictable + bytes > park_cap()) {
                std::fprintf(stderr, "q4e: slot %d's conversation (%d tokens, %.1f MB a card) not parked: the pool cannot fit it beside the snapshots that cannot be evicted\n",
                             s, npos, (double) bytes / 1e6);
                return;
            }
        }
        auto log_dropped = [&] {
            if (dropped)
                std::fprintf(stderr, "q4e: dropped %d superseded parked snapshots of the conversation (%zu tokens, %.1f MB a card)\n",
                             dropped, dropped_toks, (double) dropped_bytes / 1e6);
        };
        auto evict = [&](long o, const char* why) {
            std::fprintf(stderr, "q4e: parked conversation of %zu tokens thrown out (%s)\n", park[(size_t) o].toks.size(), why);
            const long c = park[(size_t) o].conv;
            park_used -= park[(size_t) o].bytes;
            park.erase(park.begin() + o);
            keep.erase(std::remove(keep.begin(), keep.end(), o), keep.end());
            for (long& k : keep) if (o < k) --k;
            if (primary == o) primary = -1;
            else if (primary > o) --primary;
            if (dup == o) dup = -1;
            else if (dup > o) --dup;
            if (c && c != hconv) {
                bool left = false;
                for (const Parked& q : park)
                    if (q.conv == c) { left = true; break; }
                if (!left) park_convs.erase(c);
            }
        };
        // Q4E_PARK_MAX_SNAP: keep at most max_snap snapshots (prompt checkpoints and branches included) of hconv.
        // `room` is how many new snapshots the caller is about to add (1 for a new park, 0 for a duplicate refresh),
        // and index `protect` (the duplicate, or -1) stays. A new prompt checkpoint evicts old prompt checkpoints first
        // (keeping full snapshots it can resume from) and a new full snapshot evicts old full snapshots first; within a
        // kind the least recently used goes first. Pinned and guarded snapshots are never dropped; if they fill the
        // quota, the cap is exceeded for this park and logged.
        auto trim_conv = [&](long protect, size_t room) {
            if (!max_snap) return;
            for (;;) {
                size_t in_conv = 0;
                for (const Parked& q : park)
                    if (q.conv == hconv) ++in_conv;
                if (in_conv + room <= (size_t) max_snap) break;
                long victim = -1;
                int vrank = -1;
                for (size_t i = 0; i < park.size(); ++i) {
                    const Parked& q = park[i];
                    if (q.conv != hconv || (long) i == protect || q.pin || q.used == guard) continue;
                    const int rank = (q.prompt == at_ckpt) ? 1 : 0;
                    if (victim < 0 || rank > vrank || (rank == vrank && q.used < park[(size_t) victim].used)) {
                        victim = (long) i;
                        vrank = rank;
                    }
                }
                if (victim < 0) {
                    std::fprintf(stderr, "q4e: parked snapshots kept over Q4E_PARK_MAX_SNAP=%d: %zu parked, %zu in the conversation after this park, no other snapshot can be dropped (pinned, guarded or being refreshed)\n",
                                 max_snap, park.size() + room, in_conv + room);
                    break;
                }
                if (protect >= 0 && victim < protect) --protect;
                evict(victim, "over Q4E_PARK_MAX_SNAP");
            }
        };
        auto enforce_max_conv = [&] {
            if (max_conv <= 0) return;
            for (;;) {
                std::map<long, long> last;
                std::map<long, bool> blocked;
                for (const Parked& q : park) {
                    if (!q.conv || q.conv == hconv) continue;
                    auto it = last.find(q.conv);
                    if (it == last.end()) last[q.conv] = q.used;
                    else it->second = std::max(it->second, q.used);
                    if (q.pin || q.used == guard) blocked[q.conv] = true;
                }
                if ((int) last.size() < max_conv) break;
                long victim = -1;
                for (const auto& kv : last) {
                    if (blocked.count(kv.first)) continue;
                    if (victim < 0 || kv.second < last[victim]) victim = kv.first;
                }
                if (victim < 0) {
                    std::fprintf(stderr, "q4e: parked conversations kept over Q4E_PARK_MAX_CONV=%d: %zu parked, %d other conversation%s, all pinned or guarded\n",
                                 max_conv, park.size(), (int) last.size(), last.size() == 1 ? "" : "s");
                    break;
                }
                for (size_t i = park.size(); i-- > 0;)
                    if (park[i].conv == victim) evict((long) i, "the oldest conversation");
            }
        };
        if (dup >= 0) {
            for (size_t i = park.size(); i-- > 0;) {
                if (!may_drop((long) i)) continue;
                const Parked& q = park[i];
                park_used -= q.bytes;
                park.erase(park.begin() + (long) i);
                for (long& k : keep) if ((long) i < k) --k;
                if (primary == (long) i) primary = -1;
                else if ((long) i < primary) --primary;
                if ((long) i < dup) --dup;
            }
            for (auto it = keep.rbegin(); it != keep.rend(); ++it) park[(size_t) *it].used = ++park_clock;
            park[(size_t) dup].prompt = at_ckpt;
            park[(size_t) dup].used = ++park_clock;
            log_dropped();
            enforce_max_conv();
            trim_conv(dup, 0);
            return;
        }
        sync();
        if (!park_pool[0] || !park_pool[1]) {   // both cards or neither: a partial pool would be dereferenced later
            uint8_t* tmp[2] = {park_pool[0], park_pool[1]};
            try {
                for (auto& kc : k) {
                    if (tmp[kc.c]) continue;
                    CK(cudaSetDevice(kc.dev));
                    tmp[kc.c] = (uint8_t*) host_alloc(park_cap(), cudaHostAllocPortable);
                }
            } catch (...) {
                for (auto& kc : k)
                    if (tmp[kc.c] && tmp[kc.c] != park_pool[kc.c]) {
                        cudaSetDevice(kc.dev);
                        cudaFreeHost(tmp[kc.c]);
                    }
                throw;
            }
            for (auto& kc : k) park_pool[kc.c] = tmp[kc.c];
        }
        // Build the new entry's metadata and per-card copy maps before erasing victims: allocations/geo happen before
        // the drops, so a throw here leaves the parked pool as it was. The exception window below (drops, cap/trim/byte
        // evictions, compact and the CUDA copies) can leave earlier evictions/identity commit done while the new snapshot
        // is not stored; the catch logs the dropped count and rethrows.
        const bool tail_ok = tail_on && npos > 0 &&
                             (at_ckpt ? (ck_pos == npos && ck_tail_pos == npos) : (s < (int) tail_pos.size() && tail_pos[(size_t) s] == npos));
        Parked p;
        p.toks = h, p.geo = geo_upto(s, npos), p.bytes = bytes, p.prompt = at_ckpt, p.tpos = tail_ok ? npos : 0, p.conv = hconv;
        std::map<const void*, size_t> cko[2], rko[2];
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            if (tail_ok) p.tail[kc.c].resize(D);
            if (at_ckpt) {
                each_state(kc, [&](float* st, size_t o, size_t) { cko[kc.c][st] = o; });
                each_ring(kc, [&](void* rp, size_t o, size_t) { rko[kc.c][rp] = o; });
            }
        }
        park.reserve(park.size() + 1);
        if (dropped)
            for (size_t i = park.size(); i-- > 0;) {
                if (!may_drop((long) i)) continue;
                const Parked& q = park[i];
                park_used -= q.bytes;
                park.erase(park.begin() + (long) i);
                for (long& k : keep) if ((long) i < k) --k;
                if (primary == (long) i) primary = -1;
                else if ((long) i < primary) --primary;
            }
        for (auto it = keep.rbegin(); it != keep.rend(); ++it) park[(size_t) *it].used = ++park_clock;   // (primary newest)
        auto pick_soft = [&]() {   // the oldest kept extra (soft retention); -1: none
            long o = -1;
            for (long k : keep) {
                if (k == primary || (size_t) k >= park.size()) continue;
                const Parked& q = park[(size_t) k];
                if (q.pin || q.used == guard) continue;
                if (o < 0 || q.used < park[(size_t) o].used) o = k;
            }
            return o;
        };
        auto pick = [&]() {   // the oldest that may go; -1: none (kept soft extras go first, via pick_soft)
            long o = -1;
            for (size_t i = 0; i < park.size(); ++i)
                if (!park[i].pin && park[i].used != guard && !hard((long) i) &&
                    (o < 0 || park[i].used < park[(size_t) o].used))
                    o = (long) i;
            return o;
        };
        // Q4E_PARK_MAX_CONV: a park makes room by dropping the least recently used whole conversation (every snapshot
        // of it, its prompt checkpoints included), before the byte-budget eviction below. Runs for every park and
        // duplicate refresh, so an overflow left by protected conversations is re-enforced on the next park too. A
        // conversation with a pinned or guarded snapshot is never dropped by the cap; if every other conversation is
        // protected the cap is exceeded for this park rather than evicting one of them (logged so it can be caught).
        size_t off = SIZE_MAX;
        double cms = -1;
        bool pushed = false;
        try {
            enforce_max_conv();
            trim_conv(-1, 1);   // after the refresh above: a new prompt trims old prompts first, keeping full snapshots
            while ((off = park_fit(bytes)) == SIZE_MAX) {
                if (park_used + bytes <= park_cap()) {
                    if (cms >= 0) break;   // (compacted already: cannot be)
                    const auto c0 = std::chrono::steady_clock::now();
                    park_compact();
                    cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
                    continue;
                }
                long o = pick_soft();
                if (o >= 0) {
                    evict(o, "a kept ancestor");
                    continue;
                }
                o = pick();
                if (o < 0) break;
                evict(o, "the oldest");
            }
            if (off == SIZE_MAX) {
                log_dropped();
                return;
            }
            p.off = off;
            p.used = ++park_clock;
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                p.h[kc.c] = park_pool[kc.c] + off;
                size_t o = 0;
                each_slot_buf(kc, s, npos, [&](void* src, size_t n, bool state, bool host) {
                    const void* from = src;
                    bool from_dev = false;
                    if (at_ckpt) {
                        if (state) from = (const void*) (kc.ck + cko[kc.c].at(src)), from_dev = true;
                        else if (rko[kc.c].count(src)) from = (const void*) (kc.ring_ck + rko[kc.c].at(src)), from_dev = true;
                    }
                    if (host && !from_dev) std::memcpy(p.h[kc.c] + o, from, n);   // the cards' writes to it are done (sync above)
                    else CK(cudaMemcpyAsync(p.h[kc.c] + o, from, n, cudaMemcpyDeviceToHost, kc.st));
                    o += n;
                });
                if (tail_ok)
                    CK(cudaMemcpyAsync(p.tail[kc.c].data(), at_ckpt ? kc.tail_ck : kc.tail_h + (size_t) s * D, (size_t) D * 4, cudaMemcpyDeviceToHost, kc.st));
            }
            sync();
            park.push_back(std::move(p));
            pushed = true;
            park_used += bytes;   // after push_back: a throw cannot leave park_used overcounting
            // commit the root only after the snapshot is really in (the id was reserved when selected); a throwing root
            // copy rolls the push back below so park and park_used stay consistent.
            if (hconv_new)
                park_convs.emplace(hconv, h);
            else if (root_shorter)
                park_convs[hconv] = h;   // a shorter retry checkpoint: it now matches both the old and new branches
            else if (park_convs.find(hconv) == park_convs.end())
                park_convs.emplace(hconv, h);   // defensive: every live conversation has a root
        } catch (...) {
            if (pushed) {
                park.pop_back();
                park_used -= bytes;
            }
            log_dropped();
            throw;
        }
        log_dropped();
        char cmp[48] = "";
        if (cms >= 0) std::snprintf(cmp, sizeof cmp, " (the pool compacted: %.0f ms)", cms);
        std::fprintf(stderr, "q4e: slot %d's conversation (%d tokens%s, %.1f MB a card) parked in %.1f ms%s; %zu parked, %.2f GB\n", s, npos,
                     at_ckpt ? ", its prompt" : "", bytes / 1e6,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pt0).count(), cmp, park.size(), park_used / 1e9);
    }
    // the parked conversations moved to the pools' start in their order, so the gaps between them are one at the end (host
    // memory: memmove, a thread a card; the cards' copies to and from the pools are done, park_slot and unpark sync)
    void park_compact() {
        std::vector<size_t> ord(park.size());
        for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return park[a].off < park[b].off; });
        std::vector<size_t> to(park.size());
        size_t at = 0;
        for (size_t i : ord) to[i] = at, at += park[i].bytes;
        auto move = [&](int c) {
            for (size_t i : ord)
                if (park[i].off != to[i]) std::memmove(park_pool[c] + to[i], park_pool[c] + park[i].off, park[i].bytes);
        };
        std::thread t1(move, (int) k[1].c);
        move(k[0].c);
        t1.join();
        for (size_t i = 0; i < park.size(); ++i) {
            park[i].off = to[i];
            for (auto& kc : k) park[i].h[kc.c] = park_pool[kc.c] + to[i];
        }
    }
    // the parked conversation that ids starts with, the longest (-1: none); its length in len
    int park_find(const int* ids, int n, int& len) const {
        int best = -1;
        len = 0;
        for (size_t i = 0; i < park.size(); ++i) {
            const std::vector<int>& t = park[i].toks;
            if ((int) t.size() > n || (int) t.size() <= len || !std::equal(t.begin(), t.end(), ids)) continue;
            best = (int) i, len = (int) t.size();
        }
        return best;
    }
    // parked conversation i counts as used now: a park_slot before its unpark throws the others out first. park_slot moves the
    // indices (it erases the oldest), so the conversation is looked up again after it
    void park_touch(int i) { park[(size_t) i].used = park_guard = ++park_clock; }   // (and the next park_slot keeps it)
    // the parked conversation that is exactly toks (-1: none); pinned, or not, so no park_slot throws it out meanwhile
    int park_exact(const std::vector<int>& toks) const {
        int len = 0;
        const int i = park_find(toks.data(), (int) toks.size(), len);
        return i >= 0 && len == (int) toks.size() ? i : -1;
    }
    void park_pin(int i, bool on) { park[(size_t) i].pin = on; }
    // a card's bytes slot s's first npos positions take parked
    size_t park_bytes(int s, int npos) {
        size_t b = 0;
        each_slot_buf(k[0], s, npos, [&](void*, size_t n, bool, bool) { b += n; });
        return b;
    }
    // parked conversation i into slot s (slot 0 in two tiers: its host rows, and an empty cache)
    void unpark(int i, int s) {
        Parked& p = park[(size_t) i];
        const int npos = (int) p.toks.size();
        if (npos > scap(s)) throw std::runtime_error("q4e: a parked conversation longer than the slot");
        sync();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            size_t o = 0;
            each_slot_buf(kc, s, npos, [&](void* dst, size_t n, bool, bool host) {
                if (host) std::memcpy(dst, p.h[kc.c] + o, n);   // (the cards are idle: sync above)
                else CK(cudaMemcpyAsync(dst, p.h[kc.c] + o, n, cudaMemcpyHostToDevice, kc.st));
                o += n;
            });
            if (tail_on && p.tpos > 0 && p.tpos == npos && p.tail[kc.c].size() == (size_t) D) {
                CK(cudaMemcpyAsync(kc.tail_h + (size_t) s * D, p.tail[kc.c].data(), (size_t) D * 4, cudaMemcpyHostToDevice, kc.st));
            }
        }
        // slot 0: the cache's blocks were of the conversation before; the identity again with the rows (6 Dec), or empty
        if (s == 0 && kv_tier && !kv_reident(npos)) kv_empty();
        sync();
        slot_hist(s) = p.toks;
        set_slot_images(s, p.geo);
        if (tail_on)
            set_tail_pos(s, p.tpos > 0 && p.tpos == npos && p.tail[0].size() == (size_t) D && p.tail[1].size() == (size_t) D ? npos : 0);
        if (s == 0) adopted();
        p.used = ++park_clock;
    }
    double t_cap = 0;   // seconds in capture_multi
    int n_cap = 0;
    // the graphs of multi windows of 1 .. TS rows (any layout: the kernels read it from d_mt / d_mtm), the window's and, with the
    // drafter, the MTP layer's; the indexer's selection always in (a slot may be past QSA_LONG)
    void capture_multi() {
        Acc acc{t_cap, n_cap};
        for (int m = 0; m < 2; ++m) {
            if (m && !k[0].dout.d) break;   // no drafter
            for (int T = 1; T <= TS; ++T) {
                s_T = T, s_multi = 1, s_long = true, s_mpos = m;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    if (m) enqueue_mtp(kc);
                    else
                        for (int p = 0; p < NPART; ++p) enqueue_wpart(kc, p);
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    CK(cudaGraphInstantiate(m ? &kc.mtmex[T] : &kc.mtex[T], gr, graph_flags()));
                    CK(cudaGraphDestroy(gr));
                }
            }
        }
        s_T = 0, s_multi = 0, s_long = false, s_mpos = false;
    }
    // one token of each of slots 0 .. n - 1 (toks[s] at the slot's next position); next[s]: the greedy token after it
    void window_multi(const int* toks, int n, int* next) {
        if (n < 2 || n > nslot) throw std::runtime_error("q4e: a multi window takes 2 .. Q4E_SLOTS slots");
        window_lay(std::vector<int>((size_t) n, 1), toks, next, false);
    }
    // a multi window's layout on the host (k[0]'s h_mt, or h_mtm for the MTP layer): lay[s] rows of slot s, the first at pos[s]; its
    // rows (0: an empty layout)
    int lay_tab(MTab& m, const std::vector<int>& lay, const int* pos) const {
        if ((int) lay.size() > nslot) throw std::runtime_error("q4e: a layout of more slots than there are");
        m.n = 0, m.r0 = 0, m.p0 = 0;
        int row = 0, b = 0;
        for (int s = 0; s < (int) lay.size(); ++s) {
            const int r = lay[(size_t) s];
            if (r <= 0) continue;
            if (row + r > TS) throw std::runtime_error("q4e: a multi window of more than TS rows");
            const int e = m.n++;
            m.slot[e] = s, m.o[e] = row, m.r[e] = r, m.b[e] = b, m.pos[e] = pos[s];
            for (int j = 0; j < r; ++j) m.re[row + j] = e;
            if (s == 0) m.r0 = r, m.p0 = pos[s];
            row += r, b += r - 1;
        }
        return row;
    }
    // rows of several slots in one window: slot s's lay[s] tokens (toks: slot after slot) at its next positions, each row's sums as
    // in a window of that slot alone; next: each row's greedy token. snap: a draft window (each slot's rows but its last keep
    // snapshots; commit_lay picks). fold_md: the MTP layer right after it over every row (row j's pair: its argmax, its h, at the
    // position after it), as window()'s fold: row j's draft in fold_md[j], its probability in mprob[j], its MTP residual in m_out
    void window_lay(const std::vector<int>& lay, const int* toks, int* next, bool snap, int* fold_md = nullptr) {
#ifdef Q4E_TITAN
        if (snap) {   // one snapshot a row but each slot's last; Q4E_SNAP_T sizes the GDN snapshot buffers
            int srows = 0;
            for (int r : lay) if (r > 0) srows += r - 1;
            if (srows > titan_snap_t() - 1)
                throw std::runtime_error("q4e titan: a draft window of " + std::to_string(srows) + " snapshots needs Q4E_SNAP_T > " +
                                         std::to_string(srows));
        }
#endif
        Acc accw{t_win, n_win};
        const int n = (int) lay.size();
        std::vector<int> pos((size_t) n, 0), mpos((size_t) n, 0);
        for (int s = 0, row = 0; s < n; ++s) {
            auto& h = slot_hist(s);
            if ((int) h.size() + lay[s] > scap(s)) throw std::runtime_error("q4e: a slot is full");
            pos[(size_t) s] = (int) h.size(), mpos[(size_t) s] = (int) h.size() + 1;
            for (int j = 0; j < lay[s]; ++j, ++row) {
                emb_row(toks[row], (int) h.size(), k[0].h_wemb + row * N, s);
                ple_rows(toks[row], k[0].h_wple + row * N, h);
                h.push_back(toks[row]);
            }
        }
        const int T = lay_tab(*k[0].h_mt, lay, pos.data());
        lay_tab(*k[0].h_mtm, lay, mpos.data());
        if (T < 1) throw std::runtime_error("q4e: an empty multi window");
        std::memcpy(k[1].h_wemb, k[0].h_wemb, (size_t) T * N * 4);
        std::memcpy(k[1].h_wple, k[0].h_wple, (size_t) T * N * 4);
        *k[1].h_mt = *k[0].h_mt, *k[1].h_mtm = *k[0].h_mtm;
        const bool fold = fold_md != nullptr;
        target_mh = fold;
        if (fold && (!fold_ok || !k[0].mtmex[T])) throw std::runtime_error("q4e: no fold here");
        for (auto& kc : k) {
            *kc.h_wT = T;
            *kc.h_snap = snap ? 1 : 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.w_emb, kc.h_wemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.w_ple, kc.h_wple, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mt, kc.h_mt, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mtm, kc.h_mtm, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
        }
        for (auto& kc : k) {   // the graphs back to back, after both cards' copies
            CK(cudaSetDevice(kc.dev));
            CK(cudaGraphLaunch(kc.mtex[T], kc.st));
        }
        if (fold)   // the rows' tokens, their embeddings, the h rows, the MTP layer's graph: no host step between
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                k_fold_tok<<<1, 32, 0, kc.st>>>(kc.w_am, kc.f_peer, kc.f_own, kc.f_cnt, kc.c, T, kc.f_tok);
                fold_emb(kc, T);
                CK(cudaMemcpyAsync(kc.m_h, kc.w_res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, kc.st));
                CK(cudaMemcpyAsync(kc.d_snap, kc.h_zero, 4, cudaMemcpyHostToDevice, kc.st));
                CK(cudaGraphLaunch(kc.mtmex[T], kc.st));
            }
        if (tail_on) {
            int ro = 0;
            for (int s = 0; s < n; ++s) {
                const int r = lay[(size_t) s];
                if (r > 0) capture_tail(s, target_mh ? &Card::m_h : &Card::w_res, ro + r - 1, (int) slot_hist(s).size()), ro += r;
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_wam, kc.w_am, 2 * T * 4, cudaMemcpyDeviceToHost, kc.st));
            if (fold) {
                CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
                CK(cudaMemcpyAsync(kc.h_ftok, kc.f_tok, T * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        CK(cudaSetDevice(k[0].dev));
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_wam[2 * t], v1 = k[1].h_wam[2 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_wam[2 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_wam[2 * t + 1], 4);
            next[t] = v1 > v0 ? i1 : i0;
        }
        if (fold) {
            mprob.resize(TMAX);
            for (int t = 0; t < T; ++t) {
                if (k[0].h_ftok[t] != next[t] || k[1].h_ftok[t] != next[t])
                    throw std::runtime_error("q4e: the fold's token of row " + std::to_string(t) + " is not the window's");
                fold_md[t] = draft_of(t, mprob[t]);
            }
        }
    }
    // after a draft window_lay: slot s keeps its first keep[s] + 1 rows (its states as after them; its other rows are dropped)
    void commit_lay(const std::vector<int>& lay, const int* keep) {
        int b = 0, ro = 0;
        for (int s = 0; s < (int) lay.size(); ++s) {
            const int r = lay[s];
            if (r <= 0) continue;
            if (keep[s] < 0 || keep[s] >= r) throw std::runtime_error("q4e: commit_lay keeps a slot's rows 0 .. its count - 1");
            auto& h = slot_hist(s);
            h.resize(h.size() - (size_t) (r - 1 - keep[s]));
            if (keep[s] < r - 1)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    k_commit<<<dim3(32, kc.slots[s].nctab), 256, 0, kc.st>>>(kc.slots[s].ctab, b + keep[s]);
                }
            capture_tail(s, target_mh ? &Card::m_h : &Card::w_res, ro + keep[s], (int) h.size());
            b += r - 1;
            ro += r;
        }
    }
    // the MTP layer over one row of each slot with lay[s] 1 (slot after slot: toks, and m_h's rows, which the caller sets), slot s's
    // at position pos[s]; each row's draft and its probability (mprob), its MTP residual in m_out
    void mtp_lay(const std::vector<int>& lay, const int* toks, const int* pos, int* draft) {
        Acc acc{t_mtp, n_mtp};
        const int T = lay_tab(*k[0].h_mtm, lay, pos);
        if (T < 1 || !k[0].mtmex[T]) throw std::runtime_error("q4e: no MTP window of that layout");
        for (int s = 0, t = 0; s < (int) lay.size(); ++s)   // row t: slot s's pair j, its token at pos[s] + j
            for (int j = 0; j < lay[(size_t) s]; ++j, ++t) emb_row(toks[t], pos[s] + j, k[0].h_me + t * N, s);
        std::memcpy(k[1].h_me, k[0].h_me, (size_t) T * N * 4);
        *k[1].h_mtm = *k[0].h_mtm;
        for (auto& kc : k) {
            *kc.h_wT = T;
            *kc.h_snap = 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.m_e, kc.h_me, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_mtm, kc.h_mtm, sizeof(MTab), cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaGraphLaunch(kc.mtmex[T], kc.st));
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        mprob.resize(TMAX);
        for (int t = 0; t < T; ++t) draft[t] = draft_of(t, mprob[t]);
    }
    // row t's draft from the MTP layer's argmax halves (h_mam), its probability over the draft vocabulary in p
    int draft_of(int t, float& p) const {
        const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
        int i0, i1;
        std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
        std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
        const float m = std::max(v0, v1);   // 1 / sum_c S_c exp(v_c - max)
        p = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
        return v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
    }
    void capture_win() {
        for (int lg = 0; lg < 2; ++lg)
            for (int T = 0; T <= TS; ++T) {
#ifdef Q4E_TITAN
                if (T > titan_graph_t()) continue;   // Q4E_GRAPH_T
#endif
                s_T = T;
                s_long = lg;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    for (int p = 0; p < NPART; ++p) enqueue_wpart(kc, p);
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    if (std::getenv("Q4E_GNODES") && kc.c == 0) {   // the window graph's nodes (kernels, copies, event waits), a T
                        size_t nn = 0;
                        CK(cudaGraphGetNodes(gr, nullptr, &nn));
                        std::fprintf(stderr, "q4e: window graph T %d%s: %zu nodes\n", T, lg ? " (long)" : "", nn);
                    }
                    cudaGraphExec_t* ge = lg ? (T ? &kc.wexecL_t[T] : &kc.wexecL) : (T ? &kc.wexec_t[T] : &kc.wexec);
                    CK(cudaGraphInstantiate(ge, gr, graph_flags()));
                    CK(cudaGraphDestroy(gr));
                }
            }
        s_T = 0;
        s_long = false;
    }
    // T tokens at positions pos0.. through the model; next[t]: the greedy token after toks[t]; last: the last token's logits
    // after a draft window of T tokens (snap): keep the recurrent states of its first keep + 1 tokens, and PLE's history
    void commit(int keep, int T, int pos_after) {
        hist.resize(pos_after);
        capture_tail(0, target_mh ? &Card::m_h : &Card::w_res, keep, pos_after);
        if (keep >= T - 1) return;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            k_commit<<<dim3(32, kc.n_ctab), 256, 0, kc.st>>>(kc.d_ctab, keep);
        }
    }
    void sync() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
            if (kc.st2) CK(cudaStreamSynchronize(kc.st2));
            if (kc.st3) CK(cudaStreamSynchronize(kc.st3));
        }
    }
    double t_prep = 0, t_wait = 0;   // window(): the host's part before the launches, the wait after them (seconds)
    // fold_md (the fold, 5 Dec): the MTP layer right after the window on the cards, over its T rows' pairs (row j's argmax, h of row
    // j) at positions pos0 + 1.., as the catch-up after the window would read them for the rows the window keeps (a later round
    // writes over the rest); fold_md[j] and mprob[j]: row j's draft, as mtp_window gives them
    void window(const int* toks, int T, int pos0, int* next, std::vector<float>* last, bool snap = false, int* fold_md = nullptr) {
        Acc accw{t_win, n_win};
        const auto wt0 = std::chrono::steady_clock::now();
        if (T < 1 || T > TMAX) throw std::runtime_error("q4e: window size");
#ifdef Q4E_TITAN
        if (snap && T > titan_snap_t())
            throw std::runtime_error("q4e titan: a draft window of " + std::to_string(T) + " tokens needs Q4E_SNAP_T >= " + std::to_string(T));
#endif
        if (pos0 < 0 || (long long) pos0 + T > MAXPOS)
            throw std::runtime_error("q4e: window positions [" + std::to_string(pos0) + ", " + std::to_string(pos0) + " + " +
                                     std::to_string(T) + ") outside 0 .. " + std::to_string(MAXPOS));
        if ((long long) hist.size() + T > MAXPOS)
            throw std::runtime_error("q4e: window history of " + std::to_string(hist.size()) + " + " + std::to_string(T) +
                                     " tokens outside 0 .. " + std::to_string(MAXPOS));
        if (off("attn3") && (kv_tier || pos0 < 0 || pos0 + T > DENSE_MAX))
            throw std::runtime_error("q4e: Q4E_OFF=attn3 (dense attention) needs one-tier K/V and positions below " +
                                     std::to_string(DENSE_MAX));
        for (int t = 0; t < T; ++t) {
            emb_row(toks[t], pos0 + t, k[0].h_wemb + t * N);
            ple_rows(toks[t], k[0].h_wple + t * N);
            hist.push_back(toks[t]);
        }
        std::memcpy(k[1].h_wemb, k[0].h_wemb, (size_t) T * N * 4);
        std::memcpy(k[1].h_wple, k[0].h_wple, (size_t) T * N * 4);
        for (auto& kc : k) {
            *kc.h_pos = pos0;
            *kc.h_wT = T;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.w_emb, kc.h_wemb, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.w_ple, kc.h_wple, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            *kc.h_snap = snap ? 1 : 0;
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
        }
        const auto wt1 = std::chrono::steady_clock::now();
        const bool lg = pos0 + T - 1 >= QSA_LONG;   // a token of the window attends to QSA's selection
        for (auto& kc : k)   // the graphs back to back, after both cards' copies
            if (kc.wexec) {
                CK(cudaSetDevice(kc.dev));
#ifdef Q4E_TITAN
                CK(cudaGraphLaunch(lg ? (T <= titan_graph_t() ? kc.wexecL_t[T] : kc.wexecL) : (T <= titan_graph_t() ? kc.wexec_t[T] : kc.wexec), kc.st));
#else
                CK(cudaGraphLaunch(lg ? (T <= TS ? kc.wexecL_t[T] : kc.wexecL) : (T <= TS ? kc.wexec_t[T] : kc.wexec), kc.st));
#endif
            }
#ifdef Q4E_TITAN
        s_T = T <= titan_graph_t() ? T : 0;
#else
        s_T = T <= TS ? T : 0;
#endif
        s_long = lg;
        if (!k[0].wexec)   // Q4E_PROF: the parts in turn, timed
            for (int p = 0; p < NPART; ++p)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    enqueue_wpart(kc, p);
                }
        const bool fold = fold_md != nullptr;
        target_mh = fold;
        if (fold) {   // the rows' tokens, their embeddings, the h rows, the MTP layer's position, its graph: no host step between
            if (!fold_ok || T > mtp_graph_max() || !k[0].wexec || !k[0].mexec_t[T]) throw std::runtime_error("q4e: no fold here");
            const bool lg1 = pos0 + T >= QSA_LONG;   // the MTP rows' last position pos0 + T
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                k_fold_tok<<<1, 32, 0, kc.st>>>(kc.w_am, kc.f_peer, kc.f_own, kc.f_cnt, kc.c, T, kc.f_tok);
                fold_emb(kc, T);
                CK(cudaMemcpyAsync(kc.m_h, kc.w_res, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, kc.st));
                *kc.h_pos1 = pos0 + 1;
                CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos1, 4, cudaMemcpyHostToDevice, kc.st));
                CK(cudaMemcpyAsync(kc.d_snap, kc.h_zero, 4, cudaMemcpyHostToDevice, kc.st));
                CK(cudaGraphLaunch(lg1 ? kc.mexecL_t[T] : kc.mexec_t[T], kc.st));
            }
        }
        capture_tail(0, target_mh ? &Card::m_h : &Card::w_res, T - 1, (int) hist.size());
        // the copies after both launches: a copy to pageable memory waits for its card, and a card waits for the other
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_wam, kc.w_am, 2 * T * 4, cudaMemcpyDeviceToHost, kc.st));
            if (fold) {
                CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
                CK(cudaMemcpyAsync(kc.h_ftok, kc.f_tok, T * 4, cudaMemcpyDeviceToHost, kc.st));
            }
            if (last) {
                last->resize(VOCAB);
                CK(cudaMemcpyAsync(last->data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) (T - 1) * (VOCAB / 2), (VOCAB / 2) * 4,
                                   cudaMemcpyDeviceToHost, kc.st));
            }
        }
        const auto wt2 = std::chrono::steady_clock::now();
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        t_prep += std::chrono::duration<double>(wt1 - wt0).count();
        t_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - wt2).count();
        CK(cudaSetDevice(k[0].dev));
        prof_collect();
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_wam[2 * t], v1 = k[1].h_wam[2 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_wam[2 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_wam[2 * t + 1], 4);
            next[t] = v1 > v0 ? i1 : i0;
        }
        if (fold) {
            mprob.resize(TMAX);
            for (int t = 0; t < T; ++t) {
                if (k[0].h_ftok[t] != next[t] || k[1].h_ftok[t] != next[t])
                    throw std::runtime_error("q4e: the fold's token of row " + std::to_string(t) + " is not the window's");
                const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
                int i0, i1;
                std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
                std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
                fold_md[t] = v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
                const float m = std::max(v0, v1);
                mprob[t] = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
            }
        }
    }

    // ---------------------------------------------------------------- the drafter: the MTP layer over a window (q4e_win.cuh k_mtp_in)
    // m_e: the tokens' embeddings, m_h: the h rows (the residual the main model left at the position before each); out: m_out
    // (this layer's residual, for the next draft) and m_am (each token's draft: the best of this card's draft vocabulary half)
    static void enqueue_mtp(const Card& kc) {
        // eh_proj once over the T x HC rows [t][s] (the matrix read once, not a stream at a time: row t HC + s lands at w_res's
        // t D + s N; the same sums, 5 Dec) for windows of up to TS / HC; Q4E_OFF=ehone: a stream at a time
        const bool one = s_T >= 1 && HC * s_T <= TS && !off("ehone");
        k_mtp_in<<<dim3(HC + 1, tg()), 256, 0, kc.st>>>(kc.m_e, kc.m_h, kc.enorm, kc.hnorm, kc.m_x, EPS, kc.d_T, one ? 1 : 0);
        if (one)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value, T4 = HC * T;
                if constexpr (T4 <= TS)
                    k_bq8<4, 16, T4><<<(kc.eh.nrows + 31) / 32, 256, 0, kc.st>>>(kc.eh.q8, kc.eh.q8d, kc.eh.ncols, kc.m_x, 2 * N, kc.w_res, N, kc.eh.nrows,
                                                                                 kc.d_iota + T4, 1.f, 0, nullptr, 0);
            });
        else
            for (int c = 0; c < HC; ++c) bq8(kc, kc.eh, kc.m_x + (size_t) c * TMAX * 2 * N, 2 * N, kc.w_res + c * N, D);
        k_w_part<<<dim3(D / 256, tg()), 256, 0, kc.st>>>(kc.w_res, kc.w_sqp, kc.d_T);
        enqueue_wpart(kc, 1, &kc.mtp);
        enqueue_wpart(kc, 2, &kc.mtp);
        CK(cudaMemcpyAsync(kc.m_out, kc.w_res, (size_t) tg() * D * 4, cudaMemcpyDeviceToDevice, kc.st));
        w_hc_mix(kc, kc.hh_norm, kc.hh_down, kc.hh_up);
        if (kc.dout.q8)   // a Q8_0 head (UD-Q5_K_XL): the draft rows the same way
            bq8(kc, kc.dout, kc.w_mixed, N, kc.m_logits, kc.nd);
        else if (s_T >= 3)
            with_T([&](auto tt) {
                constexpr int T = decltype(tt)::value;
                bk_head<4, T>(kc, kc.dout, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
            });
        else if (s_T)
            bk_head<4, 8>(kc, kc.dout, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
        else bk_head<4, TMAX>(kc, kc.dout, N, kc.w_mixed, N, kc.m_logits, kc.nd, kc.nd, kc.d_T);
        k_w_argmax_p<<<tg(), 1024, 0, kc.st>>>(kc.m_logits, kc.nd, kc.nd, kc.m_am, kc.d_T);
    }
    void capture_mtp() {
        for (int lg = 0; lg < 2; ++lg)
            for (int T = 0; T <= TS; ++T) {
#ifdef Q4E_TITAN
                if (T > titan_graph_t()) continue;   // Q4E_GRAPH_T
#endif
                s_T = T;
                s_long = lg;
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    cudaGraph_t gr;
                    CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
                    enqueue_mtp(kc);
                    CK(cudaStreamEndCapture(kc.st, &gr));
                    CK(cudaGraphInstantiate(lg ? (T ? &kc.mexecL_t[T] : &kc.mexecL) : (T ? &kc.mexec_t[T] : &kc.mexec), gr, graph_flags()));
                    CK(cudaGraphDestroy(gr));
                }
            }
        s_T = 0;
        s_long = false;
    }
    // the draft vocabulary (uint32 ids) by halves: card c's output rows for its half
    void load_drafter(const std::string& vocab_path) {
        std::ifstream f(vocab_path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("q4e: no draft vocabulary " + vocab_path);
        const std::streamoff end = f.tellg();
        if (end <= 0 || end % 4 != 0)
            throw std::runtime_error("q4e: draft vocabulary " + vocab_path + ": file size " + std::to_string((long long) end) + " is not whole uint32 ids");
        const uint64_t n = (uint64_t) end / 4;
        if (n < 2) throw std::runtime_error("q4e: draft vocabulary " + vocab_path + ": needs at least 2 entries (one per card)");
        if (n > (uint64_t) 8 * 1024 * 1024) throw std::runtime_error("q4e: draft vocabulary " + vocab_path + ": too many entries");
        std::vector<uint32_t> v((size_t) n);
        f.seekg(0);
        f.read((char*) v.data(), (std::streamsize) end);
        if (!f || f.gcount() != end) throw std::runtime_error("q4e: draft vocabulary " + vocab_path + ": short read");
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i] >= (uint32_t) VOCAB)
                throw std::runtime_error("q4e: draft vocabulary " + vocab_path + ": id " + std::to_string(v[i]) + " at entry " + std::to_string(i) +
                                         " is outside 0 .. " + std::to_string(VOCAB - 1));
        const GTensor& o = g.t("output.weight");
        const size_t half = (v.size() + 1) / 2;
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            kc.dids.assign(v.begin() + kc.c * half, v.begin() + std::min(v.size(), (kc.c + 1) * half));
            kc.nd = (int) kc.dids.size();
            std::vector<std::pair<int, int>> rows;
            for (int id : kc.dids) rows.push_back({id, 1});
            kc.dout = mat_head(o, take_rows(o, rows), N);
            kc.m_logits = dalloc((size_t) TMAX * kc.nd);
        }
        std::fprintf(stderr, "q4e: drafter: the MTP layer, %zu draft tokens\n", v.size());
    }
    // the MTP layer over T (token, h) pairs at positions pos0..; m_h must hold the h rows already; returns each pair's draft
    std::vector<float> mprob;   // mtp_window's drafts' probabilities (the gate: Q4E_DRAFT_MIN_P)
    double t_mtp = 0, t_win = 0;   // host seconds in the drafter's windows and the main windows (Q4E_MTP)
    int n_mtp = 0, n_win = 0;
    struct Acc {
        double& a;
        int& n;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~Acc() {
            a += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            ++n;
        }
    };
    void mtp_window(const int* toks, int T, int pos0, int* draft) {
        Acc acc{t_mtp, n_mtp};
        for (int t = 0; t < T; ++t) emb_row(toks[t], pos0 + t, k[0].h_me + t * N);   // (pairs: the token at pos0 + t)
        std::memcpy(k[1].h_me, k[0].h_me, (size_t) T * N * 4);
        for (auto& kc : k) {
            *kc.h_pos = pos0;
            *kc.h_wT = T;
            *kc.h_snap = 0;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.m_e, kc.h_me, (size_t) T * N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_T, kc.h_wT, 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_snap, kc.h_snap, 4, cudaMemcpyHostToDevice, kc.st));
            const bool lg = pos0 + T - 1 >= QSA_LONG;
#ifdef Q4E_TITAN
            CK(cudaGraphLaunch(lg ? (T <= titan_graph_t() ? kc.mexecL_t[T] : kc.mexecL) : (T <= titan_graph_t() ? kc.mexec_t[T] : kc.mexec), kc.st));
#else
            CK(cudaGraphLaunch(lg ? (T <= TS ? kc.mexecL_t[T] : kc.mexecL) : (T <= TS ? kc.mexec_t[T] : kc.mexec), kc.st));
#endif
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_mam, kc.m_am, 3 * T * 4, cudaMemcpyDeviceToHost, kc.st));
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        mprob.resize(TMAX);
        for (int t = 0; t < T; ++t) {
            const float v0 = k[0].h_mam[3 * t], v1 = k[1].h_mam[3 * t];
            int i0, i1;
            std::memcpy(&i0, &k[0].h_mam[3 * t + 1], 4);
            std::memcpy(&i1, &k[1].h_mam[3 * t + 1], 4);
            draft[t] = v1 > v0 ? k[1].dids[i1] : k[0].dids[i0];
            // the draft's probability over the draft vocabulary: 1 / sum_c S_c exp(v_c - max)
            const float m = std::max(v0, v1);
            mprob[t] = 1.f / (k[0].h_mam[3 * t + 2] * std::exp(v0 - m) + k[1].h_mam[3 * t + 2] * std::exp(v1 - m));
        }
    }
    // device copies of residual rows on both cards (src, dst: [row][D] buffers)
    void copy_rows(float* Card::*dst, int d0, float* Card::*src, int s0, int n) {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.*dst + (size_t) d0 * D, kc.*src + (size_t) s0 * D, (size_t) n * D * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
    }

    void capture() {
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(kc.st, cudaStreamCaptureModeThreadLocal));
            enqueue(kc);
            CK(cudaStreamEndCapture(kc.st, &gr));
            CK(cudaGraphInstantiate(&kc.gexec, gr, graph_flags()));
            CK(cudaGraphDestroy(gr));
        }
    }

    void ple_rows(int tok, float* e) { ple_rows(tok, e, hist); }
    void ple_rows(int tok, float* e, const std::vector<int>& h) {
        // the token and its two predecessors; an EOS (or the sequence start) cuts the window; an image cell is the image token
        auto pt = [&](int t) { return t >= IMAGE_TOK ? ple_image : t; };
        int ctx[3];
        ctx[0] = pt(tok);
        bool cut = false;
        for (int s = 1; s < 3; ++s) {
            const int i = (int) h.size() - s;
            const int t = cut || i < 0 ? -1 : pt(h[i]);
            cut = cut || t < 0 || t == ple_eos;
            ctx[s] = cut ? ple_eos : t;
        }
        const size_t rb = ple_tab->row_bytes();
        for (int n = 2; n <= 3; ++n) {
            uint64_t mixed = (uint64_t) (int64_t) ctx[0] * ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) (int64_t) ctx[j] * ple_mult[j];
            for (int gi = 0; gi < 8; ++gi) {
                const int h = (n - 2) * 8 + gi;
                const uint64_t row = mixed % ple_voc[h] + ple_off[h];
                table_row((int) ple_tab->type, ple_data + row * rb, 128, e + h * 128);
            }
        }
    }
    // a token's input vector: its row of the token table, or for an image cell (slot's, at `cell`) the picture's encoder row
    void emb_row(int tok, int cell, float* y, int slot = 0) const {
        if (tok >= IMAGE_TOK) {
            for (const Image& im : sgeo[(size_t) slot])
                if (cell >= im.cell && cell < im.cell + im.n) {
                    if (!im.rows) break;
                    std::memcpy(y, im.rows + (size_t) (cell - im.cell) * N, (size_t) N * 4);
                    return;
                }
            throw std::runtime_error("q4e: image cell " + std::to_string(cell) + " without its row");
        }
        if (tok < 0 || tok >= VOCAB) throw std::runtime_error("q4e: token " + std::to_string(tok) + " outside the vocabulary");
        table_row((int) tok_embd->type, tok_data + (size_t) tok * tok_embd->row_bytes(), N, y);
    }
    // slot s's pictures (in order, cells of its conversation as the request numbers them): the rows for the reads, and the rotary
    // table of the slot's whole context on both cards (as Strata's set_images); none: a cell's position is the cell again
    void set_slot_images(int s, const std::vector<Image>& images) {
        const int cap = scap(s);
        int end = 0;
        for (const Image& im : images) {
            if (im.nx < 1 || im.ny < 1 || im.n < 1 || (long long) im.nx * im.ny != im.n)
                throw std::runtime_error("q4e: an image's cells are not its grid");
            if (im.cell < end || (long long) im.cell + im.n > cap || (long long) im.cell + im.n > INT_MAX)
                throw std::runtime_error("q4e: images out of order or past the slot's context");
            end = im.cell + im.n;
        }
        if (!images.empty() && !k[0].rtab) throw std::runtime_error("q4e: images need --vision");
        std::vector<Image>& g = sgeo[(size_t) s];
        const bool same = g.size() == images.size() && std::equal(images.begin(), images.end(), g.begin(), [](const Image& a, const Image& b) {
                              return a.cell == b.cell && a.n == b.n && a.nx == b.nx && a.ny == b.ny;
                          });
        g = images;
        if (same) return;   // the rows change, the positions do not
        std::vector<int> tab;
        if (!images.empty()) {
            tab.resize((size_t) cap * 3);
            int p = 0;
            size_t i = 0;
            for (int c = 0; c < cap;) {
                if (i < images.size() && c == images[i].cell) {
                    const Image& im = images[i++];
                    for (int j = 0; j < im.n; ++j) {
                        tab[(size_t) (c + j) * 3] = p;
                        tab[(size_t) (c + j) * 3 + 1] = p + j / im.nx;
                        tab[(size_t) (c + j) * 3 + 2] = p + j % im.nx;
                    }
                    c += im.n;
                    p += std::max(im.nx, im.ny);
                } else {
                    tab[(size_t) c * 3] = tab[(size_t) c * 3 + 1] = tab[(size_t) c * 3 + 2] = p++;
                    ++c;
                }
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
            int* dt = s == 0 ? kc.rtab : kc.srt[(size_t) s];
            if (!tab.empty()) CK(cudaMemcpy(dt, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
            if (s == 0) {
                const RotTab rt{tab.empty() ? 0 : 1, kc.rtab};
                CK(cudaMemcpyToSymbol(c_rot, &rt, sizeof rt));
            }
            if (kc.d_sp)   // the slot's entry in every layer's slot table (the multi windows)
                for (int l = 0; l <= NL; ++l) {
                    const size_t e = (size_t) l * kc.nsl + s;
                    kc.h_sp[e].rtab = tab.empty() ? nullptr : dt;
                    CK(cudaMemcpy(kc.d_sp + e, &kc.h_sp[e], sizeof(SPtr), cudaMemcpyHostToDevice));
                }
        }
    }
    void set_images(const std::vector<Image>& images) { set_slot_images(0, images); }
    void drop_rows(int s) {   // the request's rows go away; the grids (the positions) stay
        for (Image& im : sgeo[(size_t) s]) im.rows = nullptr;
    }
    // slot s's pictures up to position npos, rows left out (for its conversation's copy elsewhere)
    std::vector<Image> geo_upto(int s, int npos) const {
        std::vector<Image> v;
        for (Image im : sgeo[(size_t) s])
            if (im.cell < npos) im.rows = nullptr, v.push_back(im);
        return v;
    }

    // one token at position pos; returns the greedy next token; with out, the whole vocabulary's logits too
    int step(int tok, int pos, std::vector<float>* out) {
        if (kv_tier) throw std::runtime_error("q4e: a token alone (no graphs) does not use the two-tier K/V");
        if (pos < 0 || pos >= DENSE_MAX)
            throw std::runtime_error("q4e: a token alone at position " + std::to_string(pos) + " is outside 0 .. " + std::to_string(DENSE_MAX - 1));
        if (!use_graph && MAXPOS > DENSE_MAX)   // Q4E_PROF past DENSE_MAX: windows only (--window)
            throw std::runtime_error("q4e: without graphs a token alone is dense: the context is at most " + std::to_string(DENSE_MAX));
        emb_row(tok, pos, k[0].h_emb);
        ple_rows(tok, k[0].h_pe);
        std::memcpy(k[1].h_emb, k[0].h_emb, N * 4);
        std::memcpy(k[1].h_pe, k[0].h_pe, N * 4);
        for (auto& kc : k) {
            *kc.h_pos = pos;
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.emb, kc.h_emb, N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.ple_emb, kc.h_pe, N * 4, cudaMemcpyHostToDevice, kc.st));
            CK(cudaMemcpyAsync(kc.d_pos, kc.h_pos, 4, cudaMemcpyHostToDevice, kc.st));
            if (use_graph) CK(cudaGraphLaunch(kc.gexec, kc.st));
        }
        if (!use_graph)
            for (int p = 0; p < NPART; ++p)
                for (auto& kc : k) {
                    CK(cudaSetDevice(kc.dev));
                    enqueue_part(kc, p);
                }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.h_am, kc.am, 8, cudaMemcpyDeviceToHost, kc.st));
        }
        hist.push_back(tok);
        if (out) {
            out->resize(VOCAB);
            for (auto& kc : k) {
                CK(cudaSetDevice(kc.dev));
                CK(cudaMemcpyAsync(out->data() + kc.c * (VOCAB / 2), kc.logits, (VOCAB / 2) * 4, cudaMemcpyDeviceToHost, kc.st));
            }
        }
        for (auto& kc : k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaStreamSynchronize(kc.st));
        }
        CK(cudaSetDevice(k[0].dev));
        prof_collect();
        const float v0 = k[0].h_am[0], v1 = k[1].h_am[0];
        int i0, i1;
        std::memcpy(&i0, &k[0].h_am[1], 4);
        std::memcpy(&i1, &k[1].h_am[1], 4);
        return v1 > v0 ? i1 : i0;
    }
};
}  // namespace q4e

#include "q4e_pf_read.cuh"

namespace q4e {
// prompt lookup: the longest n-gram (nmax .. nmin tokens) ending ctx that occurs earlier in ctx, its latest occurrence; up to k of
// the tokens that followed it there
std::vector<int> lookup(const std::vector<int>& ctx, int k, int nmin = 2, int nmax = 4) {
    const int L = (int) ctx.size();
    for (int n = std::min(nmax, L - 1); n >= nmin; --n) {
        for (int st = L - n - 1; st >= 0; --st) {   // ctx[st .. st + n) == the last n
            bool eq = true;
            for (int j = 0; j < n && eq; ++j) eq = ctx[st + j] == ctx[L - n + j];
            if (!eq) continue;
            std::vector<int> d;
            for (int j = st + n; j < L && (int) d.size() < k; ++j) d.push_back(ctx[j]);
            if (!d.empty()) return d;
        }
    }
    return {};
}

std::vector<std::vector<int>> read_prompts(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    std::vector<std::vector<int>> out;
    int depth = 0;
    std::string num;
    for (char ch : s) {
        if (ch == '[') {
            ++depth;
            if (depth == 2) out.emplace_back();
        } else if (ch == ']' || ch == ',') {
            if (!num.empty()) {
                out.back().push_back(std::stoi(num));
                num.clear();
            }
            if (ch == ']') --depth;
        } else if ((ch >= '0' && ch <= '9') || ch == '-') {
            num += ch;
        }
    }
    return out;
}


// ---------------------------------------------------------------- serving (q4e_serve.hpp, SERVE.md): Strata's engine protocol
// over Engine. The MTP layer catches up after a window only when the next token is known (the next verify or draft call),
// so a sampled token gets the right pair too.
// Qwen4 chat's end-of-turn token, <|im_end|>. The model's PLE EOS (qwen4exp.ple.eos_token_id: 248044 in the Unsloth/ISTA
// files) comes from the GGUF metadata as Engine::ple_eos.
constexpr int QWEN4_IM_END = 248046;

class Served : public ServeEngine {
  public:
    Served(Engine& en, bool mtp) : en(en), mtp(mtp), nx(TMAX), md(TMAX), lg(VOCAB) {}
    int vocab() const override { return VOCAB; }
    int max_context() const override { return MAXPOS; }
    int image_pad() const override { return VISION ? en.ple_image : -1; }
    int image_width() const override { return VISION ? N : 0; }
    // the next read's pictures: the read gives them to the slot it reads in (prefill: engine slot 0, read_in_slot: its slot),
    // after the conversations moved; the rows go after the read
    void set_images(const std::vector<Image>& images) override { pimg = images; }
    std::vector<Image> pimg;
    bool is_eos(int t) const override { return t == QWEN4_IM_END || t == en.ple_eos; }
    int max_window() const override {   // Q4E_SNAP_T bounds the snapshots a draft window can keep (Titan)
#ifdef Q4E_TITAN
        return std::min(TMAX, titan_snap_t());
#else
        return TMAX;
#endif
    }
    const std::vector<int>& tokens() const override { return en.hist; }
    // clear any draft state built from the last commit's greedy continuation (fold draft, pending MTP pairs)
    void drop_draft() override {
        pend.on = false;
        folded = false;
        d0 = -1;
        mrow = 0;
        p0 = 0.f;
    }
    int rewind(int p) override {
        drop_draft();
        if (p >= (int) en.hist.size()) return (int) en.hist.size();
        const int b = en.load_best_ckpt(p);   // the checkpoint before the last prompt's last token, or a chunked read's latest before p
        if (b >= 0) return b;
        en.reset();
        return 0;
    }
    int prefill(const int* ids, int n, const std::function<bool(int)>& chunk_done) override {
        mout_gone();
        if (n <= 0) throw std::runtime_error("q4e serve: an empty prompt read");
        if (prof.rounds) {   // Q4E_SERVE_PROF=1: the last reply's rounds, ms a round
            std::fprintf(stderr, "q4e serve prof: %d rounds: drafts %.2f, catch-up %.2f, window %.2f (host prep %.2f, wait %.2f), commit %.2f, "
                                 "outside the engine %.2f ms a round\n", prof.rounds, prof.dr / prof.rounds, prof.cu / prof.rounds, prof.ver / prof.rounds,
                         1e3 * en.t_prep / prof.rounds, 1e3 * en.t_wait / prof.rounds, prof.com / prof.rounds, prof.out / prof.rounds);
            prof = {};
            en.t_prep = en.t_wait = 0;
        }
        en.set_slot_images(0, pimg);
        struct Rows {   // the request's rows go when the read ends, however it ends
            Engine& en;
            ~Rows() { en.drop_rows(0); }
        } rows_go{en};
        const bool caught = catch_up(ids[0]);
        const int pos0 = (int) en.hist.size();
        if (pos0 + n > MAXPOS) throw std::runtime_error("q4e serve: past the KV's " + std::to_string(MAXPOS) + " positions");
        if (!caught) fix_boundary_pair(0, pos0, ids[0]);   // catch_up wrote the same pair at pos0 when it had one pending
        int nxt = -1, start = 0;
        if (en.pf && n - 1 >= en.pf_min) {   // all but the last token in chunks (with the MTP layer's cache of their pairs)
            il_ok = reading0;   // a batch slot's read: the other slots' windows may go between its chunks (none at its end)
            struct Il {
                bool& f;
                ~Il() { f = false; }
            } il_end{il_ok};
            if (!en.pf->read(ids, n - 1, pos0, chunk_done)) {
                pend.on = false;
                d0 = -1;
                return -1;
            }
            start = n - 1;
        }
        // windows of TMAX up to the last token, a checkpoint, then the last token alone (the same bits as any split). The last token
        // read alone (the rest kept: a parked prompt back, the same prompt again) checkpoints too when there is none just before it:
        // Strata's server cuts a reply at its thinking budget and sends the prompt again with the thinking, which goes back there
        // (11 Dec: without it a parked prompt that came back read all 15,845 tokens again, 9 s, instead of the thinking's 1,007)
        bool ck_new = false;
        memlog("the read done");
        for (int i = start; i < n;) {
            if (i == n - 1 && (n > 1 || en.ck_pos != pos0)) en.save_ckpt(), ck_new = true, memlog("the checkpoint saved");
            const int T = i < n - 1 ? std::min(TMAX, n - 1 - i) : 1;
            en.window(ids + i, T, pos0 + i, nx.data(), nullptr);
            nxt = nx[T - 1];
            lrow = T - 1;
            if (mtp) {   // pairs (token at p + 1 + j, h of p + j); the last pair's token is the next one, known later
                en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                pend.on = true;
                pend.pos = pos0 + i + 1;
                pend.toks.assign(ids + i + 1, ids + i + T);
                if (i + T < n) catch_up(ids[i + T]);
            }
            if (!chunk_done(i + T)) {
                pend.on = false;
                d0 = -1;
                return -1;
            }
            i += T;
        }
        // the conversation as read up to the prompt's last token but one (its checkpoint) parked, for the same prompt sent again or a
        // longer one that goes on from it (prompts of up to Q4E_PARK_PROMPT_MAX positions, 32768; longer ones keep the checkpoints
        // a chunked read leaves)
        static const int ppmax = std::getenv("Q4E_PARK_PROMPT_MAX") ? std::atoi(std::getenv("Q4E_PARK_PROMPT_MAX")) : 32768;
        if (ck_new && en.ck_pos > 0 && en.ck_pos <= ppmax && !en.k[0].slots.empty()) en.park_slot(0, true);
        return nxt;
    }
    void verify(const int* win, int n, int* next) override {
        mout_gone();
        auto t0 = std::chrono::steady_clock::now();
        if (prof_on && prof.have_end) prof.out += ms(prof.end, t0);
        // a round whose drafts came from the prompt (no draft() call): the MTP layer skips its catch-up (Q4E_ON=cu keeps it); it
        // drafts again after a round without drafts. The answer is the same either way
        if (n > 1 && !drafted && !on_cu) {
            pend.on = false;
            d0 = -1;
        }
        // the fold: the MTP layer right after the window on the cards when the next round drafts with it (not after a round of the
        // prompt's drafts, as above); no catch-up then
        folded = mtp && en.fold_ok && n <= mtp_graph_max() && !(n > 1 && !drafted && !on_cu);
        drafted = false;
        catch_up(win[0]);
        auto t1 = std::chrono::steady_clock::now();
        vpos = (int) en.hist.size();
        vwin.assign(win, win + n);
        en.window(win, n, vpos, next, nullptr, n > 1, folded ? fmd.data() : nullptr);
        lrow = 0;
        if (prof_on) prof.cu += ms(t0, t1), prof.ver += ms(t1, std::chrono::steady_clock::now()), ++prof.rounds;
    }
    void commit(int a) override {
        auto t0 = std::chrono::steady_clock::now();
        const int n = (int) vwin.size();
        en.commit(a, n, vpos + a + 1);
        // Q4E_ON=nosync (7 Dec, P1c): no wait here; k_commit's copies (a rejected draft's snapshots, ~30 MB) run while the host
        // sends the tokens and makes the next round's inputs: everything after them is on the same streams (the same bits)
        if (!Engine::on("nosync")) en.sync();
        if (prof_on) {
            prof.end = std::chrono::steady_clock::now();
            prof.have_end = true;
            prof.com += ms(t0, prof.end);
        }
        if (folded) {   // row a's draft and MTP residual came with the window
            pend.on = false;
            d0 = fmd[a];
            p0 = en.mprob[a];
            mrow = a;
        } else if (mtp) {
            en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, a + 1);
            pend.on = true;
            pend.pos = vpos + 1;
            pend.toks.assign(vwin.begin() + 1, vwin.begin() + 1 + a);
        }
        folded = false;
    }
    // ---- batch slots (--batch): request slot p's conversation in engine slot es[p] (-1: none), owner[] the other way. A slot's
    // prompt is read in engine slot 0 (the graphs of one conversation work there); the decoding slots sit in engine slots
    // 0 .. n - 1 when they step (moved down if needed: a move only goes to a slot as large or larger)
    std::vector<int> es, owner;
    int last_n = 0;   // the last batch_step's slots (1: the one-conversation window)
    // a prompt read in engine slot 0 for a batch slot (batch_read): slot 0 is taken though no owner holds it yet (batch_grow moves
    // nothing in); or read_in_slot in extra engine slot k while slot 0's conversation decodes. il_ok: inside the read's chunks,
    // where the other slots' windows may go between them (12 Dec 2026), not after its last window, whose row/draft is its answer
    bool reading0 = false, il_ok = false;
    bool batch_interleave_ok() const override { return il_ok; }
    bool batch_live(int p) const override { return !es.empty() && p >= 0 && p < (int) es.size() && es[p] >= 0; }
    void batch_sync() override { en.sync(); }
    int batch_slots() const override { return en.nslot > 1 ? en.nslot : 0; }
    int cap(int k) const { return en.scap(k); }
    // the free extra slot that takes npos positions, the smallest such (the large ones stay free for long conversations); -1: none
    int free_fit(int npos) const {
        int best = -1;
        for (int k = 1; k < en.nslot; ++k)
            if (owner[k] < 0 && npos <= cap(k) && (best < 0 || cap(k) < cap(best))) best = k;
        return best;
    }
    // room a decoding conversation that moves out of slot 0 should find in its new slot beyond what it holds (Q4E_SLOT_SPARE, 2048
    // positions; 10 Dec: a move with 8 to spare filled the slot a few hundred tokens later)
    static int slot_spare() {
        static const int v = [] { const char* e = std::getenv("Q4E_SLOT_SPARE"); return e ? std::max(8, std::atoi(e)) : 2048; }();
        return v;
    }
    void move_engine(int from, int to) {
        en.copy_slot(from, to, (int) en.slot_hist(from).size());
        if (!sd0.empty()) sd0[to] = sd0[from], sp0[to] = sp0[from], smrow[to] = smrow[from], sd0[from] = -1, smrow[from] = -1;
        const int p = owner[from];
        owner[to] = p;
        if (p >= 0) es[p] = to;
        owner[from] = -1;
        if (from != 0) {
            en.slot_hist(from).clear(), en.set_slot_images(from, {});
            if (from < (int) en.tail_pos.size()) en.tail_pos[(size_t) from] = 0;
        }
    }
    void batch_hold() override {
        if (owner.empty() || owner[0] < 0) return;
        const int n = (int) en.hist.size();
        int k = free_fit(n + slot_spare());   // a slot it can grow in, else the smallest that takes it
        if (k < 0) k = free_fit(n + 8);
        if (k >= 0) {
            en.park_slot(k);   // the free slot's conversation, before the move writes over it
            move_engine(0, k);
            pend.on = false;
            d0 = -1;
            return;
        }
        throw std::runtime_error("refused: the decoding slot in engine slot 0 (" + std::to_string(n) + " positions) has nowhere to go");
    }
    // ---- a decoding conversation that fills its extra slot (10 Dec; before, its reply ended there: "length", an agent's step cut
    // short): it goes on in engine slot 0 when that is free (slot 0's last conversation parked, its next turn finds it there), or
    // in place of slot 0's decoding conversation when that one fits this slot with room to spare (it moves here; this one is
    // parked and brought back into slot 0, whose K/V has every position). 1: room now; 0: neither yet (the serving loop holds the
    // conversation until slot 0 is free); -1: never (slot 0 itself is full: the context's end)
    int batch_grow(int p) override {
        if (es.empty() || es[p] < 0) return -1;
        const int k = es[p], h = (int) en.slot_hist(k).size();
        if (h + 2 <= cap(k)) return 1;
        if (k == 0) return -1;
        if (reading0) return 0;   // engine slot 0 reads a prompt (its windows between the read's chunks): held until the read ends
        if (owner[0] < 0) {
            if (!en.hist.empty()) en.park_slot(0);   // slot 0's last conversation (a finished request's)
            move_engine(k, 0);   // (its next draft goes with it: the MTP layer's K/V moved too)
            en.adopted();
            pend.on = false;
            d0 = -1;
            std::fprintf(stderr, "q4e serve: slot %d's conversation filled engine slot %d (%d positions): on in engine slot 0\n", p, k, h);
            return 1;
        }
        const int h0 = (int) en.hist.size();
        if (h0 + slot_spare() > cap(k)) return 0;
        // swap: this one parked, slot 0's moved over it, this one back into slot 0
        const std::vector<int> mine = en.slot_hist(k);
        en.park_slot(k);
        int plen = 0;
        const int pi = en.park_find(mine.data(), h, plen);
        if (pi < 0 || plen != h) return 0;   // (not parked: the host pool has no room for it)
        const int q = owner[0];
        move_engine(0, k);   // owner[k] = q
        en.unpark(pi, 0);    // (adopted)
        owner[0] = p, es[p] = 0;
        pend.on = false;
        d0 = -1;
        if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;
        mout_gone();
        std::fprintf(stderr, "q4e serve: slot %d's conversation filled engine slot %d (%d positions): on in engine slot 0, slot %d's "
                             "(%d positions) in engine slot %d\n", p, k, h, q, h0, k);
        return 1;
    }
    // before a prompt is read in engine slot 0 (GEN, BGEN): a free engine slot or a parked conversation that is the start of ids (a
    // request that went on in a slot and comes back to the one-conversation path, a conversation's next turn) comes into slot 0 first,
    // so only the rest is read; slot 0's own conversation is parked when the prompt does not go on with it. Slots keep their
    // conversation after their request ends, for this
    void batch_adopt(const int* ids, int n) override {
        if (es.empty()) es.assign(en.nslot, -1), owner.assign(en.nslot, -1);
        if (owner[0] >= 0) return;
        auto common = [&](const std::vector<int>& h) {
            int s = 0;
            while (s < (int) h.size() && s < n && h[s] == ids[s]) ++s;
            return s;
        };
        const int own = common(en.hist);
        // what slot 0 keeps of its own conversation: all of it when the prompt goes on past it, else what goes back to a checkpoint
        // (11 Dec: one that shares the prompt but has no checkpoint there keeps nothing; it beat the parked prompt, which then
        // was read again whole). The prompt's last token is always read, so a slot or a parked conversation is of use only up to
        // n - 1 tokens
        const int upto = std::min(own, n - 1);
        const int keep = upto >= (int) en.hist.size() ? (int) en.hist.size() : en.best_ckpt(upto);
        int best = -1, bl = keep;
        for (int k = 1; k < en.nslot; ++k) {
            if (owner[k] >= 0) continue;
            const std::vector<int>& h = en.slot_hist(k);
            const int c = common(h);
            if (c == (int) h.size() && c <= n - 1 && c > bl + 64) best = k, bl = c;
        }
        int plen = 0;
        int pi = en.park_find(ids, n - 1, plen);
        bool from_park = pi >= 0 && plen > (best >= 0 ? bl : keep + 64);
        if (best < 0 && !from_park) {
            if (own < (int) en.hist.size()) en.park_slot(0);   // the read keeps only the shared start of slot 0's conversation
            return;
        }
        if (own < (int) en.hist.size()) {
            // parking slot 0 can throw parked conversations out and moves the others' indices: the one found is the last to go, and
            // is looked up again (6 Dec: the index from before the parking went to unpark)
            if (from_park) en.park_touch(pi);
            en.park_slot(0);
            if (from_park) {
                pi = en.park_find(ids, n - 1, plen);
                from_park = pi >= 0 && plen > (best >= 0 ? bl : keep + 64);
                if (best < 0 && !from_park) return;
            }
        }
        if (from_park) {
            en.unpark(pi, 0);
            best = -1, bl = plen;
        } else {
            en.copy_slot(best, 0, (int) en.slot_hist(best).size());
            en.adopted();
        }
        pend.on = false;
        d0 = -1;
        mout_gone();
        if (!sd0.empty()) sd0[0] = -1;
        if (from_park) std::fprintf(stderr, "q4e serve: a parked conversation (%d tokens) into slot 0 for the next prompt\n", bl);
        else std::fprintf(stderr, "q4e serve: engine slot %d's conversation (%d tokens) into slot 0 for the next prompt\n", best, bl);
    }
    // a prompt read in free extra slot k through multi windows (16 tokens a window, the MTP layer's pairs after each), when engine
    // slot 0's conversation decodes and is too long for an extra slot: slower than slot 0's chunked read, but the other
    // conversations go on. What the slot holds (a finished conversation) or a parked conversation the prompt starts with is kept.
    // The window read's sums are the decode windows' (f32): a prompt read alone goes through the chunked read (f16 products), so
    // its first tokens can differ a little
    int read_in_slot(int p, int k, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) {
        lanes_init();
        auto common = [&](const std::vector<int>& h) {
            int s = 0;
            while (s < (int) h.size() && s < n && h[s] == ids[s]) ++s;
            return s;
        };
        const std::vector<int>& hk = en.slot_hist(k);
        int plen = 0;
        int pi = en.park_find(ids, n - 1, plen);
        if (!(common(hk) == (int) hk.size() && (int) hk.size() < n && (int) hk.size() >= plen)) {
            if (pi >= 0) en.park_touch(pi);
            en.park_slot(k);   // its conversation, before the read writes over it
            pi = en.park_find(ids, n - 1, plen);   // the parking moves the parked conversations' indices
            if (pi >= 0 && plen <= cap(k)) en.unpark(pi, k);
            else en.reset_slot(k);
        }
        en.set_slot_images(k, pimg);
        struct Rows {
            Engine& en;
            int k;
            ~Rows() { en.drop_rows(k); }
        } rows_go{en, k};
        kept = (int) en.slot_hist(k).size();
        if (kept < n) fix_boundary_pair(k, kept, ids[kept]);
        std::vector<int> lay((size_t) k + 1, 0), nx(TMAX), md(TMAX), pos((size_t) k + 1, 0), mt;
        int first = -1;
        // between its windows the read is idle (window_lay syncs), so the other slots' windows may step there (batch_interleave_ok)
        struct Il {
            bool& f;
            bool old;
            ~Il() { f = old; }
        } il_end{il_ok, il_ok};
        il_ok = true;
        for (int i = kept; i < n;) {
            const int T = std::min(TS, n - i);
            lay[(size_t) k] = T;
            pos[(size_t) k] = (int) en.slot_hist(k).size() + 1;   // the MTP layer's pairs: (token at p + 1, h of p)
            en.window_lay(lay, ids + i, nx.data(), false);
            first = nx[(size_t) T - 1];
            if (mtp) {
                mt.assign(ids + i + 1, ids + i + T);
                mt.push_back(i + T < n ? ids[i + T] : first);   // the last pair's token: the greedy next one (a guess for a sampled reply)
                en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                en.mtp_lay(lay, mt.data(), pos.data(), md.data());
                sd0[k] = md[(size_t) T - 1], sp0[k] = en.mprob[(size_t) T - 1], smrow[k] = T - 1;
                for (int e = 0; e < en.nslot; ++e)
                    if (e != k) smrow[e] = -1;
            }
            lrow = T - 1;
            i += T;
            il_ok = i < n;   // the last window's row (lrow) and draft are the read's answer: no window after it
            if (!chunk_done(i - kept)) return -1;
        }
        owner[k] = p, es[p] = k, last_n = 0;
        std::fprintf(stderr, "q4e serve: prompt of %d tokens (%d kept) read in engine slot %d's windows: slot 0 decodes %d positions\n", n, kept, k,
                     (int) en.hist.size());
        return first;
    }
    // ---- a prompt for free extra slot k read in engine slot 0's chunks while slot 0's conversation decodes and is too long for a
    // free slot (10 Dec): that conversation parked for the moment (pinned), the prompt read as a request alone (what a free slot
    // or the parked ones hold of it is kept), moved to slot k, slot 0's conversation back. The windows' read of the same prompt
    // in slot k (read_in_slot) takes ~3.5 ms a token while every conversation waits (an agent's 10k prompt: ~35 s); this,
    // ~0.6 ms a token and the two copies of slot 0's (~7 ms a 1,000 positions each). The prompt's MTP pair at its end has the
    // greedy next token, as read_in_slot's. -2: not taken (no room to park; the caller reads in the windows)
    int read_through_slot0(int p, int k, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) {
        const int q = owner[0];
        const std::vector<int> mine = en.hist;
        if (en.park_bytes(0, (int) mine.size()) > Engine::park_cap() / 2) return -2;   // (the prompt's own parking needs room too)
        en.park_slot(0);
        int pa = en.park_exact(mine);
        if (pa < 0) return -2;
        en.park_pin(pa, true);
        const auto t0 = std::chrono::steady_clock::now();
        auto back = [&] {   // slot 0's conversation back where it was
            const int i = en.park_exact(mine);
            if (i < 0) throw std::runtime_error("q4e serve: slot 0's decoding conversation, parked for a read, is gone from the parked ones");
            en.park_pin(i, false);
            en.unpark(i, 0);   // (adopted)
            owner[0] = q, es[q] = 0;
            pend.on = false;
            d0 = -1;
            if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;
        };
        owner[0] = -1, es[q] = -1;
        pend.on = false;
        d0 = -1;
        mout_gone();
        batch_adopt(ids, n);   // what a free slot or the parked ones hold of the prompt into slot 0 (slot 0's own: parked above)
        int same = 0;
        while (same < (int) en.hist.size() && same < n && en.hist[same] == ids[same]) ++same;
        same = std::min(same, n - 1);
        kept = rewind(same);
        const int first = prefill(ids + kept, n - kept, chunk_done);
        if (first < 0) {
            back();
            return -1;
        }
        catch_up(first);   // the prompt's last MTP pair, with the greedy next token (a guess for a sampled reply)
        pend.on = false;
        d0 = -1;
        en.park_slot(k);   // the free slot's conversation, before the move writes over it
        move_engine(0, k);
        owner[k] = p, es[p] = k;
        if (!sd0.empty()) sd0[k] = -1, smrow[k] = -1;
        back();
        mout_gone();
        last_n = 0;   // batch_logits: the read's last row (no window since)
        std::fprintf(stderr, "q4e serve: prompt of %d tokens (%d kept) read in engine slot 0 for engine slot %d (slot 0's %zu positions parked "
                             "meanwhile), %.0f ms\n", n, kept, k, mine.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return first;
    }
    // the free extra slot that holds the start of ids (only the rest is read there), the longest such; -1: none
    int free_holding(const int* ids, int n, int& len) const {
        int best = -1;
        len = 0;
        for (int k = 1; k < en.nslot; ++k) {
            if (owner[k] >= 0 || n + 64 > cap(k)) continue;
            const std::vector<int>& h = en.slot_hist(k);
            if (h.empty() || (int) h.size() >= n || (int) h.size() <= len || !std::equal(h.begin(), h.end(), ids)) continue;
            best = k, len = (int) h.size();
        }
        return best;
    }
    int batch_read(int p, const int* ids, int n, int& kept, const std::function<bool(int)>& chunk_done) override {
        if (es.empty()) es.assign(en.nslot, -1), owner.assign(en.nslot, -1);
        if (n <= 0) throw std::runtime_error("q4e serve: an empty prompt read");
        struct R0 {   // slot 0 taken while this read lasts (the chunked reads below are in slot 0; read_in_slot sets il_ok, not reading0)
            bool& f;
            ~R0() { f = false; }
        } r0_end{reading0};
        if (owner[0] >= 0) {   // slot 0 decodes: its conversation moves to a free slot, or the prompt is read in one
            // (10 Dec: the smallest free slot that takes it with room to grow, Q4E_SLOT_SPARE; else as before, the smallest that
            // takes it; a move first: the prompt is then read in slot 0's chunks)
            const int h = (int) en.hist.size();
            const int mv = free_fit(h + slot_spare());
            if (mv < 0) {
                // the slot that holds the prompt's start (a conversation's next turn), else the smallest with room to grow
                int have = 0, rd = free_holding(ids, n, have);
                if (rd < 0) rd = free_fit(n + slot_spare());
                if (rd < 0) rd = free_fit(n + 64);
                if (rd >= 0) {
                    int plen = 0;
                    en.park_find(ids, n - 1, plen);
                    have = std::max(have, plen);
                    // through slot 0's chunks when that is cheaper than the windows (Q4E_READ_PARK=0: never): ~3.5 ms a token in
                    // the windows against ~0.6 and slot 0's conversation parked and back (~16 us a position)
                    static const bool rp = [] { const char* v = std::getenv("Q4E_READ_PARK"); return !(v && std::string(v) == "0"); }();
                    if (rp && Engine::park_cap() && 3.5 * (n - have) > 0.6 * (n - have) + 0.016 * h + 20) {
                        reading0 = true;
                        const int r = read_through_slot0(p, rd, ids, n, kept, chunk_done);
                        reading0 = false;
                        if (r != -2) return r;
                    }
                    return read_in_slot(p, rd, ids, n, kept, chunk_done);
                }
            }
        }
        batch_hold();
        batch_adopt(ids, n);
        reading0 = true;
        // what engine slot 0's conversation (the last GEN's or a finished slot's) shares with the prompt is kept
        int same = 0;
        while (same < (int) en.hist.size() && same < n && en.hist[same] == ids[same]) ++same;
        same = std::min(same, n - 1);
        kept = rewind(same);
        const int first = prefill(ids + kept, n - kept, chunk_done);
        if (!sd0.empty()) sd0[0] = -1, smrow[0] = -1;   // slot 0's draft was its last conversation's
        if (first < 0) return -1;
        owner[0] = p, es[p] = 0, last_n = 0;
        return first;
    }
    void batch_step(const int* slots, const int* toks, int n, int* next) override {
        // a row each, the slots where they are (a layout with 0 rows for the engine slots not decoding)
        std::vector<int> rows((size_t) n, 1), keep((size_t) n, 0);
        batch_verify(slots, rows.data(), n, toks, next, en.fold_ok);   // (no catch-up without the fold: nothing drafts here)
        batch_commit(slots, n, keep.data());
    }
    const float* batch_logits(int p) override {
        // after the read: its last window's row; after batch_verify: the slot's first row
        if (last_n != 0 && (es.empty() || p < 0 || p >= (int) es.size() || es[p] < 0))
            throw std::runtime_error("q4e: batch_logits: no row for slot " + std::to_string(p));
        const int row = last_n == 0 ? lrow : lrow0[(size_t) es[p]];
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) row * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    // slot p's row r of the last batch_verify (r = 0: batch_logits): a sampled conversation picks a row at a time over its drafts
    bool batch_drafts_sampled() const override { return true; }
    const float* batch_logits_row(int p, int r) override {
        if (last_n != -1 || r == 0) return batch_logits(p);
        if (es.empty() || p < 0 || p >= (int) es.size())
            throw std::runtime_error("q4e: batch_logits_row: slot " + std::to_string(p) + " does not exist");
        const int e = es[p];
        if (e < 0 || r < 0 || r >= (vlay.size() > (size_t) e ? vlay[(size_t) e] : 0))
            throw std::runtime_error("q4e: batch_logits_row(" + std::to_string(p) + ", " + std::to_string(r) + ") outside the slot's rows");
        const int row = lrow0[e] + r;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) row * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    // slot p's next draft from the window's fold is not for the token it goes on with (a sampled pick other than the row's greedy
    // token, whose pair the fold read): none from the draft layer next window (its chain would go on from the wrong token too)
    void batch_drop_draft(int p) override {
        if (es.empty() || es[p] < 0 || sd0.empty()) return;
        sd0[es[p]] = -1, smrow[es[p]] = -1;
    }
    // ---- drafts in the batch slots' windows: the slots stay in their engine slots (a layout's row count each, 0: not in the
    // window); per engine slot the draft layer's next draft (from the last window's fold or chain step), its probability and the
    // m_out row of its residual (-1: gone: another use of the draft layer wrote over m_out)
    std::vector<int> sd0, smrow, lrow0;   // lrow0: each engine slot's first row in the last batch_verify
    std::vector<float> sp0;
    std::vector<int> vlay, vfmd;          // the last batch_verify's layout, its fold's draft a row
    std::vector<float> vfp;
    bool batch_drafts() const override { return true; }
    void mout_gone() {   // another use of the draft layer wrote over m_out
        for (int& r : smrow) r = -1;
    }
    void lanes_init() {
        if ((int) sd0.size() == en.nslot) return;
        sd0.assign(en.nslot, -1), smrow.assign(en.nslot, -1), lrow0.assign(en.nslot, 0), sp0.assign(en.nslot, 0.f);
    }
    void batch_mtp(const int* slots, const int* cur, const int* want, int n, std::vector<std::vector<int>>& out) override {
        lanes_init();
        out.assign((size_t) n, {});
        if (!mtp) return;
        if (pend.on)   // slot 0's prompt read left its last pair for the draft layer, its token the slot's next: read it now
            for (int i = 0; i < n; ++i)
                if (es[slots[i]] == 0) {
                    mout_gone();
                    catch_up(cur[i]);
                    if (d0 >= 0) sd0[0] = d0, sp0[0] = p0, smrow[0] = mrow;
                    d0 = -1;
                    break;
                }
        std::vector<int> chain((size_t) n, 0);
        int most = 0;
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            if (want[i] <= 0 || sd0[e] < 0 || sp0[e] < min_p) continue;
            out[(size_t) i].push_back(sd0[e]);
            chain[(size_t) i] = want[i] > 1 && smrow[e] >= 0;
            most = std::max(most, want[i]);
        }
        std::vector<int> lay, toks, pos((size_t) en.nslot, 0), md(TMAX), order;
        for (int j = 1; j < most; ++j) {   // a draft-layer window of the slots still drafting: one row each, in engine slot order
            order.clear();
            for (int e = 0; e < en.nslot; ++e)
                for (int i = 0; i < n; ++i)
                    if (es[slots[i]] == e && chain[(size_t) i] && (int) out[(size_t) i].size() < want[i]) order.push_back(i);
            if (order.empty()) break;
            lay.assign((size_t) en.nslot, 0), toks.clear();
            int q = 0;
            for (int i : order) {
                const int e = es[slots[i]];
                lay[(size_t) e] = 1, toks.push_back(out[(size_t) i].back()), pos[(size_t) e] = (int) en.slot_hist(e).size() + j;
                en.copy_rows(&Card::m_h, q++, &Card::m_out, smrow[e], 1);
            }
            while (!lay.empty() && !lay.back()) lay.pop_back();
            en.mtp_lay(lay, toks.data(), pos.data(), md.data());
            for (int e = 0; e < en.nslot; ++e) smrow[e] = -1;   // m_out now holds this window's rows only
            q = 0;
            for (int i : order) {
                const int e = es[slots[i]];
                smrow[e] = q;
                if (en.mprob[(size_t) q] < min_p) chain[(size_t) i] = 0;
                else out[(size_t) i].push_back(md[(size_t) q]);
                ++q;
            }
        }
    }
    void batch_verify(const int* slots, const int* rows, int n, const int* toks, int* next, bool fold) override {
        lanes_init();
        pend.on = false;   // the one conversation's pending pairs (a slot's prompt read) are not caught up in a batched window
        d0 = -1;
        // the draft layer after the window: on the cards right after it (the fold), or, where the fold cannot run (no card-to-card
        // copies: Q4E_XCHG=host; Q4E_FOLD=0), over the kept rows in batch_commit, as the one conversation's catch-up (issue #46: the
        // window threw "no fold here" and the engine ended as soon as two conversations decoded at once)
        fold = fold && mtp;
        vcu = fold && !en.fold_ok;
        fold = fold && en.fold_ok;
        vlay.assign((size_t) en.nslot, 0);
        std::vector<int> start((size_t) n, 0);
        for (int i = 0, o = 0; i < n; ++i) start[(size_t) i] = o, o += rows[i], vlay[(size_t) es[slots[i]]] = rows[i];
        std::vector<int> tk, nx(TMAX);
        int T = 0;
        for (int e = 0; e < en.nslot; ++e) {
            lrow0[e] = T;
            for (int i = 0; i < n; ++i)
                if (es[slots[i]] == e) tk.insert(tk.end(), toks + start[(size_t) i], toks + start[(size_t) i] + rows[i]);
            T += vlay[(size_t) e];
        }
        while (!vlay.empty() && !vlay.back()) vlay.pop_back();
        vfmd.assign(TMAX, -1);
        vfp.assign(TMAX, 0.f);
        const auto t0 = std::chrono::steady_clock::now();
        en.window_lay(vlay, tk.data(), nx.data(), true, fold ? vfmd.data() : nullptr);
        vms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), vT = T, vn = n;
        if (vcu) vnx.assign(nx.begin(), nx.begin() + T);   // each row's greedy token: its pair's token in the catch-up
        else note_ms(fold, T, n, vms);
        if (fold) vfp.assign(en.mprob.begin(), en.mprob.end());
        for (int& r : smrow) r = -1;   // the fold wrote m_out's rows: batch_commit points each slot at its row
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            for (int r = 0; r < rows[i]; ++r) next[start[(size_t) i] + r] = nx[(size_t) (lrow0[e] + r)];
        }
        vfold = fold;
        last_n = -1;   // batch_logits: a slot's first row of this window
    }
    void batch_commit(const int* slots, int n, const int* keep) override {
        std::vector<int> kp(vlay.size(), 0);
        for (int i = 0; i < n; ++i) {
            const int e = es[slots[i]];
            kp[(size_t) e] = keep[i];
            const int r = lrow0[e] + keep[i];   // the fold's draft of the slot's last kept row (none without the fold)
            sd0[e] = vfmd[(size_t) r], sp0[e] = vfp[(size_t) r], smrow[e] = vfold ? r : -1;
        }
        en.commit_lay(vlay, kp.data());
        if (vcu) batch_catch_up(kp);
    }
    // without the fold: the draft layer reads each slot's kept rows' pairs (row j's greedy token, its h, at the position after it),
    // the rows the fold reads; a slot's last pair gives its next window's first draft. Its ms count with the window's for the plan
    void batch_catch_up(const std::vector<int>& kp) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<int> lay(vlay.size(), 0), toks, pos(vlay.size(), 0), md(TMAX);
        for (int e = 0, q = 0; e < (int) vlay.size(); ++e) {
            if (vlay[(size_t) e] <= 0) continue;
            const int r = kp[(size_t) e] + 1;
            lay[(size_t) e] = r;
            pos[(size_t) e] = (int) en.slot_hist(e).size() - kp[(size_t) e];   // row 0's position + 1 (the slot kept r rows)
            toks.insert(toks.end(), vnx.begin() + lrow0[e], vnx.begin() + lrow0[e] + r);
            en.copy_rows(&Card::m_h, q, &Card::w_res, lrow0[e], r);
            q += r;
        }
        en.mtp_lay(lay, toks.data(), pos.data(), md.data());
        for (int e = 0, q = 0; e < (int) vlay.size(); ++e) {
            if (vlay[(size_t) e] <= 0) continue;
            q += lay[(size_t) e];
            sd0[e] = md[(size_t) (q - 1)], sp0[e] = en.mprob[(size_t) (q - 1)], smrow[e] = q - 1;
        }
        note_ms(true, vT, vn, vms + std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    // a window's ms for the plan (a graph's first launch is slower: not counted)
    void note_ms(bool fold, int T, int n, double ms) {
        const size_t f = fold, ti = (size_t) std::min(T, TMAX), ni = (size_t) std::min(n, TMAX);
        if (++wcnt[f][ti][ni] > 1) {
            double& m = wms[f][ti][ni];
            m = m > 0 ? 0.9 * m + 0.1 * ms : ms;
            wscale[f][ni] = 0.95 * wscale[f][ni] + 0.05 * (ms / base_ms(T, n, fold));
        }
    }
    // a batched window's ms: what windows of T rows over n slots took lately (decayed, from their second on), else the windows of one
    // conversation (5 Dec, T 1 .. 16: their fold too) and 0.6 ms a slot (without the fold: 1.2 + 0.2 ms a row less), times what the
    // measured windows of n slots took against that (decayed)
    static double base_ms(int T, int n, bool fold) {
        static const double base[TMAX + 1] = {0, 8.4, 10.5, 13.1, 16.0, 18.6, 21.0, 23.5, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0, 44.0, 47.0, 50.0};
        T = std::max(1, std::min(T, TMAX)), n = std::max(1, std::min(n, TMAX));
        return base[T] + 0.6 * (n - 1) - (fold ? 0.0 : 1.2 + 0.2 * T);
    }
    double batch_ms(int T, int n, bool fold) const override {
        fold = fold && mtp;
        T = std::max(1, std::min(T, TMAX)), n = std::max(1, std::min(n, TMAX));
        const double m = wms[fold][(size_t) T][(size_t) n];
        return wcnt[fold][(size_t) T][(size_t) n] > 2 && m > 0 ? m : base_ms(T, n, fold) * wscale[fold][(size_t) n];
    }
    bool vfold = false;   // the last batch_verify ran the fold
    bool vcu = false;     // the last batch_verify wants the draft layer after it without the fold: batch_commit catches up
    std::vector<int> vnx;   // (vcu) the last batch_verify's greedy token a row
    double vms = 0;       // the last batch_verify's window: its ms, rows and slots
    int vT = 0, vn = 0;
    std::vector<std::vector<double>> wms[2] = {std::vector<std::vector<double>>(TMAX + 1, std::vector<double>(TMAX + 1, 0.0)),
                                               std::vector<std::vector<double>>(TMAX + 1, std::vector<double>(TMAX + 1, 0.0))};
    std::vector<std::vector<int>> wcnt[2] = {std::vector<std::vector<int>>(TMAX + 1, std::vector<int>(TMAX + 1, 0)),
                                             std::vector<std::vector<int>>(TMAX + 1, std::vector<int>(TMAX + 1, 0))};
    std::vector<double> wscale[2] = {std::vector<double>(TMAX + 1, 1.0), std::vector<double>(TMAX + 1, 1.0)};
    int batch_room(int p) const override { return es[p] < 0 ? 0 : cap(es[p]) - (int) en.slot_hist(es[p]).size(); }
    void batch_end(int p) override {
        if (es.empty() || es[p] < 0) return;
        const int k = es[p];
        owner[k] = -1, es[p] = -1;   // the slot keeps its conversation for a request that goes on with it (batch_adopt)
    }
    const float* logits(int r) override {
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpy(lg.data() + kc.c * (VOCAB / 2), kc.w_logits + (size_t) (lrow + r) * (VOCAB / 2), (VOCAB / 2) * 4, cudaMemcpyDeviceToHost));
        }
        return lg.data();
    }
    int draft(int last, int k, int* out) override {
        mout_gone();
        if (!mtp || k <= 0) return 0;
        drafted = true;
        auto t0 = std::chrono::steady_clock::now();
        catch_up(last);
        auto t1 = std::chrono::steady_clock::now();
        struct Add {
            double& a;
            std::chrono::steady_clock::time_point t;
            ~Add() { a += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
        } add{prof.dr, t1};
        if (prof_on) prof.cu += ms(t0, t1);
        if (d0 < 0 || p0 < min_p) return 0;
        const int pos = (int) en.hist.size();   // last's position
        out[0] = d0;
        int row = mrow;
        for (int j = 1; j < k; ++j) {
            en.copy_rows(&Card::m_h, 0, &Card::m_out, row, 1);
            en.mtp_window(&out[j - 1], 1, pos + j, md.data());
            row = 0;
            if (en.mprob[0] < min_p) return j;   // the gate: the chain stops at the first unlikely draft
            out[j] = md[0];
        }
        return k;
    }
    std::string info() const override { return std::string("mtp=") + (mtp ? "nextn" : "off"); }
    long conversation_cache_mib() const override { return (long) (Engine::park_cap() >> 20); }

  private:
    // a prompt that keeps a prefix of a parked/adopted/slot conversation supplies its own token at the boundary pos: the MTP
    // pair there (written for the previous next token) is recomputed from the slot's last target residual row
    void fix_boundary_pair(int slot, int pos, int tok) {
        if (!mtp || !en.tail_on || pos <= 0) return;
        if (slot < 0 || slot >= (int) en.tail_pos.size() || en.tail_pos[(size_t) slot] != pos) return;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            CK(cudaMemcpyAsync(kc.m_h, kc.tail_h + (size_t) slot * D, (size_t) D * 4, cudaMemcpyDeviceToDevice, kc.st));
        }
        int d = -1;
        if (slot == 0) {
            en.mtp_window(&tok, 1, pos, &d);
        } else {
            // an extra slot's MTP pair must go through the multi-slot graph and the slot's SPtr buffers: mtp_window() uses the
            // non-multi graphs, which always read/write slot 0's ring and leave slot `slot`'s pair stale
            std::vector<int> lay((size_t) en.nslot, 0);
            lay[(size_t) slot] = 1;
            int posv = pos;
            en.mtp_lay(lay, &tok, &posv, &d);
        }
    }
    // the MTP layer reads its pending pairs, `last` the token of the last one (it must sit at the conversation's end); true:
    // it wrote the pair at the conversation's end
    bool catch_up(int last) {
        if (!pend.on) return false;
        pend.on = false;
        const int rows = (int) pend.toks.size() + 1;
        if (pend.pos + rows - 1 != (int) en.hist.size()) {
            d0 = -1;
            return false;
        }
        std::vector<int> mt = pend.toks;
        mt.push_back(last);
        en.mtp_window(mt.data(), rows, pend.pos, md.data());
        d0 = md[rows - 1];
        p0 = en.mprob[rows - 1];
        mrow = rows - 1;
        return true;
    }
    Engine& en;
    const bool mtp;
    std::vector<int> nx, md, vwin;
    std::vector<float> lg;
    int vpos = 0, lrow = 0, d0 = -1, mrow = 0;
    float p0 = 0.f;
    bool drafted = false;   // draft() was called for the coming verify
    bool folded = false;    // the last verify window had the MTP layer folded in (its drafts in fmd)
    std::vector<int> fmd = std::vector<int>(TMAX);
    const bool on_cu = [] { const char* e = std::getenv("Q4E_ON"); return e && std::string(e).find("cu") != std::string::npos; }();
    static double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    const bool prof_on = [] { const char* e = std::getenv("Q4E_SERVE_PROF"); return e && std::string(e) == "1"; }();
    struct {
        int rounds = 0;
        double dr = 0, cu = 0, ver = 0, com = 0, out = 0;
        bool have_end = false;
        std::chrono::steady_clock::time_point end;
    } prof;
    const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.3f; }();
    struct {
        bool on = false;
        int pos = 0;
        std::vector<int> toks;
    } pend;
};

// the drafter's vocabulary when none is named: Q4E_DRAFT_VOCAB, else the repository's engine/data/draft_vocab_sl.bin beside this
// build (engine-q4e/build/q4e), else draft_vocab.bin in the working folder
static std::string default_draft_vocab() {
    if (const char* e = std::getenv("Q4E_DRAFT_VOCAB")) return e;
    if (const char* d = std::getenv("Q4E_MTP_DIR")) {   // a native pack's own draft vocabulary
        const std::string p = std::string(d) + "/draft_vocab.bin";
        if (FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            return p;
        }
    }
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n > 0) {
        buf[n] = 0;
        std::string p(buf);
        p = p.substr(0, p.rfind('/')) + "/../../engine/data/draft_vocab_sl.bin";
        if (FILE* f = std::fopen(p.c_str(), "rb")) {
            std::fclose(f);
            return p;
        }
    }
    return "draft_vocab.bin";
}

int serve_main(int argc, char** argv) {
    const ServeArgs a = parse_serve_args(argc, argv);
    Engine::set_cache_mib(a.cache_mib);   // --conversation-cache-mib sets the park pool's budget (Q4E_PARK_MIB still wins)
    Engine::park_max_conv();              // validate Q4E_PARK_MAX_CONV at startup, not at the first park
    Engine::park_max_snap();              // validate Q4E_PARK_MAX_SNAP at startup, not at the first park
    const auto t0 = std::chrono::steady_clock::now();
    MAXPOS = std::getenv("Q4E_CTX") ? ctx_round(parse_ctx_long(std::getenv("Q4E_CTX"), "Q4E_CTX")) : ctx_round((long long) a.max_ctx);   // the K/V for --max-context
    const std::vector<int> slot_ctxs = slot_ctx_env(16384);
    if (a.batch > 1) {
        KV_SLOTS = std::min(a.batch, TMAX);
        KV_SLOT_CTXS = slot_ctxs;
    }
    VISION = a.vision;
    const bool mtp = a.spec > 0;
    if (mtp && no_mtp_layer()) throw std::runtime_error("q4e serve: --spec needs the MTP layer (Q4E_NO_MTP_LAYER is set)");
    Engine en(a.model, a.mtp, a.pack, mtp);
    // (12 Dec) the cards' least free memory after each step of the start, in one line (where the memory goes, e.g. for UD-Q5_K_XL)
    std::string mem;
    auto memstep = [&](const char* what) {
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        char b[64];
        std::snprintf(b, sizeof b, "%s%s %.2f", mem.empty() ? "" : ", ", what, fr / 1e9);
        mem += b;
    };
    memstep("weights and K/V");
    if (mtp) {
        std::string dv = a.draft_vocab;
        if (dv.empty()) {
            const std::string md = mtp_pack_dir(a.mtp);
            if (!md.empty()) {
                const std::string p = md + "/draft_vocab.bin";
                if (FILE* f = std::fopen(p.c_str(), "rb")) {
                    std::fclose(f);
                    dv = p;
                }
            }
            if (dv.empty()) dv = default_draft_vocab();
        }
        en.load_drafter(dv);
    }
    if (mtp) memstep("drafter");
    if (!en.use_graph) throw std::runtime_error("q4e serve: the window graphs are needed (no Q4E_GRAPH=0 / Q4E_PROF=1)");
    en.capture();
    memstep("token graph");
    en.capture_win();
    memstep("window graphs");
    if (mtp) en.capture_mtp();
    if (mtp) memstep("MTP graphs");
    en.pf = pf::make_reader(en, mtp, a.batch > 1);
    memstep("reader");
    std::fprintf(stderr, "q4e: GB free on the cards after: %s\n", mem.c_str());
    // the parked conversations' page-locked pools before the slots' fit is measured (page-locking them takes a while, and they
    // count against the cards' free memory). A failure names the budget knobs instead of escaping as a bare CUDA error
    if (Engine::park_cap()) {
        const size_t want = Engine::park_cap();
        for (auto& kc : en.k) {
            if (en.park_pool[kc.c]) continue;
            CK(cudaSetDevice(kc.dev));
            try {
                en.park_pool[kc.c] = (uint8_t*) host_alloc(want, cudaHostAllocPortable);
            } catch (const std::exception& e) {
                throw std::runtime_error("q4e serve: cannot allocate the parked conversations' host pool (" + std::to_string(want >> 20) +
                                         " MiB a card; lower Q4E_PARK_MIB or --conversation-cache-mib): " + e.what());
            }
        }
    }
    if (a.batch > 1) {   // as many slots as the cards hold (Q4E_SLOT_CTX positions, default 16384 each; Q4E_SLOT_KEEP_MIB kept free, 150),
                         // at most the ones the K/V's allocation left room for (the last ones go first). The extra slots' bytes
                         // include their K/V/states and (--vision) rtab; the multi graphs (capture_multi) are reserved once
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        const size_t keep = env_mib("Q4E_SLOT_KEEP_MIB", 150);
        const size_t multi_graph_b = env_mib("Q4E_SLOT_GRAPH_MIB", 64);
        const size_t fixed_b = 2 * sizeof(MTab) + 64;   // the cards' MTab copies and the 1/0 flags, once (with the first extra slot)
        const int most = std::min({a.batch, KV_SLOTS, TMAX});
        int n = 1;
        size_t used = 0;
        while (n < most) {
            const int sc = std::min(slot_ctx_of(slot_ctxs, n), MAXPOS) / 256 * 256;
            const size_t b = en.slot_bytes(sc);
            const size_t g = n == 1 ? multi_graph_b + fixed_b : 0;   // capture_multi captures all T for n > 1 once
            if (fr < keep + used + b + g) break;
            used += b, ++n;
        }
        if (n < a.batch)
            std::fprintf(stderr, "q4e serve: --batch %d: %d slots fit (%.2f GB the extra ones, %.2f GB free)\n", a.batch, n, used / 1e9, fr / 1e9);
        if (n > 1) {
            en.setup_slots(n, slot_ctxs);
            en.capture_multi();
        }
    }
    if (en.k[0].slots.empty()) en.setup_slots(1, slot_ctxs);   // slot 0 alone (its conversations parked and brought back)
    {   // (13 Dec, issue #56) what the cards really have left once everything is in: the slots' graphs and the parked pool come after
        // the lines above (on two P100 they took ~150-200 MB a card), and a request needs a little at first use
        size_t fr = SIZE_MAX;
        for (auto& kc : en.k) {
            CK(cudaSetDevice(kc.dev));
            size_t f, t;
            CK(cudaMemGetInfo(&f, &t));
            fr = std::min(fr, f);
        }
        const size_t min_free = env_mib("Q4E_SERVE_MIN_FREE_MIB", 32);
        if (fr < min_free)
            throw std::runtime_error("q4e serve: only " + std::to_string(fr / 1000000) + " MB free on the cards when serving (need " +
                                     std::to_string(min_free >> 20) +
                                     " MB): raise Q4E_KV_KEEP_TIER_MIB (two tiers) or Q4E_KV_KEEP_MIB, lower Q4E_PARK_MIB or "
                                     "--conversation-cache-mib, use fewer batch slots, or set Q4E_SERVE_MIN_FREE_MIB");
        std::fprintf(stderr, "q4e serve: %.0f MB free on the cards when serving%s\n", fr / 1e6,
                     fr < (64u << 20) ? " - few: raise Q4E_KV_KEEP_TIER_MIB (two tiers) or Q4E_KV_KEEP_MIB, or lower Q4E_PARK_MIB" : "");
    }
    ServeArgs b = a;
    b.spec = std::min(a.spec, TS - 1);
    // lookup drafts at most Q4E_SERVE_LOOKUP (default the args' --lookup): the serving loop starts a reply at 4 drafts a window and
    // doubles them while they are all taken (5 Dec, Strata's server: edits py / md 242.6 / 250.5 at 15 against 227.0 / 230.6 at 4;
    // fresh text stays at 4: 137.1, at a fixed 15 it was 129.5)
    b.lookup = std::min(a.lookup, (int) env_int("Q4E_SERVE_LOOKUP", TMAX - 1, 0, TMAX - 1));
    std::fprintf(stderr, "q4e serve: loaded in %.1f s, spec %d, lookup %d, max context %d\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), b.spec, b.lookup, MAXPOS);
    Served s(en, mtp);
    return serve(s, b);
}
}  // namespace q4e

int main(int argc, char** argv) {
    using namespace q4e;
    // (13 Dec, issue #56) every kernel's code on the cards before the K/V takes what is left: with CUDA's lazy loading (the
    // default since 12.2) the read's kernels came in during the first prompt read and took ~35 MB a card the load had already given
    // away. CUDA_MODULE_LOADING set in the environment wins
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    pf::p2p_check();   // (13 Dec) peer access tried in a child process first, before this one touches CUDA
    if (wants_serve(argc, argv)) {
        int code = 1;
        try {
            code = serve_main(argc, argv);
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fprintf(stderr, "q4e serve: %s\n", e.what());
        }
        std::fflush(stdout);
        std::_Exit(code);   // the stdin reader thread may still wait
    }
    std::string model, prompts, dump;
    int greedy = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--prompts") prompts = next();
        else if (a == "--dump") dump = next();
        else if (a == "--greedy") greedy = std::stoi(next());
        else throw std::runtime_error("unknown option " + a);
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        if (const char* cv = std::getenv("Q4E_CTX")) MAXPOS = ctx_round(parse_ctx_long(cv, "Q4E_CTX"));
        // Q4E_MULTI plans its extra conversation slots before the Engine's K/V allocation (KV_SLOTS / Q4E_SLOT_CTX), so the
        // load itself sizes the K/V around them instead of allocating them afterwards with no memory check
        int multi_n = 0;
        if (const char* mv = std::getenv("Q4E_MULTI")) {
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(mv, &end, 10);
            if (errno == ERANGE || end == mv || *end != 0 || n < 2 || n > TMAX)
                throw std::runtime_error(std::string("q4e: Q4E_MULTI: an integer 2 .. ") + std::to_string(TMAX) + ", not " + mv);
            multi_n = (int) n;
            KV_SLOTS = std::min(multi_n, TMAX);
            KV_SLOT_CTXS = slot_ctx_env(16384);
        }
        int KM = 0;
        if (const char* mv = std::getenv("Q4E_MTP")) {
            char* end = nullptr;
            errno = 0;
            const long km = std::strtol(mv, &end, 10);
            if (errno == ERANGE || end == mv || *end != 0 || km < 0 || km > TS - 1)
                throw std::runtime_error(std::string("q4e: Q4E_MTP: an integer 0 .. ") + std::to_string(TS - 1) + ", not " + mv);
            KM = (int) km;
            if (KM > 0 && no_mtp_layer()) throw std::runtime_error("q4e: Q4E_MTP needs the MTP layer (Q4E_NO_MTP_LAYER is set)");
        }
        Engine en(model, "", "", KM > 0);
#ifdef Q4E_TITAN
        if (KM + 1 > titan_snap_t()) throw std::runtime_error("q4e titan: Q4E_MTP " + std::to_string(KM) + " needs Q4E_SNAP_T > " + std::to_string(KM));
#endif
        if (KM > 0) {
            en.load_drafter(default_draft_vocab());
        }
        if (en.use_graph) {
            en.capture();
            en.capture_win();
            if (KM > 0) en.capture_mtp();
            en.pf = pf::make_reader(en, KM > 0);
        }
        std::fprintf(stderr, "q4e: loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const auto P = read_prompts(prompts);
        if (multi_n) {
            // Q4E_MULTI=n: prompts 0 .. n - 1 decoded together, each with its own drafts (Q4E_LOOKUP: prompt lookup, Q4E_MTP: the MTP
            // layer's chain; its first draft from the fold) in one window; each answer must be the one of that prompt alone
            const int n = multi_n;
            if (n > (int) P.size() || en.pf || !en.use_graph)
                throw std::runtime_error("q4e: Q4E_MULTI needs n prompts, Q4E_PF=0 and graphs");
            if (KV_SLOTS < n)
                throw std::runtime_error("q4e: Q4E_MULTI: only " + std::to_string(KV_SLOTS) + " conversation slots fit in the cards' memory, not " +
                                         std::to_string(n) + " (lower Q4E_SLOT_CTX, Q4E_CTX or Q4E_KV_KEEP_MIB)");
            en.setup_slots(n, KV_SLOT_CTXS);
            en.capture_multi();
            const int K = env_int("Q4E_LOOKUP", 0, 0, TMAX - 1);
            const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.3f; }();
            struct Lane {
                std::vector<int> ctx, out, d;
                int cur = 0, d0 = -1, mrow = -1;
                float p0 = 0.f;
            };
            std::vector<Lane> ln((size_t) n);
            std::vector<int> nx(TMAX), mt(TMAX), md(TMAX);
            const int W = TMAX;
            for (int c = n - 1; c >= 0; --c) {   // each prompt through slot 0's windows (the MTP layer's pairs too), then moved to its slot
                en.reset();
                Lane& l = ln[(size_t) c];
                for (size_t i = 0; i < P[c].size(); i += W) {
                    const int T = (int) std::min<size_t>(W, P[c].size() - i);
                    en.window(P[c].data() + i, T, (int) i, nx.data(), nullptr);
                    l.cur = nx[T - 1];
                    if (KM > 0) {
                        for (int j = 0; j < T; ++j) mt[j] = i + 1 + j < P[c].size() ? P[c][i + 1 + j] : l.cur;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                        en.mtp_window(mt.data(), T, (int) i + 1, md.data());
                        if (i + T == P[c].size()) l.d0 = md[T - 1], l.p0 = en.mprob[T - 1];
                    }
                }
                if (c > 0) en.copy_slot(0, c, (int) P[c].size());
                l.ctx = P[c];
                l.ctx.push_back(l.cur);
                l.out.push_back(l.cur);
            }
            if (const char* mb = std::getenv("Q4E_MBENCH")) {
                // Q4E_MBENCH=5;3,2;2,2,1: ms a multi window of these layouts (rows a slot; slot s's rows the last tokens of prompt s, at its
                // end; Q4E_MTP > 0: with the fold), Q4E_BENCH_R (50) windows each after 5 (the slots' states drift: timing only)
                const int R = std::getenv("Q4E_BENCH_R") ? std::atoi(std::getenv("Q4E_BENCH_R")) : 50;
                const std::string spec = mb;
                for (size_t a = 0; a < spec.size();) {
                    size_t b = spec.find(';', a);
                    if (b == std::string::npos) b = spec.size();
                    std::vector<int> ml;
                    for (size_t c = a; c < b;) {
                        size_t d = spec.find(',', c);
                        if (d == std::string::npos || d > b) d = b;
                        ml.push_back(std::atoi(spec.substr(c, d - c).c_str()));
                        c = d + 1;
                    }
                    a = b + 1;
                    std::string name;
                    for (int r : ml) name += (name.empty() ? "" : ",") + std::to_string(r);
                    int rowsT = 0, srows = 0;
                    bool fit = !ml.empty() && (int) ml.size() <= n;
                    for (size_t s = 0; fit && s < ml.size(); ++s) {
                        if (ml[s] < 1 || (size_t) ml[s] > P[s].size()) fit = false;
                        else rowsT += ml[s], srows += ml[s] - 1;
                    }
                    if (!fit || rowsT > TS || srows > snap_rows_max()) {
                        std::fprintf(stderr,
                                     "q4e: mbench [%s] skipped: a layout needs 1 .. prompt rows a slot, at most %d rows and %d snapshots\n",
                                     name.c_str(), TS, snap_rows_max());
                        continue;
                    }
                    std::vector<int> tk, md2(TMAX), keep0(ml.size(), 0);
                    std::vector<size_t> h0;
                    for (size_t s = 0; s < ml.size(); ++s) {
                        h0.push_back(en.slot_hist((int) s).size());
                        for (int j = 0; j < ml[s]; ++j) tk.push_back(P[s][P[s].size() - (size_t) ml[s] + (size_t) j]);
                    }
                    double t = 0;
                    for (int r = 0; r < R + 5; ++r) {
                        const auto w0 = std::chrono::steady_clock::now();
                        en.window_lay(ml, tk.data(), nx.data(), true, KM > 0 ? md.data() : nullptr);
                        en.commit_lay(ml, keep0.data());
                        en.sync();
                        if (r >= 5) t += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
                        for (size_t s = 0; s < ml.size(); ++s) en.slot_hist((int) s).resize(h0[s]);
                    }
                    std::fprintf(stderr, "q4e: mbench [%s]%s: %.3f ms a window\n", name.c_str(), KM > 0 ? " fold" : "", t / R);
                }
                return 0;
            }
            std::vector<int> lay((size_t) n), toks(TMAX), keep((size_t) n), cl, ct, cp, cd(TMAX);
            int windows = 0, rows = 0, drafted = 0, accepted = 0, chains = 0;
            en.t_win = en.t_mtp = en.t_cap = 0, en.n_win = en.n_mtp = en.n_cap = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (;;) {
                bool any = false;
                for (Lane& l : ln) any |= (int) l.out.size() < greedy;
                if (!any) break;
                // each lane's drafts: lookups, else the MTP layer's chain from its fold draft (all lanes' chain steps in one MTP window)
                std::vector<int> chain((size_t) n, 0);
                for (int s = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    l.d.clear();
                    if ((int) l.out.size() >= greedy) continue;
                    if (K > 0) l.d = lookup(l.ctx, K);
                    if ((int) l.d.size() < 3 && KM > 0 && l.d0 >= 0 && l.p0 >= min_p) l.d.assign(1, l.d0), chain[(size_t) s] = l.mrow >= 0;
                }
                for (int j = 1; j < KM; ++j) {
                    cl.assign((size_t) n, 0), ct.clear(), cp.assign((size_t) n, 0);
                    int q = 0;
                    for (int s = 0; s < n; ++s) {
                        if (!chain[(size_t) s]) continue;
                        Lane& l = ln[(size_t) s];
                        cl[(size_t) s] = 1, ct.push_back(l.d.back()), cp[(size_t) s] = (int) en.slot_hist(s).size() + j;
                        en.copy_rows(&Card::m_h, q++, &Card::m_out, l.mrow, 1);
                    }
                    if (!q) break;
                    en.mtp_lay(cl, ct.data(), cp.data(), cd.data());
                    ++chains;
                    q = 0;
                    for (int s = 0; s < n; ++s) {
                        if (!chain[(size_t) s]) continue;
                        Lane& l = ln[(size_t) s];
                        l.mrow = q;
                        if (en.mprob[(size_t) q] < min_p) chain[(size_t) s] = 0;
                        else l.d.push_back(cd[(size_t) q]);
                        ++q;
                    }
                }
                // the window: at most TS rows and snap_rows_max() drafts/snapshots (Q4E_SNAP_T on Titan); drafts cut from the lane
                // with the most
                const int snap_max = snap_rows_max();
                for (;;) {
                    int T = 0, drafts = 0, most = -1;
                    for (int s = 0; s < n; ++s) {
                        const Lane& l = ln[(size_t) s];
                        if ((int) l.out.size() >= greedy) continue;
                        T += 1 + (int) l.d.size();
                        drafts += (int) l.d.size();
                        if (most < 0 || l.d.size() > ln[(size_t) most].d.size()) most = s;
                    }
                    if (T <= TS && drafts <= snap_max) break;
                    if (most < 0 || ln[(size_t) most].d.empty())
                        throw std::runtime_error("q4e: Q4E_MULTI: a window of " + std::to_string(T) + " rows needs " +
                                                 std::to_string(drafts) + " snapshots (TS " + std::to_string(TS) + ", snapshots " +
                                                 std::to_string(snap_max) + ")");
                    ln[(size_t) most].d.pop_back();
                }
                int T = 0;
                for (int s = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    lay[(size_t) s] = (int) l.out.size() >= greedy ? 0 : 1 + (int) l.d.size();
                    if (!lay[(size_t) s]) continue;
                    toks[(size_t) T++] = l.cur;
                    for (int t : l.d) toks[(size_t) T++] = t;
                }
                en.window_lay(lay, toks.data(), nx.data(), true, KM > 0 ? md.data() : nullptr);
                ++windows, rows += T;
                for (int s = 0, o = 0; s < n; ++s) {
                    Lane& l = ln[(size_t) s];
                    if (!lay[(size_t) s]) continue;
                    int a = 0;
                    while (a < (int) l.d.size() && nx[(size_t) (o + a)] == l.d[(size_t) a]) ++a;
                    keep[(size_t) s] = a;
                    drafted += (int) l.d.size(), accepted += a;
                    for (int j = 0; j < a; ++j) l.out.push_back(l.d[(size_t) j]), l.ctx.push_back(l.d[(size_t) j]);
                    l.cur = nx[(size_t) (o + a)];
                    l.out.push_back(l.cur), l.ctx.push_back(l.cur);
                    if (KM > 0) l.d0 = md[(size_t) (o + a)], l.p0 = en.mprob[(size_t) (o + a)], l.mrow = o + a;
                    o += lay[(size_t) s];
                }
                en.commit_lay(lay, keep.data());
            }
            en.sync();
            const double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (int c = 0; c < n; ++c) {
                Lane& l = ln[(size_t) c];
                l.out.resize((size_t) greedy);
                FILE* f = std::fopen((dump + "." + std::to_string(c) + ".tok").c_str(), "w");
                for (int t : l.out) std::fprintf(f, "%d\n", t);
                std::fclose(f);
            }
            // without the captures of the layouts' graphs (made at a layout's first use)
            const double tn = ts - en.t_cap, wn = en.t_win - en.t_cap;
            std::fprintf(stderr, "q4e: %d conversations together: %d tokens each in %.2f s (%.1f tok/s each, %.1f together); %d windows of %.2f rows "
                                 "(%.2f ms), drafts %d of %d, %d chain steps (%.2f ms); %d layouts captured (%.1f ms each), not counted\n",
                         n, greedy, tn, greedy / tn, n * greedy / tn, windows, (double) rows / std::max(windows, 1),
                         windows ? 1e3 * wn / windows : 0.0, accepted, drafted, chains, en.n_mtp ? 1e3 * en.t_mtp / en.n_mtp : 0.0, en.n_cap,
                         en.n_cap ? 1e3 * en.t_cap / en.n_cap : 0.0);
            return 0;
        }
        if (const char* bv = std::getenv("Q4E_BENCH")) {   // Q4E_BENCH=1,2,4: ms a window of T tokens (draft windows, after the first prompt)
            en.reset();
            std::vector<int> nx(TMAX);
            // Q4E_BENCH_PF=1: the prompt but its last token in chunks first, as the server reads it (6 Dec: windows of 16 took ~9 min
            // for 137k)
            size_t i0 = 0;
            if (std::getenv("Q4E_BENCH_PF") && en.pf && P[0].size() > 1) {
                en.pf->read(P[0].data(), (int) P[0].size() - 1, 0);
                i0 = P[0].size() - 1;
            }
            for (size_t i = i0; i < P[0].size(); i += TMAX) {
                const int T = (int) std::min<size_t>(TMAX, P[0].size() - i);
                en.window(P[0].data() + i, T, (int) i, nx.data(), nullptr);
            }
            const int pos = std::getenv("Q4E_BENCH_POS") ? std::atoi(std::getenv("Q4E_BENCH_POS")) : (int) P[0].size();   // the windows' place
            std::string list = bv;
            for (size_t a = 0; a < list.size();) {
                size_t b = list.find(',', a);
                if (b == std::string::npos) b = list.size();
                const int T = std::atoi(list.substr(a, b - a).c_str());
                a = b + 1;
                if (T < 1 || T > TMAX) continue;
                if (T > 1 && T - 1 > snap_rows_max()) {
                    std::fprintf(stderr, "q4e: bench T %d skipped: %d snapshots exceed the %d allowed (Q4E_SNAP_T)\n", T, T - 1,
                                 snap_rows_max());
                    continue;
                }
                std::vector<int> toks(P[0].end() - std::min<size_t>(T, P[0].size()), P[0].end());
                toks.resize(T, toks.empty() ? 0 : toks.back());
                const int R = std::getenv("Q4E_BENCH_R") ? std::atoi(std::getenv("Q4E_BENCH_R")) : 100;
                for (int r = 0; r < R + 5; ++r) {
                    if (r == 5) {   // the warm-up's (and before the first T the prompt's) windows out of the profile too
                        en.t_win = 0, en.n_win = 0;
                        if (g_prof.on) g_prof.sum.clear(), g_prof.tokens = 0;
                    }
                    en.window(toks.data(), T, pos, nx.data(), nullptr, T > 1);
                    en.commit(0, T, pos);
                    en.sync();
                }
                std::fprintf(stderr, "q4e: bench T %d: %.3f ms a window, %.3f ms a token\n", T, 1e3 * en.t_win / en.n_win, 1e3 * en.t_win / en.n_win / T);
                if (g_prof.on) {   // Q4E_PROF=1: where a window of T goes (no graphs: the parts in turn; "tokens" are windows here)
                    prof_print();
                    g_prof.sum.clear(), g_prof.tokens = 0;
                }
                if (en.k[0].xt && T <= 3) {   // the last 8000 exchanges: each card's wait for the other's first word (cycles -> us at the SM clock)
                    std::vector<long long> a((size_t) 8192 * 3), b(a.size());
                    CK(cudaSetDevice(en.k[0].dev));
                    CK(cudaMemcpy(a.data(), en.k[0].xt, a.size() * 8, cudaMemcpyDeviceToHost));
                    CK(cudaSetDevice(en.k[1].dev));
                    CK(cudaMemcpy(b.data(), en.k[1].xt, b.size() * 8, cudaMemcpyDeviceToHost));
                    int clk = 0;
                    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, en.k[0].dev));   // kHz
                    const double us = 1e3 / clk;
                    double put = 0, w0 = 0, w1 = 0, wmin = 0, wdiff = 0, tot = 0;
                    int cnt = 0;
                    for (int x = 0; x < 8192; ++x) {
                        if (!a[x * 3 + 2] || !b[x * 3 + 2]) continue;
                        put += (a[x * 3] + b[x * 3]) * 0.5 * us;
                        w0 += a[x * 3 + 1] * us, w1 += b[x * 3 + 1] * us;
                        wmin += std::min(a[x * 3 + 1], b[x * 3 + 1]) * us;
                        wdiff += std::abs(a[x * 3 + 1] - b[x * 3 + 1]) * us;
                        tot += (a[x * 3 + 2] + b[x * 3 + 2]) * 0.5 * us;
                        ++cnt;
                    }
                    if (cnt)
                        std::fprintf(stderr, "q4e: exchanges (%d, at %d MHz): put %.2f us, wait card 0 %.2f / card 1 %.2f us, the lesser wait %.2f "
                                             "(transport), the difference %.2f (skew), kernel %.2f us\n", cnt, clk / 1000, put / cnt, w0 / cnt, w1 / cnt,
                                     wmin / cnt, wdiff / cnt, tot / cnt);
                    for (auto& kc : en.k) {
                        CK(cudaSetDevice(kc.dev));
                        CK(cudaMemset(kc.xt, 0, (size_t) 8192 * 3 * 8));
                    }
                }
            }
            return 0;
        }
        FILE* fsel = std::getenv("Q4E_SELDUMP") ? std::fopen(std::getenv("Q4E_SELDUMP"), "wb") : nullptr;
        auto seldump = [&](int T) {
            if (!fsel) return;
            en.sync();
            std::vector<int> v((size_t) NL * TMAX * TOPK);
            CK(cudaSetDevice(0));
            CK(cudaMemcpy(v.data(), en.k[0].w_seldump, v.size() * sizeof(int), cudaMemcpyDeviceToHost));
            std::fwrite(&T, 4, 1, fsel);
            for (int l = 0; l < NL; ++l) std::fwrite(v.data() + (size_t) l * TMAX * TOPK, 4, (size_t) T * TOPK, fsel);
            std::fflush(fsel);
        };
        for (size_t n = 0; n < P.size(); ++n) {
            en.reset();
            std::vector<float> lg;
            auto t1 = std::chrono::steady_clock::now();
            int nxt = 0;
            const char* wv = std::getenv("Q4E_WIN");
            const int W = wv ? std::atoi(wv) : TMAX;
            std::vector<int> drafts;   // the MTP layer's drafts for the first window after the prompt
            float dprob = 1.f;         // drafts[0]'s probability
            // Q4E_TREESTAT=1 (8 Dec, a measurement for tree drafts; nothing else changes): each MTP draft's runner-up in the draft
            // vocabulary and, where the model's token at its depth is known, whether the draft or else the runner-up was it.
            // [g][j]: g 1 for a draft the gate (Q4E_DRAFT_MIN_P) left out, j its depth
            const bool tstat = std::getenv("Q4E_TREESTAT") != nullptr;
            int alt0 = -1, ts_mis = 0;
            long ts_n[2][TMAX] = {}, ts_t1[2][TMAX] = {}, ts_t2[2][TMAX] = {};
            auto top2 = [&](int row, int best) {   // the runner-up of the drafter's logits row over both cards' halves
                float b0 = -INFINITY, b1 = -INFINITY;
                int i0 = -1, i1 = -1;
                std::vector<float> v;
                for (auto& kc : en.k) {
                    CK(cudaSetDevice(kc.dev));
                    CK(cudaDeviceSynchronize());
                    v.resize(kc.nd);
                    CK(cudaMemcpy(v.data(), kc.m_logits + (size_t) row * kc.nd, (size_t) kc.nd * 4, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < kc.nd; ++j) {
                        if (v[j] > b0) b1 = b0, i1 = i0, b0 = v[j], i0 = kc.dids[j];
                        else if (v[j] > b1) b1 = v[j], i1 = kc.dids[j];
                    }
                }
                ts_mis += i0 != best;
                return i1;
            };
            auto tsee = [&](int g, int j, int c1, int c2, int truth) {
                ++ts_n[g][j];
                if (c1 == truth) ++ts_t1[g][j];
                else if (c2 == truth) ++ts_t2[g][j];
            };
            const float min_p = [] { const char* e = std::getenv("Q4E_DRAFT_MIN_P"); return e ? (float) std::atof(e) : 0.3f; }();
            const bool chunked = W > 0 && en.pf && (int) P[n].size() - 1 >= en.pf_min;
            if (W > 0 && (en.use_graph || g_prof.on)) {
                std::vector<int> nx(TMAX), mt(TMAX), md(TMAX);
                if (chunked) en.pf->read(P[n].data(), (int) P[n].size() - 1, 0);   // all but the last token in chunks
                for (size_t i = chunked ? P[n].size() - 1 : 0; i < P[n].size(); i += W) {
                    const int T = (int) std::min<size_t>(W, P[n].size() - i);
                    en.window(P[n].data() + i, T, (int) i, nx.data(), i + T == P[n].size() ? &lg : nullptr);
                    nxt = nx[T - 1];
                    if (KM > 0) {   // pairs (token at p0 + 1 + j, h of p0 + j), the next token last
                        for (int j = 0; j < T; ++j) mt[j] = i + 1 + j < P[n].size() ? P[n][i + 1 + j] : nxt;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, T);
                        en.mtp_window(mt.data(), T, (int) i + 1, md.data());
                        if (i + T == P[n].size()) drafts.assign(1, md[T - 1]), dprob = en.mprob[T - 1];
                        if (tstat && i + T == P[n].size()) alt0 = top2(T - 1, md[T - 1]);
                    }
                }
            } else {
                for (size_t i = 0; i < P[n].size(); ++i) nxt = en.step(P[n][i], (int) i, i + 1 == P[n].size() ? &lg : nullptr);
            }
            const double tp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            {
                FILE* f = std::fopen((dump + "." + std::to_string(n)).c_str(), "wb");
                std::fwrite(lg.data(), 4, lg.size(), f);
                std::fclose(f);
            }
            std::vector<int> out;
            int pos = (int) P[n].size();
            auto t2 = std::chrono::steady_clock::now();
            const int K = env_int("Q4E_LOOKUP", 0, 0, TMAX - 1);
            int windows = 0, drafted = 0, accepted = 0;
            if (K > 0 || KM > 0) {   // drafts (prompt lookup, the MTP layer), checked in one window; the answer is the same as without them
                std::vector<int> ctx = P[n];
                ctx.push_back(nxt);
                out.push_back(nxt);
                std::vector<int> toks(TMAX), nx(TMAX), mt(TMAX), md(TMAX);
                int mrow = (int) (P[n].size() - 1) % std::max(W, 1);   // the last catch-up's row of m_out (the MTP residual of nxt's position)
                {
                    const int last = (int) P[n].size() % std::max(W, 1);
                    mrow = chunked ? 0 : (last ? last : std::max(W, 1)) - 1;
                }
                double ph[4] = {0, 0, 0, 0};   // the chain, the main window, the commit, the catch-up (host seconds, synced)
                auto now = [] { return std::chrono::steady_clock::now(); };
                auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
                while ((int) out.size() < greedy) {
                    auto q0 = now();
                    std::vector<int> d = K > 0 ? lookup(ctx, K) : std::vector<int>{};
                    std::vector<int> alts;   // (Q4E_TREESTAT) d's runner-ups
                    int gdepth = -1, gdr = -1, galt = -1;   // (Q4E_TREESTAT) the chain's draft the gate left out: its depth, it, its runner-up
                    const int c01 = drafts.empty() ? -1 : drafts[0], c02 = alt0;
                    if ((int) d.size() < 3 && KM > 0 && !drafts.empty() && dprob >= min_p) {
                        // the MTP layer's chain: drafts[0] came from the last catch-up; each next one from the layer's own residual,
                        // until a draft's probability is below Q4E_DRAFT_MIN_P (default 0.3: 16 Dec IQ3_XXS sweep, 0.3-0.325 best; 0.6 used 43-59 rounds)
                        d.assign(1, drafts[0]);
                        alts.assign(1, alt0);
                        for (int j = 1; j < KM; ++j) {
                            en.copy_rows(&Card::m_h, 0, &Card::m_out, mrow, 1);
                            en.mtp_window(&d.back(), 1, pos + j, md.data());
                            mrow = 0;
                            const int al = tstat ? top2(0, md[0]) : -1;
                            if (en.mprob[0] < min_p) {
                                gdepth = j, gdr = md[0], galt = al;
                                break;
                            }
                            d.push_back(md[0]);
                            alts.push_back(al);
                        }
                    }
                    toks[0] = nxt;
                    for (size_t j = 0; j < d.size(); ++j) toks[1 + j] = d[j];
                    const int T = 1 + (int) d.size();
                    auto q1 = now();
                    const bool fold = KM > 0 && en.fold_ok && T <= mtp_graph_max();   // the MTP layer right after the window (no catch-up after)
                    en.window(toks.data(), T, pos, nx.data(), nullptr, T > 1, fold ? md.data() : nullptr);
                    seldump(T);
                    auto q2 = now();
                    int a = 0;
                    while (a < (int) d.size() && nx[a] == d[a]) ++a;
                    if (tstat && c01 >= 0) {   // depth 0's token is always known (row 0); a deeper one where every draft before it held
                        tsee(d.empty() ? 1 : 0, 0, c01, c02, nx[0]);
                        for (int j = 1; j < (int) d.size() && j <= a; ++j) tsee(0, j, d[j], alts[j], nx[j]);
                        if (gdepth > 0 && a == gdepth) tsee(1, gdepth, gdr, galt, nx[gdepth]);
                    }
                    en.commit(a, T, pos + a + 1);
                    en.sync();
                    auto q3 = now();
                    ph[0] += sec(q0, q1), ph[1] += sec(q1, q2), ph[2] += sec(q2, q3);
                    ++windows;
                    drafted += (int) d.size();
                    accepted += a;
                    for (int j = 0; j < a; ++j) out.push_back(d[j]), ctx.push_back(d[j]);
                    nxt = nx[a];
                    if (fold) {   // row a's draft and the MTP residual of row a, made in the window's fold
                        drafts.assign(1, md[a]);
                        dprob = en.mprob[a];
                        mrow = a;
                        if (tstat) alt0 = top2(a, md[a]);
                    } else if (KM > 0) {   // the MTP layer catches up: (token at pos + 1 + j, h of pos + j), the new token last; its last draft is next
                        for (int j = 0; j < a; ++j) mt[j] = d[j];
                        mt[a] = nxt;
                        en.copy_rows(&Card::m_h, 0, &Card::w_res, 0, a + 1);
                        en.mtp_window(mt.data(), a + 1, pos + 1, md.data());
                        drafts.assign(1, md[a]);
                        dprob = en.mprob[a];
                        mrow = a;
                        if (tstat) alt0 = top2(a, md[a]);
                    }
                    ph[3] += sec(q3, now());
                    out.push_back(nxt);
                    ctx.push_back(nxt);
                    pos += a + 1;
                }
                out.resize(greedy);
                std::fprintf(stderr, "q4e: rounds %d: chain %.1f ms, windows %.1f ms, commits %.1f ms, catch-ups %.1f ms (a round)\n", windows,
                             1e3 * ph[0] / windows, 1e3 * ph[1] / windows, 1e3 * ph[2] / windows, 1e3 * ph[3] / windows);
                if (tstat) {
                    std::fprintf(stderr, "q4e: treestat: rounds %d, drafted %d, accepted %d, top 1 not the engine's draft %d\n", windows, drafted,
                                 accepted, ts_mis);
                    for (int g = 0; g < 2; ++g)
                        for (int j = 0; j < TMAX; ++j)
                            if (ts_n[g][j])
                                std::fprintf(stderr, "q4e: treestat %s depth %d: %ld known, draft right %ld, runner-up right %ld\n",
                                             g ? "gated" : "used ", j, ts_n[g][j], ts_t1[g][j], ts_t2[g][j]);
                }
            } else {
                for (int s = 0; s < greedy; ++s) {
                    out.push_back(nxt);
                    if (W > 0 && (en.use_graph || g_prof.on)) {   // a window of one token: the same sums as in any window
                        int nx;
                        en.window(&nxt, 1, pos++, &nx, nullptr);
                        seldump(1);
                        nxt = nx;
                    } else {
                        nxt = en.step(nxt, pos++, nullptr);
                    }
                }
            }
            const double tg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
            if (K > 0 || KM > 0)
                std::fprintf(stderr, "q4e: drafts: %d windows, %d drafted, %d accepted (%.2f tokens a window); windows %.2f ms, MTP windows %.2f ms\n",
                             windows, drafted, accepted, windows ? (double) (accepted + windows) / windows : 0.0, en.n_win ? 1e3 * en.t_win / en.n_win : 0.0,
                             en.n_mtp ? 1e3 * en.t_mtp / en.n_mtp : 0.0);
            en.t_win = en.t_mtp = 0;
            en.n_win = en.n_mtp = 0;
            if (greedy) {
                FILE* f = std::fopen((dump + "." + std::to_string(n) + ".tok").c_str(), "w");
                for (int t : out) std::fprintf(f, "%d\n", t);
                std::fclose(f);
            }
            std::fprintf(stderr, "q4e: prompt %zu: %zu tokens in %.2f s, %d greedy in %.2f s (%.1f tok/s)\n", n, P[n].size(), tp, greedy, tg,
                         greedy ? greedy / tg : 0.0);
            prof_print();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "q4e: %s\n", e.what());
        return 1;
    }
    return 0;
}
