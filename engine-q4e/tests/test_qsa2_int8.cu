// test_qsa2_int8.cu: k_pf_qsa2<true> (Q4E_PF_QSA2=1 with Q4E_KV_INT8=1) against k_pf_qsa<false> and
// k_pf_qsap<false> on int8 K/V rows (272 bytes: 256 int8 + 8 f16 scales); every part must be the same bits.
//
// Plain nvcc executable (no pytest); the device checks use the current CUDA device (GPU 0). Build from the repo root with
// CUDA 12.x and g++-13:
//
//   "$CUDA/bin/nvcc" -O2 -std=c++17 -arch=sm_61 -ccbin "$CXX" -DQ4E_TITAN \
//       -U_GNU_SOURCE -D_DEFAULT_SOURCE -D_POSIX_C_SOURCE=200809L -diag-suppress 177 \
//       engine-q4e/tests/test_qsa2_int8.cu -o /tmp/test_qsa2_int8
//   /tmp/test_qsa2_int8
// P100 (sm_60): the same line with -arch=sm_60 and without -DQ4E_TITAN (QSA_SEG 65536 / 1024-thread k_seg_list).
//
// Covers: one tier (the card's rows), G 1-4, with G 2 timed; two tiers through KvTier (half the blocks in random card
// slots, the rest host rows); whole staged segments and gathered segments (smap from k_pf_cover / k_seg_list /
// k_seg_gather); and pf_qsa's env dispatch (Q4E_PF_QSA2=1, Q4E_KV_INT8=1) against k_pf_qsa2<true>. The test sets both
// env switches itself and calls kv_int8_set_device() (c_kv8=1), so it is not affected by the caller's environment.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "../src/q4e_pf.cuh"

using namespace q4e;
using pf::QSA_SEG;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));     \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void make_lists(int T, int r0, std::mt19937& rng, std::vector<int>& pl, std::vector<int>& pln) {
    pl.assign((size_t) T * QSA_PL, 0);
    pln.assign(T, 0);
    std::set<int> sel;
    const int nv0 = (r0 + 1) / 4;
    for (int i = 0; i < 8; ++i) sel.insert(i);
    while ((int) sel.size() < 8 + 16 * 16) {   // 16 runs of 16 blocks
        const int b0 = 8 + (int) (rng() % (unsigned) (nv0 - 24));
        for (int i = 0; i < 16 && (int) sel.size() < 8 + 16 * 16; ++i) sel.insert(b0 + i);
    }
    for (int i = 1; i <= 32; ++i) sel.insert(nv0 - i);   // the newest
    while ((int) sel.size() < QSA_TOP) sel.insert((int) (rng() % (unsigned) nv0));
    for (int t = 0; t < T; ++t) {
        const int r = r0 + t, nv = (r + 1) / 4;
        if (t > 0) {
            if (!sel.count(nv - 1)) {   // the newest complete block in, one older one out
                sel.insert(nv - 1);
                for (;;) {
                    auto it = sel.begin();
                    std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                    if (*it != nv - 1) {
                        sel.erase(it);
                        break;
                    }
                }
            }
            for (int c = rng() % 6; c > 0; --c) {   // a few others swapped
                const int nb = (int) (rng() % (unsigned) nv);
                if (sel.count(nb)) continue;
                auto it = sel.begin();
                std::advance(it, 8 + rng() % (unsigned) (sel.size() - 9));
                sel.erase(it);
                sel.insert(nb);
            }
        }
        if ((int) sel.size() != QSA_TOP || *sel.rbegin() >= nv) {
            std::fprintf(stderr, "make_lists failed\n");
            std::exit(1);
        }
        int* o = pl.data() + (size_t) t * QSA_PL;
        int c = 0;
        for (int x : sel)
            for (int m = 0; m < 4; ++m) o[c++] = 4 * x + m;
        const int ntail = (r + 1) & 3;
        for (int m = 0; m < ntail; ++m) o[c++] = r - ntail + 1 + m;
        pln[t] = c;
    }
}

struct Data {
    int T = 0, NPOS = 0;
    __half *K = nullptr, *V = nullptr;
    float* q = nullptr;
    int *pl = nullptr, *pln = nullptr;
};

static void fill_i8(std::vector<uint8_t>& h, int NPOS, std::mt19937& rng, bool key) {
    h.assign((size_t) NPOS * 272, 0);
    for (int p = 0; p < NPOS; ++p) {
        uint8_t* row = h.data() + (size_t) p * 272;
        const float f = (key && rng() % 10 == 0) ? 2.5f : 1.f;   // some keys stand out
        for (int b = 0; b < 8; ++b) {
            const float sc = f * (0.01f + 0.004f * (float) (rng() % 17));
            __half hs = __float2half_rn(sc);
            std::memcpy(row + 256 + 2 * b, &hs, 2);
            for (int i = 0; i < 32; ++i) row[32 * b + i] = (uint8_t) (int8_t) ((int) (rng() % 201) - 100);
        }
    }
}

static Data make_data(int T, int r0, std::mt19937& rng) {
    Data d;
    d.T = T;
    d.NPOS = r0 + T + 4;
    std::vector<uint8_t> hk, hv;
    fill_i8(hk, d.NPOS, rng, true);
    fill_i8(hv, d.NPOS, rng, false);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq((size_t) T * 4608);
    for (auto& x : hq) x = 0.5f * nd(rng);
    std::vector<int> hpl, hpln;
    make_lists(T, r0, rng, hpl, hpln);
    CK(cudaMalloc((void**) &d.K, hk.size()));
    CK(cudaMalloc((void**) &d.V, hv.size()));
    CK(cudaMalloc(&d.q, hq.size() * 4));
    CK(cudaMalloc(&d.pl, hpl.size() * 4));
    CK(cudaMalloc(&d.pln, T * 4));
    CK(cudaMemcpy(d.K, hk.data(), hk.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.V, hv.data(), hv.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pl, hpl.data(), hpl.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.pln, hpln.data(), T * 4, cudaMemcpyHostToDevice));
    return d;
}

static void free_data(Data& d) {
    CK(cudaFree(d.K));
    CK(cudaFree(d.V));
    CK(cudaFree(d.q));
    CK(cudaFree(d.pl));
    CK(cudaFree(d.pln));
}

enum Kern { QSA, QSAP, QSA2 };

// one launch of kernel k (the engine's grid and block; int8 rows: VH=false / KV8=true)
template <class... A>
static void launch(Kern k, dim3 grid, cudaStream_t st, A... a) {
    if (k == QSA) pf::k_pf_qsa<false><<<grid, 256, 0, st>>>(a...);
    else if (k == QSAP) pf::k_pf_qsap<false><<<grid, 256, 0, st>>>(a...);
    else pf::k_pf_qsa2<true><<<grid, 64, 0, st>>>(a...);
    CK(cudaGetLastError());
}

static size_t ndiff(const std::vector<float>& x, const std::vector<float>& y, const char* what) {
    size_t c = 0, first = (size_t) -1;
    for (size_t i = 0; i < x.size(); ++i)
        if (std::memcmp(&x[i], &y[i], 4)) {
            if (first == (size_t) -1) first = i;
            ++c;
        }
    if (c) {
        const size_t blk = first / (8 * 258), e = first % (8 * 258);
        std::printf("    %s: first difference at part block %zu head %zu entry %zu: %.9g against %.9g\n", what, blk, e / 258, e % 258,
                    x[first], y[first]);
    }
    return c;
}

int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 1024, R = argc > 2 ? std::atoi(argv[2]) : 20, R0 = 36000;
    // this test is the int8 QSA2 test and drives pf_qsa's dispatch too; set the env before any static cache reads it
    setenv("Q4E_KV_INT8", "1", 1);
    setenv("Q4E_PF_QSA2", "1", 1);
    CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    CK(kv_int8_set_device());
    CK(cudaDeviceSynchronize());
    std::printf("%s (sm_%d%d, %d SMs), INT8 K/V, T = %d tokens at positions %d.., QSA_SEG %d\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, T, R0, QSA_SEG);
    {
        cudaFuncAttributes fa;
        int nb = 0;
        CK(cudaFuncGetAttributes(&fa, pf::k_pf_qsa2<true>));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pf::k_pf_qsa2<true>, 64, 0));
        std::printf("k_pf_qsa2<true>: %d registers, %zu bytes shared, %zu local, %d blocks an SM\n", fa.numRegs, fa.sharedSizeBytes,
                    fa.localSizeBytes, nb);
        CK(cudaFuncGetAttributes(&fa, pf::k_pf_qsap<false>));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, pf::k_pf_qsap<false>, 256, 0));
        std::printf("k_pf_qsap<false>: %d registers, %zu bytes shared, %zu local, %d blocks an SM\n", fa.numRegs, fa.sharedSizeBytes,
                    fa.localSizeBytes, nb);
    }
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(7);
    const float scale = 1.f / 16.f;
    const int GMAX = 4;
    float* part;
    CK(cudaMalloc(&part, (size_t) T * GMAX * 8 * 258 * 4));
    cudaEvent_t ea, eb;
    CK(cudaEventCreate(&ea));
    CK(cudaEventCreate(&eb));
    auto get = [&](int G, int Tn, auto run) {
        CK(cudaMemsetAsync(part, 0x7f, (size_t) Tn * G * 8 * 258 * 4, st));
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> h((size_t) Tn * G * 8 * 258);
        CK(cudaMemcpy(h.data(), part, h.size() * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    auto timeit = [&](int Tn, auto run) {
        run();
        CK(cudaStreamSynchronize(st));
        std::vector<float> ts;
        for (int r = 0; r < R; ++r) {
            CK(cudaEventRecord(ea, st));
            run();
            CK(cudaEventRecord(eb, st));
            CK(cudaEventSynchronize(eb));
            float ms;
            CK(cudaEventElapsedTime(&ms, ea, eb));
            ts.push_back(1e3f * ms / Tn);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    size_t bad = 0;
    auto report = [&](const char* tag, const std::vector<float>* h, const float* tt, bool timed) {
        const size_t qa = ndiff(h[QSA2], h[QSA], "k_pf_qsa2<true> against k_pf_qsa<false>");
        const size_t qp = ndiff(h[QSA2], h[QSAP], "k_pf_qsa2<true> against k_pf_qsap<false>");
        const size_t pa = ndiff(h[QSAP], h[QSA], "k_pf_qsap<false> against k_pf_qsa<false>");
        bad += pa + qa + qp;
        if (timed)
            std::printf("  %s  qsa<false> %7.2f us/tok  qsap<false> %7.2f us/tok  qsa2<true> %7.2f us/tok (%5.1f %% of qsap)  diffs %zu/%zu/%zu\n",
                        tag, tt[QSA], tt[QSAP], tt[QSA2], 100.f * tt[QSA2] / tt[QSAP], pa, qp, qa);
        else
            std::printf("  %s  diffs qsap-qsa %zu, qsa2-qsap %zu, qsa2-qsa %zu\n", tag, pa, qp, qa);
    };

    Data d = make_data(T, R0, rng);
    std::printf("1. one tier (int8 rows), depth %d\n", R0);
    for (int G : {2, 1, 3, 4}) {
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
            h[k] = get(G, T, run);
            if (G == 2) tt[k] = timeit(T, run);
        }
        char tag[32];
        std::snprintf(tag, sizeof tag, "G %d", G);
        report(tag, h, tt, G == 2);
    }

    std::printf("1b. pf_qsa dispatch (Q4E_PF_QSA2=1, Q4E_KV_INT8=1)\n");
    {
        const int G = 2;
        if (!pf::qsa2_on() || !kv_int8()) {
            std::printf("  FAIL: qsa2_on()=%d kv_int8()=%d\n", (int) pf::qsa2_on(), (int) kv_int8());
            ++bad;
        }
        auto run_d = [&] { pf::pf_qsa(dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
        const std::vector<float> hd = get(G, T, run_d);
        auto run_2 = [&] { launch(QSA2, dim3(G, T), st, d.q, d.K, d.V, d.pl, d.pln, QSA_PL, scale, part); };
        const std::vector<float> h2 = get(G, T, run_2);
        const size_t dd = ndiff(hd, h2, "pf_qsa dispatch against k_pf_qsa2<true>");
        bad += dd;
        std::printf("  G 2  dispatch against k_pf_qsa2<true>: %zu differing floats\n", dd);
    }

    std::printf("2. two tiers through kt (int8; half the blocks in random card slots)\n");
    {
        const int nb = d.NPOS / 4, cb = nb / 2;
        std::vector<int> perm(nb), bt(nb, -1);
        for (int i = 0; i < nb; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        __half *Kc, *Vc;
        int* dbt;
        CK(cudaMalloc((void**) &Kc, (size_t) cb * 4 * 272));
        CK(cudaMalloc((void**) &Vc, (size_t) cb * 4 * 272));
        CK(cudaMalloc(&dbt, nb * 4));
        for (int sl = 0; sl < cb; ++sl) {
            const int b = perm[sl];
            bt[b] = sl;
            CK(cudaMemcpy((uint8_t*) Kc + (size_t) sl * 4 * 272, (const uint8_t*) d.K + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy((uint8_t*) Vc + (size_t) sl * 4 * 272, (const uint8_t*) d.V + (size_t) b * 4 * 272, 4 * 272, cudaMemcpyDeviceToDevice));
        }
        CK(cudaMemcpy(dbt, bt.data(), nb * 4, cudaMemcpyHostToDevice));
        KvTier kt;
        kt.Kh = d.K, kt.Vh = d.V, kt.bt = dbt, kt.cb = cb;
        const int G = 2;
        std::vector<float> h[3];
        float tt[3] = {0.f, 0.f, 0.f};
        for (Kern k : {QSA, QSAP, QSA2}) {
            auto run = [&] { launch(k, dim3(G, T), st, d.q, Kc, Vc, d.pl, d.pln, QSA_PL, scale, part, kt); };
            h[k] = get(G, T, run);
            tt[k] = timeit(T, run);
        }
        report("G 2", h, tt, true);
        CK(cudaFree(Kc));
        CK(cudaFree(Vc));
        CK(cudaFree(dbt));
    }
    free_data(d);

    std::printf("3. staged segments, depth %d (whole and gathered smap)\n", QSA_SEG + 4500);
    {
        const int T3 = std::min(T, 256), R3 = QSA_SEG + 4500;
        Data e = make_data(T3, R3, rng);
        const int nseg = (e.NPOS + QSA_SEG - 1) / QSA_SEG, G = 2;
        __half *Ks, *Vs;
        CK(cudaMalloc((void**) &Ks, (size_t) QSA_SEG * 272));
        CK(cudaMalloc((void**) &Vs, (size_t) QSA_SEG * 272));
        unsigned* need;
        int *map, *list, *cnt;
        CK(cudaMalloc(&need, (size_t) nseg * (QSA_SEG / 128) * 4));
        CK(cudaMalloc(&map, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&list, (QSA_SEG / 4) * 4));
        CK(cudaMalloc(&cnt, 4));
        CK(cudaMemset(need, 0, (size_t) nseg * (QSA_SEG / 128) * 4));
        pf::k_pf_cover<<<T3, 256>>>(e.pl, e.pln, QSA_PL, need);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        std::vector<float> one;
        {
            auto run = [&] { launch(QSA, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part); };
            one = get(G, T3, run);
        }
        for (int ga = 0; ga < 2; ++ga) {
            std::vector<float> h[3];
            for (Kern k : {QSA, QSAP, QSA2}) {
                auto run = [&] {
                    for (int s = 0; s < nseg; ++s) {
                        const int r0 = s * QSA_SEG, r1 = std::min(e.NPOS, (s + 1) * QSA_SEG);
                        if (ga) {
                            pf::k_seg_list<<<1, QSA_SEG / 64, 0, st>>>(need, s, map, list, cnt);
                            pf::k_seg_gather<<<64, 256, 0, st>>>(e.K, e.V, list, cnt, Ks, Vs);
                        } else {
                            CK(cudaMemcpyAsync(Ks, (const uint8_t*) e.K + (size_t) r0 * 272, (size_t) (r1 - r0) * 272,
                                               cudaMemcpyDeviceToDevice, st));
                            CK(cudaMemcpyAsync(Vs, (const uint8_t*) e.V + (size_t) r0 * 272, (size_t) (r1 - r0) * 272,
                                               cudaMemcpyDeviceToDevice, st));
                        }
                        launch(k, dim3(G, T3), st, e.q, e.K, e.V, e.pl, e.pln, QSA_PL, scale, part, KvTier{}, s, s + 1, Ks, Vs,
                               ga ? map : nullptr);
                    }
                };
                h[k] = get(G, T3, run);
            }
            const size_t n1 = ndiff(h[QSA], one, ga ? "k_pf_qsa<false> gathered against one launch" : "k_pf_qsa<false> staged against one launch");
            bad += n1;
            std::printf("  (%s: k_pf_qsa<false> against one launch over the card's rows: %zu differing floats)\n",
                        ga ? "gathered" : "whole segments", n1);
            report(ga ? "gathered (smap), G 2" : "whole segments, G 2", h, nullptr, false);
        }
        CK(cudaFree(Ks));
        CK(cudaFree(Vs));
        CK(cudaFree(need));
        CK(cudaFree(map));
        CK(cudaFree(list));
        CK(cudaFree(cnt));
        free_data(e);
    }
    std::printf(bad ? "FAILED: %zu differing floats\n" : "all parts the same bits\n", bad);
    return bad ? 1 : 0;
}
