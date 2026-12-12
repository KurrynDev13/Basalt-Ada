// tests/models/qwen4exp/kernels/qsa_wide_parity.cpp - the decode indexer at a 256-wide indexer head (Qwen4-MoE): a decode
// window's scores (qsa_block_scores without a block count) bitwise against the per-block reference kernel (with the
// window's block count) and within double-precision error of a CPU reference; the decode top-k on a context past the
// register kernel's reach (qsa_block_topk without a block count) identical to the reference top-k and to a CPU selection,
// on continuous, tied and equal scores, and the split top-k (qsa_block_topk_split, which the dispatch takes where the
// cluster launch is unavailable) called directly against the same references. A query's scores and selection do not
// depend on its window: every row is also run alone, and the window in reverse order. The reference outputs' bits
// against frozen hashes (the inputs come from mt19937's raw output alone, so they are the same on every platform). A
// split top-k buffer's first call is also made inside a stream capture. Then a microbench line per kernel, against the
// kernel it replaces, with the keys warm in L2 and flushed from it.
//   qsa_wide_parity [iters]
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    ck(cudaDeviceSynchronize(), "sync");   // the fill runs on the legacy stream, which the test's stream does not wait for
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
void fill(void* d, int v, size_t n) {
    ck(cudaMemset(d, v, n), "fill");
    ck(cudaDeviceSynchronize(), "sync");
}

k::QsaShapes wide_shapes() {
    k::QsaShapes s = k::qsa_real_shapes();
    s.idx_dim = 256;   // Qwen4-MoE's indexer head
    return s;
}
const k::QsaShapes S_ = wide_shapes();
const int IQ = (int) S_.idx_n_head, ID = (int) S_.idx_dim, R = (int) S_.idx_block;
const int64_t CAPACITY = 524288;           // the largest context of the cases
const int64_t MAXB = CAPACITY / 4 + 2;
const int MAXQ = 16;                       // the largest decode window
int g_fail = 0;

// a unit-variance draw from four 24-bit uniforms of the generator's raw output (Irwin-Hall), exact up to the last rounding
float draw(std::mt19937& g) {
    double s = 0;
    for (int i = 0; i < 4; ++i) s += (double) (g() >> 8) * (1.0 / 16777216.0);
    return (float) ((s - 2.0) * 1.7320508075688772);
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    return h;
}

void set_step(int32_t* st, int64_t n_kv, int64_t width) {
    st[k::kStepPos] = (int32_t) (n_kv - 1);
    st[k::kStepNKv] = (int32_t) n_kv;
    st[k::kStepNBid] = (int32_t) (n_kv / R);
    st[k::kStepWidth] = (int32_t) width;
}

// Independent CPU selection: rank blocks by score, prefer the lower ID on ties, then emit cells in index order.
std::vector<int32_t> cpu_cells(const float* scores, const int32_t* step) {
    const int32_t n_cells = step[k::kStepNKv], width = step[k::kStepWidth];
    const int32_t n_blocks = (n_cells + R - 1) / R;
    std::vector<int32_t> blocks((size_t) n_blocks);
    for (int32_t i = 0; i < n_blocks; ++i) blocks[(size_t) i] = i;
    if (n_cells > width) {
        std::sort(blocks.begin(), blocks.end(), [&](int32_t a, int32_t b) {
            if (scores[a] == scores[b]) return a < b;
            return scores[a] > scores[b];
        });
    }
    std::vector<int32_t> selected;
    selected.reserve((size_t) width);
    for (const int32_t block : blocks) {
        const int64_t first = (int64_t) block * R;
        for (int64_t at = first; at < std::min<int64_t>(n_cells, first + R) && selected.size() < (size_t) width; ++at)
            selected.push_back((int32_t) at);
        if (selected.size() == (size_t) width) break;
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

double time_us(cudaStream_t st, int iters, char* flush, size_t flush_n, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    call();   // first call outside the timing
    double tot = 0;
    for (int it = 0; it < iters; ++it) {
        if (flush) ck(cudaMemsetAsync(flush, it, flush_n, st), "flush");
        cudaEventRecord(e0, st);
        call();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        tot += ms;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return tot / iters * 1000.0;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    std::mt19937 rng(11);
    std::vector<float> pooled((size_t) MAXB * ID), dead(ID);
    for (auto& x : pooled) x = draw(rng);
    for (auto& x : dead) x = draw(rng);
    float *d_pooled = dalloc<float>(pooled.size()), *d_dead = dalloc<float>(dead.size());
    up(d_pooled, pooled);
    up(d_dead, dead);
    float* d_q = dalloc<float>((size_t) MAXQ * IQ * ID);
    int32_t *d_steps = dalloc<int32_t>(MAXQ * k::kStepCount), *d_step1 = dalloc<int32_t>(k::kStepCount);
    float *d_a = dalloc<float>((size_t) MAXQ * MAXB), *d_b = dalloc<float>((size_t) MAXQ * MAXB), *d_1 = dalloc<float>(MAXB);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    {   // the scores: windows of 1 to 16 rows, short and long contexts, tails with and without cells
        struct Case { const char* label; std::vector<int64_t> nkv; uint64_t frozen; };   // frozen: the reference scores' hash
        const std::vector<Case> cases = {
            {"1 row at 2K, tail", {2051}, 0xbf2ccbf2719b7980ull},
            {"2 rows, n_bid 0 and 1", {1, 5}, 0xba60883a29487702ull},
            {"3 rows at 50K, tail and none", {50003, 50004, 50008}, 0xfca342817aed8496ull},
            {"5 rows, 63..65 blocks", {253, 257, 261, 383, 386}, 0x2a9bc45ebaae3809ull},
            {"8 rows, mixed lengths", {64001, 401, 126, 129, 134, 32002, 50000, 4}, 0x3b39ff459db1401cull},
            {"9 rows at 262K", {262135, 262136, 262137, 262138, 262139, 262140, 262141, 262142, 262143}, 0x7874bf905f3ae8e6ull},
            {"12 rows at 400K and short", {400002, 400003, 4001, 400004, 2, 400005, 400006, 135168, 135169, 400007, 400008, 400009}, 0xfdb90c4cac8922ccull},
            {"16 rows at 524K", {524273, 524274, 524275, 524276, 524277, 524278, 524279, 524280,
                                 524281, 524282, 524283, 524284, 524285, 524286, 524287, 524288}, 0x38548b710043d0f9ull},
        };
        for (const Case& c : cases) {
            const int nq = (int) c.nkv.size();
            std::vector<float> q((size_t) nq * IQ * ID);
            for (auto& x : q) x = draw(rng);
            std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
            int64_t top = 0;
            for (int i = 0; i < nq; ++i) {
                set_step(&steps[(size_t) i * k::kStepCount], c.nkv[i], 1);   // not the identity: scores are written
                top = std::max<int64_t>(top, c.nkv[i] / R);
            }
            up(d_q, q);
            up(d_steps, steps);
            fill(d_a, 0, (size_t) nq * MAXB * 4);
            fill(d_b, 0, (size_t) nq * MAXB * 4);
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_a, st, -1, true);        // the decode entry
            k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_b, st, top + 1, false);  // the reference kernel
            ck(cudaStreamSynchronize(st), "sync");
            const auto got = down(d_a, (size_t) nq * MAXB), ref = down(d_b, (size_t) nq * MAXB);
            const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
            const uint64_t ref_hash = fnv(ref.data(), ref.size() * 4);
            const bool frozen = ref_hash == c.frozen;
            bool reversed = true;   // the window in reverse order: each row's scores as in the window
            if (nq > 1) {
                std::vector<float> qr(q.size());
                std::vector<int32_t> sr(steps.size());
                for (int i = 0; i < nq; ++i) {
                    std::copy_n(q.data() + (size_t) i * IQ * ID, (size_t) IQ * ID, qr.data() + (size_t) (nq - 1 - i) * IQ * ID);
                    std::copy_n(steps.data() + (size_t) i * k::kStepCount, k::kStepCount, sr.data() + (size_t) (nq - 1 - i) * k::kStepCount);
                }
                up(d_q, qr);
                up(d_steps, sr);
                fill(d_b, 0, (size_t) nq * MAXB * 4);
                k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_b, st, -1, true);
                ck(cudaStreamSynchronize(st), "sync");
                const auto rev = down(d_b, (size_t) nq * MAXB);
                for (int i = 0; i < nq; ++i)
                    reversed = reversed && std::memcmp(rev.data() + (size_t) (nq - 1 - i) * MAXB, got.data() + (size_t) i * MAXB, (size_t) MAXB * 4) == 0;
                up(d_q, q);
                up(d_steps, steps);
            }
            // each row run alone: the same scores as in the window (not a one-cell row: alone, its selection is the
            // identity, and a call whose every selection is the identity writes no scores)
            bool alone = true;
            for (int i = 0; i < nq; ++i) {
                if (c.nkv[i] <= 1) continue;
                ck(cudaMemcpy(d_step1, &steps[(size_t) i * k::kStepCount], k::kStepCount * 4, cudaMemcpyHostToDevice), "step");
                fill(d_1, 0, (size_t) MAXB * 4);
                k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q + (size_t) i * IQ * ID, d_step1, 1, MAXB, S_, d_1, st, -1, true);
                ck(cudaStreamSynchronize(st), "sync");
                const auto one = down(d_1, (size_t) MAXB);
                alone = alone && std::memcmp(one.data(), got.data() + (size_t) i * MAXB, (size_t) MAXB * 4) == 0;
            }
            // CPU reference in double: every block of the short rows, a stride of the long rows' blocks plus their last 256
            double max_abs = 0, max_rel = 0;
            for (int i = 0; i < nq; ++i) {
                const int64_t nbid = c.nkv[i] / R;
                const int64_t stride = nbid > 20000 ? 61 : 1;
                for (int64_t b = 0; b <= nbid; ++b) {
                    if (b % stride != 0 && b < nbid - 255) continue;
                    const float* key = b == nbid ? dead.data() : pooled.data() + (size_t) b * ID;
                    double sc = 0;
                    for (int h = 0; h < IQ; ++h) {
                        double d = 0;
                        for (int j = 0; j < ID; ++j) d += (double) key[j] * q[((size_t) i * IQ + h) * ID + j];
                        sc += d > 0 ? d : 0;
                    }
                    if (b == nbid && c.nkv[i] % R != 0) sc += 1e9;
                    const double g = got[(size_t) i * MAXB + b];
                    max_abs = std::max(max_abs, std::fabs(g - sc));
                    max_rel = std::max(max_rel, std::fabs(g - sc) / std::max(1.0, std::fabs(sc)));
                }
            }
            const bool ok = same && frozen && alone && reversed && max_rel < 1e-5;
            g_fail += !ok;
            std::printf("scores %-28s vs reference: %s; reference hash %016llx vs frozen: %s; alone: %s; reversed: %s; "
                        "vs CPU double: max |d| %.3g, max rel %.3g  %s\n",
                        c.label, same ? "bitwise" : "DIFFERS", (unsigned long long) ref_hash, frozen ? "identical" : "DIFFERENT",
                        alone ? "same" : "DIFFERS", reversed ? "same" : "DIFFERS", max_abs, max_rel, ok ? "ok" : "FAIL");
        }
    }

    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, S_);
    int32_t *d_ids = dalloc<int32_t>((size_t) MAXQ * cap), *d_ref = dalloc<int32_t>((size_t) MAXQ * cap),
            *d_spl = dalloc<int32_t>((size_t) MAXQ * cap), *d_ids1 = dalloc<int32_t>((size_t) cap), *d_spl1 = dalloc<int32_t>((size_t) cap);
    {   // the top-k on a capacity past the register kernel's reach: the decode dispatch and the split top-k against the
        // reference top-k and a CPU selection; each row alone, and the window reversed through the split top-k
        const uint64_t frozen = 0xecec054bc116e58eull;   // the reference selections' hash over every case
        uint64_t ref_hash = 1469598103934665603ull;
        int64_t same_n = 0, cpu_n = 0, alone_n = 0, split_n = 0, split_alone_n = 0, split_rev_n = 0, total = 0;
        for (int64_t capacity : {262144, 524288})
            for (int64_t ctx : {1500, 2051, 2052, 40001, 135168, 199999, 262143, 400002, 524287}) {
                if (ctx > capacity) continue;
                const int64_t mb = capacity / R + 2;
                for (int nq : {1, 2, 3, 8, 9, 16})
                    for (int pat = 0; pat < 3; ++pat) {
                        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                        std::vector<float> sc((size_t) nq * mb);
                        for (int i = 0; i < nq; ++i) {
                            const int64_t n_kv = ctx - (nq - 1 - i);
                            set_step(&steps[(size_t) i * k::kStepCount], n_kv, k::qsa_selection_width(n_kv, S_));
                            for (int64_t b = 0; b < mb; ++b) {
                                float v = std::fabs(draw(rng)) * 40.0f + 3.0f;
                                if (pat == 1) v = std::floor(v * 0.25f) * 4.0f;   // many ties at the threshold
                                if (pat == 2) v = 17.0f;                          // all equal
                                sc[(size_t) i * mb + b] = v;
                            }
                            if (n_kv % R != 0) sc[(size_t) i * mb + n_kv / R] += 1e9f;
                        }
                        up(d_a, sc);
                        up(d_steps, steps);
                        fill(d_ids, 0xff, (size_t) nq * cap * 4);
                        fill(d_ref, 0xee, (size_t) nq * cap * 4);
                        fill(d_spl, 0xcc, (size_t) nq * cap * 4);
                        k::qsa_block_topk(d_a, d_steps, nq, mb, cap, S_, d_ids, st);
                        k::qsa_block_topk_ref(d_a, d_steps, nq, mb, cap, S_, d_ref, st);
                        if (!k::qsa_block_topk_split(d_a, d_steps, nq, mb, cap, S_, d_spl, st)) { std::printf("split top-k declined\n"); return 1; }
                        ck(cudaStreamSynchronize(st), "sync");
                        const auto h = down(d_ids, (size_t) nq * cap), r = down(d_ref, (size_t) nq * cap), sp = down(d_spl, (size_t) nq * cap);
                        std::vector<int32_t> rv;   // the split top-k on the window in reverse order
                        if (nq > 1) {
                            std::vector<float> scr(sc.size());
                            std::vector<int32_t> str(steps.size());
                            for (int i = 0; i < nq; ++i) {
                                std::copy_n(sc.data() + (size_t) i * mb, (size_t) mb, scr.data() + (size_t) (nq - 1 - i) * mb);
                                std::copy_n(steps.data() + (size_t) i * k::kStepCount, k::kStepCount, str.data() + (size_t) (nq - 1 - i) * k::kStepCount);
                            }
                            up(d_b, scr);
                            up(d_steps, str);
                            fill(d_spl, 0xcc, (size_t) nq * cap * 4);
                            k::qsa_block_topk_split(d_b, d_steps, nq, mb, cap, S_, d_spl, st);
                            ck(cudaStreamSynchronize(st), "sync");
                            rv = down(d_spl, (size_t) nq * cap);
                            up(d_steps, steps);
                        }
                        for (int i = 0; i < nq; ++i) {
                            const int32_t* step = &steps[(size_t) i * k::kStepCount];
                            const int w = step[k::kStepWidth];
                            const auto cpu = cpu_cells(sc.data() + (size_t) i * mb, step);
                            ck(cudaMemcpy(d_step1, step, k::kStepCount * 4, cudaMemcpyHostToDevice), "step");
                            fill(d_ids1, 0xdd, (size_t) cap * 4);
                            fill(d_spl1, 0xdd, (size_t) cap * 4);
                            k::qsa_block_topk(d_a + (size_t) i * mb, d_step1, 1, mb, cap, S_, d_ids1, st);
                            k::qsa_block_topk_split(d_a + (size_t) i * mb, d_step1, 1, mb, cap, S_, d_spl1, st);
                            ck(cudaStreamSynchronize(st), "sync");
                            const auto one = down(d_ids1, (size_t) w), one_sp = down(d_spl1, (size_t) w);
                            ++total;
                            const auto* hi = h.data() + (size_t) i * cap;
                            const auto* ri = r.data() + (size_t) i * cap;
                            const auto* si = sp.data() + (size_t) i * cap;
                            ref_hash = fnv(ri, (size_t) w * 4, ref_hash);
                            const bool cpu_same = (int64_t) cpu.size() == w && std::equal(ri, ri + w, cpu.data());
                            same_n += std::equal(hi, hi + w, ri);
                            cpu_n += cpu_same;
                            alone_n += std::equal(hi, hi + w, one.data());
                            split_n += std::equal(si, si + w, ri) && cpu_same;
                            split_alone_n += std::equal(si, si + w, one_sp.data());
                            split_rev_n += nq == 1 || std::equal(si, si + w, rv.data() + (size_t) (nq - 1 - i) * cap);
                        }
                    }
            }
        const bool ok = same_n == total && cpu_n == total && alone_n == total && split_n == total && split_alone_n == total &&
                        split_rev_n == total && ref_hash == frozen;
        g_fail += !ok;
        std::printf("top-k past the register reach (2 capacities x 9 contexts x 6 windows x continuous, tied, equal), of %lld rows:\n"
                    "  reference = CPU %lld; dispatch = reference %lld, alone %lld; split = reference %lld, alone %lld, reversed %lld;\n"
                    "  reference hash %016llx vs frozen: %s  %s\n",
                    (long long) total, (long long) cpu_n, (long long) same_n, (long long) alone_n, (long long) split_n,
                    (long long) split_alone_n, (long long) split_rev_n, (unsigned long long) ref_hash,
                    ref_hash == frozen ? "identical" : "DIFFERENT", ok ? "ok" : "FAIL");
    }

    {   // a split top-k output buffer whose first call is captured: the graph's selection is the reference's
        const int nq = 3;
        const int64_t mb = MAXB;
        std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
        std::vector<float> sc((size_t) nq * mb);
        for (int i = 0; i < nq; ++i) {
            const int64_t n_kv = 300001 + i;
            set_step(&steps[(size_t) i * k::kStepCount], n_kv, k::qsa_selection_width(n_kv, S_));
            for (int64_t b = 0; b < mb; ++b) sc[(size_t) i * mb + b] = std::floor((std::fabs(draw(rng)) * 40.0f + 3.0f) * 0.25f) * 4.0f;
            if (n_kv % R != 0) sc[(size_t) i * mb + n_kv / R] += 1e9f;
        }
        up(d_a, sc);
        up(d_steps, steps);
        int32_t* d_cap = dalloc<int32_t>((size_t) nq * cap);   // a buffer no call has written
        fill(d_ref, 0xee, (size_t) nq * cap * 4);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "capture");
        k::qsa_block_topk_split(d_a, d_steps, nq, mb, cap, S_, d_cap, st);
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
        bool ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            fill(d_cap, 0xff, (size_t) nq * cap * 4);
            ck(cudaGraphLaunch(ge, st), "launch");
            k::qsa_block_topk_ref(d_a, d_steps, nq, mb, cap, S_, d_ref, st);
            ck(cudaStreamSynchronize(st), "sync");
            const auto h = down(d_cap, (size_t) nq * cap), r = down(d_ref, (size_t) nq * cap);
            for (int i = 0; i < nq; ++i) {
                const int w = steps[(size_t) i * k::kStepCount + k::kStepWidth];
                ok = ok && std::equal(h.begin() + (size_t) i * cap, h.begin() + (size_t) i * cap + w, r.begin() + (size_t) i * cap);
            }
        }
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        g_fail += !ok;
        std::printf("split top-k first call inside a capture, 3 replays: %s  %s\n", ok ? "identical to reference" : "DIFFERS", ok ? "ok" : "FAIL");
    }

    {   // microbench at long contexts: the decode entry against the kernel it replaces (which decode reached with every block
        // of the capacity launched), keys warm and flushed
        const size_t flush_n = 256u << 20;
        char* flush = dalloc<char>(flush_n);
        std::vector<float> q((size_t) MAXQ * IQ * ID);
        for (auto& x : q) x = draw(rng);
        up(d_q, q);
        for (int64_t ctx : {262144, 524288})
            for (int nq : {1, 3, 8, 16}) {
                std::vector<int32_t> steps((size_t) nq * k::kStepCount, 0);
                for (int i = 0; i < nq; ++i) {
                    const int64_t n_kv = ctx - nq + 1 + i;
                    set_step(&steps[(size_t) i * k::kStepCount], n_kv, k::qsa_selection_width(n_kv, S_));
                }
                up(d_steps, steps);
                const int64_t nb = ctx / R + 1;
                const double key_bytes = (double) nb * ID * 4;
                for (int cold = 0; cold < 2; ++cold) {
                    const double us_new = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                        k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_a, st, -1, true);
                    });
                    const double us_ref = time_us(st, iters, cold ? flush : nullptr, flush_n, [&] {
                        k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_b, st, MAXB, false);
                    });
                    std::printf("bench scores %2d rows, %6lld cells, keys %-5s: %8.2f us/call (%4.0f GB/s), replaced kernel %8.2f us/call "
                                "(%4.0f GB/s of keys)\n", nq, (long long) ctx, cold ? "cold" : "warm", us_new, key_bytes / us_new / 1e3,
                                us_ref, key_bytes * nq / us_ref / 1e3);
                }
                k::qsa_block_scores(d_pooled, (int64_t) ID, d_dead, d_q, d_steps, nq, MAXB, S_, d_a, st, -1, true);
                const double score_bytes = (double) nq * nb * 4 * 6;   // six passes over each row's scores
                const double us_new = time_us(st, iters, nullptr, 0, [&] { k::qsa_block_topk(d_a, d_steps, nq, MAXB, cap, S_, d_ids, st); });
                const double us_ref = time_us(st, iters, nullptr, 0, [&] { k::qsa_block_topk(d_a, d_steps, nq, MAXB, cap, S_, d_ref, st, MAXB); });
                std::printf("bench top-k  %2d rows, %6lld cells: %8.2f us/call (%4.0f GB/s over six passes), replaced kernel %8.2f us/call\n",
                            nq, (long long) ctx, us_new, score_bytes / us_new / 1e3, us_ref);
            }
    }
    std::printf("qsa_wide_parity: %s\n", g_fail ? "FAIL" : "OK");
    return g_fail ? 1 : 0;
}
