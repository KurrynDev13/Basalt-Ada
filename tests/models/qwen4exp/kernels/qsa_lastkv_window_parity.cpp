// tests/models/qwen4exp/kernels/qsa_lastkv_window_parity.cpp - multi-row (verify / batch-window) LastKV
// project_q + attn_window + combine against a CPU double reference.
//
// Covers T=4..9 windows with per-row positions and selections, donor_after_consumer true & false, mixed own/donor
// zones (sink, sliding own window, donor, and the batch-window clamp), the single-session uniform form and the
// segment form over two sessions with disjoint pools.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;
using W = k::LastkvLayerWeights;

namespace {

constexpr int H = 16, KV = 2, D = 256, ROT = 64, HALF_R = 32, NOPE = 192, RANK = 128;
int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void report(bool ok, const char* name, double max_err, double tol = 1e-3) {
    if (!ok) ++g_fail;
    std::printf("%-52s max abs err %.3e  %s\n", name, max_err, ok ? "ok" : "FAIL");
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

struct WeightBank {
    std::vector<float> mk_nope_hi, mk_rope_a_hi, mk_rope_b_hi, mv_hi, dynq_w1, dynq_w2, dynq_w3, dyno_w1, dyno_wq, dyno_w2;
    W host{}, dev{};

    static std::vector<float> rnd(size_t n, float scale, std::mt19937& rng) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * scale;
        return v;
    }
    template <typename T> static void upload(const std::vector<T>& h, const T*& dp) {
        T* p = nullptr;
        ck(cudaMalloc(&p, h.size() * sizeof(T)), "w upload");
        ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "w up");
        dp = p;
    }
    void build(std::mt19937& rng) {
        mk_nope_hi = rnd(384 * 384, 1.f / std::sqrt(384.f), rng);
        mk_rope_a_hi = rnd(2 * 2 * 32, 0.5f, rng);
        mk_rope_b_hi = rnd(2 * 2 * 32, 0.5f, rng);
        mv_hi = rnd(512 * 512, 1.f / std::sqrt(512.f), rng);
        dynq_w1 = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dynq_w3 = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dynq_w2 = rnd(16 * 128 * 384, 1.f / std::sqrt(128.f), rng);
        dyno_w1 = rnd(16 * 512 * 128, 1.f / std::sqrt(512.f), rng);
        dyno_wq = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dyno_w2 = rnd(16 * 128 * 256, 1.f / std::sqrt(128.f), rng);

        host.mk_nope_hi = mk_nope_hi.data();
        host.mk_rope_a_hi = mk_rope_a_hi.data(); host.mk_rope_b_hi = mk_rope_b_hi.data();
        host.mv_hi = mv_hi.data();
        host.dynq_w1 = dynq_w1.data(); host.dynq_w2 = dynq_w2.data(); host.dynq_w3 = dynq_w3.data();
        host.dyno_w1 = dyno_w1.data(); host.dyno_wq = dyno_wq.data(); host.dyno_w2 = dyno_w2.data();

        upload(mk_nope_hi, dev.mk_nope_hi);
        upload(mk_rope_a_hi, dev.mk_rope_a_hi); upload(mk_rope_b_hi, dev.mk_rope_b_hi);
        upload(mv_hi, dev.mv_hi);
        upload(dynq_w1, dev.dynq_w1); upload(dynq_w2, dev.dynq_w2); upload(dynq_w3, dev.dynq_w3);
        upload(dyno_w1, dev.dyno_w1); upload(dyno_wq, dev.dyno_wq); upload(dyno_w2, dev.dyno_w2);
    }
};

void ref_project_q(const float* qcur, const W& w, float* q0, float* q1) {
    for (int head = 0; head < H; ++head) {
        const int grp = head / 8;
        const float* qh = qcur + head * D;
        double proj[2 * NOPE];
        for (int o = 0; o < 2 * NOPE; ++o) {
            const float* row = w.mk_nope_hi + (size_t) o * (2 * NOPE) + (size_t) grp * NOPE;
            double acc = 0.0;
            for (int din = 0; din < NOPE; ++din) acc += (double) qh[ROT + din] * row[din];
            proj[o] = acc;
        }
        double ss = 0.0;
        for (int d = 0; d < NOPE; ++d) ss += (double) qh[ROT + d] * qh[ROT + d];
        const double rms_qn = std::sqrt(ss / NOPE + 1e-6);
        double prod[RANK];
        for (int r = 0; r < RANK; ++r) {
            double a1 = 0.0, a3 = 0.0;
            for (int din = 0; din < NOPE; ++din) {
                const double qn = (double) qh[ROT + din] / rms_qn;
                const size_t base = ((size_t) head * NOPE + din) * RANK + r;
                a1 += qn * w.dynq_w1[base];
                a3 += qn * w.dynq_w3[base];
            }
            prod[r] = (a1 / (1.0 + std::exp(-a1))) * a3;
        }
        double ss2 = 0.0;
        for (int o = 0; o < 2 * NOPE; ++o) ss2 += proj[o] * proj[o];
        const double rms_proj = std::sqrt(ss2 / (2 * NOPE) + 1e-6);
        for (int q = 0; q < 2 * NOPE; ++q) {
            double dq = 0.0;
            for (int r = 0; r < RANK; ++r)
                dq += prod[r] * w.dynq_w2[((size_t) head * RANK + r) * (2 * NOPE) + q];
            proj[q] += std::tanh(dq) * rms_proj;
        }
        for (int r = 0; r < HALF_R; ++r) {
            const double v0 = qh[r], v1 = qh[HALF_R + r];
            for (int t = 0; t < 2; ++t) {
                const size_t ao = ((size_t) t * KV + grp) * HALF_R + r;
                const double a = w.mk_rope_a_hi[ao], b = w.mk_rope_b_hi[ao];
                float* dst = t == 0 ? q0 : q1;
                dst[head * D + r] = (float) (a * v0 + b * v1);
                dst[head * D + HALF_R + r] = (float) (-b * v0 + a * v1);
            }
        }
        for (int o = 0; o < NOPE; ++o) {
            q0[head * D + ROT + o] = (float) proj[o];
            q1[head * D + ROT + o] = (float) proj[NOPE + o];
        }
    }
}

struct HostPool {
    int pages = 0, ps = 4;
    std::vector<uint16_t> k, v;
    std::vector<int32_t> table;
    long long row(int32_t id, int kvh) const {
        return ((long long) table[id / ps] * KV + kvh) * ps + (id % ps);
    }
};

HostPool make_pool(int pages, int ps, std::mt19937& rng, float scale) {
    HostPool p;
    p.pages = pages; p.ps = ps;
    const size_t rows = (size_t) pages * KV * ps;
    p.k.resize(rows * D); p.v.resize(rows * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : p.k) x = k::f16_from_f32(nd(rng) * scale);
    for (auto& x : p.v) x = k::f16_from_f32(nd(rng) * scale);
    p.table.resize(pages);
    for (int i = 0; i < pages; ++i) p.table[i] = i;
    std::shuffle(p.table.begin(), p.table.end(), rng);
    return p;
}

struct DevPool {
    uint16_t *dk = nullptr, *dv = nullptr;
    int32_t* dt = nullptr;
    k::QsaAttnPools view;
    void upload(const HostPool& p) {
        dk = dalloc<uint16_t>(p.k.size());
        dv = dalloc<uint16_t>(p.v.size());
        dt = dalloc<int32_t>(p.table.size());
        up(dk, p.k); up(dv, p.v); up(dt, p.table);
        view = k::QsaAttnPools{};
        view.k_pool = dk; view.v_pool = dv; view.page_table = dt;
    }
};

void ref_attn(const float* qcur, const float* q0, const float* q1, const HostPool& own, const HostPool& don,
              const std::vector<int32_t>& ids, int pos, int64_t win_start, bool donor_after, int64_t C, int64_t sink,
              float* out_own, float* out_h0, float* out_h1) {
    const double scale = 1.0 / std::sqrt((double) D);
    const double own_start = (double) pos - (double) C + 1.0;
    for (int head = 0; head < H; ++head) {
        const int kvh = head / 8;
        std::vector<double> scores(ids.size());
        std::vector<bool> own_zone(ids.size());
        double mx = -INFINITY;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t id = ids[i];
            const bool is_own = (double) id >= own_start || (double) id < (double) sink ||
                                (donor_after && (double) id >= (double) win_start);
            own_zone[i] = is_own;
            double dot = 0.0;
            if (is_own) {
                const long long row = own.row(id, kvh);
                for (int d = 0; d < D; ++d)
                    dot += (double) qcur[head * D + d] * (double) k::f32_from_f16(own.k[(size_t) row * D + d]);
            } else {
                const long long r0 = don.row(id, 0), r1 = don.row(id, 1);
                for (int d = 0; d < D; ++d) {
                    dot += (double) q0[head * D + d] * (double) k::f32_from_f16(don.k[(size_t) r0 * D + d]);
                    dot += (double) q1[head * D + d] * (double) k::f32_from_f16(don.k[(size_t) r1 * D + d]);
                }
            }
            scores[i] = dot * scale;
            mx = std::max(mx, scores[i]);
        }
        double denom = 0.0;
        for (double s : scores) denom += std::exp(s - mx);
        for (int d = 0; d < D; ++d) {
            out_own[head * D + d] = 0.f;
            out_h0[head * D + d] = 0.f;
            out_h1[head * D + d] = 0.f;
        }
        if (!(denom > 0.0)) continue;
        std::vector<double> acc_own(D, 0.0), acc_h0(D, 0.0), acc_h1(D, 0.0);
        for (size_t i = 0; i < ids.size(); ++i) {
            const double wgt = std::exp(scores[i] - mx) / denom;
            const int32_t id = ids[i];
            if (own_zone[i]) {
                const long long row = own.row(id, kvh);
                for (int d = 0; d < D; ++d)
                    acc_own[d] += wgt * (double) k::f32_from_f16(own.v[(size_t) row * D + d]);
            } else {
                const long long r0 = don.row(id, 0), r1 = don.row(id, 1);
                for (int d = 0; d < D; ++d) {
                    acc_h0[d] += wgt * (double) k::f32_from_f16(don.v[(size_t) r0 * D + d]);
                    acc_h1[d] += wgt * (double) k::f32_from_f16(don.v[(size_t) r1 * D + d]);
                }
            }
        }
        for (int d = 0; d < D; ++d) {
            out_own[head * D + d] = (float) acc_own[d];
            out_h0[head * D + d] = (float) acc_h0[d];
            out_h1[head * D + d] = (float) acc_h1[d];
        }
    }
}

void ref_combine(const float* out_own, const float* h0, const float* h1, const float* qcur, const W& w, float* out) {
    for (int head = 0; head < H; ++head) {
        const int grp = head / 8;
        double oh[2 * D];
        for (int d = 0; d < D; ++d) {
            oh[d] = h0[head * D + d];
            oh[D + d] = h1[head * D + d];
        }
        double olin[D];
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int kk = 0; kk < 2 * D; ++kk)
                acc += oh[kk] * w.mv_hi[(size_t) kk * (2 * D) + (size_t) grp * D + d];
            olin[d] = acc;
        }
        double ss_oh = 0.0;
        for (int d = 0; d < 2 * D; ++d) ss_oh += oh[d] * oh[d];
        const double rms_oh = std::sqrt(ss_oh / (2 * D) + 1e-6);
        double ss_qn = 0.0;
        for (int d = 0; d < NOPE; ++d) ss_qn += (double) qcur[head * D + ROT + d] * qcur[head * D + ROT + d];
        const double rms_qn = std::sqrt(ss_qn / NOPE + 1e-6);
        double prod[RANK];
        for (int r = 0; r < RANK; ++r) {
            double a1 = 0.0, aq = 0.0;
            for (int d = 0; d < 2 * D; ++d)
                a1 += (oh[d] / rms_oh) * w.dyno_w1[((size_t) head * (2 * D) + d) * RANK + r];
            for (int d = 0; d < NOPE; ++d)
                aq += ((double) qcur[head * D + ROT + d] / rms_qn) * w.dyno_wq[((size_t) head * NOPE + d) * RANK + r];
            prod[r] = (a1 / (1.0 + std::exp(-a1))) * aq;
        }
        double ss_ol = 0.0;
        for (int d = 0; d < D; ++d) ss_ol += olin[d] * olin[d];
        const double rms_ol = std::sqrt(ss_ol / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            double dq = 0.0;
            for (int r = 0; r < RANK; ++r) dq += prod[r] * w.dyno_w2[((size_t) head * RANK + r) * D + d];
            out[head * D + d] =
                (float) ((double) out_own[head * D + d] + olin[d] + std::tanh(dq) * rms_ol);
        }
    }
}

// A per-row selection over [0, pos]: old (donor zone), sink, the sliding own window, and this naming's window rows
// (>= win_start) so both clamps are exercised.
std::vector<int32_t> make_ids(int pos, int win_start, std::mt19937& rng, int64_t C, int64_t sink) {
    std::vector<int32_t> ids;
    for (int j = 0; j < sink && j <= pos; ++j) ids.push_back(j);
    const int old_end = std::min(pos, (int) (pos - C));
    if (old_end >= sink) {
        ids.push_back(sink + (int) (rng() % (uint64_t) (old_end - sink + 1)));
        ids.push_back(old_end);
    }
    for (int j = std::max((int) (pos - C + 1), 0); j <= pos; ++j)
        if (j < pos - 2 && (rng() & 1u) == 0) ids.push_back(j);
    for (int j = win_start; j <= pos && j < win_start + 3; ++j) ids.push_back(j);
    ids.push_back(pos);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    int bench_t = 8, bench_w = 2048;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--bench-t") == 0 && i + 1 < argc) bench_t = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--bench-w") == 0 && i + 1 < argc) bench_w = std::atoi(argv[++i]);
    }
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    const k::QsaShapes s = [] {
        k::QsaShapes x;
        x.n_head = 16; x.n_head_kv = 2; x.head_dim = 256; x.n_rot = 64;
        x.idx_n_head = 4; x.idx_dim = 128; x.idx_block = 4; x.idx_top_k = 2048; x.page_size = 4;
        return x;
    }();
    if (!k::lastkv_supported(s) || !k::lastkv_window_supported()) {
        std::printf("lastkv window geometry rejected\n");
        return 1;
    }

    WeightBank wb;
    wb.build(rng);
    const W& w = wb.host;
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    // C smaller than T so the donor_after_consumer clamp (ids >= the segment's first pos stay own even after they
    // leave the sliding window) changes the zone of some selected ids for the later rows.
    const int64_t C = 6, sink = 3;

    // ---- single-session uniform form, T=4..9 ----
    for (int T = 4; T <= 9; ++T) {
        for (int dont = 0; dont < 2; ++dont) {
            const bool donor_after = dont != 0;
            const int pos0 = 40;
            std::vector<std::vector<int32_t>> row_ids((size_t) T);
            size_t max_w = 0;
            for (int r = 0; r < T; ++r) {
                row_ids[(size_t) r] = make_ids(pos0 + r, pos0, rng, C, sink);
                max_w = std::max(max_w, row_ids[(size_t) r].size());
            }
            const int64_t cap = (int64_t) max_w + 5;
            const int ps = 4;
            const int pages = (pos0 + T + ps - 1) / ps + 1;
            const HostPool own = make_pool(pages, ps, rng, 0.6f);
            const HostPool don = make_pool(pages, ps, rng, 0.6f);
            DevPool dpo, dpd;
            dpo.upload(own); dpd.upload(don);

            std::vector<float> hq((size_t) T * H * D);
            for (auto& x : hq) x = nd(rng);
            std::vector<int32_t> hids((size_t) T * cap, 7777);
            std::vector<int32_t> hsteps((size_t) T * k::kStepCount, 0);
            for (int r = 0; r < T; ++r) {
                std::vector<int32_t> stp(k::kStepCount);
                k::qsa_step_fill(stp.data(), pos0 + r, s);
                stp[k::kStepWidth] = (int32_t) row_ids[(size_t) r].size();
                for (int j = 0; j < k::kStepCount; ++j) hsteps[(size_t) r * k::kStepCount + j] = stp[j];
                std::copy(row_ids[(size_t) r].begin(), row_ids[(size_t) r].end(), hids.begin() + (size_t) r * cap);
            }
            float *dq = dalloc<float>((size_t) T * H * D), *dq0 = dalloc<float>((size_t) T * H * D),
                  *dq1 = dalloc<float>((size_t) T * H * D), *doo = dalloc<float>((size_t) T * H * D),
                  *dh0 = dalloc<float>((size_t) T * H * D), *dh1 = dalloc<float>((size_t) T * H * D),
                  *dout = dalloc<float>((size_t) T * H * D);
            int32_t* dids = dalloc<int32_t>((size_t) T * cap);
            int32_t* dsteps = dalloc<int32_t>((size_t) T * k::kStepCount);
            up(dq, hq); up(dids, hids); up(dsteps, hsteps);
            const bool ok = k::lastkv_project_q_window(dq, wb.dev, dq0, dq1, T, st) &&
                            k::lastkv_attn_window(dq, dq0, dq1, dpo.view, dpd.view, dids, dsteps, cap, T, C, sink,
                                                  donor_after, s, doo, dh0, dh1, st) &&
                            k::lastkv_combine_window(doo, dh0, dh1, dq, wb.dev, dout, T, st);
            ck(cudaStreamSynchronize(st), "solo sync");

            std::vector<float> ref((size_t) T * H * D);
            for (int r = 0; r < T; ++r) {
                std::vector<float> rq0(H * D), rq1(H * D), roo(H * D), rh0(H * D), rh1(H * D), rout(H * D);
                ref_project_q(hq.data() + (size_t) r * H * D, w, rq0.data(), rq1.data());
                ref_attn(hq.data() + (size_t) r * H * D, rq0.data(), rq1.data(), own, don, row_ids[(size_t) r],
                         pos0 + r, pos0, donor_after, C, sink, roo.data(), rh0.data(), rh1.data());
                ref_combine(roo.data(), rh0.data(), rh1.data(), hq.data() + (size_t) r * H * D, w, rout.data());
                std::copy(rout.begin(), rout.end(), ref.begin() + (size_t) r * H * D);
            }
            const double e = max_abs_diff(down(dout, (size_t) T * H * D), ref);
            char name[96];
            std::snprintf(name, sizeof name, "window solo T=%d donor_after=%d", T, (int) donor_after);
            report(ok && e < 1e-3, name, e);
            ck(cudaFree(dq), "f"); ck(cudaFree(dq0), "f"); ck(cudaFree(dq1), "f"); ck(cudaFree(doo), "f");
            ck(cudaFree(dh0), "f"); ck(cudaFree(dh1), "f"); ck(cudaFree(dout), "f");
            ck(cudaFree(dids), "f"); ck(cudaFree(dsteps), "f");
        }
    }

    // ---- segment form: two sessions, T=9 split 4+5, disjoint own/donor pools ----
    for (int dont = 0; dont < 2; ++dont) {
        const bool donor_after = dont != 0;
        const int T = 9, nseg = 2;
        const int len[2] = {4, 5};
        const int pos0s[2] = {40, 57};
        const int first[2] = {0, 4};

        std::vector<std::vector<int32_t>> row_ids((size_t) T);
        size_t max_w = 0;
        for (int sg = 0; sg < nseg; ++sg)
            for (int j = 0; j < len[sg]; ++j) {
                const int r = first[sg] + j;
                row_ids[(size_t) r] = make_ids(pos0s[sg] + j, pos0s[sg], rng, C, sink);
                max_w = std::max(max_w, row_ids[(size_t) r].size());
            }
        const int64_t cap = (int64_t) max_w + 5;
        const int ps = 4;
        const int maxpos = pos0s[1] + len[1];
        HostPool own[2], don[2];
        DevPool dpo[2], dpd[2];
        for (int sg = 0; sg < nseg; ++sg) {
            const int pages = (maxpos + ps - 1) / ps + 1;
            own[sg] = make_pool(pages, ps, rng, 0.6f);
            don[sg] = make_pool(pages, ps, rng, 0.6f);
            dpo[sg].upload(own[sg]);
            dpd[sg].upload(don[sg]);
        }
        std::vector<k::QsaSegSlot> hslots((size_t) nseg);
        for (int sg = 0; sg < nseg; ++sg) {
            hslots[(size_t) sg] = k::QsaSegSlot{};
            hslots[(size_t) sg].k_pool = dpo[sg].dk;
            hslots[(size_t) sg].v_pool = dpo[sg].dv;
            hslots[(size_t) sg].page_table = dpo[sg].dt;
        }
        k::QsaSegSlot* dslots = dalloc<k::QsaSegSlot>((size_t) nseg);
        up(dslots, hslots);
        std::vector<k::QsaSeg> hrows((size_t) T);
        for (int sg = 0; sg < nseg; ++sg)
            for (int j = 0; j < len[sg]; ++j)
                hrows[(size_t) (first[sg] + j)] = k::QsaSeg{sg, first[sg], len[sg], 0};
        k::QsaSeg* drows = dalloc<k::QsaSeg>((size_t) T);
        up(drows, hrows);
        k::QsaSeg* dsegs = dalloc<k::QsaSeg>((size_t) nseg);
        up(dsegs, std::vector<k::QsaSeg>(hrows.begin(), hrows.begin() + nseg));
        k::QsaSegTable tab{dslots, drows, dsegs, T, nseg};

        std::vector<k::QsaAttnPools> hdon((size_t) nseg);
        for (int sg = 0; sg < nseg; ++sg) hdon[(size_t) sg] = dpd[sg].view;
        k::QsaAttnPools* ddon = dalloc<k::QsaAttnPools>((size_t) nseg);
        up(ddon, hdon);

        std::vector<float> hq((size_t) T * H * D);
        for (auto& x : hq) x = nd(rng);
        std::vector<int32_t> hids((size_t) T * cap, 7777);
        std::vector<int32_t> hsteps((size_t) T * k::kStepCount, 0);
        for (int r = 0; r < T; ++r) {
            std::vector<int32_t> stp(k::kStepCount);
            int sg = r < first[1] ? 0 : 1;
            k::qsa_step_fill(stp.data(), pos0s[sg] + (r - first[sg]), s);
            stp[k::kStepWidth] = (int32_t) row_ids[(size_t) r].size();
            for (int j = 0; j < k::kStepCount; ++j) hsteps[(size_t) r * k::kStepCount + j] = stp[j];
            std::copy(row_ids[(size_t) r].begin(), row_ids[(size_t) r].end(), hids.begin() + (size_t) r * cap);
        }
        float *dq = dalloc<float>((size_t) T * H * D), *dq0 = dalloc<float>((size_t) T * H * D),
              *dq1 = dalloc<float>((size_t) T * H * D), *doo = dalloc<float>((size_t) T * H * D),
              *dh0 = dalloc<float>((size_t) T * H * D), *dh1 = dalloc<float>((size_t) T * H * D),
              *dout = dalloc<float>((size_t) T * H * D);
        int32_t* dids = dalloc<int32_t>((size_t) T * cap);
        int32_t* dsteps = dalloc<int32_t>((size_t) T * k::kStepCount);
        up(dq, hq); up(dids, hids); up(dsteps, hsteps);
        const bool ok = k::lastkv_project_q_window(dq, wb.dev, dq0, dq1, T, st) &&
                        k::lastkv_attn_window_seg(dq, dq0, dq1, tab, ddon, dids, dsteps, cap, T, C, sink,
                                                  donor_after, s, doo, dh0, dh1, st) &&
                        k::lastkv_combine_window(doo, dh0, dh1, dq, wb.dev, dout, T, st);
        ck(cudaStreamSynchronize(st), "seg sync");

        std::vector<float> ref((size_t) T * H * D);
        for (int r = 0; r < T; ++r) {
            const int sg = r < first[1] ? 0 : 1;
            std::vector<float> rq0(H * D), rq1(H * D), roo(H * D), rh0(H * D), rh1(H * D), rout(H * D);
            ref_project_q(hq.data() + (size_t) r * H * D, w, rq0.data(), rq1.data());
            ref_attn(hq.data() + (size_t) r * H * D, rq0.data(), rq1.data(), own[sg], don[sg],
                     row_ids[(size_t) r], pos0s[sg] + (r - first[sg]), pos0s[sg], donor_after, C, sink,
                     roo.data(), rh0.data(), rh1.data());
            ref_combine(roo.data(), rh0.data(), rh1.data(), hq.data() + (size_t) r * H * D, w, rout.data());
            std::copy(rout.begin(), rout.end(), ref.begin() + (size_t) r * H * D);
        }
        const double e = max_abs_diff(down(dout, (size_t) T * H * D), ref);
        char name[96];
        std::snprintf(name, sizeof name, "window seg (2 sessions, T=9) donor_after=%d", (int) donor_after);
        report(ok && e < 1e-3, name, e);
    }

    // Optional kernel timing for a representative verify window: --bench [--bench-t N] [--bench-w N]
    if (bench) {
        const int T = bench_t, width = bench_w;
        const int ps = 4;
        const int64_t cap = width, C = 16, sink = 4;
        const int pages = (width + ps - 1) / ps + 2;
        const HostPool own = make_pool(pages, ps, rng, 0.6f);
        const HostPool don = make_pool(pages, ps, rng, 0.6f);
        DevPool dpo, dpd;
        dpo.upload(own); dpd.upload(don);
        std::vector<float> hq((size_t) T * H * D);
        for (auto& x : hq) x = nd(rng);
        std::vector<int32_t> hids((size_t) T * cap);
        std::vector<int32_t> hsteps((size_t) T * k::kStepCount, 0);
        for (int r = 0; r < T; ++r) {
            std::vector<int32_t> stp(k::kStepCount);
            k::qsa_step_fill(stp.data(), width - 1 + r, s);
            stp[k::kStepWidth] = width;
            for (int j = 0; j < k::kStepCount; ++j) hsteps[(size_t) r * k::kStepCount + j] = stp[j];
            for (int j = 0; j < width; ++j) hids[(size_t) r * cap + j] = j;
        }
        float *dq = dalloc<float>((size_t) T * H * D), *dq0 = dalloc<float>((size_t) T * H * D),
              *dq1 = dalloc<float>((size_t) T * H * D), *doo = dalloc<float>((size_t) T * H * D),
              *dh0 = dalloc<float>((size_t) T * H * D), *dh1 = dalloc<float>((size_t) T * H * D),
              *dout = dalloc<float>((size_t) T * H * D);
        int32_t* dids = dalloc<int32_t>((size_t) T * cap);
        int32_t* dsteps = dalloc<int32_t>((size_t) T * k::kStepCount);
        up(dq, hq); up(dids, hids); up(dsteps, hsteps);
        cudaEvent_t ev0, ev1;
        ck(cudaEventCreate(&ev0), "ev0"); ck(cudaEventCreate(&ev1), "ev1");
        auto time_ms = [&](auto fn, int iters) {
            for (int i = 0; i < 2; ++i) fn();
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int i = 0; i < iters; ++i) fn();
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "ev sync");
            float ms = 0.f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return ms / iters;
        };
        const float tp = time_ms([&] { k::lastkv_project_q_window(dq, wb.dev, dq0, dq1, T, st); }, 20);
        const float ta = time_ms([&] {
            k::lastkv_attn_window(dq, dq0, dq1, dpo.view, dpd.view, dids, dsteps, cap, T, C, sink, false, s, doo, dh0,
                                  dh1, st);
        }, 10);
        const float tc = time_ms([&] {
            k::lastkv_combine_window(doo, dh0, dh1, dq, wb.dev, dout, T, st);
        }, 20);
        std::printf("bench T=%d width=%d: project %.3f ms  attn %.3f ms  combine %.3f ms  layer total %.3f ms\n",
                    T, width, tp, ta, tc, tp + ta + tc);
        ck(cudaEventDestroy(ev0), "evd0"); ck(cudaEventDestroy(ev1), "evd1");
    }

    std::printf("%s\n", g_fail ? "qsa_lastkv_window_parity: FAIL" : "qsa_lastkv_window_parity: OK");
    return g_fail ? 1 : 0;
}
