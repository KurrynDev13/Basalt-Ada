// tests/models/qwen4exp/kernels/qsa_lastkv_prompt_parity.cpp - the prompt (prefill) LastKV attention
// (qsa_lastkv_prompt.cu: lastkv_attn_batch / lastkv_attn_batch_gated) against a CPU double reference on random
// synthetic pools, weights, query batches and selections.
//   qsa_lastkv_prompt_parity
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_lastkv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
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
    std::vector<float> mk_nope_hi, mk_rope_a_hi, mk_rope_b_hi, mv_hi;
    std::vector<float> dynq_w1, dynq_w2, dynq_w3, dyno_w1, dyno_wq, dyno_w2;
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
        host.mk_rope_a_hi = mk_rope_a_hi.data();
        host.mk_rope_b_hi = mk_rope_b_hi.data();
        host.mv_hi = mv_hi.data();
        host.dynq_w1 = dynq_w1.data(); host.dynq_w2 = dynq_w2.data(); host.dynq_w3 = dynq_w3.data();
        host.dyno_w1 = dyno_w1.data(); host.dyno_wq = dyno_wq.data(); host.dyno_w2 = dyno_w2.data();

        upload(mk_nope_hi, dev.mk_nope_hi);
        upload(mk_rope_a_hi, dev.mk_rope_a_hi);
        upload(mk_rope_b_hi, dev.mk_rope_b_hi);
        upload(mv_hi, dev.mv_hi);
        upload(dynq_w1, dev.dynq_w1); upload(dynq_w2, dev.dynq_w2); upload(dynq_w3, dev.dynq_w3);
        upload(dyno_w1, dev.dyno_w1); upload(dyno_wq, dev.dyno_wq); upload(dyno_w2, dev.dyno_w2);
    }
};

// CPU reference, double compute, exact fp16 pool bits (same as qsa_lastkv_parity).
void ref_project_q(const std::vector<float>& qcur, const W& w, std::vector<float>& q0, std::vector<float>& q1) {
    q0.assign(H * D, 0.f);
    q1.assign(H * D, 0.f);
    for (int head = 0; head < H; ++head) {
        const int grp = head / 8;
        const float* qh = qcur.data() + head * D;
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
                float* dst = t == 0 ? q0.data() : q1.data();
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
        const int page = table[id / ps];
        return ((long long) page * KV + kvh) * ps + (id % ps);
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

void ref_attn(const std::vector<float>& qcur, const std::vector<float>& q0, const std::vector<float>& q1,
              const HostPool& own, const HostPool& don, const std::vector<int32_t>& ids, int pos, int batch_start,
              int64_t C, int64_t sink, bool donor_after, std::vector<float>& out_own, std::vector<float>& out_h0,
              std::vector<float>& out_h1) {
    out_own.assign(H * D, 0.f);
    out_h0.assign(H * D, 0.f);
    out_h1.assign(H * D, 0.f);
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
                                (donor_after && (double) id >= (double) batch_start);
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

void ref_combine(const std::vector<float>& out_own, const std::vector<float>& h0, const std::vector<float>& h1,
                 const std::vector<float>& qcur, const W& w, std::vector<float>& out) {
    out.assign(H * D, 0.f);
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
            out[head * D + d] = (float) ((double) out_own[head * D + d] + olin[d] + std::tanh(dq) * rms_ol);
        }
    }
}

std::vector<int32_t> make_ids(int qpos, int batch_start, int C, int sink, int qi) {
    // sink ids, a spread of old (donor) ids and the recent own window; always non-negative and within [0, qpos]
    std::set<int32_t> set;
    for (int s = 0; s < std::min(sink, 4); ++s) set.insert(s);
    const int own_start = std::max(0, qpos - C + 1);
    // old ids: positions below the own window (donor when >= sink and >= batch_start or not clamped)
    if (own_start > sink) {
        for (int k = 0; k < 5; ++k) {
            int32_t id = sink + ((qpos * 7 + k * 191 + qi * 13) % (own_start - sink));
            set.insert(id);
        }
        if (batch_start > sink && batch_start < own_start) set.insert(batch_start + (qi % 7));
    }
    // current-chunk ids just below the own window for the small-C clamp case
    if (own_start > batch_start) {
        for (int k = 0; k < 4; ++k) {
            const int32_t id = batch_start + ((qi * 5 + k * 17 + 3) % (own_start - batch_start));
            set.insert(id);
        }
    }
    // own window: recent positions and the window start
    for (int k = 0; k < 4; ++k) {
        int32_t id = qpos - k * 7 - (qi % 3);
        if (id >= 0) set.insert(id);
    }
    if (own_start <= qpos) set.insert(own_start);
    if (qpos >= 0) set.insert(qpos);
    for (int k = 0; k < 3; ++k) {
        int32_t id = qpos - (int) (((qpos * 31 + k * 53) % std::max(1, C)) / 4);
        if (id >= 0) set.insert(id);
    }
    return std::vector<int32_t>(set.begin(), set.end());
}

struct CaseData {
    HostPool own, don;
    std::vector<float> q, q_full;
    std::vector<int32_t> ids;   // [n_q][cap]
    std::vector<int32_t> steps; // [n_q][kStepCount]
    std::vector<int32_t> widths;
    int64_t cap = 0;
};

CaseData make_case(const k::QsaShapes& s, int ps, int64_t C, int64_t sink, int batch_start, int n_q,
                   bool /*donor_after*/, std::mt19937& rng, int max_extra) {
    CaseData d;
    std::vector<std::vector<int32_t>> all_ids(n_q);
    int max_id = 0;
    for (int qi = 0; qi < n_q; ++qi) {
        auto ids = make_ids(batch_start + qi, batch_start, (int) C, (int) sink, qi);
        if ((int) ids.size() > max_extra) ids.resize((size_t) max_extra);
        max_id = std::max(max_id, ids.empty() ? 0 : *std::max_element(ids.begin(), ids.end()));
        all_ids[qi] = std::move(ids);
    }
    const int pages = max_id / ps + 1;
    d.own = make_pool(pages, ps, rng, 0.6f);
    d.don = make_pool(pages, ps, rng, 0.6f);
    d.q.resize((size_t) n_q * H * D);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : d.q) x = nd(rng);
    d.q_full.resize((size_t) n_q * H * 2 * D);
    for (auto& x : d.q_full) x = nd(rng) * 0.5f;
    size_t maxw = 1;
    for (auto& v : all_ids) maxw = std::max(maxw, v.size());
    d.cap = (int64_t) maxw + 8;
    d.ids.assign((size_t) n_q * d.cap, 12345);
    d.steps.assign((size_t) n_q * k::kStepCount, 0);
    d.widths.resize(n_q);
    for (int qi = 0; qi < n_q; ++qi) {
        for (size_t j = 0; j < all_ids[qi].size(); ++j) d.ids[(size_t) qi * d.cap + j] = all_ids[qi][j];
        d.widths[qi] = (int32_t) all_ids[qi].size();
        int32_t hstep[k::kStepCount];
        k::qsa_step_fill(hstep, batch_start + qi, s);
        hstep[k::kStepWidth] = d.widths[qi];
        for (int j = 0; j < k::kStepCount; ++j) d.steps[(size_t) qi * k::kStepCount + j] = hstep[j];
    }
    return d;
}

std::vector<std::vector<int32_t>> ids_of(const CaseData& d, int n_q) {
    std::vector<std::vector<int32_t>> v(n_q);
    for (int qi = 0; qi < n_q; ++qi) {
        const int32_t* p = d.ids.data() + (size_t) qi * d.cap;
        v[qi].assign(p, p + d.widths[qi]);
    }
    return v;
}

void run_batch_case(const char* name, const k::QsaShapes& s, const W& whost, const W& wdev, CaseData& d,
                    int batch_start, int n_q, int64_t C, int64_t sink, bool donor_after, cudaStream_t st,
                    int kernel_batch_start = -1) {
    DevPool po, pd;
    po.upload(d.own);
    pd.upload(d.don);
    float* dq = dalloc<float>((size_t) n_q * H * D);
    float* dout = dalloc<float>((size_t) n_q * H * D);
    int32_t* dids = dalloc<int32_t>(d.ids.size());
    int32_t* dsteps = dalloc<int32_t>(d.steps.size());
    up(dq, d.q);
    up(dids, d.ids);
    up(dsteps, d.steps);

    k::lastkv_attn_batch(dq, wdev, po.view, pd.view, dids, dsteps, d.cap, n_q,
                         kernel_batch_start < 0 ? batch_start : kernel_batch_start, C, sink, donor_after, s,
                         dout, st);
    ck(cudaStreamSynchronize(st), "batch sync");

    const auto ids = ids_of(d, n_q);
    std::vector<float> ref((size_t) n_q * H * D, 0.f);
    std::vector<float> qq(H * D), q0, q1, oo, h0, h1, comb;
    for (int qi = 0; qi < n_q; ++qi) {
        std::copy(d.q.begin() + (size_t) qi * H * D, d.q.begin() + (size_t) (qi + 1) * H * D, qq.begin());
        ref_project_q(qq, whost, q0, q1);
        ref_attn(qq, q0, q1, d.own, d.don, ids[qi], batch_start + qi, batch_start, C, sink, donor_after, oo, h0, h1);
        ref_combine(oo, h0, h1, qq, whost, comb);
        std::copy(comb.begin(), comb.end(), ref.begin() + (size_t) qi * H * D);
    }
    const double e = max_abs_diff(down(dout, ref.size()), ref);
    report(e < 1e-3, name, e);
    ck(cudaFree(dq), "free"); ck(cudaFree(dout), "free");
    ck(cudaFree(dids), "free"); ck(cudaFree(dsteps), "free");
}

void run_gated_bf16_case(const char* name, const k::QsaShapes& s, const W& whost, const W& wdev, CaseData& d,
                         int batch_start, int n_q, int64_t C, int64_t sink, bool donor_after, cudaStream_t st) {
    DevPool po, pd;
    po.upload(d.own);
    pd.upload(d.don);
    std::vector<uint16_t> q16((size_t) n_q * H * D), qf16((size_t) n_q * H * 2 * D);
    std::vector<float> q_ref((size_t) n_q * H * D), gate_ref((size_t) n_q * H * D);
    // Convert by taking the top 16 bits after round-to-nearest-even (positive/negative alike).
    auto to_bf16 = [](float f) -> uint16_t {
        uint32_t x;
        std::memcpy(&x, &f, 4);
        x += 0x7fffu + ((x >> 16) & 1u);
        return (uint16_t) (x >> 16);
    };
    for (size_t i = 0; i < q16.size(); ++i) {
        q16[i] = to_bf16(d.q[i]);
        q_ref[i] = k::f32_from_bf16(q16[i]);
    }
    for (size_t i = 0; i < qf16.size(); ++i) {
        qf16[i] = to_bf16(d.q_full[i]);
        const size_t row = i / (2 * D), col = i % (2 * D);
        if (col >= D) gate_ref[row * D + (col - D)] = k::f32_from_bf16(qf16[i]);
    }

    uint16_t* dq16 = dalloc<uint16_t>(q16.size());
    uint16_t* dqf16 = dalloc<uint16_t>(qf16.size());
    uint16_t* dout16 = dalloc<uint16_t>((size_t) n_q * H * D);
    int32_t* dids = dalloc<int32_t>(d.ids.size());
    int32_t* dsteps = dalloc<int32_t>(d.steps.size());
    up(dq16, q16); up(dqf16, qf16); up(dids, d.ids); up(dsteps, d.steps);

    const bool ok = k::lastkv_attn_batch_gated(dq16, dqf16, true, wdev, po.view, pd.view, dids, dsteps, d.cap, n_q,
                                               batch_start, C, sink, donor_after, s, dout16, st);
    ck(cudaStreamSynchronize(st), "gated sync");
    if (!ok) {
        report(false, name, 1.0);
        return;
    }

    const auto ids = ids_of(d, n_q);
    std::vector<float> ref((size_t) n_q * H * D, 0.f);
    std::vector<float> qq(H * D), q0, q1, oo, h0, h1, comb;
    for (int qi = 0; qi < n_q; ++qi) {
        std::copy(q_ref.begin() + (size_t) qi * H * D, q_ref.begin() + (size_t) (qi + 1) * H * D, qq.begin());
        ref_project_q(qq, whost, q0, q1);
        ref_attn(qq, q0, q1, d.own, d.don, ids[qi], batch_start + qi, batch_start, C, sink, donor_after, oo, h0, h1);
        ref_combine(oo, h0, h1, qq, whost, comb);
        for (int i = 0; i < H * D; ++i) {
            const float g = gate_ref[(size_t) qi * H * D + i];
            const float gated = comb[i] * (1.f / (1.f + std::exp(-g)));
            ref[(size_t) qi * H * D + i] = k::f32_from_f16(k::f16_from_f32(gated));
        }
    }
    const std::vector<uint16_t> got16 = down(dout16, (size_t) n_q * H * D);
    std::vector<float> got(got16.size());
    for (size_t i = 0; i < got16.size(); ++i) got[i] = k::f32_from_f16(got16[i]);
    const double e = max_abs_diff(got, ref);
    report(e < 2e-3, name, e, 2e-3);
    ck(cudaFree(dq16), "free"); ck(cudaFree(dqf16), "free"); ck(cudaFree(dout16), "free");
    ck(cudaFree(dids), "free"); ck(cudaFree(dsteps), "free");
}

}  // namespace

int main() {
    std::mt19937 rng(2027);
    k::QsaShapes s;
    s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.n_rot = 64;
    s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4; s.idx_top_k = 2048; s.page_size = 16;
    if (!k::lastkv_supported(s)) {
        std::printf("lastkv_supported rejected the geometry\n");
        return 1;
    }
    {
        k::QsaShapes bad = s;
        bad.n_head = 24;
        if (k::lastkv_supported(bad)) {
            std::printf("lastkv_supported accepted n_head=24\n");
            return 1;
        }
    }
    WeightBank wb;
    wb.build(rng);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    // 1. batches across the 2048 boundary: qpos 2000..2099, C=2048, sink 8, both donor_after flags
    for (bool after : {true, false}) {
        CaseData d = make_case(s, 16, 2048, 8, 2000, 100, after, rng, 32);
        const char* name = after ? "prompt C=2048 boundary donor_after=1" : "prompt C=2048 boundary donor_after=0";
        run_batch_case(name, s, wb.host, wb.dev, d, 2000, 100, 2048, 8, after, st);
    }
    // 2. small C: current-chunk ids older than the own window (clamped to own for donor_after=1, donor for 0)
    for (bool after : {true, false}) {
        CaseData d = make_case(s, 16, 64, 4, 2000, 100, after, rng, 32);
        const char* name = after ? "prompt C=64 clamp donor_after=1" : "prompt C=64 clamp donor_after=0";
        run_batch_case(name, s, wb.host, wb.dev, d, 2000, 100, 64, 4, after, st);
    }
    // 3. short context: every selected id is own, donor zone empty (donor_after both)
    for (bool after : {true, false}) {
        CaseData d = make_case(s, 16, 2048, 8, 0, 24, after, rng, 32);
        const char* name = after ? "prompt short-context all-own donor_after=1" : "prompt short-context all-own donor_after=0";
        run_batch_case(name, s, wb.host, wb.dev, d, 0, 24, 2048, 8, after, st);
    }
    {   // frozen host batch_start_pos (captured graph): the zone split must follow the device steps[kStepPos]
        CaseData d = make_case(s, 16, 64, 4, 2000, 16, true, rng, 32);
        run_batch_case("prompt zone split from steps (batch_start_pos frozen)", s, wb.host, wb.dev, d, 2000, 16, 64,
                       4, true, st, 0);
    }
    // 4. gated BF16 path used by the prefill (qa/qb + Qfb rows), a 12-query slice across the boundary
    {
        CaseData d = make_case(s, 16, 2048, 8, 2000, 12, true, rng, 32);
        run_gated_bf16_case("prompt gated BF16 donor_after=1", s, wb.host, wb.dev, d, 2000, 12, 2048, 8, true, st);
        run_gated_bf16_case("prompt gated BF16 donor_after=0", s, wb.host, wb.dev, d, 2000, 12, 2048, 8, false, st);
    }

    std::printf("%s\n", g_fail ? "qsa_lastkv_prompt_parity: FAIL" : "qsa_lastkv_prompt_parity: OK");
    return g_fail ? 1 : 0;
}
