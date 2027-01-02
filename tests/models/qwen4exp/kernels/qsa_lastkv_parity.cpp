// tests/models/qwen4exp/kernels/qsa_lastkv_parity.cpp - lastkv_project_q / lastkv_attn_step / lastkv_combine
// against a straightforward CPU double reference, on random synthetic pools, weights, positions and ids.
//   qsa_lastkv_parity
//
// Math mirrored from D:/xsw-labs/lastkv/ref/lastkv_ref.py (xhdual_project_q / xhdual_project_o) and the
// production combine order (joint-softmax normalization of out_own/out_h0/out_h1, then mv_hi + bounded dyno).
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
    std::printf("%-44s max abs err %.3e  %s\n", name, max_err, ok ? "ok" : "FAIL");
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

// ---------------------------------------------------------------------------
// Weights (host vectors + zero-copy views for host ref and device kernel)
// ---------------------------------------------------------------------------
struct WeightBank {
    std::vector<float> mk_nope_hi, mk_nope_lo, mk_rope_a_hi, mk_rope_b_hi, mk_rope_a_lo, mk_rope_b_lo;
    std::vector<float> mv_hi, mv_lo, dynq_w1, dynq_w2, dynq_w3, dyno_w1, dyno_wq, dyno_w2;
    std::vector<float> alpha_k{0.1f, -0.1f}, alpha_v{0.1f, -0.1f}, alpha_idx{0.0f};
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
        mk_nope_lo = rnd(384 * 384, 1.f / std::sqrt(384.f), rng);
        mk_rope_a_hi = rnd(2 * 2 * 32, 0.5f, rng);
        mk_rope_b_hi = rnd(2 * 2 * 32, 0.5f, rng);
        mk_rope_a_lo = rnd(2 * 2 * 32, 0.5f, rng);
        mk_rope_b_lo = rnd(2 * 2 * 32, 0.5f, rng);
        mv_hi = rnd(512 * 512, 1.f / std::sqrt(512.f), rng);
        mv_lo = rnd(512 * 512, 1.f / std::sqrt(512.f), rng);
        dynq_w1 = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dynq_w3 = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dynq_w2 = rnd(16 * 128 * 384, 1.f / std::sqrt(128.f), rng);
        dyno_w1 = rnd(16 * 512 * 128, 1.f / std::sqrt(512.f), rng);
        dyno_wq = rnd(16 * 192 * 128, 1.f / std::sqrt(192.f), rng);
        dyno_w2 = rnd(16 * 128 * 256, 1.f / std::sqrt(128.f), rng);

        host.alpha_k = alpha_k.data(); host.alpha_v = alpha_v.data(); host.alpha_idx = alpha_idx.data();
        host.mk_nope_hi = mk_nope_hi.data(); host.mk_nope_lo = mk_nope_lo.data();
        host.mk_rope_a_hi = mk_rope_a_hi.data(); host.mk_rope_b_hi = mk_rope_b_hi.data();
        host.mk_rope_a_lo = mk_rope_a_lo.data(); host.mk_rope_b_lo = mk_rope_b_lo.data();
        host.mv_hi = mv_hi.data(); host.mv_lo = mv_lo.data();
        host.dynq_w1 = dynq_w1.data(); host.dynq_w2 = dynq_w2.data(); host.dynq_w3 = dynq_w3.data();
        host.dyno_w1 = dyno_w1.data(); host.dyno_wq = dyno_wq.data(); host.dyno_w2 = dyno_w2.data();

        dev.alpha_k = host.alpha_k; dev.alpha_v = host.alpha_v; dev.alpha_idx = host.alpha_idx;
        upload(mk_nope_hi, dev.mk_nope_hi); upload(mk_nope_lo, dev.mk_nope_lo);
        upload(mk_rope_a_hi, dev.mk_rope_a_hi); upload(mk_rope_b_hi, dev.mk_rope_b_hi);
        upload(mk_rope_a_lo, dev.mk_rope_a_lo); upload(mk_rope_b_lo, dev.mk_rope_b_lo);
        upload(mv_hi, dev.mv_hi); upload(mv_lo, dev.mv_lo);
        upload(dynq_w1, dev.dynq_w1); upload(dynq_w2, dev.dynq_w2); upload(dynq_w3, dev.dynq_w3);
        upload(dyno_w1, dev.dyno_w1); upload(dyno_wq, dev.dyno_wq); upload(dyno_w2, dev.dyno_w2);
    }
};

// ---------------------------------------------------------------------------
// CPU reference (double compute, exact fp16 bits)
// ---------------------------------------------------------------------------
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
    std::vector<uint16_t> k, v;   // [page][kv_head][ps][D]
    std::vector<int32_t> table;   // permuted logical -> physical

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
              const HostPool& own, const HostPool& don, const std::vector<int32_t>& ids, int pos, int64_t C,
              int64_t sink, std::vector<float>& out_own, std::vector<float>& out_h0, std::vector<float>& out_h1) {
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
            const bool is_own = (double) id >= own_start || (double) id < (double) sink;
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
            out[head * D + d] =
                (float) ((double) out_own[head * D + d] + olin[d] + std::tanh(dq) * rms_ol);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(2027);
    std::normal_distribution<float> nd(0.f, 1.f);
    const k::QsaShapes s = [] {
        k::QsaShapes x;
        x.n_head = 16; x.n_head_kv = 2; x.head_dim = 256; x.n_rot = 64;
        x.idx_n_head = 4; x.idx_dim = 128; x.idx_block = 4; x.idx_top_k = 2048; x.page_size = 4;
        return x;
    }();

    if (!k::lastkv_supported(s)) {
        std::printf("lastkv_supported rejected the lastkv geometry\n");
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
    const W& w = wb.host;

    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    // qcur and project_q
    std::vector<float> hqcur(H * D);
    for (auto& x : hqcur) x = nd(rng);
    std::vector<float> ref_q0, ref_q1;
    ref_project_q(hqcur, w, ref_q0, ref_q1);
    {
        float *dq = dalloc<float>(H * D), *dq0 = dalloc<float>(H * D), *dq1 = dalloc<float>(H * D);
        up(dq, hqcur);
        k::lastkv_project_q(dq, wb.dev, dq0, dq1, st);
        ck(cudaStreamSynchronize(st), "project sync");
        const double e0 = max_abs_diff(down(dq0, H * D), ref_q0);
        const double e1 = max_abs_diff(down(dq1, H * D), ref_q1);
        report(std::max(e0, e1) < 1e-3, "project_q (q_hi0, q_hi1)", std::max(e0, e1));
        ck(cudaFree(dq), "free"); ck(cudaFree(dq0), "free"); ck(cudaFree(dq1), "free");
    }

    // attention cases (isolated: attn gets the CPU-reference projected queries)
    auto run_attn_case = [&](const char* name, int ps, int64_t C, int64_t sink, int pos,
                             const std::vector<int32_t>& ids, int host_pos = -1) {
        auto max_id = *std::max_element(ids.begin(), ids.end());
        const int pages = (int) (max_id / ps) + 1;
        std::mt19937 prng(rng());
        const HostPool own = make_pool(pages, ps, prng, 0.6f);
        const HostPool don = make_pool(pages, ps, prng, 0.6f);
        DevPool down_own, down_don;
        down_own.upload(own);
        down_don.upload(don);

        // padded ids buffer: kernel must use the count from step[kStepWidth], not the capacity
        const int64_t cap = (int64_t) ids.size() + 8;
        std::vector<int32_t> hids(cap, 12345);
        for (size_t i = 0; i < ids.size(); ++i) hids[i] = ids[i];
        int32_t* dids = dalloc<int32_t>(cap);
        up(dids, hids);
        int32_t hstep[k::kStepCount];
        k::qsa_step_fill(hstep, pos, s);
        hstep[k::kStepWidth] = (int32_t) ids.size();
        int32_t* dstep = dalloc<int32_t>(k::kStepCount);
        up(dstep, std::vector<int32_t>(hstep, hstep + k::kStepCount));

        float *dq = dalloc<float>(H * D), *dq0 = dalloc<float>(H * D), *dq1 = dalloc<float>(H * D);
        float *doo = dalloc<float>(H * D), *doh0 = dalloc<float>(H * D), *doh1 = dalloc<float>(H * D);
        up(dq, hqcur); up(dq0, ref_q0); up(dq1, ref_q1);

        k::QsaShapes cs = s; cs.page_size = ps;
        const int32_t passed_pos = host_pos < 0 ? pos : (int32_t) host_pos;
        k::lastkv_attn_step(dq, dq0, dq1, down_own.view, down_don.view, dids, dstep, cap, passed_pos, C, sink, cs,
                            doo, doh0, doh1, st);
        ck(cudaStreamSynchronize(st), "attn sync");

        std::vector<float> roo, rh0, rh1;
        ref_attn(hqcur, ref_q0, ref_q1, own, don, ids, pos, C, sink, roo, rh0, rh1);
        const double e0 = max_abs_diff(down(doo, H * D), roo);
        const double e1 = max_abs_diff(down(doh0, H * D), rh0);
        const double e2 = max_abs_diff(down(doh1, H * D), rh1);
        const double em = std::max(e0, std::max(e1, e2));
        report(em < 1e-3, name, em);
        (void) down_own; (void) down_don;
    };

    {   // pos < C: short-context bypass, every selected id is own, donor zone empty
        run_attn_case("attn short-context bypass (pos<C)", 4, 16, 3, 10, {0, 2, 5, 7, 9, 10});
    }
    {   // both zones + sink tokens, permuted page table
        std::vector<int32_t> ids;
        for (int j = 0; j <= 40; ++j) ids.push_back(j);
        run_attn_case("attn two-zone + sink (C=16,sink=4)", 4, 16, 4, 40, ids);
    }
    {   // own-zone-only selection while pos >= C: donor empty, out_h0/h1 stay zero
        std::vector<int32_t> ids = {0, 1, 2, 3, 25, 30, 37, 39, 40};
        run_attn_case("attn empty donor (pos>=C)", 4, 16, 4, 40, ids);
    }
    {   // no sink: window boundary is exactly pos-C+1
        std::vector<int32_t> ids;
        for (int j = 0; j <= 30; ++j) ids.push_back(j);
        run_attn_case("attn no sink (C=16,sink=0)", 4, 16, 0, 30, ids);
    }
    {   // page_size = 1 variant of the two-zone case
        std::vector<int32_t> ids;
        for (int j = 0; j <= 40; j += 2) ids.push_back(j);
        run_attn_case("attn two-zone page_size=1", 1, 16, 4, 40, ids);
    }
    {   // frozen host scalar pos (captured single-token graph): zone split must follow step[kStepPos]
        std::vector<int32_t> ids;
        for (int j = 0; j <= 40; ++j) ids.push_back(j);
        run_attn_case("attn zone split from step[kStepPos] (host pos frozen)", 4, 16, 4, 40, ids, 0);
        run_attn_case("attn zone split from step[kStepPos] (host pos offset)", 4, 16, 4, 40, ids, 1000);
    }

    // combine (isolated, random operands)
    {
        std::vector<float> hoo(H * D), hh0(H * D), hh1(H * D);
        for (auto& x : hoo) x = nd(rng) * 0.5f;
        for (auto& x : hh0) x = nd(rng) * 0.5f;
        for (auto& x : hh1) x = nd(rng) * 0.5f;
        std::vector<float> ref_out;
        ref_combine(hoo, hh0, hh1, hqcur, w, ref_out);
        float *doo = dalloc<float>(H * D), *dh0 = dalloc<float>(H * D), *dh1 = dalloc<float>(H * D);
        float *dq = dalloc<float>(H * D), *dout = dalloc<float>(H * D);
        up(doo, hoo); up(dh0, hh0); up(dh1, hh1); up(dq, hqcur);
        k::lastkv_combine(doo, dh0, dh1, dq, wb.dev, dout, st);
        ck(cudaStreamSynchronize(st), "combine sync");
        const double e = max_abs_diff(down(dout, H * D), ref_out);
        report(e < 1e-3, "combine (mv_hi + bounded dyno)", e);
    }

    // end to end: project_q -> attn -> combine vs the CPU chain
    {
        const int ps = 4, pos = 40;
        const int64_t C = 16, sink = 4;
        std::vector<int32_t> ids;
        for (int j = 0; j <= 40; ++j) ids.push_back(j);
        const int pages = (pos / ps) + 1;
        std::mt19937 prng(rng());
        const HostPool own = make_pool(pages, ps, prng, 0.6f);
        const HostPool don = make_pool(pages, ps, prng, 0.6f);
        DevPool dpo, dpd;
        dpo.upload(own); dpd.upload(don);
        int32_t* dids = dalloc<int32_t>(ids.size() + 4);
        std::vector<int32_t> hids = ids;
        hids.resize(ids.size() + 4, 0);
        up(dids, hids);
        int32_t hstep[k::kStepCount];
        k::qsa_step_fill(hstep, pos, s);
        hstep[k::kStepWidth] = (int32_t) ids.size();
        int32_t* dstep = dalloc<int32_t>(k::kStepCount);
        up(dstep, std::vector<int32_t>(hstep, hstep + k::kStepCount));

        std::vector<float> ref_oo, ref_h0, ref_h1, ref_out;
        ref_attn(hqcur, ref_q0, ref_q1, own, don, ids, pos, C, sink, ref_oo, ref_h0, ref_h1);
        ref_combine(ref_oo, ref_h0, ref_h1, hqcur, w, ref_out);

        float *dq = dalloc<float>(H * D), *dq0 = dalloc<float>(H * D), *dq1 = dalloc<float>(H * D);
        float *doo = dalloc<float>(H * D), *dh0 = dalloc<float>(H * D), *dh1 = dalloc<float>(H * D);
        float *dout = dalloc<float>(H * D);
        up(dq, hqcur);
        k::lastkv_project_q(dq, wb.dev, dq0, dq1, st);
        k::lastkv_attn_step(dq, dq0, dq1, dpo.view, dpd.view, dids, dstep, (int64_t) ids.size() + 4, pos, C, sink,
                            s, doo, dh0, dh1, st);
        k::lastkv_combine(doo, dh0, dh1, dq, wb.dev, dout, st);
        ck(cudaStreamSynchronize(st), "e2e sync");
        const double e = max_abs_diff(down(dout, H * D), ref_out);
        report(e < 1e-3, "end-to-end project_q+attn+combine", e);
    }

    // Optional single-token kernel timing: LASTKV_BENCH=1
    if (std::getenv("LASTKV_BENCH") != nullptr) {
        const int width = 2048, ps = 4;
        const int64_t C = 16, sink = 4;
        const int pages = (width + ps - 1) / ps + 2;
        const HostPool own = make_pool(pages, ps, rng, 0.6f);
        const HostPool don = make_pool(pages, ps, rng, 0.6f);
        DevPool dpo, dpd;
        dpo.upload(own); dpd.upload(don);
        std::vector<int32_t> hids(width);
        for (int j = 0; j < width; ++j) hids[j] = j;
        int32_t hstep[k::kStepCount];
        k::qsa_step_fill(hstep, width - 1, s);
        hstep[k::kStepWidth] = width;
        float *dq = dalloc<float>(H * D), *dq0 = dalloc<float>(H * D), *dq1 = dalloc<float>(H * D);
        float *doo = dalloc<float>(H * D), *dh0 = dalloc<float>(H * D), *dh1 = dalloc<float>(H * D);
        float *dout = dalloc<float>(H * D);
        int32_t* dids = dalloc<int32_t>(width);
        int32_t* dstep = dalloc<int32_t>(k::kStepCount);
        up(dq, hqcur); up(dids, hids); up(dstep, std::vector<int32_t>(hstep, hstep + k::kStepCount));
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
        const float tp = time_ms([&] { k::lastkv_project_q(dq, wb.dev, dq0, dq1, st); }, 20);
        const float ta = time_ms([&] {
            k::lastkv_attn_step(dq, dq0, dq1, dpo.view, dpd.view, dids, dstep, width, width - 1, C, sink, s, doo,
                                dh0, dh1, st);
        }, 20);
        const float tc = time_ms([&] { k::lastkv_combine(doo, dh0, dh1, dq, wb.dev, dout, st); }, 20);
        std::printf("bench decode width=%d: project %.3f ms  attn %.3f ms  combine %.3f ms  layer total %.3f ms\n",
                    width, tp, ta, tc, tp + ta + tc);
        ck(cudaEventDestroy(ev0), "evd0"); ck(cudaEventDestroy(ev1), "evd1");
    }

    std::printf("%s\n", g_fail ? "qsa_lastkv_parity: FAIL" : "qsa_lastkv_parity: OK");
    return g_fail ? 1 : 0;
}
