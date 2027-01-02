// Parity test of the DeepSeek-V4.1 row norms: rms_norm_rows and hc_pre_rms_norm at the real width against a
// double-precision host reference, hc_pre_rms_norm against hc_pre (bitwise for the collapsed row), hc_post_pre_rms_norm
// against its steps (bitwise) and the double reference, independence from the window width and position, and a microbench.
#include "basalt/kernels/row_norm.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "test_util.hpp"

using namespace dstest;
using namespace basalt::models::deepseek41;

namespace {

constexpr int ND = 5120;
constexpr float kEps = 1e-6f;

std::vector<double> ref_norm(const float* x, const std::vector<float>& w) {
    double ss = 0;
    for (int d = 0; d < ND; ++d) ss += (double) x[d] * x[d];
    const double rs = 1.0 / std::sqrt(ss / ND + (double) kEps);
    std::vector<double> o(ND);
    for (int d = 0; d < ND; ++d) o[d] = (double) x[d] * rs * w[d];
    return o;
}

}  // namespace

int main() {
    Verdict v;
    const int Tmax = 9;
    auto x_h = randn((size_t) Tmax * ND, 1, 2.f, 0.3f);
    auto w_h = randn(ND, 2, 0.5f, 1.f);
    auto s_h = randn((size_t) Tmax * kHcMult * ND, 3);
    auto pre_h = randn((size_t) Tmax * kHcCoef, 4, 0.5f, 0.5f);
    Dev<float> x(x_h), w(w_h), s(s_h), pre(pre_h);

    // ---- rms_norm_rows vs the double reference
    Dev<float> out((size_t) Tmax * ND);
    rms_norm_rows(x.p, w.p, Tmax, ND, kEps, out.p, nullptr);
    auto got = out.down();
    double worst = 0;
    for (int t = 0; t < Tmax; ++t) {
        auto r = ref_norm(&x_h[(size_t) t * ND], w_h);
        Err e = compare(std::vector<float>(got.begin() + (size_t) t * ND, got.begin() + (size_t)(t + 1) * ND), r, 1e-3);
        worst = std::fmax(worst, e.max_rel);
    }
    std::printf("rms_norm_rows T=%d: max rel %.3g\n", Tmax, worst);
    v.expect(worst < 1e-5, "rms_norm_rows error");

    // ---- hc_pre_rms_norm: collapsed row bitwise equal to hc_pre, normed row vs the double reference
    Dev<float> cur((size_t) Tmax * ND), nrm((size_t) Tmax * ND), cur_ref((size_t) Tmax * ND);
    hc_pre_rms_norm(s.p, pre.p, kHcCoef, w.p, Tmax, ND, kEps, cur.p, nrm.p, nullptr);
    hc_pre(s.p, pre.p, kHcCoef, Tmax, ND, cur_ref.p, nullptr);
    auto cur_h = cur.down(), cur_r = cur_ref.down(), nrm_h = nrm.down();
    const bool same = !std::memcmp(cur_h.data(), cur_r.data(), cur_h.size() * 4);
    std::printf("hc_pre_rms_norm: collapsed row %s hc_pre\n", same ? "bitwise equal to" : "DIFFERS from");
    v.expect(same, "collapsed row differs from hc_pre");
    worst = 0;
    for (int t = 0; t < Tmax; ++t) {
        auto r = ref_norm(&cur_r[(size_t) t * ND], w_h);
        Err e = compare(std::vector<float>(nrm_h.begin() + (size_t) t * ND, nrm_h.begin() + (size_t)(t + 1) * ND), r, 1e-3);
        worst = std::fmax(worst, e.max_rel);
    }
    std::printf("hc_pre_rms_norm normed row: max rel %.3g\n", worst);
    v.expect(worst < 1e-5, "hc_pre_rms_norm error");

    // ---- hc_post_pre_rms_norm: the streams and the normed row bitwise those of hc_post and hc_pre_rms_norm, with and without the sum
    auto g_h = randn((size_t) Tmax * ND, 5), coef_h = randn((size_t) Tmax * kHcCoef, 6, 0.5f, 0.1f);
    Dev<float> g(g_h), coef(coef_h);
    auto f_h = x_h;
    for (size_t i = 0; i < f_h.size(); ++i) f_h[i] += g_h[i];
    Dev<float> f(f_h);
    bool fused = true;
    double abs_s = 0, rel_s = 0, abs_n = 0, rel_n = 0;
    for (const bool sum : {false, true}) {
        const auto run = [&](int start, int T, std::vector<float>& streams, std::vector<float>& normed) {
            const size_t at = (size_t) start * ND, ats = at * kHcMult;
            Dev<float> sd(std::vector<float>(s_h.begin() + ats, s_h.begin() + ats + (size_t) T * kHcMult * ND)), nd((size_t) T * ND);
            basalt::kernels::hc_post_pre_rms_norm(x.p + at, sum ? g.p + at : nullptr, sd.p, coef.p + (size_t) start * kHcCoef, kHcCoef,
                                                  w.p, T, ND, kEps, nd.p, nullptr);
            streams = sd.down();
            normed = nd.down();
        };
        Dev<float> want_s(s_h), want_n((size_t) Tmax * ND);
        hc_post(sum ? f.p : x.p, want_s.p, coef.p, kHcCoef, Tmax, ND, want_s.p, nullptr);
        hc_pre_rms_norm(want_s.p, coef.p, kHcCoef, w.p, Tmax, ND, kEps, nullptr, want_n.p, nullptr);
        std::vector<float> hs, hn, part_s, part_n;
        run(0, Tmax, hs, hn);
        const auto ws = want_s.down(), wn = want_n.down();
        fused = fused && !std::memcmp(ws.data(), hs.data(), ws.size() * sizeof(float)) && !std::memcmp(wn.data(), hn.data(), wn.size() * sizeof(float));
        for (int T : {1, 2, 4})
            for (int start : {0, 3, 5}) {
                run(start, T, part_s, part_n);
                fused = fused && !std::memcmp(part_s.data(), hs.data() + (size_t) start * kHcMult * ND, part_s.size() * sizeof(float)) &&
                        !std::memcmp(part_n.data(), hn.data() + (size_t) start * ND, part_n.size() * sizeof(float));
            }
        // the double reference
        for (int t = 0; t < Tmax; ++t) {
            const float* c = &coef_h[(size_t) t * kHcCoef];
            const float* sr = &s_h[(size_t) t * kHcMult * ND];
            std::vector<double> want((size_t) kHcMult * ND), row(ND);
            double ss = 0;
            for (int i = 0; i < ND; ++i) {
                const double fi = (double) x_h[(size_t) t * ND + i] + (sum ? (double) g_h[(size_t) t * ND + i] : 0.0);
                for (int d = 0; d < kHcMult; ++d) {
                    double o = fi * c[4 + d];
                    for (int m = 0; m < kHcMult; ++m) o += (double) sr[(size_t) m * ND + i] * c[8 + m * 4 + d];
                    want[(size_t) d * ND + i] = o;
                    row[i] += o * c[d];
                }
                ss += row[i] * row[i];
            }
            const double rs = 1.0 / std::sqrt(ss / ND + (double) kEps);
            for (int i = 0; i < ND; ++i) row[i] *= rs * w_h[i];
            const auto a = hs.begin() + (size_t) t * kHcMult * ND, b = hn.begin() + (size_t) t * ND;
            const Err es = compare(std::vector<float>(a, a + (size_t) kHcMult * ND), want, 1.0);
            const Err en = compare(std::vector<float>(b, b + ND), row, 1.0);
            abs_s = std::fmax(abs_s, es.max_abs); rel_s = std::fmax(rel_s, es.max_rel);
            abs_n = std::fmax(abs_n, en.max_abs); rel_n = std::fmax(rel_n, en.max_rel);
        }
    }
    std::printf("hc_post_pre_rms_norm: %s its steps, and its own shorter calls at other rows\n", fused ? "bitwise equal to" : "DIFFERS from");
    v.expect(fused, "hc_post_pre_rms_norm differs from its steps or depends on the call");
    std::printf("hc_post_pre_rms_norm against double: streams max abs %.3g, rel (over at least 1) %.3g; normed row %.3g, %.3g\n",
                abs_s, rel_s, abs_n, rel_n);
    v.expect(rel_s < 1e-5 && rel_n < 1e-5, "hc_post_pre_rms_norm error");

    // ---- window width and position independence: bitwise
    bool bitwise = true;
    for (int T : {1, 2, 4}) {
        for (int start : {0, 3, 5}) {
            Dev<float> o1((size_t) T * ND), o2((size_t) T * ND), c2((size_t) T * ND);
            rms_norm_rows(x.p + (size_t) start * ND, w.p, T, ND, kEps, o1.p, nullptr);
            hc_pre_rms_norm(s.p + (size_t) start * kHcMult * ND, pre.p + (size_t) start * kHcCoef, kHcCoef, w.p, T, ND, kEps,
                            c2.p, o2.p, nullptr);
            auto a = o1.down(), b = o2.down();
            hc_pre_rms_norm(s.p + (size_t) start * kHcMult * ND, pre.p + (size_t) start * kHcCoef, kHcCoef, w.p, T, ND, kEps,
                            nullptr, c2.p, nullptr);
            const auto only = c2.down();
            bitwise = bitwise && !std::memcmp(b.data(), only.data(), b.size() * sizeof(float));
            bitwise = bitwise && !std::memcmp(a.data(), got.data() + (size_t) start * ND, a.size() * 4);
            bitwise = bitwise && !std::memcmp(b.data(), nrm_h.data() + (size_t) start * ND, b.size() * 4);
        }
    }
    std::printf("window/position independence: %s\n", bitwise ? "bitwise identical" : "DIFFERS");
    v.expect(bitwise, "output depends on window width or position");

    // ---- microbench (the rows are L2-resident across calls)
    for (int T : {1, 4}) {
        char name[64];
        double us = bench_stream_us([&](void* st) { rms_norm_rows(x.p, w.p, T, ND, kEps, out.p, st); });
        std::snprintf(name, sizeof name, "rms_norm_rows T=%d", T);
        bench_line(name, us, (double) T * ND * 8 + ND * 4);
        us = bench_stream_us([&](void* st) { hc_pre_rms_norm(s.p, pre.p, kHcCoef, w.p, T, ND, kEps, cur.p, nrm.p, st); });
        std::snprintf(name, sizeof name, "hc_pre_rms_norm T=%d", T);
        bench_line(name, us, (double) T * ND * 4 * (kHcMult + 2) + ND * 4);
    }
    // a prompt chunk's rows, past the L2: the fused kernel and the two steps it replaces (the sum of f and g is left out of the steps)
    {
        constexpr int T = 2048;
        Dev<float> bs((size_t) T * kHcMult * ND), bf((size_t) T * ND), bg((size_t) T * ND), bc((size_t) T * kHcCoef), bn((size_t) T * ND);
        for (auto* d : {&bs, &bf, &bg, &bc}) check(cudaMemset(d->p, 0, d->n * sizeof(float)), "zero");
        double us = bench_stream_us([&](void* st) {
            hc_post(bf.p, bs.p, bc.p, kHcCoef, T, ND, bs.p, st);
            hc_pre_rms_norm(bs.p, bc.p, kHcCoef, w.p, T, ND, kEps, nullptr, bn.p, st);
        }, 100);
        bench_line("hc_post + hc_pre_rms_norm T=2048", us, (double) T * ND * 4 * (3 * kHcMult + 2));
        us = bench_stream_us([&](void* st) {
            basalt::kernels::hc_post_pre_rms_norm(bf.p, bg.p, bs.p, bc.p, kHcCoef, w.p, T, ND, kEps, bn.p, st);
        }, 100);
        bench_line("hc_post_pre_rms_norm T=2048", us, (double) T * ND * 4 * (2 * kHcMult + 3));
    }
    std::printf(v.failures ? "norm_parity: FAILED\n" : "norm_parity: ok\n");
    return v.failures ? 1 : 0;
}
