// tests/models/museglimmer/vision_kernels_test.cpp - the vision tower's position resampling and its video pool against host
// references, on non-square patch grids, without a pack: launch_embed reads the position table at the reference's
// coordinates (a window-order permutation of the rows, a gh != gw grid, and the transposed reading differs), and
// launch_post_pool_shuffle's LayerNorm, pool x pool average and 2 x 2 shuffle land each value in its place within one bf16
// step of a double reference. Exits 77 without a GPU.
#include "models/museglimmer/vision/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::museglimmer::vision;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

#define CU(x)                                                                                  \
    do {                                                                                       \
        if ((x) != cudaSuccess) {                                                              \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(cudaGetLastError()));          \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CU(cudaMalloc(&d, h.size() * sizeof(T)));
    CU(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <class T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    CU(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// grid_sample's bilinear taps (align_corners false, zero padding) of output index i of `size` over a table side of `side`
void taps(int i, int size, int side, int t[2], double w[2]) {
    const double src = ((double) i + 0.5) * side / size - 0.5, fl = std::floor(src);
    for (int o = 0; o < 2; ++o) {
        const int raw = (int) fl + o;
        w[o] = std::max(1.0 - std::fabs(src - fl - o), 0.0) * (raw >= 0 && raw <= side - 1 ? 1.0 : 0.0);
        t[o] = std::min(std::max(raw, 0), side - 1);
    }
}

void layernorm(std::vector<double>& row, const std::vector<float>& w, const std::vector<float>& b, double eps) {
    const size_t W = row.size();
    double mean = 0, var = 0;
    for (double v : row) mean += v;
    mean /= (double) W;
    for (double v : row) var += (v - mean) * (v - mean);
    const double inv = 1.0 / std::sqrt(var / (double) W + eps);
    for (size_t c = 0; c < W; ++c) row[c] = (row[c] - mean) * inv * w[c] + b[c];
}

// The reference's position row for raster patch r of a gh x gw frame. HF's MuseGlimmerVisionEmbeddings passes the grid as
// (t, w, h) to its interpolation helper, so raster index r reads table row (r / gh) resampled over gw and column (r % gh)
// over gh; `transposed` is the other reading (row r / gw over gh, column r % gw over gw).
std::vector<double> position(const std::vector<float>& table, int grid, int W, int gh, int gw, int r, bool transposed) {
    int ta[2], tb[2];
    double wa[2], wb[2];
    if (!transposed) {
        taps(r / gh, gw, grid, ta, wa);
        taps(r % gh, gh, grid, tb, wb);
    } else {
        taps(r / gw, gh, grid, ta, wa);
        taps(r % gw, gw, grid, tb, wb);
    }
    std::vector<double> p(W, 0.0);
    for (int u = 0; u < 2; ++u)
        for (int v = 0; v < 2; ++v)
            for (int c = 0; c < W; ++c) p[c] += (double) table[((size_t) ta[u] * grid + tb[v]) * W + c] * (wa[u] * wb[v]);
    return p;
}

void embed_case(int gh, int gw) {
    constexpr int grid = 32, W = 96;
    constexpr float eps = 1e-6f;
    const int n = gh * gw;
    std::mt19937 rng(11u + (unsigned) (gh * 64 + gw));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> e((size_t) n * W), table((size_t) grid * grid * W), w(W), b(W);
    for (float& v : e) v = 0.1f * nd(rng);
    for (float& v : table) v = nd(rng);
    for (float& v : w) v = 1.f + 0.1f * nd(rng);
    for (float& v : b) v = 0.1f * nd(rng);
    std::vector<int32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);   // rows in some window order, each naming its raster patch
    float *de = upload(e), *dt = upload(table), *dw = upload(w), *db = upload(b), *dx = nullptr;
    int32_t* dord = upload(order);
    CU(cudaMalloc(&dx, (size_t) n * W * 4));
    launch_embed(de, dord, dt, grid, dw, db, dx, n, W, gh, gw, eps, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<float> x = download(dx, (size_t) n * W);
    double worst = 0, worst_other = 0;
    for (int i = 0; i < n; ++i) {
        const int r = order[i];
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> row = position(table, grid, W, gh, gw, r, pass == 1);
            for (int c = 0; c < W; ++c) row[c] += e[(size_t) r * W + c];
            layernorm(row, w, b, eps);
            for (int c = 0; c < W; ++c) {
                const double d = std::fabs(row[c] - (double) x[(size_t) i * W + c]);
                (pass == 0 ? worst : worst_other) = std::max(pass == 0 ? worst : worst_other, d);
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "position rows of a %d x %d grid in window order: max |diff| %.2e from the reference's reading",
                  gh, gw, worst);
    check(worst < 1e-4, what);
    std::snprintf(what, sizeof what, "the transposed reading is %.2e away, so the test tells the two apart", worst_other);
    if (gh != gw) check(worst_other > 1e-2, what);
    cudaFree(de), cudaFree(dt), cudaFree(dw), cudaFree(db), cudaFree(dx), cudaFree(dord);
}

void pool_case(int gh, int gw, int pool) {
    constexpr int W = 160;
    constexpr float eps = 1e-6f;
    const int n = gh * gw, ph = gh / pool, pw = gw / pool, cells = ph * pw / 4;
    std::mt19937 rng(7u + (unsigned) (gh * 64 + gw * 4 + pool));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) n * W), w(W), b(W);
    for (float& v : x) v = 2.f * nd(rng) + 0.5f;
    for (float& v : w) v = 1.f + 0.2f * nd(rng);
    for (float& v : b) v = 0.2f * nd(rng);
    std::vector<int32_t> at(n);   // raster patch r's row in the window order
    std::iota(at.begin(), at.end(), 0);
    std::shuffle(at.begin(), at.end(), rng);
    float *dx = upload(x), *dw = upload(w), *db = upload(b);
    int32_t* dat = upload(at);
    uint16_t* dy = nullptr;
    CU(cudaMalloc(&dy, (size_t) cells * 4 * W * 2));
    CU(cudaMemset(dy, 0xff, (size_t) cells * 4 * W * 2));
    launch_post_pool_shuffle(dx, dat, dw, db, gh, gw, pool, W, eps, dy, nullptr);
    CU(cudaDeviceSynchronize());
    const std::vector<uint16_t> y = download(dy, (size_t) cells * 4 * W);
    size_t exact = 0, bad = 0;
    for (int pr = 0; pr < ph; ++pr)
        for (int pc = 0; pc < pw; ++pc) {
            std::vector<double> acc(W, 0.0);
            for (int dy = 0; dy < pool; ++dy)
                for (int dx = 0; dx < pool; ++dx) {
                    const int r = (pr * pool + dy) * gw + pc * pool + dx;
                    std::vector<double> row(x.begin() + (size_t) at[r] * W, x.begin() + (size_t) (at[r] + 1) * W);
                    layernorm(row, w, b, eps);
                    for (int c = 0; c < W; ++c) acc[c] += row[c];
                }
            const int m = (pr / 2) * (pw / 2) + pc / 2, q = (pr % 2) * 2 + pc % 2;
            for (int c = 0; c < W; ++c) {
                const double ref = acc[c] / (pool * pool);
                const float got = bf16_to_float(y[(size_t) m * 4 * W + (size_t) c * 4 + q]);
                const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref), 1e-30)) - 7);   // one bf16 step at ref
                if (std::fabs(got - ref) <= 0.5 * step) ++exact;
                else if (!(std::fabs(got - ref) <= step)) ++bad;   // NaN fails too
            }
        }
    char what[200];
    std::snprintf(what, sizeof what,
                  "%d x %d grid, pool %d: %d merged rows of 4 x %d, every value in its place within one bf16 step of the double "
                  "reference (%zu of %zu rounded to nearest)",
                  gh, gw, pool, cells, W, exact, (size_t) cells * 4 * W);
    check(bad == 0, what);
    cudaFree(dx), cudaFree(dw), cudaFree(db), cudaFree(dat), cudaFree(dy);
}

// The int8 rows the encoder rounds a LayerNorm row and a plain row into, against the exact rounding: the row's largest
// magnitude / 127 as the scale, each code the nearest one clamped to +-127; and the product of that row against an int8
// matrix, within the rounding of the double one.
void i8_case(int rows, int W) {
    constexpr float eps = 1e-6f;
    std::mt19937 rng(23u + (unsigned) (rows * 64 + W));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) rows * W), w(W), b(W), bias(W);
    for (float& v : x) v = 2.f * nd(rng) + 0.25f;
    for (float& v : w) v = 1.f + 0.15f * nd(rng);
    for (float& v : b) v = 0.2f * nd(rng);
    for (float& v : bias) v = 0.1f * nd(rng);
    float *dx = upload(x), *dw = upload(w), *db = upload(b), *dbias = upload(bias);
    const size_t plane = basalt::prefill::i8::plane_bytes(rows, W);
    uint8_t* dact = nullptr;
    CU(cudaMalloc(&dact, plane));
    for (int kind = 0; kind < 2; ++kind) {
        if (kind == 0) launch_ln_i8(dx, dw, db, rows, W, eps, dact, nullptr);
        else launch_i8(dx, dbias, true, rows, W, W, dact, nullptr);
        CU(cudaDeviceSynchronize());
        std::vector<uint8_t> h(plane);
        CU(cudaMemcpy(h.data(), dact, plane, cudaMemcpyDeviceToHost));
        const size_t at = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact, rows, W) - dact);
        std::vector<float> sc((size_t) rows);
        std::memcpy(sc.data(), h.data() + at, sc.size() * 4);
        double worst = 0, scale_err = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<double> v(W);
            double mean = 0, var = 0;
            if (kind == 0) {
                for (int c = 0; c < W; ++c) mean += x[(size_t) r * W + c];
                mean /= W;
                for (int c = 0; c < W; ++c) var += (x[(size_t) r * W + c] - mean) * (x[(size_t) r * W + c] - mean);
            }
            const double inv = kind == 0 ? 1.0 / std::sqrt(var / W + eps) : 1.0;
            double amax = 0;
            for (int c = 0; c < W; ++c) {
                double t = kind == 0 ? (x[(size_t) r * W + c] - mean) * inv * w[(size_t) c] + b[(size_t) c]
                                     : x[(size_t) r * W + c] + bias[(size_t) c];
                if (kind == 1) t = 0.5 * t * (1.0 + std::erf(t / std::sqrt(2.0)));
                v[(size_t) c] = t;
                amax = std::max(amax, std::fabs(t));
            }
            const double s = amax / 127.0;
            // a NaN scale would slip past std::max: reject it before the reduction
            if (!std::isfinite(sc[(size_t) r])) scale_err = INFINITY;
            else scale_err = std::max(scale_err, s > 0 ? std::fabs((double) sc[(size_t) r] - s) / s : std::fabs((double) sc[(size_t) r]));
            for (int c = 0; c < W; ++c) {
                const double q = s > 0 ? v[(size_t) c] / s : 0;
                const double got = (double) ((const int8_t*) h.data())[(size_t) r * W + c];
                worst = std::max(worst, std::fabs(got - q));
            }
        }
        char what[200];
        std::snprintf(what, sizeof what,
                      "%s rows of %d: codes within %.4f of the exact nearest, scale rel error %.1e",
                      kind == 0 ? "LayerNorm int8" : "biased GELU int8", W, worst, scale_err);
        check(worst <= 0.5 + 5e-4 && scale_err <= 1e-4, what);
    }
    // the product of those rows against an int8 matrix, against the same product in double
    const int out_rows = 128;
    std::vector<int8_t> codes((size_t) out_rows * W);
    std::vector<float> mscale((size_t) out_rows);
    std::vector<float> mat((size_t) out_rows * W);
    for (float& v : mat) v = nd(rng);
    for (int r = 0; r < out_rows; ++r) {
        double amax = 0;
        for (int c = 0; c < W; ++c) amax = std::max(amax, (double) std::fabs(mat[(size_t) r * W + c]));
        const double s = amax / 127.0;
        mscale[(size_t) r] = (float) s;
        for (int c = 0; c < W; ++c)
            codes[(size_t) r * W + c] = (int8_t) std::max(-127.0, std::min(127.0, std::rint(mat[(size_t) r * W + c] / s)));
    }
    std::vector<float> y((size_t) rows * out_rows);
    auto run = [&](const std::vector<int8_t>& dm, const std::vector<float>& sm) {
        uint8_t* dp = nullptr;
        CU(cudaMalloc(&dp, basalt::prefill::i8::plane_bytes(out_rows, W)));
        CU(cudaMemcpy(dp, dm.data(), (size_t) out_rows * W, cudaMemcpyHostToDevice));
        float* ds = basalt::prefill::i8::plane_scales(dp, out_rows, W);
        CU(cudaMemcpy(ds, sm.data(), sm.size() * 4, cudaMemcpyHostToDevice));
        launch_ln_i8(dx, dw, db, rows, W, eps, dact, nullptr);
        float* dy = nullptr;
        CU(cudaMalloc(&dy, (size_t) rows * out_rows * 4));
        const basalt::prefill::i8::Segment seg{(const int8_t*) dp, out_rows, dy, out_rows, ds};
        basalt::prefill::i8::gemm_segmented(&seg, 1, W, dact, rows, basalt::prefill::i8::Epilogue::Store, nullptr);
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        cudaFree(dp), cudaFree(dy);
    };
    // reference: round the LayerNorm rows on the host the same way and sum in double
    std::vector<int8_t> act((size_t) rows * W);
    std::vector<float> asc((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        std::vector<double> v(W);
        double mean = 0, var = 0;
        for (int c = 0; c < W; ++c) mean += x[(size_t) r * W + c];
        mean /= W;
        for (int c = 0; c < W; ++c) var += (x[(size_t) r * W + c] - mean) * (x[(size_t) r * W + c] - mean);
        const double inv = 1.0 / std::sqrt(var / W + eps);
        double amax = 0;
        for (int c = 0; c < W; ++c) {
            v[(size_t) c] = (x[(size_t) r * W + c] - mean) * inv * w[(size_t) c] + b[(size_t) c];
            amax = std::max(amax, std::fabs(v[(size_t) c]));
        }
        const double s = amax / 127.0;
        asc[(size_t) r] = (float) s;
        for (int c = 0; c < W; ++c) act[(size_t) r * W + c] = (int8_t) std::max(-127.0, std::min(127.0, std::rint(v[(size_t) c] / s)));
    }
    std::vector<double> ref((size_t) rows * out_rows);
    for (int t = 0; t < rows; ++t)
        for (int r = 0; r < out_rows; ++r) {
            double sum = 0;
            for (int c = 0; c < W; ++c) sum += (double) act[(size_t) t * W + c] * (double) codes[(size_t) r * W + c];
            ref[(size_t) t * out_rows + r] = sum * (double) asc[(size_t) t] * (double) mscale[(size_t) r];
        }
    run(codes, mscale);
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = y[i] - ref[i];
        e2 += d * d, r2 += ref[i] * ref[i];
    }
    const double rel = std::sqrt(e2 / y.size()) / std::sqrt(r2 / y.size());
    char what[200];
    std::snprintf(what, sizeof what, "int8 product %d x %d against the double one: rms %.2e of the exact product's", rows, out_rows,
                  rel);
    check(rel < 1.5e-2, what);
    cudaFree(dx), cudaFree(dw), cudaFree(db), cudaFree(dbias), cudaFree(dact);
}

// Vision-shape int8 products at the encoder's widths and chunk sizes: the QKV projection (3 * 1536 rows of 1536), the MLP
// up/down (8960 and 1536 widths) at a GEMV column count (<= kGemvMaxT) and at GEMM column counts above it, full and
// partial 2048-row chunks (the encoder's kChunk).  Every output is checked against the exact double sum of the codes the
// device wrote, all finite; the same input row moved between positions gives the same codes, scale and product bits.
void i8_gemm_case(int rows, int outn, int T, std::mt19937& g) {
    constexpr float eps = 1e-6f;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * rows), mat((size_t) outn * rows), lnw(rows), lnb(rows);
    for (float& v : x) v = 2.f * nd(g) + 0.25f;
    for (float& v : mat) v = nd(g);
    for (float& v : lnw) v = 1.f + 0.15f * nd(g);
    for (float& v : lnb) v = 0.2f * nd(g);
    std::vector<int8_t> wc((size_t) outn * rows);
    std::vector<float> ws((size_t) outn);
    for (int r = 0; r < outn; ++r) {
        double amax = 0;
        for (int c = 0; c < rows; ++c) amax = std::max(amax, (double) std::fabs(mat[(size_t) r * rows + c]));
        const double s = amax / 127.0;
        ws[(size_t) r] = (float) s;
        for (int c = 0; c < rows; ++c)
            wc[(size_t) r * rows + c] = (int8_t) std::max(-127.0, std::min(127.0, std::rint(mat[(size_t) r * rows + c] / s)));
    }
    float *dx = upload(x), *dlw = upload(lnw), *dlb = upload(lnb);
    uint8_t* dact = nullptr;
    CU(cudaMalloc(&dact, basalt::prefill::i8::plane_bytes(T, rows)));
    uint8_t* dmat = nullptr;
    CU(cudaMalloc(&dmat, basalt::prefill::i8::plane_bytes(outn, rows)));
    CU(cudaMemcpy(dmat, wc.data(), wc.size(), cudaMemcpyHostToDevice));
    float* dmats = basalt::prefill::i8::plane_scales(dmat, outn, rows);
    CU(cudaMemcpy(dmats, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice));
    float* dy = nullptr;
    CU(cudaMalloc(&dy, (size_t) T * outn * 4));
    const basalt::prefill::i8::Segment seg{(const int8_t*) dmat, outn, dy, outn, dmats};
    const basalt::prefill::i8::Route rt = basalt::prefill::i8::route(&seg, 1, rows, T, basalt::prefill::i8::Epilogue::Store, 0);
    launch_ln_i8(dx, dlw, dlb, T, rows, eps, dact, nullptr);
    basalt::prefill::i8::gemm_segmented(&seg, 1, rows, dact, T, basalt::prefill::i8::Epilogue::Store, nullptr);
    CU(cudaDeviceSynchronize());
    std::vector<float> y((size_t) T * outn);
    CU(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    // the activation plane the device wrote (codes and scales), for the exact reference; also check the devicerows
    // against the host LayerNorm rounding within one code step
    std::vector<uint8_t> plane(basalt::prefill::i8::plane_bytes(T, rows));
    CU(cudaMemcpy(plane.data(), dact, plane.size(), cudaMemcpyDeviceToHost));
    const size_t sc_at = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact, T, rows) - dact);
    std::vector<int8_t> acodes((size_t) T * rows);
    std::memcpy(acodes.data(), plane.data(), acodes.size());
    std::vector<float> asc((size_t) T);
    std::memcpy(asc.data(), plane.data() + sc_at, asc.size() * 4);
    double code_err = 0, scale_err = 0;
    for (int t = 0; t < T; ++t) {
        double mean = 0, var = 0;
        for (int c = 0; c < rows; ++c) mean += x[(size_t) t * rows + c];
        mean /= rows;
        for (int c = 0; c < rows; ++c) var += (x[(size_t) t * rows + c] - mean) * (x[(size_t) t * rows + c] - mean);
        const double inv = 1.0 / std::sqrt(var / rows + eps);
        double amax = 0;
        for (int c = 0; c < rows; ++c) {
            const double v = (x[(size_t) t * rows + c] - mean) * inv * lnw[(size_t) c] + lnb[(size_t) c];
            amax = std::max(amax, std::fabs(v));
        }
        const double s = amax / 127.0;
        scale_err = std::max(scale_err, s > 0 ? std::fabs((double) asc[(size_t) t] - s) / s : std::fabs((double) asc[(size_t) t]));
        for (int c = 0; c < rows; ++c) {
            const double v = (x[(size_t) t * rows + c] - mean) * inv * lnw[(size_t) c] + lnb[(size_t) c];
            code_err = std::max(code_err, std::fabs((double) acodes[(size_t) t * rows + c] - v / s));
        }
    }
    check(code_err <= 0.5 + 5e-4 && scale_err <= 1e-4, "vision int8 product rows match the host LayerNorm rounding");
    std::vector<double> ref((size_t) T * outn);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < outn; ++r) {
            long long sum = 0;
            for (int c = 0; c < rows; ++c) sum += (long long) acodes[(size_t) t * rows + c] * (long long) wc[(size_t) r * rows + c];
            // the engine stores (float) sum * s_token * s_row (i8_gemm.cu's i8_value: two fp32 multiplies), so the
            // reference applies the same two single-precision multiplies to the exact int32 sum (each done in double,
            // exact for two fp32 operands, then rounded once to float)
            const float a = (float) sum;
            const float m1 = (float) ((double) a * (double) asc[(size_t) t]);
            const float fl = (float) ((double) m1 * (double) ws[(size_t) r]);
            ref[(size_t) t * outn + r] = (double) fl;
        }
    double max_abs = 0, max_rel = 0, r2 = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite((double) y[i])) finite = false;
        max_abs = std::max(max_abs, std::fabs((double) y[i] - ref[i]));
        r2 += ref[i] * ref[i];
    }
    const double rms = std::sqrt(r2 / ref.size());
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::fabs(ref[i]) > 0.05 * rms) max_rel = std::max(max_rel, std::fabs((double) y[i] - ref[i]) / std::fabs(ref[i]));
    char what[240];
    std::snprintf(what, sizeof what,
                  "vision int8 product %d rows x %d, %d tokens (%s bt %d): max abs %.3g (ref rms %.3g), max rel %.2e, finite %s",
                  outn, rows, T, T <= basalt::prefill::i8::kGemvMaxT ? "GEMV" : "GEMM", rt.bt, max_abs, rms, max_rel,
                  finite ? "yes" : "NO");
    check(finite && max_abs <= 1e-7 * rms && max_rel < 1e-5, what);
    // row independence: the last token run alone (1-column GEMV) gives its bits, and its plane row equals a 1-row LN
    if (T > basalt::prefill::i8::kGemvMaxT) {
        uint8_t* dact1 = nullptr;
        CU(cudaMalloc(&dact1, basalt::prefill::i8::plane_bytes(1, rows)));
        launch_ln_i8(dx + (size_t) (T - 1) * rows, dlw, dlb, 1, rows, eps, dact1, nullptr);
        float* dy1 = nullptr;
        CU(cudaMalloc(&dy1, (size_t) outn * 4));
        const basalt::prefill::i8::Segment seg1{(const int8_t*) dmat, outn, dy1, outn, dmats};
        basalt::prefill::i8::gemm_segmented(&seg1, 1, rows, dact1, 1, basalt::prefill::i8::Epilogue::Store, nullptr);
        CU(cudaDeviceSynchronize());
        std::vector<float> y1((size_t) outn);
        CU(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> p1(basalt::prefill::i8::plane_bytes(1, rows));
        CU(cudaMemcpy(p1.data(), dact1, p1.size(), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> pT(basalt::prefill::i8::plane_bytes(T, rows));
        CU(cudaMemcpy(pT.data(), dact, pT.size(), cudaMemcpyDeviceToHost));
        int act_diff = 0, bits_diff = 0;
        for (int c = 0; c < rows; ++c) act_diff += p1[(size_t) c] != pT[(size_t) (T - 1) * rows + c];
        const size_t s1 = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact1, 1, rows) - dact1);
        const size_t sT = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact, T, rows) - dact);
        act_diff += std::memcmp(p1.data() + s1, pT.data() + sT + (size_t) (T - 1) * 4, 4) != 0;
        for (int r = 0; r < outn; ++r) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &y[(size_t) (T - 1) * outn + r], 4);
            std::memcpy(&b, &y1[(size_t) r], 4);
            bits_diff += a != b;
        }
        std::snprintf(what, sizeof what,
                      "vision int8 product %d rows x %d, %d tokens: the last token alone gives its codes/scale (%d differ) "
                      "and output bits (%d of %d differ)", outn, rows, T, act_diff, bits_diff, outn);
        check(act_diff == 0 && bits_diff == 0, what);
        cudaFree(dact1), cudaFree(dy1);
    }
    cudaFree(dx), cudaFree(dlw), cudaFree(dlb), cudaFree(dact), cudaFree(dmat), cudaFree(dy);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    embed_case(8, 4);
    embed_case(6, 20);
    embed_case(24, 24);
    i8_case(4, 1536);
    i8_case(8, 8960);
    {
        // the encoder's int8 products at its widths: GEMV columns (4, 8) and GEMM columns (9-partial, 17, 2048 full
        // chunk) at the QKV (1536) and MLP (8960) widths, the same input rows across column counts
        std::mt19937 gg(71);
        i8_gemm_case(1536, 3 * 1536, 4, gg);    // vision QKV, GEMV
        i8_gemm_case(1536, 3 * 1536, 8, gg);
        i8_gemm_case(1536, 3 * 1536, 17, gg);   // GEMM, partial chunk
        i8_gemm_case(1536, 8960, 2048, gg);     // MLP up, full 2048-row chunk
        i8_gemm_case(8960, 1536, 4, gg);        // MLP down, GEMV
        i8_gemm_case(8960, 1536, 2048, gg);     // MLP down, full 2048-row chunk
    }
    pool_case(8, 4, 2);    // a video group: 4 x 2 pooled patches, 2 x 1 merged rows
    {
        constexpr int width = 8960, count = width * 3;
        std::vector<float> x(count), bias(width);
        for (int i = 0; i < count; ++i) x[i] = (i % 73 - 36) / 12.f;
        for (int i = 0; i < width; ++i) bias[i] = (i % 31 - 15) / 16.f;
        float *dx = upload(x), *db = upload(bias);
        uint16_t* out = upload(std::vector<uint16_t>(count));
        launch_gelu_bf16(dx, out, count, nullptr, db, width);
        const auto got = download(out, count);
        double abs_max = 0, rel_max = 0;
        for (int i = 0; i < count; ++i) {
            x[i] += bias[i % width];
            const double ref = 0.5 * x[i] * std::erfc(-x[i] / std::sqrt(2.0));
            const double err = std::abs(bf16_to_float(got[i]) - ref);
            abs_max = std::max(abs_max, err);
            rel_max = std::max(rel_max, err / std::max(1e-5, std::abs(ref)));
        }
        std::printf("bias GELU vs double: max abs %g, max rel %g\n", abs_max, rel_max);
        check(abs_max < .009 && rel_max < .006, "GGUF vision bias and GELU");
        CU(cudaMemcpy(dx, x.data(), count * 4, cudaMemcpyHostToDevice));
        for (int j = 0; j < 3; ++j) launch_gelu_bf16(dx + j * width, out + j * width, width, nullptr);
        check(got == download(out, count), "biased rows match single-row GELU on bias-added input");
        cudaFree(dx);
        cudaFree(db);
        cudaFree(out);
    }
    pool_case(12, 20, 2);
    pool_case(4, 6, 1);    // a picture: no pooling, the shuffle alone
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
