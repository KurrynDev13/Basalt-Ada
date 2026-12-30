// tests/models/museglimmer/tq1g_parity.cu - the Loyal Puli 1.5 ternary graph on the device against host references:
// the TQ1_G block dot (iq_mmvq type 144, the decode-once Split) against the block arithmetic of
// include/basalt/artifact/dequant.hpp, and the 512-point rotation + per-channel/per-row scale of
// models/museglimmer/kernels/tq1g.cu against a host Hadamard transform. Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}
uint32_t bits_of(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}
bool same_bits(float a, float b) { return bits_of(a) == bits_of(b); }

// The host reference of one TQ1_G block's contribution to y[row] = W[row] . x: the dequantized block times the
// q8_1-rounded activation x.  The dot the kernel computes runs on q8_1 blocks (32 values, fp16 d), so the reference
// multiplies the dequantized weight by the same rounded activations.
double block_dot(const uint8_t* blk, const std::vector<int8_t>& qs, const std::vector<float>& d8, int nblk) {
    float w[256];
    basalt::dequantize_tq1_g(blk, w);
    double s = 0.0;
    for (int b = 0; b < 8; ++b) {
        double part = 0.0;
        for (int j = 0; j < 32; ++j) part += (double) w[32 * b + j] * (double) qs[(size_t) b * 32 + j];
        s += part * (double) d8[b];
    }
    return s;
}

void dot_case(int rows, int K, std::mt19937& g) {
    const int nb = K / 256;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    // keep the log scales in a normal range (the byte is a log2 scale / 24 around 128)
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    // one activation row, rounded the way the engine's q8_1 path rounds it
    std::vector<float> x((size_t) K);
    std::uniform_int_distribution<int> tok(-64, 64);
    for (int i = 0; i < K; ++i) x[(size_t) i] = (float) tok(g) * 0.01f;
    const int nqb = K / 32;
    std::vector<uint8_t> xq((size_t) nqb * 36);
    std::vector<int8_t> qs((size_t) K);
    std::vector<float> d8((size_t) nqb);
    for (int b = 0; b < nqb; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) b * 32 + j]));
        __half dh = __float2half(amax / 127.f);
        const float d = __half2float(dh);
        float sum = 0.f;
        for (int j = 0; j < 32; ++j) {
            const int8_t q = (int8_t) std::lround(x[(size_t) b * 32 + j] / (d > 0 ? d : 1.f));
            qs[(size_t) b * 32 + j] = q;
            sum += (float) q;
            xq[(size_t) b * 36 + 4 + j] = (uint8_t) q;
        }
        const __half sh = __float2half(d * sum);
        std::memcpy(&xq[(size_t) b * 36], &dh, 2);
        std::memcpy(&xq[(size_t) b * 36 + 2], &sh, 2);
        d8[(size_t) b] = d;
    }
    uint8_t* dw = nullptr;
    uint8_t* dx = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, xq.size());
    cudaMalloc(&dy, (size_t) rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    basalt::kernels::iq_mmvq(144, dw, dx, dy, K, rows, 1, nullptr);
    std::vector<float> y((size_t) rows);
    cudaMemcpy(y.data(), dy, (size_t) rows * 4, cudaMemcpyDeviceToHost);
    // max_abs is checked against the tensor's own absmax, and max_rel only over rows whose reference is a real
    // fraction of that: with 19968 rows the fp32 sum's rounding noise (~1e-5 absolute, from the block dot's own
    // magnitude ~1e2) is not a relative error on a row whose terms cancel to ~1e-3.
    double max_rel = 0.0, max_abs = 0.0, worst_ref = 0.0;
    bool finite = true;
    std::vector<double> refs((size_t) rows, 0.0), errs((size_t) rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double ref = 0.0;
        for (int b = 0; b < nb; ++b) {
            std::vector<int8_t> qblk(qs.begin() + (size_t) b * 256, qs.begin() + (size_t) (b + 1) * 256);
            std::vector<float> dblk(d8.begin() + (size_t) b * 8, d8.begin() + (size_t) (b + 1) * 8);
            ref += block_dot(w.data() + ((size_t) r * nb + b) * 58, qblk, dblk, 8);
        }
        refs[(size_t) r] = ref;
        // a NaN output would pass both maxima untouched: reject it before the reductions
        if (!std::isfinite((double) y[(size_t) r])) {
            finite = false;
            continue;
        }
        const double e = std::fabs((double) y[(size_t) r] - ref);
        errs[(size_t) r] = e;
        max_abs = std::max(max_abs, e);
        worst_ref = std::max(worst_ref, std::fabs(ref));
    }
    for (int r = 0; r < rows; ++r)
        if (std::fabs(refs[(size_t) r]) > 1e-3 * worst_ref)
            max_rel = std::max(max_rel, errs[(size_t) r] / std::fabs(refs[(size_t) r]));
    std::printf("       iq_mmvq TQ1_G %d x %d: max abs %.6g (ref absmax %.6g, abs/absmax %.3g), max rel %.3g (rows > "
                "1e-3 of the absmax), finite %s\n", rows, K, max_abs, worst_ref, max_abs / worst_ref, max_rel,
                finite ? "yes" : "NO");
    check(finite && max_abs <= 2e-3 * worst_ref && max_rel < 2e-3, "iq_mmvq type 144 against the host block dot");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
}

// iq_mmvq type 144 at n = 1, 8, 17 and 40 columns: a column's result must be the bits of the single-column call on
// that column (the kernel's column passes and its wider tiles group no partial sums across columns).
void cols_case(int rows, int K, std::mt19937& g) {
    const int nb = K / 256, xb = K / 32;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    const int counts[] = {1, 8, 17, 40};
    const int cmax = 40;    std::vector<uint8_t> xq((size_t) cmax * xb * 36);
    for (int c = 0; c < cmax; ++c) {
        std::uniform_int_distribution<int> q(-127, 127);
        const float d = 0.011f + 0.001f * (float) (c % 7);
        for (int b = 0; b < xb; ++b) {
            __half dh = __float2half(d);
            std::memcpy(&xq[((size_t) c * xb + b) * 36], &dh, 2);
            const __half sh = __float2half(3.5f);
            std::memcpy(&xq[((size_t) c * xb + b) * 36 + 2], &sh, 2);
            for (int j = 0; j < 32; ++j)
                xq[((size_t) c * xb + b) * 36 + 4 + j] = (uint8_t) (int8_t) q(g);
        }
    }
    uint8_t *dw = nullptr, *dx = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, xq.size());
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    std::vector<float> y((size_t) cmax * rows);
    bool ok = true;
    bool finite = true;
    auto finite_col = [&](const float* v) {
        for (int r = 0; r < rows; ++r)
            if (!std::isfinite((double) v[r])) finite = false;
    };
    for (int nc : counts) {
        cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) nc * rows * 4);
        cudaMemset(dy, 0, (size_t) nc * rows * 4);
        basalt::kernels::iq_mmvq(144, dw, dx, dy, K, rows, nc, nullptr);
        cudaMemcpy(y.data(), dy, (size_t) nc * rows * 4, cudaMemcpyDeviceToHost);
        // the same call one column at a time, on the same bytes
        for (int c = 0; c < nc; ++c) {
            float* dy1 = nullptr;
            cudaMalloc(&dy1, (size_t) rows * 4);
            cudaMemset(dy1, 0, (size_t) rows * 4);
            basalt::kernels::iq_mmvq(144, dw, dx + (size_t) c * xb * 36, dy1, K, rows, 1, nullptr);
            std::vector<float> y1((size_t) rows);
            cudaMemcpy(y1.data(), dy1, (size_t) rows * 4, cudaMemcpyDeviceToHost);
            // a NaN column would be bitwise equal to itself: the outputs must be finite before the bits count
            finite_col(y.data() + (size_t) c * rows);
            finite_col(y1.data());
            for (int r = 0; r < rows && ok; ++r) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &y[(size_t) c * rows + r], 4);
                std::memcpy(&b, &y1[(size_t) r], 4);
                if (a != b) ok = false;
            }
            cudaFree(dy1);
        }
        cudaFree(dy);
    }
    std::printf("       iq_mmvq TQ1_G %d x %d ncols 1, 8, 17, 40: columns bitwise equal to the one-column call, finite %s\n",
                rows, K, finite ? "yes" : "NO");
    check(ok && finite, "iq_mmvq type 144 column count does not change a column's bits");
    cudaFree(dw);
    cudaFree(dx);
}

// tq1g_row_scale over several token columns: every output is the CPU reference's float(y * out_scale[r]); a column's
// bits are the same for 1, 4, 9 or 16 columns; columns past `cols` keep their fill; and a column copied into another
// position gives the first column's bits.
void row_scale_case(int rows, std::mt19937& g) {
    const int cmax = 16;
    std::normal_distribution<float> n(0.f, 1.f);
    std::vector<float> y((size_t) cmax * rows), s((size_t) rows);
    for (auto& v : y) v = 3.f * n(g);
    for (auto& v : s) v = 0.25f + std::fabs(n(g));
    // token 9 starts as token 0's values: the same token in a different position
    for (int r = 0; r < rows; ++r) y[(size_t) 9 * rows + r] = y[r];
    std::vector<float> ref(y.size());
    for (int c = 0; c < cmax; ++c)
        for (int r = 0; r < rows; ++r) ref[(size_t) c * rows + r] = y[(size_t) c * rows + r] * s[(size_t) r];
    float *dy = nullptr, *ds = nullptr;
    cudaMalloc(&dy, y.size() * 4);
    cudaMalloc(&ds, s.size() * 4);
    cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    bool ref_ok = true, col_ok = true, guard_ok = true;
    std::vector<float> single((size_t) cmax * rows);
    for (int c = 0; c < cmax; ++c) {
        std::vector<float> one(y.begin() + (size_t) c * rows, y.begin() + (size_t) (c + 1) * rows);
        cudaMemcpy(dy, one.data(), (size_t) rows * 4, cudaMemcpyHostToDevice);
        basalt::models::museglimmer::tq1g_row_scale(dy, ds, rows, rows, 1, nullptr);
        cudaMemcpy(single.data() + (size_t) c * rows, dy, (size_t) rows * 4, cudaMemcpyDeviceToHost);
        for (int r = 0; r < rows; ++r)
            if (!same_bits(single[(size_t) c * rows + r], ref[(size_t) c * rows + r])) ref_ok = false;
    }
    const float kSentinel = -12345.0f;
    double max_abs = 0.0;
    for (int nc : {4, 9, 16}) {
        std::vector<float> fill((size_t) cmax * rows, kSentinel);
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < rows; ++r) fill[(size_t) c * rows + r] = y[(size_t) c * rows + r];
        cudaMemcpy(dy, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice);
        basalt::models::museglimmer::tq1g_row_scale(dy, ds, rows, rows, nc, nullptr);
        std::vector<float> got(fill.size());
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < rows; ++r) {
                if (!same_bits(got[(size_t) c * rows + r], ref[(size_t) c * rows + r])) ref_ok = false;
                if (!same_bits(got[(size_t) c * rows + r], single[(size_t) c * rows + r])) col_ok = false;
                max_abs = std::max(max_abs, std::fabs((double) got[(size_t) c * rows + r] - (double) ref[(size_t) c * rows + r]));
            }
        for (size_t i = (size_t) nc * rows; i < got.size(); ++i)
            if (!same_bits(got[i], kSentinel)) guard_ok = false;
    }
    if (!same_bits(single[(size_t) 9 * rows], single[0]) || !same_bits(ref[(size_t) 9 * rows], ref[0])) col_ok = false;
    std::printf("       tq1g_row_scale %d rows x cols 1, 4, 9, 16: CPU reference %s, columns equal to the single-column call "
                "%s, columns past cols untouched %s, max abs %.3g\n", rows, ref_ok ? "yes" : "NO", col_ok ? "yes" : "NO",
                guard_ok ? "yes" : "NO", max_abs);
    check(ref_ok && col_ok && guard_ok, "tq1g_row_scale matches the CPU reference and is column/position independent");
    cudaFree(dy);
    cudaFree(ds);
}

// The opt-in old kernels (iq_set_old_kernels: the per-column mmvq kernel calling Fmt<144>::dot) and the default Split
// kernels must give the same bits, also on the rounding-sensitive inputs where the two float associations
// ((sumi * gain) * scale against sumi * (gain * scale)) differ.  The first rows are the reported condition (gain index
// 0, log scale byte 120, three active trits), the others random blocks with the scale bytes near 120.
void old_vs_split_case(std::mt19937& g) {
    const int rows = 64, K = 256, xb = K / 32;
    std::vector<uint8_t> w((size_t) rows * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < 58; ++i) w[(size_t) r * 58 + i] = (uint8_t) byte(g);
        w[(size_t) r * 58 + 52] = (uint8_t) (r * 35);
        w[(size_t) r * 58 + 53] = (uint8_t) (r * 53);
        w[(size_t) r * 58 + 54] = (uint8_t) (r * 91);
        w[(size_t) r * 58 + 55] = (uint8_t) (r * 17);
        w[(size_t) r * 58 + 56] = (uint8_t) (119 + (r % 7));   // log scale bytes 119..125
        w[(size_t) r * 58 + 57] = (uint8_t) (119 + ((r * 3) % 7));
        if (r < 8) {
            // 128 is the zero trit at every digit level; q >= 171 gives trit +1 at level 1 (qs[0..15] = chunk 0)
            for (int i = 0; i < 58; ++i) w[(size_t) r * 58 + i] = 128;
            const int active = 3 + (r % 4);   // sumi of 3, 4, 5 or 6 with all +1 codes
            for (int i = 0; i < active; ++i) w[(size_t) r * 58 + i] = 255;
            w[(size_t) r * 58 + 52] = 0x00;   // gain index 0 (0.62) for chunks 0..3
            w[(size_t) r * 58 + 53] = 0x00;
            w[(size_t) r * 58 + 54] = 0x00;
            w[(size_t) r * 58 + 55] = 0x55;   // the odd chunks' other gain indices do not reach chunk 0
            w[(size_t) r * 58 + 56] = (uint8_t) (120 + (r % 3));
            w[(size_t) r * 58 + 57] = (uint8_t) (120 + (r % 3));
        }
    }
    // activations: q8_1 blocks with all +1 codes (a chunk's sumi is the sum of its trits)
    const int ncol = 4;
    std::vector<uint8_t> xq((size_t) ncol * xb * 36);
    for (int c = 0; c < ncol; ++c)
        for (int b = 0; b < xb; ++b) {
            const __half dh = __float2half(0.007f + 0.001f * (float) c);
            const __half sh = __float2half(3.0f);
            std::memcpy(&xq[((size_t) c * xb + b) * 36], &dh, 2);
            std::memcpy(&xq[((size_t) c * xb + b) * 36 + 2], &sh, 2);
            for (int j = 0; j < 32; ++j) xq[((size_t) c * xb + b) * 36 + 4 + j] = 1;
        }
    uint8_t* dw = nullptr, *dx = nullptr;
    float *dyold = nullptr, *dynew = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, xq.size());
    cudaMalloc(&dyold, (size_t) ncol * rows * 4);
    cudaMalloc(&dynew, (size_t) ncol * rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    int diffs = 0;
    bool all_finite = true;
    double max_diff = 0.0;
    for (int nc : {1, 4}) {
        cudaMemset(dyold, 0xFF, (size_t) nc * rows * 4);
        cudaMemset(dynew, 0xFE, (size_t) nc * rows * 4);
        basalt::kernels::iq_set_old_kernels(true);
        basalt::kernels::iq_mmvq(144, dw, dx, dyold, K, rows, nc, nullptr);
        basalt::kernels::iq_set_old_kernels(false);
        basalt::kernels::iq_mmvq(144, dw, dx, dynew, K, rows, nc, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> yo((size_t) nc * rows), yn((size_t) nc * rows);
        cudaMemcpy(yo.data(), dyold, yo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(yn.data(), dynew, yn.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < yo.size(); ++i) {
            if (!same_bits(yo[i], yn[i])) {
                ++diffs;
                if (diffs <= 5)
                    std::printf("       old vs split differ at nc %d index %zu: old %.9g new %.9g\n", nc, i, yo[i], yn[i]);
            }
            max_diff = std::max(max_diff, (double) std::fabs(yo[i] - yn[i]));
            all_finite = all_finite && std::isfinite(yo[i]) && std::isfinite(yn[i]);
        }
    }
    std::printf("       TQ1_G old vs Split kernels %d x %d, ncols 1 and 4: %d of %d outputs differ bitwise, max abs diff %.3g, "
                "finite %s\n", rows, K, diffs, 2 * ncol * rows, max_diff, all_finite ? "yes" : "NO");
    check(diffs == 0 && all_finite, "iq_set_old_kernels old path equals the Split path bitwise on rounding-sensitive blocks");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dyold);
    cudaFree(dynew);
}


// bf16 round trip: the decode path hands tq1g_rot bf16 rows (x_bf16 = true, native.cpp), so the host reference must
// see the values the device reads.
uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

void rot_case(int rows, int K, bool x_bf16 = false) {
    std::mt19937 g(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> x((size_t) rows * K), s((size_t) K);
    for (auto& v : x) v = u(g);
    if (x_bf16)
        for (auto& v : x) v = bf16_to_f32(f32_to_bf16(v));
    for (auto& v : s) v = 0.5f + (u(g) + 1.f);
    // host reference: (in_scale * x) rotated by H512 / sqrt(512) over each 512-value block
    std::vector<float> ref = x;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < K; ++i) ref[(size_t) r * K + i] *= s[(size_t) i];
    const double inv = 1.0 / std::sqrt(512.0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 512; ++b) {
            std::vector<double> v(512);
            for (int i = 0; i < 512; ++i) v[i] = ref[(size_t) r * K + b * 512 + i];
            for (int stage = 0; stage < 9; ++stage) {
                const int bit = 1 << stage;
                for (int i = 0; i < 512; ++i)
                    if ((i & bit) == 0) {
                        const double a = v[i], c = v[i | bit];
                        v[i] = a + c;
                        v[i | bit] = a - c;
                    }
            }
            for (int i = 0; i < 512; ++i) ref[(size_t) r * K + b * 512 + i] = (float) (v[i] * inv);
        }
    float *dx = nullptr, *ds = nullptr, *dy = nullptr;
    uint16_t* dxh = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&ds, s.size() * 4);
    cudaMalloc(&dy, x.size() * 4);
    if (x_bf16) {
        std::vector<uint16_t> xh(x.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = f32_to_bf16(x[i]);
        cudaMalloc(&dxh, xh.size() * 2);
        cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    }
    cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_rot(x_bf16 ? (const void*) dxh : (const void*) dx, x_bf16, ds, dy, K, rows, nullptr);
    std::vector<float> y(x.size());
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double max_abs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < y.size(); ++i) {
        if (!std::isfinite((double) y[i])) finite = false;
        max_abs = std::max(max_abs, (double) std::fabs(y[i] - ref[i]));
    }
    std::printf("       tq1g_rot %s %d x %d: max abs %.6g, finite %s\n", x_bf16 ? "bf16" : "fp32", rows, K, max_abs,
                finite ? "yes" : "NO");
    check(finite && max_abs < 1e-3, "tq1g_rot against the host Hadamard-512 reference");
    // the per-row scale after the product
    float* dout = nullptr;
    cudaMalloc(&dout, x.size() * 4);
    std::vector<float> outs((size_t) rows);
    for (int r = 0; r < rows; ++r) outs[(size_t) r] = 0.25f * (float) (r + 1);
    float* dos = nullptr;
    cudaMalloc(&dos, outs.size() * 4);
    cudaMemcpy(dos, outs.data(), outs.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> yy((size_t) rows * K);
    for (size_t i = 0; i < yy.size(); ++i) yy[i] = 1.0f;
    cudaMemcpy(dout, yy.data(), yy.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_row_scale(dout, dos, rows, K, 1, nullptr);
    std::vector<float> got((size_t) rows * K);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int r = 0; r < rows; ++r) ok = ok && std::fabs(got[(size_t) r] - outs[(size_t) r]) < 1e-6f;
    check(ok, "tq1g_row_scale multiplies each row by its factor");
    cudaFree(dx);
    if (dxh) cudaFree(dxh);
    cudaFree(ds);
    cudaFree(dy);
    cudaFree(dout);
    cudaFree(dos);
}

// A TQ1_G matrix as the row-scaled int8 codes the prompt path's tensor-core products read (tq1g_to_i8): the codes and the
// row scales against the host dequantizer, and a product over them against the exact double product of the codes they
// stand for (i8::gemm is exact in int32, so the only rounding is the one storing it as fp32).
void to_i8_case(int rows, int K, int T, std::mt19937& g) {
    const int nb = K / 256;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    std::uniform_real_distribution<float> u(0.05f, 4.5f);
    std::vector<float> outs((size_t) rows);
    for (auto& v : outs) v = u(g);
    std::vector<float> x((size_t) (T * K));
    std::normal_distribution<float> n;
    for (auto& v : x) v = n(g) * (1.f + (float) (g() % 3));
    const int64_t pbytes = basalt::prefill::i8::plane_bytes(T, K);
    uint8_t *dw = nullptr, *dact = nullptr;
    int8_t* dcodes = nullptr;
    float *dscales = nullptr, *douts = nullptr, *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&douts, outs.size() * 4);
    cudaMalloc(&dcodes, (size_t) rows * K);
    cudaMalloc(&dscales, (size_t) rows * 4);
    cudaMalloc(&dact, (size_t) pbytes);
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dy, (size_t) T * rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(douts, outs.data(), outs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_to_i8(dw, douts, rows, K, dcodes, dscales, nullptr);
    std::vector<int8_t> codes((size_t) rows * K);
    std::vector<float> scales((size_t) rows);
    cudaMemcpy(codes.data(), dcodes, codes.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(scales.data(), dscales, scales.size() * 4, cudaMemcpyDeviceToHost);
    double worst = 0.0, scale_err = 0.0;
    bool finite = true;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> row((size_t) K);
        for (int b = 0; b < nb; ++b)
            basalt::dequantize_tq1_g(w.data() + ((size_t) r * nb + b) * 58, row.data() + (size_t) b * 256);
        double m = 0.0;
        for (int k = 0; k < K; ++k) m = std::max(m, (double) std::fabs(row[(size_t) k]));
        const double s = m / 127.0;
        finite = finite && std::isfinite((double) scales[(size_t) r]);
        const double want = s * (double) outs[(size_t) r];
        scale_err = std::max(scale_err, want > 0 ? std::fabs((double) scales[(size_t) r] - want) / want
                                                 : std::fabs((double) scales[(size_t) r]));
        // the code against the value it stands for: the nearest code to w / s, a step either side of it
        for (int k = 0; k < K; ++k) {
            const double q = s > 0 ? (double) row[(size_t) k] / s : 0.0;
            worst = std::max(worst, std::fabs((double) codes[(size_t) r * K + k] - q));
        }
    }
    std::printf("       tq1g_to_i8 %d x %d: largest code error %.6f of a step, scale rel error %.1e, finite %s\n",
                rows, K, worst, scale_err, finite ? "yes" : "NO");
    // the product over the codes the device wrote, against the exact double sum the int8 tile accumulates in int32
    basalt::prefill::i8::quantize(dx, basalt::prefill::i8::In::F32, T, K, K, dact, nullptr);
    const basalt::prefill::i8::Segment seg{dcodes, rows, dy, rows, dscales};
    basalt::prefill::i8::gemm_segmented(&seg, 1, K, dact, T, basalt::prefill::i8::Epilogue::Store, nullptr);
    std::vector<float> y((size_t) T * rows);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<int8_t> acodes((size_t) T * K);
    std::vector<float> ascales((size_t) T);
    cudaMemcpy(acodes.data(), dact, acodes.size(), cudaMemcpyDeviceToHost);
    const size_t as_at = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact, T, K) - dact);
    cudaMemcpy(ascales.data(), (const uint8_t*) dact + as_at, ascales.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<double> ref((size_t) T * rows);
    double ref_absmax = 0.0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double) codes[(size_t) r * K + k] * (double) acodes[(size_t) t * K + k];
            ref[(size_t) t * rows + r] = acc * (double) ascales[(size_t) t] * (double) scales[(size_t) r];
            ref_absmax = std::max(ref_absmax, std::fabs(ref[(size_t) t * rows + r]));
        }
    double max_rel = 0.0, max_abs = 0.0;
    bool y_finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        // a NaN output would pass the relative filter untouched: reject it before any reduction over y
        if (!std::isfinite((double) y[i])) y_finite = false;
        max_abs = std::max(max_abs, std::fabs((double) y[i] - ref[i]));
        if (std::fabs(ref[i]) > 0.05 * ref_absmax)
            max_rel = std::max(max_rel, std::fabs((double) y[i] - ref[i]) / std::fabs(ref[i]));
    }
    std::printf("       tq1g_to_i8 product %d rows x %d, %d tokens: max rel %.3e, max abs %.3g (ref absmax %.3g), finite %s\n", rows,
                K, T, max_rel, max_abs, ref_absmax, y_finite ? "yes" : "NO");
    // the check as it runs on a product: every output finite, max abs over all entries bounded by 1e-5 of the
    // reference's absmax, and max rel over the significant references bounded
    const auto verdict = [&](const std::vector<float>& cand) -> bool {
        bool all_finite = true;
        double worst_abs = 0.0, worst_rel = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite((double) cand[i])) all_finite = false;
            worst_abs = std::max(worst_abs, std::fabs((double) cand[i] - ref[i]));
            if (std::fabs(ref[i]) > 0.05 * ref_absmax)
                worst_rel = std::max(worst_rel, std::fabs((double) cand[i] - ref[i]) / std::fabs(ref[i]));
        }
        return all_finite && worst_abs <= 1e-5 * ref_absmax && worst_rel < 1e-5;
    };
    // failure controls: a NaN output and a corrupted entry below 5% of the absmax must both fail the check
    std::vector<float> ynan(y), ysmall(y);
    ynan[0] = std::numeric_limits<float>::quiet_NaN();
    size_t small_at = 0;
    for (size_t i = 1; i < ref.size(); ++i)
        if (std::fabs(ref[i]) < std::fabs(ref[small_at])) small_at = i;
    const bool has_small = std::fabs(ref[small_at]) <= 0.05 * ref_absmax;
    if (has_small) ysmall[small_at] = (float) (ref[small_at] + 0.5 * ref_absmax);
    check(!verdict(ynan) && has_small && !verdict(ysmall),
          "the to_i8 product check rejects a NaN output and a corrupted entry below 5% of the absmax");
    check(finite && worst <= 0.5 + 2e-4 && scale_err < 1e-6, "tq1g_to_i8 codes and scales against the host dequantizer");
    check(verdict(y), "the int8 product stores the sum of the codes it read (all entries finite and within 1e-5)");
    cudaFree(dw);
    cudaFree(douts);
    cudaFree(dcodes);
    cudaFree(dscales);
    cudaFree(dact);
    cudaFree(dx);
    cudaFree(dy);
}

// The same TQ1_G int8 rows and token rows at the model's projection geometries, across single-token, GEMV and GEMM
// calls: the same weights (tq1g_to_i8 once), the same token rows; token 0's output bits are the same alone (T = 1), in a
// GEMV window (T = 8) and in a GEMM window (T = 17), and when it is moved from position 0 to the end.  Every output is
// checked against the exact int64 sum of the codes at one width (all finite, max abs and max rel reported).
void to_i8_shared_case(int rows, int K, std::mt19937& g) {
    const int nb = K / 256, Tmax = 17;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    std::uniform_real_distribution<float> u(0.05f, 4.5f);
    std::vector<float> outs((size_t) rows);
    for (auto& v : outs) v = u(g);
    std::normal_distribution<float> n;
    std::vector<float> x((size_t) Tmax * K);
    for (auto& v : x) v = n(g) * (1.f + (float) (g() % 3));
    uint8_t *dw = nullptr, *dact = nullptr;
    int8_t* dcodes = nullptr;
    float *dscales = nullptr, *douts = nullptr, *dx = nullptr, *dy = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&douts, outs.size() * 4);
    cudaMalloc(&dcodes, (size_t) rows * K);
    cudaMalloc(&dscales, (size_t) rows * 4);
    cudaMalloc(&dact, basalt::prefill::i8::plane_bytes(Tmax, K));
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dy, (size_t) Tmax * rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(douts, outs.data(), outs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_to_i8(dw, douts, rows, K, dcodes, dscales, nullptr);
    std::vector<int8_t> codes((size_t) rows * K);
    std::vector<float> scales((size_t) rows);
    cudaMemcpy(codes.data(), dcodes, codes.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(scales.data(), dscales, scales.size() * 4, cudaMemcpyDeviceToHost);
    // one call: the first T token rows, with token 0 optionally moved to the last position
    const auto run = [&](int T, bool moved) {
        std::vector<float> xr((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            const int src = moved ? (t == T - 1 ? 0 : t + 1) : t;
            std::memcpy(xr.data() + (size_t) t * K, x.data() + (size_t) src * K, (size_t) K * 4);
        }
        cudaMemcpy(dx, xr.data(), xr.size() * 4, cudaMemcpyHostToDevice);
        basalt::prefill::i8::quantize(dx, basalt::prefill::i8::In::F32, T, K, K, dact, nullptr);
        const basalt::prefill::i8::Segment seg{dcodes, rows, dy, rows, dscales};
        basalt::prefill::i8::gemm_segmented(&seg, 1, K, dact, T, basalt::prefill::i8::Epilogue::Store, nullptr);
        std::vector<float> y((size_t) T * rows);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        return y;
    };
    const std::vector<float> y1 = run(1, false);
    const std::vector<float> y8 = run(8, false);
    const std::vector<float> y17 = run(Tmax, false);
    // the dact plane still holds the natural-order Tmax rows; take the host copy before the moved run replaces it
    std::vector<int8_t> acodes((size_t) Tmax * K);
    std::vector<float> ascales((size_t) Tmax);
    cudaMemcpy(acodes.data(), dact, acodes.size(), cudaMemcpyDeviceToHost);
    const size_t as_at = (size_t) ((uint8_t*) basalt::prefill::i8::plane_scales(dact, Tmax, K) - dact);
    cudaMemcpy(ascales.data(), (const uint8_t*) dact + as_at, ascales.size() * 4, cudaMemcpyDeviceToHost);
    const std::vector<float> y17m = run(Tmax, true);
    int moved_diff1 = 0, moved_diff8 = 0, moved_diff_other = 0;
    for (int r = 0; r < rows; ++r) {
        moved_diff1 += !same_bits(y1[(size_t) r], y17[(size_t) r]);
        moved_diff8 += !same_bits(y8[(size_t) r], y17[(size_t) r]);
    }
    // the moved call's last column is token 0: its own bits again
    for (int r = 0; r < rows; ++r) moved_diff_other += !same_bits(y17m[(size_t) (Tmax - 1) * rows + r], y17[(size_t) r]);
    // reference for the Tmax natural order, in int64 (exact), all entries
    double max_abs = 0, max_rel = 0, ref_absmax = 0;
    bool finite = true;
    std::vector<double> ref((size_t) Tmax * rows);
    for (int t = 0; t < Tmax; ++t)
        for (int r = 0; r < rows; ++r) {
            long long acc = 0;
            for (int k = 0; k < K; ++k) acc += (long long) codes[(size_t) r * K + k] * (long long) acodes[(size_t) t * K + k];
            ref[(size_t) t * rows + r] = (double) acc * (double) ascales[(size_t) t] * (double) scales[(size_t) r];
            ref_absmax = std::max(ref_absmax, std::fabs(ref[(size_t) t * rows + r]));
        }
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite((double) y17[i])) finite = false;
        const double e = std::fabs((double) y17[i] - ref[i]);
        max_abs = std::max(max_abs, e);
        if (std::fabs(ref[i]) > 0.05 * ref_absmax) max_rel = std::max(max_rel, e / std::fabs(ref[i]));
    }
    std::printf("       tq1g_to_i8 shared %d x %d T=1, 8, 17, moved: token 0 bits differ from T=17 at T=1 %d, T=8 %d, moved last "
                "column %d; T=17 max abs %.3g, max rel %.2e, finite %s\n", rows, K, moved_diff1, moved_diff8,
                moved_diff_other, max_abs, max_rel, finite ? "yes" : "NO");
    check(moved_diff1 == 0 && moved_diff8 == 0 && moved_diff_other == 0,
          "a token's TQ1_G int8 product bits do not depend on the token count or its position");
    check(finite && max_abs <= 1e-5 * ref_absmax && max_rel < 1e-5,
          "the shared-weight TQ1_G int8 product matches the exact int64 sum at 4096 x 6656 and 6656 x 19968");
    // the 1-token call here is a GEMV and T=17 the GEMM path: report which route ran at T=17
    const basalt::prefill::i8::Segment seg{dcodes, rows, dy, rows, dscales};
    const basalt::prefill::i8::Route rt = basalt::prefill::i8::route(&seg, 1, K, Tmax, basalt::prefill::i8::Epilogue::Store, 0);
    std::printf("       tq1g_to_i8 shared %d x %d T=%d route: bt %d, br %d\n", rows, K, Tmax, rt.bt, rt.br);
    cudaFree(dw);
    cudaFree(douts);
    cudaFree(dcodes);
    cudaFree(dscales);
    cudaFree(dact);
    cudaFree(dx);
    cudaFree(dy);
}

// The prompt path's TQ1_G product through prefill::mmq: random blocks against the double product of the host
// dequantizer and the FP32 rows.  MMQ rounds the activation to int8 per 32 values, so the check is a relative RMS bound
// (2e-2) and a worst-row bound (0.1), not equality.
void mmq_case(int rows, int K, int T, std::mt19937& g) {
    namespace mmq = basalt::prefill::mmq;
    const int nb = K / 256;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    std::vector<float> x((size_t) T * K);
    std::normal_distribution<float> n;
    for (auto& v : x) v = n(g);
    uint8_t *dw = nullptr, *dxq = nullptr;
    float *dx = nullptr, *dy = nullptr;
    int32_t *dids = nullptr, *dbounds = nullptr;
    const size_t qbytes = mmq::q8_bytes(T, K);
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dxq, qbytes);
    cudaMalloc(&dids, (size_t) T * 4);
    cudaMalloc(&dbounds, 2 * 4);
    cudaMalloc(&dy, (size_t) T * rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    const int32_t bounds[2] = {0, T};
    cudaMemcpy(dbounds, bounds, sizeof(bounds), cudaMemcpyHostToDevice);
    mmq::iota(dids, T, nullptr);
    mmq::quantize(dx, nullptr, dxq, 144, K, K, T, nullptr);
    mmq::Product pr;
    pr.w = dw;
    pr.type = 144;
    pr.w_rows = rows;
    pr.w_cols = K;
    pr.expert_bytes = mmq::matrix_bytes(144, rows, K);
    pr.n = 1;
    pr.xq = dxq;
    pr.bounds = dbounds;
    pr.ids = dids;
    pr.total_rows = T;
    pr.max_rows = T;
    pr.dst = dy;
    pr.ld_dst = rows;
    mmq::Context ctx;
    ctx.run(pr, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        check(false, "the TQ1_G MMQ product launches");
        cudaGetLastError();
        return;
    }
    std::vector<float> y((size_t) T * rows);
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> wf((size_t) K);
    double num = 0.0, den = 0.0, worst = 0.0;
    bool finite = true;
    std::vector<double> rn((size_t) rows, 0.0), rd((size_t) rows, 0.0);
    for (int o = 0; o < rows; ++o) {
        for (int b = 0; b < nb; ++b)
            basalt::dequantize_tq1_g(w.data() + ((size_t) o * nb + b) * 58, wf.data() + (size_t) b * 256);
        for (int t = 0; t < T; ++t) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += (double) wf[(size_t) k] * (double) x[(size_t) t * K + k];
            const double v = (double) y[(size_t) t * rows + o];
            if (!std::isfinite(v)) finite = false;
            const double d = v - ref;
            num += d * d;
            den += ref * ref;
            rn[(size_t) o] += d * d;
            rd[(size_t) o] += ref * ref;
        }
    }
    for (int o = 0; o < rows; ++o) worst = std::max(worst, std::sqrt(rn[(size_t) o] / std::max(rd[(size_t) o], 1e-30)));
    const double rel_rms = std::sqrt(num / den);
    std::printf("       mmq TQ1_G %d rows x %d, %d tokens: rel RMS %.3e, worst row %.3e, finite %s\n", rows, K, T, rel_rms,
                worst, finite ? "yes" : "NO");
    check(finite && rel_rms < 2e-2 && worst < 0.1, "the TQ1_G MMQ product against the host dequantizer");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dxq);
    cudaFree(dids);
    cudaFree(dbounds);
    cudaFree(dy);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 g(5);
    dot_case(8, 256, g);
    dot_case(16, 512, g);
    dot_case(4, 6656, g);
    // the model's actual projection geometries: q 4096x6656, o 6656x4096, gate/up 19968x6656, down 6656x19968
    dot_case(4096, 6656, g);
    dot_case(6656, 4096, g);
    dot_case(19968, 6656, g);
    dot_case(6656, 19968, g);
    cols_case(16, 1024, g);
    cols_case(1536, 1024, g);   // n_out >= 1024: the rows-a-warp kernel takes ncols 5..8 and past 16
    cols_case(1029, 1024, g);   // an odd row count: the last row group's rows past n_out
    cols_case(4096, 6656, g);   // q (and gate at 19968 rows below)
    cols_case(6656, 19968, g);  // down: the widest projection
    rot_case(2, 512);
    rot_case(3, 6656);
    rot_case(3, 19968);         // the down projection's width
    rot_case(2, 19968, true);   // the decode path's bf16 activation at the same width
    rot_case(4, 6656, true);    // the decode path's bf16 activation at the hidden width
    to_i8_case(64, 256, 8, g);
    to_i8_case(128, 512, 16, g);
    to_i8_case(256, 6656, 8, g);  // a projection's width
    // a real projection geometry: 4096x6656 and 6656x19968 at GEMV (8) and GEMM (17) column counts, the same weights
    // and token rows reused across the column counts
    to_i8_case(4096, 6656, 8, g);
    to_i8_case(6656, 19968, 8, g);
    to_i8_case(4096, 6656, 17, g);
    to_i8_case(6656, 19968, 17, g);
    to_i8_shared_case(4096, 6656, g);
    to_i8_shared_case(6656, 19968, g);
    old_vs_split_case(g);
    row_scale_case(6656, g);
    row_scale_case(19968, g);
    mmq_case(64, 256, 8, g);     // a single block a row: the fallback tiles (64 rows)
    mmq_case(128, 2048, 8, g);
    mmq_case(256, 6656, 8, g);
    mmq_case(4096, 6656, 8, g);   // the query projection's geometry
    std::printf("tq1g_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
