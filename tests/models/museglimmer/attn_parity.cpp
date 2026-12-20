// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same fp16
// queries and the keys and values as the cache decodes them (fp16, E4M3, int8 with its group scales, NVFP4 with its 16-channel
// E4M3 scales): 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring of 4128 cells)
// and a global one, rows that start past the window, the output times sigmoid of the gate. Each case also runs as two calls
// of other widths and positions and must give the same bits, and a streamed cache (--kv-resident: the cells from `remote` on
// in page-locked device-mapped host memory, their own stride; kernels.hpp SegKv) must give the all-resident cache's bits
// below sm_90, where both run the same kernel. Exits 77 without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// NVFP4 (KvType::N4): the magnitudes of its E2M1 codes 0 .. 7 and the code nearest `v` as kv_fp4.cuh kv4_code picks it
const double kMag4[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
uint8_t code4(float v) {
    const float a = std::fabs(v);
    int m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return (uint8_t) (m | (std::signbit(v) ? 8 : 0));
}

// One position's keys or values [KV][HD] into a cell of type t; dec gets the values the kernel reads back.
void encode(mg::KvType t, const float* x, int kv, int hd, uint8_t* cell, double* dec) {
    if (t == mg::KvType::F16) {
        for (int i = 0; i < kv * hd; ++i) {
            const __half h = __float2half_rn(x[i]);
            std::memcpy(cell + 2 * i, &h, 2);
            dec[i] = __half2float(h);
        }
    } else if (t == mg::KvType::F8) {
        for (int i = 0; i < kv * hd; ++i) {
            const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(x[i], __NV_SATFINITE, __NV_E4M3);
            cell[i] = b;
            dec[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
        }
    } else if (t == mg::KvType::N4) {   // N4: codes [kv][hd / 2], then an E4M3 scale per 16 channels, padded to 16 bytes
        constexpr int kStep = mg::kKvGroup4;
        const int hb = hd / 2;
        for (int h = 0; h < kv; ++h)
            for (int g = 0; g < hd / kStep; ++g) {
                float amax = 0.f;
                for (int i = 0; i < kStep; ++i) amax = std::max(amax, std::fabs(x[h * hd + g * kStep + i]));
                // the scale as kv_fp4.cuh kv4_scale_code writes it: amax / 6 to nearest E4M3, at least 2^-9
                const uint8_t sb = (uint8_t) __nv_cvt_float_to_fp8(std::max(amax, 6.f * 0.001953125f) / 6.f, __NV_SATFINITE, __NV_E4M3);
                const double s = __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3)));
                cell[kv * hb + h * (hd / kStep) + g] = sb;
                for (int i = 0; i < kStep; i += 2) {
                    const uint8_t c0 = code4(std::max(-6.f, std::min(6.f, (float) (x[h * hd + g * kStep + i] / s))));
                    const uint8_t c1 = code4(std::max(-6.f, std::min(6.f, (float) (x[h * hd + g * kStep + i + 1] / s))));
                    cell[h * hb + g * (kStep / 2) + i / 2] = (uint8_t) (c0 | (c1 << 4));
                    dec[h * hd + g * kStep + i] = ((c0 & 8) ? -1 : 1) * kMag4[c0 & 7] * s;
                    dec[h * hd + g * kStep + i + 1] = ((c1 & 8) ? -1 : 1) * kMag4[c1 & 7] * s;
                }
            }
    } else {   // I8: codes [kv][hd], then an fp16 scale per kKvGroup channels
        __half* scales = reinterpret_cast<__half*>(cell + (size_t) kv * hd);
        for (int g = 0; g < kv * hd / mg::kKvGroup; ++g) {
            float m = 0;
            for (int i = 0; i < mg::kKvGroup; ++i) m = std::max(m, std::fabs(x[g * mg::kKvGroup + i]));
            const __half sc = __float2half_rn(m > 0 ? m / 127.f : 1.f);
            std::memcpy(&scales[g], &sc, 2);
            for (int i = 0; i < mg::kKvGroup; ++i) {
                const int at = g * mg::kKvGroup + i;
                const int c = (int) std::max(-127.f, std::min(127.f, std::nearbyint(x[at] / __half2float(sc))));
                cell[at] = (uint8_t) (int8_t) c;
                dec[at] = __half2float(__float2half_rn((float) c * __half2float(sc)));
            }
        }
    }
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
// `remote` (-1: none) is the first cell in page-locked (device-mapped) host memory, the cells before it on the card;
// `stride_pad` bytes are added to the host region's cell stride, so the two regions' strides differ from a packed vector's.
// Returns the output rows.
std::vector<float> run(const char* name, mg::KvType t, int window, int64_t cap, int64_t pos0, int rows, double q_std, int split,
                       int64_t remote = -1, int64_t stride_pad = 0) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cb = mg::kv_cell_bytes(t, KV, HD);
    const bool streaming = remote >= 0 && remote < cap;
    const int64_t near_cells = streaming ? remote : cap;   // on the card
    const int64_t cs = streaming ? cb : 0;                 // a streamed cache's card region is a stride apart
    const int64_t fcs = streaming ? cb + stride_pad : 0;   // the host region's own stride
    const int64_t far_cells = cap - near_cells;            // in host memory
    std::vector<uint8_t> kc((size_t) (near_cells * cb)), vc(kc.size());
    std::vector<uint8_t> kcfar((size_t) (far_cells * fcs)), vcfar(kcfar.size());
    std::vector<double> kd(kf.size()), vd(vf.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
        const size_t at = (size_t) (p * KV * HD);
        const int64_t cell = p % cap;
        const bool far = cell >= near_cells;
        encode(t, &kf[at], KV, HD, far ? &kcfar[(size_t) ((cell - near_cells) * fcs)] : &kc[(size_t) (cell * (cs ? cs : cb))], &kd[at]);
        encode(t, &vf[at], KV, HD, far ? &vcfar[(size_t) ((cell - near_cells) * fcs)] : &vc[(size_t) (cell * (cs ? cs : cb))], &vd[at]);
    }
    float *dq, *dg, *dout;
    void *dk, *dv;
    void *hk = nullptr, *hv = nullptr, *dkfar = nullptr, *dvfar = nullptr;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    if (far_cells > 0) {   // the streamed cells: page-locked, device-mapped, the kernel's own pointers into it
        ck(cudaHostAlloc(&hk, kcfar.size(), cudaHostAllocMapped | cudaHostAllocPortable));
        ck(cudaHostAlloc(&hv, vcfar.size(), cudaHostAllocMapped | cudaHostAllocPortable));
        std::memcpy(hk, kcfar.data(), kcfar.size());
        std::memcpy(hv, vcfar.data(), vcfar.size());
        ck(cudaHostGetDevicePointer(&dkfar, hk, 0));
        ck(cudaHostGetDevicePointer(&dvfar, hv, 0));
    }
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv_type = t;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv.cs = cs, a.kv.vcs = cs;
    if (far_cells > 0) a.kv.remote = near_cells, a.kv.fcs = fcs, a.kv.fk = dkfar, a.kv.fv = dvfar;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    // the same rows as two calls, split at `split`: other widths and other first positions
    std::vector<float> parts(q.size());
    for (int part = 0; part < 2; ++part) {
        const int r0 = part ? split : 0, n = part ? rows - split : split;
        mg::AttnPrompt b = a;
        const size_t at = (size_t) r0 * H * HD;
        b.q = dq + at, b.gate = dg + at, b.out = dout + at, b.pos0 = pos0 + r0;
        mg::attn_prompt(b, n, nullptr);
    }
    ck(cudaMemcpy(parts.data(), dout, parts.size() * 4, cudaMemcpyDeviceToHost));
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * kd[(size_t) ((j * KV + kh) * HD + i)];
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * vd[(size_t) ((j * KV + kh) * HD + i)];
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    check(std::equal(out.begin(), out.end(), parts.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits as two calls of other widths");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
    if (hk) cudaFreeHost(hk);
    if (hv) cudaFreeHost(hv);
    return out;
}

// A streamed cache of the same layer against the all-resident one: the host cells read over the bus must give the
// resident cache's bits. Below sm_90 both run the whole-block kernel, which is the same arithmetic; from sm_90 the
// streamed chunk runs that kernel over the sm_90 tiles of other widths, so its bits are the reference's, not the
// tensor-copy kernel's (docs/models/museglimmer.md).
void streamed(const char* what, mg::KvType t, int window, int64_t cap, int64_t pos0, int rows, int64_t remote, int64_t stride_pad) {
    const std::vector<float> base = run(what, t, window, cap, pos0, rows, 0.25, 37);
#if BASALT_CUDA_CC < 90
    const std::vector<float> far = run(what, t, window, cap, pos0, rows, 0.25, 37, remote, stride_pad);
    check(std::equal(base.begin(), base.end(), far.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          what);
    (void) base;
#else
    (void) base;
    run(what, t, window, cap, pos0, rows, 0.25, 37, remote, stride_pad);   // the reference checks alone
#endif
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    for (const mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        std::printf("-- %s\n", mg::kv_name(t));
        run("sliding window 2048, ring of 4128, rows 3000..3299", t, 2048, 4128, 3000, 300, 0.25, 37);
        run("global, rows 2048..2347 over every key", t, 0, 2048 + 300, 2048, 300, 0.25, 129);
        run("global, sharp scores, rows 0..199", t, 0, 200, 0, 200, 0.6, 64);
        // --kv-resident: the cells from `remote` on in host memory, one boundary inside a key tile
        streamed("global, 1500 of 2348 cells streamed, rows 2048..2347 read across the boundary", t, 0, 2348, 2048, 300, 1500, 0);
        streamed("sliding window 2048, ring of 4128 with its cells from 3100 on streamed", t, 2048, 4128, 3000, 300, 3100, 0);
        streamed("global, rows 0..199 past 100 streamed cells of 200, a wider host stride", t, 0, 200, 0, 200, 100, 16);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
