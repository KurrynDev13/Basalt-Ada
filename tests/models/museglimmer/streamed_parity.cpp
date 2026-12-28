// tests/models/museglimmer/streamed_parity.cpp - the streamed KV cache (--kv-resident: the cells from `remote` on in
// page-locked device-mapped host memory, `fcs` bytes a cell, kernels.hpp SegKv) through the kernels the prompt parity
// test does not reach: the decode attention (attn_decode) in every format, the cache's preparation (attn_prep) and the
// tree window's compaction (tree_compact). Each case runs the all-resident cache and the streamed one and must give the
// same bits, and the written cells and the attention's output are checked against a double-precision CPU reference at
// real model geometry (32 query heads over 2 key/value heads of 128). The remote boundary sits inside a key tile and
// the host region's cell stride differs from the card region's. Exits 77 without a GPU.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;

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

// ---- the formats' cells from their definitions (kernels.hpp kv_cell_bytes, kv_fp4.cuh)
const double kMag4[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double e4m3_value(uint8_t b) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3))); }
uint8_t e4m3_code(float v) { return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
uint8_t code4(float v) {   // kv_fp4.cuh kv4_code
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
void encode(mg::KvType t, const float* x, uint8_t* cell, double* dec) {
    if (t == mg::KvType::F16) {
        for (int i = 0; i < KV * HD; ++i) {
            const __half h = __float2half_rn(x[i]);
            std::memcpy(cell + 2 * i, &h, 2);
            dec[i] = __half2float(h);
        }
    } else if (t == mg::KvType::F8) {
        for (int i = 0; i < KV * HD; ++i) {
            cell[i] = e4m3_code(x[i]);
            dec[i] = e4m3_value(cell[i]);
        }
    } else if (t == mg::KvType::N4) {   // codes [KV][HD / 2], then an E4M3 scale per 16 channels
        constexpr int kStep = mg::kKvGroup4;
        const int hb = HD / 2;
        for (int h = 0; h < KV; ++h)
            for (int g = 0; g < HD / kStep; ++g) {
                float amax = 0.f;
                for (int i = 0; i < kStep; ++i) amax = std::max(amax, std::fabs(x[h * HD + g * kStep + i]));
                const uint8_t sb = e4m3_code(std::max(amax, 6.f * 0.001953125f) / 6.f);   // kv4_scale_code
                const double s = e4m3_value(sb);
                cell[KV * hb + h * (HD / kStep) + g] = sb;
                for (int i = 0; i < kStep; i += 2) {
                    const uint8_t c0 = code4(std::max(-6.f, std::min(6.f, (float) (x[h * HD + g * kStep + i] / s))));
                    const uint8_t c1 = code4(std::max(-6.f, std::min(6.f, (float) (x[h * HD + g * kStep + i + 1] / s))));
                    cell[h * hb + g * (kStep / 2) + i / 2] = (uint8_t) (c0 | (c1 << 4));
                    dec[h * HD + g * kStep + i] = ((c0 & 8) ? -1 : 1) * kMag4[c0 & 7] * s;
                    dec[h * HD + g * kStep + i + 1] = ((c1 & 8) ? -1 : 1) * kMag4[c1 & 7] * s;
                }
            }
    } else {   // I8: codes [KV][HD], then an fp16 scale per kKvGroup channels
        __half* scales = reinterpret_cast<__half*>(cell + (size_t) KV * HD);
        for (int g = 0; g < KV * HD / mg::kKvGroup; ++g) {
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

// A cell's decoded values [KV][HD] as the kernel reads them.
void decode_cell(mg::KvType t, const uint8_t* cell, double* out) {
    if (t == mg::KvType::F16) {
        for (int i = 0; i < KV * HD; ++i) {
            __half h;
            std::memcpy(&h, cell + 2 * i, 2);
            out[i] = __half2float(h);
        }
    } else if (t == mg::KvType::F8) {
        for (int i = 0; i < KV * HD; ++i) out[i] = e4m3_value(cell[i]);
    } else if (t == mg::KvType::N4) {
        const int hb = HD / 2;
        for (int h = 0; h < KV; ++h)
            for (int i = 0; i < HD; ++i) {
                const uint8_t b = cell[h * hb + i / 2];
                const int c = (i & 1) ? b >> 4 : b & 15;
                out[h * HD + i] = ((c & 8) ? -1 : 1) * kMag4[c & 7] * e4m3_value(cell[KV * hb + h * (HD / mg::kKvGroup4) + i / mg::kKvGroup4]);
            }
    } else {
        const __half* scales = reinterpret_cast<const __half*>(cell + (size_t) KV * HD);
        for (int i = 0; i < KV * HD; ++i) out[i] = (double) (int8_t) cell[i] * __half2float(scales[i / mg::kKvGroup]);
    }
}

// ---- the streamed cache's two regions in host-side vectors, for random cell contents and for comparing them
struct Regions {
    int64_t cap = 0, remote = 0, cs = 0, fcs = 0;
    std::vector<uint8_t> k, v, kfar, vfar;
    uint8_t* cell(int kind, int64_t cell) {
        std::vector<uint8_t>& b = cell < remote ? (kind ? v : k) : (kind ? vfar : kfar);
        const int64_t at = cell < remote ? cell * cs : (cell - remote) * fcs;
        return b.data() + at;
    }
};

Regions make_regions(int64_t cap, int64_t remote, int64_t cs, int64_t fcs, std::mt19937& g) {
    Regions r;
    r.cap = cap, r.remote = remote, r.cs = cs, r.fcs = fcs;
    const int64_t far = cap - remote;
    r.k.resize((size_t) (remote * cs)), r.v.resize(r.k.size());
    r.kfar.resize((size_t) (far * fcs)), r.vfar.resize(r.kfar.size());
    for (uint8_t& b : r.k) b = (uint8_t) g();
    for (uint8_t& b : r.v) b = (uint8_t) g();
    for (uint8_t& b : r.kfar) b = (uint8_t) g();
    for (uint8_t& b : r.vfar) b = (uint8_t) g();
    return r;
}

// Uploads the two regions: the card's plain device memory, the host's page-locked and device-mapped.
struct DeviceKv {
    void *dk = nullptr, *dv = nullptr, *hk = nullptr, *hv = nullptr, *dkfar = nullptr, *dvfar = nullptr;
    mg::SegKv seg;
    DeviceKv(const Regions& r, bool streamed) {
        ck(cudaMalloc(&dk, std::max<size_t>(r.k.size(), 16)));
        ck(cudaMalloc(&dv, std::max<size_t>(r.v.size(), 16)));
        ck(cudaMemcpy(dk, r.k.data(), r.k.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dv, r.v.data(), r.v.size(), cudaMemcpyHostToDevice));
        seg.k = dk, seg.v = dv, seg.cap = r.cap, seg.cs = r.cs, seg.vcs = r.cs;
        if (streamed) {
            ck(cudaHostAlloc(&hk, std::max<size_t>(r.kfar.size(), 16), cudaHostAllocMapped | cudaHostAllocPortable));
            ck(cudaHostAlloc(&hv, std::max<size_t>(r.vfar.size(), 16), cudaHostAllocMapped | cudaHostAllocPortable));
            std::memcpy(hk, r.kfar.data(), r.kfar.size());
            std::memcpy(hv, r.vfar.data(), r.vfar.size());
            ck(cudaHostGetDevicePointer(&dkfar, hk, 0));
            ck(cudaHostGetDevicePointer(&dvfar, hv, 0));
            seg.remote = r.remote, seg.fcs = r.fcs, seg.fk = dkfar, seg.fv = dvfar;
        }
    }
    // the cache's bytes back on the host: the card's and the host's regions
    void read_back(const Regions& r, std::vector<uint8_t>& k, std::vector<uint8_t>& v, std::vector<uint8_t>& kfar,
                   std::vector<uint8_t>& vfar) const {
        k.resize(r.k.size()), v.resize(r.v.size());
        kfar.resize(r.kfar.size()), vfar.resize(r.vfar.size());
        ck(cudaDeviceSynchronize());
        ck(cudaMemcpy(k.data(), dk, r.k.size(), cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(v.data(), dv, r.v.size(), cudaMemcpyDeviceToHost));
        if (r.kfar.size()) {
            std::memcpy(kfar.data(), hk, r.kfar.size());
            std::memcpy(vfar.data(), hv, r.vfar.size());
        }
    }
    ~DeviceKv() {
        cudaFree(dk), cudaFree(dv);
        if (hk) cudaFreeHost(hk);
        if (hv) cudaFreeHost(hv);
    }
};

// ---- the decode attention over a streamed cache against the all-resident one and a double reference

std::vector<uint16_t> decode_run(mg::KvType t, int window, int64_t cap, int64_t pos0, int rows, int64_t remote, int64_t stride_pad,
                                 bool reference) {
    const int64_t keys = pos0 + rows;
    const int64_t cb = mg::kv_cell_bytes(t, KV, HD);
    std::mt19937 rng(9001 + window + (int) pos0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate(q.size()), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * 0.25);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const bool streaming = remote >= 0 && remote < cap;
    const int64_t near_cells = streaming ? remote : cap, fcs = streaming ? cb + stride_pad : 0;
    std::mt19937 g(77 + window);
    Regions r = make_regions(cap, near_cells, cb, fcs, g);
    std::vector<double> kd((size_t) keys * KV * HD), vd(kd.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
        const int64_t cell = p % cap;
        encode(t, &kf[(size_t) p * KV * HD], r.cell(0, cell), &kd[(size_t) p * KV * HD]);
        encode(t, &vf[(size_t) p * KV * HD], r.cell(1, cell), &vd[(size_t) p * KV * HD]);
    }
    std::vector<int32_t> pos((size_t) rows);
    for (int i = 0; i < rows; ++i) pos[(size_t) i] = (int32_t) (pos0 + i);
    float *dq = nullptr, *dg = nullptr, *scr = nullptr;
    int32_t* dp = nullptr;
    uint16_t* act = nullptr;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dp, pos.size() * 4));
    ck(cudaMalloc(&scr, mg::attn_scratch_floats(rows, H, HD) * 4));
    ck(cudaMalloc(&act, q.size() * 2));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dp, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
    DeviceKv kv(r, streaming);
    mg::Attn a;
    a.q = dq, a.pos = dp, a.gate = dg, a.ld_gate = (int64_t) H * HD;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = window > 0 ? HD / 2 : 0, a.sh.window = window;
    a.kv_type = t, a.kv.c[0] = kv.seg, a.max_keys = window > 0 ? window : cap;
    a.scratch = scr, a.act = act;
    mg::attn_decode(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<uint16_t> out(q.size());
    ck(cudaMemcpy(out.data(), act, out.size() * 2, cudaMemcpyDeviceToHost));
    // each row alone (a block of one row) against the call's rows sharing a block's tiles
    if (reference) {
        std::vector<uint16_t> alone(out.size());
        for (int i = 0; i < rows; ++i) {
            mg::Attn o = a;
            const size_t at = (size_t) i * H * HD;
            o.q = dq + at, o.pos = dp + i, o.gate = dg + at, o.act = act + at;
            mg::attn_decode(o, 1, nullptr);
        }
        ck(cudaMemcpy(alone.data(), act, alone.size() * 2, cudaMemcpyDeviceToHost));
        check(std::equal(out.begin(), out.end(), alone.begin()), "a decode row alone gives its row's bits");
    }
    if (reference) {   // the reference in double over the decoded keys and values: fp32 q, softmax in double
        double max_err = 0, sum_sq = 0, ref_sq = 0;
        std::vector<double> s;
        for (int i = 0; i < rows; ++i) {
            const int64_t p = pos0 + i, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
            for (int h = 0; h < H; ++h) {
                const int kh = h / G;
                s.assign((size_t) (p - lo + 1), 0.0);
                double mx = -1e300;
                for (int64_t j = lo; j <= p; ++j) {
                    double d = 0;
                    for (int k = 0; k < HD; ++k) d += (double) q[((size_t) i * H + h) * HD + k] * kd[(size_t) ((j * KV + kh) * HD + k)];
                    s[(size_t) (j - lo)] = d;
                    mx = std::max(mx, d);
                }
                double l = 0;
                for (double& x : s) l += (x = std::exp(x - mx));
                for (int k = 0; k < HD; ++k) {
                    double o = 0;
                    for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * vd[(size_t) ((j * KV + kh) * HD + k)];
                    const size_t at = ((size_t) i * H + h) * HD + k;
                    o = o / l / (1.0 + std::exp(-(double) gate[at]));
                    const double got = basalt::kernels::f32_from_bf16(out[at]);
                    const double e = std::fabs(o - got);
                    max_err = std::max(max_err, e);
                    sum_sq += e * e, ref_sq += o * o;
                }
            }
        }
        const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
        std::printf("  decode rows %lld..%lld window %d: max abs error %.3g, relative rms %.3g\n", (long long) pos0,
                    (long long) (pos0 + rows - 1), window, max_err, rel);
        check(rel < 5e-3 && max_err < 5e-2, "decode against the double reference");
    }
    cudaFree(dq), cudaFree(dg), cudaFree(dp), cudaFree(scr), cudaFree(act);
    return out;
}

void decode_streamed(const char* what, mg::KvType t, int window, int64_t cap, int64_t pos0, int rows, int64_t remote,
                     int64_t stride_pad) {
    std::printf("-- %s (%s)\n", what, mg::kv_name(t));
    const std::vector<uint16_t> base = decode_run(t, window, cap, pos0, rows, -1, 0, false);
    const std::vector<uint16_t> far = decode_run(t, window, cap, pos0, rows, remote, stride_pad, true);
    check(base == far, "the streamed decode gives the all-resident cache's bits");
}

// ---- the cache's preparation (attn_prep) written across the remote boundary
void prep_streamed(mg::KvType t, int window, float rope_base) {
    const bool ring = window > 0;   // a window layer rotates every pair (N4 keeps it fp16, as the model does)
    const mg::KvType kt = mg::layer_kv(t, ring);
    const int rot = ring ? HD / 2 : 0;
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD), cs = cb + 32, fcs = cb + 16;
    const int64_t cap = 64, remote = 32;
    constexpr int rows = 12;
    const int32_t pos[rows] = {26, 27, 28, 29, 30, 31, 32, 33, 34, 40, 50, 60};
    std::printf("-- %s preparation, %s cells, %s\n", mg::kv_name(t), mg::kv_name(kt),
                rot ? "a window layer (every pair rotated)" : "a global layer (no rotation)");
    std::mt19937 g(11 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), k((size_t) rows * KV * HD), v(k.size());
    for (float& x : q) x = nd(g);
    for (float& x : k) x = nd(g) * (g() % 5 == 0 ? 8.f : 1.f);
    for (float& x : v) x = nd(g) * 0.7f;
    std::vector<float> lo(mg::rope_lo_floats(HD)), hi(mg::rope_hi_floats(HD, cap));
    mg::rope_tables(HD, rot, (double) rope_base, cap, lo.data(), hi.data());
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dlo = nullptr, *dhi = nullptr, *qo = nullptr;
    int32_t* dp = nullptr;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dk, k.size() * 4));
    ck(cudaMalloc(&dv, v.size() * 4));
    ck(cudaMalloc(&dlo, lo.size() * 4));
    ck(cudaMalloc(&dhi, hi.size() * 4));
    ck(cudaMalloc(&qo, q.size() * 4));
    ck(cudaMalloc(&dp, sizeof pos));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dlo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dhi, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dp, pos, sizeof pos, cudaMemcpyHostToDevice));
    const float q_scale = 0.08838835f, eps = 1e-5f;
    mg::Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = H * HD, p.ldk = p.ldv = KV * HD, p.pos = dp;
    p.q_scale = q_scale, p.rope = {dlo, dhi}, p.eps = eps;
    p.sh.n_head = H, p.sh.n_kv = KV, p.sh.rot = rot, p.sh.window = window;
    p.kv_type = kt, p.q_out = qo;
    // the all-resident cache
    std::mt19937 bytes(5 + window);
    Regions res = make_regions(cap, cap, cs, 0, bytes);
    DeviceKv resident(res, false);
    mg::Prep pr = p;
    pr.kv.c[0] = resident.seg;
    mg::attn_prep(pr, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> qr(q.size()), qs(q.size());
    ck(cudaMemcpy(qr.data(), qo, qr.size() * 4, cudaMemcpyDeviceToHost));
    // the streamed cache: the cells from `remote` on in page-locked host memory, their own stride; every cell starts as the
    // resident's bytes (the bytes a format does not write included, so the two compare byte for byte), the stride's tail
    // past `cb` a sentinel the writers must leave alone
    std::mt19937 bytes2(5 + window);
    const Regions sent = make_regions(cap, remote, cs, fcs, bytes2);
    Regions st;
    st.cap = cap, st.remote = remote, st.cs = cs, st.fcs = fcs;
    st.k = sent.k, st.v = sent.v, st.kfar = sent.kfar, st.vfar = sent.vfar;
    for (int64_t c = 0; c < cap; ++c)
        for (int kind = 0; kind < 2; ++kind) std::memcpy(st.cell(kind, c), res.cell(kind, c), (size_t) cb);
    DeviceKv streamed(st, true);
    mg::Prep ps = p;
    ps.kv.c[0] = streamed.seg;
    mg::attn_prep(ps, rows, nullptr);
    ck(cudaDeviceSynchronize());
    ck(cudaMemcpy(qs.data(), qo, qs.size() * 4, cudaMemcpyDeviceToHost));
    check(std::equal(qr.begin(), qr.end(), qs.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "prepared queries: the streamed cache's bits are the resident's");
    // resident's cells and the streamed's, both back on the host
    std::vector<uint8_t> rk, rv, rkf, rvf, sk, sv, skf, svf;
    resident.read_back(res, rk, rv, rkf, rvf);
    streamed.read_back(st, sk, sv, skf, svf);
    // the written cells: the streamed bytes are the resident's, in both regions, the padding left as it was
    bool same_cells = true, pad_kept = true;
    for (int r = 0; r < rows; ++r) {
        const int64_t cell = pos[r] % cap;
        for (int kind = 0; kind < 2; ++kind) {
            const std::vector<uint8_t>& a = kind ? rv : rk;
            const uint8_t* b = kind ? sv.data() : sk.data();
            const uint8_t* want = &a[(size_t) (cell * cs)];
            const uint8_t* got = cell < remote ? b + (size_t) (cell * cs)
                                                : (kind ? svf.data() : skf.data()) + (size_t) ((cell - remote) * fcs);
            same_cells &= std::memcmp(want, got, (size_t) cb) == 0;
            if (cell >= remote) {
                const uint8_t* pad = got + cb;
                const uint8_t* sentinel = (kind ? sent.vfar.data() : sent.kfar.data()) +
                                          (size_t) ((cell - remote) * fcs) + cb;
                pad_kept &= std::memcmp(pad, sentinel, (size_t) (fcs - cb)) == 0;
            }
        }
    }
    check(same_cells, "the prepared cells: the streamed cache's bytes are the resident's");
    check(pad_kept, "the host region's padding bytes are left as they were");
    // the reference: the normalized (and rotated) keys and the values, quantized to the format's cells
    double worst[2] = {0, 0};
    // the format's step: fp16 is exact (its own rounding is the only error), I8 amax / 127, N4 amax / 6, F8 an E4M3
    // code's spacing, amax / 16, with its scale the group's amax
    const double allow = kt == mg::KvType::I8 ? 1.5 : kt == mg::KvType::N4 ? 2.0 : kt == mg::KvType::F8 ? 1.5 : 1.0;
    for (int r = 0; r < rows; ++r) {
        for (int kind = 0; kind < 2; ++kind) {   // 0: the keys (normed, rotated), 1: the values as projected
            const int64_t cell = pos[r] % cap;
            const uint8_t* got = cell < remote ? (kind ? sv.data() : sk.data()) + (size_t) (cell * cs)
                                                : (kind ? svf.data() : skf.data()) + (size_t) ((cell - remote) * fcs);
            const std::vector<uint8_t>& ref = kind ? rv : rk;
            const uint8_t* want = ref.data() + (size_t) (cell * cs);
            double dec_got[KV * HD], dec_want[KV * HD];
            decode_cell(kt, got, dec_got);
            decode_cell(kt, want, dec_want);
            for (int h = 0; h < KV; ++h) {
                double x[HD];
                if (kind) {
                    for (int i = 0; i < HD; ++i) x[i] = v[(size_t) ((r * KV + h) * HD + i)];
                } else {
                    double ss = 0;
                    for (int i = 0; i < HD; ++i) ss += (double) k[(size_t) ((r * KV + h) * HD + i)] * k[(size_t) ((r * KV + h) * HD + i)];
                    const double inv = 1.0 / std::sqrt(ss / HD + eps);
                    for (int i = 0; i < HD; ++i) x[i] = k[(size_t) ((r * KV + h) * HD + i)] * inv;
                    if (rot) {
                        const float2* lr = reinterpret_cast<const float2*>(lo.data()) + (size_t) (pos[r] & 255) * (HD / 2);
                        const float2* hr = reinterpret_cast<const float2*>(hi.data()) + (size_t) (pos[r] >> 8) * (HD / 2);
                        for (int i = 0; i < rot; ++i) {
                            const double c = (double) hr[i].x * lr[i].x - (double) hr[i].y * lr[i].y;
                            const double sn = (double) hr[i].y * lr[i].x + (double) hr[i].x * lr[i].y;
                            const double a = x[i], b = x[i + HD / 2];
                            x[i] = a * c - b * sn;
                            x[i + HD / 2] = b * c + a * sn;
                        }
                    }
                }
                const int grp = kt == mg::KvType::I8 ? mg::kKvGroup : kt == mg::KvType::N4 ? mg::kKvGroup4 : HD;
                for (int g0 = 0; g0 < HD; g0 += grp) {
                    double amax = 0;
                    for (int i = 0; i < grp; ++i) amax = std::max(amax, std::fabs(x[g0 + i]));
                    const double step = kt == mg::KvType::F16 ? amax / 2048.0 : kt == mg::KvType::F8 ? amax / 16.0
                                        : kt == mg::KvType::I8 ? amax / 127.0 : amax / 6.0;
                    for (int i = 0; i < grp; ++i) {
                        const int at = h * HD + g0 + i;
                        const double e = std::fabs(dec_got[at] - x[g0 + i]) / (step > 1e-12 ? step : 1e-12);
                        worst[kind] = std::max(worst[kind], e);
                    }
                }
            }
        }
    }
    std::printf("  prepared cells against the double reference, in %s steps: keys %.3f, values %.3f\n", mg::kv_name(kt),
                worst[0], worst[1]);
    char what[128];
    std::snprintf(what, sizeof what, "prepared keys within %.1f step of the reference", allow);
    check(worst[0] <= allow, what);
    std::snprintf(what, sizeof what, "prepared values within %.1f step of the reference", allow);
    check(worst[1] <= allow, what);
    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dlo), cudaFree(dhi), cudaFree(qo), cudaFree(dp);
}

// ---- the tree window's compaction (tree_compact) with sources and destinations on both sides of `remote`
// `packed`: the cache's strides are 0 (kernels.hpp SegKv::cs), its cells side by side `cb` bytes apart
void compact_case(const char* what, mg::KvType kt, bool packed) {
    const int64_t cb = mg::kv_cell_bytes(kt, KV, HD);
    const int64_t cap = 64, remote = packed ? cap : 32, w0 = 26;
    const int32_t path[8] = {0, 2, 4, 6, 8, 10, 12, 14};
    const int len = 8;
    const int64_t cs = packed ? 0 : cb + 32, fcs = cb + 16;
    std::printf("-- tree compaction, %s, %s, resident stride %lld, host stride %lld\n", what, mg::kv_name(kt),
                (long long) cs, (long long) (packed ? 0 : fcs));
    std::mt19937 g(31 + (int) kt + (packed ? 3 : 0));
    Regions r = make_regions(cap, remote, packed ? cb : cs, packed ? 0 : fcs, g);
    Regions want = r;
    // the compaction's copies, in the order the kernel makes them (sources are never overwritten before being read)
    for (int k = 1; k < len; ++k)
        if (path[k] != k)
            for (int kind = 0; kind < 2; ++kind)
                std::memcpy(want.cell(kind, (w0 + k) % cap), r.cell(kind, (w0 + path[k]) % cap), (size_t) cb);
    DeviceKv kv(r, !packed);
    if (packed) kv.seg.cs = kv.seg.vcs = 0;
    mg::TreeCompact t;
    t.c[0] = kv.seg, t.n = 1, t.cell_bytes[0] = (int32_t) cb, t.w0 = w0, t.len = len;
    std::memcpy(t.path, path, sizeof path);
    mg::tree_compact(t, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<uint8_t> k, v, kfar, vfar;
    kv.read_back(r, k, v, kfar, vfar);
    if (packed) check(k == want.k && v == want.v, "the compacted packed cells are the expected bytes");
    else {
        check(k == want.k && v == want.v, "the compacted resident cells and their padding are the expected bytes");
        check(kfar == want.kfar && vfar == want.vfar, "the compacted host cells and their padding are the expected bytes");
    }
}

void compact_streamed() {
    compact_case("a streamed cache's fp16 layer", mg::KvType::F16, false);
    compact_case("a streamed cache's nvfp4 layer", mg::KvType::N4, false);
    compact_case("a packed cache's int8 layer", mg::KvType::I8, true);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    for (const mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        decode_streamed("global, rows 2048..2055 read across cells 2051 on streamed", t, 0, 2048 + 8, 2048, 8, 2051, 16);
        decode_streamed("window 2048, ring of 4128, rows 3000..3007 read across cells 3003 on streamed", t, 2048, 4128, 3000, 8,
                        3003, 16);
        prep_streamed(t, 2048, 5e5f);   // a sliding-window layer: every pair rotated
        prep_streamed(t, 0, 5e5f);      // a global layer: no rotation
    }
    compact_streamed();
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
