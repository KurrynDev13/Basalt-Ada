// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include <cstdint>

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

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

double e2m1(int c) {
    constexpr double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}
double e4m3(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    double v = m ? (1.0 + m / 8.0) : 1.0;
    if (e == 0) v = m / 8.0 * 0.015625;
    else if (e < 15) v *= std::pow(2.0, e - 7);
    else if (m < 7) v *= 256.0;   // e == 15, m < 7: finite, (1 + m / 8) * 2^8
    else return std::numeric_limits<double>::quiet_NaN();   // e == 15, m == 7
    return s ? -v : v;
}

// The model's embedding geometry: width 6656, a table of NR rows.
void run_embed(const char* name) {
    constexpr int E = 6656;
    constexpr int64_t NR = 256;
    const int64_t SCALES = ((NR + 127) / 128) * (E / 64) * 512 + 512;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> cd(0, 255);
    std::vector<uint8_t> table((size_t) NR * (E / 2) + SCALES);
    for (auto& b : table) b = (uint8_t) cd(rng);
    for (size_t i = (size_t) NR * (E / 2); i < table.size(); ++i)
        if (table[i] == 0x7F || table[i] == 0xFF) table[i] = 0x00;   // finite: e==15,m==7 is nan
    float scale_h = 1.0f;
    float* d_scale = nullptr;
    ck(cudaMalloc(&d_scale, 4));
    ck(cudaMemcpy(d_scale, &scale_h, 4, cudaMemcpyHostToDevice));
    uint8_t* d_table = nullptr;
    ck(cudaMalloc(&d_table, table.size()));
    ck(cudaMemcpy(d_table, table.data(), table.size(), cudaMemcpyHostToDevice));
    const auto run_rows = [&](const std::vector<int32_t>& tok) {
        const int rows = (int) tok.size();
        int32_t* d_tok = nullptr;
        float* d_out = nullptr;
        ck(cudaMalloc(&d_tok, rows * 4));
        ck(cudaMalloc(&d_out, rows * E * 4));
        ck(cudaMemcpy(d_tok, tok.data(), rows * 4, cudaMemcpyHostToDevice));
        mg::embed_rows(d_table, d_scale, NR, d_tok, rows, E, 1e-5f, d_out, nullptr, true);
        ck(cudaDeviceSynchronize());
        std::vector<float> out(rows * E);
        ck(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
        cudaFree(d_tok), cudaFree(d_out);
        return out;
    };
    const auto reference = [&](int64_t t) {
        std::vector<double> row(E, 0.0);
        double ss = 0.0;
        const uint8_t* codes = table.data() + t * (E / 2);
        for (int b = 0; b < E / 2; ++b) {
            const uint8_t c = codes[b];
            const double gs = (double) e4m3(table[(size_t) NR * (E / 2) + bk::nvfp4p::scale_index(t, b / 8, E)]) * (double) scale_h;
            const double lo = e2m1(c & 15) * gs, hi = e2m1(c >> 4) * gs;
            row[2 * b] = lo, row[2 * b + 1] = hi;
            ss += lo * lo + hi * hi;
        }
        const double inv = 1.0 / std::sqrt(ss / E + 1e-5);
        for (double& v : row) v *= inv;
        return row;
    };
    // the batch: tokens across the row-block and tile boundaries of the scale layout
    std::vector<int32_t> tok = {0, 1, 31, 32, 63, 127, 128, 255, 5};
    const std::vector<float> out = run_rows(tok);
    double worst = 0.0, worst_rel = 0.0;
    bool finite = true;
    for (int r = 0; r < (int) tok.size(); ++r) {
        const std::vector<double> row = reference(tok[r]);
        for (int i = 0; i < E; ++i) {
            const double v = out[(size_t) r * E + i];
            if (!std::isfinite(v)) { finite = false; continue; }
            const double d = std::abs(row[i] - v);
            worst = std::max(worst, d);
            worst_rel = std::max(worst_rel, d / std::max(1e-6, std::abs(row[i])));
        }
    }
    // token independence: the same token alone and at another batch position give the same bits
    bool independent = true;
    for (int64_t t : {0, 31, 128, 255}) {
        const std::vector<float> alone = run_rows({(int32_t) t});
        const std::vector<int32_t> batch = {(int32_t) t, 7, (int32_t) t};
        const std::vector<float> in_batch = run_rows(batch);
        for (int i = 0; i < E; ++i)
            if (std::memcmp(&alone[i], &in_batch[i], 4) != 0 || std::memcmp(&alone[i], &in_batch[2 * E + i], 4) != 0)
                independent = false;
    }
    check(finite && worst < 1e-3 && worst_rel < 1e-3 && independent,
          (std::string(name) + " embed parity (worst " + std::to_string(worst) + ", rel " + std::to_string(worst_rel) + ")").c_str());
    cudaFree(d_table), cudaFree(d_scale);
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const int64_t ks = cell_bytes + (decode ? 16 : 0), vs = cell_bytes + (decode ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride));
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(value / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    value = (float) code * scale;
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    // room for a quantized cache's cells as fp16, as the prompt path gives it
    if (type != mg::KvType::F16 && !decode) {
        a.stage_bytes = (size_t) cap * KV * HD * 2;
        ck(cudaMalloc(&a.stage_k, a.stage_bytes));
        ck(cudaMalloc(&a.stage_v, a.stage_bytes));
    }
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        ck(cudaMalloc(&scratch, mg::attn_scratch_floats(n, H, HD) * sizeof(float)));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size());
    attend(rows, out.data());
    attend(rows, again.data());
    // Check every seventh row and the last. The prompt rounds its queries to fp16.
    // Decode keeps the residual as a second term, so compare against the full query.
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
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
                for (int i = 0; i < HD; ++i)
                    d += (decode ? (double) qr[i] : fp16(qr[i])) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    attend(1, again.data());
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv), cudaFree(a.stage_k), cudaFree(a.stage_v);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, long global prompt over a full ring", 0, 4096, 0, 4096, 0.25, mg::KvType::I8);
    run("int8, long global prompt at the chunk boundary", 0, 8192, 4096, 2048, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run_embed("embed");
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
