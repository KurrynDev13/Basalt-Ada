// src/models/mistral5/prompt_experts_parity.cpp - the prompt's expert products run in slices of the experts against one call
// over all of them, bit for bit: random MXFP4 experts of the model's matrix shape, random routes (some pairs left out).
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernels/cpu/sectors/async.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
namespace mx = basalt::prefill::mxfp8;

#define CHECK(x) \
    do { \
        if ((x) != cudaSuccess) return std::fprintf(stderr, "%s:%d cuda: %s\n", __FILE__, __LINE__, #x), 1; \
    } while (0)

template <class T>
T* alloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, n * sizeof(T) + 4096) != cudaSuccess) throw std::runtime_error("out of device memory");
    cudaMemset(p, 0, n * sizeof(T) + 4096);
    return p;
}
}  // namespace

int main() {
    Geometry g{};
    g.n_expert = 96, g.n_used = 10, g.n_latent = 768, g.n_ff_exp = 4096, g.clamp = 7.0f;
    const int NE = g.n_expert, K = g.n_used, LT = g.n_latent, F = g.n_ff_exp, R = 700, P = R * K;
    std::mt19937 rng(5);

    // block_mxfp4: a UE8M0 scale then 16 bytes of E2M1 pairs for each 32 values; up [F][LT] and down [LT][F] alike in size
    const size_t mat = (size_t) F * (LT / 32) * 17, stride = 2 * mat;
    std::vector<uint8_t> host((size_t) NE * stride);
    for (size_t i = 0; i < host.size(); ++i) host[i] = i % 17 == 0 ? (uint8_t) (121 + rng() % 4) : (uint8_t) rng();
    uint8_t* blobs = alloc<uint8_t>(host.size());
    CHECK(cudaMemcpy(blobs, host.data(), host.size(), cudaMemcpyHostToDevice));
    std::vector<unsigned long long> up(NE), dn(NE);
    for (int e = 0; e < NE; ++e) up[e] = (unsigned long long) (blobs + e * stride), dn[e] = up[e] + mat;
    auto* d_up = alloc<unsigned long long>(NE);
    auto* d_dn = alloc<unsigned long long>(NE);
    CHECK(cudaMemcpy(d_up, up.data(), NE * 8, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_dn, dn.data(), NE * 8, cudaMemcpyHostToDevice));

    // experts 40..47 get no row (a slice with nothing to do); one pair in 50 is left out
    std::vector<int32_t> ids(P);
    for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) {
            int e;
            bool again;
            do {
                e = (int) (rng() % (uint32_t) NE);
                again = e >= 40 && e < 48;
                for (int j = 0; j < k; ++j) again = again || ids[r * K + j] == e;
            } while (again);
            ids[r * K + k] = e;
        }
    for (int i = 0; i < P; i += 50) ids[i] = -1;
    std::vector<float> lat((size_t) R * LT);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float& v : lat) v = normal(rng);

    auto* d_ids = alloc<int32_t>(P);
    auto* d_lat = alloc<float>(lat.size());
    CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_lat, lat.data(), lat.size() * 4, cudaMemcpyHostToDevice));
    ExpertBufs b;
    b.sort_scr = alloc<uint8_t>(basalt::kernels::moe_sort_scratch(P, NE));
    b.bounds = alloc<int32_t>(NE + 1), b.blk = alloc<int32_t>(NE + 1);
    b.tok = alloc<int32_t>(P), b.dst = alloc<int32_t>(P);
    b.xq_h = alloc<uint8_t>(mx::act_bytes(P, F));
    void* xq = alloc<uint8_t>(mx::act_bytes(R, LT));
    mx::quantize_tokens(d_lat, R, LT, LT, xq, nullptr);

    const size_t n_out = (size_t) P * LT;
    auto* d_out = alloc<float>(n_out);
    bool colmajor = false, sectors = false;   // how the products read the down weights: the tier's stored layouts
    const auto run = [&](const std::vector<int>& cuts, std::vector<float>& out) {
        if (cudaMemset(d_out, 0, n_out * 4) != cudaSuccess) return false;
        // junk in everything a run writes before it reads, so a slice that skips a write cannot pass on the last run's data
        for (const auto& [p, bytes] : {std::pair<void*, size_t>{b.sort_scr, basalt::kernels::moe_sort_scratch(P, NE)},
                                       {b.bounds, (size_t) (NE + 1) * 4}, {b.blk, (size_t) (NE + 1) * 4}, {b.tok, (size_t) P * 4},
                                       {b.dst, (size_t) P * 4}, {b.xq_h, mx::act_bytes(P, F)}})
            if (cudaMemset(p, 0xA5, bytes) != cudaSuccess) return false;
        for (size_t i = 0; i + 1 < cuts.size(); ++i)
            expert_products(g, b, d_up, d_dn, xq, R, d_ids, R, P, d_out, nullptr, colmajor, sectors, nullptr, cuts[i], cuts[i + 1]);
        out.resize(n_out);
        return cudaMemcpy(out.data(), d_out, n_out * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    std::vector<float> whole, sliced;
    int failed = 0;
    for (const bool skewed : {false, true}) {
        if (skewed) {   // experts 5 and 70 on every row: many blocks of rows an expert, in two different slices
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < K; ++k) {
                    int32_t& e = ids[r * K + k];
                    if (k < 2) e = k ? 70 : 5;
                    else if (e == 5 || e == 70) e = -1;
                }
            CHECK(cudaMemcpy(d_ids, ids.data(), (size_t) P * 4, cudaMemcpyHostToDevice));
        }
        std::vector<float> by_rows;   // the first layout's rows: the others hold the same weights
        for (const char* layout : {"rows", "columns", "sectors"}) {
            colmajor = !std::strcmp(layout, "columns"), sectors = !std::strcmp(layout, "sectors");
            // the down weights as the tier stores them in this layout: read as anything else, codes would pass for scales
            std::vector<uint8_t> stored = host;
            if (colmajor)
                for (int e = 0; e < NE; ++e) basalt::kernels::cpu::mxfp4_permute_down_colmajor(stored.data() + e * stride + mat, LT, F);
            CHECK(cudaMemcpy(blobs, stored.data(), stored.size(), cudaMemcpyHostToDevice));
            if (sectors) {
                std::vector<uint8_t*> planes(NE);
                for (int e = 0; e < NE; ++e) planes[e] = blobs + e * stride + mat;
                bool valid = false;
                if (!basalt::kernels::resident_mxfp4(planes.data(), NE, false, valid) || !valid)
                    return std::fprintf(stderr, "FAIL the down weights did not go into sectors\n"), 1;
            }
            if (!run({0, NE}, whole))
                return std::fprintf(stderr, "the whole product failed: %s\n", cudaGetErrorString(cudaGetLastError())), 1;
            size_t nonzero = 0;
            for (float v : whole) {
                if (!std::isfinite(v)) return std::fprintf(stderr, "FAIL the whole product wrote a value that is not finite\n"), 1;
                nonzero += v != 0.0f;
            }
            if (nonzero < n_out / 2)
                return std::fprintf(stderr, "FAIL the whole product wrote only %zu of %zu values\n", nonzero, n_out), 1;
            if (by_rows.empty()) by_rows = whole;
            const bool alike = std::memcmp(by_rows.data(), whole.data(), n_out * 4) == 0;
            std::printf("%s routes, down %s, against rows: %s\n", skewed ? "skewed" : "even", layout, alike ? "identical" : "FAIL differs");
            failed += !alike;
            for (const std::vector<int>& cuts :
                 {std::vector<int>{0, 64, NE}, {0, 1, 2, 9, 40, 48, 95, NE}, {0, 17, 34, 51, 68, 85, NE}}) {
                if (!run(cuts, sliced)) return std::fprintf(stderr, "a sliced product failed\n"), 1;
                const bool same = std::memcmp(whole.data(), sliced.data(), n_out * 4) == 0;
                std::printf("%s routes, down %s, %zu slices: %s\n", skewed ? "skewed" : "even", layout, cuts.size() - 1,
                            same ? "identical" : "FAIL differs");
                failed += !same;
            }
        }
    }
    return failed ? 1 : 0;
}
