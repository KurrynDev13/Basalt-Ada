// tests/kernels/native_expert_parity_gateless.cpp - a gateless squared-ReLU expert (no gate rows: h = relu(c tanh(u /
// c))^2) in MXFP4 at a 768-wide latent and 4,096 inner values, three ways: the float reference over ggml's dequantized
// rows, the CPU tier (native_fmt_gateless) and the GPU's grouped kernel (native_expert_gateless). Each differs from the
// reference by its activation rounding only; each token's rows are the same bits alone and beside the others.
#include "native_expert_parity.hpp"
#include "basalt/kernels/expert_plan.hpp"

namespace native_expert_parity_test {

static int gateless_pair(cudaStream_t s, ggml_type up, ggml_type down) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr float cap = 16.f;
    std::printf("gateless pair %d/%d\n", (int) up, (int) down);
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(up, down, GH, GF, f, err)) {
        std::printf("gateless: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(up, down, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    if (L.bytes != f.bytes || L.down_off != f.down_off) {
        std::printf("gateless: the GPU layout (%zu, down at %zu) and the CPU's (%zu, down at %zu) disagree\n", L.bytes,
                    L.down_off, f.bytes, f.down_off);
        return 1;
    }
    // the blob: random rows quantized by ggml, [up GF x GH | down GH x GF]
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<uint8_t> blob(f.bytes);
    const auto* tf = ggml_get_type_traits(up);
    const auto* td = ggml_get_type_traits(down);
    if (!tf->from_float_ref || !td->from_float_ref) {
        blob = synthetic_blob(f, 5);
        // IQ grid values include a sub-block multiplier. Keep the random rows on the same scale as MXFP4.
        const uint16_t scale = 0x0C00;  // 2^-12
        for (size_t off = 0; off < f.down_off; off += ggml_type_size(up))
            std::memcpy(blob.data() + off, &scale, 2);
        for (size_t off = f.down_off; off < f.bytes; off += ggml_type_size(down))
            std::memcpy(blob.data() + off, &scale, 2);
    }
    std::vector<float> U((size_t) GF * GH), D((size_t) GH * GF), row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
        if (tf->from_float_ref) tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
        tf->to_float(blob.data() + r * f.up_row, U.data() + r * GH, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
        if (td->from_float_ref) td->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
        td->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * GF, GF);
    }
    std::normal_distribution<float> xd(0.f, 8.f);   // wide enough that the cap bites on some rows
    std::vector<float> x((size_t) NT * GH);
    for (auto& v : x) v = xd(rng);
    // (a) the float reference
    std::vector<float> ref((size_t) NT * GH), got_c((size_t) NT * GH), got_g((size_t) NT * GH);
    int capped = 0;
    for (int k = 0; k < NT; ++k) {
        std::vector<double> h((size_t) GF);
        for (int64_t r = 0; r < GF; ++r) {
            double u = 0;
            for (int64_t i = 0; i < GH; ++i) u += (double) U[r * GH + i] * x[k * GH + i];
            capped += std::fabs(u) > cap;
            const double v = std::max(cap * std::tanh(u / cap), 0.0);
            h[r] = v * v;
        }
        for (int64_t r = 0; r < GH; ++r) {
            double o = 0;
            for (int64_t i = 0; i < GF; ++i) o += (double) D[r * GF + i] * h[i];
            ref[k * GH + r] = (float) o;
        }
    }
    // (b) the CPU tier
    {
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>(GF));
        const void* a[NT];
        float* fp[NT];
        const void* hp[NT];
        float* op[NT];
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_act(f, x.data() + k * GH, act[k].data());
            a[k] = act[k].data();
            fp[k] = ff[k].data();
        }
        cpu::native_gu_rows(f, blob.data(), a, NT, fp, 0, (int) GF);
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_h(f, ff[k].data(), hq[k].data());
            hp[k] = hq[k].data();
            op[k] = got_c.data() + k * GH;
        }
        cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) GH);
        std::vector<float> one((size_t) GH);
        size_t differ = 0;
        for (int k = 0; k < NT; ++k) {
            const void* h1[1] = {hp[k]};
            float* o1[1] = {one.data()};
            cpu::native_down_rows(f, blob.data(), h1, 1, o1, 0, (int) GH);
            differ += std::memcmp(one.data(), got_c.data() + k * GH, GH * 4) != 0;
        }
        const double r = rel(got_c, ref);
        std::printf("gateless cpu: rel %.2e vs float (%d of %lld inner values past the cap); a token alone: %s\n", r,
                    capped, (long long) (NT * GF), differ ? "MISMATCH" : "bitwise equal");
        if (r > 2e-2 || differ) ++failures;
    }
    // (c) the GPU: one group holding the NT entries, then each entry alone
    {
        void *dblob, *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dblob, blob.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NT * GH / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(NT, GF));
        cudaMalloc((void**) &dout, (size_t) NT * GH * 4);
        cudaMalloc((void**) &dptr, 8);
        cudaMalloc((void**) &dstart, 8);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, NT * 4);
        cudaMalloc((void**) &dtok, NT * 4);
        cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        const unsigned long long p = (unsigned long long) dblob;
        const int32_t st[2] = {0, NT}, one = 1, idx[NT] = {0, 1, 2};
        cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, idx, NT * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, idx, NT * 4, cudaMemcpyHostToDevice);
        basalt::kernels::quantize_q8_1_rows((const float*) dx, NT, GH, dxq, s);
        basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, NT, dxq, dscr, dout, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got_g.data(), dout, got_g.size() * 4, cudaMemcpyDeviceToHost);
        bool same = true;
        std::vector<float> alone((size_t) GH);
        for (int k = 0; k < NT; ++k) {
            const int32_t w1[2] = {0, 1};
            cudaMemcpy(dstart, w1, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, idx + k, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, idx, 4, cudaMemcpyHostToDevice);
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, 1, dxq, dscr, dout, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(alone.data(), dout, GH * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(alone.data(), got_g.data() + k * GH, GH * 4) == 0;
        }
        const double r = rel(got_g, ref);
        std::printf("gateless gpu: rel %.2e vs float, %.2e vs the CPU; a token alone: %s\n", r, rel(got_g, got_c),
                    same ? "bitwise equal" : "MISMATCH");
        if (r > 2e-2 || !same || cudaGetLastError() != cudaSuccess) ++failures;
        // microbench: one window token through the expert
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i)
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, 1, dxq, dscr, dout, s);
        cudaStreamSynchronize(s);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        std::printf("bench gateless expert 768x4096, one token: %.1f us (%.0f GB/s)\n", us, blob.size() / us / 1e3);
        for (void* q : {dblob, dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
            cudaFree(q);
    }
    return failures;
}

// A window may choose the last expert repeatedly, or none of its experts may be on the card.
static int wide_plan(cudaStream_t s, int ne, int rows, bool empty) {
    constexpr int k = 10;
    const int n = rows * k;
    std::vector<int32_t> ids(n), order;
    std::vector<unsigned long long> table(ne);
    for (int e = 0; e < ne; ++e) table[e] = empty || e == 1 ? 0 : 1ull + e;
    for (int i = 0; i < n; ++i) ids[i] = i % k == 0 ? ne - 1 : (17 * i + 1) % ne;
    for (int i = 0; i < n; ++i)
        if (table[ids[i]]) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    int32_t* d;
    unsigned long long* blobs;
    if (cudaMalloc(&d, (4 * n + 3) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&blobs, (ne + n) * sizeof(*blobs)) != cudaSuccess) return 1;
    cudaMemcpy(d, ids.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(blobs, table.data(), ne * 8, cudaMemcpyHostToDevice);
    basalt::kernels::moe_plan(d, rows, k, ne, blobs, blobs + ne, d + n, d + 2 * n + 2, d + 2 * n + 3,
                              d + 3 * n + 3, s);
    std::vector<int32_t> result(3 * n + 3);
    std::vector<unsigned long long> ptr(n);
    bool ok = cudaStreamSynchronize(s) == cudaSuccess &&
              cudaMemcpy(result.data(), d + n, result.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(ptr.data(), blobs + ne, n * 8, cudaMemcpyDeviceToHost) == cudaSuccess;
    int ng = 0;
    for (int j = 0; j < (int) order.size(); ++j) {
        const int i = order[j];
        if (!j || ids[i] != ids[order[j - 1]]) {
            ok = ok && result[ng] == j && ptr[ng] == table[ids[i]];
            ++ng;
        }
        ok = ok && result[n + 3 + j] == i && result[2 * n + 3 + j] == i / k;
    }
    ok = ok && result[n + 2] == ng && result[ng] == (int) order.size();
    cudaFree(d);
    cudaFree(blobs);
    if (!ok) std::printf("FAIL moe_plan experts=%d rows=%d empty=%d\n", ne, rows, (int) empty);
    return ok ? 0 : 1;
}

int check_gateless(cudaStream_t s) {
    int failures = 0;
    for (int ne : {255, 256, 257, 512}) {
        failures += wide_plan(s, ne, 16, true);
        failures += wide_plan(s, ne, 16, false);
    }
    failures += wide_plan(s, 512, 400, false);
    failures += gateless_pair(s, GGML_TYPE_MXFP4, GGML_TYPE_MXFP4);
    failures += gateless_pair(s, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS);
    failures += gateless_pair(s, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S);
    return failures;
}

}  // namespace native_expert_parity_test
