// src/models/mistral5/prompt_iq.cpp - a prompt chunk's routed experts in the formats the tensor cores do not read: the
// decode windows' products over the staged layer, the chunk's pairs grouped by expert so each one's weights are read once.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt experts: ") + cudaGetErrorString(e));
}

}  // namespace

void PromptPath::native_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const bk::NativeExpertLayout& L = m_.pack().experts[(size_t) l].layout;
    Work& w = *w_;
    // all the latents first: `out` can lie over them
    const size_t stride = bk::native_q8_1_bytes(g.n_latent);
    for (int r = 0; r < rows; r += 256)
        bk::native_quantize_q8_1(lat + (size_t) r * g.n_latent, (uint8_t*) w.exq + (size_t) r * stride, g.n_latent,
                                 std::min(256, rows - r), st);
    std::vector<int32_t> choices((size_t) rows * g.n_used);
    check(cudaMemcpyAsync(choices.data(), ids, choices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    // the scratch is the tensor-core products' hidden rows, which this layer does not use
    int most = iq::kEntries;
    while (bk::native_expert_scratch_bytes(L, most) > ExpertBufs::hidden_bytes(g, rows_)) most /= 2;
    iq::Plan& plan = native_plan_;   // (the stream has just run dry: no copy still reads the plan before)
    plan = iq::group_routes(choices, g.n_expert, g.n_used, 0, [](int) { return iq::Card; }, most);
    check(cudaMemcpyAsync(w.ex_dst, plan.dst.data(), plan.dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w.ex_tok, plan.tok.data(), plan.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    for (iq::Group& h : plan.groups) {
        for (int j = 0; j < h.n; ++j) h.ptr[j] = (unsigned long long) up_h_[(size_t) l * g.n_expert + h.id[j]];
        check(cudaMemcpyAsync(w.ex_ptr, h.ptr, h.n * sizeof(h.ptr[0]), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_start, h.start, (h.n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_ng, &h.n, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst + h.first, w.ex_tok + h.first, h.n, h.start[h.n],
                                  w.exq, eb_.xq_h, out, st);
    }
}

}  // namespace basalt::models::mistral5
