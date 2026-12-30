// src/models/mistral5/prompt_iq.cpp - group routes by expert and stage each group's weights once.
// Use MMQ on compatible long prompts and the decode products for smaller groups or unsupported layouts.
#include "basalt/core/expert_tier.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/log.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt experts: ") + cudaGetErrorString(e));
}

// MMQ consumes padded, column-interleaved Q8_1 rows and GGML weights. Keep the
// input separate because later groups still need it when the first one scatters.
struct IqTile {
    void* lat_q = nullptr;
    void* q = nullptr;
    float* hidden = nullptr;
    int capacity = 0;

    static bool is_iq(int t) {
        return t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
               t == GGML_TYPE_IQ1_M || t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ3_XXS;
    }

    bool prepare(const bk::NativeExpertLayout& L, void* scratch, size_t bytes, int rows, int pairs) {
        if (L.relu2_cap <= 0 || L.colmajor_down || L.down_sectors || L.up_off ||
            L.n_ff != 4096 || L.n_embd != 768 || !is_iq(L.up_type) || !is_iq(L.d_type) ||
            !mmq::fits(L.up_type, L.n_ff) || !mmq::fits(L.d_type, L.n_embd) ||
            mmq::matrix_bytes(L.up_type, L.n_ff, L.n_embd) != L.down_off ||
            mmq::matrix_bytes(L.d_type, L.n_embd, L.n_ff) != L.bytes - L.down_off) return false;
        const size_t lat_bytes = mmq::q8_bytes(rows, L.n_embd);
        for (capacity = std::min(pairs, iq::kMmqEntries); capacity >= 128; capacity /= 2) {
            const size_t q_bytes = mmq::q8_bytes(capacity, L.n_ff);
            if (lat_bytes + q_bytes + sizeof(float) * capacity * L.n_ff > bytes) continue;
            lat_q = scratch;
            q = static_cast<uint8_t*>(scratch) + lat_bytes;
            hidden = reinterpret_cast<float*>(static_cast<uint8_t*>(q) + q_bytes);
            return true;
        }
        return false;
    }

    void run(mmq::Context& ctx, const bk::NativeExpertLayout& L, iq::Group& h, Work& w,
             int rows, int32_t* ident, float* out, cudaStream_t st) {
        const int n = h.start[h.n];
        int longest = 0;
        for (int j = 0; j < h.n; ++j) {
            h.down[j] = h.ptr[j] + L.down_off;
            longest = std::max(longest, int(h.start[j + 1] - h.start[j]));
        }
        check(cudaMemcpyAsync(w.ex_start, h.start, (h.n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        check(cudaMemcpyAsync(w.ex_ptr, h.ptr, h.n * sizeof(h.ptr[0]), cudaMemcpyHostToDevice, st));
        mmq::gather_q8(lat_q, rows, w.ex_tok + h.first, q, n, L.n_embd, st);
        mmq::Product p;
        p.w_ptrs = reinterpret_cast<const void* const*>(w.ex_ptr);
        p.type = L.up_type;
        p.w_rows = L.n_ff;
        p.w_cols = L.n_embd;
        p.n = h.n;
        p.xq = q;
        p.bounds = w.ex_start;
        p.ids = ident;
        p.total_rows = n;
        p.max_rows = longest;
        p.opt_rows = (n + h.n - 1) / h.n;
        p.dst = hidden;
        p.ld_dst = L.n_ff;
        ctx.run(p, st);
        relu2(hidden, hidden, int64_t(n) * L.n_ff, L.relu2_cap, st);
        mmq::quantize(hidden, nullptr, q, L.d_type, L.n_ff, L.n_ff, n, st);
        check(cudaMemcpyAsync(w.ex_ptr, h.down, h.n * sizeof(h.down[0]), cudaMemcpyHostToDevice, st));
        p.type = L.d_type;
        p.w_rows = L.n_embd;
        p.w_cols = L.n_ff;
        p.ids = w.ex_dst + h.first;
        p.dst = out;
        p.ld_dst = L.n_embd;
        ctx.run(p, st);
    }
};

}  // namespace

void PromptPath::native_experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const bk::NativeExpertLayout& L = m_.pack().experts[(size_t) l].layout;
    Work& w = *w_;
    // all the latents first: `out` can lie over them
    IqTile tile;
    bool use_mmq = rows >= 128 && tile.prepare(L, eb_.xq_h, ExpertBufs::hidden_bytes(g, rows_), rows, rows * g.n_used);
    if (use_mmq && !iq_mmq_) {
        size_t free_bytes = 0, total = 0;
        int device = 0;
        check(cudaGetDevice(&device));
        check(cudaMemGetInfo(&free_bytes, &total));
        use_mmq = free_bytes > mmq::Context::fixup_bytes(device) + (8u << 20);
    }
    if (use_mmq && !iq_mmq_) {
        iq_mmq_ = std::make_unique<mmq::Context>();
        if (!iq_mmq_->reserve_fixup()) {
            iq_mmq_.reset();
            use_mmq = false;
        } else {
            basalt::log::info("basalt mistral5", "IQ MMQ: %d rows, up to %d routes per group", rows, tile.capacity);
        }
    }
    if (use_mmq) {
        mmq::quantize(lat, nullptr, tile.lat_q, L.up_type, L.n_embd, L.n_embd, rows, st);
        mmq::iota(eb_.tok, tile.capacity, st);
    } else {
        const size_t stride = bk::native_q8_1_bytes(g.n_latent);
        for (int r = 0; r < rows; r += 256)
            bk::native_quantize_q8_1(lat + (size_t) r * g.n_latent, (uint8_t*) w.exq + (size_t) r * stride, g.n_latent,
                                     std::min(256, rows - r), st);
    }
    std::vector<int32_t> choices((size_t) rows * g.n_used);
    check(cudaMemcpyAsync(choices.data(), ids, choices.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    check(cudaStreamSynchronize(st));
    // A split expert is read again in each group. With file read-ahead, pack more
    // routes into the same staging slots, bounded by the unused hidden-row scratch.
    core::FileReads* reader = chosen_pin_ ? m_.tier()->prompt_reader() : nullptr;
    int most = reader ? iq::kFileEntries : iq::kEntries;
    if (use_mmq) most = tile.capacity;
    else while (bk::native_expert_scratch_bytes(L, most) > ExpertBufs::hidden_bytes(g, rows_)) most /= 2;
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const core::ExpertTier* tier = m_.tier();
    const void* const* dev = &up_h_[(size_t) l * g.n_expert];   // null: to be copied in (with selective_ only)
    iq::Plan& plan = native_plan_;   // (the stream has just run dry: no copy still reads the plan before)
    plan = iq::group_routes(choices, g.n_expert, g.n_used, selective_ ? stage_n_ : 0,
                            [&](int e) { return dev[e] ? iq::Card : tier->ram_blob(l, e) ? iq::Ram : iq::File; }, most);
    check(cudaMemcpyAsync(w.ex_dst, plan.dst.data(), plan.dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    check(cudaMemcpyAsync(w.ex_tok, plan.tok.data(), plan.tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    if (selective_) chosen_n_ += plan.used;

    const uint64_t slot = m_.stage_slot();
    struct Drain {   // nothing thrown below leaves a read going into a buffer the next prompt frees
        core::FileReads* reader;
        ~Drain() {
            std::string ignored;
            if (reader && reader->busy()) reader->wait(ignored);
        }
    } drain{reader};
    const auto read_ahead = [&](size_t i) {   // group i's experts from the file, once its half's last copies have left the buffer
        if (!reader || i >= plan.groups.size()) return;
        const iq::Group& h = plan.groups[i];
        const size_t b = i % (size_t) banks_;
        check(cudaEventSynchronize(copied_[b]));
        std::vector<core::FileReads::Blob> blobs;
        for (int j = 0; j < h.n; ++j)
            blobs.push_back({m_.pack().experts_range.offset + layer.offset + (uint64_t) h.id[j] * layer.blob_bytes, layer.blob_bytes,
                             chosen_pin_ + (b * stage_n_ + j) * slot});
        reader->start(blobs, /*bulk=*/true);
    };
    size_t first_file = 0;
    while (first_file < plan.groups.size() && plan.groups[first_file].home != iq::File) ++first_file;
    read_ahead(first_file);
    for (size_t i = 0; i < plan.groups.size(); ++i) {
        iq::Group& h = plan.groups[i];
        const size_t b = i % (size_t) banks_;
        if (h.home == iq::Card) {
            for (int j = 0; j < h.n; ++j) h.ptr[j] = (unsigned long long) dev[h.id[j]];
        } else {
            const bool filed = h.home == iq::File && reader;
            std::string err;
            if (filed && !reader->wait(err)) throw std::runtime_error(err);
            chosen_copied_ += h.n, chosen_file_ += h.home == iq::File ? h.n : 0;
            check(cudaStreamWaitEvent(copy_, done_[b], 0));
            for (int j = 0; j < h.n; ++j) {
                const size_t at = (b * stage_n_ + j) * slot;
                h.ptr[j] = (unsigned long long) (staging_ + at);
                const uint8_t* from = filed ? chosen_pin_ + at : tier->host_blob(l, h.id[j]);
                if (!from) throw std::runtime_error("prompt experts: an expert has no copy to read");
                if (filed || tier->pinned_blob(l, h.id[j]))
                    batch_dst_.push_back(staging_ + at), batch_src_.push_back(from), batch_len_.push_back(layer.blob_bytes);
                else
                    check(cudaMemcpyAsync(staging_ + at, from, layer.blob_bytes, cudaMemcpyHostToDevice, copy_));
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
            check(cudaEventRecord(copied_[b], copy_));
            check(cudaStreamWaitEvent(st, copied_[b], 0));
            if (h.home == iq::File) read_ahead(i + 1);
        }
        if (use_mmq) {
            tile.run(*iq_mmq_, L, h, w, rows, eb_.tok, out, st);
        } else {
            check(cudaMemcpyAsync(w.ex_ptr, h.ptr, h.n * sizeof(h.ptr[0]), cudaMemcpyHostToDevice, st));
            check(cudaMemcpyAsync(w.ex_start, h.start, (h.n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            check(cudaMemcpyAsync(w.ex_ng, &h.n, sizeof(int32_t), cudaMemcpyHostToDevice, st));
            bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst + h.first, w.ex_tok + h.first, h.n, h.start[h.n],
                                      w.exq, eb_.xq_h, out, st);
        }
        if (h.home != iq::Card) check(cudaEventRecord(done_[b], st));
    }
}

}  // namespace basalt::models::mistral5
