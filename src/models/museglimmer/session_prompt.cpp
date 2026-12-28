// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/vision/video.hpp"

#include <mutex>

namespace basalt::models::museglimmer {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (the server's turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (!img_pending_.empty()) {
        if (r.pos <= img_pending_pos_) img_pending_.clear();
        else if (model::Result f = flush_pending_images(true); !f.ok()) return f;
    }
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (pager_ && r.pos < (int64_t) hist_.size()) pager_->trim(r.pos, stream_);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    PromptDmaCtx dma_ctx{};
    const PromptDmaCtx* dma_ptr = nullptr;
    if (pager_ && !m_.cut().split() && sh_->far_stage_slab != nullptr && sh_->far_stream != nullptr) {
        dma_ctx.h_host_chunk_ptrs = pager_->h_host_chunk_ptrs.data();
        dma_ctx.n_global = pager_->pl.n_layers;
        dma_ctx.h_page_table = pager_->h_page_table.data();
        dma_ctx.far_stage_slab = sh_->far_stage_slab;
        dma_ctx.far_stage_slab_bytes = sh_->far_stage_slab_bytes;
        dma_ctx.far_stage_cb = sh_->far_stage_cb;
        dma_ctx.far_stream = sh_->far_stream;
        dma_ctx.far_ready[0] = sh_->far_ready[0];
        dma_ctx.far_ready[1] = sh_->far_ready[1];
        dma_ctx.far_done[0] = sh_->far_done[0];
        dma_ctx.far_done[1] = sh_->far_done[1];
        if (pager_->kvmem && !r.beside) dma_ctx.pager = pager_.get();
        dma_ptr = &dma_ctx;
    }
    int windows = 0;
    bool used_dma = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, prompt_chunk(g_) - at % prompt_chunk(g_));
        bool piece_img = false;
        if (r.images && r.n_images > 0) {
            for (int k = 0; k < r.n_images; ++k) {
                const model::PrefillImageSpan& s = r.images[k];
                if (s.n_rows > 0 && s.pos < at + n && s.pos + s.n_rows > at) { piece_img = true; break; }
            }
        }
        const bool prompt_path = piece_img || (at + n - 1) % prompt_chunk(g_) >= kRows;
        if (pager_)
            pager_->prepare_write(at, at + n, prompt_path ? ps : stream_, /*skip_sticky_inv=*/true);
        if (prompt_path) {   // the prompt path
            if (!m_.cut().split() && !sh_->prompt.unpark(err))
                return {model::Status::Error, "museglimmer: " + err};
            try {
                if (m_.cut().split()) {
                    if (piece_img) return {model::Status::Error, "museglimmer: mixed pictures on a split"};
                    split_prompt(r.tokens + t0, nullptr, n, at);
                } else {
                    if (dma_ptr) used_dma = true;
                    if (piece_img)
                        sh_->prompt.mixed(r.tokens + t0, r.images, r.n_images, n, at, caches_, ps, r.beside, -1, dma_ptr);
                    else
                        sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, dma_ptr);
                }
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (!piece_img && ds_) sh_->prompt.draft_commit(*ds_, n, at, ps);
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (piece_img) {
                const size_t hbase = hist_.size();
                for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
                for (int k = 0; k < r.n_images; ++k) {
                    const model::PrefillImageSpan& s = r.images[k];
                    const int64_t a = std::max<int64_t>(s.pos, at);
                    const int64_t b = std::min<int64_t>(s.pos + s.n_rows, at + n);
                    for (int64_t row = a; row < b; ++row) hist_[hbase + (size_t) (row - at)] = g_.image_token;
                }
            } else {
                hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            }
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            const int64_t keys = stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, keys, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (pager_) pager_->seal_committed(r.pos + t0, prompt_path ? ps : stream_);
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (pager_) pager_->invalidate_sticky_all(ps);
    if (ps != stream_ && cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the prompt failed"};
    if (!m_.cut().split() && m_.sessions() <= 1 && !r.beside) sh_->prompt.park();
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
namespace {
// A failed or cancelled image must also return the projections before any decode graph can run.
struct ReturnWorkspace {
    vision::ImageEncoder* encoder;
    ~ReturnWorkspace() { if (encoder) encoder->release(); }
};
}  // namespace

model::Result Session::lend_encoder() {
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed"};
    if (m_.shared_region()) {
        if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "museglimmer: prompt buffers still in use"};
        enc.set_lender({[](uint64_t, std::string&) { return true; }, [model = &m_] {
            if (!model->restore_projections()) {
                basalt::log::error("basalt museglimmer", "cannot restore GGUF projections after vision, stopping before decode");
                std::abort();
            }
        }});
        return {};
    }
    // ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until they come back
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    // Park what the card can lend a picture whose region is `want` bytes: the prompt path's buffers first, then the
    // captured decode graphs and the far-KV staging slab when those are not enough; returns the card's free bytes after
    // that. The graphs are released whether or not the slab is still resident, and the free bytes are measured only
    // after every cudaFree has drained so the lender's avail/room figures match what the encoder actually opens with.
    const auto reclaim = [this, sh, spare](uint64_t want) {
        sh->prompt.park();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (free_b < want + spare) {
            graphs_.clear();
            if (sh->far_stage_slab != nullptr) {
                sh->park_far_stage();
                if (pager_) pager_->invalidate_sticky_all(stream_);
            }
            cudaDeviceSynchronize();
            cudaMemGetInfo(&free_b, &total_b);
        }
        return free_b;
    };
    enc.set_lender({[this, sh, spare, reclaim](uint64_t want, std::string& e) {
                        const size_t free_b = reclaim(want);
                        if (free_b >= want + spare) return true;
                        std::string ue;
                        if (!sh->unpark_far_stage(ue)) basalt::log::error("basalt museglimmer", "far-KV staging: %s", ue.c_str());
                        e = "no device memory for the image encoder (" + std::to_string((unsigned long long) (want >> 20)) +
                            " MiB beside the card's " + std::to_string((unsigned long long) (spare >> 20)) + " MiB spare; " +
                            std::to_string((unsigned long long) (free_b >> 20)) + " MiB free with the prompt path's buffers lent)";
                        return false;
                    },
                    [sh] {
                        std::string e;
                        if (!sh->unpark_far_stage(e)) {
                            basalt::log::error("basalt museglimmer",
                                               "far-KV staging lent to the image encoder cannot come back: %s", e.c_str());
                        }
                    },
                    [sh, spare, reclaim, this](uint64_t want) -> uint64_t {
                        // With the dedicated reserve, size every picture against that single contiguous pool only. Do not
                        // add ordinary free VRAM: open() cannot combine two allocations, and a plan that exceeds the
                        // reserve is what released the pool and made token counts drift with external VRAM pressure.
                        const uint64_t rb = m_.encoder().reserve_bytes();
                        if (rb) return rb;
                        (void) want;
                        const size_t free_b = reclaim(want);
                        return (uint64_t) free_b > spare ? (uint64_t) free_b - spare : 0;
                    }});
    return {};
}

model::Result Session::spill_kv_for_vision() {
    if (vision_spilled_ || pager_ == nullptr || !pager_->kvmem || m_.cut().split()) return {};
    if (pooled_.empty() || pooled_[0].backed() <= 0) return {};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the session stream failed before the KV spill"};
    std::string err;
    if (!pooled_[0].detach_cells(m_.kv_pool(0), vision_spill_, err))
        return {model::Status::Error, "museglimmer: " + err};
    vision_spilled_ = pooled_[0].cells_detached();
    if (vision_spilled_)
        basalt::log::info("basalt museglimmer", "vision: moved %.0f MiB of full-attention KV to host RAM to free VRAM for the image encoder",
                          (double) vision_spill_.size() / 1048576.0);
    return {};
}

model::Result Session::restore_kv_after_vision() {
    if (!vision_spilled_) return {};
    bool refused = false;
    std::string err;
    if (!pooled_[0].reattach_cells(m_.kv_pool(0), vision_spill_, stream_, refused, err))
        return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    vision_spilled_ = false;
    std::vector<uint8_t>().swap(vision_spill_);
    basalt::log::info("basalt museglimmer", "vision: restored the full-attention KV to VRAM");
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    std::lock_guard<std::mutex> lock(vision::encoder_mutex());
    if (model::Result s = spill_kv_for_vision(); !s.ok()) return s;
    if (model::Result r = lend_encoder(); !r.ok()) {
        (void) restore_kv_after_vision();
        return r;
    }
    ReturnWorkspace guard{&m_.encoder()};
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.w, grid.h, err)) return {model::Status::Error, "museglimmer: " + err};
    return {};
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), decoded at
// their own size, each pair resized to the video plan and encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    std::lock_guard<std::mutex> lock(vision::encoder_mutex());
    if (model::Result s = spill_kv_for_vision(); !s.ok()) return s;
    if (model::Result r = lend_encoder(); !r.ok()) {
        (void) restore_kv_after_vision();
        return r;
    }
    vision::ImageEncoder& enc = m_.encoder();
    ReturnWorkspace guard{&enc};
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.source_size = true;
    vo.max_held_pixels = 1ll << 30;   // the frames at their own size, 3 GiB of RGB at most
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) return {model::Status::Error, "museglimmer: " + err};
    const int n = (int) v.indices.size();
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) return {model::Status::Error, "museglimmer: " + err};
    groups = (n + 1) / 2;
    const vision::ImagePlan p = vision::plan_video(v.canvas.w, v.canvas.h, vg);
    grid = {p.cols, p.rows};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() {
    std::lock_guard<std::mutex> lock(vision::encoder_mutex());
    m_.encoder().release();
    if (vision_spilled_) {
        if (model::Result r = restore_kv_after_vision(); !r.ok())
            basalt::log::error("basalt museglimmer", "vision: %s", r.message.c_str());
    }
}

model::Result Session::prefill_embeddings_now(const float* rows, int n_rows, int64_t pos) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    if (pager_ && pos < (int64_t) hist_.size()) pager_->trim(pos, stream_);
    {
        std::lock_guard<std::mutex> lock(vision::encoder_mutex());
        m_.encoder().release();   // the prompt path's buffers back, should a request read rows without images_done
    }
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string err;
    const int E = g_.n_embd;
    if (!m_.cut().split() && !sh_->prompt.unpark(err))
        return {model::Status::Error, "museglimmer: " + err};
    PromptDmaCtx dma_ctx{};
    const PromptDmaCtx* dma_ptr = nullptr;
    if (pager_ && !m_.cut().split() && sh_->far_stage_slab != nullptr && sh_->far_stream != nullptr) {
        dma_ctx.h_host_chunk_ptrs = pager_->h_host_chunk_ptrs.data();
        dma_ctx.n_global = pager_->pl.n_layers;
        dma_ctx.h_page_table = pager_->h_page_table.data();
        dma_ctx.far_stage_slab = sh_->far_stage_slab;
        dma_ctx.far_stage_slab_bytes = sh_->far_stage_slab_bytes;
        dma_ctx.far_stage_cb = sh_->far_stage_cb;
        dma_ctx.far_stream = sh_->far_stream;
        dma_ctx.far_ready[0] = sh_->far_ready[0];
        dma_ctx.far_ready[1] = sh_->far_ready[1];
        dma_ctx.far_done[0] = sh_->far_done[0];
        dma_ctx.far_done[1] = sh_->far_done[1];
        if (pager_->kvmem) dma_ctx.pager = pager_.get();
        dma_ptr = &dma_ctx;
    }
    bool used_dma = false;
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, prompt_chunk(g_) - at % prompt_chunk(g_));
        if (pager_) pager_->prepare_write(at, at + n, stream_, /*skip_sticky_inv=*/true);
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at);
            else {
                if (dma_ptr) used_dma = true;
                sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_, -1, dma_ptr);
            }
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
        if (pager_) pager_->seal_committed(pos + t0, stream_);
    }
    if (pager_) pager_->invalidate_sticky_all(stream_);
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    if (!m_.cut().split() && m_.sessions() <= 1) sh_->prompt.park();
    stale_ = false;
    return {};
}

// Consecutive pictures are contiguous embedding rows. Reading each picture as its own small prompt piece makes every
// GEMM, weight conversion and active-KV build pay the fixed cost for only ~1300 rows (about half speed on 49 images).
// Buffer contiguous picture rows in host RAM and flush them as canonical full chunks, keeping only a partial tail.
model::Result Session::flush_pending_images(bool force) {
    if (img_pending_.empty()) return {};
    const int E = g_.n_embd;
    const int chunk = prompt_chunk(g_);
    while (!img_pending_.empty()) {
        const int avail = (int) (img_pending_.size() / (size_t) E);
        const int64_t base = img_pending_pos_;
        const int64_t to_boundary = chunk - base % chunk;
        const int take = (int) std::min<int64_t>(avail, to_boundary);
        if (!force && avail < to_boundary) break;
        if (model::Result r = prefill_embeddings_now(img_pending_.data(), take, base); !r.ok()) {
            img_pending_.clear();
            return r;
        }
        img_pending_.erase(img_pending_.begin(), img_pending_.begin() + (size_t) take * E);
        img_pending_pos_ += take;
    }
    if (img_pending_.empty()) img_pending_pos_ = 0;
    return {};
}

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (!img_pending_.empty()) {
        const int64_t end = img_pending_pos_ + (int64_t) (img_pending_.size() / (size_t) g_.n_embd);
        if (pos <= img_pending_pos_) img_pending_.clear();   // a new request starts before the buffered run
        else if (pos != end) {
            if (model::Result f = flush_pending_images(true); !f.ok()) return f;
            if (!img_pending_.empty() && img_pending_pos_ != pos)
                return {model::Status::Error, "museglimmer: picture rows out of order"};
        }
    }
    if (img_pending_.empty()) img_pending_pos_ = pos;
    const int E = g_.n_embd;
    img_pending_.insert(img_pending_.end(), rows, rows + (size_t) n_rows * E);
    return flush_pending_images(false);
}

}  // namespace basalt::models::museglimmer
