// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_iq.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

// And in a sliced pass also its shared-expert rows, latents (FP32 and MXFP8), choices, weights, the experts' rows and the
// sorted pairs, all chunks' in one set.
uint64_t hidden_pair_bytes(const Geometry& g) { return (uint64_t) g.n_ff_exp * 17 / 16 + 16; }   // MXFP8 planes
uint64_t sliced_row_bytes(const Geometry& g) {
    return pass_row_bytes(g) + (uint64_t) g.n_embd * 4 + (uint64_t) g.n_latent * 5 + (uint64_t) g.n_used * (12 * 4 + (uint64_t) g.n_latent * 4);
}

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    // The MTP layer runs on the window path. Its MXFP4 weights do not require full-layer prompt staging.
    const auto& layers = m_.pack().experts;
    selective_ = !m_.tier()->peer() && std::none_of(layers.begin(), layers.begin() + m_.geo().n_moe, [](const ExpertLayer& e) {
        return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
    });
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    pass_bytes_ = 0;
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (file_buf_) cudaFreeHost(file_buf_);
    file_buf_ = nullptr;
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    chunks_.clear();
    hold_ = defer_ = false;
}

int PromptPath::pass_limit() const { return selective_ ? 1 : sliced_ && began_ ? kSlicedChunks : kPassChunks; }

void PromptPath::use(int s) {
    const Chunk& c = chunks_[(size_t) s];
    w_->streams = c.streams, w_->io = c.io;
    if (sliced_) w_->upd = c.upd, w_->lat = c.lat, w_->rw = c.rw, w_->ex_rows = c.ex_rows, w_->ids = c.ids;
}

bool PromptPath::begin(cudaStream_t st, int rows, int left, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) {   // a fresh read tries the widest buffers and two staging layers again
        fit_ = kMaxChunk;
        stage_layers_ = 2;
    }
    // A sliced plan counts its passes over the read it was made for: a longer one is planned again, at any width.
    if (began_ && sliced_) {
        if (left <= planned_) return true;
        fit_ = kMaxChunk;
        stage_layers_ = 2;
    }
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && !sliced_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        limit_ = kSlicedChunks;
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return selective_ ? std::min(most, iq::kGroup) : most;
    };
    // the room: the buffers, and the staging rings of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    sliced_ = false;
    slice_ = kSlice;
    const bool can_slice = prompt_tight_staging() && !selective_ && tier->peers().empty() &&
                           std::all_of(m_.pack().experts.begin(), m_.pack().experts.begin() + NL, [](const ExpertLayer& e) {
                               return e.gu_type == kTypeMxfp4 && e.d_type == kTypeMxfp4;
                           });
    const auto staging_bytes = [&] {
        return sliced_ ? 2 * (uint64_t) std::min(most, slice_) * slot : (uint64_t) stage_layers_ * (uint64_t) most * slot;
    };
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + staging_bytes();   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            // sliced, each pass reads every expert again: the widest chunk that fits, a step at a time
            rows_ = fit_ = std::max(kMinChunk, sliced_ ? rows_ - kMinChunk : rows_ / 2);
            if (!sliced_)
                basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                                  (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && can_slice && !sliced_ && most > kSlice) {   // a layer in slices: the staging no longer grows with the experts
            sliced_ = true;
            rows_ = want, fit_ = kMaxChunk;   // the new mode's widest is still to be found
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent && sliced_ && slice_ > kMinSlice) {   // narrower slices: smaller rings
            slice_ /= 2;
            rows_ = want, fit_ = kMaxChunk;
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (prompt_tight_staging() && !lent && !sliced_ && !selective_ && stage_layers_ > 1) {   // one staging ring instead of two: half the expert copies
            stage_layers_ = 1;
            rows_ = want, fit_ = kMaxChunk;   // the new mode's widest is still to be found
            own = work_bytes(rows_) + kMargin;
            basalt::log::info("basalt mistral5", "prompt path: one staging layer (the card is %llu MiB short for two)",
                              (unsigned long long) (short_b >> 20));
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (!selective_ && !sliced_ && most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + staging_bytes();
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    // Sliced, a pass of several chunks copies each slice once for all of them, and the copies are most of a chunk's time.
    // The plan with the fewest passes over the read, then the widest slice (small ones cost copy calls and overlap), then the
    // widest chunk (less of the dense work's overhead).
    if (sliced_) {
        const int64_t read = std::max({rows, left, 1});
        struct Plan {
            int slice, w, n, passes;
            uint64_t need;
        };
        std::vector<Plan> plans;
        const int widest = rows_;
        for (int slice = slice_; slice >= kMinSlice; slice /= 2)
            for (int w = widest; w >= kMinChunk; w -= kMinChunk) {
                const uint64_t base = work_bytes(w) + kMargin + 2 * (uint64_t) std::min(most, slice) * slot;
                for (int n = (int) std::min<int64_t>(limit_, (read + w - 1) / w); n >= 1; --n)
                    plans.push_back({slice, w, n, (int) ((read + (int64_t) n * w - 1) / ((int64_t) n * w)),
                                     base + (uint64_t) (n - 1) * w * sliced_row_bytes(g) +
                                         (n > g.n_used ? (uint64_t) n * w * hidden_pair_bytes(g) : 0)});
            }
        std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) {
            return std::tie(a.passes, b.slice, b.w, a.n) < std::tie(b.passes, a.slice, a.w, b.n);
        });
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        sliced_n_ = 1;
        uint64_t refused = UINT64_MAX;   // a lend that failed: nothing as large is asked for again
        for (const Plan& p : plans) {
            if (p.need > avail) {
                if (p.need >= refused) continue;
                if (!(tier->partial_lend() && tier->lend(p.need))) {
                    refused = p.need;
                    continue;
                }
                tier->settle();
                most = most_off();
            }
            slice_ = p.slice, rows_ = p.w, sliced_n_ = p.n;
            break;
        }
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    if (sliced_) stage_layers_ = 2;
    stage_n_ = sliced_ ? std::min(most, slice_) : most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = (size_t) stage_layers_ * (size_t) stage_n_ * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    chunks_.assign(1, {w_->streams, w_->io, w_->upd, w_->lat, w_->rw, w_->ex_rows, w_->ids, eb_, xq_lat_});
    if (selective_) {
        if (most && tier->reads_open() &&
            cudaHostAlloc((void**) &file_buf_, 2 * (size_t) most * slot, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            file_buf_ = nullptr;   // mapped file fallback
        }
        began_ = true;
        return true;
    }
    if (sliced_) pass = sliced_n_;
    // A sliced pass of several: every chunk's latents, choices, weights and experts' rows in one run of memory each, chunk
    // after chunk, so that a product reads an expert's weights once for the whole pass's rows: a narrow chunk alone gives an
    // expert too few rows to fill the product's tiles. The hidden rows do not grow with every chunk (hidden_, below).
    if (sliced_ && pass > 1) {
        bool ok = true;
        const auto take = [&](size_t b) {
            pass_bytes_ += b;
            return ok ? core::device_take(bufs_, b, ok) : nullptr;
        };
        const size_t R = (size_t) rows_, P = R * g.n_used, LT = (size_t) g.n_latent, G = (size_t) pass;
        // chunk 0's own give their room to the runs
        for (void* own_buf : {(void*) w_->lat, (void*) w_->ids, (void*) w_->ex_rows}) {
            cudaFree(own_buf);
            std::erase(bufs_, own_buf);
        }
        w_->lat = nullptr, w_->ids = nullptr, w_->ex_rows = nullptr;
        float* lat = (float*) take((size_t) pass * R * LT * 4);
        int32_t* ids = (int32_t*) take((size_t) pass * P * 4);
        float* ex_rows = (float*) take((size_t) pass * P * LT * 4);
        pass_bytes_ -= R * LT * 4 + P * 4 + P * LT * 4;   // chunk 0's own, freed above: work_bytes counts them
        ExpertBufs eb = chunks_[0].eb;
        eb.sort_scr = take(bk::moe_sort_scratch((int) (G * P), g.n_expert));
        // The hidden rows: an expert takes at most one pair a row, so a range of one expert needs the pass's rows. One chunk's
        // (rows x n_used pairs) hold that for up to n_used chunks; a longer pass has its own.
        hidden_ = std::max(pass, g.n_used) * rows_;
        if (pass > g.n_used) eb.xq_h = take(mx::act_bytes(hidden_, g.n_ff_exp));
        for (int s = 0; ok && s < pass; ++s) {
            if (s > 0) chunks_.push_back(chunks_[0]);
            Chunk& c = chunks_.back();
            c.lat = lat + (size_t) s * R * LT, c.ids = ids + (size_t) s * P, c.ex_rows = ex_rows + (size_t) s * P * LT;
            if (s > 0) {
                c.streams = (float*) take(R * kStreams * g.n_embd * 4);
                c.io = (int32_t*) take(2 * R * 4);
                c.upd = (float*) take(R * g.n_embd * 4);
                c.rw = (float*) take(P * 4);
            }
            if (s != 0) continue;
            c.eb = eb;
            c.eb.bounds = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
            c.eb.blk = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
            c.eb.tok = (int32_t*) take(G * P * 4), c.eb.dst = (int32_t*) take(G * P * 4), c.eb.exp = (int32_t*) take(G * P * 4);
            c.xq_lat = take(mx::act_bytes((int64_t) (G * R), (int64_t) LT));
        }
        if (!ok) {   // fewer chunks a pass
            const cudaError_t e = cudaGetLastError();
            free_all();
            if (e != cudaErrorMemoryAllocation) {
                err = std::string("cannot allocate the prompt pass: ") + cudaGetErrorString(e);
                return false;
            }
            limit_ = pass / 2;
            return begin(st, rows, left, windows, err);
        }
    }
    for (int s = 1; !sliced_ && s < pass; ++s) {
        bool ok = true;
        const auto take = [&](size_t b) { return ok ? core::device_take(bufs_, b, ok) : nullptr; };
        const size_t R = (size_t) rows_;
        Chunk c = chunks_[0];
        c.streams = (float*) take(R * kStreams * g.n_embd * 4);
        c.io = (int32_t*) take(2 * R * 4);
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        chunks_.push_back(c);
    }
    use(0);
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    units_.clear();
    first_unit_.assign((size_t) NL + 1, 0);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        first_unit_[(size_t) l] = (int) units_.size();
        units_.push_back({l, 0, 0, 0, NE});
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                if (sliced_ && k > 0 && k % stage_n_ == 0) {   // the unit's ring is full: the next slice starts at this expert
                    units_.back().k1 = k, units_.back().e1 = e;
                    units_.push_back({l, k, k, e, NE});
                }
                const int in_ring = sliced_ ? k % stage_n_ : k;
                dev = staging_ + ((size_t) ((units_.size() - 1) % stage_layers_) * stage_n_ + in_ring) * slot;
                Staged x{in_ring, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                ++k;
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + m_.pack().experts[(size_t) l].layout.down_off;
        }
        units_.back().k1 = k;
    }
    first_unit_[(size_t) NL] = (int) units_.size();
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    if (sliced_)
        basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows, each layer's experts in slices of %d", rows_, slice_);
    planned_ = std::max(rows, left);
    limit_ = kSlicedChunks;
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    if (used_) {
        basalt::log::info("basalt mistral5", "prompt experts: %lld used, %lld copied, %lld from file",
                          (long long) used_, (long long) transfers_, (long long) file_count_);
        used_ = transfers_ = file_count_ = 0;
    }
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    return work_bytes(rows_) + pass_bytes_ + (staging_ ? (uint64_t) stage_layers_ * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int u) {
    const Unit& unit = units_[(size_t) u];
    const int l = unit.l, b = u % stage_layers_;
    const std::span<const Staged> staged = std::span(ram_[(size_t) l]).subspan((size_t) unit.k0, (size_t) (unit.k1 - unit.k0));
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : staged)
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : staged) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : staged) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : staged) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : staged) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_ || selective_) return;
    for (int b = 0; b < stage_layers_; ++b) cudaEventRecord(done_[b], st);   // the chunk before's last reads of the staging come first
    for (int u = 0; u < std::min(stage_layers_, (int) units_.size()); ++u) issue(u);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, int e0, int e1, bool rebase) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    if (e1 < 0) e1 = NE;
    if (e0 == 0 && !rebase) bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    const int n = e1 - e0;   // bounds hold positions in the sorted rows, so a sub-range of them reads and writes those rows
    mx::plan_blocks(b.bounds + e0, n, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs + e0;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = n;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds + e0;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks(max_pairs, n);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    up.relu2_base = rebase ? b.bounds + e0 : nullptr;   // the hidden rows from this range's first pair
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs + e0;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.act_base = up.relu2_base;
    dn.relu2_base = nullptr;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    if (selective_) return iq_experts(l, lat, ids, rows, out, st);
    if (defer_) return;
    Chunk c;
    c.lat = const_cast<float*>(lat), c.ids = const_cast<int32_t*>(ids), c.ex_rows = out, c.eb = eb_, c.xq_lat = xq_lat_;
    run_experts(l, c, rows, st);
}

void PromptPath::experts_pass(int l, const int* rows, int n, cudaStream_t st) {
    // the pass as one set of rows: its chunks lie one after the other, and only its last chunk is short
    int total = 0;
    for (int s = 0; s < n; ++s) total += rows[s];
    run_experts(l, chunks_[0], total, st);
}

// One set of rows: a chunk, or a sliced pass's chunks end to end. Past one chunk's rows its pairs may not fit the hidden
// rows: it is sorted first and the sort read back, and each unit's experts then run in ranges whose pairs fit, the hidden
// rows counted from the range's first pair.
void PromptPath::run_experts(int l, const Chunk& c, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const ExpertLayer& layer = m_.pack().experts[(size_t) l];
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * g.n_expert);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * g.n_expert);
    const bool mx4 = layer.gu_type == kTypeMxfp4 && layer.d_type == kTypeMxfp4;
    if (mx4) mx::quantize_tokens(c.lat, rows, g.n_latent, g.n_latent, c.xq_lat, st);
    const bool wide = rows > rows_;
    if (wide) {
        bk::moe_sort(c.ids, rows, g.n_used, g.n_expert, c.eb.sort_scr, c.eb.bounds, c.eb.tok, c.eb.dst, c.eb.exp, st);
        bounds_h_.resize((size_t) g.n_expert + 1);
        if (cudaMemcpyAsync(bounds_h_.data(), c.eb.bounds, bounds_h_.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("cannot read the prompt's expert ranges back");
    }
    // a layer's units in turn (one unless sliced_), each waiting for its ring's copies
    const int first = staging_ ? first_unit_[(size_t) l] : 0, end = staging_ ? first_unit_[(size_t) l + 1] : 1;
    for (int u = first; u < end; ++u) {
        if (staging_) cudaStreamWaitEvent(st, copied_[u % stage_layers_], 0);
        const int e0 = staging_ ? units_[(size_t) u].e0 : 0, e1 = staging_ ? units_[(size_t) u].e1 : g.n_expert;
        if (wide) {
            // an expert takes at most one pair a row and hidden_ holds the pass's rows: every range takes an expert or more
            for (int a = e0, b = e0; a < e1; a = b) {
                while (b < e1 && bounds_h_[(size_t) b + 1] - bounds_h_[(size_t) a] <= hidden_) ++b;
                if (b == a) throw std::runtime_error("an expert's prompt pairs do not fit the hidden rows");
                if (bounds_h_[(size_t) b] == bounds_h_[(size_t) a]) continue;
                expert_products(g, c.eb, up, dn, c.xq_lat, rows, c.ids, rows, hidden_, c.ex_rows, st, a, b, true);
            }
        } else if (mx4) {
            expert_products(g, c.eb, up, dn, c.xq_lat, rows, c.ids, rows, (int64_t) rows * g.n_used, c.ex_rows, st, e0,
                            staging_ ? e1 : -1);
        } else {
            // The native products use one window of scratch, even for a much longer staged prompt.
            for (int r = 0; r < rows; r += kRows)
                grouped_experts(*w_, g, layer, up, c.lat + (size_t) r * g.n_latent, c.ids + (size_t) r * g.n_used,
                                std::min(kRows, rows - r), c.ex_rows + (size_t) r * g.n_used * g.n_latent, st);
        }
        if (staging_ && !hold_) {   // only a pass's last chunk releases the ring
            cudaEventRecord(done_[u % stage_layers_], st);
            if (u + stage_layers_ < (int) units_.size()) issue(u + stage_layers_);
        }
    }
}

}  // namespace basalt::models::mistral5
