// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::model { struct PrefillImageSpan; }
namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;
struct KvPager;

/// Per-session DMA context passed to PromptPath for giant double-buffered cross-layer far_host PCIe staging.
struct PromptDmaCtx {
    const uint8_t* const* h_host_chunk_ptrs = nullptr; ///< flat [n_global][2 (0=K,1=V)][kMaxFarChunks]
    int n_global = 0;
    const uint32_t* h_page_table = nullptr;
    uint8_t* far_stage_slab = nullptr;
    size_t far_stage_slab_bytes = 0;
    int64_t far_stage_cb = 0;
    cudaStream_t far_stream = nullptr;
    cudaEvent_t far_ready[2] = {nullptr, nullptr};
    cudaEvent_t far_done[2] = {nullptr, nullptr};
    KvPager* pager = nullptr;   ///< when KVMem selection is on, prefill also uses its page recall
};

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    PromptPath();
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` (with `drafter` when the drafter runs, plus STQ prompt scratch
    /// when `has_stq`; with `mx8` an 8-bit pack's MXFP8 planes in place of the FP4 ones; `paged`: a paged KV cache stays a strip).
    static uint64_t bytes(const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                          bool paged = false);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1, const PromptDmaCtx* dma = nullptr);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1,
                 const PromptDmaCtx* dma = nullptr);
    /// Mixed text tokens + picture embedding spans in one prompt piece: embeds tokens, overwrites picture rows, then runs
    /// forward once over the whole piece (same grid rules as chunk()/picture()).
    void mixed(const int32_t* tokens, const basalt::model::PrefillImageSpan* images, int n_images, int rows, int64_t pos0,
               const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false, int l1 = -1,
               const PromptDmaCtx* dma = nullptr);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's packed rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's activation buffer on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st) { main_ = main, main_st_ = main_st; }
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input.
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced, const PromptDmaCtx* dma = nullptr);
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    float* xn_rows() const { return tmp_; }    ///< the next STQ layer's normed input rows [kChunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]

private:
    /// Project the packed rows in dact_ and add them to the tap sum, in layer order.
    void project_tap(int j, int rows, cudaStream_t st);
    size_t stage_bytes_ = 0;
    float* ml_acc_ = nullptr;   // [kChunk][n_head][2] cross-strip (m, l) accumulator when paged
    struct Carve;
    void layout(Carve& c, const Geometry& g, bool drafter, bool has_stq = false, int64_t stage_cells = 0, bool mx8 = false,
                bool paged = false);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);

    std::unique_ptr<prefill::mmq::Context> mmq_;
    float *gate_ = nullptr, *up_ = nullptr, *hidden_ = nullptr;
    void* q8_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr;
    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    void* mxa_ = nullptr;                                       // an 8-bit pack's, for the four above: a product's MXFP8 input [C][max(n_embd, qd)]
    uint16_t* h16_ = nullptr;                                   // the SwiGLU's fp16 rows [C][n_ff]
    void* mxh_ = nullptr;                                       // and those rows as the down product's MXFP8 input
    int32_t* plan_ = nullptr;                                   // the rows as one matrix: bounds {0, rows}, then its block offsets [2]
    int plan_rows_ = 0;                                         // the rows plan_ holds (0: not written since the carve)
    StqPromptScratch stq_;                                      // dense STQ prompt scratch (carved from base_ when has_stq)
    uint32_t* picked_bits_ = nullptr;                           // 4 KiB device bitmap for KVMem prefill recall
    int32_t* active_tiles_ = nullptr;                           // [kMaxActiveTiles] device compact KVMem prefill tile list
    int32_t* active_count_ = nullptr;                           // device active tile count
    uint16_t* wb_ = nullptr;                                    // product's (the drafter's matrices)
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    void* blas_ws_ = nullptr;
    float* zero_ = nullptr;                                     // the products' beta
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [C][E]
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
    // Lazy host pinned bounce ring + parallel gather pool for fragmented far-host DMA runs (> 8 runs)
    struct BouncePool;
    uint8_t* h_bounce_k_[2] = {nullptr, nullptr};
    uint8_t* h_bounce_v_[2] = {nullptr, nullptr};
    bool bounce_in_flight_[2] = {false, false};
    size_t bounce_plane_bytes_ = 0;
    std::unique_ptr<BouncePool> bounce_pool_;
    bool ensure_bounce(size_t plane_bytes);
    void free_bounce();
};

}  // namespace basalt::models::museglimmer
