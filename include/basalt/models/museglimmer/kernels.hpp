// include/basalt/models/museglimmer/kernels.hpp - the Muse Glimmer kernels: the token embedding (an NVFP4 row and its
// weightless norm), the attention's per-head norms, rotary embedding and cache writes, attention over a sliding window's
// ring or a global layer's cells with the output gate, and the glue between the products (the post-sublayer norms and
// residuals, the SwiGLU of the prompt's MLP, the logits' multiplier and softcap).
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "basalt/model/batch_rows.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's or a batch's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows).
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kRows, kBatchRows); }
constexpr int kHeadDim = 128;      ///< every layer's head width
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

/// One attention layer's shape as the kernels see it.
struct LayerShape {
    int n_head = 0, n_kv = 0, hd = kHeadDim;
    int rot = 0;                        ///< rotated pairs: dims i and i + hd/2 for i < rot (0: a global layer, no rotation)
    int window = 0;                     ///< a sliding-window layer's window (a position sees the last `window`); 0: global
};

/// A layer kind's rotary angles as two tables of (cos, sin) float pairs, [256][hd / 2] for the position's low 8 bits and
/// [positions / 256][hd / 2] for the rest: the angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i, so its
/// cos and sin are one product of the two entries (rope_tables).
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for head width hd, base `base`, the first `rot` pairs rotated (f_i =
/// base^(-2i / hd), computed in double): host arrays to upload, lo then hi.
void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi);
inline size_t rope_lo_floats(int hd) { return (size_t) 256 * hd; }
inline size_t rope_hi_floats(int hd, int64_t positions) { return (size_t) ((positions + 255) / 256) * hd; }

/// The cache format. F16: fp16 values. F8: E4M3 values, unit scale (saturating). I8: signed 8-bit codes with an fp16
/// scale per 64 channels (the group's largest |value| / 127, the codes rounded to nearest even against it). N4: NVFP4 as
/// Meta publishes the KV cache: E2M1 codes, an E4M3 scale per 16 channels (the group's largest |value| / 6 rounded to
/// E4M3), no tensor scale; used by the global layers only (layer_kv), the window layers' rings stay fp16.
enum class KvType : int { F16 = 0, F8 = 1, I8 = 2, N4 = 3 };
/// --kv's word for the format.
constexpr const char* kv_name(KvType t) {
    return t == KvType::F8 ? "fp8" : t == KvType::I8 ? "int8" : t == KvType::N4 ? "nvfp4" : "fp16";
}
/// The format a layer's cells take under --kv `t`: N4 is a hybrid (the sliding-window layers keep fp16), the others apply to
/// every layer.
constexpr KvType layer_kv(KvType t, bool window) { return t == KvType::N4 && window ? KvType::F16 : t; }
/// Bytes of one code (I8, F8) or value (F16).
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int kv_elem_bytes(KvType t) { return t == KvType::F16 ? 2 : 1; }
constexpr int kKvGroup = 64;   ///< I8: channels a scale
constexpr int kKvGroup4 = 16;  ///< N4: channels an E4M3 scale
/// Bytes of a cell (one position's keys, or values, of n_kv heads of hd): the codes [n_kv][hd], then for I8 the scales
/// [n_kv][hd / kKvGroup] (fp16), padded to 16 bytes. N4: the packed codes [n_kv][hd / 2] (channel 2i in byte i's low
/// nibble), then the scales [n_kv][hd / 16] (E4M3 bytes), padded to 16 bytes.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t kv_cell_bytes(KvType t, int n_kv, int hd) {
    return t == KvType::I8   ? ((int64_t) n_kv * hd + (int64_t) n_kv * (hd / kKvGroup) * 2 + 15) / 16 * 16
           : t == KvType::N4 ? ((int64_t) n_kv * (hd / 2 + hd / kKvGroup4) + 15) / 16 * 16
                             : (int64_t) n_kv * hd * kv_elem_bytes(t);
}

/// Paged KV cache constants (64-token pages; 32256 = 21 * 1536 divides 64, 96 and 32 cleanly).
constexpr int kKvPageCells = 64;
constexpr int kKvPageShift = 6;
constexpr int kKvPageMask = kKvPageCells - 1;
constexpr uint32_t kPageInFar = 0x80000000u;
constexpr uint32_t kPageInvalid = 0xffffffffu;
constexpr int64_t kPromptStripCells = 24576;
constexpr int kPromptDmaMaxPages = 1024;   ///< 24576 / 64 = 384 <= 1024 pages per prompt strip

/// Lazy 64K-cell pinned far-KV chunks (up to 32 chunks = 2M far cells).
constexpr int kFarChunkPages = 1024;                           ///< 64K tokens per lazy pinned chunk
constexpr int kFarChunkPageShift = 10;
constexpr int kFarChunkPageMask = kFarChunkPages - 1;
constexpr int kFarChunkCells = kFarChunkPages * kKvPageCells;  ///< 65536 cells
constexpr int kFarChunkCellShift = 16;
constexpr int kFarChunkCellMask = kFarChunkCells - 1;
constexpr int kMaxFarChunks = 32;                              ///< up to 2M far cells

/// One conversation's caches of a layer: [cap][n_kv][hd] each, position p in cell p % cap (a window layer's ring; a global
/// layer's cap is its context, so the cell is the position).
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    /// Bytes from one cell to the next in `k` and in `v`: a conversation's caches in one range, a position's cells side by
    /// side (core::PooledKv::add_cells). 0: [cap][n_kv][hd] alone.
    int64_t cs = 0, vcs = 0;
    /// Optional K/V streaming (--kv-resident): cells [0, near) live in VRAM (`k`/`v`), cells [near, cap) in mapped
    /// pinned-RAM (`far_k`/`far_v`, stride `far_cs`). `near == 0` disables streaming.
    void* far_k = nullptr;
    void* far_v = nullptr;
    /// Optional VRAM staging mirror written alongside far_k/far_v in prep_kernel so async-prefetched staging stays
    /// coherent with the current decode window's newly written cells.
    void* far_mirror_k = nullptr;
    void* far_mirror_v = nullptr;
    int64_t kv_near = 0;
    int64_t far_cs = 0;
    bool far_device = false;   ///< true when far_k/far_v point to VRAM staging (enables cp.async in attn_mma)
    /// Optional logical->physical 64-token page table (device ptr, [max_pages]); bit 31 = in_far. Null when --kv-pager off.
    const uint32_t* page_table = nullptr;
    /// Optional 2-level lazy pinned far chunk table (device array [kMaxFarChunks] of mapped chunk base ptrs). Null when --kv-pager off.
    uint8_t* const* far_k_chunks = nullptr;
    uint8_t* const* far_v_chunks = nullptr;
};
#if defined(__CUDACC__)
__host__ __device__
#endif
inline uint8_t* far_cell_ptr(const SegKv& c, bool is_v, int64_t phys_cell) {
    if (c.far_k_chunks) {
        uint8_t* const* tab = is_v ? c.far_v_chunks : c.far_k_chunks;
        return tab[phys_cell >> kFarChunkCellShift] + (phys_cell & kFarChunkCellMask) * c.far_cs;
    }
    return static_cast<uint8_t*>(is_v ? c.far_v : c.far_k) + phys_cell * c.far_cs;
}
#if defined(__CUDACC__)
__host__ __device__
#endif
inline uint8_t* kv_cell_mut(const SegKv& c, bool is_v, int64_t cell, int64_t fallback_stride) {
    if (c.page_table) {
        const uint32_t entry = c.page_table[cell >> kKvPageShift];
        const int64_t phys_cell = ((int64_t) (entry & 0x7fffffffu) << kKvPageShift) | (cell & kKvPageMask);
        if (entry & kPageInFar) {
            return far_cell_ptr(c, is_v, phys_cell);
        }
        const int64_t st = is_v ? (c.vcs ? c.vcs : fallback_stride) : (c.cs ? c.cs : fallback_stride);
        return static_cast<uint8_t*>(is_v ? c.v : c.k) + phys_cell * st;
    }
    if (c.kv_near > 0 && cell >= c.kv_near) {
        return static_cast<uint8_t*>(is_v ? c.far_v : c.far_k) + (cell - c.kv_near) * c.far_cs;
    }
    const int64_t st = is_v ? (c.vcs ? c.vcs : fallback_stride) : (c.cs ? c.cs : fallback_stride);
    return static_cast<uint8_t*>(is_v ? c.v : c.k) + cell * st;
}
#if defined(__CUDACC__)
__host__ __device__
#endif
inline const uint8_t* kv_cell_ptr(const SegKv& c, bool is_v, int64_t cell, int64_t fallback_stride) {
    return kv_cell_mut(c, is_v, cell, fallback_stride);
}
/// Head `h`'s first element (of `eb` bytes) in cell `cell` of a cache of n_kv heads of `hd` elements, cells `cs` bytes apart
/// (0: end to end).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_elem(int64_t cs, int64_t cell, int n_kv, int h, int hd, int eb) {
    return cs ? cell * (cs / eb) + (int64_t) h * hd : (cell * n_kv + h) * hd;
}
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// A tree window's key table (decode only): row r's kTreeSlots entries at tree + r * kTreeSlots are [0] w0, the window's
/// first position, then [1 + j] the cell position holding the row's ancestor at position w0 + j (its own at its own
/// position). A row's keys before w0 sit at their positions as always; with the table a row writes its k and v at the cell
/// position of its own entry and reads the window's keys from its ancestors' cells, at the same positions in the same
/// tiles as a plain window whose rows are its path: a tree's row gets the bits of that window's row. Null: a row's keys
/// sit at their own positions.
constexpr int kTreeSlots = 1 + 64;
/// The cell position of key `key` of a row whose table is `t` (null: the key's own position).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t tree_cell(const int32_t* t, int64_t key) {
    return t && key >= t[0] ? (int64_t) t[1 + (key - t[0])] : key;
}

/// The attention's preparation: per row and head, q and k normed without a weight (q then times q_scale), both rotated
/// at the row's position, v as projected; k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs: row r's heads at q + r * ldq (likewise k, v)
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t ldq = 0, ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    float q_scale = 1.f;                 ///< the queries' factor after their norm (the model's and the softmax's scale)
    RopeTab rope;
    float eps = 1e-5f;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    float* q_out = nullptr;              ///< out: [rows][n_head][hd]
    KvSegs kv;
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
    /// decode: the keys a segment's last row reads before its own position (its window's, at most this many, the
    /// latest) are prefetched into L2 before the wait, so the attention after the prep finds them there (0: none)
    int64_t warm_keys = 0;
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Attention of each row over its conversation's cells: a window layer's positions (pos - window, pos], a global
/// layer's [0, pos]; scores q . k (the scale is in q), softmax in fp32; the output times sigmoid(gate). The keys are
/// split in chunks by the row's own key count (so a row's bits do not depend on the other rows), each chunk a block, the
/// chunks merged by a second kernel. `max_keys` bounds every row's key count (the launch's grid; a captured window passes
/// a bound that holds for every replay).
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    const int32_t* pos = nullptr;
    const float* gate = nullptr;         ///< the gate projection: row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;            ///< attn_scratch_floats
    void* act = nullptr;                 ///< the gated output as the next product's bf16 rows (window_gemm.hpp)
    const int32_t* tree = nullptr;       ///< the rows' key tables [rows][kTreeSlots] (kTreeSlots), or null
    const uint16_t* stq_suh = nullptr;   ///< optional fused STQ attn_o input Hadamard+scale (head_dim == 128)
    uint16_t* stq_hi = nullptr;          ///< StqDecodeScratch::act_hi (tile-major, stride stq_T rows)
    float* stq_inv = nullptr;            ///< StqDecodeScratch::act_inv (stride stq_T rows)
    int stq_r0 = 0;                      ///< first row index inside stq_T (for attn_rows chunking)
    int stq_T = 0;                       ///< total rows T of the enclosing decode window
};
/// A tree window's kept path into place: in every layer's caches (`n` layers, k and v), the cell of position w0 + path[k]
/// copied to the cell of w0 + k for k = 1 .. len - 1 in order (path[k] >= k and rising, so no source is overwritten
/// before it is read).
constexpr int kTreeLayers = 64;
struct TreeCompact {
    SegKv c[kTreeLayers];
    int n = 0;
    int32_t cell_bytes[kTreeLayers] = {};   ///< each layer's kv_cell_bytes
    int64_t w0 = 0;
    int32_t path[64];
    int len = 0;
};
void tree_compact(const TreeCompact& t, void* stream);
size_t attn_scratch_floats(int rows, int n_head, int hd);
void attn_decode(const Attn& a, int rows, void* stream);

/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first: a window layer's ring holds the window and the
/// rows), flash style on the fp16 tensor cores (q, k, v and the probabilities rounded to fp16; fp32 products and
/// softmax), the output times sigmoid(gate). The key tiles sit on a fixed grid of positions, so a row's result does not
/// depend on the call's other rows.
struct DmaSlotMap {
    int16_t slot[kPromptDmaMaxPages];
};

struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    int64_t pos0 = 0;
    const float* gate = nullptr;         ///< row r's [n_head * hd] at gate + r * ld_gate
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][hd]
    void* stage_k = nullptr;
    void* stage_v = nullptr;
    size_t stage_bytes = 0;             ///< capacity of each stream-local staging plane
    float* ml_acc = nullptr;            ///< [rows][n_head][2] cross-strip (m, l) accumulator when context > kPromptStripCells
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);
void attn_prompt_stage_dma(const AttnPrompt& p, const uint8_t* dma_k, const uint8_t* dma_v,
                           int64_t strip_k0, int strip_cells, const DmaSlotMap& smap, void* stream);
/// Stage one strip directly from the paged KV cache, reading only near pages and the far pages whose bit is
/// set in `picked_fp` (zero-copy mapped host far pages; no host bounce or DMA slab). Selected pages sit at
/// their own local cell positions in the strip buffer. `picked_fp` has 1024 words (32768 physical pages).
void attn_prompt_stage_kvmem(const AttnPrompt& p, int64_t strip_k0, int strip_cells,
                             const uint32_t* picked_fp, void* stream);
// Compact KVMem prefill: build the list of active 32-key tiles for this strip/layer (near + picked far pages only),
// stage only those active tiles' cells, and run attention over just that list instead of scanning the whole history.
constexpr int kMaxActiveTiles = 4096;
constexpr int kPromptTileKeys = 32;
void attn_prompt_build_active_kvmem(const AttnPrompt& p, int64_t valid_cells,
                                    const uint32_t* picked_fp, int32_t* active_tiles, int32_t* active_count, void* stream);
void attn_prompt_stage_kvmem_active(const AttnPrompt& p, int stage_cells, int active_start,
                                    const int32_t* active_tiles, const int32_t* active_count, void* stream);
void attn_prompt_run_strip(const AttnPrompt& p, int rows, int64_t strip_k0, int strip_cells,
                           bool single_strip, bool first_strip, bool last_strip, bool stage_from_kv, void* stream,
                           const uint32_t* page_allow = nullptr, const uint32_t* picked_fp = nullptr,
                           const int32_t* active_tiles = nullptr, const int32_t* active_count = nullptr,
                           int active_start = 0);

// ---- KV pager kernels (kv_pager.cu) -----------------------------------------------------------------------------------

constexpr int kMaxGlobalLayers = 32;
struct PagerLayers {
    void* near_k[kMaxGlobalLayers] = {};
    void* near_v[kMaxGlobalLayers] = {};
    uint8_t* const* far_k_chunks[kMaxGlobalLayers] = {};
    uint8_t* const* far_v_chunks[kMaxGlobalLayers] = {};
    int64_t near_cs = 0;
    int64_t far_cs = 0;
    int32_t cell_bytes = 0;
    int n_layers = 0;
#if defined(__CUDACC__)
    __device__ __forceinline__ uint8_t* far_ptr(int li, bool is_v, int32_t fp, int off) const {
        const int cid = fp >> kFarChunkPageShift;
        const int64_t cell_in_chunk = ((int64_t) (fp & kFarChunkPageMask) << kKvPageShift) | off;
        return (is_v ? far_v_chunks[li] : far_k_chunks[li])[cid] + cell_in_chunk * far_cs;
    }
#endif
};
void copy_page_near_to_far(const PagerLayers& pl, int32_t pp, int32_t fp, void* stream);
void copy_page_far_to_near(const PagerLayers& pl, int32_t fp, int32_t pp, void* stream);
void swap_pages_near_far(const PagerLayers& pl, int32_t pp, int32_t fp, void* stream);

// ---- KVMem selective async streaming (v2.1: FP8 dual lookahead AABB + Post-TopK anchor ride + 13-layer sticky diff) ---

constexpr int kKvMemNearChunks = 32;           ///< near chunks sit in [0, 32), far chunks in [32, 64) of attn_scr
constexpr int kMaxStickyPages = 1024;          ///< max far_budget_pages supported by smem sticky diff (64K tokens)
constexpr float kBboxRadiusAlpha = 0.65f;      ///< damped AABB radius weight around true 32-token mean (mu + alpha * half_width)
constexpr float kRouteScoreDropoff = 7.5f;     ///< natural-log logit dropoff below layer max for P2 tail cutoff
constexpr int kMinLayerFarPages = 64;          ///< floor of 64 pages (4096 tokens) before P2 cutoff applies
constexpr int kMaxAnchorPages = 48;            ///< max high-confidence anchors granted lp+1 forward ride
constexpr float kAnchorScoreDropoff = 6.0f;    ///< natural-log margin below s_max required to qualify as an anchor
constexpr int kMaxFarBitWords = 1024;          ///< 32768 far physical pages (up to 2M context) dedup bitset in smem

struct KvMemStepHdr {
    int32_t w0_page = 0;
    int32_t n_near_sealed = 0;
    int32_t n_tail_pages = 0;
    int32_t n_far_sealed = 0;
    int32_t select_pages = 0;
    int32_t near_chunks = 0;
    int32_t far_chunks = 0;
    int32_t tail_lp[4] = {};
    int32_t tail_pp[4] = {};
};

struct KvMemLayerHdr {
    int32_t select_pages = 0;   ///< k_eff (0 .. far_budget_pages) selected for this layer after P2 cutoff
    int32_t far_chunks = 0;     ///< active chunks in [32, 64) for this layer: select_pages > 0 ? min(32, select_pages * 4) : 0
    int32_t n_miss = 0;         ///< differential pages to gather over PCIe this step (0 .. select_pages)
    uint32_t step_seq = 0;      ///< monotonic per-layer route counter for sticky cache LRU eviction
};

struct KvMemRouteArgs {
    const float* q = nullptr;             ///< [rows][n_head][kHeadDim]
    const void* bbox_k_layer = nullptr;   ///< uint8_t(E4M3) [max_pages][n_kv][4][kHeadDim]: mu0, r0, mu1, r1 (2x32 non-overlapping)
    const uint32_t* page_table = nullptr; ///< device page_table [max_pages] for O(1) lp+/-1 -> fp lookup
    const KvMemStepHdr* hdr = nullptr;    ///< device fixed step header
    KvMemLayerHdr* layer_hdr = nullptr;   ///< device per-layer dynamic header (&d_layer_hdr[gi])
    const int32_t* far_valid_fp = nullptr;
    const int32_t* far_valid_lp = nullptr;
    const float* lrfu_score = nullptr;
    uint32_t* head_max_ord = nullptr;     ///< [kRows * kMaxHeads] ordered-float per-(row, head) max score scratch
    uint8_t* route_subbox = nullptr;      ///< [max_pages] winning subbox bit (0=SubBox0 [0..31], 1=SubBox1 [32..63])
    float* route_scores = nullptr;        ///< [max_pages] scratch indexed by far candidate idx
    float* lp_scores = nullptr;           ///< [max_pages] scratch indexed by lp for raw score lookup
    int32_t* cached_fp = nullptr;         ///< [far_budget_pages] persistent sticky cache physical fp per slot (-1 = empty)
    uint32_t* cached_age = nullptr;       ///< [far_budget_pages] last-used step_seq per sticky slot for LRU eviction
    int32_t* active_slots = nullptr;      ///< [far_budget_pages] output slot indices in far_stage[gi] for [0..select_pages)
    int32_t* gather_src_fp = nullptr;     ///< [far_budget_pages] output source physical fp for [0..n_miss)
    int32_t* gather_dst_slot = nullptr;   ///< [far_budget_pages] output destination slot in far_stage[gi] for [0..n_miss)
    uint32_t* hit_counts = nullptr;       ///< [max_pages] atomic hit counters
    LayerShape sh;
    int32_t max_pages = 0;
    int32_t far_budget_pages = 0;
};

void seal_pages_bbox_k(const PagerLayers& pl, const uint32_t* d_page_table, KvType kv_type, int n_kv,
                       void* d_bbox_k, int32_t max_pages, int32_t lp_begin, int32_t lp_end, void* stream);
void kvmem_invalidate_fp(int32_t* d_cached_fp, int total_slots, int32_t fp0, int32_t fp1, void* stream);
void kvmem_route(const KvMemRouteArgs& r, int rows, void* stream);
/// Build the 32768-bit physical-far-page bitmap (`bits`, 1024 u32 words) from the layer's routed active slots.
/// Runs entirely on the device stream (no host synchronisation) for the prefill recall path.
void kvmem_build_picked(const KvMemLayerHdr* layer_hdr, const int32_t* active_slots, const int32_t* cached_fp,
                        int32_t far_budget_pages, uint32_t* bits, void* stream);
void kvmem_gather(uint8_t* const* far_k_chunks, uint8_t* const* far_v_chunks, int64_t far_cs, int32_t cell_bytes,
                  const KvMemLayerHdr* layer_hdr, const int32_t* gather_src_fp, const int32_t* gather_dst_slot,
                  int32_t far_budget_pages, void* stage_k, void* stage_v, void* stream);
void attn_kvmem_near(const Attn& a, const KvMemStepHdr* hdr, const int32_t* near_sealed_pp, int rows, void* stream);
void attn_kvmem_far(const Attn& a, const KvMemLayerHdr* layer_hdr, const int32_t* active_slots,
                    void* stage_k, void* stage_v, int64_t stage_cs, int rows, void* stream);
void attn_kvmem_merge(const Attn& a, const KvMemStepHdr* hdr, const KvMemLayerHdr* layer_hdr, int rows, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// out[r] = rms(row tokens[r] of an NVFP4_PLANES table [n_rows][width]) (no weight): the code times its UE4M3 group scale
/// times *scale (the table's FP32 tensor scale), then the weightless RMS norm (eps).
/// `norm` false: the rows as the table holds them, without the norm (the drafter's anchor and mask rows).
void embed_rows(const uint8_t* table, const float* scale, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps,
                float* out, void* stream, bool norm = true);
/// embed_rows over an MXFP8 table [n_rows][width] (132 bytes per 128 values, width a multiple of 128): the E4M3 code
/// times the UE8M0 scale of its 32 values.
void embed_rows_mx8(const uint8_t* table, const int32_t* tokens, int rows, int width, float eps, float* out, void* stream,
                    bool norm = true);
/// x[r] += rms(y[r]) * w (the post-sublayer norm and the residual).
void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream);
/// add_norm, then rms(x[r]) * w_next (eps_next) as bf16 rows of window_gemm.hpp into `act`: the bits of add_norm followed
/// by wgemm::norm_pack, in one kernel.
void add_norm_pack(float* x, const float* y, const float* w, float eps, const float* w_next, float eps_next, void* act, int rows,
                   int width, void* stream);
/// The feed-forward's end: x = x + rms(mlp) * n_post (eps_post); with `next_w`, then the next step's input
/// rms(x) * next_w (eps): as bf16 rows of window_gemm.hpp into `act`, or as fp32 rows into `xn`.
struct FfnEnd {
    float* x = nullptr;
    const float* mlp = nullptr;
    const float* n_post = nullptr;
    float eps_post = 1e-8f, eps = 1e-5f;
    const float* next_w = nullptr;
    void* act = nullptr;
    float* xn = nullptr;
};
void ffn_end(const FfnEnd& f, int rows, int width, void* stream);
/// out[r][i] = cap * tanh(in[r][i] * mult / cap) for i < n: the head's rows (`ld_in` apart, its padding rows left out)
/// into the logits (`n` apart).
void softcap_rows(const float* in, int64_t ld_in, int rows, int64_t n, float mult, float cap, float* out, void* stream);

}  // namespace basalt::models::museglimmer
