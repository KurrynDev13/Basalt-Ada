// include/basalt/models/qwen4exp/kernels/qsa_lastkv.hpp - LastKV consumer-side attention (sliding_1c, xhdual).
//
// One decode token at a time, fp32 throughout, over the same paged fp16 pools `qsa_decode_attn` reads.  The
// selected token ids are split by zone: `j >= step[kStepPos] - chunk_size + 1 || j < sink_tokens` is OWN (own KV
// pool, plain `qcur`), every other selected id is DONOR (donor layer's KV pools, both donor KV heads read at once
// by `q_hi0`/`q_hi1`).  ONE softmax normalizes all selected ids jointly, and the three normalized accumulators
// (`out_own`, `out_h0`, `out_h1`) are then combined:
//
//     q_hi0, q_hi1 = lastkv_project_q(qcur, w)                               // xhdual pre-transform
//     out_own, out_h0, out_h1 = lastkv_attn_step(qcur, q_hi0, q_hi1, ...)    // joint softmax, pre-combine
//     out = lastkv_combine(out_own, out_h0, out_h1, qcur, w)                // mv_hi + bounded dyno, PRE-GATE
//
// The sigmoid output gate (`q_full` second half) is NOT applied here: the caller runs `native_qsa_gate_apply`
// exactly as on the native QSA path.
//
// Geometry: n_head 16, n_head_kv 2 (G = 8), head_dim 256, rotary_dim 64 (half_r 32, nope 192), dyn_rank 128.
// Unsupported geometry or non-fp16 pools are refused.
#pragma once

#include "basalt/models/qwen4exp/decode/lastkv.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace basalt::kernels {

struct QsaSegTable;

/// True when the multi-row verify / batch-window LastKV attention is compiled and wired in this build (supported
/// fp16 geometry; the ring may be enabled for serve / batch / spec windows only when this is true).
bool lastkv_window_supported();

/// The loader's F32 adapter tensor views (`basalt::core::LastkvLayerWeights`), reused verbatim.
using LastkvLayerWeights = core::LastkvLayerWeights;

/// True when `s` is the supported LastKV geometry (16 query heads, 2 KV heads, head_dim 256, n_rot 64).
bool lastkv_supported(const QsaShapes& s);

/// xhdual query pre-transform: `qcur` [16,256] -> `q_hi0`, `q_hi1` [16,256], fp32.
void lastkv_project_q(const float* qcur, const LastkvLayerWeights& w, float* q_hi0, float* q_hi1, void* stream);

/// Two-zone decode attention over the selected ids.  `width` is read from `step[kStepWidth]` on the device.
///
///   own     the layer's own KV pools (fp16 `k_pool`/`v_pool`, `page_table`)
///   donor   the donor layer's KV pools (same layout; both donor KV heads are read for donor ids)
///   ids     (width,) selected logical cells, usually ascending; `cap` is the ids capacity
///   step    (kStepCount,) device int32 step array (`kStepPos` = new cell position, `kStepWidth` = count of ids)
///   pos     unused (retained in the ABI; the zone split reads `step[kStepPos]` so captured graphs replay)
///
/// `out_own`, `out_h0`, `out_h1` are [16,256] fp32, each normalized by the JOINT softmax over all selected ids
/// (so `out_h0`/`out_h1` are zero when no donor ids are selected).  Feed them to `lastkv_combine`.
void lastkv_attn_step(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaAttnPools& own,
                      const QsaAttnPools& donor, const int32_t* ids, const int32_t* step, int64_t cap, int32_t pos,
                      int64_t chunk_size, int64_t sink_tokens, const QsaShapes& s, float* out_own, float* out_h0,
                      float* out_h1, void* stream);

/// Output combine (pre-gate): `out_own + mv_hi(cat(out_h0, out_h1)) + bounded dyno`, [16,256] fp32.
/// `qcur` is the post-norm/RoPE query (the dyno term reads its 192 NoPE dims).  The sigmoid gate is the caller's.
void lastkv_combine(const float* out_own, const float* out_h0, const float* out_h1, const float* qcur,
                    const LastkvLayerWeights& w, float* out, void* stream);

/// Multi-row (verify / batch-window) LastKV: `qcur` [n_q, 16, 256] fp32 post norm+RoPE -> `q_hi0`, `q_hi1`.
/// One launch over every (row, head); the per-row weights are the same layer's.
bool lastkv_project_q_window(const float* qcur, const LastkvLayerWeights& w, float* q_hi0, float* q_hi1,
                             int64_t n_q, void* stream);

/// Multi-row two-zone joint-softmax attention for one session's rows: `steps` [n_q, kStepCount] carries each
/// row's absolute position (`kStepPos`) and selection width (`kStepWidth`); `ids` is [n_q, cap].  The zone split
/// is the decode one (`j >= pos - chunk_size + 1 || j < sink`) plus the window clamp: when `donor_after_consumer`,
/// ids >= the absolute position of row 0 of the window are own-zone (the donor cache does not hold the window yet).
/// Writes `out_own`, `out_h0`, `out_h1` [n_q, 16, 256] fp32, each normalized by the joint softmax; feed to
/// `lastkv_combine_window`.
bool lastkv_attn_window(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaAttnPools& own,
                        const QsaAttnPools& donor, const int32_t* ids, const int32_t* steps, int64_t cap,
                        int64_t n_q, int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
                        const QsaShapes& s, float* out_own, float* out_h0, float* out_h1, void* stream);

/// The batch-window form: each row's own pools come from its slot in `t` (`t.rows[row].slot`, `t.slots`) and its
/// donor pools from `donor_slots[slot]`; the window clamp's start is the segment's first row's absolute position
/// (`steps[t.rows[row].first * kStepCount + kStepPos]`).  Rows with a negative slot write zero.
bool lastkv_attn_window_seg(const float* qcur, const float* q_hi0, const float* q_hi1, const QsaSegTable& t,
                            const QsaAttnPools* donor_slots, const int32_t* ids, const int32_t* steps, int64_t cap,
                            int64_t n_q, int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
                            const QsaShapes& s, float* out_own, float* out_h0, float* out_h1, void* stream);

/// Multi-row output combine (pre-gate): `out_own + mv_hi(cat(out_h0, out_h1)) + bounded dyno`, [n_q, 16, 256]
/// fp32.  The sigmoid gate is the caller's (`native_qsa_gate_apply`), as on the decode path.
bool lastkv_combine_window(const float* out_own, const float* out_h0, const float* out_h1, const float* qcur,
                           const LastkvLayerWeights& w, float* out, int64_t n_q, void* stream);

/// Prompt (prefill) attention for `n_q` consecutive queries at absolute positions
/// [batch_start_pos, batch_start_pos + n_q), each with its own selection (`ids + q * cap`, width in
/// `steps[q * kStepCount + kStepWidth]`).  The zone split is the decode one plus the prefill clamp: for a
/// consumer before the donor layer (`donor_after_consumer`) selected ids >= the batch's first row
/// `steps[kStepPos]` are own-zone, since the donor cache does not hold this chunk yet.  `batch_start_pos` is
/// retained in the ABI and not read by the kernel.  fp32 queries, pre-gate fp32 outputs [n_q, 16, 256].
void lastkv_attn_batch(const float* q, const LastkvLayerWeights& w, const QsaAttnPools& own,
                       const QsaAttnPools& donor, const int32_t* ids, const int32_t* steps, int64_t cap,
                       int64_t n_q, int64_t batch_start_pos, int64_t chunk_size, int64_t sink_tokens,
                       bool donor_after_consumer, const QsaShapes& s, float* out, void* stream);

/// The prompt path's fused form: `q` [n_q,16,256] and `q_full` [n_q,16,512] are BF16 when `bf16` (the prompt
/// path's `qb`/`Qfb`), else FP32 (`q`/`Qf`).  Writes FP16 rows [n_q,16,256] `out16` = fp16(pre_gate * sigmoid(gate))
/// with the prompt gate's expression.  Returns false (nothing launched) on unsupported geometry or null pointers.
bool lastkv_attn_batch_gated(const void* q, const void* q_full, bool bf16, const LastkvLayerWeights& w,
                             const QsaAttnPools& own, const QsaAttnPools& donor, const int32_t* ids,
                             const int32_t* steps, int64_t cap, int64_t n_q, int64_t batch_start_pos,
                             int64_t chunk_size, int64_t sink_tokens, bool donor_after_consumer,
                             const QsaShapes& s, uint16_t* out16, void* stream);

}  // namespace basalt::kernels
