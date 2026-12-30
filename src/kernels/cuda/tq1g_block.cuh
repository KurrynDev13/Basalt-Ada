// src/kernels/cuda/tq1g_block.cuh - the TQ1_G block's (ggml type 144, block_tq1_g) trit decode, gains and log scale,
// shared by the iq_kernels' dot and the prefill::mmq tile loader.  Included after a GGML_COMMON_DECL_CUDA include of
// basalt/ggml/ggml_common.h.
#pragma once

#include <cstdint>

namespace basalt::kernels {
namespace {

// The gains of the 2-bit gain index.
__device__ __forceinline__ float tq1_g_gain(int g) { return g == 0 ? 0.62f : g == 1 ? 0.86f : g == 2 ? 1.12f : 1.48f; }
// The 8-bit log scale: 2^((s - 128) / 24).
__device__ __forceinline__ float tq1_g_scale(int s) { return exp2f((float) (s - 128) * (1.0f / 24.0f)); }

// The 16 trits of chunk c (weights 16c .. 16c + 15), each as int8 +1 / 0 / -1 packed four to a word: w[0] is
// weights 0..3, w[1] 4..7, w[2] 8..11, w[3] 12..15.  A base-3 digit d of a byte q is ((q * 3^d) * 3) >> 8 (0, 1 or 2;
// one is subtracted for the trit).  The packing (TQ1_0's): qs[j] (j 0..31) holds the digits of weights 32 n + j for
// n = 0..4; qs[32 + j] (j 0..15) those of weights 160 + 16 n + j; qh[j] (j 0..3) those of weights 240 + 4 n + j.
// So chunks 0..9 are digits 0..4 of qs[16 (c % 2) + j]; chunks 10..14 digits 0..4 of qs[32 + j]; chunk 15 the digits
// of qh[j % 4].
//
// Four digits at one level are one word's worth: the four bytes are split into the two 16-bit lanes of a uint32 (odd
// bytes shifted down), each lane multiplied by the level and by 3 without leaving its 16 bits (255 * 81 * 3 = 61965),
// shifted down and gathered back in order by __byte_perm.  Then +0x7F and flip the top bit maps 0, 1, 2 to -1, 0, +1
// in every byte at once (t + 127 never carries out of its byte).  Same trits, same words, as the per-byte form.
__device__ __forceinline__ int tq1_g_digit_word(uint32_t q, int p) {
    constexpr uint32_t kEven = 0x00FF00FFu;
    const uint32_t lo = (((((q & kEven) * (uint32_t) p) & kEven) * 3u) >> 8) & kEven;
    const uint32_t hi = ((((((q >> 8) & kEven) * (uint32_t) p) & kEven) * 3u) >> 8) & kEven;
    const uint32_t d = (uint32_t) __byte_perm(lo, hi, 0x6240);   // four base-3 digits, one a byte
    return (int) ((d + 0x7F7F7F7Fu) ^ 0x80808080u);
}

// Four consecutive bytes as a word.  The 58-byte blocks are 2-byte aligned (58 is even, and so is every block offset),
// so the 16 bytes of a chunk are read as eight 16-bit loads rather than sixteen byte loads: the same bytes, half the
// load instructions of the byte-wise form.
__device__ __forceinline__ uint32_t tq1_g_word(const uint16_t* q0, const uint16_t* q1) {
    return (uint32_t) *q0 | ((uint32_t) *q1 << 16);
}

// The chunk's 16 bytes and its per-word level, picked without a branch: the sixteen bytes a chunk reads are the same
// words whichever of the three kinds it is, so the source pointer and the digit level are selects, not a control-flow
// ladder (a warp's 32 lanes take different chunks at once: the ladder cost 1.5x the whole mat-vec).  Chunk 15 reads
// qh with stride 0 (the same four-byte word every time) and level 3^k; chunks 10..14 read qs[32..47] at level
// 3^(c - 10); chunks 0..9 read qs[16 (c & 1)..] at level 3^(c >> 1).  Same bytes, same words, same trits.
__device__ __forceinline__ void tq1_g_chunk(const block_tq1_g* b, int c, int (&w)[4]) {
    static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const bool last = c >= 15;
    const bool hi = c >= 10;
    const uint16_t* q = last ? reinterpret_cast<const uint16_t*>(b->qh)
                             : reinterpret_cast<const uint16_t*>(b->qs + (hi ? 32 : 16 * (c & 1)));
    const int stride = last ? 0 : 2;
    // chunk 15 reads qh and takes kPow3[k] per word instead: the select keeps the lookup in range
    const int level = last ? 1 : kPow3[hi ? (c - 10) : (c >> 1)];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = k * stride;
        w[k] = tq1_g_digit_word(tq1_g_word(q + q0, q + q0 + 1), last ? kPow3[k] : level);
    }
}

}  // namespace
}  // namespace basalt::kernels
