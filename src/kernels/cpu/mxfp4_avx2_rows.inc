// src/kernels/cpu/mxfp4_avx2_rows.inc - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 256-bit
// lanes. Included by mxfp4_avx2.cpp (BASALT_MXFP4_VNNI 0) and mxfp4_avx2_vnni.cpp (BASALT_MXFP4_VNNI 1: vpdpbusd).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once for all NT tokens using unsigned weights
// shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y) four-wise seed per token block,
// avoiding per-element sign flips. For multi-token calls (NT >= 2), even and odd blocks accumulate in separate passes
// so only half as many accumulators are live at once while preserving the exact two-accumulator FMA order of
// ggml_vec_dot_mxfp4_q8_0: same int32 sums per block, same d_y * e8m0_half scale, same (accum1, accum2) chains, and
// same final hsum8(accum1 + accum2).

namespace basalt::kernels::cpu {
namespace {

struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

// kvalues_mxfp4 + 12 in [0..24], duplicated across both 128-bit lanes for 256-bit vpshufb.
// For any y in [-128, 127], 2 * 24 * 128 = 6144 <= 32767 so vpmaddubsw never saturates.
alignas(32) constexpr uint8_t kValuesU8[32] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Low 128-bit lane extracts low nibbles (shift 0), high 128-bit lane extracts high nibbles (shift 4).
alignas(32) constexpr int32_t kNibbleShift[8] = {0, 0, 0, 0, 4, 4, 4, 4};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxHalfBlks = kMaxT * kMaxN / (2 * QK_MXFP4);
constexpr int kMaxFused2RowT = BASALT_MXFP4_VNNI ? 3 : 2;

// The pool streams the rows from DRAM, so each row asks for its bytes this far ahead of the decode (in bytes).
constexpr int kPrefetchAhead = 2048;
inline void row_ahead(const block_mxfp4* p) { _mm_prefetch((const char*) p + kPrefetchAhead, _MM_HINT_T0); }

// Pre-unpacked Q8_0 block (32 values) per token: quantized bytes and -12 * four-wise byte sums.
struct alignas(32) TokBlk {
    __m256i y;
    __m256i seed;
};

// Even blocks (2*ip) and odd blocks (2*ip + 1) sit in separate contiguous halves for sequential streaming.
struct alignas(32) TokBuf {
    TokBlk even[kMaxHalfBlks];
    TokBlk odd[kMaxHalfBlks];
    float d_even[kMaxHalfBlks];
    float d_odd[kMaxHalfBlks];
};

TokBuf* tok_buf() {
    alignas(32) static thread_local TokBuf buf;
    return &buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline __m256i decode_blk(const block_mxfp4* x, const __m256i values, const __m256i m4b, const __m256i nibble) {
    const __m256i bits = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) x->qs));
    return _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(bits, nibble), m4b));
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokBuf* tb) {
    const __m256i bias = _mm256_set1_epi8(12);
#if BASALT_MXFP4_VNNI
    const __m256i zero = _mm256_setzero_si256();
#else
    const __m256i neg_ones = _mm256_set1_epi16(-1);
#endif
    for (int ip = 0; ip < npairs; ++ip) {
        TokBlk* de = tb->even + (size_t) ip * NT;
        TokBlk* dod = tb->odd + (size_t) ip * NT;
        float* fe = tb->d_even + (size_t) ip * NT;
        float* fo = tb->d_odd + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            de[t].y = q0;
            dod[t].y = q1;
#if BASALT_MXFP4_VNNI
            de[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q0));
            dod[t].seed = _mm256_sub_epi32(zero, _mm256_dpbusd_avx_epi32(zero, bias, q1));
#else
            de[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q0), neg_ones);
            dod[t].seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, q1), neg_ones);
#endif
            fe[t] = h2f(y[t][2 * ip + 0].d);
            fo[t] = h2f(y[t][2 * ip + 1].d);
        }
    }
}

// Single-token (NT == 1): single sequential sweep over both blocks per pair, keeping all 2*R accumulators live.
template <int R>
inline void rows_dot_1tok(const block_mxfp4* const* w, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    const block_mxfp4* wp[R];
    __m256 acc1[R], acc2[R];
    for (int k = 0; k < R; ++k) {
        wp[k] = w[k];
        acc1[k] = acc2[k] = _mm256_setzero_ps();
    }
    const TokBlk* tke = tb->even;
    const TokBlk* tko = tb->odd;
    const float* tde = tb->d_even;
    const float* tdo = tb->d_odd;

    for (int ip = 0; ip < npairs; ++ip) {
        const __m256i y0 = tke[ip].y;
        const __m256i seed0 = tke[ip].seed;
        const __m256 dv0 = _mm256_broadcast_ss(tde + ip);
        for (int k = 0; k < R; ++k) row_ahead(wp[k]);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k], values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k]->e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed0, wu, y0);
#else
            const __m256i p = _mm256_add_epi32(seed0, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y0), ones));
#endif
            acc1[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv0, sv), _mm256_cvtepi32_ps(p), acc1[k]);
        }
        const __m256i y1 = tko[ip].y;
        const __m256i seed1 = tko[ip].seed;
        const __m256 dv1 = _mm256_broadcast_ss(tdo + ip);
        for (int k = 0; k < R; ++k) {
            const __m256i wu = decode_blk(wp[k] + 1, values, m4b, nibble);
            const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[wp[k][1].e]);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(seed1, wu, y1);
#else
            const __m256i p = _mm256_add_epi32(seed1, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, y1), ones));
#endif
            acc2[k] = _mm256_fmadd_ps(_mm256_mul_ps(dv1, sv), _mm256_cvtepi32_ps(p), acc2[k]);
            wp[k] += 2;
        }
    }
    for (int k = 0; k < R; ++k) res[k][0] = hsum8(_mm256_add_ps(acc1[k], acc2[k]));
}

template <int NT>
inline void dot_half_1row(const block_mxfp4* p0, int npairs, const TokBlk* tk, const float* td, __m256* acc_out) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT];
    for (int t = 0; t < NT; ++t) a0[t] = _mm256_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        const __m256i wu = decode_blk(p0, values, m4b, nibble);
        const __m256 sv = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        for (int t = 0; t < NT; ++t) {
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i p = _mm256_dpbusd_avx_epi32(tk[t].seed, wu, tk[t].y);
#else
            const __m256i p =
                _mm256_add_epi32(tk[t].seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu, tk[t].y), ones));
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv), _mm256_cvtepi32_ps(p), a0[t]);
        }
        p0 += 2;
        tk += NT;
        td += NT;
    }
    for (int t = 0; t < NT; ++t) acc_out[t] = a0[t];
}

template <int NT>
inline void dot_half_2row(const block_mxfp4* p0, const block_mxfp4* p1, int npairs, const TokBlk* tk, const float* td,
                          __m256 (*acc_out)[NT]) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
#if !BASALT_MXFP4_VNNI
    const __m256i ones = _mm256_set1_epi16(1);
#endif
    __m256 a0[NT], a1[NT];
    for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm256_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        row_ahead(p0);
        row_ahead(p1);
        const __m256i wu0 = decode_blk(p0, values, m4b, nibble);
        const __m256i wu1 = decode_blk(p1, values, m4b, nibble);
        const __m256 sv0 = _mm256_broadcast_ss(&kE8m0Lut.v[p0->e]);
        const __m256 sv1 = _mm256_broadcast_ss(&kE8m0Lut.v[p1->e]);
        for (int t = 0; t < NT; ++t) {
            const __m256i y = tk[t].y;
            const __m256i seed = tk[t].seed;
            const __m256 dv = _mm256_broadcast_ss(td + t);
#if BASALT_MXFP4_VNNI
            const __m256i q0 = _mm256_dpbusd_avx_epi32(seed, wu0, y);
            const __m256i q1 = _mm256_dpbusd_avx_epi32(seed, wu1, y);
#else
            const __m256i q0 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu0, y), ones));
            const __m256i q1 = _mm256_add_epi32(seed, _mm256_madd_epi16(_mm256_maddubs_epi16(wu1, y), ones));
#endif
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv0), _mm256_cvtepi32_ps(q0), a0[t]);
            a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(dv, sv1), _mm256_cvtepi32_ps(q1), a1[t]);
        }
        p0 += 2;
        p1 += 2;
        tk += NT;
        td += NT;
    }
    for (int t = 0; t < NT; ++t) {
        acc_out[0][t] = a0[t];
        acc_out[1][t] = a1[t];
    }
}

template <int NT>
inline void rows_dot_2(const block_mxfp4* w0, const block_mxfp4* w1, int npairs, const TokBuf* tb,
                       float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[2] = {w0, w1};
        rows_dot_1tok<2>(w, npairs, tb, res);
    } else if constexpr (NT <= kMaxFused2RowT) {
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_2row<NT>(w0, w1, npairs, tb->even, tb->d_even, acc1);
        dot_half_2row<NT>(w0 + 1, w1 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    } else {
        // Run both rows on the even half, then both on the odd half: zero accumulator spills in each 1-row pass
        // while keeping the active token half hot in L1D across both rows.
        alignas(32) __m256 acc1[2][NT], acc2[2][NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1[0]);
        dot_half_1row<NT>(w1, npairs, tb->even, tb->d_even, acc1[1]);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2[0]);
        dot_half_1row<NT>(w1 + 1, npairs, tb->odd, tb->d_odd, acc2[1]);
        for (int k = 0; k < 2; ++k)
            for (int t = 0; t < NT; ++t) res[k][t] = hsum8(_mm256_add_ps(acc1[k][t], acc2[k][t]));
    }
}

template <int NT>
inline void rows_dot_1(const block_mxfp4* w0, int npairs, const TokBuf* tb, float (*res)[kMaxT]) {
    if constexpr (NT == 1) {
        const block_mxfp4* w[1] = {w0};
        rows_dot_1tok<1>(w, npairs, tb, res);
    } else {
        alignas(32) __m256 acc1[NT], acc2[NT];
        dot_half_1row<NT>(w0, npairs, tb->even, tb->d_even, acc1);
        dot_half_1row<NT>(w0 + 1, npairs, tb->odd, tb->d_odd, acc2);
        for (int t = 0; t < NT; ++t) res[0][t] = hsum8(_mm256_add_ps(acc1[t], acc2[t]));
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* wg = (const block_mxfp4*) (blob + (size_t) r * gu_row);
        const block_mxfp4* wu = (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row);
        rows_dot_2<NT>(wg, wu, npairs, tb, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    float res[2][kMaxT];
    int r = r0;
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        const block_mxfp4* rB = (const block_mxfp4*) (w0 + (size_t) (r + 1) * row_bytes);
        rows_dot_2<NT>(rA, rB, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* rA = (const block_mxfp4*) (w0 + (size_t) r * row_bytes);
        rows_dot_1<NT>(rA, npairs, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// 768-input W_up: four 32-value blocks map to eight consecutive CUDA lanes.
// Pack the half-block sums in SIMD registers without converting or changing any integer code.
struct alignas(32) CudaOrderUpGroup {
    TokBlk q[4];
    __m256 d;
};

inline __m256i cuda_order_up_dot(__m256i w, const TokBlk& x) {
#if BASALT_MXFP4_VNNI
    return _mm256_dpbusd_avx_epi32(x.seed, w, x.y);
#else
    return _mm256_add_epi32(x.seed, _mm256_madd_epi16(_mm256_maddubs_epi16(w, x.y), _mm256_set1_epi16(1)));
#endif
}

inline __m256 cuda_order_up_dup(__m128 v) {
    // Duplicate the scale of each block for its two half-block dots.
    return _mm256_permutevar8x32_ps(_mm256_castps128_ps256(v), _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
}

template<int NT, int MODE>
inline void cuda_order_up_group(const block_mxfp4* row, const CudaOrderUpGroup* x, __m256* acc) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValuesU8);
    const __m256i mask = _mm256_set1_epi8(15);
    const __m256i nibble = _mm256_load_si256((const __m256i*) kNibbleShift);
    const __m256i w0 = decode_blk(row, values, mask, nibble);
    const __m256i w1 = decode_blk(row+1, values, mask, nibble);
    const __m256i w2 = decode_blk(row+2, values, mask, nibble);
    const __m256i w3 = decode_blk(row+3, values, mask, nibble);
    const __m256 dw = cuda_order_up_dup(_mm_setr_ps(kE8m0Lut.v[row[0].e], kE8m0Lut.v[row[1].e],
                                               kE8m0Lut.v[row[2].e], kE8m0Lut.v[row[3].e]));
    for (int t = 0; t < NT; ++t) {
        const __m256i p01 = _mm256_hadd_epi32(cuda_order_up_dot(w0,x[t].q[0]), cuda_order_up_dot(w1,x[t].q[1]));
        const __m256i p23 = _mm256_hadd_epi32(cuda_order_up_dot(w2,x[t].q[2]), cuda_order_up_dot(w3,x[t].q[3]));
        // Add the low and high nibble contributions; lanes are [b0p0,b0p1,...,b3p1].
        const __m128i q01 = _mm_add_epi32(_mm256_castsi256_si128(p01), _mm256_extracti128_si256(p01,1));
        const __m128i q23 = _mm_add_epi32(_mm256_castsi256_si128(p23), _mm256_extracti128_si256(p23,1));
        const __m256i sums = _mm256_inserti128_si256(_mm256_castsi128_si256(q01), q23, 1);
        const __m256 scale = _mm256_mul_ps(dw, x[t].d);
        const __m256 dots = _mm256_cvtepi32_ps(sums);
        // Keep the V1 FMA order; MODE 2 adds the independent upper-half lanes by a separate FP32 add.
        if constexpr (MODE == 0) acc[t] = _mm256_fmadd_ps(scale,dots,_mm256_setzero_ps());
        else if constexpr (MODE == 1) acc[t] = _mm256_fmadd_ps(scale,dots,acc[t]);
        else acc[t] = _mm256_add_ps(acc[t],_mm256_fmadd_ps(scale,dots,_mm256_setzero_ps()));
    }
}

template<int NT>
void cuda_order_up_rows(const uint8_t* w, size_t row_bytes, const void* const* act, float* const* out, int r0, int r1) {
    const __m256i bias = _mm256_set1_epi8(12);
    CudaOrderUpGroup q[6][NT];
    // Prepare the same signed Q8 data once for each token; share decoded weights across tokens.
    for (int g = 0; g < 6; ++g) {
        for (int t = 0; t < NT; ++t) {
            const auto* a = static_cast<const block_q8_0*>(act[t]) + 4*g;
            for (int b = 0; b < 4; ++b) {
                auto& z = q[g][t].q[b];
                z.y = _mm256_loadu_si256((const __m256i*) a[b].qs);
#if BASALT_MXFP4_VNNI
                const __m256i zero = _mm256_setzero_si256();
                z.seed = _mm256_sub_epi32(zero,_mm256_dpbusd_avx_epi32(zero,bias,z.y));
#else
                z.seed = _mm256_madd_epi16(_mm256_maddubs_epi16(bias,z.y),_mm256_set1_epi16(-1));
#endif
            }
            q[g][t].d = cuda_order_up_dup(_mm_setr_ps(h2f(a[0].d),h2f(a[1].d),h2f(a[2].d),h2f(a[3].d)));
        }
    }
    for (int r = r0; r < r1; ++r) {
        const auto* row = reinterpret_cast<const block_mxfp4*>(w+size_t(r)*row_bytes);
        __m256 lo[NT], hi[NT];
        row_ahead(row);
        // CUDA lanes 0..7: blocks 0..3 + 16..19, then XOR-16 adds blocks 8..11.
        cuda_order_up_group<NT,0>(row,q[0],lo);
        cuda_order_up_group<NT,1>(row+16,q[4],lo);
        cuda_order_up_group<NT,2>(row+8,q[2],lo);
        // CUDA lanes 8..15: blocks 4..7 + 20..23, then XOR-16 adds blocks 12..15.
        cuda_order_up_group<NT,0>(row+4,q[1],hi);
        cuda_order_up_group<NT,1>(row+20,q[5],hi);
        cuda_order_up_group<NT,2>(row+12,q[3],hi);
        // XOR-8 followed by XOR-4,2,1 is the V1 reduction, performed without scalar lane traffic.
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(_mm256_add_ps(lo[t],hi[t]));
    }
}

// The main-card CUDA Sparse kernel splits 128 groups into eight contiguous 16-group ranges.
// It accumulates exact signed integer dots within each group, then FMA per group, then adds the eight warp sums in order.
constexpr int kSpNanoRows = 768;
constexpr int kSpNanoGroups = 128;
constexpr int kSpNanoWarpGroups = 16;
constexpr size_t kSpNanoGBytes = size_t(kSpNanoRows)*17;
constexpr size_t kSpNanoColStride = kSpNanoRows/2;
template<int NT> struct SpNanoPlan {
    uint8_t col[32];
    int count;
    int32_t q4[NT][8];
    int seed[NT];
    bool active[NT];
    float d[NT];
};

template<int NT>
void sp_nano_plan(const void* const* hq, SpNanoPlan<NT>* plans) {
    for (int g = 0; g < kSpNanoGroups; ++g) {
        auto& p = plans[g];
        uint32_t mask = 0;
        const block_q8_0* a[NT];
        for (int t = 0; t < NT; ++t) {
            a[t] = static_cast<const block_q8_0*>(hq[t])+g;
            const auto v = _mm256_loadu_si256((const __m256i*) a[t]->qs);
            const uint32_t bits = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v,_mm256_setzero_si256())));
            p.active[t] = bits != 0;
            mask |= bits;
            p.d[t] = h2f(a[t]->d);
        }
        // Union of active columns; padded lanes carry zero codes for every token.
        int n = 0;
        while (mask) {
            p.col[n++] = uint8_t(std::countr_zero(mask));
            mask &= mask-1;
        }
        p.count = (n+3)&~3;
        for (int i = n; i < p.count; ++i) p.col[i] = 0;
        for (int t = 0; t < NT; ++t) {
            int sum = 0;
            for (int i = 0; i < p.count; i += 4) {
                uint32_t word = 0;
                for (int j = 0; j < 4; ++j) {
                    const int code = i+j<n ? a[t]->qs[p.col[i+j]] : 0;
                    word |= uint32_t(uint8_t(code)) << (8*j);
                    sum += code;
                }
                p.q4[t][i/4] = std::bit_cast<int32_t>(word);
            }
            // The unsigned lookup table adds 12 to each weight; subtract exactly 12 times the code sum.
            p.seed[t] = -12*sum;
        }
    }
}

inline __m256 sp_nano_scales(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e,_mm256_set1_epi32(1)),23);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000),e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm,sub,_mm256_cmpgt_epi32(_mm256_set1_epi32(2),e)));
}

inline void sp_nano_transpose(const uint8_t* w, const uint8_t* col, __m256i (&v)[2]) {
    // Transpose packed nibbles before decoding: four columns, sixteen packed bytes, two vectors of eight rows.
    const auto a = _mm_loadu_si128((const __m128i*) (w+size_t(col[0])*kSpNanoColStride));
    const auto b = _mm_loadu_si128((const __m128i*) (w+size_t(col[1])*kSpNanoColStride));
    const auto c = _mm_loadu_si128((const __m128i*) (w+size_t(col[2])*kSpNanoColStride));
    const auto d = _mm_loadu_si128((const __m128i*) (w+size_t(col[3])*kSpNanoColStride));
    const auto ab0 = _mm_unpacklo_epi8(a,b), ab1 = _mm_unpackhi_epi8(a,b);
    const auto cd0 = _mm_unpacklo_epi8(c,d), cd1 = _mm_unpackhi_epi8(c,d);
    v[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(ab0,cd0)),_mm_unpackhi_epi16(ab0,cd0),1);
    v[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(ab1,cd1)),_mm_unpackhi_epi16(ab1,cd1),1);
}

template<int NT>
void sp_nano_rows(const uint8_t* w, const void* const* hq, float* const* out, int r0, int r1) {
    SpNanoPlan<NT> plans[kSpNanoGroups];
    sp_nano_plan<NT>(hq,plans);
    const auto values = _mm256_load_si256((const __m256i*) kValuesU8);
    const auto mask = _mm256_set1_epi8(15);
    const auto zero = _mm256_setzero_ps();
    // Two 16-byte tiles of each 64-row chunk; the upper nibble is row +32.
    for (int r = r0; r < r1; r += 64) {
        for (int half = 0; half < 32; half += 16) {
            const int ro = r+half;
            __m256 total[NT][4];
            for (int t = 0; t < NT; ++t) for (int v = 0; v < 4; ++v) total[t][v]=zero;
            for (int warp = 0; warp < 8; ++warp) {
                __m256 acc[NT][4];
                for (int t = 0; t < NT; ++t) for (int v = 0; v < 4; ++v) acc[t][v]=zero;
                for (int g = warp*kSpNanoWarpGroups; g < (warp+1)*kSpNanoWarpGroups; ++g) {
                    const auto& p = plans[g];
                    if (!p.count) continue;
                    const uint8_t* group = w + size_t(g)*kSpNanoGBytes;
                    const uint8_t* cols = group+kSpNanoRows+r/2+half;
                    __m256i sums[NT][4];
                    for (int t = 0; t < NT; ++t) for (int v = 0; v < 4; ++v) sums[t][v]=_mm256_set1_epi32(p.seed[t]);
                    for (int i = 0; i < p.count; i += 4) {
                        __m256i packed[2];
                        sp_nano_transpose(cols,p.col+i,packed);
                        const __m256i decoded[4] = {
                            _mm256_shuffle_epi8(values,_mm256_and_si256(packed[0],mask)),
                            _mm256_shuffle_epi8(values,_mm256_and_si256(packed[1],mask)),
                            _mm256_shuffle_epi8(values,_mm256_and_si256(_mm256_srli_epi16(packed[0],4),mask)),
                            _mm256_shuffle_epi8(values,_mm256_and_si256(_mm256_srli_epi16(packed[1],4),mask))
                        };
                        for (int t = 0; t < NT; ++t) {
                            const __m256i q = _mm256_set1_epi32(p.q4[t][i/4]);
                            for (int v = 0; v < 4; ++v) {
#if BASALT_MXFP4_VNNI
                                sums[t][v] = _mm256_dpbusd_avx_epi32(sums[t][v],decoded[v],q);
#else
                                sums[t][v] = _mm256_add_epi32(sums[t][v],_mm256_madd_epi16(_mm256_maddubs_epi16(decoded[v],q),_mm256_set1_epi16(1)));
#endif
                            }
                        }
                    }
                    const __m256 dw[4] = {sp_nano_scales(group+ro),sp_nano_scales(group+ro+8),
                                          sp_nano_scales(group+ro+32),sp_nano_scales(group+ro+40)};
                    for (int t = 0; t < NT; ++t) if (p.active[t]) {
                        // Each group's scale product is rounded before the FMA, as in sp_entry.
                        const __m256 d = _mm256_set1_ps(p.d[t]);
                        for (int v = 0; v < 4; ++v)
                            acc[t][v] = _mm256_fmadd_ps(_mm256_mul_ps(dw[v],d),_mm256_cvtepi32_ps(sums[t][v]),acc[t][v]);
                    }
                }
                // The GPU kernel's final reduction visits warps 0..7, not a tree.
                for (int t = 0; t < NT; ++t) for (int v = 0; v < 4; ++v) total[t][v]=_mm256_add_ps(total[t][v],acc[t][v]);
            }
            for (int t = 0; t < NT; ++t) {
                _mm256_storeu_ps(out[t]+ro,total[t][0]);
                _mm256_storeu_ps(out[t]+ro+8,total[t][1]);
                _mm256_storeu_ps(out[t]+ro+32,total[t][2]);
                _mm256_storeu_ps(out[t]+ro+40,total[t][3]);
            }
        }
    }
}

}  // namespace

void BASALT_MXFP4_EXPORT(mxfp4_256_cuda_order_sparse_down_rows)(const uint8_t* w, const void* const* hq, int nt,
                                                              float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // Keep integer and FP32 accumulators in a small working set, including on cores with limited register resources.
    for (int t = 0; t < nt; t += 2) {
        if (nt-t==1) sp_nano_rows<1>(w,hq+t,out+t,r0,r1);
        else sp_nano_rows<2>(w,hq+t,out+t,r0,r1);
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_cuda_order_up_rows)(const uint8_t* w, size_t row_bytes, const void* const* act,
                                                     int nt, float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    // At most four tokens per group limits register pressure without changing the order for any token.
    for (int t = 0; t < nt; t += 4) {
        switch (nt-t < 4 ? nt-t : 4) {
            case 1: cuda_order_up_rows<1>(w,row_bytes,act+t,out+t,r0,r1); break;
            case 2: cuda_order_up_rows<2>(w,row_bytes,act+t,out+t,r0,r1); break;
            case 3: cuda_order_up_rows<3>(w,row_bytes,act+t,out+t,r0,r1); break;
            case 4: cuda_order_up_rows<4>(w,row_bytes,act+t,out+t,r0,r1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_gu_rows)(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                                            const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 8: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void BASALT_MXFP4_EXPORT(mxfp4_256_down_rows)(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                                              float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            case 8: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
