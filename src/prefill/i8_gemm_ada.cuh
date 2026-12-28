// src/prefill/i8_gemm_ada.cuh - Ada (sm_89) segmented INT8 m16n8k32 GEMM fallback for prefill/i8_gemm.cu.
#pragma once

namespace basalt::prefill::i8 {
namespace {

// A block takes kBr weight rows by kBt tokens.  Warp tiling: kWt warps split the token tile, kWr warps split the row
// tile; each warp computes (kBt/kWt) tokens x (kBr/kWt rows) with mma.sync.m16n8k32.  The dense path runs a 3-stage
// cp.async pipeline (one barrier per K block, 2 stages in flight) with per-thread chunk addresses precomputed once;
// the bit-plane path keeps its 2-stage 128-wide pipeline.  All shared memory is dynamic (kBt=256 configs exceed the
// 48 KB static limit).  The tokens go in groups of kAdaGroup (row tiles first inside a group) so a group's
// activations stay in the L2 cache.
constexpr int kAdaGroup = 1024;
constexpr int kAdaBk = 64;
constexpr int kAdaNt = 256;
constexpr int kAdaBr = 128;

struct AdaSeg {
    const int8_t* w;
    const float* scale;
    void* dst;
    int64_t ld;
    int rows, tile0;
};
struct AdaArgs {
    const int8_t* act;
    const float* a_scale;
    AdaSeg seg[kMaxSegments];
    int nseg, ntok, k_cols, tok_tiles, row_tiles, epi;
};

__device__ __forceinline__ unsigned ada_su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ada_ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ada_cp16z(void* dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(ada_su(dst)), "l"(src), "r"(n) : "memory");
}
template <bool Planes>
__device__ __forceinline__ int ada_sw(int row, int byte) {
    if constexpr (Planes) return row * 128 + (byte ^ ((row & 7) << 4));
    else return row * kAdaBk + (byte ^ ((row & 3) << 4));
}

template <bool Planes, int kBt, int kBr, int kWt, int kWr>
__global__ void __launch_bounds__(kAdaNt) gemm_ada_kernel(const __grid_constant__ AdaArgs p) {
    constexpr int kBk = Planes ? 128 : kAdaBk;
    constexpr int kWtok = kBt / kWt, kMt = kWtok / 16;
    constexpr int kWrow = kBr / kWr, kMr = kWrow / 8;
    constexpr int kSt = Planes ? 2 : 3;
    constexpr int kActBytes = kSt * kBt * kBk;
    constexpr int kWBytes = kSt * kBr * kBk;
    extern __shared__ __align__(128) unsigned char smem_dyn[];
    unsigned char* const act_s = smem_dyn;
    unsigned char* const w_s = smem_dyn + kActBytes;

    const int b = (int) blockIdx.x;
    constexpr int kGt = kAdaGroup / kBt;   // a group's token tiles
    const int grp = b / (kGt * p.row_tiles), in = b - grp * kGt * p.row_tiles, wide = min(kGt, p.tok_tiles - grp * kGt);
    const int tt = grp * kGt + in % wide, rt = in / wide;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i)
        if (rt >= p.seg[i].tile0) si = i;
    const AdaSeg& s = p.seg[si];
    const int row0 = (rt - s.tile0) * kBr, tok0 = tt * kBt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / kWr, wrw = warp % kWr;
    const int k_tiles = p.k_cols / kBk;

    int acc[kMt][kMr][4] = {};
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = lane & 7, b_col = ((lane >> 3) & 1) * 16;

    auto compute_stage = [&](int st) {
        const unsigned char* const as = act_s + st * kBt * kBk;
        unsigned char* const ws = w_s + st * kBr * kBk;
        if constexpr (Planes) {
            for (int it = tid; it < kBr * 4; it += kAdaNt) {
                const int row = it >> 2, j = it & 3;
                basalt::kernels::i8p::Block blk;
                blk.nib = *reinterpret_cast<const uint4*>(ws + ada_sw<true>(row, 16 * j));
                blk.top = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 64 + 8 * j));
                blk.low = *reinterpret_cast<const uint2*>(ws + ada_sw<true>(row, 96 + 8 * j));
                uint32_t q[8];
                basalt::kernels::i8p::codes(blk, q);
                __syncwarp();
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j)) = make_uint4(q[0], q[1], q[2], q[3]);
                *reinterpret_cast<uint4*>(ws + ada_sw<true>(row, 32 * j + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int ks = 0; ks < kBk / 32; ++ks) {
            unsigned a[kMt][4], b_frag[kMr][2];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                      ada_su(as + ada_sw<Planes>(wtk * kWtok + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < kMr; ++mr)
                ada_ldsm2(b_frag[mr][0], b_frag[mr][1],
                          ada_su(ws + ada_sw<Planes>(wrw * kWrow + mr * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
                for (int mr = 0; mr < kMr; ++mr)
                    mma_s8(acc[mt][mr], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b_frag[mr][0], b_frag[mr][1]);
        }
    };

    if constexpr (Planes) {
        auto issue_p = [&](int kt, int st) {
            unsigned char* const as = act_s + st * kBt * kBk;
            unsigned char* const ws = w_s + st * kBr * kBk;
            const int k0 = kt * kBk;
            constexpr int ROW_CHUNKS = kBk / 16;
            constexpr int A_CHUNKS = (kBt * kBk) / 16;
            for (int idx = tid; idx < A_CHUNKS; idx += kAdaNt) {
                const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
                const int tk = tok0 + r;
                const bool ok = tk < p.ntok;
                ada_cp16z(as + ada_sw<true>(r, c), ok ? (p.act + (int64_t) tk * p.k_cols + k0 + c) : p.act, ok ? 16 : 0);
            }
            constexpr int W_CHUNKS = (kBr * kBk) / 16;
            for (int idx = tid; idx < W_CHUNKS; idx += kAdaNt) {
                const int r = idx / ROW_CHUNKS, c = (idx % ROW_CHUNKS) * 16;
                ada_cp16z(ws + ada_sw<true>(r, c), s.w + (int64_t) (row0 + r) * p.k_cols + k0 + c, 16);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_tiles > 0) issue_p(0, 0);
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) {
                issue_p(kt + 1, (kt + 1) & 1);
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();
            compute_stage(kt & 1);
            __syncthreads();
        }
    } else {
        // dense: per-thread 16 B chunk tables once; the K loop only adds k0
        constexpr int kRowChunks = kBk / 16;
        constexpr int kACh = (kBt * kBk) / 16 / kAdaNt;
        constexpr int kWCh = (kBr * kBk) / 16 / kAdaNt;
        static_assert(kACh * kAdaNt * 16 == kBt * kBk && kWCh * kAdaNt * 16 == kBr * kBk, "chunk split");
        unsigned short dA[kACh], dW[kWCh];
        int64_t sA[kACh], sW[kWCh];
        int lA[kACh];
#pragma unroll
        for (int i = 0; i < kACh; ++i) {
            const int idx = tid + i * kAdaNt;
            const int r = idx / kRowChunks, c = (idx % kRowChunks) * 16;
            const int tk = tok0 + r;
            const bool ok = tk < p.ntok;
            dA[i] = (unsigned short) ada_sw<false>(r, c);
            sA[i] = ok ? ((int64_t) tk * p.k_cols + c) : 0;
            lA[i] = ok ? 16 : 0;
        }
#pragma unroll
        for (int i = 0; i < kWCh; ++i) {
            const int idx = tid + i * kAdaNt;
            const int r = idx / kRowChunks, c = (idx % kRowChunks) * 16;
            dW[i] = (unsigned short) ada_sw<false>(r, c);
            sW[i] = (int64_t) (row0 + r) * p.k_cols + c;
        }
        auto issue_dense = [&](int kt, int st) {
            const int k0 = kt * kBk;
            unsigned char* const asb = act_s + st * kBt * kBk;
            unsigned char* const wsb = w_s + st * kBr * kBk;
#pragma unroll
            for (int i = 0; i < kACh; ++i)
                ada_cp16z(asb + dA[i], lA[i] ? (p.act + sA[i] + k0) : p.act, lA[i]);
#pragma unroll
            for (int i = 0; i < kWCh; ++i)
                ada_cp16z(wsb + dW[i], s.w + sW[i] + k0, 16);
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        if (k_tiles > 0) issue_dense(0, 0);
        if (k_tiles > 1) issue_dense(1, 1);
        int st = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            const int stn = (st + 2) % 3;
            if (kt + 2 < k_tiles) issue_dense(kt + 2, stn);
            compute_stage(st);
            st = (st + 1) % 3;
        }
    }

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * kWtok + mt * 16 + (lane >> 2) + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < kMr; ++mr) {
                const int r = row0 + wrw * kWrow + mr * 8 + 2 * (lane & 3);
                const float2 sw2 = __ldg(reinterpret_cast<const float2*>(s.scale + r));
                const float2 v = make_float2(i8_value(acc[mt][mr][2 * h], sa, sw2.x),
                                             i8_value(acc[mt][mr][2 * h + 1], sa, sw2.y));
                i8_store2(s.dst, s.ld, tk, r, v, p.epi);
            }
        }
}

template <bool Planes, int kBt, int kBr, int kWt, int kWr>
void launch_ada(const AdaArgs& p, unsigned blocks, cudaStream_t st) {
    constexpr int kBk = Planes ? 128 : kAdaBk;
    constexpr int kSt = Planes ? 2 : 3;
    constexpr int bytes = kSt * (kBt + kBr) * kBk;
    auto kfn = gemm_ada_kernel<Planes, kBt, kBr, kWt, kWr>;
    static const bool once = [kfn]() {
        if (bytes > 48 * 1024)
            cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
        return true;
    }();
    (void) once;
    kfn<<<blocks, kAdaNt, bytes, st>>>(p);
}

struct DenseCfg {
    int bt, br;
};
static DenseCfg pick_dense(int64_t tokens, int64_t rows) {
    static const int sms = [] { int v = 0, d = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); return v; }();
    const int64_t t128 = rows / 128;
    return ((tokens + 63) / 64 * t128 > 4 * (int64_t) sms) ? DenseCfg{128, 128} : DenseCfg{64, 128};
}

static int tile_tokens(bool planes, int64_t tokens, int64_t tiles) {
    if (planes) return 64;
    return pick_dense(tokens, tiles * 128).bt;
}

}  // namespace

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue, size_t) {
    if (tokens <= kGemvMaxT) return {};
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    if (seg[0].planes) return {64, 128, 1, 0, false, 0};
    const DenseCfg c = pick_dense(tokens, rows);
    return {c.bt, c.br, 1, 0, false, 0};
}

static int env_int(const char* name) {
    const char* e = std::getenv(name);
    return e && *e ? std::atoi(e) : 0;
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t, const float* act_scales) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens <= kGemvMaxT) return gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream, act_scales);
    const bool planes = seg[0].planes;
    for (int i = 1; i < nseg; ++i)
        if (seg[i].planes != planes) {
            basalt::log::error("basalt", "i8 gemm: mixed bit-plane and dense segments are unsupported on Ada");
            std::exit(1);
        }
    if (planes && w_cols % 128 != 0) {
        basalt::log::error("basalt", "i8 gemm: bit-plane columns (%lld) must be a multiple of 128", (long long) w_cols);
        std::exit(1);
    }
    int64_t rows = 0;
    check(seg, nseg, w_cols, tokens, rows);
    static const int env_bt = env_int("BASALT_I8_BT");
    static const int env_br = env_int("BASALT_I8_BR");
    const DenseCfg dc = pick_dense(tokens, rows);
    int bt = planes ? 64 : dc.bt;
    int br = planes ? 128 : dc.br;
    if (!planes && env_bt > 0) bt = env_bt;
    if (!planes && env_br > 0) br = env_br;
    if (!((br == 128 || br == 64) && (bt == 64 || bt == 128 || bt == 256))) {
        bt = dc.bt;
        br = dc.br;
    }
    AdaArgs p{};
    p.act = static_cast<const int8_t*>(act);
    p.a_scale = act_scales ? act_scales : plane_scales(const_cast<void*>(act), tokens, w_cols);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {static_cast<const int8_t*>(s.w),
                    s.scales ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols),
                    s.dst, s.ld_dst, (int) s.rows, tiles};
        tiles += (int) (s.rows / br);
    }
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.k_cols = (int) w_cols;
    p.tok_tiles = (int) ((tokens + bt - 1) / bt);
    p.row_tiles = tiles;
    p.epi = (int) epi;
    const unsigned blocks = (unsigned) (p.tok_tiles * tiles);
    const cudaStream_t st = (cudaStream_t) stream;
    if (planes) launch_ada<true, 64, 128, 2, 4>(p, blocks, st);
    else if (bt == 256 && br == 128) launch_ada<false, 256, 128, 4, 2>(p, blocks, st);
    else if (bt == 256 && br == 64) launch_ada<false, 256, 64, 4, 2>(p, blocks, st);
    else if (bt == 128 && br == 64) launch_ada<false, 128, 64, 2, 4>(p, blocks, st);
    else if (bt == 128) launch_ada<false, 128, 128, 2, 4>(p, blocks, st);
    else launch_ada<false, 64, 128, 2, 4>(p, blocks, st);
    ck("gemm");
}

}  // namespace basalt::prefill::i8