// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. A block takes the query heads of one key/value head over a run of positions: its rows
// are (head, position) pairs, head-major, 16 a warp. Blocks are grouped by key/value head so concurrent blocks share the
// same cache stream in L2. Long global quantized prompts dequantize the layer's cache once into a stream-ordered contiguous
// fp16 buffer and run the direct fp16 tile path over the same tile width, giving the same bits as inline conversion.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2); a row's output is multiplied by sigmoid of its gate as it is stored.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"
#include "qk_int8.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
#if BASALT_CUDA_CC >= 90
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

#endif  // BASALT_CUDA_CC >= 90

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

// Decode one quantized global cache [0..cells-1] into contiguous [cells][n_kv][HD] fp16 cells, producing the exact fp16
// bits that attn_prompt_kernel's inline converter produces.
template <int KF>
__device__ __forceinline__ void stage_kv_to_fp16_body(SegKv kv, int64_t k_cs, int64_t v_cs,
                                                      __half* __restrict__ k_out, __half* __restrict__ v_out, int cells,
                                                      int n_kv, int bx, int by, int tx) {
    const int64_t idx = (int64_t) bx * 256 + tx;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) cells * n_kv) return;
    const int64_t cell = ch / n_kv;
    const int h = (int) (ch - cell * n_kv);
    const bool in_far = kv.kv_near > 0 && cell >= kv.kv_near;
    const uint8_t* src = in_far
        ? static_cast<const uint8_t*>(by ? kv.far_v : kv.far_k) + (cell - kv.kv_near) * kv.far_cs
        : static_cast<const uint8_t*>(by ? kv.v : kv.k) + cell * (by ? v_cs : k_cs);
    __half* dst = (by ? v_out : k_out) + ch * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::F16) {
        out = *reinterpret_cast<const uint4*>(src + (int64_t) h * HD * 2 + 16 * g8);
    } else if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

template <int KF>
__global__ void __launch_bounds__(256) stage_kv_to_fp16_kernel(SegKv kv, int64_t k_cs, int64_t v_cs,
                                                               __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                               int cells, int n_kv) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_kv_to_fp16_body<KF>(kv, k_cs, v_cs, k_out, v_out, cells, n_kv, (int) blockIdx.x, (int) blockIdx.y,
                              (int) threadIdx.x);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] of the keys, of the values (fp16: halves, box 64 x 1 x kKeys; else bytes, 128)
    MapArg ksmap, vsmap;   // int8/nvfp4: [cells][16] bytes from the cell's scales on (box 16 x kKeys)
    // the blocks (blockIdx.x, grouped by kv head): the first `big` take 16 * kConsumers / G positions each from the
    // chunk's end down, the rest `small` positions each from row `split` down (shape(), so the last wave is not a few
    // full blocks on a card otherwise idle)
    int big, small, split;
};

struct PromptStripArgs {
    PromptArgs base;
    int64_t strip_k0;
    int strip_cells;
    float* ml_acc;
    int first_strip;
    int last_strip;
    // sm_89 staged INT8 strip: codes [strip_cells][n_kv][HD], scales [n_kv][strip_cells][2 halfs], values fp16 [strip_cells][n_kv][HD]
    const uint8_t* stage_k;
    const __half* stage_v;
    const __half* stage_s;
    int64_t stage_v_cell_bytes;
    // Prefill KVMem recall: bit p says local page p (64 cells) of this strip may contribute keys.
    uint32_t page_allow[32];
    int use_page_allow;
    // Device-side physical-far-page bitmap (32768 bits) built by kvmem_build_picked; when set, tile_ok reads
    // page_table + this bitmap instead of copying a per-strip host allow mask into kernel arguments.
    const uint32_t* picked_fp;
    // Compact active-tile list built by kvmem_build_active for selective KVMem prefill; when non-null the kernel
    // iterates only these tiles (already filtered to near + picked far pages) instead of every historical tile.
    const int32_t* active_tiles;
    const int32_t* active_count;
    int32_t active_start;   // global index into active_tiles of the first tile in this compact staging batch
};

constexpr int kConsumers = 7;   // a block's computing warps; one more stages (fp16) or fetches and converts (int8, E4M3, NVFP4)

#if BASALT_CUDA_CC >= 90
// KF: the cache format (KvType); kKeys keys a tile, kStages fp16 tile stages, kRawStages raw ones (int8, E4M3, NVFP4)
template <int KF, int kKeys, int kStages, int kRawStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    // a raw stage (int8, E4M3): the keys' codes, the values' codes, then (int8) each row's 16 bytes of scales
    // (NVFP4: a row's codes are HD / 2 bytes, and like int8 each row takes 16 bytes of scales: 8 a head)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (KF == (int) KvType::I8 || KF == (int) KvType::N4 ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr int kBarAt = kRawAt + (kDirect ? 0 : kRawStages * kRaw);
    static constexpr size_t smem() { return (size_t) kBarAt + (2 * kStages + kRawStages) * 8; }   // then the barriers
};

template <int KF, int kKeys, int kStages, int kRawStages>
__global__ void __launch_bounds__(Cfg<KF, kKeys, kStages, kRawStages>::kThreads, 1)
    attn_prompt_kernel(const __grid_constant__ PromptArgs a, int rows) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;   // static: read inside lambdas (MSVC)
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                                 // a stage read by every consumer
    uint64_t* rfull = empty + kStages;                                // a raw stage's rows in
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], grouped by kv head with the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small;
        const int rem = b - a.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;                   // positions a block
    const int active = (P * G + 15) / 16;             // its consumers holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, C::kDirect ? 1 : 32), bar_init(empty + s, active);
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // a tile's first cell: a block's keys span less than a ring and a ring is whole tiles, so a tile is consecutive cells;
    // keys past the map's cells (the chunk's end) come in as zeros, keys of a tile outside [kmin, kmax] are written cells
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    if (wp == kConsumers && C::kDirect) {
        if (lane != 0) return;   // the producer: tile i into stage i % kStages once its last use is released
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, c0 = cell0(t0 + i);
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            uint8_t* st = sm + s * C::kStage;
            bar_expect(full + s, C::kStage);
            tma3(st, &a.kmap, 0, h, c0, full + s);
            tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
            tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
            tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
        }
        return;
    }
    if constexpr (!C::kDirect) if (wp == kConsumers) {   // int8, E4M3, NVFP4: tile i's raw rows into raw stage i % kRawStages
                                                       // (lane 0), converted into stage i % kStages by the warp
        const auto fetch = [&](int i) {
            if (lane != 0) return;
            const int r = i % kRawStages, c0 = cell0(t0 + i);
            uint8_t* raw = sm + C::kRawAt + r * C::kRaw;
            bar_expect(rfull + r, C::kRaw);
            tma3(raw, &a.kmap, 0, h, c0, rfull + r);
            tma3(raw + kKeys * C::kRowB, &a.vmap, 0, h, c0, rfull + r);
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                tma2(raw + C::kRawCodes, &a.ksmap, 0, c0, rfull + r);
                tma2(raw + C::kRawCodes + kKeys * 16, &a.vsmap, 0, c0, rfull + r);
            }
        };
        const auto convert = [&](const uint8_t* raw, __half* kt, int x0, int step) {
            constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
#pragma unroll 4
            for (int x = x0; x < n; x += step) {
                const int row = x / per_row, c = x - row * per_row;   // key rows then value rows
                uint4 out;
                if constexpr (KF == (int) KvType::N4) {   // the row's 4 code bytes of piece c, its group's scale byte
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                      raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once: the
                    // product of an int8 and an fp16 is exact in fp32, so this is (float) c * scale rounded to fp16
                    const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
                const int part = row >= kKeys, rr = row - part * kKeys;
                *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
            }
        };
        for (int i = 0; i < kRawStages && t0 + i <= t1; ++i) fetch(i);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, r = i % kRawStages;
            bar_wait(rfull + r, (unsigned) ((i / kRawStages) & 1));
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(sm + C::kRawAt + r * C::kRaw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);   // every lane: its rows written
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // its reads of the raw stage before the refill
            __syncwarp();
            if (t0 + i + kRawStages <= t1) fetch(i + kRawStages);
        }
        return;
    }
    if (wp >= active) return;   // no rows: off the tensor pipe
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) v[nt][c] = s[nt][2 * e + c] * kLog2e;
            // Only a tile touching a boundary of the block's positions can need a mask.
            if (tile * kKeys + kKeys - 1 > (int) a.pos0 + first || (W > 0 && tile * kKeys < kmax - W + 1)) {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kKeys + nt * 8 + 2 * t + c;
                        if (key < rlo[e] || key > rhi[e]) v[nt][c] = -INFINITY;
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };
    float sc[NK][4] = {};
    bar_wait(full, 0);
    qk(keys_of(0), sc);
    for (int i = 0; t0 + i <= t1; ++i) {
        const int s = i % kStages, tile = t0 + i;
        float sn[NK][4] = {};
        if (tile < t1) {
            const int s1 = (i + 1) % kStages;
            bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
            qk(keys_of(s1), sn);
        }
        soft_pv(tile, sc, keys_of(s) + kKeys * HD);
        if constexpr (C::kDirect) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
#pragma unroll
        for (int x = 0; x < NK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

#endif  // BASALT_CUDA_CC >= 90

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM (a consumer alone on
// its scheduler runs faster than two sharing one).  Every row's arithmetic is the same in any block.
int shape(PromptArgs& a, int rows, int G, int warps = kConsumers) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * warps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

#if BASALT_CUDA_CC >= 90
template <int KF, int kKeys, int kStages, int kRawStages = 0>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static_assert(C::smem() <= 99 * 1024, "one block an SM");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const cuuint64_t cells = (cuuint64_t) std::min<int64_t>(kv.cap, a.pos0 + rows), nkv = (cuuint64_t) a.sh.n_kv;
    if constexpr (C::kDirect) {
        const cuuint64_t dim[3] = {HD, nkv, cells};
        const cuuint32_t box[3] = {64, 1, kKeys};
        const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) kv.cs}, vs[2] = {HD * 2, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
        const cuuint64_t rb = C::kRowB;   // a head's bytes of a row
        const cuuint64_t dim[3] = {rb, nkv, cells};
        const cuuint32_t box[3] = {(cuuint32_t) rb, 1, kKeys};
        const cuuint64_t ks[2] = {rb, (cuuint64_t) kv.cs}, vs[2] = {rb, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
            const cuuint64_t sdim[2] = {16, cells}, kss[1] = {(cuuint64_t) kv.cs}, vss[1] = {(cuuint64_t) kv.vcs};
            const cuuint32_t sbox[2] = {16, kKeys};
            const int64_t at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes
            const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
            a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
            a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
    }
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, a, rows);
}

template <int KF, int kKeys, int kStages>
bool try_launch_staged(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return false;
    const int n_kv = a.sh.n_kv;
    const size_t half_bytes = (size_t) cells * n_kv * HD * sizeof(__half);
    // Reuse caller-budgeted projection output planes, both dead during attention on this stream.
    if (!p.stage_k || !p.stage_v || half_bytes > p.stage_bytes) return false;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
    const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
    const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;
    const int64_t total_g8 = cells * n_kv * (HD / 8);
    const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
    bk::launch_pdl(stage_kv_to_fp16_kernel<KF>, sgrid, dim3(256), 0, st, a.kv, k_cs, v_cs, k_out, v_out, (int) cells, n_kv);
    a.kv.k = k_out;
    a.kv.v = v_out;
    a.kv.far_k = nullptr;
    a.kv.far_v = nullptr;
    a.kv.kv_near = 0;
    a.kv.far_cs = 0;
    // Preserve physical ring capacity so wrapped sliding windows and partial reads both match inline.
    a.kv.cs = a.kv.vcs = (int64_t) n_kv * HD * sizeof(__half);
    launch<(int) KvType::F16, kKeys, kStages>(a, rows, G, st);
    return true;
}
#else
#include "attn_prompt_sm89.cuh"
#endif  // BASALT_CUDA_CC >= 90

template <int KF, bool PAGED, bool KEEP_I8 = false>
__device__ __forceinline__ void stage_kv_to_fp16_cell_body(SegKv kv, int64_t k_cs, int64_t v_cs,
                                                           __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                           int64_t cell, int64_t local_cell, int strip_cells, int n_kv,
                                                           int h, int g8, int by,
                                                           const uint32_t* __restrict__ picked_fp = nullptr) {
    const uint8_t* src = nullptr;
    if constexpr (PAGED) {
        const uint32_t entry = kv.page_table[cell >> kKvPageShift];
        if (picked_fp != nullptr) {
            if (entry == kPageInvalid) return;
            if (entry & kPageInFar) {
                const uint32_t fp = entry & 0x7fffffffu;
                if (fp >= (uint32_t) (kMaxFarBitWords * 32) || ((picked_fp[fp >> 5] >> (fp & 31)) & 1u) == 0u) return;
            }
        }
        if (entry == kPageInvalid) return;
        const int64_t phys = ((int64_t) (entry & 0x7fffffffu) << kKvPageShift) | (cell & kKvPageMask);
        src = (entry & kPageInFar)
            ? far_cell_ptr(kv, by != 0, phys)
            : static_cast<const uint8_t*>(by ? kv.v : kv.k) + phys * (by ? v_cs : k_cs);
    } else {
        const bool in_far = kv.kv_near > 0 && cell >= kv.kv_near;
        src = in_far
            ? static_cast<const uint8_t*>(by ? kv.far_v : kv.far_k) + (cell - kv.kv_near) * kv.far_cs
            : static_cast<const uint8_t*>(by ? kv.v : kv.k) + cell * (by ? v_cs : k_cs);
    }
    if constexpr (KEEP_I8 && KF == (int) KvType::I8) {
        if (by == 0) {   // keep an int8 key as stored: codes [cell][n_kv][HD], scales [n_kv][cell] 4 bytes
            uint8_t* const kraw = reinterpret_cast<uint8_t*>(k_out);
            uint8_t* const dstc = kraw + ((int64_t) local_cell * n_kv + h) * HD + 8 * g8;
            *reinterpret_cast<uint2*>(dstc) = *reinterpret_cast<const uint2*>(src + (int64_t) h * HD + 8 * g8);
            if (g8 == 0) {
                uint8_t* const dsts = kraw + (size_t) strip_cells * n_kv * HD + ((size_t) h * strip_cells + (size_t) local_cell) * 4;
                *reinterpret_cast<uint32_t*>(dsts) = *reinterpret_cast<const uint32_t*>(src + (int64_t) n_kv * HD + h * 4);
            }
            return;
        }
    }
    __half* dst = (by ? v_out : k_out) + ((int64_t) local_cell * n_kv + h) * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::F16) {
        out = *reinterpret_cast<const uint4*>(src + (int64_t) h * HD * 2 + 16 * g8);
    } else if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

template <int KF, bool PAGED, bool KEEP_I8 = false>
__device__ __forceinline__ void stage_kv_to_fp16_strip_body(SegKv kv, int64_t k_cs, int64_t v_cs,
                                                            __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                            int64_t cell_start, int strip_cells, int n_kv,
                                                            int bx, int by, int tx,
                                                            const uint32_t* __restrict__ picked_fp = nullptr) {
    const int64_t idx = (int64_t) bx * 256 + tx;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) strip_cells * n_kv) return;
    const int64_t local_cell = ch / n_kv;
    const int64_t cell = cell_start + local_cell;
    const int h = (int) (ch - local_cell * n_kv);
    stage_kv_to_fp16_cell_body<KF, PAGED, KEEP_I8>(kv, k_cs, v_cs, k_out, v_out, cell, local_cell, strip_cells, n_kv,
                                                   h, g8, by, picked_fp);
}

// Compact KVMem stage: copies a batch of active 32-key tiles into consecutive cells of the staging buffer
// (local cell 0..batch_tiles*32-1), so attention never sees holes and one batch can cover several logical strips.
template <int KF, bool KEEP_I8 = false>
__global__ void __launch_bounds__(256) stage_kv_to_fp16_active_kernel(
    SegKv kv, int64_t k_cs, int64_t v_cs, __half* __restrict__ k_out, __half* __restrict__ v_out,
    int stage_cells, int n_kv, int active_start, const int32_t* __restrict__ active_tiles,
    const int32_t* __restrict__ active_count) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int n_total = min(*active_count, kMaxActiveTiles);
    const int batch_cap = stage_cells / kPromptTileKeys;
    const int n_tiles = min(max(0, n_total - active_start), batch_cap);
    if (n_tiles <= 0) return;
    const int64_t per_by = (int64_t) n_tiles * kPromptTileKeys * n_kv * 16;
    const int by = (int) blockIdx.y;
    for (int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x; idx < per_by;
         idx += (int64_t) gridDim.x * 256) {
        const int g8 = (int) (idx & 15);
        const int64_t ch = idx >> 4;
        const int h = (int) (ch % n_kv);
        const int64_t acell = ch / n_kv;
        const int ti = (int) (acell / kPromptTileKeys);
        if (ti >= n_tiles) continue;
        const int rr = (int) (acell % kPromptTileKeys);
        const int tile = active_tiles[active_start + ti];
        const int64_t cell = (int64_t) tile * kPromptTileKeys + rr;
        if (cell >= kv.cap) continue;
        stage_kv_to_fp16_cell_body<KF, true, KEEP_I8>(kv, k_cs, v_cs, k_out, v_out, cell, acell, stage_cells, n_kv,
                                                      h, g8, by, nullptr);
    }
}

// Build the sorted active-tile list for one KVMem layer/chunk: pages with valid entries that are near or selected far,
// expanded to 32-key tiles. One block with warp prefix scans keeps tile ids ascending (same softmax order as the old
// full-range scan); the result is shared by every staging batch of the layer.
__global__ void __launch_bounds__(256) kvmem_build_active_kernel(
    const uint32_t* __restrict__ page_table, int64_t valid_cells,
    const uint32_t* __restrict__ picked_fp, int32_t* __restrict__ out, int32_t* __restrict__ count) {
    __shared__ int32_t warp_totals[8];
    __shared__ int32_t base_off;
    const int tid = (int) threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int64_t npages64 = (valid_cells + (int64_t) kKvPageMask) >> kKvPageShift;
    const int n_pages = (int) (npages64 > (int64_t) (1 << 20) ? (int64_t) (1 << 20) : npages64);
    constexpr int kTilesPerPage = (kKvPageCells + kPromptTileKeys - 1) / kPromptTileKeys;
    static_assert(kTilesPerPage <= 4, "active-tile page expansion too large");
    if (tid == 0) *count = 0;
    for (int base = 0; base < n_pages; base += 256) {
        __syncthreads();
        if (tid == 0) base_off = *count;
        const int p = base + tid;
        int w = 0, tile0 = 0;
        if (p < n_pages) {
            const int64_t cell0 = (int64_t) p << kKvPageShift;
            if (cell0 < valid_cells) {
                const uint32_t entry = page_table[p];
                bool ok = entry != kPageInvalid;
                if (ok && (entry & kPageInFar)) {
                    const uint32_t fp = entry & 0x7fffffffu;
                    ok = fp < (uint32_t) (kMaxFarBitWords * 32) &&
                         ((picked_fp[fp >> 5] >> (fp & 31)) & 1u) != 0u;
                }
                if (ok) {
                    tile0 = p * kTilesPerPage;
                    for (int tt = 0; tt < kTilesPerPage; ++tt)
                        if (((int64_t) p * kKvPageCells + tt * kPromptTileKeys) < valid_cells) ++w;
                }
            }
        }
        int scan = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += n;
        }
        if (lane == 31) warp_totals[wid] = scan;
        __syncthreads();
        if (wid == 0) {
            int wt = lane < 8 ? warp_totals[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int n = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) wt += n;
            }
            if (lane < 8) warp_totals[lane] = wt;
        }
        __syncthreads();
        const int b0 = base_off;
        const int at = b0 + (wid ? warp_totals[wid - 1] : 0) + scan - w;
        const int total = min(b0 + warp_totals[7], kMaxActiveTiles);
        if (tid == 0) *count = total;
        if (w > 0 && at < kMaxActiveTiles) {
            int pos = at;
            for (int tt = 0; tt < w && pos < kMaxActiveTiles; ++tt) out[pos++] = tile0 + tt;
        }
    }
}

template <int KF, bool PAGED, bool KEEP_I8 = false>
__global__ void __launch_bounds__(256) stage_kv_to_fp16_strip_kernel(SegKv kv, int64_t k_cs, int64_t v_cs,
                                                                     __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                                     int64_t cell_start, int strip_cells, int n_kv,
                                                                     const uint32_t* __restrict__ picked_fp) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_kv_to_fp16_strip_body<KF, PAGED, KEEP_I8>(kv, k_cs, v_cs, k_out, v_out, cell_start, strip_cells, n_kv,
                                           (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x, picked_fp);
}

#if BASALT_CUDA_CC >= 90
template <int kKeys, int kStages>
__global__ void __launch_bounds__(Cfg<(int) KvType::F16, kKeys, kStages, 0>::kThreads, 1)
    attn_prompt_strip_kernel(const __grid_constant__ PromptStripArgs sa, int rows) {
    using C = Cfg<(int) KvType::F16, kKeys, kStages, 0>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    const PromptArgs& a = sa.base;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);
    uint64_t* empty = full + kStages;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x, n_kv = sh.n_kv;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small;
        const int rem = b - a.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int strip_lo = max(kmin, (int) sa.strip_k0);
    const int strip_hi = min(kmax, (int) (sa.strip_k0 + sa.strip_cells - 1));
    const bool has_keys = strip_lo <= strip_hi;
    if (!has_keys && !sa.last_strip) return;
    const int t0 = has_keys ? strip_lo / kKeys : 0;
    const int t1 = has_keys ? strip_hi / kKeys : -1;
    if (has_keys) {
        if (tid == 0) {
            for (int s = 0; s < kStages; ++s) bar_init(full + s, 1), bar_init(empty + s, active);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        __syncthreads();
    }
    if (wp == kConsumers) {
        if (!has_keys || lane != 0) return;
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages;
            const int c0 = (t0 + i) * kKeys - (int) sa.strip_k0;
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            uint8_t* st = sm + s * C::kStage;
            bar_expect(full + s, C::kStage);
            tma3(st, &a.kmap, 0, h, c0, full + s);
            tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
            tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
            tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
        }
        return;
    }
    if (wp >= active) return;
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    float o[NT][4];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (sa.first_strip) {
#pragma unroll
        for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    } else {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            if (!rok[e]) {
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) o[dt][2 * e] = o[dt][2 * e + 1] = 0.f;
                continue;
            }
            const float* prev_o = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const float2 pv = *reinterpret_cast<const float2*>(prev_o + dt * 8);
                o[dt][2 * e] = pv.x;
                o[dt][2 * e + 1] = pv.y;
            }
            const float2 ml = *reinterpret_cast<const float2*>(sa.ml_acc + ((size_t) rrow[e] * sh.n_head + rhead[e]) * 2);
            m[e] = ml.x;
            l[e] = t == 0 ? ml.y : 0.f;
        }
    }
    if (has_keys) {
        unsigned qf[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
        const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
        const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3,
                          Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                    mma(s[2 * kb], qf[ks], b0, b1);
                    mma(s[2 * kb + 1], qf[ks], b2, b3);
                }
        };
        const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
            float p[2][NK][2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v[NK][2], mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) v[nt][c] = s[nt][2 * e + c] * kLog2e;
                if (tile * kKeys + kKeys - 1 > (int) a.pos0 + first || (W > 0 && tile * kKeys < kmax - W + 1)) {
#pragma unroll
                    for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int key = tile * kKeys + nt * 8 + 2 * t + c;
                            if (key < rlo[e] || key > rhi[e]) v[nt][c] = -INFINITY;
                        }
                }
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
                mx = qmax(mx);
                const float mn = fmaxf(m[e], mx);
                const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
                float sum = 0.f;
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
                l[e] = l[e] * corr + sum;
                m[e] = mn;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                        h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
                for (int dt = 0; dt < NT; dt += 2) {
                    unsigned b0, b1, b2, b3;
                    ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                    mma(o[dt], pa, b0, b1);
                    mma(o[dt + 1], pa, b2, b3);
                }
            }
        };
        float sc[NK][4] = {};
        bar_wait(full, 0);
        qk(keys_of(0), sc);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, tile = t0 + i;
            float sn[NK][4] = {};
            if (tile < t1) {
                const int s1 = (i + 1) % kStages;
                bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
                qk(keys_of(s1), sn);
            }
            soft_pv(tile, sc, keys_of(s) + kKeys * HD);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncwarp();
            if (lane == 0) bar_arrive(empty + s);
#pragma unroll
            for (int x = 0; x < NK; ++x)
#pragma unroll
                for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        if (!sa.last_strip) {
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
            }
            if (t == 0) {
                *reinterpret_cast<float2*>(sa.ml_acc + ((size_t) rrow[e] * sh.n_head + rhead[e]) * 2) = make_float2(m[e], L);
            }
        } else {
            const float inv = 1.f / L;
            const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
                *reinterpret_cast<float2*>(out + dt * 8) =
                    make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                                o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
            }
        }
    }
}

#endif  // BASALT_CUDA_CC >= 90

template <int KF, bool KEEP_I8 = false>
__global__ void __launch_bounds__(256)
    stage_kv_to_fp16_dma_kernel(SegKv kv, int64_t k_cs, int64_t v_cs,
                                const uint8_t* __restrict__ dma_k, const uint8_t* __restrict__ dma_v, int64_t far_cs,
                                __half* __restrict__ k_out, __half* __restrict__ v_out,
                                int64_t out_cell_off, int64_t batch_cell_start, int batch_cells, int n_kv,
                                DmaSlotMap smap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int64_t idx = (int64_t) blockIdx.x * 256 + threadIdx.x;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) batch_cells * n_kv) return;
    const int64_t local_cell = ch / n_kv;
    const int h = (int) (ch - local_cell * n_kv);
    const int64_t cell = batch_cell_start + local_cell;
    const int local_page = (int) (local_cell >> kKvPageShift);
    const int16_t fslot = smap.slot[local_page];
    if (fslot == -2) return;   // KVMem recall: this far page was not selected for this chunk
    const int by = (int) blockIdx.y;
    const uint8_t* src = nullptr;
    if (fslot >= 0) {
        const int64_t dma_cell = ((int64_t) fslot << kKvPageShift) | (cell & kKvPageMask);
        src = (by ? dma_v : dma_k) + dma_cell * far_cs;
    } else {
        const uint32_t entry = kv.page_table[cell >> kKvPageShift];
        const int64_t phys = ((int64_t) (entry & 0x7fffffffu) << kKvPageShift) | (cell & kKvPageMask);
        src = static_cast<const uint8_t*>(by ? kv.v : kv.k) + phys * (by ? v_cs : k_cs);
    }
    if constexpr (KEEP_I8 && KF == (int) KvType::I8) {
        if (by == 0) {   // keep an int8 key as stored (the DMA / near cells are full I8 cells)
            const int dest_local = (int) (out_cell_off + local_cell);
            uint8_t* const kraw = reinterpret_cast<uint8_t*>(k_out);
            uint8_t* const dstc = kraw + ((int64_t) dest_local * n_kv + h) * HD + 8 * g8;
            *reinterpret_cast<uint2*>(dstc) = *reinterpret_cast<const uint2*>(src + (int64_t) h * HD + 8 * g8);
            if (g8 == 0) {
                uint8_t* const dsts = kraw + (size_t) batch_cells * n_kv * HD + ((size_t) h * batch_cells + (size_t) dest_local) * 4;
                *reinterpret_cast<uint32_t*>(dsts) = *reinterpret_cast<const uint32_t*>(src + (int64_t) n_kv * HD + h * 4);
            }
            return;
        }
    }
    __half* dst = (by ? v_out : k_out) + ((out_cell_off + local_cell) * n_kv + h) * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::F16) {
        out = *reinterpret_cast<const uint4*>(src + (int64_t) h * HD * 2 + 16 * g8);
    } else if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

#if BASALT_CUDA_CC >= 90
template <int KF, int kKeys, int kStages>
void launch_paged_strips(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return;
    const int n_kv = a.sh.n_kv;
    const size_t cell_f16_bytes = (size_t) n_kv * HD * sizeof(__half);
    const int64_t max_stage_cells = (int64_t) (p.stage_bytes / cell_f16_bytes);
    const int64_t strip_cap = std::min<int64_t>(kPromptStripCells, (max_stage_cells / 1536) * 1536);
    if (!p.stage_k || !p.stage_v || strip_cap < kKeys)
        throw std::runtime_error("museglimmer: paged prompt attention requires KV staging buffer");
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
    const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
    const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;

    if (cells <= strip_cap) {
        const int64_t total_g8 = cells * n_kv * (HD / 8);
        const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<KF, true>, sgrid, dim3(256), 0, st, a.kv, k_cs, v_cs, k_out, v_out,
                       (int64_t) 0, (int) cells, n_kv, nullptr);
        a.kv.k = k_out;
        a.kv.v = v_out;
        a.kv.far_k = nullptr;
        a.kv.far_v = nullptr;
        a.kv.far_k_chunks = nullptr;
        a.kv.far_v_chunks = nullptr;
        a.kv.kv_near = 0;
        a.kv.far_cs = 0;
        a.kv.page_table = nullptr;
        a.kv.cs = a.kv.vcs = (int64_t) cell_f16_bytes;
        launch<(int) KvType::F16, kKeys, kStages>(a, rows, G, st);
        return;
    }
    if (!p.ml_acc) throw std::runtime_error("museglimmer: multi-strip prompt attention requires ml_acc buffer");
    using C = Cfg<(int) KvType::F16, kKeys, kStages, 0>;
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_strip_kernel<kKeys, kStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    const cuuint64_t nkv = (cuuint64_t) n_kv;
    const cuuint32_t box[3] = {64, 1, kKeys};
    const cuuint64_t stride[2] = {HD * 2, (cuuint64_t) cell_f16_bytes};
    for (int64_t k0 = 0; k0 < cells; k0 += strip_cap) {
        const int strip_len = (int) std::min<int64_t>(strip_cap, cells - k0);
        const int64_t total_g8 = (int64_t) strip_len * n_kv * (HD / 8);
        const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<KF, true>, sgrid, dim3(256), 0, st, a.kv, k_cs, v_cs, k_out, v_out,
                       k0, strip_len, n_kv, nullptr);
        PromptStripArgs sa{};
        sa.base = a;
        const cuuint64_t dim[3] = {HD, nkv, (cuuint64_t) strip_len};
        sa.base.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, k_out, dim, stride, box, CU_TENSOR_MAP_SWIZZLE_128B);
        sa.base.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, v_out, dim, stride, box, CU_TENSOR_MAP_SWIZZLE_128B);
        sa.strip_k0 = k0;
        sa.strip_cells = strip_len;
        sa.ml_acc = p.ml_acc;
        sa.first_strip = (k0 == 0) ? 1 : 0;
        sa.last_strip = (k0 + strip_len >= cells) ? 1 : 0;
        bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, sa, rows);
    }
}

template <int KF, int kKeys, int kStages>
void launch_one_strip(const AttnPrompt& p, PromptArgs a, int rows, int G, int64_t strip_k0, int strip_cells,
                      bool single_strip, bool first_strip, bool last_strip, bool stage_from_kv, cudaStream_t st,
                      const uint32_t* /*page_allow*/ = nullptr, const uint32_t* /*picked_fp*/ = nullptr,
                      const int32_t* /*active_tiles*/ = nullptr, const int32_t* /*active_count*/ = nullptr,
                      int /*active_start*/ = 0) {
    const int n_kv = a.sh.n_kv;
    const size_t cell_f16_bytes = (size_t) n_kv * HD * sizeof(__half);
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    if (stage_from_kv) {
        const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
        const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
        const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;
        const int64_t total_g8 = (int64_t) strip_cells * n_kv * (HD / 8);
        const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<KF, true>, sgrid, dim3(256), 0, st, a.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, nullptr);
    }
    if (single_strip) {
        a.kv.k = k_out;
        a.kv.v = v_out;
        a.kv.far_k = nullptr;
        a.kv.far_v = nullptr;
        a.kv.far_k_chunks = nullptr;
        a.kv.far_v_chunks = nullptr;
        a.kv.kv_near = 0;
        a.kv.far_cs = 0;
        a.kv.page_table = nullptr;
        a.kv.cs = a.kv.vcs = (int64_t) cell_f16_bytes;
        launch<(int) KvType::F16, kKeys, kStages>(a, rows, G, st);
        return;
    }
    if (!p.ml_acc) throw std::runtime_error("museglimmer: multi-strip prompt attention requires ml_acc buffer");
    using C = Cfg<(int) KvType::F16, kKeys, kStages, 0>;
    const dim3 grid((unsigned) shape(a, rows, G));
    const auto kernel = attn_prompt_strip_kernel<kKeys, kStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    const cuuint64_t nkv = (cuuint64_t) n_kv;
    const cuuint32_t box[3] = {64, 1, kKeys};
    const cuuint64_t stride[2] = {HD * 2, (cuuint64_t) cell_f16_bytes};
    const cuuint64_t dim[3] = {HD, nkv, (cuuint64_t) strip_cells};
    PromptStripArgs sa{};
    sa.base = a;
    sa.base.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, k_out, dim, stride, box, CU_TENSOR_MAP_SWIZZLE_128B);
    sa.base.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, v_out, dim, stride, box, CU_TENSOR_MAP_SWIZZLE_128B);
    sa.strip_k0 = strip_k0;
    sa.strip_cells = strip_cells;
    sa.ml_acc = p.ml_acc;
    sa.first_strip = first_strip ? 1 : 0;
    sa.last_strip = last_strip ? 1 : 0;
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, sa, rows);
}
#else   // below sm_90: the strip is staged into the caller's fp16 planes and read with block-wide loads

template <int KF, int kKeys, int kStages>
void launch_one_strip(const AttnPrompt& p, PromptArgs a, int rows, int G, int64_t strip_k0, int strip_cells,
                      bool single_strip, bool first_strip, bool last_strip, bool stage_from_kv, cudaStream_t st,
                      const uint32_t* page_allow = nullptr, const uint32_t* picked_fp = nullptr,
                      const int32_t* active_tiles = nullptr, const int32_t* active_count = nullptr,
                      int active_start = 0) {
    const int n_kv = a.sh.n_kv;
    constexpr bool kInt = KF == (int) KvType::I8;
    const size_t cell_f16_bytes = (size_t) n_kv * HD * sizeof(__half);
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    if (!k_out || !v_out)
        throw std::runtime_error("museglimmer: paged prompt attention requires KV staging buffer");
    if (stage_from_kv) {
        const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
        const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
        const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;
        const int64_t total_g8 = (int64_t) strip_cells * n_kv * (HD / 8);
        const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<KF, true, kInt>, sgrid, dim3(256), 0, st, a.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, picked_fp);
    }
    PromptArgs b = a;
    b.kv.k = k_out;
    b.kv.v = v_out;
    b.kv.far_k = nullptr;
    b.kv.far_v = nullptr;
    b.kv.far_k_chunks = nullptr;
    b.kv.far_v_chunks = nullptr;
    b.kv.kv_near = 0;
    b.kv.far_cs = 0;
    b.kv.page_table = picked_fp != nullptr ? a.kv.page_table : nullptr;
    b.kv.cs = kInt ? (int64_t) n_kv * HD : (int64_t) cell_f16_bytes;
    b.kv.vcs = (int64_t) cell_f16_bytes;
    if (single_strip && !kInt) {
        // Basalt-4090 sm_89 streaming tiles first; the staged strip [strip_cells][n_kv][HD] sits at its own cell index (k0 == 0)
        if (!launch_ada_stream<(int) KvType::F16>(b, rows, G, nullptr, nullptr, 0, st))
            launch_ada<(int) KvType::F16, kKeys>(b, rows, G, st);
        return;
    }
    if (!single_strip && !p.ml_acc) throw std::runtime_error("museglimmer: multi-strip prompt attention requires ml_acc buffer");
    const bool old_strip = !kInt && (getenv("BASALT_ATTN_STRIP_OLD") != nullptr || (16 * kAdaWarps) % G != 0);
    if (old_strip) {
        using C = CfgAda<(int) KvType::F16, kKeys>;
        const dim3 grid((unsigned) shape(b, rows, G));
        const auto kernel = attn_prompt_strip_kernel_ada<kKeys>;
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
        PromptStripArgs sa{};
        sa.base = b;
        sa.strip_k0 = strip_k0;
        sa.strip_cells = strip_cells;
        sa.ml_acc = p.ml_acc;
        sa.first_strip = first_strip ? 1 : 0;
        sa.last_strip = last_strip ? 1 : 0;
        kernel<<<grid, C::kThreads, C::smem(), st>>>(sa, rows);
        return;
    }
    // Basalt-4090 sm_89 streaming path: 12 compute warps and a 4-stage cp.async pipeline; for I8 the keys stay int8 and
    // their scores use mma m16n8k32 s8 (qk_int8.cuh), values stay fp16.
    const dim3 grid((unsigned) shape(b, rows, G, kAdaWarps));
    constexpr int smem = kAdaStages * AdaStage<kInt>::kBytes;
    const auto kernel = attn_prompt_strip_stream_kernel<kInt>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    PromptStripArgs sa{};
    sa.base = b;
    sa.strip_k0 = strip_k0;
    sa.strip_cells = strip_cells;
    sa.ml_acc = p.ml_acc;
    sa.first_strip = first_strip ? 1 : 0;
    sa.last_strip = last_strip ? 1 : 0;
    sa.active_tiles = active_tiles;
    sa.active_count = active_count;
    sa.active_start = active_start;
    if (active_tiles != nullptr) {
        sa.use_page_allow = 1;
        sa.picked_fp = picked_fp;
    } else if (page_allow != nullptr && picked_fp == nullptr) {
        sa.use_page_allow = 1;
        for (int i = 0; i < 32; ++i) sa.page_allow[i] = page_allow[i];
    } else if (picked_fp != nullptr) {
        sa.use_page_allow = 1;
        sa.picked_fp = picked_fp;
    }
    if constexpr (kInt) {
        sa.stage_k = reinterpret_cast<const uint8_t*>(k_out);
        sa.stage_v = v_out;
        sa.stage_s = reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(k_out) + (size_t) strip_cells * n_kv * HD);
        sa.stage_v_cell_bytes = (int64_t) cell_f16_bytes;
    }
    kernel<<<grid, kAdaWarps * 32, smem, st>>>(sa, rows);
}

template <int KF, int kKeys, int kStages>
void launch_paged_strips(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return;
    const int n_kv = a.sh.n_kv;
    const size_t cell_f16_bytes = (size_t) n_kv * HD * sizeof(__half);
    const int64_t max_stage_cells = (int64_t) (p.stage_bytes / cell_f16_bytes);
    const int64_t strip_cap = std::min<int64_t>(kPromptStripCells, (max_stage_cells / 1536) * 1536);
    if (!p.stage_k || !p.stage_v || strip_cap < kKeys)
        throw std::runtime_error("museglimmer: paged prompt attention requires KV staging buffer");
    if (cells <= strip_cap) {
        launch_one_strip<KF, kKeys, kStages>(p, a, rows, G, 0, (int) cells, true, true, true, true, st);
        return;
    }
    if (!p.ml_acc) throw std::runtime_error("museglimmer: multi-strip prompt attention requires ml_acc buffer");
    for (int64_t k0 = 0; k0 < cells; k0 += strip_cap) {
        const int strip_len = (int) std::min<int64_t>(strip_cap, cells - k0);
        launch_one_strip<KF, kKeys, kStages>(p, a, rows, G, k0, strip_len, false, k0 == 0, k0 + strip_len >= cells, true, st);
    }
}
#endif  // BASALT_CUDA_CC >= 90

}  // namespace

void attn_prompt_stage_dma(const AttnPrompt& p, const uint8_t* dma_k, const uint8_t* dma_v,
                           int64_t strip_k0, int strip_cells, const DmaSlotMap& smap, void* stream) {
    if (strip_cells <= 0) return;
    const int n_kv = p.sh.n_kv;
    const int64_t cb = kv_cell_bytes(p.kv_type, n_kv, HD);
    const int64_t k_cs = p.kv.cs ? p.kv.cs : cb;
    const int64_t v_cs = p.kv.vcs ? p.kv.vcs : cb;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t total_g8 = (int64_t) strip_cells * n_kv * (HD / 8);
    const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.kv_type == KvType::F16)
        bk::launch_pdl(stage_kv_to_fp16_dma_kernel<F16>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, dma_k, dma_v,
                       p.kv.far_cs, k_out, v_out, (int64_t) 0, strip_k0, strip_cells, n_kv, smap);
    else if (p.kv_type == KvType::I8)
#if BASALT_CUDA_CC < 90
        bk::launch_pdl(stage_kv_to_fp16_dma_kernel<I8, true>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, dma_k, dma_v,
                       p.kv.far_cs, k_out, v_out, (int64_t) 0, strip_k0, strip_cells, n_kv, smap);
#else
        bk::launch_pdl(stage_kv_to_fp16_dma_kernel<I8, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, dma_k, dma_v,
                       p.kv.far_cs, k_out, v_out, (int64_t) 0, strip_k0, strip_cells, n_kv, smap);
#endif
    else if (p.kv_type == KvType::N4)
        bk::launch_pdl(stage_kv_to_fp16_dma_kernel<N4>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, dma_k, dma_v,
                       p.kv.far_cs, k_out, v_out, (int64_t) 0, strip_k0, strip_cells, n_kv, smap);
    else
        bk::launch_pdl(stage_kv_to_fp16_dma_kernel<F8>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, dma_k, dma_v,
                       p.kv.far_cs, k_out, v_out, (int64_t) 0, strip_k0, strip_cells, n_kv, smap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_stage_dma: ") + cudaGetErrorString(e));
}

void attn_prompt_stage_kvmem(const AttnPrompt& p, int64_t strip_k0, int strip_cells,
                             const uint32_t* picked_fp, void* stream) {
    if (strip_cells <= 0) return;
    const int n_kv = p.sh.n_kv;
    const int64_t cb = kv_cell_bytes(p.kv_type, n_kv, HD);
    const int64_t k_cs = p.kv.cs ? p.kv.cs : cb;
    const int64_t v_cs = p.kv.vcs ? p.kv.vcs : cb;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t total_g8 = (int64_t) strip_cells * n_kv * (HD / 8);
    const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
#if BASALT_CUDA_CC < 90
    constexpr bool kKeepI8 = true;
#else
    constexpr bool kKeepI8 = false;
#endif
    if (p.kv_type == KvType::F16)
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<F16, true, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, picked_fp);
    else if (p.kv_type == KvType::I8)
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<I8, true, kKeepI8>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, picked_fp);
    else if (p.kv_type == KvType::N4)
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<N4, true, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, picked_fp);
    else
        bk::launch_pdl(stage_kv_to_fp16_strip_kernel<F8, true, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       strip_k0, strip_cells, n_kv, picked_fp);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_stage_kvmem: ") + cudaGetErrorString(e));
}

void attn_prompt_build_active_kvmem(const AttnPrompt& p, int64_t valid_cells,
                                    const uint32_t* picked_fp, int32_t* active_tiles, int32_t* active_count, void* stream) {
    if (!p.kv.page_table || !picked_fp || !active_tiles || !active_count || valid_cells <= 0) return;
    kvmem_build_active_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(p.kv.page_table, valid_cells, picked_fp,
                                                                  active_tiles, active_count);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_build_active_kvmem: ") + cudaGetErrorString(e));
}

void attn_prompt_stage_kvmem_active(const AttnPrompt& p, int stage_cells, int active_start,
                                    const int32_t* active_tiles, const int32_t* active_count, void* stream) {
    if (stage_cells <= 0) return;
    const int n_kv = p.sh.n_kv;
    const int64_t cb = kv_cell_bytes(p.kv_type, n_kv, HD);
    const int64_t k_cs = p.kv.cs ? p.kv.cs : cb;
    const int64_t v_cs = p.kv.vcs ? p.kv.vcs : cb;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
#if BASALT_CUDA_CC < 90
    constexpr bool kKeepI8 = true;
#else
    constexpr bool kKeepI8 = false;
#endif
    const dim3 sgrid(512, 2);
    if (p.kv_type == KvType::F16)
        bk::launch_pdl(stage_kv_to_fp16_active_kernel<F16, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       stage_cells, n_kv, active_start, active_tiles, active_count);
    else if (p.kv_type == KvType::I8)
        bk::launch_pdl(stage_kv_to_fp16_active_kernel<I8, kKeepI8>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       stage_cells, n_kv, active_start, active_tiles, active_count);
    else if (p.kv_type == KvType::N4)
        bk::launch_pdl(stage_kv_to_fp16_active_kernel<N4, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       stage_cells, n_kv, active_start, active_tiles, active_count);
    else
        bk::launch_pdl(stage_kv_to_fp16_active_kernel<F8, false>, sgrid, dim3(256), 0, st, p.kv, k_cs, v_cs, k_out, v_out,
                       stage_cells, n_kv, active_start, active_tiles, active_count);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_stage_kvmem_active: ") + cudaGetErrorString(e));
}

void attn_prompt_run_strip(const AttnPrompt& p, int rows, int64_t strip_k0, int strip_cells,
                           bool single_strip, bool first_strip, bool last_strip, bool stage_from_kv, void* stream,
                           const uint32_t* page_allow, const uint32_t* picked_fp,
                           const int32_t* active_tiles, const int32_t* active_count, int active_start) {
    if (rows <= 0 || strip_cells <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, {}, {}, {}, {}, 0, 0, 0};
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.kv_type == KvType::F16)
        launch_one_strip<F16, 48, 3>(p, a, rows, G, strip_k0, strip_cells, single_strip, first_strip, last_strip, stage_from_kv, st, page_allow, picked_fp, active_tiles, active_count, active_start);
    else if (p.kv_type == KvType::I8)
        launch_one_strip<I8, 32, 5>(p, a, rows, G, strip_k0, strip_cells, single_strip, first_strip, last_strip, stage_from_kv, st, page_allow, picked_fp, active_tiles, active_count, active_start);
    else if (p.kv_type == KvType::N4)
        launch_one_strip<N4, 32, 5>(p, a, rows, G, strip_k0, strip_cells, single_strip, first_strip, last_strip, stage_from_kv, st, page_allow, picked_fp, active_tiles, active_count, active_start);
    else
        launch_one_strip<F8, 48, 3>(p, a, rows, G, strip_k0, strip_cells, single_strip, first_strip, last_strip, stage_from_kv, st, page_allow, picked_fp, active_tiles, active_count, active_start);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_run_strip: ") + cudaGetErrorString(e));
}

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    // a block's 16 * kConsumers rows are whole positions' heads
    // an int8 cell's scales of every head in the 16 bytes a row stages
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, {}, {}, {}, {}, 0, 0, 0};
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.kv.page_table != nullptr) {
        if (p.kv_type == KvType::F16) launch_paged_strips<F16, 48, 3>(p, a, rows, G, st);
        else if (p.kv_type == KvType::I8) launch_paged_strips<I8, 32, 5>(p, a, rows, G, st);
        else if (p.kv_type == KvType::N4) launch_paged_strips<N4, 32, 5>(p, a, rows, G, st);
        else launch_paged_strips<F8, 48, 3>(p, a, rows, G, st);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
        return;
    }
    const bool needs_stream = p.kv.kv_near > 0 && (p.pos0 + rows > p.kv.kv_near);
    auto fail_stream = [&]() {
        throw std::runtime_error("museglimmer: streamed prompt attention requires KV staging buffer (stage_bytes insufficient)");
    };
#if BASALT_CUDA_CC >= 90
    if (p.kv_type == KvType::F16) {
        if (p.kv.kv_near > 0 && try_launch_staged<F16, 48, 3>(p, a, rows, G, st)) {}
        else if (needs_stream) fail_stream();
        else launch<F16, 48, 3>(a, rows, G, st);
    } else if (p.kv_type == KvType::I8) {
        if (!try_launch_staged<I8, 32, 5>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch<I8, 32, 4, 3>(a, rows, G, st);
        }
    } else if (p.kv_type == KvType::N4) {
        if (!try_launch_staged<N4, 32, 5>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch<N4, 32, 4, 3>(a, rows, G, st);
        }
    } else {
        if (!try_launch_staged<F8, 48, 3>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch<F8, 48, 3, 2>(a, rows, G, st);
        }
    }
#else   // below sm_90: the same key tiles, loaded by the whole block
    // Basalt-4090 sm_89 path: all kAdaWarps compute and cp.async streams the key/value tiles (a quantized cache is decoded
    // once per layer into the staging planes). A cache crossing kv_near into far_k/far_v cannot be read straight by the
    // stream kernel, so that case keeps the staged/inline converter; when the stream kernel declines (short stage planes,
    // ring not a multiple of its tile) the previous staged/direct path runs unchanged.
    const bool far_cross = p.kv.kv_near > 0 && p.pos0 + rows > p.kv.kv_near;
    if (p.kv_type == KvType::F16) {
        if (!far_cross && launch_ada_stream<F16>(a, rows, G, nullptr, nullptr, 0, st)) {}
        else if (p.kv.kv_near > 0 && try_launch_staged_ada<F16, 48>(p, a, rows, G, st)) {}
        else if (needs_stream) fail_stream();
        else launch_ada<F16, 48>(a, rows, G, st);
    } else if (p.kv_type == KvType::I8) {
        if (!far_cross && launch_ada_stream<I8>(a, rows, G, p.stage_k, p.stage_v, p.stage_bytes, st)) {}
        else if (!try_launch_staged_ada<I8, 32>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch_ada<I8, 32>(a, rows, G, st);
        }
    } else if (p.kv_type == KvType::N4) {
        if (!far_cross && launch_ada_stream<N4>(a, rows, G, p.stage_k, p.stage_v, p.stage_bytes, st)) {}
        else if (!try_launch_staged_ada<N4, 32>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch_ada<N4, 32>(a, rows, G, st);
        }
    } else {
        if (!far_cross && launch_ada_stream<F8>(a, rows, G, p.stage_k, p.stage_v, p.stage_bytes, st)) {}
        else if (!try_launch_staged_ada<F8, 48>(p, a, rows, G, st)) {
            if (needs_stream) fail_stream();
            launch_ada<F8, 48>(a, rows, G, st);
        }
    }
#endif
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
