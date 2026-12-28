// src/models/museglimmer/kernels/kv_pager.cu - 64-token KV page copy/swap and KVMem v2 (P0 damped AABB + P1 13-layer sticky diff + P2 tail cutoff).
#include "basalt/models/museglimmer/kernels.hpp"

#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "stq_pair_common.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

// ---- Stage 1: page copy / swap kernels --------------------------------------------------------------------------------

__global__ void __launch_bounds__(32) copy_page_near_to_far_kernel(PagerLayers pl, int32_t pp, int32_t fp) {
    const int li = blockIdx.x >> 1;
    const bool is_v = (blockIdx.x & 1) != 0;
    const int off = blockIdx.y;
    const int64_t near_cell = ((int64_t) pp << kKvPageShift) | off;
    const uint8_t* src = static_cast<const uint8_t*>(is_v ? pl.near_v[li] : pl.near_k[li]) + near_cell * pl.near_cs;
    uint8_t* dst = pl.far_ptr(li, is_v, fp, off);
    const int n16 = pl.cell_bytes >> 4;
    for (int i = threadIdx.x; i < n16; i += 32) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(32) copy_page_far_to_near_kernel(PagerLayers pl, int32_t fp, int32_t pp) {
    const int li = blockIdx.x >> 1;
    const bool is_v = (blockIdx.x & 1) != 0;
    const int off = blockIdx.y;
    const int64_t near_cell = ((int64_t) pp << kKvPageShift) | off;
    const uint8_t* src = pl.far_ptr(li, is_v, fp, off);
    uint8_t* dst = static_cast<uint8_t*>(is_v ? pl.near_v[li] : pl.near_k[li]) + near_cell * pl.near_cs;
    const int n16 = pl.cell_bytes >> 4;
    for (int i = threadIdx.x; i < n16; i += 32) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
}

__global__ void __launch_bounds__(32) swap_pages_near_far_kernel(PagerLayers pl, int32_t pp, int32_t fp) {
    const int li = blockIdx.x >> 1;
    const bool is_v = (blockIdx.x & 1) != 0;
    const int off = blockIdx.y;
    const int64_t near_cell = ((int64_t) pp << kKvPageShift) | off;
    uint8_t* np = static_cast<uint8_t*>(is_v ? pl.near_v[li] : pl.near_k[li]) + near_cell * pl.near_cs;
    uint8_t* fp_ptr = pl.far_ptr(li, is_v, fp, off);
    const int n16 = pl.cell_bytes >> 4;
    for (int i = threadIdx.x; i < n16; i += 32) {
        const uint4 nv = reinterpret_cast<const uint4*>(np)[i];
        const uint4 fv = reinterpret_cast<const uint4*>(fp_ptr)[i];
        reinterpret_cast<uint4*>(np)[i] = fv;
        reinterpret_cast<uint4*>(fp_ptr)[i] = nv;
    }
    __threadfence_system();
}

// ---- P0: idempotent sealed-page (center, radius) AABB summary ---------------------------------------------------------

template <int KF>
__device__ __forceinline__ float read_k_elem(const uint8_t* cell, int n_kv, int h, int d) {
    if constexpr (KF == (int) KvType::F16) {
        return __half2float(reinterpret_cast<const __half*>(cell)[(size_t) h * kHeadDim + d]);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint8_t raw = cell[(size_t) h * kHeadDim + d];
        const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) raw, __NV_E4M3));
        return __half2float(__low2half(h2));
    } else if constexpr (KF == (int) KvType::I8) {
        const int8_t q = static_cast<int8_t>(cell[(size_t) h * kHeadDim + d]);
        const __half* scales = reinterpret_cast<const __half*>(cell + (size_t) n_kv * kHeadDim);
        const float sc = __half2float(scales[h * (kHeadDim / kKvGroup) + d / kKvGroup]);
        return (float) q * sc;
    } else {
        constexpr int kRowB = kHeadDim / 2;
        const uint8_t packed = cell[(size_t) h * kRowB + (d >> 1)];
        const uint32_t nib = (d & 1) ? (packed >> 4) : (packed & 0xfu);
        const uint8_t sb = cell[(size_t) n_kv * kRowB + h * (kHeadDim / kKvGroup4) + (d / kKvGroup4)];
        const float sd = kv4_scale_value(sb);
        static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float mag = kE2M1[nib & 7u];
        return ((nib & 8u) ? -mag : mag) * sd;
    }
}

// Grid: (n_pages_to_seal, n_layers * n_kv), Block: 128 (one thread per head dim d)
// Layout: uint8_t(E4M3) [li][lp][h][4][128]:
//   [0]=mu0, [1]=r0 for SubBox 0 (non-overlapping [0..31]: true mean + half-width)
//   [2]=mu1, [3]=r1 for SubBox 1 (non-overlapping [32..63]: true mean + half-width)
template <int KF>
__global__ void __launch_bounds__(kHeadDim)
    seal_pages_bbox_k_kernel(PagerLayers pl, const uint32_t* page_table, int n_kv, uint8_t* bbox_k, int32_t max_pages,
                             int32_t lp_begin) {
    const int32_t lp = lp_begin + (int32_t) blockIdx.x;
    const int li = (int) blockIdx.y / n_kv;
    const int h = (int) blockIdx.y % n_kv;
    const int d = threadIdx.x;
    const uint32_t entry = page_table[lp];
    if (entry == kPageInvalid) return;
    const bool in_far = (entry & kPageInFar) != 0;
    const int32_t slot = (int32_t) (entry & 0x7fffffffu);
    const uint8_t* base = in_far ? pl.far_ptr(li, false, slot, 0)
                                 : static_cast<const uint8_t*>(pl.near_k[li]) + ((int64_t) slot << kKvPageShift) * pl.near_cs;
    const int64_t stride = in_far ? pl.far_cs : pl.near_cs;

    // SubBox 0: first half [0..31] (non-overlapping, true mean + half-width)
    float sum0 = 0.f;
    float vmin0 = 1e30f;
    float vmax0 = -1e30f;
#pragma unroll 4
    for (int off = 0; off < 32; ++off) {
        const float v = read_k_elem<KF>(base + (int64_t) off * stride, n_kv, h, d);
        sum0 += v;
        vmin0 = fminf(vmin0, v);
        vmax0 = fmaxf(vmax0, v);
    }
    const float c0 = sum0 * (1.0f / 32.0f);
    const float r0 = 0.5f * (vmax0 - vmin0);

    // SubBox 1: second half [32..63] (non-overlapping, true mean + half-width)
    float sum1 = 0.f;
    float vmin1 = 1e30f;
    float vmax1 = -1e30f;
#pragma unroll 4
    for (int off = 32; off < kKvPageCells; ++off) {
        const float v = read_k_elem<KF>(base + (int64_t) off * stride, n_kv, h, d);
        sum1 += v;
        vmin1 = fminf(vmin1, v);
        vmax1 = fmaxf(vmax1, v);
    }
    const float c1 = sum1 * (1.0f / 32.0f);
    const float r1 = 0.5f * (vmax1 - vmin1);

    const size_t base_off = (((size_t) li * (size_t) max_pages + (size_t) lp) * (size_t) n_kv + (size_t) h) * (4 * kHeadDim);
    bbox_k[base_off + d] = (uint8_t) __nv_cvt_float_to_fp8(c0, __NV_SATFINITE, __NV_E4M3);
    bbox_k[base_off + kHeadDim + d] = (uint8_t) __nv_cvt_float_to_fp8(r0, __NV_SATFINITE, __NV_E4M3);
    bbox_k[base_off + 2 * kHeadDim + d] = (uint8_t) __nv_cvt_float_to_fp8(c1, __NV_SATFINITE, __NV_E4M3);
    bbox_k[base_off + 3 * kHeadDim + d] = (uint8_t) __nv_cvt_float_to_fp8(r1, __NV_SATFINITE, __NV_E4M3);
}

// Single-page precise sticky cache invalidation across all layers
__global__ void __launch_bounds__(256)
    kvmem_invalidate_fp_kernel(int32_t* cached_fp, int total_slots, int32_t fp0, int32_t fp1) {
    for (int i = (int) blockIdx.x * 256 + threadIdx.x; i < total_slots; i += (int) gridDim.x * 256) {
        const int32_t cur = cached_fp[i];
        if (cur >= 0 && (cur == fp0 || cur == fp1)) cached_fp[i] = -1;
    }
}

// ---- P0 + P1 + P2: damped AABB route + dropoff cutoff + smem hash sticky diff -----------------------------------------

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ordered_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xffffffffu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ float4 fp8x4_to_f4(uint32_t u) {
    const __half2 lo = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u & 0xffffu), __NV_E4M3));
    const __half2 hi = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u >> 16), __NV_E4M3));
    const float2 f0 = __half22float2(lo), f1 = __half22float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float4 half4_to_f4(uint2 u) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 f4_to_half4(float4 f) {
    const __half2 h0 = __float22half2_rn(make_float2(f.x, f.y));
    const __half2 h1 = __float22half2_rn(make_float2(f.z, f.w));
    return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
}

// Pass 1: FP16 SMEM-cached Q (32 KiB) per-(row, head) peak damped-AABB score across all far pages
// Grid: 256 blocks (fixed for CUDA Graph), Block: 128 (4 warps)
__global__ void __launch_bounds__(128) kvmem_head_max_kernel(KvMemRouteArgs r, int rows) {
    const int n_far = r.hdr->n_far_sealed;
    const int sel = r.hdr->select_pages;
    if (sel <= 0 || n_far <= 0 || n_far <= sel) return;
    constexpr int kGTile = 8;
    __shared__ uint2 s_q[kRows * kGTile * (kHeadDim / 4)];   // 32 KiB FP16 Q tile
    __shared__ float s_wmax[4][kRows * kGTile];              // 2 KiB per-warp local max

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_kv = r.sh.n_kv;
    const int G = r.sh.n_head / n_kv;
    const uint8_t* bk_ptr = static_cast<const uint8_t*>(r.bbox_k_layer);
    const int total_warps = (int) gridDim.x * 4;

    for (int h = 0; h < n_kv; ++h) {
        for (int g0 = 0; g0 < G; g0 += kGTile) {
            const int g_cnt = min(kGTile, G - g0);
            const int n_rg = rows * g_cnt;
            // Load Q tile [rows][g_cnt][128] once into FP16 SMEM
            const int total_vec = n_rg * 32;
            for (int v = tid; v < total_vec; v += 128) {
                const int rg = v >> 5;
                const int l = v & 31;
                const int row = rg / g_cnt;
                const int g = rg % g_cnt;
                const float* qp = r.q + ((size_t) row * r.sh.n_head + (size_t) (h * G + g0 + g)) * kHeadDim + l * 4;
                s_q[v] = f4_to_half4(*reinterpret_cast<const float4*>(qp));
            }
            for (int i = lane; i < n_rg; i += 32) s_wmax[warp][i] = -1e30f;
            __syncthreads();

            for (int idx = (int) blockIdx.x * 4 + warp; idx < n_far; idx += total_warps) {
                const int32_t lp = r.far_valid_lp[idx];
                const uint8_t* bp = bk_ptr + ((size_t) lp * (size_t) n_kv + (size_t) h) * (4 * kHeadDim);
                const float4 c0 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp)[lane]);
                const float4 r0 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + kHeadDim)[lane]);
                const float4 c1 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + 2 * kHeadDim)[lane]);
                const float4 r1 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + 3 * kHeadDim)[lane]);
                for (int rg = 0; rg < n_rg; ++rg) {
                    const float4 qv = half4_to_f4(s_q[rg * 32 + lane]);
                    const float ax = fabsf(qv.x), ay = fabsf(qv.y), az = fabsf(qv.z), aw = fabsf(qv.w);
                    const float dot0 = warp_sum_f((qv.x * c0.x + qv.y * c0.y + qv.z * c0.z + qv.w * c0.w) +
                                                  kBboxRadiusAlpha * (ax * r0.x + ay * r0.y + az * r0.z + aw * r0.w));
                    const float dot1 = warp_sum_f((qv.x * c1.x + qv.y * c1.y + qv.z * c1.z + qv.w * c1.w) +
                                                  kBboxRadiusAlpha * (ax * r1.x + ay * r1.y + az * r1.z + aw * r1.w));
                    if (lane == 0) {
                        const float s = fmaxf(dot0, dot1);
                        if (s > s_wmax[warp][rg]) s_wmax[warp][rg] = s;
                    }
                }
            }
            __syncthreads();

            // Block-level reduction + single atomicMax per (row, head) per block
            for (int rg = tid; rg < n_rg; rg += 128) {
                float bm = fmaxf(fmaxf(s_wmax[0][rg], s_wmax[1][rg]), fmaxf(s_wmax[2][rg], s_wmax[3][rg]));
                if (bm > -1e29f) {
                    const int row = rg / g_cnt;
                    const int g = rg % g_cnt;
                    const int rh = row * r.sh.n_head + h * G + g0 + g;
                    atomicMax(&r.head_max_ord[rh], float_to_ordered(bm));
                }
            }
            __syncthreads();
        }
    }
}

// Pass 2: FP16 SMEM-cached Q (32 KiB) per-(row, head) max-shift margin score (Delta <= 0) + winning subbox bit
// Grid: 256 blocks (fixed for CUDA Graph), Block: 128 (4 warps)
__global__ void __launch_bounds__(128) kvmem_score_kernel(KvMemRouteArgs r, int rows) {
    const int n_far = r.hdr->n_far_sealed;
    const int sel = r.hdr->select_pages;
    if (sel <= 0 || n_far <= 0) return;
    if (n_far <= sel) return;   // topk kernel takes all candidates directly into Stage 2 sticky diff
    constexpr int kGTile = 8;
    __shared__ uint2 s_q[kRows * kGTile * (kHeadDim / 4)];   // 32 KiB FP16 Q tile
    __shared__ float s_hmax[kRows * kGTile];                 // 512 B per-(row, head) max for current tile

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_kv = r.sh.n_kv;
    const int G = r.sh.n_head / n_kv;
    const uint8_t* bk_ptr = static_cast<const uint8_t*>(r.bbox_k_layer);
    const int total_warps = (int) gridDim.x * 4;

    for (int h = 0; h < n_kv; ++h) {
        for (int g0 = 0; g0 < G; g0 += kGTile) {
            const int g_cnt = min(kGTile, G - g0);
            const int n_rg = rows * g_cnt;
            const bool is_first = (h == 0 && g0 == 0);
            const bool is_last = (h == n_kv - 1 && g0 + kGTile >= G);

            const int total_vec = n_rg * 32;
            for (int v = tid; v < total_vec; v += 128) {
                const int rg = v >> 5;
                const int l = v & 31;
                const int row = rg / g_cnt;
                const int g = rg % g_cnt;
                const float* qp = r.q + ((size_t) row * r.sh.n_head + (size_t) (h * G + g0 + g)) * kHeadDim + l * 4;
                s_q[v] = f4_to_half4(*reinterpret_cast<const float4*>(qp));
            }
            for (int rg = tid; rg < n_rg; rg += 128) {
                const int row = rg / g_cnt;
                const int g = rg % g_cnt;
                const int rh = row * r.sh.n_head + h * G + g0 + g;
                const uint32_t ord = r.head_max_ord ? r.head_max_ord[rh] : 0u;
                s_hmax[rg] = ord ? ordered_to_float(ord) : 0.f;
            }
            __syncthreads();

            for (int idx = (int) blockIdx.x * 4 + warp; idx < n_far; idx += total_warps) {
                const int32_t lp = r.far_valid_lp[idx];
                const uint8_t* bp = bk_ptr + ((size_t) lp * (size_t) n_kv + (size_t) h) * (4 * kHeadDim);
                const float4 c0 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp)[lane]);
                const float4 r0 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + kHeadDim)[lane]);
                const float4 c1 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + 2 * kHeadDim)[lane]);
                const float4 r1 = fp8x4_to_f4(reinterpret_cast<const uint32_t*>(bp + 3 * kHeadDim)[lane]);
                float best = is_first ? -1e30f : r.route_scores[idx];
                int win_sub = is_first ? 1 : (r.route_subbox ? (int) r.route_subbox[idx] : 1);
                for (int rg = 0; rg < n_rg; ++rg) {
                    const float4 qv = half4_to_f4(s_q[rg * 32 + lane]);
                    const float ax = fabsf(qv.x), ay = fabsf(qv.y), az = fabsf(qv.z), aw = fabsf(qv.w);
                    const float dot0 = warp_sum_f((qv.x * c0.x + qv.y * c0.y + qv.z * c0.z + qv.w * c0.w) +
                                                  kBboxRadiusAlpha * (ax * r0.x + ay * r0.y + az * r0.z + aw * r0.w));
                    const float dot1 = warp_sum_f((qv.x * c1.x + qv.y * c1.y + qv.z * c1.z + qv.w * c1.w) +
                                                  kBboxRadiusAlpha * (ax * r1.x + ay * r1.y + az * r1.z + aw * r1.w));
                    const float hm = s_hmax[rg];
                    const float m0 = dot0 - hm;
                    const float m1 = dot1 - hm;
                    const float ms = fmaxf(m0, m1);
                    if (ms > best) {
                        best = ms;
                        win_sub = (m0 > m1) ? 0 : 1;
                    }
                }
                if (lane == 0) {
                    if (is_last) {
                        const float lrfu = r.lrfu_score ? r.lrfu_score[lp] : 0.f;
                        r.route_scores[idx] = best + 0.02f * log1pf(fmaxf(lrfu, 0.f));
                    } else {
                        r.route_scores[idx] = best;
                    }
                    if (r.route_subbox) r.route_subbox[idx] = (uint8_t) win_sub;
                }
            }
            __syncthreads();
        }
    }
}

// Single-block fused Post-TopK anchor ride + P2 histogram tail-cutoff + P1 O(1) smem hash sticky cache diff
__global__ void __launch_bounds__(1024) kvmem_topk_kernel(KvMemRouteArgs r) {
    constexpr int kBins = 2048;
    __shared__ uint32_t s_hist[kBins];            // Phase 1: 2048-bin histogram; Phase 2: reused as s_hash_fp[2048]
    __shared__ int16_t s_hash_slot[kBins];
    __shared__ int32_t s_want_fp[kMaxStickyPages];
    __shared__ int32_t s_cached_fp[kMaxStickyPages];
    __shared__ uint8_t s_kept[kMaxStickyPages];
    __shared__ int16_t s_miss_j[kMaxStickyPages];
    __shared__ int16_t s_evict_slots[kMaxStickyPages];
    __shared__ uint32_t s_picked_bits[kMaxFarBitWords];
    __shared__ int32_t s_anchor_lp[kMaxAnchorPages];
    __shared__ uint32_t s_max_ord;
    __shared__ uint32_t s_thresh_bin;
    __shared__ uint32_t s_target;
    __shared__ uint32_t s_anchor_tb;
    __shared__ uint32_t s_anchor_cap;
    __shared__ uint32_t s_anchor_cnt;
    __shared__ uint32_t s_out_count;
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_n_evict;
    __shared__ uint32_t s_age_min;
    __shared__ uint32_t s_age_max;
    __shared__ uint32_t s_warp_sum[32];

    const int tid = threadIdx.x;
    const int n_far = r.hdr->n_far_sealed;
    const int k = min(r.hdr->select_pages, r.far_budget_pages);
    if (k <= 0 || n_far <= 0) {
        if (tid == 0) {
            r.layer_hdr->select_pages = 0;
            r.layer_hdr->far_chunks = 0;
            r.layer_hdr->n_miss = 0;
        }
        return;
    }

    auto try_claim_fp = [&](int32_t fp) -> bool {
        if ((uint32_t) fp >= (uint32_t) (kMaxFarBitWords * 32)) return true;
        const uint32_t mask = 1u << (fp & 31);
        return (atomicOr(&s_picked_bits[fp >> 5], mask) & mask) == 0u;
    };
    auto is_picked_fp = [&](int32_t fp) -> bool {
        if ((uint32_t) fp >= (uint32_t) (kMaxFarBitWords * 32)) return false;
        return (s_picked_bits[fp >> 5] & (1u << (fp & 31))) != 0u;
    };

    // ---- Phase 1: select k_eff target physical far pages into s_want_fp[0 .. k_eff - 1] ----
    int k_eff = 0;
    if (n_far <= k) {
        k_eff = n_far;
        for (int i = tid; i < n_far; i += 1024) {
            s_want_fp[i] = r.far_valid_fp[i];
            if (r.hit_counts) atomicAdd(&r.hit_counts[r.far_valid_lp[i]], 1u);
        }
    } else {
        for (int b = tid; b < kBins; b += 1024) s_hist[b] = 0;
        for (int w = tid; w < kMaxFarBitWords; w += 1024) s_picked_bits[w] = 0u;
        if (tid == 0) s_max_ord = 0u;
        __syncthreads();

        auto compute_warp_sums = [&]() {
            const int w = tid >> 5;
            const int lane = tid & 31;
            const int b0 = w * 64 + lane;
            uint32_t v = s_hist[b0] + s_hist[b0 + 32];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) s_warp_sum[w] = v;
            __syncthreads();
        };

        // Pass 0: raw scores into lp-indexed r.lp_scores[lp] + 2048-bin histogram + layer max
        for (int i = tid; i < n_far; i += 1024) {
            const float s = r.route_scores[i];
            const int32_t lp = r.far_valid_lp[i];
            r.lp_scores[lp] = s;
            const uint32_t ord = float_to_ordered(s);
            atomicMax(&s_max_ord, ord);
            atomicAdd(&s_hist[ord >> 21], 1u);
        }
        __syncthreads();
        compute_warp_sums();

        if (tid == 0) {
            const float s_max = ordered_to_float(s_max_ord);
            const uint32_t floor_bin = float_to_ordered(s_max - kRouteScoreDropoff) >> 21;
            const int floor_w = (int) (floor_bin >> 6);
            const uint32_t k_min = (uint32_t) min(k, kMinLayerFarPages);
            uint32_t acc = 0, target = (uint32_t) k;
            bool done = false;
            for (int w = 31; w >= 0 && !done; --w) {
                const uint32_t ws = s_warp_sum[w];
                if (w > floor_w && acc + ws < (uint32_t) k) {
                    acc += ws;
                    continue;
                }
                if (w < floor_w && acc >= k_min) {
                    target = min((uint32_t) k, acc);
                    done = true;
                    break;
                }
                if (w < floor_w && acc + ws < k_min) {
                    acc += ws;
                    continue;
                }
                for (int b = w * 64 + 63; b >= w * 64; --b) {
                    if ((uint32_t) b < floor_bin && acc >= k_min) {
                        target = min((uint32_t) k, acc);
                        done = true;
                        break;
                    }
                    acc += s_hist[b];
                    if (acc >= (uint32_t) k) {
                        target = (uint32_t) k;
                        done = true;
                        break;
                    }
                }
            }
            const uint32_t max_anchors = min((uint32_t) kMaxAnchorPages, target / 3u);
            const uint32_t anchor_floor_bin = float_to_ordered(s_max - kAnchorScoreDropoff) >> 21;
            const int afloor_w = (int) (anchor_floor_bin >> 6);
            uint32_t a_acc = 0, a_tb = (uint32_t) kBins, a_cap = 0;
            if (max_anchors > 0) {
                bool adone = false;
                for (int w = 31; w >= afloor_w && !adone; --w) {
                    const uint32_t ws = s_warp_sum[w];
                    if (w > afloor_w && a_acc + ws < max_anchors) {
                        a_acc += ws;
                        continue;
                    }
                    const int lo_b = (w == afloor_w) ? (int) anchor_floor_bin : (w * 64);
                    for (int b = w * 64 + 63; b >= lo_b; --b) {
                        a_acc += s_hist[b];
                        if (a_acc >= max_anchors) {
                            a_tb = (uint32_t) b;
                            a_cap = max_anchors;
                            adone = true;
                            break;
                        }
                    }
                }
                if (a_cap == 0 && a_acc > 0) {
                    a_tb = anchor_floor_bin;
                    a_cap = a_acc;
                }
            }
            s_target = target;
            s_anchor_tb = a_tb;
            s_anchor_cap = a_cap;
            s_anchor_cnt = 0;
            s_out_count = 0;
        }
        __syncthreads();
        const uint32_t target = s_target;
        const uint32_t a_tb = s_anchor_tb;
        const uint32_t a_cap = s_anchor_cap;

        // Stage 1A: claim high-confidence anchors, deduct from s_hist, then grant bidirectional lp-1/lp+1 ride
        if (a_cap > 0) {
            for (int i = tid; i < n_far; i += 1024) {
                const uint32_t bin = float_to_ordered(r.route_scores[i]) >> 21;
                if (bin > a_tb) {
                    const uint32_t a_idx = atomicAdd(&s_anchor_cnt, 1u);
                    if (a_idx < a_cap) {
                        const int32_t fp = r.far_valid_fp[i];
                        const int32_t lp = r.far_valid_lp[i];
                        if (try_claim_fp(fp)) {
                            const uint32_t pos = atomicAdd(&s_out_count, 1u);
                            s_want_fp[pos] = fp;
                            const int32_t wsub = r.route_subbox ? (int32_t) r.route_subbox[i] : 1;
                            s_anchor_lp[a_idx] = (lp << 1) | (wsub & 1);
                            if (r.hit_counts) atomicAdd(&r.hit_counts[lp], 1u);
                            atomicSub(&s_hist[bin], 1u);
                        } else {
                            s_anchor_lp[a_idx] = -1;
                        }
                    }
                }
            }
            __syncthreads();

            for (int i = tid; i < n_far; i += 1024) {
                const uint32_t bin = float_to_ordered(r.route_scores[i]) >> 21;
                if (bin == a_tb) {
                    const uint32_t a_idx = atomicAdd(&s_anchor_cnt, 1u);
                    if (a_idx < a_cap) {
                        const int32_t fp = r.far_valid_fp[i];
                        const int32_t lp = r.far_valid_lp[i];
                        if (try_claim_fp(fp)) {
                            const uint32_t pos = atomicAdd(&s_out_count, 1u);
                            s_want_fp[pos] = fp;
                            const int32_t wsub = r.route_subbox ? (int32_t) r.route_subbox[i] : 1;
                            s_anchor_lp[a_idx] = (lp << 1) | (wsub & 1);
                            if (r.hit_counts) atomicAdd(&r.hit_counts[lp], 1u);
                            atomicSub(&s_hist[bin], 1u);
                        } else {
                            s_anchor_lp[a_idx] = -1;
                        }
                    }
                }
            }
            __syncthreads();

            const uint32_t n_anchors = min(s_anchor_cnt, a_cap);
            if ((uint32_t) tid < n_anchors) {
                const int32_t packed = s_anchor_lp[tid];
                if (packed >= 0) {
                    const int32_t a_lp = packed >> 1;
                    const int32_t win_sub = packed & 1;
                    // SubBox 0 [0..31] wins -> ride lp - 1; SubBox 1 [32..63] wins -> ride lp + 1
                    const int32_t lp_ride = (win_sub == 0) ? (a_lp - 1) : (a_lp + 1);
                    if (lp_ride >= 0 && lp_ride < r.hdr->w0_page && r.page_table) {
                        const uint32_t ne = r.page_table[lp_ride];
                        if (ne != kPageInvalid && (ne & kPageInFar)) {
                            const int32_t fp_ride = (int32_t) (ne & 0x7fffffffu);
                            if (try_claim_fp(fp_ride)) {
                                const uint32_t pos = atomicAdd(&s_out_count, 1u);
                                if (pos < target) {
                                    s_want_fp[pos] = fp_ride;
                                    if (r.hit_counts) atomicAdd(&r.hit_counts[lp_ride], 1u);
                                    const uint32_t b_ride = float_to_ordered(r.lp_scores[lp_ride]) >> 21;
                                    atomicSub(&s_hist[b_ride], 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Stage 1B: 32-warp parallel scan of deducted s_hist for exact threshold bin of rem = target - s_out_count
        compute_warp_sums();
        if (tid == 0) {
            const uint32_t cur_out = s_out_count;
            const uint32_t rem = (cur_out < target) ? (target - cur_out) : 0u;
            uint32_t rem_acc = 0, tb = (uint32_t) kBins;
            if (rem > 0) {
                tb = 0;
                for (int w = 31; w >= 0; --w) {
                    const uint32_t ws = s_warp_sum[w];
                    if (rem_acc + ws < rem) {
                        rem_acc += ws;
                        continue;
                    }
                    for (int b = w * 64 + 63; b >= w * 64; --b) {
                        rem_acc += s_hist[b];
                        if (rem_acc >= rem) {
                            tb = (uint32_t) b;
                            break;
                        }
                    }
                    break;
                }
            }
            s_thresh_bin = tb;
        }
        __syncthreads();
        const uint32_t tb = s_thresh_bin;

        if (tb < (uint32_t) kBins) {
            // Pass 1: unclaimed pages strictly above threshold bin
            for (int i = tid; i < n_far; i += 1024) {
                const int32_t fp = r.far_valid_fp[i];
                if (is_picked_fp(fp)) continue;
                const uint32_t bin = float_to_ordered(r.route_scores[i]) >> 21;
                if (bin > tb) {
                    if (try_claim_fp(fp)) {
                        const uint32_t pos = atomicAdd(&s_out_count, 1u);
                        if (pos < target) {
                            s_want_fp[pos] = fp;
                            if (r.hit_counts) atomicAdd(&r.hit_counts[r.far_valid_lp[i]], 1u);
                        }
                    }
                }
            }
            __syncthreads();

            // Pass 2: tie-break on threshold bin until target pages collected
            for (int i = tid; i < n_far; i += 1024) {
                const int32_t fp = r.far_valid_fp[i];
                if (is_picked_fp(fp)) continue;
                const uint32_t bin = float_to_ordered(r.route_scores[i]) >> 21;
                if (bin == tb) {
                    if (try_claim_fp(fp)) {
                        const uint32_t pos = atomicAdd(&s_out_count, 1u);
                        if (pos < target) {
                            s_want_fp[pos] = fp;
                            if (r.hit_counts) atomicAdd(&r.hit_counts[r.far_valid_lp[i]], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        k_eff = (int) min(s_out_count, target);
    }
    __syncthreads();

    // ---- Phase 2: O(1) shared-memory hash match against persistent sticky cache r.cached_fp[0 .. B - 1] ----
    int32_t* s_hash_fp = reinterpret_cast<int32_t*>(s_hist);
    const int B = r.far_budget_pages;
    for (int b = tid; b < kBins; b += 1024) s_hash_fp[b] = -1;
    if (tid < B) {
        s_cached_fp[tid] = r.cached_fp[tid];
        s_kept[tid] = 0;
    }
    const uint32_t step_seq = r.layer_hdr->step_seq + 1u;
    if (tid == 0) {
        s_n_miss = 0;
        s_n_evict = 0;
        s_age_min = 0xffffffffu;
        s_age_max = 0u;
    }
    __syncthreads();

    // Insert cached entries into open-addressing hash table (load factor <= 0.5)
    if (tid < B) {
        const int32_t fp = s_cached_fp[tid];
        if (fp >= 0) {
            uint32_t h = ((uint32_t) fp * 2654435761u) & 2047u;
            while (atomicCAS(&s_hash_fp[h], -1, fp) != -1) h = (h + 1u) & 2047u;
            s_hash_slot[h] = (int16_t) tid;
        }
    }
    __syncthreads();

    // Probe s_want_fp[0 .. k_eff - 1] for sticky hits vs misses
    if (tid < k_eff) {
        const int32_t want = s_want_fp[tid];
        uint32_t h = ((uint32_t) want * 2654435761u) & 2047u;
        int found = -1;
        while (true) {
            const int32_t key = s_hash_fp[h];
            if (key == want) {
                found = (int) s_hash_slot[h];
                break;
            }
            if (key == -1) break;
            h = (h + 1u) & 2047u;
        }
        if (found >= 0) {
            s_kept[found] = 1;
            r.active_slots[tid] = found;
            if (r.cached_age) r.cached_age[found] = step_seq;
        } else {
            const uint32_t m = atomicAdd(&s_n_miss, 1u);
            s_miss_j[m] = (int16_t) tid;
        }
    }
    __syncthreads();

    // Collect replacement slots: empty slots first, then oldest unkept occupied slots (2-tier LRU)
    const bool is_unkept_occ = (tid < B && s_kept[tid] == 0 && s_cached_fp[tid] >= 0);
    const uint32_t slot_age = (is_unkept_occ && r.cached_age) ? r.cached_age[tid] : 0u;
    if (tid < B && s_kept[tid] == 0 && s_cached_fp[tid] < 0) {
        const uint32_t idx = atomicAdd(&s_n_evict, 1u);
        s_evict_slots[idx] = (int16_t) tid;
    }
    if (is_unkept_occ && r.cached_age) {
        atomicMin(&s_age_min, slot_age);
        atomicMax(&s_age_max, slot_age);
    }
    __syncthreads();
    const uint32_t age_mid = s_age_min + ((s_age_max - s_age_min) >> 1);
    if (is_unkept_occ && (!r.cached_age || slot_age <= age_mid)) {
        const uint32_t idx = atomicAdd(&s_n_evict, 1u);
        s_evict_slots[idx] = (int16_t) tid;
    }
    __syncthreads();
    if (is_unkept_occ && r.cached_age && slot_age > age_mid) {
        const uint32_t idx = atomicAdd(&s_n_evict, 1u);
        s_evict_slots[idx] = (int16_t) tid;
    }
    __syncthreads();

    // Assign miss pages to replacement slots and emit differential gather queue
    const int n_miss = (int) s_n_miss;
    if (tid < n_miss) {
        const int dst = (int) s_evict_slots[tid];
        const int j = (int) s_miss_j[tid];
        const int32_t fp = s_want_fp[j];
        r.cached_fp[dst] = fp;
        if (r.cached_age) r.cached_age[dst] = step_seq;
        r.active_slots[j] = dst;
        r.gather_src_fp[tid] = fp;
        r.gather_dst_slot[tid] = dst;
    }
    if (tid == 0) {
        r.layer_hdr->select_pages = k_eff;
        r.layer_hdr->n_miss = n_miss;
        r.layer_hdr->far_chunks = k_eff > 0 ? min(kKvMemNearChunks, k_eff * 4) : 0;
        r.layer_hdr->step_seq = step_seq;
    }
}

// ---- P1: differential vectorized PCIe gather into far_stage[gi] -------------------------------------------------------

// Grid: (far_budget_pages, 2), Block: 256 (warp-coalesced 512B PCIe bursts across the 64-cell page)
__global__ void __launch_bounds__(256)
    kvmem_gather_kernel(uint8_t* const* far_k_chunks, uint8_t* const* far_v_chunks, int64_t far_cs, int32_t cell_bytes,
                        const KvMemLayerHdr* layer_hdr, const int32_t* gather_src_fp, const int32_t* gather_dst_slot,
                        uint8_t* stage_k, uint8_t* stage_v) {
    const int m = (int) blockIdx.x;
    if (m >= layer_hdr->n_miss) return;
    const bool is_v = blockIdx.y != 0;
    const int32_t fp = gather_src_fp[m];
    const int32_t dst_slot = gather_dst_slot[m];
    const int cid = fp >> kFarChunkPageShift;
    const int64_t src_page_base = ((int64_t) (fp & kFarChunkPageMask) << kKvPageShift) * far_cs;
    const int64_t dst_page_base = ((int64_t) dst_slot << kKvPageShift) * far_cs;
    const uint8_t* src_page = (is_v ? far_v_chunks : far_k_chunks)[cid] + src_page_base;
    uint8_t* dst_page = (is_v ? stage_v : stage_k) + dst_page_base;
    if (far_cs == (int64_t) cell_bytes) {
        const int total_u4 = (kKvPageCells * cell_bytes) >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src_page);
        uint4* d4 = reinterpret_cast<uint4*>(dst_page);
        for (int i = threadIdx.x; i < total_u4; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int n16 = cell_bytes >> 4;
        for (int c = warp; c < kKvPageCells; c += 8) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_page + (int64_t) c * far_cs);
            uint4* d4 = reinterpret_cast<uint4*>(dst_page + (int64_t) c * far_cs);
            for (int i = lane; i < n16; i += 32) {
                d4[i] = s4[i];
            }
        }
    }
}

// ---- P2: convex-combination merge reading near_chunks from hdr and per-layer far_chunks from layer_hdr ----------------

__global__ void __launch_bounds__(kHeadDim)
    attn_kvmem_merge_kernel(Attn a, const KvMemStepHdr* hdr, const KvMemLayerHdr* layer_hdr, int rows) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    __shared__ float wt[kMaxChunks], ls[kMaxChunks], wmax[kHeadDim / 32];
    __shared__ float fwht_sm[kHeadDim];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    constexpr int hd = kHeadDim;
    const int r = blockIdx.x / sh.n_head, head = blockIdx.x % sh.n_head, d = threadIdx.x, lane = d & 31;
    if (r >= rows) return;
    const int n_near = hdr->near_chunks;
    const int n_far = layer_hdr->far_chunks;
    const size_t at = ((size_t) r * sh.n_head + head) * kMaxChunks;
    const float* part = a.scratch + at * hd;
    const float* ml = a.scratch + part_ml(rows, sh.n_head) + 2 * at;
    const float gt = a.gate[(size_t) r * a.ld_gate + (size_t) head * hd + d];
    auto active_chunk = [&](int c) -> bool {
        return (c < n_near) || (c >= kKvMemNearChunks && c < kKvMemNearChunks + n_far);
    };
    float m = -INFINITY;
    if (d < kMaxChunks && active_chunk(d)) {
        const float2 v = *reinterpret_cast<const float2*>(ml + 2 * d);
        m = v.x;
        ls[d] = v.y;
    } else if (d < kMaxChunks) {
        ls[d] = 0.f;
    }
    float M = m;
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
    if (lane == 0) wmax[d >> 5] = M;
    __syncthreads();
    M = wmax[0];
#pragma unroll
    for (int w = 1; w < kHeadDim / 32; ++w) M = fmaxf(M, wmax[w]);
    if (d < kMaxChunks) {
        wt[d] = (active_chunk(d) && m > -INFINITY) ? expf(m - M) : 0.f;
    }
    __syncthreads();
    if (d == 0) {
        float L = 0.f;
        for (int c = 0; c < n_near; ++c) L += ls[c] * wt[c];
        for (int c = kKvMemNearChunks; c < kKvMemNearChunks + n_far; ++c) L += ls[c] * wt[c];
        inv_l = L > 0.f ? (1.0f / L) : 0.f;
    }
    __syncthreads();
    float A = 0.f;
    for (int c = 0; c < n_near; ++c) A += part[(size_t) c * hd + d] * wt[c];
    for (int c = kKvMemNearChunks; c < kKvMemNearChunks + n_far; ++c) A += part[(size_t) c * hd + d] * wt[c];
    const float o = A * inv_l * (1.0f / (1.0f + expf(-gt)));
    if (a.stq_suh) {
        const float sv = __half2float(__ushort_as_half(a.stq_suh[(size_t) head * hd + d]));
        const float v = stq_detail::fwht128(o * sv, fwht_sm, d);
        stq_detail::split128_hi(v, wmax, reinterpret_cast<__half*>(a.stq_hi), a.stq_inv, 0, a.stq_r0 + r, a.stq_T,
                                sh.n_head * hd, head, (unsigned) d);
    } else {
        static_cast<uint16_t*>(a.act)[((size_t) r * sh.n_head + head) * hd + d] = bk::bf16_from_f32(o);
    }
}

__global__ void __launch_bounds__(256) kvmem_build_picked_kernel(const KvMemLayerHdr* layer_hdr,
                                                                 const int32_t* active_slots,
                                                                 const int32_t* cached_fp, int32_t far_budget_pages,
                                                                 uint32_t* bits) {
    for (int i = threadIdx.x; i < kMaxFarBitWords; i += blockDim.x) bits[i] = 0u;
    __syncthreads();
    const int n = min(max(layer_hdr->select_pages, 0), far_budget_pages);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int32_t slot = active_slots[i];
        if (slot < 0 || slot >= far_budget_pages) continue;
        const int32_t fp = cached_fp[slot];
        if (fp >= 0 && fp < kMaxFarBitWords * 32) atomicOr(&bits[fp >> 5], 1u << (fp & 31));
    }
}

}  // namespace

void kvmem_build_picked(const KvMemLayerHdr* layer_hdr, const int32_t* active_slots, const int32_t* cached_fp,
                        int32_t far_budget_pages, uint32_t* bits, void* stream) {
    if (!layer_hdr || !active_slots || !cached_fp || !bits) return;
    kvmem_build_picked_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(layer_hdr, active_slots, cached_fp, far_budget_pages, bits);
    check("kvmem_build_picked");
}

void copy_page_near_to_far(const PagerLayers& pl, int32_t pp, int32_t fp, void* stream) {
    if (pl.n_layers <= 0) return;
    copy_page_near_to_far_kernel<<<dim3((unsigned) (pl.n_layers * 2), (unsigned) kKvPageCells), 32, 0, (cudaStream_t) stream>>>(
        pl, pp, fp);
    check("copy_page_near_to_far");
}

void copy_page_far_to_near(const PagerLayers& pl, int32_t fp, int32_t pp, void* stream) {
    if (pl.n_layers <= 0) return;
    copy_page_far_to_near_kernel<<<dim3((unsigned) (pl.n_layers * 2), (unsigned) kKvPageCells), 32, 0, (cudaStream_t) stream>>>(
        pl, fp, pp);
    check("copy_page_far_to_near");
}

void swap_pages_near_far(const PagerLayers& pl, int32_t pp, int32_t fp, void* stream) {
    if (pl.n_layers <= 0) return;
    swap_pages_near_far_kernel<<<dim3((unsigned) (pl.n_layers * 2), (unsigned) kKvPageCells), 32, 0, (cudaStream_t) stream>>>(
        pl, pp, fp);
    check("swap_pages_near_far");
}

void seal_pages_bbox_k(const PagerLayers& pl, const uint32_t* d_page_table, KvType kv_type, int n_kv,
                       void* d_bbox_k, int32_t max_pages, int32_t lp_begin, int32_t lp_end, void* stream) {
    const int32_t n_pages = lp_end - lp_begin;
    if (n_pages <= 0 || pl.n_layers <= 0) return;
    const dim3 grid((unsigned) n_pages, (unsigned) (pl.n_layers * n_kv));
    auto* bk_ptr = static_cast<uint8_t*>(d_bbox_k);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_type == KvType::I8)
        seal_pages_bbox_k_kernel<(int) KvType::I8><<<grid, kHeadDim, 0, st>>>(pl, d_page_table, n_kv, bk_ptr, max_pages, lp_begin);
    else if (kv_type == KvType::N4)
        seal_pages_bbox_k_kernel<(int) KvType::N4><<<grid, kHeadDim, 0, st>>>(pl, d_page_table, n_kv, bk_ptr, max_pages, lp_begin);
    else if (kv_type == KvType::F8)
        seal_pages_bbox_k_kernel<(int) KvType::F8><<<grid, kHeadDim, 0, st>>>(pl, d_page_table, n_kv, bk_ptr, max_pages, lp_begin);
    else
        seal_pages_bbox_k_kernel<(int) KvType::F16><<<grid, kHeadDim, 0, st>>>(pl, d_page_table, n_kv, bk_ptr, max_pages, lp_begin);
    check("seal_pages_bbox_k");
}

void kvmem_invalidate_fp(int32_t* d_cached_fp, int total_slots, int32_t fp0, int32_t fp1, void* stream) {
    if (!d_cached_fp || total_slots <= 0 || (fp0 < 0 && fp1 < 0)) return;
    const int blocks = (total_slots + 255) / 256;
    kvmem_invalidate_fp_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(d_cached_fp, total_slots, fp0, fp1);
    check("kvmem_invalidate_fp");
}

void kvmem_route(const KvMemRouteArgs& r, int rows, void* stream) {
    if (rows <= 0 || r.far_budget_pages <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if (r.head_max_ord) {
        cudaMemsetAsync(r.head_max_ord, 0, (size_t) kRows * kMaxHeads * sizeof(uint32_t), st);
        kvmem_head_max_kernel<<<256, 128, 0, st>>>(r, rows);
    }
    kvmem_score_kernel<<<256, 128, 0, st>>>(r, rows);
    kvmem_topk_kernel<<<1, 1024, 0, st>>>(r);
    check("kvmem_route");
}

void kvmem_gather(uint8_t* const* far_k_chunks, uint8_t* const* far_v_chunks, int64_t far_cs, int32_t cell_bytes,
                  const KvMemLayerHdr* layer_hdr, const int32_t* gather_src_fp, const int32_t* gather_dst_slot,
                  int32_t far_budget_pages, void* stage_k, void* stage_v, void* stream) {
    if (far_budget_pages <= 0) return;
    kvmem_gather_kernel<<<dim3((unsigned) far_budget_pages, 2), 256, 0, (cudaStream_t) stream>>>(
        far_k_chunks, far_v_chunks, far_cs, cell_bytes,
        layer_hdr, gather_src_fp, gather_dst_slot, static_cast<uint8_t*>(stage_k), static_cast<uint8_t*>(stage_v));
    check("kvmem_gather");
}

void attn_kvmem_merge(const Attn& a, const KvMemStepHdr* hdr, const KvMemLayerHdr* layer_hdr, int rows, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(attn_kvmem_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(kHeadDim), 0, (cudaStream_t) stream,
                   a, hdr, layer_hdr, rows);
    check("attn_kvmem_merge");
}

}  // namespace basalt::models::museglimmer
