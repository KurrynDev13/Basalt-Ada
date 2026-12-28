// src/kernels/cuda/window_gemm_sm89.cuh - the decode window's NVFP4 products on sm_89, whose cards have no tensor copies and
// about 1 TB/s of memory for the same weights: there a window is bound by how evenly and steadily its blocks read.
//
// The matrices' 128-row lines (a line shares its scale bytes) times their chunks of 256 values make one sequence.  It is cut into
// even runs, a run for the 128 / RS blocks that take a line's rows side by side, so every block reads the same amount and a line's
// scales come from memory once.  A run may start and end inside a line: the runs of such a line leave their sums in the workspace, and the
// last of them to finish adds them in order (a ticket).  Runs depend on the call's shapes and the device alone, so a column's bits
// are the same at any T.  A stage of shared memory holds a chunk of the rows' codes and scales and of the window's input values;
// cp.async fills one while the block computes on the other.  The fragments and the sums are wgemm_kernel's.
#pragma once

#include "window_gemm.cuh"

#include <algorithm>
#include <cstddef>

namespace basalt::kernels::wgemm::detail {

constexpr int kAdaMaxT = 32;   // a call's columns at most

// NM matrices (2: a SwiGLU pair, its gate rows and up rows on warps of their own), CS warps a row tile, each NT tiles of 8 columns
template <int RS, int NM, int NT, int CS>
struct AdaCfg {
    static constexpr int CH = 256, KB = CH / 64, CB = CH / 2, P = CB / 16, ST = 2;
    static constexpr int kLine = 128 / RS;             // the blocks of a line
    static constexpr int MB = RS * CB + KB * RS * 4;   // a matrix's codes and scales in a stage
    static constexpr int W = CS * NT * 8;              // columns
    static constexpr int kStage = NM * MB + W * CH * 2, kSmem = ST * kStage;
    static constexpr int kThreads = 32 * NM * CS * RS / 16;
};

// bytes 0: 16 zero bytes
__device__ __forceinline__ void cp_async16z(void* smem, const void* gmem, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem), "r"(bytes));
}

/// The runs of a call of `items` line chunks (of `nm` matrices) on `sms` SMs: one an SM for a large single matrix, else one for
/// two SMs, of at least two chunks.
inline int ada_runs(int64_t items, int nm, int sms) {
    return nm == 1 && items >= 8 * (int64_t) sms ? sms : (int) std::max<int64_t>(1, std::min<int64_t>(sms / 2, items / 2));
}
inline std::size_t ada_partial_floats(int runs, int nm) { return (std::size_t) runs * 2 * 128 * nm * kAdaMaxT; }

// the run (of `runs`) that holds item i of `items`: run b is items floor(b items / runs) .. floor((b + 1) items / runs) - 1
__host__ __device__ __forceinline__ int run_of(int64_t i, int64_t items, int64_t runs) { return (int) (((i + 1) * runs - 1) / items); }

// a.tiles: the lines of all matrices; a.nchunks: chunks of K; the workspace: ada_partial_floats, a ticket a block
template <int RS, int NM, int NT, int CS>
__global__ void __launch_bounds__(AdaCfg<RS, NM, NT, CS>::kThreads) wgemm_ada_kernel(const __grid_constant__ Args a) {
    using C = AdaCfg<RS, NM, NT, CS>;
    constexpr int F = (int) Format::Nvfp4, ST = C::ST, W = C::W, CH = C::CH, KB = C::KB, kThreads = C::kThreads, kWarpsPerM = RS / 16;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last;
    __shared__ float xchg[NM == 2 ? RS * W : 1];   // SwiGLU: the up rows for the gate warps
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int sub = blockIdx.x % C::kLine, run = blockIdx.x / C::kLine, runs = gridDim.x / C::kLine, nch = a.nchunks;
    const int64_t items = (int64_t) a.tiles * nch;
    const auto start = [&](int b) { return (int) (b * items / runs); };
    const int i0 = start(run), i1 = start(run + 1);
    const auto matrix_of = [&](int line) {
        int mi = 0;
        if constexpr (NM == 1)
            while (mi + 1 < a.n && line >= a.tile0[mi + 1]) ++mi;
        return mi;
    };
    const auto issue = [&](int i) {
        if (i < i1) {
            const int line = i / nch, kc = i % nch, mi = matrix_of(line);
            const int64_t ln = line - a.tile0[mi], row0 = ln * 128 + sub * RS;
            uint8_t* const st = smem + ((i - i0) % ST) * C::kStage;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int mat = NM == 1 ? mi : m;
                uint8_t* const sm = st + m * C::MB;
                const uint8_t* const w = a.w[mat] + row0 * (a.K / 2) + (int64_t) kc * C::CB;
#pragma unroll
                for (int p = threadIdx.x; p < RS * C::P; p += kThreads) {
                    const int r = p / C::P, q = p % C::P;
                    cp_async<16>(sm + r * C::CB + ((q ^ swz<F, C::P>(r)) << 4), w + r * (a.K / 2) + q * 16);
                }
                const uint8_t* const s = a.sp[mat] + (ln * (a.K / 64) + (int64_t) kc * KB) * 512 + sub * (RS / 8);
#pragma unroll
                for (int p = threadIdx.x; p < KB * 32; p += kThreads) cp_async<RS / 8>(sm + RS * C::CB + p * (RS / 8), s + p * 16);
            }
            uint8_t* const sx = st + NM * C::MB;
#pragma unroll
            for (int p = threadIdx.x; p < W * (CH / 8); p += kThreads) {
                const int col = p / (CH / 8), q = p % (CH / 8);
                const bool in = col < a.T;
                cp_async16z(sx + col * (CH * 2) + ((q ^ (col & 1)) << 4), in ? a.act + (int64_t) col * a.K + (int64_t) kc * CH + q * 8 : a.act, in ? 16 : 0);
            }
        }
        cp_commit();
    };
    const int wl = warp % (NM * kWarpsPerM), ct0 = (warp / (NM * kWarpsPerM)) * NT * 8;   // ct0: the warp's first column
    const int wm = wl / kWarpsPerM, r0l = (wl % kWarpsPerM) * 16 + g, r1l = r0l + 8;
    float acc[NT][4];
    const auto clear = [&] {
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    };
    // the sums of `line`'s chunks of this run are in: the line's last run applies the epilogue
    const auto finish = [&](int line) {
        const int mi = matrix_of(line), mat = NM == 1 ? mi : wm;
        const int64_t rows = a.rows[mat], row0 = (int64_t) (line - a.tile0[mi]) * 128 + sub * RS;
        const int b0 = run_of((int64_t) line * nch, items, runs), n = run_of((int64_t) line * nch + nch - 1, items, runs) - b0 + 1;
        if (n > 1) {
            // a run leaves the sums of at most two lines, its first (slot 0) and its last: a slot is [128 NM][W] floats, a 16 x 8
            // fragment as four runs of a float a lane
            const auto slot = [&](int b) {
                return a.partial + ((int64_t) (2 * b + (start(b) / nch != line)) * (128 * NM) + wm * 128 + sub * RS + r0l - g) * W + ct0 * 16 + lane;
            };
            float* const mine = slot(run);
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) mine[t * 128 + j * 32] = acc[t][j];
            int32_t* const ticket = a.tickets + b0 * C::kLine + sub;   // (a run is the first of one cut line at most)
            __syncthreads();
            if (threadIdx.x == 0) last = __nv_atomic_fetch_add(ticket, 1, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE) == n - 1;
            __syncthreads();
            if (!last) return;
            clear();
            for (int b = b0; b < b0 + n; ++b) {
                const float* const at = slot(b);
#pragma unroll
                for (int t = 0; t < NT; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[t][j] += __ldcg(at + t * 128 + j * 32);
            }
            if (threadIdx.x == 0) *ticket = 0;
        }
        const auto each = [&](auto f) {   // f(column, block row, value)
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (const int col = ct0 + t * 8 + 2 * c + (j & 1); col < a.T) f(col, r0l + 8 * (j >> 1), acc[t][j]);
        };
        const float sc = a.scale[mat] ? *a.scale[mat] : 1.0f;
        if constexpr (NM == 2) {
            if (wm == 1) each([&](int col, int r, float v) { xchg[r * W + col] = v * sc; });
            __syncthreads();
            if (wm == 0)
                each([&](int col, int r, float v) {
                    const float gv = v * sc, hv = gv / (1.0f + expf(-gv)) * xchg[r * W + col];
                    if (a.y[0]) a.y[0][col * a.ld_y[0] + row0 + r] = hv;
                    if (a.act_out) a.act_out[col * rows + row0 + r] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                });
            __syncthreads();   // xchg is free for the next line
        } else {
            each([&](int col, int r, float v) {
                const int64_t d = col * a.ld_y[mat] + row0 + r;
                if (a.epi == (int) Epilogue::AddBf16) {   // the product rounded as Store leaves it, then one add, one rounding
                    uint16_t* const d16 = a.y16[mat] + d;
                    *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(v, sc))));
                } else if (a.epi == (int) Epilogue::Add) a.y[mat][d] = __fadd_rn(a.y[mat][d], __fmul_rn(v, sc));
                else a.y[mat][d] = v * sc;
            });
        }
    };

#pragma unroll
    for (int j = 0; j < ST - 1; ++j) issue(i0 + j);
    clear();
    for (int i = i0; i < i1; ++i) {
        cp_wait<ST - 2>();
        __syncthreads();   // the chunk is in, and every warp is done with the one whose stage the next copy takes
        issue(i + ST - 1);
        const uint8_t* const st = smem + ((i - i0) % ST) * C::kStage;
        const uint8_t* const sm = st + wm * C::MB;
        const uint8_t* const q0 = sm + r0l * C::CB;
        const uint8_t* const q1 = sm + r1l * C::CB;
        const uint8_t* const ss = sm + RS * C::CB;
        const uint8_t* const sx = st + NM * C::MB + (ct0 + g) * (CH * 2) + c * 32;
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            const int pc = 2 * b + (c >> 1), half = (c & 1) * 8;
            const uint2 w0 = *(const uint2*) (q0 + ((pc ^ swz<F, C::P>(r0l)) << 4) + half);
            const uint2 w1 = *(const uint2*) (q1 + ((pc ^ swz<F, C::P>(r1l)) << 4) + half);
            const unsigned s0 = ss[b * RS * 4 + (r0l & 31) * (RS / 8) + (r0l >> 5) * 4 + c];
            const unsigned s1 = ss[b * RS * 4 + (r1l & 31) * (RS / 8) + (r1l >> 5) * 4 + c];
            unsigned h0[8], h1[8];
            e2m1x16_bf16x2_scaled(w0, s0, h0);
            e2m1x16_bf16x2_scaled(w1, s1, h1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const uint8_t* const x = sx + t * 8 * (CH * 2) + b * 128;
                const uint4 xa = *(const uint4*) (x + ((g & 1) << 4)), xb = *(const uint4*) (x + (((g & 1) ^ 1) << 4));
                const unsigned xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                for (int s = 0; s < 4; ++s) mma(acc[t], h0[2 * s], h1[2 * s], h0[2 * s + 1], h1[2 * s + 1], xw[2 * s], xw[2 * s + 1]);
            }
        }
        if (i + 1 == i1 || (i + 1) % nch == 0) {
            finish(i / nch);
            clear();
        }
    }
    cp_wait<0>();
}

}  // namespace basalt::kernels::wgemm::detail
