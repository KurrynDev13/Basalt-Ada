// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// Each warp loads activations for two row tiles and uses the same weight fragments across up to
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order.
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
// below sm_90 there are no tensor copies: plain loads bring the weights, and SwiGLU pairs above 8 columns take
// smaller blocks
constexpr bool kTM = BASALT_CUDA_CC >= 90;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, kTM>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, kTM>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, kTM>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, kTM>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// With tensor copies, above 8 columns the warp owns matching gate and up tiles. At 17..32 columns one pair per warp
// keeps eight warps working on the 128-row line. The other paired widths use two pairs per warp.
// Short windows through 8 columns split the line across two 64-row blocks.
const Kernel& nvfp4_swiglu_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, kTM>();
    if constexpr (kTM) {
        constexpr int pair_tiles = 4, pair_stages = 2;
        static const Kernel k2 = make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, kTM>(),
                            k4 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, kTM>(),
                            k8 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, kTM>();
        return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
    } else {
        // Without paired warps the up rows go through shared memory (xchg), and 128 rows of them do not fit
        // beside the stages.
        static const Kernel k2 = make_kernel<F, 64, 2, CH, ST, 2, MW>(),
                            k4 = make_kernel<F, 32, 2, CH, ST, 4, MW>(),
                            k8 = make_kernel<F, 64, 2, CH, ST, 4, MW, 2>();
        return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
    }
}

#if BASALT_CUDA_CC < 90
// No tensor copies here: each block reads an even run of a matrix's 128-row lines, a line shares its
// scale bytes across its runs, and the runs of one line add their partials through the workspace in a
// fixed ticket order, so a column's bits are the same at any T (window_gemm_sm89.cuh).
namespace {
template <int RS, int NM, int NT, int CS> Kernel ada_kernel() {
    using C = AdaCfg<RS, NM, NT, CS>;
    Kernel k;
    k.fn = wgemm_ada_kernel<RS, NM, NT, CS>;
    k.threads = C::kThreads, k.smem = C::kSmem, k.rs = RS, k.ch = C::CH, k.nm = NM;
    return k;
}
}  // namespace

const Kernel& nvfp4_ada(bool pair, bool wide, int T) {
    static const Kernel p1 = ada_kernel<64, 2, 1, 1>(), p2 = ada_kernel<64, 2, 2, 1>(), p4 = ada_kernel<64, 2, 4, 1>();
    static const Kernel s1 = ada_kernel<64, 1, 1, 1>(), s2 = ada_kernel<64, 1, 2, 1>(), s4 = ada_kernel<64, 1, 2, 2>(), w4 = ada_kernel<128, 1, 4, 1>();
    if (pair) return T > 16 ? p4 : T > 8 ? p2 : p1;
    return T > 16 ? (wide ? w4 : s4) : T > 8 ? s2 : s1;
}
#endif

}  // namespace basalt::kernels::wgemm::detail
