// src/kernels/cuda/gdn_split_sm89.cuh - split GDN recurrence without clusters.
// Included inside namespace basalt::kernels { namespace { ... } } in gdn_window.cu.
#pragma once

template<int NJ, int MAXT>
struct RecSplitSm89Smem {
    float g[MAXT], b[MAXT];
    union {
        uint4 wab[2][32 * NJ];
        struct {
            float qn[MAXT][S];
            float kn[MAXT][S];
            float v[MAXT][32];
            float red_kv[2][RG][32];
            float red_o[2][RG][32];
            float part[2][MAXT][RG];
        } rec;
    };
};

__device__ __forceinline__ void cp_async4_split(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_wait_split() {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// conv1d + SiLU reading raw channel history from shared memory to avoid dynamic register indexing.
__device__ __forceinline__ float conv_silu_sm89(const float (&hist)[3], const float (&w)[4],
                                                const float* xs, int stride, int t,
                                                bool is_tree, const int32_t* par) {
    float v0, v1, v2;
    if (is_tree) {
        const int p1 = par[t];
        const int p2 = p1 >= 0 ? par[p1] : -1;
        const int p3 = p2 >= 0 ? par[p2] : -1;
        v2 = p1 >= 0 ? xs[p1 * stride] : hist[2];
        v1 = p2 >= 0 ? xs[p2 * stride] : (p1 >= 0 ? hist[2] : hist[1]);
        v0 = p3 >= 0 ? xs[p3 * stride] : (p2 >= 0 ? hist[2] : (p1 >= 0 ? hist[1] : hist[0]));
    } else {
        v0 = t < 3 ? hist[t] : xs[(t - 3) * stride];
        v1 = t + 1 < 3 ? hist[t + 1] : xs[(t - 2) * stride];
        v2 = t + 2 < 3 ? hist[t + 2] : xs[(t - 1) * stride];
    }
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xs[t * stride] * w[3];
    return sum / (1.0f + __expf(-sum));
}

template<int MAXT, int NJ>
__device__ __forceinline__ void rec_split_sm89_body(const DecRecArgs& a, int T, int head, int rank,
                                                    RecSplitSm89Smem<NJ, MAXT>& sm) {
    const int tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    stamp(a, 0);
    const int col = rank * 32 + lane;
    const HeadMap hm = head_map(a, head);
    const int qh = hm.qh, gh = hm.gh;
    const int qk = S * a.h_k;
    const int value_dim = S * hm.nvl;
    const int C = a.C, CL = hm.cl;
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + gh * S + col;
    const int lcq = hm.lq * S + tid, lck = hm.nkl * S + hm.lq * S + tid, lcv = 2 * hm.nkl * S + head * S + col;

    // Phase 1: gate weights and alpha/beta per warp.
    for (int i = tid; i < 2 * 32 * NJ; i += S) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     ::"r"((uint32_t) __cvta_generic_to_shared(&sm.wab[r][k])), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    stamp(a, 1);
    if (a.early_trigger) pdl_launch_dependents();
    {
        const float dt = a.dt[gh], sa = a.ssm_a[gh];
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int t = rg; t < T; t += RG) {
            float al, be;
            ab_pair<NJ>(a, sm.wab, t, lane, dt, sa, al, be);
            if (lane == 0) { sm.g[t] = al; sm.b[t] = be; }
        }
    }
    pdl_wait();
    // Wait until every warp finishes reading sm.wab before reusing the union storage.
    __syncthreads();
    stamp(a, 2);

    // Phase 2: stage raw projections in shared memory, run conv1d + SiLU + q/k L2 norm before loading state.
    for (int t = 0; t < T; ++t) {
        cp_async4_split(&sm.rec.qn[t][tid], a.qkv + (size_t) t * CL + lcq);
        cp_async4_split(&sm.rec.kn[t][tid], a.qkv + (size_t) t * CL + lck);
        if (rg == 1) cp_async4_split(&sm.rec.v[t][lane], a.qkv + (size_t) t * CL + lcv);
    }
    cp_async_wait_split();
    stamp(a, 3);
    if (a.qkv_out != nullptr) {
        const bool own_qk = rank == 0 && head < hm.nkl;
        for (int t = 0; t < T; ++t) {
            if (own_qk) {
                a.qkv_out[(size_t) t * C + cq] = sm.rec.qn[t][tid];
                a.qkv_out[(size_t) t * C + ck] = sm.rec.kn[t][tid];
            }
            if (rg == 1) a.qkv_out[(size_t) t * C + cv] = sm.rec.v[t][lane];
        }
    }

    const bool is_tree = a.tree_parent != nullptr;
    if (rg == 1) {
        float wv[4], hv[3], yv[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            yv[t] = conv_silu_sm89(hv, wv, &sm.rec.v[0][lane], 32, t, is_tree, a.tree_parent);
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            sm.rec.v[t][lane] = yv[t];
            a.h[(size_t) t * C + cv] = yv[t];
        }
    }
    {
        float wq[4], wk[4], hq[3], hk[3], yq[MAXT], yk[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            yq[t] = conv_silu_sm89(hq, wq, &sm.rec.qn[0][tid], S, t, is_tree, a.tree_parent);
            yk[t] = conv_silu_sm89(hk, wk, &sm.rec.kn[0][tid], S, t, is_tree, a.tree_parent);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) { sm.rec.part[0][t][rg] = sq; sm.rec.part[1][t][rg] = sk; }
        }
        __syncthreads();
        const bool write_qk = rank == 0 && head < hm.nkl;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.rec.part[0][t][0] + sm.rec.part[0][t][1] + sm.rec.part[0][t][2] + sm.rec.part[0][t][3];
            const float ssk = sm.rec.part[1][t][0] + sm.rec.part[1][t][1] + sm.rec.part[1][t][2] + sm.rec.part[1][t][3];
            yq[t] *= rsqrtf(ssq + a.eps);
            yk[t] *= rsqrtf(ssk + a.eps);
            sm.rec.qn[t][tid] = yq[t];
            sm.rec.kn[t][tid] = yk[t];
            if (write_qk) {
                a.h[(size_t) t * C + cq] = yq[t];
                a.h[(size_t) t * C + ck] = yk[t];
            }
        }
        if (tid < T) {
            if (rank == 0) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
            if (rank == 1) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
        }
    }

    // Load recurrent state after conv/norm temporaries leave scope.
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    stamp(a, 4);
    __syncthreads();
    stamp(a, 5);

    // Phase 3: recurrence.
    float* out = a.o + head * S + col;
    if (is_tree) {
        const auto dot128 = [&](const float* x, const float* y) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc = fmaf(x[lane + 32 * k], y[lane + 32 * k], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            return acc;
        };
        for (int t = 0; t < T; ++t) {
            float kv = 0.0f, o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                kv = fmaf(s[r], sm.rec.kn[t][rg * RPG + r], kv);
                o = fmaf(s[r], sm.rec.qn[t][rg * RPG + r], o);
            }
            sm.rec.red_kv[0][rg][lane] = kv;
            sm.rec.red_o[0][rg][lane] = o;
            __syncthreads();
            if (rg == 0) {
                const int p = a.tree_parent[t];
                const float gp = p >= 0 ? sm.rec.part[0][p][0] : 0.0f;
                const float gt = gp + sm.g[t];
                if (lane == 0) sm.rec.part[0][t][0] = gt;
                const float exp_g = __expf(sm.g[t]);
                const float exp_gp = p >= 0 ? __expf(gp) : 1.0f;
                const float kv_base = sm.rec.red_kv[0][0][lane] + sm.rec.red_kv[0][1][lane] +
                                      sm.rec.red_kv[0][2][lane] + sm.rec.red_kv[0][3][lane];
                const float o_base = sm.rec.red_o[0][0][lane] + sm.rec.red_o[0][1][lane] +
                                     sm.rec.red_o[0][2][lane] + sm.rec.red_o[0][3][lane];
                float kv_col = exp_gp * kv_base;
                float o_col = exp_gp * o_base;
                for (int u = p; u >= 0; u = a.tree_parent[u]) {
                    const float dec = __expf(gp - sm.rec.part[0][u][0]);
                    const float kk = dot128(sm.rec.kn[u], sm.rec.kn[t]);
                    const float kq = dot128(sm.rec.kn[u], sm.rec.qn[t]);
                    const float du = dec * sm.rec.v[u][lane];
                    kv_col = fmaf(kk, du, kv_col);
                    o_col = fmaf(kq, du, o_col);
                }
                const float dt_val = (sm.rec.v[t][lane] - exp_g * kv_col) * sm.b[t];
                sm.rec.v[t][lane] = dt_val;
                o_col = fmaf(dot128(sm.rec.kn[t], sm.rec.qn[t]), dt_val, exp_g * o_col);
                out[(size_t) t * value_dim] = o_col * rsqrtf((float) S);
            }
            __syncthreads();
        }
    } else {
        // Double-buffered reductions publish row t's outputs at row t + 1's barrier.
        for (int t = 0; t < T; ++t) {
            const int u = t & 1;
            const float g = __expf(sm.g[t]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.rec.kn[t][rg * RPG + r], kv);
            sm.rec.red_kv[u][rg][lane] = kv;
            __syncthreads();
            if (rg == 0 && t > 0) {
                out[(size_t) (t - 1) * value_dim] = (sm.rec.red_o[u ^ 1][0][lane] + sm.rec.red_o[u ^ 1][1][lane] +
                                                     sm.rec.red_o[u ^ 1][2][lane] + sm.rec.red_o[u ^ 1][3][lane]) *
                                                    rsqrtf((float) S);
            }
            const float kv_col = sm.rec.red_kv[u][0][lane] + sm.rec.red_kv[u][1][lane] +
                                 sm.rec.red_kv[u][2][lane] + sm.rec.red_kv[u][3][lane];
            const float delta = (sm.rec.v[t][lane] - g * kv_col) * sm.b[t];
            float o = 0.0f;
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = fmaf(g, s[r], sm.rec.kn[t][rg * RPG + r] * delta);
                o = fmaf(s[r], sm.rec.qn[t][rg * RPG + r], o);
            }
            sm.rec.red_o[u][rg][lane] = o;
        }
        __syncthreads();
        if (rg == 0) {
            const int u = (T - 1) & 1;
            out[(size_t) (T - 1) * value_dim] = (sm.rec.red_o[u][0][lane] + sm.rec.red_o[u][1][lane] +
                                                 sm.rec.red_o[u][2][lane] + sm.rec.red_o[u][3][lane]) *
                                                rsqrtf((float) S);
        }
    }
    stamp(a, 6);
    if (a.single_in_place && T == 1) {
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int r = 0; r < RPG; ++r) sb[r * row_stride] = s[r];
    }
}

template<int MAXT, int NJ>
__global__ void __launch_bounds__(S, 4) rec_split_kernel(const DecRecArgs a, int T) {
    __shared__ RecSplitSm89Smem<NJ, MAXT> sm;
    rec_split_sm89_body<MAXT, NJ>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm);
}

template<int NJ>
__global__ void __launch_bounds__(S, 2) rec_tree32_split_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<RecSplitSm89Smem<NJ, 32>*>(dyn_smem);
    rec_split_sm89_body<32, NJ>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm);
}
