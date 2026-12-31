// Single-sequence decoder for the released Moon-Beam 1.5 Q4_K_M pack.
#include "models/bailingmoe3/runtime.hpp"
#include "models/glm5next/kernels/kda.hpp"
#include "models/glm5next/kernels/kda_front.hpp"
#include "models/glm5next/kernels/kda_norm.hpp"
#include "kernels/cuda/dequant_blocks.cuh"
#include <math_constants.h>
#include <cublas_v2.h>
#include <stdexcept>
#include "kernels/cuda/native_mmvq_multi.cuh"

namespace basalt::models::bailingmoe3 {
namespace {

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// One warp walks a row. The lane is the index in a 32-element quantization group.
template<int Type>
__device__ __forceinline__ float weight(const uint8_t* row, int i) {
    const int lane = i & 31, g = (i >> 5) & 7;
    if constexpr (Type == 12) {
        const auto* b = row + (i >> 8) * 144;
        int d, m;
        kernels::scale_min_k4(g, b + 4, d, m);
        const int q = (b[16 + 32 * (g >> 1) + lane] >> (4 * (g & 1))) & 15;
        return kernels::h2f(b) * (d * q) - kernels::h2f(b + 2) * m;
    } else if constexpr (Type == 14) {
        const auto* b = row + (i >> 8) * 210;
        const int a = g >> 2;
        const int lo = b[a * 64 + (g & 1) * 32 + lane] >> ((g & 2) * 2);
        const int hi = b[128 + a * 32 + lane] >> ((g & 3) * 2);
        const int q = ((lo & 15) | ((hi & 3) << 4)) - 32;
        return kernels::h2f(b + 208) * int(reinterpret_cast<const int8_t*>(b + 192)[(i & 255) >> 4]) * q;
    } else if constexpr (Type == 6) {
        const auto* b = row + (i >> 5) * 22;
        const int lo = b[6 + (lane & 15)] >> ((lane >> 4) * 4);
        const int hi = (b[2 + (lane >> 3)] >> (lane & 7)) & 1;
        return kernels::h2f(b) * (((lo & 15) | (hi << 4)) - 16);
    } else {
        return reinterpret_cast<const float*>(row)[i];
    }
}

__device__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

template<int Type>
__global__ void matvec(Matrix w, const float* x, float* y, int xs, int ys, const int* ids, int blob) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int batch = blockIdx.y;
    if (row >= w.rows) return;
    const auto* p = w.data + (ids ? ids[batch] : batch) * size_t(blob) + row * w.pitch;
    x += batch * xs;
    float sum = 0;
    for (int i = lane; i < w.cols; i += 32) sum = fmaf(weight<Type>(p, i), x[i], sum);
    sum = warp_sum(sum);
    if (!lane) y[batch * ys + row] = sum;
}

void mv(Matrix w, const float* x, float* y, cudaStream_t s, int batches = 1, int xs = 0, int ys = 0,
        const int* ids = nullptr, int blob = 0) {
    const dim3 blocks((w.rows + 3) / 4, batches);
    if (!blob) blob = w.pitch * w.rows;
    if (w.type == 12) matvec<12><<<blocks,128,0,s>>>(w,x,y,xs,ys,ids,blob);
    else if (w.type == 14) matvec<14><<<blocks,128,0,s>>>(w,x,y,xs,ys,ids,blob);
    else if (w.type == 6) matvec<6><<<blocks,128,0,s>>>(w,x,y,xs,ys,ids,blob);
    else matvec<0><<<blocks,128,0,s>>>(w,x,y,xs,ys,ids,blob);
}

__global__ void embed(Matrix table, int id, float* x, const Step* step) {
    if (step) id=step->token;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = weight<12>(table.data + size_t(id) * table.pitch, i);
}

// 256 threads. All warps participate, including those past the last column.
template<bool Max = false>
__device__ float reduce(float x) {
    __shared__ float tmp[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const float other = __shfl_down_sync(0xffffffffu, x, d);
        x = Max ? fmaxf(x, other) : x + other;
    }
    if (!lane) tmp[warp] = x;
    __syncthreads();
    x = tmp[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) x = Max ? fmaxf(x, tmp[i]) : x + tmp[i];
    __syncthreads();
    return x;
}

__global__ void rms(const float* x, const float* w, float* y, int size) {
    x += blockIdx.x * size;
    y += blockIdx.x * size;
    float sum = 0.f;
    for (int i = threadIdx.x; i < size; i += 256) sum += x[i] * x[i];
    const float inv = rsqrtf(reduce(sum) / size + 1e-6f);
    for (int i = threadIdx.x; i < size; i += 256) y[i] = x[i] * inv * w[i];
}

__global__ void rearrange(Layer l) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kHeads) l.negative_a[i] = -l.a[i];
    l.conv[i] = l.taps[i / (4 * kInner)][4 * (i % kInner) + (i / kInner) % 4];
}

__global__ void advance(float* h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int row = 3 * kInner;
    h[i] = h[i + row];
    h[i + row] = h[i + 2 * row];
    h[i + 2 * row] = h[i + 3 * row];
}

// One warp per output row of a selected expert or an MLA head. Each dot
// reuses the native Q8_1 operators of the one-column kernel.
template<class Format>
__global__ void selected_mv(Matrix w, const kernels::Q81Block* x, float* y, int xs, int ys,
                            const int* ids, int blob) {
    const int batch=blockIdx.y, lane=threadIdx.x&31, row=blockIdx.x*4+threadIdx.x/32;
    const auto* a=reinterpret_cast<const typename Format::Block*>(
        w.data + (ids?ids[batch]:batch)*size_t(blob) + row*w.pitch);
    const int k=Format::kqs(lane);
    x+=batch*xs;
    float sum=0;
    for (int i=lane/Format::T; i<w.cols/Format::DIV; i+=32/Format::T)
        sum += Format::apply(Format::load(a+i,k),x+i*Format::KBY,k);
    sum = warp_sum(sum);
    if (!lane) y[batch*ys+row]=sum;
}

__global__ void pack_queries(const float* src, float* dst) {
    const int i=blockIdx.x*128+threadIdx.x;
    dst[i]=src[blockIdx.x*192+threadIdx.x];
}

void decode_mv(Scratch* t, Matrix w, const float* x, float* y, cudaStream_t s, int batches=1,
               int xs=0, int ys=0, const int* ids=nullptr, int blob=0) {
    if (!w.type || w.rows < 32) {
        mv(w,x,y,s,batches,xs,ys,ids,blob);
        return;
    }
    if (xs==192) {
        pack_queries<<<kHeads,128,0,s>>>(x,t->compact);
        xs=128;
        x=t->compact;
    }
    auto* q=reinterpret_cast<kernels::Q81Block*>(t->q8);
    // Consecutive projections of the same activation share its Q8_1 blocks.
    if (x) kernels::native_quantize_q8_1(x,q,w.cols,xs?batches:1,s);
    if (batches==1) {
        if (w.type==12) kernels::native_q4_k_mmvq(w.data,q,y,w.cols,w.rows,1,s);
        else kernels::native_q6_k_mmvq(w.data,q,y,w.cols,w.rows,1,s);
        return;
    }
    if (!blob) blob=w.pitch*w.rows;
    const dim3 grid(w.rows/4,batches);
    if (w.type==12)
        selected_mv<kernels::Q4KTraits><<<grid,128,0,s>>>(w,q,y,xs/32,ys,ids,blob);
    else if (w.type==14)
        selected_mv<kernels::Q6KTraits><<<grid,128,0,s>>>(w,q,y,xs/32,ys,ids,blob);
    else selected_mv<kernels::SmallTraits<kernels::Q50Block,4>><<<grid,128,0,s>>>(w,q,y,xs/32,ys,ids,blob);
}

__global__ void partial_values(const float* scores, const __half* cache, float* parts, int n) {
    const int i=threadIdx.x, h=blockIdx.y;
    float a=0, b=0;
    for(int j=blockIdx.x; j<n; j+=gridDim.x) {
        const float w=scores[h*n+j];
        a=fmaf(w,__half2float(cache[j*kKv+i]),a);
        b=fmaf(w,__half2float(cache[j*kKv+256+i]),b);
    }
    float* dst=parts+(h*gridDim.x+blockIdx.x)*512;
    dst[i]=a;
    dst[256+i]=b;
}
__global__ void combine_values(const float* parts, float* result, int count) {
    const int i=blockIdx.x*256+threadIdx.x;
    float sum=0;
    for (int j=0;j<count;++j) sum+=parts[(i/512*count+j)*512+i%512];
    result[i]=sum;
}
void recurrent(const Layer& l, Scratch* t, cudaStream_t s) {
    float* last = l.history + 9 * kInner;
    decode_mv(t,l.q,t->norm,last,s);
    decode_mv(t,l.k,nullptr,last + kInner,s);
    decode_mv(t,l.v,nullptr,last + 2*kInner,s);
    decode_mv(t,l.decay,nullptr,t->decay,s);
    decode_mv(t,l.beta,t->norm,t->beta,s);
    decode_mv(t,l.z,nullptr,t->z,s);
    glm5next::kda_front_rows(l.history,l.conv,t->decay,l.dt,l.negative_a,t->beta,t->fronts,1,kHeads,128,s);
    advance<<<24,256,0,s>>>(l.history);
    glm5next::kda_scan(l.state,t->fronts,t->out,1,kHeads,128,128,s);
    glm5next::kda_norm(t->out,t->z,l.o_norm,t->in,kHeads,128,1e-6f,s);
}

__global__ void rope_cache(const float* q, const float* kv, float* query, __half* cache, int pos, const Step* step=nullptr) {
    if (step) {
        pos=step->pos;
        cache+=pos*kKv;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 512) cache[i] = __float2half(kv[i]);
    const int head = i / 32, pair = i % 32;
    const float* x = head == kHeads ? kv + 512 : q + head * 192 + 128;
    const float angle = pos * powf(6000000.f, -pair / 32.f);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const int a = 2 * pair, b = a + 1;
    const float u = x[a] * cs - x[b] * sn, v = x[a] * sn + x[b] * cs;
    if (head == kHeads) {
        cache[512 + a] = __float2half(u);
        cache[512 + b] = __float2half(v);
    } else {
        query[head * kKv + 512 + a] = u;
        query[head * kKv + 512 + b] = v;
    }
}

__global__ void similarities(const float* query, const __half* cache, float* scores, int n) {
    const int h = blockIdx.y, t = blockIdx.x;
    float dot = 0;
    for (int i = threadIdx.x; i < kKv; i += 256)
        dot = fmaf(query[h * kKv + i], __half2float(cache[t * kKv + i]), dot);
    const float result = reduce(dot) * rsqrtf(192.f);
    if (!threadIdx.x) scores[h * n + t] = result;
}

__global__ void softmax(float* scores, int n) {
    scores += blockIdx.x * n;
    float mx = -CUDART_INF_F;
    for (int i = threadIdx.x; i < n; i += 256) mx = fmaxf(mx,scores[i]);
    mx = reduce<true>(mx);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) sum += (scores[i] = expf(scores[i] - mx));
    sum = reduce(sum);
    for (int i = threadIdx.x; i < n; i += 256) scores[i] /= sum;
}

__global__ void attend(const float* scores, const __half* cache, float* value, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, head = blockIdx.y;
    float sum = 0;
    for (int j = 0; j < n; ++j) sum = fmaf(scores[head*n+j],__half2float(cache[j*kKv+i]),sum);
    value[head * 512 + i] = sum;
}

__global__ void gate_heads(float* x, const float* gates) {
    x[blockIdx.x * 128 + threadIdx.x] *= sigmoid(gates[blockIdx.x]);
}

__global__ void half_query(const float* src, __half* dst) {
    const int i = blockIdx.x*256+threadIdx.x;
    dst[i]=__float2half(src[i]);
}
__global__ void float_result(const __half* src, float* dst) {
    const int i = blockIdx.x*256+threadIdx.x;
    dst[i]=__half2float(src[i]);
}
__global__ void masked_scores(__half* values, const Step* step, int cap) {
    const int len=step->pos+1;
    values+=blockIdx.x*cap;
    float mx=-CUDART_INF_F;
    for(int i=threadIdx.x;i<len;i+=256) mx=fmaxf(mx,__half2float(values[i]));
    mx=reduce<true>(mx);
    float sum=0;
    for(int i=threadIdx.x;i<len;i+=256) sum+=expf(__half2float(values[i])-mx);
    float inv=1.f/reduce(sum);
    for(int i=threadIdx.x;i<cap;i+=256)
        values[i]=__float2half(i<len ? expf(__half2float(values[i])-mx)*inv : 0.f);
}
void graph_attention(Scratch* t, __half* cache, __half* scores, int cap, cublasHandle_t blas, cudaStream_t s) {
    auto* q=reinterpret_cast<__half*>(t->partial);
    auto* v=q+kHeads*kKv;
    const float zero=0,one=1,scale=1.f/std::sqrt(192.f);
    half_query<<<kHeads*kKv/256,256,0,s>>>(t->query,q);
    if (cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,cap,kHeads,kKv,&scale,
          cache,CUDA_R_16F,kKv,q,CUDA_R_16F,kKv,&zero,scores,CUDA_R_16F,cap,
          CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("attention score GEMM failed");
    masked_scores<<<kHeads,256,0,s>>>(scores,&t->step,cap);
    if (cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,512,kHeads,cap,&one,
          cache,CUDA_R_16F,kKv,scores,CUDA_R_16F,cap,&zero,v,CUDA_R_16F,512,
          CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("attention value GEMM failed");
    float_result<<<kHeads*512/256,256,0,s>>>(v,t->value);
}

void latent(const Layer& l, Scratch* t, float* scores, int pos, cudaStream_t s, void* blas) {
    decode_mv(t,l.qa,t->norm,t->qa,s);
    rms<<<1,256,0,s>>>(t->qa,l.qa_norm,t->qa,256);
    decode_mv(t,l.qb,t->qa,t->qb,s);
    decode_mv(t,l.kva,t->norm,t->kv,s);
    rms<<<1,256,0,s>>>(t->kv,l.kva_norm,t->kv,512);
    decode_mv(t,l.kb,t->qb,t->query,s,kHeads,192,kKv);
    auto* cache = reinterpret_cast<__half*>(l.cache);
    if (blas) {
        rope_cache<<<kHeads+1,32,0,s>>>(t->qb,t->kv,t->query,cache,0,&t->step);
        graph_attention(t,cache,reinterpret_cast<__half*>(scores),pos,static_cast<cublasHandle_t>(blas),s);
    } else {
        rope_cache<<<kHeads+1,32,0,s>>>(t->qb,t->kv,t->query,cache + pos*kKv,pos);
        const int n = pos + 1;
        similarities<<<dim3(n,kHeads),256,0,s>>>(t->query,cache,scores,n);
        softmax<<<kHeads,256,0,s>>>(scores,n);
        const int split = std::min(64,(n+31)/32);
        if (split==1) attend<<<dim3(4,kHeads),128,0,s>>>(scores,cache,t->value,n);
        else {
            partial_values<<<dim3(split,kHeads),256,0,s>>>(scores,cache,t->partial,n);
            combine_values<<<32,256,0,s>>>(t->partial,t->value,split);
        }
    }
    decode_mv(t,l.vb,t->value,t->in,s,kHeads,512,128);
    decode_mv(t,l.head_gate,t->norm,t->beta,s);
    gate_heads<<<kHeads,128,0,s>>>(t->in,t->beta);
}

// Bias only decides membership. The mixture uses unmodified sigmoid scores.
__global__ void route(const float* logits, const float* bias, int* ids, float* weights) {
    logits += blockIdx.x * kExperts;
    ids += blockIdx.x * kUsed;
    weights += blockIdx.x * kUsed;
    __shared__ float ranked[128], raw[128], groups[8];
    __shared__ int mask;
    const int i = threadIdx.x;
    raw[i] = sigmoid(logits[i]);
    ranked[i] = raw[i] + bias[i];
    __syncthreads();
    if (i < 8) {
        float a = -CUDART_INF_F, b = -CUDART_INF_F;
        for (int j = 0; j < 16; ++j) {
            const float v = ranked[16*i+j];
            b = fmaxf(b,fminf(a,v));
            a = fmaxf(a,v);
        }
        groups[i] = a + b;
    }
    __syncthreads();
    if (i == 0) {
        int take = 0;
        for (int k = 0; k < 4; ++k) {
            int best = 0;
            for (int j = 1; j < 8; ++j) if (groups[j] > groups[best]) best = j;
            take |= 1 << best;
            groups[best] = -CUDART_INF_F;
        }
        mask = take;
    }
    __syncthreads();
    if (!(mask & (1 << (i / 16)))) ranked[i] = -CUDART_INF_F;
    __syncthreads();
    if (i >= 32) return;
    float total = 0;
    for (int k = 0; k < kUsed; ++k) {
        int best = i;
        for (int j = i + 32; j < 128; j += 32) if (ranked[j] > ranked[best]) best = j;
        float val = ranked[best];
        for (int d = 16; d; d >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu,val,d);
            const int id = __shfl_xor_sync(0xffffffffu,best,d);
            if (v > val || (v == val && id < best)) { val = v; best = id; }
        }
        total += raw[best];
        if (!i) {
            ids[k] = best;
            weights[k] = raw[best];
            ranked[best] = -CUDART_INF_F;
        }
        __syncwarp();
    }
    if (i < kUsed) weights[i] *= 2.5f / (total + 1e-20f);
}

__global__ void swiglu(float* gate, const float* up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    gate[i] *= sigmoid(gate[i]) * up[i];
}

__global__ void residual(float* x, const float* delta, const float* expert = nullptr, const float* weights = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float y = delta[i];
    if (expert) {
        for (int j = 0; j < kUsed; ++j) y = fmaf(expert[j*kWidth+i],weights[j],y);
    }
    x[i] += y;
}

void mlp(const Layer& l, Scratch* t, cudaStream_t s) {
    decode_mv(t,l.gate,t->norm,t->gate,s);
    decode_mv(t,l.up,nullptr,t->up,s);
    swiglu<<<l.gate.rows/256,256,0,s>>>(t->gate,t->up);
    decode_mv(t,l.down,t->gate,t->delta,s);
    if (!l.experts) {
        residual<<<6,256,0,s>>>(t->x,t->delta);
        return;
    }
    decode_mv(t,l.router,t->norm,t->scores,s);
    route<<<1,128,0,s>>>(t->scores,l.bias,t->ids,t->weights);
    Matrix gu{l.experts,12,kWidth,kHidden,kGateBytes/kHidden};
    decode_mv(t,gu,t->norm,t->gate,s,kUsed,0,kHidden,t->ids,l.blob);
    gu.data += kGateBytes;
    decode_mv(t,gu,nullptr,t->up,s,kUsed,0,kHidden,t->ids,l.blob);
    swiglu<<<16,256,0,s>>>(t->gate,t->up);
    Matrix down{l.experts+2*kGateBytes,l.down_type,kHidden,kWidth,(l.blob-2*kGateBytes)/kWidth};
    decode_mv(t,down,t->gate,t->expert,s,kUsed,kHidden,kWidth,t->ids,l.blob);
    residual<<<6,256,0,s>>>(t->x,t->delta,t->expert,t->weights);
}

}  // namespace

void prepare_kda(const Layer& l, cudaStream_t s) {
    rearrange<<<kConv/256,256,0,s>>>(l);
}

void forward(const Network& net, int token, int pos, bool head, cudaStream_t s) {
    Scratch* t = net.tmp;
    embed<<<6,256,0,s>>>(net.embedding,token,t->x,token<0 ? &t->step : nullptr);
    for (const Layer& l : net.layers) {
        rms<<<1,256,0,s>>>(t->x,l.attn_norm,t->norm,kWidth);
        if (l.cache) latent(l,t,net.attention,pos,s,token<0 ? net.blas : nullptr);
        else recurrent(l,t,s);
        decode_mv(t,l.output,t->in,t->delta,s);
        residual<<<6,256,0,s>>>(t->x,t->delta);
        rms<<<1,256,0,s>>>(t->x,l.ffn_norm,t->norm,kWidth);
        mlp(l,t,s);
    }
    if (head) {
        rms<<<1,256,0,s>>>(t->x,net.final_norm,t->norm,kWidth);
        decode_mv(t,net.classifier,t->norm,t->logits,s);
    }
}

}  // namespace basalt::models::bailingmoe3

#include "models/bailingmoe3/prompt.cuh"
