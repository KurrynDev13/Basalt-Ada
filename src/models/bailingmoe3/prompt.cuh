// Layer-major prompt pass. The state and FP16 latent cache have the decode layout.
#pragma once
#include "basalt/prefill/moe_mmq.hpp"
#include <cublas_v2.h>
#include <stdexcept>
#include <memory>
#include <algorithm>

namespace basalt::models::bailingmoe3 {
namespace mmq = basalt::prefill::mmq;
namespace {
constexpr int B = kChunk, E = kWidth, D = kInner, H = kHeads, P = kUsed;
constexpr int kScores = 8*1024*1024;
constexpr int kMat = H*512*128;

struct PromptStorage {
    alignas(256) uint8_t workspace[4*1024*1024];
    int tokens[B], ident[B*P], span[2];
    alignas(256) float x[B*E], norm[B*E], delta[B*E], head[B*D], gates[B*H];
    uint8_t quant[B*P*E*9/8+32768];
    union {
        struct {
            // The scan starts after the front and the history copy consume ext.
            float ext[(B+3)*3*D], decay[B*D], front[B*(4*D+2*H)];
        } rec;
        struct {
            union {
                struct {
                    float qa[B*256], qb[B*H*192], kv[B*kKv];
                    __half qsrc[B*H*192];
                } projected;
                __half scores[kScores];
            };
            __half query[B*H*kKv], latent[B*H*512], result[B*D];
        } mla;
        struct {
            // The shared projection dies before routing. The expert down
            // projection reads quant, so its rows may reuse the gate/up buffer.
            union {
                struct { float gate[B*4608], up[B*4608]; } shared;
                float gu[B*P*1024], routed[B*P*E];
            };
            float router[B*kExperts], weights[B*P];
            int ids[B*P], token[B*P], pair[B*P], bounds[129], next[128];
            const void* gu_ptr[128];
            const void* down_ptr[128];
        } ff;
    };
    // K and V expansions run in stream order and share this one matrix.
    __half expansion[kMat];
};

void gpu_ok(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void blas_ok(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("prompt GEMM failed: " + std::to_string(int(e)));
}

__global__ void setup_prompt(Matrix w, const int* ids, float* x, int* bounds, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 2) bounds[i] = i*n;
    x[blockIdx.y*E+i] = weight<12>(w.data + size_t(ids[blockIdx.y])*w.pitch,i);
}

template<int Q>
__global__ void unpack_head(Matrix w, __half* out) {
    const int i = blockIdx.x*256 + threadIdx.x;
    out[i] = __float2half(weight<Q>(w.data+(i/w.cols)*w.pitch,i%w.cols));
}

__global__ void prompt_residual(float* x, const float* dx, const float* ex, const float* factors) {
    const int i = blockIdx.x*256+threadIdx.x;
    float v = dx[i];
    if (ex) {
        const int base = (i/E)*P;
#pragma unroll
        for (int j=0; j<P; ++j) v = fmaf(ex[(base+j)*E+i%E],factors[base+j],v);
    }
    x[i] += v;
}

__global__ void split_kv(float* kv, const float* w) {
    float* x = kv + blockIdx.x*kKv;
    const int i = threadIdx.x;
    float a = x[i], b = x[i+256];
    const float inv = rsqrtf(reduce(a*a+b*b)/512.f+1e-6f);
    x[i] = a*inv*w[i];
    x[i+256] = b*inv*w[i+256];
}

__global__ void to_half(const float* in, __half* out) {
    const int i = blockIdx.x*256+threadIdx.x;
    out[i] = __float2half(in[i]);
}

__global__ void prompt_rope(const float* qb, const float* kv, __half* q, __half* cache, int pos) {
    const int row = blockIdx.x, h = threadIdx.x/32, pair = threadIdx.x%32;
    qb += row*H*192;
    kv += row*kKv;
    cache += (pos+row)*kKv;
    if (threadIdx.x < 512) cache[threadIdx.x] = __float2half(kv[threadIdx.x]);
    const float* x = h == H ? kv+512 : qb+h*192+128;
    __half* dst = h == H ? cache+512 : q+(row*H+h)*kKv+512;
    float sn,cs;
    sincosf((pos+row)*powf(6000000.f,-pair/32.f),&sn,&cs);
    dst[2*pair] = __float2half(x[2*pair]*cs - x[2*pair+1]*sn);
    dst[2*pair+1] = __float2half(x[2*pair]*sn + x[2*pair+1]*cs);
}

__global__ void causal(__half* score, int pitch, int pos) {
    score += blockIdx.x*pitch;
    const int end = pos + blockIdx.x/H + 1;
    float mx = -CUDART_INF_F;
    for (int i=threadIdx.x; i<end; i+=256) mx = fmaxf(mx,__half2float(score[i]));
    mx = reduce<true>(mx);
    float sum = 0;
    for (int i=threadIdx.x; i<end; i+=256) sum += expf(__half2float(score[i])-mx);
    const float inv = 1.f/reduce(sum);
    for (int i=threadIdx.x; i<pitch; i+=256)
        score[i] = __float2half(i<end ? expf(__half2float(score[i])-mx)*inv : 0.f);
}

__global__ void output_gate(const __half* x, const float* gate, float* out) {
    const int i = blockIdx.x*256+threadIdx.x;
    out[i] = __half2float(x[i])*sigmoid(gate[i/128]);
}

__global__ void group_pairs(PromptStorage* t, int pairs, const uint8_t* base, int stride) {
    auto& f = t->ff;
    const int j = threadIdx.x;
    __shared__ int counts[128];
    if (j < 128) {
        f.gu_ptr[j] = base + j*stride;
        f.down_ptr[j] = base + j*stride + 2*kGateBytes;
        counts[j] = 0;
    }
    __syncthreads();
    for (int i=j; i<pairs; i+=256) atomicAdd(&counts[f.ids[i]],1);
    __syncthreads();
    if (j < 128) {
        int offset=0;
        for (int i=0; i<j; ++i) offset += counts[i];
        f.bounds[j] = f.next[j] = offset;
        if (!j) f.bounds[128] = pairs;
    }
    __syncthreads();
    for (int i=j; i<pairs; i+=256) {
        const int at = atomicAdd(&f.next[f.ids[i]],1);
        f.token[at] = i/P;
        f.pair[at] = i;
    }
}
}  // namespace

class Prompt {
public:
    cudaStream_t s;
    PromptStorage* t = nullptr;
    mmq::Context mm;
    cublasHandle_t blas = nullptr;
    int rows = 0;
    explicit Prompt(cudaStream_t stream) : s(stream) {}
    ~Prompt() {
        if (blas) cublasDestroy(blas);
        if (t) cudaFree(t);
    }

    void init(const Network& net) {
        if (!mmq::built() || !mm.reserve_fixup()) throw std::runtime_error("MMQ prompt support required");
        gpu_ok(cudaMalloc(&t,sizeof(PromptStorage)));
        blas_ok(cublasCreate(&blas));
        blas_ok(cublasSetStream(blas,s));
        blas_ok(cublasSetWorkspace(blas,t->workspace,sizeof(t->workspace)));
        mmq::iota(t->ident,B*P,s);
        for (int type : {12,14}) {
            for (int n : {16,256,512,576,1024,1536,2048,3072,4608}) {
                if (!mmq::fits(type,n)) throw std::runtime_error("MMQ tile unavailable");
                mmq::load(type,n);
            }
        }
        for (const auto& l : net.layers) {
            if (l.cache && l.vb.type!=12) throw std::runtime_error("Q4_K V expansion required");
        }
        gpu_ok(cudaGetLastError());
        gpu_ok(cudaStreamSynchronize(s));
    }

    void project(Matrix w, const float* x, float* y, int pitch=0) {
        mmq::quantize(x,nullptr,t->quant,w.type,w.cols,w.cols,rows,s);
        mmq::Product p;
        p.w=w.data; p.type=w.type; p.w_rows=w.rows; p.w_cols=w.cols;
        p.expert_bytes=w.rows*w.pitch; p.n=1; p.xq=t->quant; p.bounds=t->span;
        p.ids=t->ident; p.total_rows=rows; p.max_rows=rows;
        p.dst=y; p.ld_dst=pitch ? pitch : w.rows;
        mm.run(p,s);
    }

    void recurrent_rows(const Layer& l) {
        auto& a = t->rec;
        constexpr int W = 3*D;
        gpu_ok(cudaMemcpyAsync(a.ext,l.history,3*W*sizeof(float),cudaMemcpyDeviceToDevice,s));
        float* tail=a.ext+3*W;
        project(l.q,t->norm,tail,W);
        project(l.k,t->norm,tail+D,W);
        project(l.v,t->norm,tail+2*D,W);
        project(l.decay,t->norm,a.decay);
        project(l.beta,t->norm,t->gates);
        glm5next::kda_front_rows(a.ext,l.conv,a.decay,l.dt,l.negative_a,t->gates,a.front,rows,H,128,s);
        gpu_ok(cudaMemcpyAsync(l.history,a.ext+rows*W,3*W*sizeof(float),cudaMemcpyDeviceToDevice,s));
        float* y=a.ext;
        float* z=y+rows*D;
        project(l.z,t->norm,z);
        glm5next::kda_scan(l.state,a.front,y,rows,H,128,128,s);
        glm5next::kda_norm(y,z,l.o_norm,t->head,rows*H,128,1e-6f,s);
    }

    void latent_rows(const Layer& l, int pos) {
        auto& a=t->mla;
        const float one=1, zero=0, scale=1.f/std::sqrt(192.f);
        project(l.qa,t->norm,a.projected.qa);
        rms<<<rows,256,0,s>>>(a.projected.qa,l.qa_norm,a.projected.qa,256);
        project(l.qb,a.projected.qa,a.projected.qb);
        project(l.kva,t->norm,a.projected.kv);
        split_kv<<<rows,256,0,s>>>(a.projected.kv,l.kva_norm);
        project(l.head_gate,t->norm,t->gates);
        to_half<<<rows*H*192/256,256,0,s>>>(a.projected.qb,a.projected.qsrc);
        unpack_head<6><<<kMat/256,256,0,s>>>(l.kb,t->expansion);
        blas_ok(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,512,rows,128,&one,
            t->expansion,CUDA_R_16F,128,512*128,a.projected.qsrc,CUDA_R_16F,H*192,192,&zero,
            a.query,CUDA_R_16F,H*kKv,kKv,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        auto* cache=reinterpret_cast<__half*>(l.cache);
        prompt_rope<<<rows,(H+1)*32,0,s>>>(a.projected.qb,a.projected.kv,a.query,cache,pos);
        const int step = std::max(1,(kScores/(H*(pos+rows))/32)*32);
        for (int r=0; r<rows; r+=step) {
            const int count = std::min(rows-r,step), n=pos+r+count;
            blas_ok(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,count*H,kKv,&scale,
                cache,CUDA_R_16F,kKv,a.query+r*H*kKv,CUDA_R_16F,kKv,&zero,
                a.scores,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            causal<<<count*H,256,0,s>>>(a.scores,n,pos+r);
            blas_ok(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,512,count*H,n,&one,
                cache,CUDA_R_16F,kKv,a.scores,CUDA_R_16F,n,&zero,
                a.latent+r*H*512,CUDA_R_16F,512,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        unpack_head<12><<<kMat/256,256,0,s>>>(l.vb,t->expansion);
        blas_ok(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,128,rows,512,&one,
            t->expansion,CUDA_R_16F,512,128*512,a.latent,CUDA_R_16F,H*512,512,&zero,
            a.result,CUDA_R_16F,H*128,128,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        output_gate<<<rows*D/256,256,0,s>>>(a.result,t->gates,t->head);
    }

    void feed_forward(const Layer& l) {
        auto& f=t->ff;
        project(l.gate,t->norm,f.shared.gate);
        project(l.up,t->norm,f.shared.up);
        swiglu<<<rows*l.gate.rows/256,256,0,s>>>(f.shared.gate,f.shared.up);
        project(l.down,f.shared.gate,t->delta);
        if (!l.experts) {
            prompt_residual<<<rows*E/256,256,0,s>>>(t->x,t->delta,nullptr,nullptr);
            return;
        }
        const float one=1,zero=0;
        blas_ok(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,kExperts,rows,E,&one,
            reinterpret_cast<const float*>(l.router.data),E,t->norm,E,&zero,f.router,kExperts));
        route<<<rows,128,0,s>>>(f.router,l.bias,f.ids,f.weights);
        const int pairs=rows*P;
        group_pairs<<<1,256,0,s>>>(t,pairs,l.experts,l.blob);
        mmq::quantize(t->norm,f.token,t->quant,12,E,E,pairs,s);
        mmq::Product p;
        p.type=12; p.w_rows=1024; p.w_cols=E; p.w_ptrs=f.gu_ptr; p.n=kExperts;
        p.xq=t->quant; p.bounds=f.bounds; p.ids=t->ident;
        p.total_rows=pairs; p.max_rows=rows; p.opt_rows=std::max(8,pairs/kExperts);
        p.dst=f.gu; p.ld_dst=1024;
        mm.run(p,s);
        mmq::swiglu_clamped_quantize(f.gu,nullptr,t->quant,l.down_type,pairs,512,0,s,nullptr,true);
        p.type=l.down_type; p.w_rows=E; p.w_cols=512; p.w_ptrs=f.down_ptr;
        p.ids=f.pair; p.dst=f.routed; p.ld_dst=E;
        mm.run(p,s);
        prompt_residual<<<rows*E/256,256,0,s>>>(t->x,t->delta,f.routed,f.weights);
    }
};

size_t prompt_bytes(int device) {
    return sizeof(PromptStorage)+mmq::Context::fixup_bytes(device)+4096+sizeof(int);
}

Prompt* create_prompt(Network& n, cudaStream_t s) {
    auto p=std::make_unique<Prompt>(s);
    p->init(n);
    n.blas = p->blas;
    return p.release();
}
void destroy_prompt(Prompt* p) { delete p; }

void process_prompt(Prompt* p, const Network& n, const int* ids, int rows, int pos) {
    if (rows<1 || rows>B) throw std::runtime_error("invalid prompt chunk");
    auto* t=p->t;
    auto s=p->s;
    p->rows=rows;
    gpu_ok(cudaMemcpyAsync(t->tokens,ids,rows*sizeof(int),cudaMemcpyHostToDevice,s));
    setup_prompt<<<dim3(E/256,rows),256,0,s>>>(n.embedding,t->tokens,t->x,t->span,rows);
    for (const auto& l : n.layers) {
        rms<<<rows,256,0,s>>>(t->x,l.attn_norm,t->norm,E);
        if (l.cache) p->latent_rows(l,pos);
        else p->recurrent_rows(l);
        p->project(l.output,t->head,t->delta);
        prompt_residual<<<rows*E/256,256,0,s>>>(t->x,t->delta,nullptr,nullptr);
        rms<<<rows,256,0,s>>>(t->x,l.ffn_norm,t->norm,E);
        p->feed_forward(l);
    }
    gpu_ok(cudaGetLastError());
}
}  // namespace basalt::models::bailingmoe3
