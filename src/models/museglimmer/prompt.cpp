// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/session_internal.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;

namespace {

struct DmaRun {
    int32_t chunk_id;
    int32_t fp_in_chunk;
    int32_t dst_slot;
    int32_t pages;
};

}  // namespace

struct PromptPath::BouncePool {
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_start, cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_workers = 0;
    const uint8_t* const* k_chunks = nullptr;
    const uint8_t* const* v_chunks = nullptr;
    uint8_t* dst_k = nullptr;
    uint8_t* dst_v = nullptr;
    const DmaRun* runs = nullptr;
    int n_runs = 0;
    size_t page_bytes = 0;

    explicit BouncePool(int n_threads) {
        workers.reserve((size_t) n_threads);
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([this, t, n_threads] {
                uint64_t my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_start.wait(lk, [&] { return stop || gen != my_gen; });
                    if (stop) return;
                    my_gen = gen;
                    const auto* kc = k_chunks;
                    const auto* vc = v_chunks;
                    uint8_t* dk = dst_k;
                    uint8_t* dv = dst_v;
                    const DmaRun* rs = runs;
                    const int nr = n_runs;
                    const size_t pb = page_bytes;
                    lk.unlock();

                    const int begin = (nr * t) / n_threads;
                    const int end = (nr * (t + 1)) / n_threads;
                    for (int i = begin; i < end; ++i) {
                        const DmaRun& r = rs[i];
                        const size_t src_off = (size_t) r.fp_in_chunk * pb;
                        const size_t dst_off = (size_t) r.dst_slot * pb;
                        const size_t len = (size_t) r.pages * pb;
                        std::memcpy(dk + dst_off, kc[r.chunk_id] + src_off, len);
                        std::memcpy(dv + dst_off, vc[r.chunk_id] + src_off, len);
                    }

                    lk.lock();
                    if (--active_workers == 0) cv_done.notify_one();
                }
            });
        }
    }

    ~BouncePool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_start.notify_all();
        for (auto& w : workers)
            if (w.joinable()) w.join();
    }

    void gather(const uint8_t* const* kc, const uint8_t* const* vc, uint8_t* dk, uint8_t* dv,
                const DmaRun* rs, int nr, size_t pb) {
        std::unique_lock<std::mutex> lk(mu);
        k_chunks = kc;
        v_chunks = vc;
        dst_k = dk;
        dst_v = dv;
        runs = rs;
        n_runs = nr;
        page_bytes = pb;
        active_workers = (int) workers.size();
        ++gen;
        cv_start.notify_all();
        cv_done.wait(lk, [&] { return active_workers == 0; });
    }
};

bool PromptPath::ensure_bounce(size_t plane_bytes) {
    if (h_bounce_k_[0] != nullptr && bounce_plane_bytes_ >= plane_bytes) return true;
    free_bounce();
    for (int i = 0; i < 2; ++i) {
        if (cudaHostAlloc((void**) &h_bounce_k_[i], plane_bytes, cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_bounce_v_[i], plane_bytes, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            free_bounce();
            return false;
        }
    }
    bounce_plane_bytes_ = plane_bytes;
    if (!bounce_pool_) {
        const unsigned hw = std::thread::hardware_concurrency();
        const int n_threads = (int) std::clamp<unsigned>(hw >= 12 ? 6u : (hw >= 8 ? 4u : 2u), 2u, 6u);
        bounce_pool_ = std::make_unique<BouncePool>(n_threads);
    }
    return true;
}

void PromptPath::free_bounce() {
    for (int i = 0; i < 2; ++i) {
        if (h_bounce_k_[i]) { cudaFreeHost(h_bounce_k_[i]); h_bounce_k_[i] = nullptr; }
        if (h_bounce_v_[i]) { cudaFreeHost(h_bounce_v_[i]); h_bounce_v_[i] = nullptr; }
        bounce_in_flight_[i] = false;
    }
    bounce_plane_bytes_ = 0;
}

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8, bool paged) {
    const size_t C = (size_t) prompt_chunk(g), E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * kChunk);
    const size_t plane = std::max(C * E, ((size_t) stage_cells * kd + 1) / 2);
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    ml_acc_ = paged ? c.take<float>(C * (size_t) g.n_head * 2) : nullptr;
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else if (g.native) {
        gate_ = c.take<float>(C * F), up_ = c.take<float>(C * F), hidden_ = c.take<float>(C * F);
        q8_ = c.take<uint8_t>(prefill::mmq::q8_bytes(C, std::max({F, E, qd})));
        ids_ = c.take<int32_t>((g.hierarchical ? 2 : 1) * C + 1), bounds_ = c.take<int32_t>(2);
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
            // Prompt INT8 path scratch (weight strip codes + scales), same order as carve_prompt() in stq_dense.cu.
            stq_.i8_w = c.take<int8_t>((size_t) StqPromptScratch::kStripRows * (size_t) std::max(E, F));
            stq_.i8_w_scale = c.take<float>(2u * (size_t) StqPromptScratch::kStripRows);
            stq_.i8_w2 = c.take<int8_t>((size_t) StqPromptScratch::kStripRows * (size_t) std::max(E, F));
            stq_.i8_w_scale2 = c.take<float>(2u * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(2);
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8, bool paged) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8, paged);
    return c.at;
}

PromptPath::PromptPath() = default;

PromptPath::~PromptPath() {
    free_bounce();
    bounce_pool_.reset();
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (picked_bits_) cudaFree(picked_bits_);
    if (active_tiles_) cudaFree(active_tiles_);
    if (active_count_) cudaFree(active_count_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_ && !m_->shared_region()) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void**) &picked_bits_, (size_t) kMaxFarBitWords * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void**) &active_tiles_, (size_t) kMaxActiveTiles * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc((void**) &active_count_, sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (m.geo().native) {
        mmq_ = std::make_unique<prefill::mmq::Context>();
        if (!mmq_->reserve_fixup()) {
            err = "cannot reserve GGUF prompt MMQ workspace";
            return false;
        }
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_ || m_->shared_region()) return;
    cudaDeviceSynchronize();   // every chunk's stream and far_stream has finished with them
    bounce_in_flight_[0] = bounce_in_flight_[1] = false;
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    const bool paged = m_->kv_pager() != KvPagerMode::Off;
    Carve c;
    const int64_t cells =
        m_->cut().split() ? 0
        : paged ? std::min<int64_t>(m_->context(), kPromptStripCells)
                : (m_->kv_type() != KvType::F16 || m_->kv_streaming()) ? m_->context() : 0;
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, paged);
    base_ = m_->shared_region();
    if (!base_ && cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, paged);
    if (zero_) cudaMemset(zero_, 0, sizeof(float));
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1,
                         const PromptDmaCtx* dma) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false, dma);
}

void PromptPath::mixed(const int32_t* tokens, const basalt::model::PrefillImageSpan* images, int n_images, int rows,
                       int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced, int l1,
                       const PromptDmaCtx* dma) {
    const int E = m_->geo().n_embd;
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m_->embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, E, m_->geo().rms_eps, x_, st);
    for (int k = 0; k < n_images; ++k) {
        const basalt::model::PrefillImageSpan& s = images[k];
        if (s.n_rows <= 0 || s.rows == nullptr) continue;
        const int64_t a = std::max<int64_t>(s.pos, pos0);
        const int64_t b = std::min<int64_t>(s.pos + s.n_rows, pos0 + rows);
        if (a >= b) continue;
        cudaMemcpyAsync(x_ + (size_t) (a - pos0) * (size_t) E, s.rows + (size_t) (a - s.pos) * (size_t) E,
                        (size_t) (b - a) * (size_t) E * sizeof(float), cudaMemcpyHostToDevice, st);
    }
    cudaStreamSynchronize(st);
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, rows, pos0, io_ + kChunk, caches, st, paced, dma);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1, const PromptDmaCtx* dma) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced, dma);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    const uint16_t* wb = wb_;
    if (w.type == 30) wb = reinterpret_cast<const uint16_t*>(w.w);
    else if (w.native()) bk::dequant_bf16(w.type, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.native() ? zero_ + 1 : w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, const PromptDmaCtx* dma) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const bool mx8 = m.pack().mx8;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // ---- Cross-global-layer J+2 giant double-buffered Prefill DMA pipeline (KVMem v3) ----
    struct StripJob {
        int layer_l = 0;
        int gi = 0;
        int strip_idx = 0;
        int64_t k0 = 0;
        int strip_len = 0;
        int n_far_pages = 0;
        DmaSlotMap smap{};
        std::vector<DmaRun> runs;
    };
    std::vector<StripJob> jobs;
    std::vector<std::vector<int>> layer_strip_job((size_t) g.n_layers);
    int64_t eff_strip_cap = 0;
    uint8_t* dma_k[2] = {nullptr, nullptr};
    uint8_t* dma_v[2] = {nullptr, nullptr};
    size_t dma_page_bytes = 0;
    const bool can_cross_dma = dma != nullptr && dma->h_host_chunk_ptrs != nullptr && dma->h_page_table != nullptr &&
                               dma->far_stage_slab != nullptr && dma->far_stage_cb > 0 && dma->far_stream != nullptr &&
                               dma->far_stage_slab_bytes >= 4 * (size_t) kKvPageCells * (size_t) dma->far_stage_cb;
    KvPager* pgr = (dma != nullptr && dma->pager != nullptr && dma->pager->kvmem &&
                    dma->pager->far_budget_pages > 0 && dma->pager->sealed_pages > dma->pager->far_budget_pages)
                       ? dma->pager : nullptr;
    bool selective_prefill = pgr != nullptr && can_cross_dma;
    if (can_cross_dma) {
        const size_t cell_f16_bytes = (size_t) g.n_kv * (size_t) g.hd * sizeof(uint16_t);
        const int64_t max_stage_cells = (int64_t) (stage_bytes_ / cell_f16_bytes);
        const int64_t strip_cap = std::min<int64_t>(kPromptStripCells, (max_stage_cells / 1536) * 1536);
        const int64_t dma_plane_cells = std::min<int64_t>(
            kPromptStripCells, (int64_t) (dma->far_stage_slab_bytes / (4 * (size_t) dma->far_stage_cb)));
        eff_strip_cap = std::min<int64_t>(strip_cap, (dma_plane_cells / 1536) * 1536);
        // Debug/verification hook: force a smaller strip to exercise the multi-strip path inside a short prompt.
        if (const char* env = getenv("BASALT_STRIP_CELLS")) {
            const int64_t v = (int64_t) atoll(env) / 1536 * 1536;
            if (v >= 1536) eff_strip_cap = std::min<int64_t>(eff_strip_cap, v);
        }
        if (eff_strip_cap < 1536) selective_prefill = false;
        if (eff_strip_cap >= 1536) {
            const size_t dma_plane_bytes = (size_t) eff_strip_cap * (size_t) dma->far_stage_cb;
            dma_k[0] = dma->far_stage_slab;
            dma_v[0] = dma->far_stage_slab + dma_plane_bytes;
            dma_k[1] = dma->far_stage_slab + 2 * dma_plane_bytes;
            dma_v[1] = dma->far_stage_slab + 3 * dma_plane_bytes;
            dma_page_bytes = (size_t) kKvPageCells * (size_t) dma->far_stage_cb;

            if (!selective_prefill) {
            int gi = 0;
            for (int l = 0; l < l0; ++l)
                if (!g.swa[(size_t) l]) ++gi;
            for (int l = l0; l < l1; ++l) {
                if (g.swa[(size_t) l]) continue;
                const int cur_gi = gi++;
                const SegKv& c = caches[(size_t) l];
                if (c.page_table == nullptr) continue;
                const int64_t cells = std::min<int64_t>(c.cap, pos0 + rows);
                if (cells <= 0) continue;
                const int n_strips = (int) ((cells + eff_strip_cap - 1) / eff_strip_cap);
                layer_strip_job[(size_t) l].assign((size_t) n_strips, -1);
                for (int s = 0; s < n_strips; ++s) {
                    const int64_t k0 = (int64_t) s * eff_strip_cap;
                    const int strip_len = (int) std::min<int64_t>(eff_strip_cap, cells - k0);
                    const int n_pages = (strip_len + kKvPageMask) / kKvPageCells;
                    const int32_t lp0 = (int32_t) (k0 >> kKvPageShift);
                    StripJob job{};
                    job.layer_l = l;
                    job.gi = cur_gi;
                    job.strip_idx = s;
                    job.k0 = k0;
                    job.strip_len = strip_len;
                    int32_t dst_slot = 0;
                    for (int pi = 0; pi < n_pages; ++pi) {
                        const uint32_t entry = dma->h_page_table[lp0 + pi];
                        if (entry != kPageInvalid && (entry & kPageInFar)) {
                            const int32_t fp = (int32_t) (entry & 0x7fffffffu);
                            const int32_t cid = fp >> kFarChunkPageShift;
                            const int32_t fp_in_chunk = fp & kFarChunkPageMask;
                            job.smap.slot[pi] = (int16_t) dst_slot;
                            if (!job.runs.empty() && job.runs.back().chunk_id == cid &&
                                job.runs.back().fp_in_chunk + job.runs.back().pages == fp_in_chunk) {
                                job.runs.back().pages += 1;
                            } else {
                                job.runs.push_back({cid, fp_in_chunk, dst_slot, 1});
                            }
                            ++dst_slot;
                        } else {
                            job.smap.slot[pi] = -1;
                        }
                    }
                    if (dst_slot > 0) {
                        job.n_far_pages = dst_slot;
                        layer_strip_job[(size_t) l][(size_t) s] = (int) jobs.size();
                        jobs.push_back(std::move(job));
                    }
                }
            }
            }
        }
    }

    // Async background DMA producer with strict release/acquire event-record fences:
    // - Producer publishes ready_recorded_job AFTER cudaEventRecord(far_ready[slot], fst)
    // - Main thread waits ready_recorded_job >= J BEFORE cudaStreamWaitEvent(st, far_ready[slot])
    // - Main thread publishes done_recorded_job AFTER cudaEventRecord(far_done[slot], st)
    // - Producer waits done_recorded_job >= J - 2 BEFORE cudaStreamWaitEvent(fst, far_done[slot])
    // - RAII guard drains & joins producer before returning so next chunk never races on far_done[0..1].
    std::mutex prod_mu;
    std::condition_variable prod_cv;
    std::atomic<int> ready_recorded_job{-1};
    std::atomic<int> done_recorded_job{-1};
    std::atomic<bool> prod_abort{false};
    std::thread prod_thread;
    struct ProdGuard {
        std::thread& th;
        std::atomic<bool>& abort;
        std::mutex& mu;
        std::condition_variable& cv;
        ~ProdGuard() {
            {
                std::lock_guard<std::mutex> lk(mu);
                abort.store(true, std::memory_order_release);
            }
            cv.notify_all();
            if (th.joinable()) th.join();
        }
    } prod_guard{prod_thread, prod_abort, prod_mu, prod_cv};

    if (!jobs.empty()) {
        // Pre-allocate bounce buffer on main thread if any job needs it
        bool need_bounce = false;
        for (const StripJob& j : jobs)
            if (j.runs.size() > 8) { need_bounce = true; break; }
        const bool bounce_ok = need_bounce && ensure_bounce((size_t) eff_strip_cap * (size_t) dma->far_stage_cb);

        cudaEventRecord(dma->far_done[0], st);
        cudaEventRecord(dma->far_done[1], st);
        const int dev_id = m.device();
        prod_thread = std::thread([&, bounce_ok, dev_id] {
            const core::OnDevice on(dev_id);
            const cudaStream_t fst = dma->far_stream;
            const int n_jobs = (int) jobs.size();
            for (int J = 0; J < n_jobs; ++J) {
                if (J >= 2) {
                    std::unique_lock<std::mutex> lk(prod_mu);
                    prod_cv.wait(lk, [&] {
                        return prod_abort.load(std::memory_order_acquire) ||
                               done_recorded_job.load(std::memory_order_acquire) >= J - 2;
                    });
                    if (prod_abort.load(std::memory_order_acquire)) return;
                }
                const StripJob& job = jobs[(size_t) J];
                const int slot = J & 1;
                const uint8_t* const* k_chunks = dma->h_host_chunk_ptrs + ((size_t) job.gi * 2 + 0) * (size_t) kMaxFarChunks;
                const uint8_t* const* v_chunks = dma->h_host_chunk_ptrs + ((size_t) job.gi * 2 + 1) * (size_t) kMaxFarChunks;
                cudaStreamWaitEvent(fst, dma->far_done[slot], 0);
                if (job.runs.size() > 8 && bounce_ok) {
                    if (J < 2) cudaEventSynchronize(dma->far_done[slot]);
                    if (bounce_in_flight_[slot]) cudaEventSynchronize(dma->far_ready[slot]);
                    bounce_pool_->gather(k_chunks, v_chunks, h_bounce_k_[slot], h_bounce_v_[slot],
                                         job.runs.data(), (int) job.runs.size(), dma_page_bytes);
                    const size_t total_bytes = (size_t) job.n_far_pages * dma_page_bytes;
                    cudaMemcpyAsync(dma_k[slot], h_bounce_k_[slot], total_bytes, cudaMemcpyHostToDevice, fst);
                    cudaMemcpyAsync(dma_v[slot], h_bounce_v_[slot], total_bytes, cudaMemcpyHostToDevice, fst);
                    bounce_in_flight_[slot] = true;
                } else {
                    for (const DmaRun& r : job.runs) {
                        const size_t src_off = (size_t) r.fp_in_chunk * dma_page_bytes;
                        const size_t dst_off = (size_t) r.dst_slot * dma_page_bytes;
                        const size_t len = (size_t) r.pages * dma_page_bytes;
                        cudaMemcpyAsync(dma_k[slot] + dst_off, k_chunks[r.chunk_id] + src_off, len, cudaMemcpyHostToDevice, fst);
                        cudaMemcpyAsync(dma_v[slot] + dst_off, v_chunks[r.chunk_id] + src_off, len, cudaMemcpyHostToDevice, fst);
                    }
                }
                cudaEventRecord(dma->far_ready[slot], fst);
                {
                    std::lock_guard<std::mutex> lk(prod_mu);
                    ready_recorded_job.store(J, std::memory_order_release);
                }
                prod_cv.notify_all();
            }
        });
    }

    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (g.native) bk::rms_norm_rows(x_, m.layer(l).attn_norm, tmp_, rows, E, g.rms_eps, st);
        else if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    const int grid = g.hierarchical ? prompt_chunk(g) : ((rows + 7) & ~7);
    const int shift = g.hierarchical ? (int) (pos0 % grid) : 0;
    int32_t* ids = ids_;
    if (g.native) {
        prefill::mmq::iota(ids_, grid + 1, st);
        if (g.hierarchical && shift) {
            prefill::mmq::iota(ids_ + grid, grid + 1, st);
            ids += grid - shift;
        }
        cudaMemsetAsync(bounds_, 0, sizeof(int32_t), st);
        cudaMemcpyAsync(bounds_ + 1, ids_ + (ids == ids_ ? grid : 2 * grid), sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    }
    const auto mul = [&](const Mat& mat, float* x, float* y, int64_t ld) {
        // BF16 and scaled NVFP4 need packed rows. Q/G/K/V share a wider row before the MLP uses gate_.
        const bool packed = mat.type == 30 || mat.gguf_scale != 1.0f;
        float* dst = packed && ld != mat.rows ? gate_ : y;
        if (mat.type == 30) {
            bk::bf16_rows_dot(x, reinterpret_cast<const uint16_t*>(mat.w), dst, rows, mat.rows, mat.K, st);
        } else {
            namespace mmq = prefill::mmq;
            if (grid > rows) cudaMemsetAsync(x + rows * mat.K, 0, (grid - rows) * mat.K * sizeof(float), st);
            mmq::quantize(x, ids == ids_ ? nullptr : ids, q8_, mat.type, mat.K, mat.K, grid, st);
            mmq::Product p;
            p.w = mat.w, p.type = mat.type, p.w_rows = mat.rows, p.w_cols = mat.K;
            p.expert_bytes = mmq::matrix_bytes(mat.type, mat.rows, mat.K);
            p.n = 1, p.xq = q8_, p.bounds = bounds_, p.ids = ids, p.total_rows = p.max_rows = grid;
            p.dst = dst, p.ld_dst = packed ? mat.rows : ld;
            mmq_->run(p, st);
            if (mat.gguf_scale != 1.0f) bk::scale_inplace(dst, rows * mat.rows, mat.gguf_scale, st);
        }
        if (dst != y) {
            const size_t width = mat.rows * sizeof(float);
            if (cudaMemcpy2DAsync(y, ld * sizeof(float), dst, width, width, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                throw std::runtime_error("museglimmer prompt: failed to interleave attention rows");
        }
    };
    constexpr int kSlice = 4;
    // optional phase profiler (BASALT_STQ_PROF=1): per-chunk ms of qgkv gemm, attention, o gemm, MLP, tail
    static const bool kProf = getenv("BASALT_STQ_PROF") != nullptr;
    cudaEvent_t pv_e[2] = {nullptr, nullptr};
    double pv_ms[6] = {0, 0, 0, 0, 0, 0};
    if (kProf) { cudaEventCreate(&pv_e[0]); cudaEventCreate(&pv_e[1]); }
    const auto pv_s = [&]() { if (kProf) cudaEventRecord(pv_e[0], st); };
    const auto pv_t = [&](int k) {
        if (!kProf) return;
        cudaEventRecord(pv_e[1], st);
        cudaEventSynchronize(pv_e[1]);
        float ms = 0;
        cudaEventElapsedTime(&ms, pv_e[0], pv_e[1]);
        pv_ms[k] += ms;
    };
    std::vector<int> gi_of((size_t) g.n_layers, -1);
    if (selective_prefill) {
        int gc = 0;
        for (int l = 0; l < g.n_layers; ++l)
            if (!g.swa[(size_t) l]) gi_of[(size_t) l] = gc++;
        basalt::log::info("basalt kv", "prefill KVMem recall: pos0=%lld rows=%d sealed_pages=%d far_budget_pages=%d",
                          (long long) pos0, rows, pgr->sealed_pages, pgr->far_budget_pages);
        pgr->stage_step_meta(pos0, pos0 + rows - 1, st);   // uploads d_hdr + far page lists for this chunk
    }
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        pv_s();
        if (g.native) {
            mul(w.q, tmp_, qg_, QG);
            mul(w.attn_gate, tmp_, qg_ + qd, QG);
            mul(w.k, tmp_, qg_ + 2 * qd, QG);
            mul(w.v, tmp_, qg_ + 2 * qd + kd, QG);
        } else if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        pv_t(0);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        pv_s();
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        if (a.kv.page_table != nullptr || (a.kv.kv_near > 0 && pos0 + rows > a.kv.kv_near) ||
            (a.kv_type != KvType::F16 && !m.cut().split() && rows >= 128 && pos0 + rows >= 4096)) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
            a.ml_acc = ml_acc_;
        }
        const bool zha_layer = g.hierarchical && !s.window;
        if (zha_layer) {
            zha::attend(m.hierarchy()[l], {pos, a.q, s.n_head, 1.f, a.out, nullptr, nullptr, nullptr,
                                           a.gate, a.ld_gate}, rows, st);
        } else if (selective_prefill && !zha_layer && a.kv.page_table != nullptr && gi_of[(size_t) l] >= 0) {
            // KVMem recall for prefill: score the sealed far pages with the chunk's last <=16 query rows,
            // keep all VRAM-resident near pages, and stage only the selected far pages into the prompt strip.
            const int gi_l = gi_of[(size_t) l];
            const size_t B = (size_t) pgr->far_budget_pages;
            const size_t layer_bk_bytes = (size_t) pgr->max_pages * (size_t) pgr->n_kv * (4 * kHeadDim);
            KvMemLayerHdr* lhdr = pgr->d_layer_hdr + gi_l;
            int32_t* cached_fp = pgr->d_cached_fp + (size_t) gi_l * B;
            int32_t* active_slots = pgr->d_active_slots + (size_t) gi_l * B;
            KvMemRouteArgs ra{};
            const int qrows = std::min(rows, kRows);
            ra.q = qp_ + (size_t) (rows - qrows) * (size_t) s.n_head * (size_t) kHeadDim;
            ra.bbox_k_layer = static_cast<const uint8_t*>(pgr->d_bbox_k) + (size_t) gi_l * layer_bk_bytes;
            ra.page_table = pgr->d_page_table;
            ra.hdr = pgr->d_hdr;
            ra.layer_hdr = lhdr;
            ra.far_valid_fp = pgr->d_far_valid_fp;
            ra.far_valid_lp = pgr->d_far_valid_lp;
            ra.lrfu_score = pgr->d_lrfu_score;
            ra.head_max_ord = pgr->d_head_max_ord;
            ra.route_subbox = pgr->d_route_subbox;
            ra.route_scores = pgr->d_route_scores;
            ra.lp_scores = pgr->d_lp_scores;
            ra.cached_fp = cached_fp;
            ra.cached_age = pgr->d_cached_age + (size_t) gi_l * B;
            ra.active_slots = active_slots;
            ra.gather_src_fp = pgr->d_gather_src_fp + (size_t) gi_l * B;
            ra.gather_dst_slot = pgr->d_gather_dst_slot + (size_t) gi_l * B;
            ra.hit_counts = pgr->d_hit_counts;
            ra.sh = s;
            ra.max_pages = pgr->max_pages;
            ra.far_budget_pages = pgr->far_budget_pages;
            kvmem_route(ra, qrows, st);
            // Device-side recall: build the picked far-page bitmap and stage only those pages directly from the
            // mapped far chunks. No per-layer host sync, D2H of route results, or host-built DMA page lists.
            kvmem_build_picked(lhdr, active_slots, cached_fp, (int32_t) B, picked_bits_, st);
            const int64_t cells = std::min<int64_t>(a.kv.cap, pos0 + rows);
#if BASALT_CUDA_CC < 90
            static const bool active_kvmem = [] {
                const char* e = std::getenv("BASALT_KVMEM_ACTIVE");
                return !(e && e[0] == '0');
            }();
            if (active_kvmem) {
                // Global active-tile list for this layer/chunk (near + picked far pages, sorted by logical position).
                // Stage it in compact batches that fit the staging plane (no logical-strip holes; a whole 4K/4K or
                // 8K/8K active set fits in one batch even at 400K context).
                attn_prompt_build_active_kvmem(a, cells, picked_bits_, active_tiles_, active_count_, st);
                const int max_tiles = (pgr->near_pages + pgr->far_budget_pages) *
                                      ((kKvPageCells + kPromptTileKeys - 1) / kPromptTileKeys);
                const int batch_tiles = (int) std::max<int64_t>(1, eff_strip_cap / kPromptTileKeys);
                const int n_batches = (int) std::max(1, (max_tiles + batch_tiles - 1) / batch_tiles);
                for (int bi = 0; bi < n_batches; ++bi) {
                    const int a0 = bi * batch_tiles;
                    // Actual batch cell count is device-side (n_total); stage_cells just bounds the staging plane.
                    attn_prompt_stage_kvmem_active(a, (int) eff_strip_cap, a0, active_tiles_, active_count_, st);
                    attn_prompt_run_strip(a, rows, 0, (int) eff_strip_cap, n_batches == 1, bi == 0, bi + 1 == n_batches, false, st,
                                          nullptr, picked_bits_, active_tiles_, active_count_, a0);
                }
            } else
#endif
            {
                const int n_strips = (int) ((cells + eff_strip_cap - 1) / eff_strip_cap);
                for (int si = 0; si < n_strips; ++si) {
                    const int64_t k0 = (int64_t) si * eff_strip_cap;
                    const int strip_len = (int) std::min<int64_t>(eff_strip_cap, cells - k0);
                    attn_prompt_stage_kvmem(a, k0, strip_len, picked_bits_, st);
                    attn_prompt_run_strip(a, rows, k0, strip_len, n_strips == 1, si == 0, si + 1 == n_strips, false, st,
                                          nullptr, picked_bits_);
                }
            }
        } else if (!jobs.empty() && !layer_strip_job[(size_t) l].empty()) {
            const int64_t cells = std::min<int64_t>(a.kv.cap, pos0 + rows);
            const auto& sj = layer_strip_job[(size_t) l];
            const int n_strips = (int) sj.size();
            for (int si = 0; si < n_strips; ++si) {
                const int64_t k0 = (int64_t) si * eff_strip_cap;
                const int strip_len = (int) std::min<int64_t>(eff_strip_cap, cells - k0);
                const int J = sj[(size_t) si];
                if (J >= 0) {
                    const int slot = J & 1;
                    if (ready_recorded_job.load(std::memory_order_acquire) < J) {
                        std::unique_lock<std::mutex> lk(prod_mu);
                        prod_cv.wait(lk, [&] { return ready_recorded_job.load(std::memory_order_acquire) >= J; });
                    }
                    cudaStreamWaitEvent(st, dma->far_ready[slot], 0);
                    attn_prompt_stage_dma(a, dma_k[slot], dma_v[slot], k0, strip_len, jobs[(size_t) J].smap, st);
                    cudaEventRecord(dma->far_done[slot], st);
                    {
                        std::lock_guard<std::mutex> lk(prod_mu);
                        done_recorded_job.store(J, std::memory_order_release);
                    }
                    prod_cv.notify_all();
                    attn_prompt_run_strip(a, rows, k0, strip_len, n_strips == 1, si == 0, si + 1 == n_strips, false, st);
                } else {
                    attn_prompt_run_strip(a, rows, k0, strip_len, n_strips == 1, si == 0, si + 1 == n_strips, true, st);
                }
            }
        } else {
            attn_prompt(a, rows, st);
        }
        pv_t(1);
        if (getenv("BASALT_STQ_I8_DBG") && rows <= 512 && l == l0) {
            cudaStreamSynchronize(st);
            std::vector<float> ha((size_t) rows * qd), hg((size_t) rows * QG), hq((size_t) rows * qd);
            cudaMemcpy(ha.data(), att_, (size_t) rows * qd * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hg.data(), qg_, (size_t) rows * QG * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(hq.data(), qp_, (size_t) rows * qd * sizeof(float), cudaMemcpyDeviceToHost);
            auto stats = [](const std::vector<float>& v, int stride, int off, int len) {
                double mx = 0; int nan = 0; float smin = 1e30f, smax = -1e30f;
                for (int i = 0; i < len; ++i) { const float x = v[(size_t) off + i]; if (!(x == x)) ++nan; else { smin = std::min(smin, x); smax = std::max(smax, x); mx = std::max(mx, (double) fabsf(x)); } }
                return std::to_string(nan) + " nan, min " + std::to_string(smin) + " max " + std::to_string(smax);
            };
            basalt::log::info("basalt dbg", "layer %d: att_[t0] %s | qp_[t0] %s | qg gate[t0] %s | qg q[t0] %s | qg k[t0] %s",
                              l, stats(ha, qd, 0, qd).c_str(), stats(hq, qd, 0, qd).c_str(),
                              stats(hg, QG, qd, qd).c_str(), stats(hg, QG, 0, qd).c_str(),
                              stats(hg, QG, 2 * qd, kd).c_str());
            float g0 = hg[(size_t) 0 * QG + qd];
            basalt::log::info("basalt dbg", "  gate[t0][0..3] = %.4g %.4g %.4g %.4g", g0,
                              hg[(size_t) 0 * QG + qd + 1], hg[(size_t) 0 * QG + qd + 2], hg[(size_t) 0 * QG + qd + 3]);
            std::string rows;
            for (int r0 = 0; r0 < QG; r0 += 128) {
                float rmax = 0.f;
                for (int r = r0; r < r0 + 128 && r < QG; ++r) rmax = std::max(rmax, fabsf(hg[(size_t) r]));
                rows += (rmax == 0.f ? "0" : (rmax > 1e30f || !(rmax == rmax) ? "X" : "."));
            }
            basalt::log::info("basalt dbg", "  qg_ zero-row map (68 blocks of 128 rows, t0): %s", rows.c_str());
        }
        pv_s();
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = tmp_, p.ld_dst = E;
            mx::run(p, st);
        } else if (g.native) {
            mul(w.o, att_, tmp_, E);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        pv_t(2);
        pv_s();
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        pv_t(5);
        pv_s();
        if (g.native) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            mul(w.gate, tmp_, gate_, F);
            mul(w.up, tmp_, up_, F);
            bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, rows, F, F, st);
            mul(w.down, hidden_, mlp_, E);
        } else if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        pv_t(3);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = (l + 1 < g.n_layers) && (m.layer(l + 1).stq_qgkv.blob != nullptr);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        pv_s();
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        pv_t(4);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
    if (kProf) {
        double pv_sum = pv_ms[0] + pv_ms[1] + pv_ms[2] + pv_ms[3] + pv_ms[4] + pv_ms[5];
        basalt::log::info("basalt prof", "chunk rows=%d layers=%d: qgkv %.1f  attn(+prep) %.1f  o %.1f  add_norm %.1f  add_norm+MLP %.1f  ffn_end+norm %.1f  sum %.1f ms",
                          rows, l1 - l0, pv_ms[0], pv_ms[1], pv_ms[2], pv_ms[5], pv_ms[3], pv_ms[4], pv_sum);
        cudaEventDestroy(pv_e[0]);
        cudaEventDestroy(pv_e[1]);
    }
}

}  // namespace basalt::models::museglimmer
