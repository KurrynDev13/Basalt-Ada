#include <mutex>
// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

Shared::~Shared() {
    park_far_stage();
    if (far_stream) cudaStreamDestroy(far_stream);
    if (far_start) cudaEventDestroy(far_start);
    for (int i = 0; i < 2; ++i) {
        if (far_ready[i]) cudaEventDestroy(far_ready[i]);
        if (far_done[i]) cudaEventDestroy(far_done[i]);
    }
    if (draft_done) cudaEventDestroy(draft_done);
    for (void* p : bufs) cudaFree(p);
}

void Shared::park_far_stage() {
    if (!far_stage_slab) return;
    cudaDeviceSynchronize();
    cudaFree(far_stage_slab);
    far_stage_slab = nullptr;
    for (int i = 0; i < kMaxGlobalLayers; ++i) {
        far_stage_k[i] = nullptr;
        far_stage_v[i] = nullptr;
    }
}

bool Shared::unpark_far_stage(std::string& err) {
    if (far_stage_slab_bytes == 0 || far_stage_slab != nullptr) return true;
    if (cudaMalloc((void**) &far_stage_slab, far_stage_slab_bytes) != cudaSuccess) {
        cudaGetLastError();
        far_stage_slab = nullptr;
        err = "out of device memory for streamed far-KV staging slab";
        return false;
    }
    const size_t slot_bytes = (size_t) far_stage_cells * (size_t) far_stage_cb;
    for (int i = 0; i < far_stage_slots; ++i) {
        far_stage_k[i] = far_stage_slab + (size_t) (2 * i) * slot_bytes;
        far_stage_v[i] = far_stage_slab + (size_t) (2 * i + 1) * slot_bytes;
    }
    return true;
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits; `head`: the head's rows (a split's
// later card runs no head).
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, bool blog, A&& a, bool head = true, bool drafter = false, bool has_stq = false,
                bool mx8 = false) {
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a(std::max<size_t>(wg::act_bytes(std::max<int64_t>(E, qd)),
                               (size_t) std::max<int64_t>(R, kRows) * std::max<int64_t>(E, qd) * 2));
    if (mx8) {
        s.mx_in = f(R * std::max<int64_t>(E, qd));
        s.mx_q = a(bk::native_q8_1_bytes((int) std::max<int64_t>({E, qd, (int64_t) g.n_ff}), (int) R));
        s.mx_gu = f(2 * R * g.n_ff);
    } else {
        s.act_h = a(std::max<size_t>(wg::act_bytes(g.n_ff), (size_t) std::max<int64_t>(R, kRows) * g.n_ff * 2));
    }
    const int64_t attn_scratch = (int64_t) attn_scratch_floats(kRows, g.n_head, g.hd);
    // ZHA can use the split-attention scratch for PAIR1's FP32 input rows.
    s.attn_scr = f(g.hierarchical && has_stq ? std::max(attn_scratch, R * qd) : attn_scratch);
    s.hraw = head ? f(R * g.vocab_rows()) : nullptr;
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a(2 * R * 4);
    s.tree = (int32_t*) a((size_t) kRows * (kTreeSlots + 1) * 4);
    if (head && drafter && g.draft.layers > 0) lay_draft(s.draft, g, R, blog ? R : kRows, a);   // (the drafter runs on the main card)
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n, mx8);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (s.ws.partial_floats) s.ws.partial = f((int64_t) s.ws.partial_floats);
    if (s.ws.tickets_n) {
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (has_stq) {
        const int64_t max_k = std::max<int64_t>(2 * std::max(E, qd), g.n_ff);
        const int64_t max_out = std::max<int64_t>(E, std::max<int64_t>(g.n_ff, QG));
        void* p = a(stq_decode_scratch_bytes((int) R, max_k, max_out));
        stq_decode_scratch_init(s.stq, p, (int) R, max_k, max_out);
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, int rows, A&& a) {
    pick = (int32_t*) a(4 * kBatchRows);   // the leader can draw the whole batch
    lp = (float*) a((bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows, int64_t kv_resident,
                      KvPagerMode kv_pager, int64_t kv_far_budget) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    const bool streaming = kv_resident > 0 && kv_resident < context;
    const bool paged = kv_pager != KvPagerMode::Off && streaming;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions > 1, count, true, use_draft, pack.has_stq, pack.mx8);
        if (sessions > 1) lay_shared(s, g, kRows, false, count, true, use_draft, pack.has_stq, pack.mx8);   // the side scratch
    }
    int n_global = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) ++n_global;
    if (streaming && sessions <= 1) {
        const size_t cb = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
        const size_t prefill_slab = 4 * (size_t) kPromptStripCells * cb;
        size_t slab_bytes = 0;
        if (kv_pager == KvPagerMode::Off) {
            const int64_t fcells = context - kv_resident;
            slab_bytes = 4 * (size_t) fcells * cb;
        } else if (kv_pager == KvPagerMode::Hot) {
            slab_bytes = prefill_slab;
        } else if (kv_pager == KvPagerMode::KvMem) {
            const int64_t fcells = std::min<int64_t>(context - kv_resident, kv_far_budget);
            const int fslots = std::min<int>(n_global, kMaxGlobalLayers);
            const size_t decode_slab = (size_t) fslots * 2 * (size_t) fcells * cb;
            slab_bytes = std::max(decode_slab, prefill_slab);
        }
        if (slab_bytes > 0) count(slab_bytes);
    }
    if (paged) {
        const int64_t max_pages = (context + kKvPageMask) / kKvPageCells;
        count((size_t) max_pages * sizeof(uint32_t));   // d_page_table
        count((size_t) n_global * 2 * (size_t) kMaxFarChunks * sizeof(uint8_t*));   // d_far_chunk_ptrs
        if (kv_pager == KvPagerMode::KvMem) {
            // d_bbox_k [n_global][max_pages][n_kv][4][kHeadDim] in FP8 + step/layer meta & sticky routing buffers
            count((size_t) n_global * (size_t) max_pages * (size_t) g.n_kv * (size_t) g.hd * 4);
            count(4ull << 20);
        }
    }
    const int64_t stage_cells =
        paged ? std::min<int64_t>(context, kPromptStripCells)
              : (kv != KvType::F16 || streaming) ? context : 0;
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft, pack.has_stq, stage_cells, pack.mx8, paged));
    if (g.native) {
        int device = 0;
        cudaGetDevice(&device);
        sum += core::cuda_malloc_bytes(prefill::mmq::Context::fixup_bytes(device)) + core::cuda_malloc_bytes(4100);
    }
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, rows, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq, bool mx8) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, window_rows(sessions), false, count, false, false, has_stq, mx8);
    return sum + core::cuda_malloc_bytes(PromptPath::bytes(g, drafter && g.draft.layers > 0, has_stq, 0, mx8, false));
}

bool Shared::init(const MuseGlimmerModel& m, int rows, bool main, std::string& err, bool head) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    lay_shared(*this, m.geo(), R, main && m.sessions() > 1, a, head, m.has_drafter(), m.pack().has_stq, m.pack().mx8);
    if (ok && main && !m.cut().split() && m.sessions() <= 1 && m.kv_streaming()) {
        int n_global = 0;
        for (int l = 0; l < m.geo().n_layers; ++l)
            if (!m.geo().swa[(size_t) l]) ++n_global;
        far_stage_cb = kv_cell_bytes(m.kv_type(), m.geo().n_kv, m.geo().hd);
        const size_t prefill_slab = 4 * (size_t) kPromptStripCells * (size_t) far_stage_cb;
        if (m.kv_pager() == KvPagerMode::Off) {
            far_stage_slots = 2;
            far_stage_cells = m.context() - m.kv_resident();
            far_stage_slab_bytes = 4 * (size_t) far_stage_cells * (size_t) far_stage_cb;
        } else if (m.kv_pager() == KvPagerMode::Hot) {
            far_stage_slots = 0;
            far_stage_cells = 0;
            far_stage_slab_bytes = prefill_slab;
        } else {
            far_stage_slots = std::min<int>(n_global, kMaxGlobalLayers);
            far_stage_cells = std::min<int64_t>(m.context() - m.kv_resident(), m.kv_far_budget());
            const size_t decode_slab = (size_t) far_stage_slots * 2 * (size_t) far_stage_cells * (size_t) far_stage_cb;
            far_stage_slab_bytes = std::max(decode_slab, prefill_slab);
        }
        if (!unpark_far_stage(err)) ok = false;
        if (ok && cudaStreamCreateWithFlags(&far_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        if (ok && cudaEventCreateWithFlags(&far_start, cudaEventDisableTiming) != cudaSuccess) ok = false;
        for (int i = 0; i < 2; ++i) {
            if (ok && cudaEventCreateWithFlags(&far_ready[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && cudaEventCreateWithFlags(&far_done[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
        }
    }
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    {
        std::lock_guard<std::mutex> lock(vision::encoder_mutex());
        m_.encoder().set_lender({});
    }
    if (stream_) cudaStreamSynchronize(stream_);
    split_sync();
    graphs_.clear();
    split_graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    far_host_k_.assign((size_t) g_.n_layers, nullptr);
    far_host_v_.assign((size_t) g_.n_layers, nullptr);
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    pooled_.clear();
    pooled_.resize((size_t) m_.cut().cards());
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter(), m_.verify_rows()), err);
    if (!fixed) return false;
    for (int card = 0; card < m_.cut().cards(); ++card) {
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        const int64_t kv_near = m_.kv_resident();
        const bool paged = m_.kv_pager() != KvPagerMode::Off && kv_near < m_.context();
        const int64_t far_cells = paged ? (((m_.context() - kv_near + kKvPageMask) / kKvPageCells) * kKvPageCells) : (m_.context() - kv_near);
        const int64_t g_cb = kv_cell_bytes(m_.kv_type(), g_.n_kv, g_.hd);
        {
            std::vector<uint64_t> full, ring;
            pool_cells(g_, m_.kv_type(), full, ring, ring_cap, m_.cut().begin(card), m_.cut().end(card));
            if (!full.empty() && (full_cs = pooled.add_cells(full, kv_near, full_at, err)) == 0) return false;
            if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
        }
        uint8_t* far_dev = nullptr;
        uint8_t* far_host_p = nullptr;
        if (far_cells > 0 && !full_at.empty() && !paged) {
            const size_t n_global = full_at.size() / 2;
            const size_t far_bytes = n_global * 2 * (size_t) far_cells * (size_t) g_cb;
            void* far_host = nullptr;
            void* far_dp = nullptr;
            if (cudaHostAlloc(&far_host, far_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&far_dp, far_host, 0) != cudaSuccess) {
                if (far_host) cudaFreeHost(far_host);
                cudaGetLastError();
                err = "out of pinned host memory for streamed KV (" + std::to_string(far_bytes >> 20) + " MiB)";
                return false;
            }
            pinned_.push_back(far_host);
            far_dev = static_cast<uint8_t*>(far_dp);
            far_host_p = static_cast<uint8_t*>(far_host);
        }
        size_t full_next = 0, ring_next = 0;
        const size_t far_layer_bytes = (size_t) far_cells * (size_t) g_cb;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
            SegKv& c = caches_[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else {
                c.cap = m_.context();
                if (g_.hierarchical) {
                    const int step = zha::summary_step(g_.n_kv);
                    auto* ks = static_cast<uint8_t*>(full_at.front()) + full_next * step * zha::chunk;
                    const auto& a = m_.hierarchy().bind(l, ks, ks + step * zha::chunk, (int) full_cs);
                    c.k = a.k, c.v = a.v, c.cs = c.vcs = a.stride;
                    full_next += 2;
                } else {
                    c.k = full_at[full_next++];
                    c.v = full_at[full_next++];
                    c.cs = c.vcs = full_cs;
                }
                if (far_dev) {
                    c.kv_near = kv_near;
                    c.far_cs = g_cb;
                    c.far_k = far_dev;
                    far_host_k_[(size_t) l] = far_host_p;
                    far_dev += far_layer_bytes;
                    far_host_p += far_layer_bytes;
                    c.far_v = far_dev;
                    far_host_v_[(size_t) l] = far_host_p;
                    far_dev += far_layer_bytes;
                    far_host_p += far_layer_bytes;
                } else if (paged && far_cells > 0 && !g_.hierarchical) {
                    c.kv_near = kv_near;
                    c.far_cs = g_cb;
                }
            }
        }
        pooled.set_unmapped(kSessionGraphs);   // what a running slot takes from the pool at least, its window graphs counted in it
        if (paged && card == 0 && far_cells > 0) {
            PagerLayers pl{};
            pl.near_cs = full_cs;
            pl.far_cs = g_cb;
            pl.cell_bytes = (int32_t) g_cb;
            for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
                if (g_.swa[(size_t) l]) continue;
                if (pl.n_layers >= kMaxGlobalLayers) {
                    err = "too many global layers for --kv-pager";
                    return false;
                }
                const SegKv& c = caches_[(size_t) l];
                pl.near_k[pl.n_layers] = c.k;
                pl.near_v[pl.n_layers] = c.v;
                ++pl.n_layers;
            }
            pager_ = std::make_unique<KvPager>();
            if (!pager_->init(m_.context(), kv_near, far_cells, m_.kv_sink(), m_.kv_recent(),
                              m_.kv_pager() == KvPagerMode::KvMem, m_.kv_type(), g_.n_kv, m_.kv_far_budget(), pl, err))
                return false;
            int gi = 0;
            for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l) {
                if (g_.swa[(size_t) l]) continue;
                caches_[(size_t) l].page_table = pager_->d_page_table;
                caches_[(size_t) l].far_k_chunks = pager_->pl.far_k_chunks[gi];
                caches_[(size_t) l].far_v_chunks = pager_->pl.far_v_chunks[gi];
                ++gi;
            }
        }
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, m_.verify_rows(), [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, m_.verify_rows(), fixed, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * kBatchRows) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return !m_.cut().split() || split_init(err);
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
