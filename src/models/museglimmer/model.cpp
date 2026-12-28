// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every weight to the main card as the release stores it, the
// norms' BF16 weights made fp32 factors, the context sized from what the weights leave, the sessions' caches from the KV
// pool.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// Dedicated image-encoder VRAM pool: keeps a picture read possible even when WebView2/browser/desktop capture have taken
// the ordinary free VRAM. 416 MiB fits a full 2691-cell picture (~402 MiB region, scratch included) with headroom, so
// the common full-size image keeps one deterministic token count regardless of ordinary free VRAM; larger pictures are
// sized down once to fit this pool. Allocated after the load plan, out of the slack the old build left after loading.
constexpr uint64_t kVisionReserveBytes = 416ull << 20;
constexpr int64_t kHostHeadChunk = 8192;   // 64 x 128-row NVFP4 tiles (~29.3 MiB VRAM staging)
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeQ2_0 = 42;
constexpr int kTypeNvfp4Planes = 45;

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8, nvfp4 or zha)
KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : (kv == "int8" || kv == "zha") ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) {
    if (g.hierarchical && !window) return zha::summary_step(g.n_kv);
    return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd);
}

// Cells of each global layer kept in VRAM under --kv-resident (at least ring_cells(g) so ring layers stay fully backed).
int64_t resident_cells(const Geometry& g, int64_t context, int64_t kv_resident, KvPagerMode pager = KvPagerMode::Off) {
    if (kv_resident <= 0 || kv_resident >= context) return context;
    int64_t r = std::max<int64_t>(kv_resident, ring_cells(g));
    if (pager != KvPagerMode::Off) r = ((r + kKvPageMask) / kKvPageCells) * kKvPageCells;
    return std::min(context, r);
}

bool resolve_pager(const model::LoadRequest& req, const Geometry& g, int64_t want, bool split, int64_t& kv_near,
                   KvPagerMode& mode, int64_t& far_budget, int64_t& sink, int64_t& recent, std::string& err) {
    mode = kv_pager_of(req.kv_pager);
    kv_near = split ? want : resident_cells(g, want, req.kv_resident, mode);
    far_budget = std::clamp<int64_t>(((req.kv_far_budget + kKvPageMask) / kKvPageCells) * kKvPageCells,
                                     kKvPageCells, (int64_t) kMaxStickyPages * kKvPageCells);
    sink = std::max<int64_t>(0, (req.kv_sink / kKvPageCells) * kKvPageCells);
    recent = std::max<int64_t>(kKvPageCells, (req.kv_recent / kKvPageCells) * kKvPageCells);
    if (mode == KvPagerMode::Off) return true;
    if (split) {
        err = "--kv-pager " + req.kv_pager + " requires a single GPU (not --gpu-mode split)";
        return false;
    }
    if (req.sessions > 1) {
        err = "--kv-pager " + req.kv_pager + " requires a single concurrent session (sessions <= 1)";
        return false;
    }
    if (req.kv_resident < 2048) {
        err = "--kv-pager " + req.kv_pager + " requires --kv-resident >= 2048";
        return false;
    }
    if (kv_near >= want) {
        mode = KvPagerMode::Off;
        return true;
    }
    if (kv_near <= 16384) recent = std::max<int64_t>(2 * kKvPageCells, ((kv_near / 4) / kKvPageCells) * kKvPageCells);
    if (sink + recent > kv_near - kKvPageCells) {
        recent = std::max<int64_t>(kKvPageCells, kv_near - kKvPageCells - sink);
        if (sink + recent > kv_near - kKvPageCells) sink = std::max<int64_t>(0, kv_near - kKvPageCells - recent);
    }
    return true;
}

// One conversation's caches and fixed region in VRAM at `context` positions (global layers capped at `near`).
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, int64_t kv_near = 0) {
    const uint64_t g_cells = kv_near > 0 && kv_near < context ? (uint64_t) kv_near : (uint64_t) context;
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l)
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : g_cells);
    return n;
}

}  // namespace

void pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int l0, int l1) {
    full.clear();
    ring.clear();
    ring_cap = ring_cells(g);
    for (int l = l0; l < (l1 < 0 ? g.n_layers : l1); ++l) {
        std::vector<uint64_t>& to = g.swa[(size_t) l] ? ring : full;
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
        to.push_back(cell_bytes(g, kv, g.swa[(size_t) l]));
    }
}

namespace {
uint64_t logits_bytes(const Geometry& g, int rows) { return (uint64_t) rows * g.n_vocab * 4 + 1024; }
uint64_t ring_stride(const DraftGeometry& d) { return ((uint64_t) draft_ring_cells(d) * d.n_kv * d.hd * 2 + 255) & ~(uint64_t) 255; }
}  // namespace

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, int rows) {
    return logits_bytes(g, rows) + (drafter && g.draft.layers > 0 ? 2 * (uint64_t) g.draft.layers * ring_stride(g.draft) : 0);
}

void pool_draft_rings(const Geometry& g, int rows, uint8_t* at, std::vector<uint16_t*>& dk, std::vector<uint16_t*>& dv) {
    const uint64_t st = ring_stride(g.draft);
    uint8_t* p = at + logits_bytes(g, rows);
    dk.assign((size_t) g.draft.layers, nullptr);
    dv.assign((size_t) g.draft.layers, nullptr);
    for (int l = 0; l < g.draft.layers; ++l) {
        dk[(size_t) l] = (uint16_t*) (p + 2 * (uint64_t) l * st);
        dv[(size_t) l] = (uint16_t*) (p + (2 * (uint64_t) l + 1) * st);
    }
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows, uint64_t gran, int l0, int l1,
                                  bool main, int64_t resident) {
    const Geometry& g = pack.geo;
    const int64_t kv_near = resident > 0 && resident < context ? resident : context;
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap, l0, l1);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    const uint64_t fixed = main ? pool_fixed_bytes(g, drafter, rows) : 0, full_b = stride(full), ring_b = stride(ring);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = kv_near;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, kv_near) * full_b, gran) +
               core::kv_pages((uint64_t) std::min(p, ring_cap) * ring_b, gran);
    };
    return s;
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    if (g.native) {
        partial = (size_t) kRows * 4 * std::max({E, qd, (int64_t) g.n_ff, (int64_t) g.draft.n_ff});
        if (g.draft.layers == 0) return;
    }
    wg::Call c[5];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = g.vocab_rows();                                // the head
    size_t p = 0, t = 0;
    if (!mx8) {   // an 8-bit pack's text products are not window_gemm's
        for (const wg::Call& x : c) {
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    }
    const DraftGeometry& d = g.draft;
    if (d.layers == 0) return;
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[7];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    for (const wg::Call& x : dc) {
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

MuseGlimmerModel::MuseGlimmerModel() = default;

MuseGlimmerModel::~MuseGlimmerModel() {
    for (cudaStream_t s : clear_streams_)
        if (s) cudaStreamDestroy(s);
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    for (void* host : pinned_) cudaFreeHost(host);
    for (void* p : pinned_host_) cudaFreeHost(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

void* MuseGlimmerModel::pinned_mapped_buf(uint64_t bytes, void*& dev_out) {
    const core::OnDevice on(load_dev_);
    void* host_p = nullptr;
    dev_out = nullptr;
    if (cudaHostAlloc(&host_p, bytes, cudaHostAllocMapped) != cudaSuccess) return nullptr;
    if (cudaHostGetDevicePointer(&dev_out, host_p, 0) != cudaSuccess) {
        cudaFreeHost(host_p);
        return nullptr;
    }
    pinned_host_.push_back(host_p);
    return host_p;
}

// A norm's BF16 weights as the fp32 factors the kernels read: 1 + w for a layer's centered norms, w for the final one.
float* MuseGlimmerModel::norm(const std::string& name, bool centered, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    const TensorRef* t = pack_.find(name);
    if (pack_.geo.native) {
        if (!t || t->type != kTypeF32 || t->bytes != (uint64_t) E * 4) {
            err = name + " must contain folded F32 norm factors";
            return nullptr;
        }
        std::vector<float> factors((size_t) E);
        float* p = (float*) device_buf(t->bytes);
        if (!p || !platform::pread_all(fd_, factors.data(), t->bytes, t->offset) ||
            core::device_copy(p, factors.data(), t->bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot load " + name;
            return nullptr;
        }
        return p;
    }
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) E * 2) {
        err = name + (t ? " is not BF16 [n_embd]" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) E);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) E);
    for (int64_t i = 0; i < E; ++i) {
        uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        float w;
        std::memcpy(&w, &u, 4);
        f[(size_t) i] = centered ? 1.0f + w : w;
    }
    float* p = (float*) device_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

float* MuseGlimmerModel::small_f32(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != 4) {
        err = name + (t ? " is not one F32" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
                           bool mapped_host) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (pack_.geo.native) {
        namespace bk = basalt::kernels;
        const int ty = t ? t->type : -1;
        const bool draft = name.compare(0, 7, "dflash.") == 0;
        const bool embed = name == "token_embd";
        if (ty == 40) {
            const auto* s = pack_.find(name + ".scale");
            if (embed || !s || s->type != kTypeF32 || s->bytes != sizeof(float) ||
                !platform::pread_all(fd_, &m.gguf_scale, sizeof(float), s->offset) ||
                !std::isfinite(m.gguf_scale) || m.gguf_scale <= 0) {
                err = "unsupported NVFP4 embedding or invalid scale for " + name;
                return false;
            }
        }
        const bool ok = draft ? (ty == 2 || ty == 8 || ty == 12 || ty == 13 || ty == 14 || ty == kTypeBF16)
                              : ((ty >= 6 && ty <= 8) || (ty >= 10 && ty <= 14) || (ty >= 16 && ty <= 23) ||
                                 ty == 29 || ty == kTypeBF16 || ty == 40 || ty == kTypeQ2_0);
        const uint64_t rb = ty == 2 ? bk::native_mmvq_weight_bytes(ty, (int) K, 1) : bk::iq_row_bytes(ty, K);
        if (!ok || K <= 0 || K % 256 || rows <= 0 || !rb || t->bytes != rb * rows || t->shape.size() != 2 ||
            t->shape[0] != (uint64_t) K || t->shape[1] != (uint64_t) rows ||
            (!draft && !embed && name != "output" && ty != kTypeBF16 && !prefill::mmq::fits(ty, rows))) {
            err = "missing, invalid or unsupported GGUF matrix " + name;
            return false;
        }
    } else if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void *p = nullptr, *host = nullptr;
    if (mapped_.count(t->name)) {
        if (cudaHostAlloc(&host, t->bytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&p, host, 0) != cudaSuccess) {
            if (host) cudaFreeHost(host);
            cudaGetLastError();
            err = "cannot map host memory for " + name;
            return false;
        }
        pinned_.push_back(host);
        mapped_copies_.push_back({&m, host, t->bytes});
    } else if (mapped_host) {
        host = pinned_mapped_buf(t->bytes, p);
        if (!host) {
            err = "out of pinned host memory loading " + name;
            return false;
        }
    } else if (!(p = device_buf(t->bytes))) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    if (host) it.host = static_cast<uint8_t*>(host);
    else it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    if (!host) weight_bytes_ += t->bytes;
    m.type = t->type;
    if (m.native()) return true;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mx8_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                               std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows) {
        err = name + ".weight" + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.scale = nullptr;
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    return true;
}

bool MuseGlimmerModel::proj_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                Mat& nv, StqMat& stq, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    int rate_n = 0;
    if (t && stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq" || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
            t->bytes != stq_pair_blob_bytes(rows, K, rate_n)) {
            err = name + ".weight: malformed STQ_PAIR1 tensor";
            return false;
        }
        void* p = device_buf(t->bytes);
        if (!p) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        it.dev = p;
        it.device = load_dev_;
        reads.add(it);
        stq.blob = static_cast<const uint8_t*>(p);
        stq.rows = rows;
        stq.K = K;
        stq.rate_n = rate_n;
        stq.bytes = t->bytes;
        weight_bytes_ += t->bytes;
        return true;
    }
    return mat(name, rows, K, reads, file, nv, err);
}

// One plain GGUF slot: attach_bytes includes lay_own. Budget the same three page-rounded
// regions and graph allowance as attach(). place_native still protects against allocator drift.
static bool exact_slot(const Geometry& g, int sessions, bool drafter) {
    return g.native && sessions == 1 && !drafter;
}

uint64_t conversation_budget(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, uint64_t gran) {
    if (exact_slot(pack.geo, sessions, drafter))
        return kv_floor_shape(pack, kv, context, sessions, drafter, kRows, gran).plan.conv(context) + kSessionGraphs;
    return kSessionOwn + conv_bytes(pack.geo, context, kv, drafter, kRows);
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8, int rows,
                      int64_t kv_resident, KvPagerMode kv_pager, int64_t kv_far_budget) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    // 32 MiB of plan headroom (was 256, then 64): the per-slot graph/KV floor and CUDA
    // runtime already live in the pool budget; 64 MiB still left standard 3.5 light +
    // 400K + spec16 ~47 MiB short on a 16 GiB card when desktop apps held VRAM.
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_resident, kv_pager, kv_far_budget) +
           (exact_slot(g, sessions, drafter) ? 0 : 32 * kMiB);
}

namespace {
// Dense STQ packs on a 16 GB card: which weights live in pinned host memory (BASALT_STQ_MAPPED).
//   light (default): the embedding and the drafter's two selector tables (~918 MiB). Every drafter block stays on
//          the card, so decode windows never stream one over PCIe -- the 3.00 bpw pack's patch (200K-128K, spec 16).
//   ext:   light plus the drafter's first block's FFN, its second block's FFN and attention projections (~1383 MiB).
//          The 3.50 bpw pack's own patch: it needs the extra room for 64K + spec 16 or for the 3.00 pack's 256K.
//   full:  the whole DFlash drafter (5 blocks' projections and convolutions, 5 fc projections, selector.hidden,
//          selector tables) plus the embedding (~2504 MiB). Only for the 3.50 bpw pack at 200K + spec 16; the
//          drafter is then read over PCIe every window, so decode is slow (prefer --spec 0 for that case).
enum class StqMapped { Light, Ext, Full };
StqMapped stq_mapped_mode() {
    static const StqMapped mode = [] {
        const char* e = std::getenv("BASALT_STQ_MAPPED");
        if (!e) return StqMapped::Light;
        if (std::strcmp(e, "full") == 0 || std::strcmp(e, "all") == 0) return StqMapped::Full;
        if (std::strcmp(e, "ext") == 0 || std::strcmp(e, "more") == 0 || std::strcmp(e, "13") == 0) return StqMapped::Ext;
        return StqMapped::Light;
    }();
    return mode;
}
std::vector<std::string> stq_mapped_names(const Geometry& g, bool draft, StqMapped mode) {
    std::vector<std::string> v{"token_embd.weight"};
    if (!draft || g.draft.layers <= 0) return v;
    v.push_back("dflash.selector.pred");
    v.push_back("dflash.selector.succ");
    if (mode != StqMapped::Light) {
        for (const char* n : {"dflash.blk.0.ffn_gate.weight", "dflash.blk.0.ffn_up.weight", "dflash.blk.0.ffn_down.weight",
                              "dflash.blk.1.ffn_gate.weight", "dflash.blk.1.ffn_up.weight", "dflash.blk.1.ffn_down.weight",
                              "dflash.blk.1.attn_q.weight", "dflash.blk.1.attn_k.weight",
                              "dflash.blk.1.attn_v.weight", "dflash.blk.1.attn_output.weight"})
            v.push_back(n);
    }
    if (mode == StqMapped::Full) {
        v.push_back("dflash.selector.hidden.weight");
        for (int j = 0; j < kTaps; ++j) v.push_back("dflash.fc." + std::to_string(j) + ".weight");
        for (int l = 0; l < g.draft.layers; ++l) {
            const std::string b = "dflash.blk." + std::to_string(l) + ".";
            for (const char* n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                  "attn_conv.weight", "ffn_conv.weight"})
                v.push_back(b + n);
        }
    }
    return v;
}
uint64_t card_weights(const Pack& pack, int64_t want, bool drafter) {
    const Geometry& g = pack.geo;
    uint64_t weights = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // the drafter's below; vision staged in RAM
        if (g.native && name.ends_with(".scale")) continue;  // GGUF multipliers stay on the host
        if (!g.native && t.type == kTypeBF16) {   // release norms widen to fp32, GGUF matrices stay BF16
            weights += core::cuda_malloc_bytes(t.bytes * 2);
            continue;
        }
        if (name.ends_with(".ffn_up.input_scale")) continue;   // the prompt path reads gate's for both
        weights += core::cuda_malloc_bytes(t.bytes);
    }
    if (drafter) weights += drafter_card_bytes(pack);
    weights += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    return weights;
}

uint64_t place_native(const Pack& pack, uint64_t free, uint64_t need, uint64_t budget, uint64_t& weights,
                      std::set<std::string>* mapped) {
    if (!pack.geo.native || free <= need) return 0;
    need += std::min<uint64_t>(128 * kMiB, free - need);
    uint64_t pinned = 0;
    const auto take = [&](const TensorRef& t) {
        if (weights <= free - need || t.bytes > budget - pinned) return;
        pinned += t.bytes;
        weights -= core::cuda_malloc_bytes(t.bytes);
        if (mapped) mapped->insert(t.name);
    };
    if (const auto* t = pack.find("token_embd.weight")) take(*t);
    for (const auto& [name, t] : pack.tensors) {
        if (weights <= free - need) break;
        if (name.starts_with("blk.") && t.shape.size() == 2) take(t);
    }
    return pinned;
}

uint64_t slot_room(const Geometry& g, int sessions, KvType kv, bool draft) {
    return (uint64_t) std::max(0, sessions - 1) * conv_bytes(g, 256, kv, draft, kRows);
}

uint64_t mapped_budget(uint64_t available, uint64_t limit) {
    const uint64_t room = available > 4 * kGiB ? available - 4 * kGiB : 0;
    return std::min(room, limit ? limit : 4 * kGiB);
}
}  // namespace

model::Result MuseGlimmerModel::plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    load_dev_ = device_;
    kv_ = kv_type_of(req.kv);
    pack_.geo.hierarchical = req.kv == "zha";
    const Geometry& g = pack_.geo;
    if (g.hierarchical) {
        if (req.sessions > 1 || req.gpus.cards.size() > 1 || req.spec > 0 || req.draft)
            return {model::Status::Error, "--kv zha needs one session, one GPU and --spec 0"};
        const int64_t length = req.max_context > 0 ? req.max_context : kDefaultContext;
        const int slots = g.n_layers, layers = (int) std::count(g.swa.begin(), g.swa.end(), false);
        if (length > g.context_length && g.context_length > 0)
            return {model::Status::Error, "--kv zha: requested context exceeds the pack limit"};
        bool known = false;
        const uint64_t available = platform::ram_budget(&known);
        const uint64_t budget = known ? available : UINT64_MAX;
        if (!hierarchy_.init(false, g.n_kv, slots, layers, length, budget, err))
            return {model::Status::Error, "museglimmer: " + err};
        basalt::log::info("basalt museglimmer", "experimental ZHA: %llu MiB mapped INT8 leaves, %d global layers, approximate attention",
                          (unsigned long long) ((2ull * layers * length * zha::row_bytes(false, g.n_kv)) >> 20), layers);
    }
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    // [split] the cut before the weights: each layer's weights and cells on its card
    cut_ = CardCut{};
    cut_.n_layers = g.n_layers;
    cut_.devices = {device_};
    if (req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1) {
        if (g.native) return {model::Status::Error, "museglimmer: native GGUF packs require a single card"};
        split_want_ = want;
        split_vision_ = vision_room(pack_, req.vision, req.draft && g.draft.layers > 0);
        if (!split_open(req.gpus, err)) return {model::Status::Error, err};
    }
    desc_.arch = "museglimmer";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "museglimmer: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    const int64_t E = g.n_embd, Vr = g.vocab_rows();
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;

    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    if (g.native) {
        const bool draft = req.draft && g.draft.layers > 0;
        size_t free = 0, total = 0;
        core::gpu_mem_info(&free, &total);
        const auto reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                           models::kMuseglimmerReserve.mib, 0);
        const int slots = std::max(req.sessions, 1);
        const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
        const uint64_t need = shared_bytes(g, want, kv_, slots, draft, pack_.has_stq, pack_.mx8, kRows) +
                              (uint64_t) reserve.mib * kMiB + vision_room(pack_, req.vision, draft) +
                              conversation_budget(pack_, want, kv_, slots, draft, gran) +
                              slot_room(g, req.sessions, kv_, draft);
        uint64_t weights = card_weights(pack_, want, draft);
        const uint64_t pinned = place_native(pack_, free, need, mapped_budget(platform::available_memory(), req.resident_budget),
                                             weights, &mapped_);
        if (weights > free || need > free - weights)
            return fail("GGUF weights and context exceed available VRAM and mapped RAM budget; try --spec 0 or a smaller quant");
        if (pinned) basalt::log::info("basalt museglimmer", "GGUF: %llu MiB in mapped RAM (%zu matrices before caching)",
                                      (unsigned long long) (pinned >> 20), mapped_.size());
    } else {
        // Dense STQ packs: the set in stq_mapped_names() (light: embedding + selector tables; full: the whole
        // drafter) sits in pinned host memory; the freed VRAM goes to the context.
        const StqMapped stq_mode = stq_mapped_mode();
        const std::vector<std::string> stq_names = stq_mapped_names(g, req.draft && g.draft.layers > 0, stq_mode);
        for (const auto& n : stq_names)
            if (pack_.find(n)) mapped_.insert(n);
        uint64_t pinned = 0;
        for (const auto& n : stq_names)
            if (const TensorRef* t = pack_.find(n); t && mapped_.count(t->name)) pinned += t->bytes;
        if (pinned) basalt::log::info("basalt museglimmer", "STQ: %llu MiB in mapped RAM (%zu matrices)%s",
                                      (unsigned long long) (pinned >> 20), mapped_.size(),
                                      stq_mode == StqMapped::Full ? " [full drafter]"
                                                                  : stq_mode == StqMapped::Ext ? " [more drafter]" : "");
        if (pack_.has_stq) {
            const int fp8 = stq_prompt_fp8_level();
            if (fp8 >= 2) {
                basalt::log::info("basalt museglimmer",
                                  "STQ prompt: FP8 E4M3 (attention + MLP, BASALT_STQ_PROMPT=fp8)");
            } else if (fp8 == 1) {
                basalt::log::info("basalt museglimmer", "STQ prompt: FP8 E4M3 (MLP only, BASALT_STQ_PROMPT=fp8-mlp)");
            } else if (stq_prompt_i8_level()) {
                basalt::log::info("basalt", "STQ prompt: INT8 W8A8 tensor cores (attention + MLP, BASALT_STQ_PROMPT=i8)");
            } else {
                const int acc = stq_prompt_f16acc_level();
                basalt::log::info("basalt museglimmer", "STQ prompt: %s",
                                  acc >= 2 ? "FP16-accumulate (attention + MLP, BASALT_STQ_PROMPT)"
                                           : acc == 1 ? "FP16-accumulate (MLP only, BASALT_STQ_PROMPT)"
                                                      : "FP16->FP32");
            }
        }
    }
    if (pack_.mx8) {
        if (!mx8_mat("token_embd", Vr, E, reads, file, embd_, err) || !mx8_mat("output", Vr, E, reads, file, head_, err))
            return fail(err);
    } else {
        if (!mat("token_embd", Vr, E, reads, file, embd_, err, /*mapped_host=*/flags_.host_tables)) return fail(err);
        if (flags_.host_head) {
            if (!mat("output", Vr, E, reads, file, head_, err, /*mapped_host=*/true)) return fail(err);
            // pinned_mapped_buf() put the host planes last: keep them for the streamed head product
            head_host_ = static_cast<const uint8_t*>(pinned_host_.back());
            head_stage_rows_ = std::min<int64_t>(kHostHeadChunk, Vr);
            const uint64_t stage_bytes = (uint64_t) basalt::kernels::nvfp4p::bytes(head_stage_rows_, E);
            head_stage_ = static_cast<uint8_t*>(device_buf(stage_bytes));
            if (!head_stage_) return fail("out of device memory for --host-head staging buffer");
            weight_bytes_ += stage_bytes;
        } else if (!mat("output", Vr, E, reads, file, head_, err)) {
            return fail(err);
        }
    }
    // [split] the final norm runs in the last layer's ffn_end: on that layer's card
    load_dev_ = device_of(card_of(g.n_layers - 1));
    if (!(output_norm_ = norm("output_norm.weight", false, err))) return fail(err);
    load_dev_ = device_;
    if (req.draft && g.draft.layers > 0 && !load_drafter(reads, file, err)) return fail(err);
    // the window layers' rotary tables for the longest context the model takes (a global layer rotates nothing), on
    // every card
    {
        std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
        rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
        rope_swa_.clear();
        for (int c = 0; c < cut_.cards(); ++c) {
            load_dev_ = device_of(c);
            float* dl = (float*) device_buf(lo.size() * 4);
            float* dh = (float*) device_buf(hi.size() * 4);
            if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the rotary tables");
            rope_swa_.push_back({dl, dh});
        }
    }
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        load_dev_ = device_of(card_of(l));
        w.rope = w.sh.window > 0 ? rope_swa_[(size_t) card_of(l)] : rope_full_;
        const uint64_t before = weight_bytes_;
        if (g.native) {
            if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) || !mat(b + "attn_gate", qd, E, reads, file, w.attn_gate, err) ||
                !mat(b + "attn_k", kd, E, reads, file, w.k, err) || !mat(b + "attn_v", kd, E, reads, file, w.v, err))
                return fail(err);
            if (!proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
                !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
                !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
                !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
                return fail(err);
        } else if (pack_.mx8) {
            if (!mx8_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, err) ||
                !mx8_mat(b + "attn_output", E, qd, reads, file, w.o, err) ||
                !mx8_mat(b + "ffn_gate_up", 2 * (int64_t) g.n_ff, E, reads, file, w.gate_up, err) ||
                !mx8_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, err))
                return fail(err);
        } else if (!proj_mat(b + "attn_qgkv", 2 * qd + 2 * kd, E, reads, file, w.qgkv, w.stq_qgkv, err) ||
            !proj_mat(b + "attn_output", E, qd, reads, file, w.o, w.stq_o, err) ||
            !proj_mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, w.stq_gate, err) ||
            !proj_mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, w.stq_up, err) ||
            !proj_mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, w.stq_down, err))
            return fail(err);
        const bool g_stq = w.stq_gate.blob != nullptr, u_stq = w.stq_up.blob != nullptr, d_stq = w.stq_down.blob != nullptr;
        if (g_stq != u_stq || g_stq != d_stq)
            return fail(b + "ffn: mixed STQ_PAIR1 and NVFP4 within one layer's MLP is not supported");
        layer_bytes_.push_back(weight_bytes_ - before);
        // [split] a layer's attention norm runs in the layer before's ffn_end (layer 0's in the embedding's step): on that
        // layer's card
        load_dev_ = device_of(card_of(std::max(l - 1, 0)));
        w.attn_norm = norm(b + "attn_norm.weight", true, err);
        load_dev_ = device_of(card_of(l));
        if (!w.attn_norm || !(w.post_attn = norm(b + "post_attention_norm.weight", true, err)) ||
            !(w.ffn_norm = norm(b + "ffn_norm.weight", true, err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", true, err)))
            return fail(err);
        if (g.native || pack_.mx8) continue;   // no static activation scales: GGUF / MXFP8 packs round per block
        const bool need_gu_scale = !w.stq_gate.blob || !w.stq_up.blob;
        const bool need_down_scale = !w.stq_down.blob;
        if (need_gu_scale || pack_.find(b + "ffn_gate.input_scale")) {
            if (!(w.in_gate_up = small_f32(b + "ffn_gate.input_scale", reads, file, err))) return fail(err);
        }
        if (need_down_scale || pack_.find(b + "ffn_down.input_scale")) {
            if (!(w.in_down = small_f32(b + "ffn_down.input_scale", reads, file, err))) return fail(err);
        }
    }
    if (pack_.has_stq) {
        for (int c = 0; c < cut_.cards(); ++c) {
            const core::OnDevice on(device_of(c));
            stq_dense_prepare_device();
        }
    }
    load_dev_ = device_;

    // [vision] the tower's weights staged in page-locked RAM; it keeps none of the card: a request's pictures borrow their
    // region from the prompt path's buffers (Session::encode_image) and give it back; only what those do not cover of the
    // region stays free beside the caches. What staging leaves on the card (the encoder's kernels, streams and product
    // handle) comes out of the card's spare, which is there for the kernels' modules: at most half of it, so the graphs
    // and scratch allocated after the plan keep the other half.
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    uint64_t vision_extra = 0, vision_modules = 0;
    int64_t kv_near = want;
    KvPagerMode pager = KvPagerMode::Off;
    int64_t far_budget = 16384, sink = 256, recent = 8192;
    if (!resolve_pager(req, g, want, cut_.split(), kv_near, pager, far_budget, sink, recent, err)) return fail(err);
    const bool streaming = kv_near < want;
    const bool paged = pager != KvPagerMode::Off;
    if (req.vision) {
        vision::Geometry vg;
        const core::Json* kv = pack_.file.meta().get("gguf_kv");
        if (!kv || !vision::read_geometry(*kv, g.n_embd, g.rms_eps, vg, err)) return fail("--vision: the pack has no image encoder: " + err);
        const vision::TensorFind find = [this](const std::string& n, int& type, uint64_t& off, uint64_t& bytes) {
            const TensorRef* t = pack_.find(n);
            if (!t) return false;
            type = t->type, off = t->offset, bytes = t->bytes;
            return true;
        };
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_mem_info(&before, &total);
        if (!vis_.stage(vg, fd_, find, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, asked / 2);
        const int64_t stage_cells =
            cut_.split() ? 0 : paged ? std::min<int64_t>(want, kPromptStripCells) : (kv_ != KvType::F16 || streaming) ? want : 0;
        const uint64_t extra_lent =
            far_slab_bytes(g, want, kv_, std::max(req.sessions, 1), cut_.split(), kv_near, pager, far_budget);
        vision_extra = vision_room(pack_, true, has_drafter(), stage_cells, paged, extra_lent);
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) (PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8, paged) + extra_lent) / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    pools_.clear();
    for (int c = 0; c < cut_.cards(); ++c) pools_.push_back(std::make_unique<core::SharedKvPool>());
    if (cut_.split()) return split_fit(want, vision_extra, vision_modules);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    program::log_vram_reserve("basalt museglimmer", reserve);
    const uint64_t spare = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    card_spare_ = spare;
    pool_spares_ = {spare + vision_extra};
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t one_conv =
        shared_bytes(g, want, kv_, (int) n_sess, has_drafter(), pack_.has_stq, pack_.mx8, verify_rows(), kv_near, pager, far_budget) +
        spare + vision_extra +
        (exact_slot(g, (int) n_sess, has_drafter())
             ? conversation_budget(pack_, want, kv_, (int) n_sess, has_drafter(), gran)
             : kSessionOwn + conv_bytes(g, want, kv_, has_drafter(), verify_rows(), kv_near));
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(pack_, kv_, want, (int) n_sess, has_drafter(), verify_rows(), gran, 0, -1, true, kv_near);
    floor_shapes_ = {floor_shape_};
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(kv_near)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extras_ = {laid[0].extra};
    ctx_ = want;
    kv_resident_ = kv_near;
    kv_pager_ = pager;
    kv_far_budget_ = far_budget;
    kv_sink_ = sink;
    kv_recent_ = recent;
    if (streaming) {
        if (paged) {
            basalt::log::info("basalt museglimmer", "KV pager (%s): %lld near cells (sink=%lld, recent=%lld), %lld far cells (%.0f MiB RAM), far_budget=%lld",
                              pager == KvPagerMode::KvMem ? "kvmem" : "hot", (long long) kv_near, (long long) sink, (long long) recent,
                              (long long) (want - kv_near), (double) (want - kv_near) * (double) position_bytes() / (double) kMiB,
                              (long long) far_budget);
        } else {
            basalt::log::info("basalt museglimmer", "KV streaming: %lld global cells resident in VRAM, %lld in mapped pinned-RAM (%.0f MiB/slot)",
                              (long long) kv_near, (long long) (want - kv_near),
                              (double) (want - kv_near) * (double) position_bytes() / (double) kMiB);
        }
    }
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card (projections, embedding and head); context %lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB,
                      g.native ? "GGUF" : pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4 as the release stores them", (long long) ctx_,
                      (unsigned long long) n_sess, g.hierarchical ? "zha" : kv_name(kv_));
    return {};
}

uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region) {
    uint64_t used = 0, end = prompt;
    size_t kept = 0;
    for (auto copy : copies) {
        const uint64_t padding = (256 - end % 256) % 256;
        if (end > region || padding > region - end) break;
        copy.offset = end + padding;
        if (copy.bytes > region - copy.offset) continue;
        end = copy.offset + copy.bytes;
        used += copy.bytes;
        copies[kept++] = copy;
    }
    copies.resize(kept);
    return used;
}

bool MuseGlimmerModel::restore_projections() const {
    for (const auto& c : vision_copies_)
        if (core::device_copy(shared_region_ + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    const bool cache = cards == 1 && exact_slot(geo(), std::max(1, req.sessions), has_drafter()) && !mapped_copies_.empty();
    if (cache && mapped_copies_.front().mat == &embd_)
        std::rotate(mapped_copies_.begin(), mapped_copies_.begin() + 1, mapped_copies_.end());
    if (cache && vis_.staged()) {
        vision_copies_ = mapped_copies_;
        const uint64_t region = vis_.region_bytes();
        const bool paged = kv_pager_ != KvPagerMode::Off;
        const int64_t stage_cells = paged ? std::min<int64_t>(ctx_, kPromptStripCells)
                                          : (kv_ != KvType::F16 || kv_resident_ < ctx_) ? ctx_ : 0;
        const uint64_t cached =
            place_vision_copies(vision_copies_, PromptPath::bytes(geo(), false, pack_.has_stq, stage_cells, pack_.mx8, paged), region);
        if (cached) {
            shared_region_ = static_cast<uint8_t*>(device_buf(region));
            if (shared_region_) {
                if (!restore_projections()) return {model::Status::Error, "museglimmer: cannot populate vision workspace"};
                for (const auto& c : vision_copies_) c.mat->w = shared_region_ + c.offset;
                vis_.set_workspace(shared_region_);
                pool_spares_[0] = card_spare_;
                basalt::log::info("basalt museglimmer", "GGUF: %llu MiB (%zu mapped matrices) cached in vision workspace",
                                  (unsigned long long) (cached >> 20), vision_copies_.size());
            } else {
                cudaGetLastError();
                basalt::log::warn("basalt museglimmer", "cannot share the vision workspace, keeping weights mapped");
            }
        }
    }
    clear_streams_.assign((size_t) cards, nullptr);
    if (cards == 1 && vis_.staged()) {
        const core::OnDevice on(device_of(0));
        // The prompt path's buffers already lend ~0.8-1.1 GiB to the image encoder, more than a
        // full 0.50 GiB picture region. Keep a dedicated pool off by default so tight 3.5 light
        // setups keep the VRAM for decode/KV; an explicit BASALT_VISION_RESERVE_MIB can opt in.
        int reserve_mib = 0;
        if (const char* e = std::getenv("BASALT_VISION_RESERVE_MIB")) {
            reserve_mib = std::atoi(e);
            if (reserve_mib < 0) reserve_mib = 0;
            if ((uint64_t) reserve_mib > (kVisionReserveBytes >> 20)) reserve_mib = (int) (kVisionReserveBytes >> 20);
        }
        if (reserve_mib > 0 && vis_.set_reserve_bytes((size_t) reserve_mib * kMiB)) {
            const uint64_t rb = vis_.reserve_bytes();
            pool_spares_[0] = pool_spares_[0] > rb ? pool_spares_[0] - rb : 0;
            basalt::log::info("basalt museglimmer", "image encoder: dedicated VRAM reserve %.0f MiB allocated (pictures up to this "
                              "size read without needing free VRAM; larger ones shrink to fit)", (double) rb / (double) kMiB);
        } else if (reserve_mib > 0) {
            basalt::log::warn("basalt museglimmer", "image encoder: cannot allocate a %d MiB dedicated VRAM reserve; using free VRAM",
                              reserve_mib);
        } else {
            basalt::log::info("basalt museglimmer", "image encoder: dedicated VRAM reserve disabled; pictures borrow the prompt path's buffers");
        }
    }
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const auto one_conv = [&](int c) { return floor_shapes_[(size_t) c].plan.conv(kv_resident_) + kSessionGraphs; };
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while every card's pool keeps one
        // conversation of the whole context
        bool short_of = false;
        for (int c = 0; c < cards && i > 0; ++c) {
            const core::OnDevice on(device_of(c));
            short_of |= pool_room(c) < one_conv(c) + (c == 0 ? kSessionOwn : 0) + floor_extras_[(size_t) c];
        }
        if (short_of) {
            basalt::log::info("basalt museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    if (cache) {
        const uint64_t keep = one_conv(0) + floor_extras_[0];
        uint64_t room = pool_room(), remaining = 0, cached = 0;
        size_t count = 0;
        struct ExtraCached {
            Mat* mat;
            const void* host;
            void* dst;
            uint64_t bytes;
        };
        std::vector<ExtraCached> extra_cached;
        auto shared = vision_copies_.begin();   // place_vision_copies preserves the load order
        for (const auto& c : mapped_copies_) {
            if (shared_region_ && shared != vision_copies_.end() && shared->mat == c.mat) {
                ++shared;
                cached += c.bytes;
                continue;
            }
            if (room >= keep && core::cuda_malloc_bytes(c.bytes) <= room - keep) {
                auto* dst = static_cast<uint8_t*>(device_buf(c.bytes));
                if (dst) {
                    room = pool_room();
                    if (room >= keep) {
                        if (core::device_copy(dst, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                            return {model::Status::Error, "museglimmer: cannot cache a mapped weight"};
                        c.mat->w = dst;
                        cached += c.bytes;
                        extra_cached.push_back({c.mat, c.host, dst, c.bytes});
                        room = pool_room();
                        continue;
                    }
                    cudaFree(dst);
                    dev_.pop_back();
                } else {
                    cudaGetLastError();
                }
                room = pool_room();
            }
            remaining += c.bytes;
            ++count;
        }
        // Roll back optional cached matrices if allocator rounding or driver allocation drift
        // left pool_room() below what one full-context conversation needs.
        size_t evicted = 0;
        while (!extra_cached.empty() && pool_room(0) < keep && !dev_.empty() && dev_.back().second == extra_cached.back().dst) {
            const ExtraCached back = extra_cached.back();
            extra_cached.pop_back();
            back.mat->w = static_cast<uint8_t*>(const_cast<void*>(back.host));
            cudaFree(back.dst);
            dev_.pop_back();
            cached -= back.bytes;
            remaining += back.bytes;
            ++count;
            ++evicted;
        }
        if (evicted)
            basalt::log::info("basalt museglimmer", "GGUF: released %zu cached %s back to mapped RAM to preserve KV room",
                              evicted, evicted == 1 ? "matrix" : "matrices");
        basalt::log::info("basalt museglimmer", "GGUF text: %.2f GiB on device including %llu MiB cached, %llu MiB (%zu %s) over PCIe",
                          (double) (weight_bytes_ + cached) / (double) kGiB, (unsigned long long) (cached >> 20),
                          (unsigned long long) (remaining >> 20), count, count == 1 ? "matrix" : "matrices");
    }
    std::vector<core::KvFloorCheck> floors;
    uint64_t all = 0;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t budget = pool_room(c);
        const core::KvFloorPlan one{1, kv_resident_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal(cards > 1 ? floor_shapes_[(size_t) c].label : "", one, budget); !e.empty())
            return {model::Status::Error, e};
        kv_pool(c).pool.set_budget(budget);
        all += budget;
        if (kv_floor_ != 0) {
            core::KvFloorShape held = floor_shapes_[(size_t) c];
            std::string e;
            if (!core::hold_kv_floor(kv_pool(c), kv_floor_, held, budget, e, true)) return {model::Status::Error, e};
            floors.push_back({&kv_pool(c), (uint64_t) held.plan.slots * kSessionGraphs});
        }
    }
    if (std::string e; !floors.empty() && !core::check_kv_floors(floors, e)) return {model::Status::Error, e};
    int64_t positions = INT64_MAX;   // the card that fills first
    for (int c = 0; c < cards; ++c)
        if (const uint64_t pb = position_bytes(c)) positions = std::min(positions, (int64_t) (kv_pool(c).pool.budget() / pb));
    basalt::log::info("basalt museglimmer", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                      "%lld positions in all (%.1f KiB each)", (double) all / (double) kGiB, cards > 1 ? " over the cards" : "",
                      (double) least_ / (double) kMiB, (long long) (positions == INT64_MAX ? 0 : positions), (double) position_bytes() / 1024.0);
    // Optional VRAM guard: claim spare VRAM after every startup allocation is placed, leaving
    // a small free cushion. Later D3D/browser/Qoder windows then see a nearly full card and
    // WDDM pages their new allocations into shared system RAM instead of competing with the
    // engine. Purely optional (BASALT_VRAM_GUARD_MIB); release on model teardown.
    int guard_mib = 0, guard_keep_mib = 160;
    if (const char* e = std::getenv("BASALT_VRAM_GUARD_MIB")) guard_mib = std::max(0, std::atoi(e));
    if (const char* e = std::getenv("BASALT_VRAM_GUARD_KEEP_MIB")) guard_keep_mib = std::max(64, std::atoi(e));
    if (cards == 1 && guard_mib > 0) {
        const core::OnDevice on(device_of(0));
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const uint64_t keep = (uint64_t) guard_keep_mib * kMiB;
            const uint64_t want = (uint64_t) guard_mib * kMiB;
            if (free_b > keep + 24 * kMiB) {
                const uint64_t take = std::min<uint64_t>(want, free_b - keep);
                if (void* p = device_buf(take)) {
                    cudaMemset(p, 0, take);
                    cudaMemGetInfo(&free_b, &total_b);
                    basalt::log::info("basalt museglimmer", "VRAM guard: %llu MiB allocated (%d MiB requested), %llu MiB left free",
                                      (unsigned long long) (take >> 20), guard_mib, (unsigned long long) (free_b >> 20));
                } else {
                    cudaGetLastError();
                    basalt::log::warn("basalt museglimmer", "VRAM guard: cannot allocate %d MiB, keeping free VRAM", guard_mib);
                }
            } else {
                basalt::log::info("basalt museglimmer", "VRAM guard: skipped, only %llu MiB free and %d MiB should stay free",
                                  (unsigned long long) (free_b >> 20), guard_keep_mib);
            }
        }
    }
    return {};
}

void MuseGlimmerModel::head_gemm(const void* act, int rows, float* out, int64_t ld_out, const kernels::wgemm::Workspace& ws,
                                 cudaStream_t st) const {
    namespace wg = basalt::kernels::wgemm;
    namespace nvfp4p = basalt::kernels::nvfp4p;
    if (!head_host_) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = head_.K;
        c.m[0] = {head_.w, head_.rows, head_.scale, out, ld_out};
        wg::gemm(c, act, rows, ws, st);
        return;
    }
    const int64_t Vr = head_.rows, K = head_.K;
    const size_t code_row = (size_t) (K / 2);
    const size_t scale_row = (size_t) (K / 16);
    const uint8_t* h_codes = head_host_;
    const uint8_t* h_scales = head_host_ + nvfp4p::scale_offset(Vr, K);
    for (int64_t r0 = 0; r0 < Vr; r0 += head_stage_rows_) {
        const int64_t n = std::min(head_stage_rows_, Vr - r0);
        const size_t c_bytes = (size_t) n * code_row;
        const size_t s_bytes = (size_t) n * scale_row;
        const size_t s_off = (size_t) nvfp4p::scale_offset(n, K);
        cudaMemcpyAsync(head_stage_, h_codes + (size_t) r0 * code_row, c_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(head_stage_ + s_off, h_scales + (size_t) r0 * scale_row, s_bytes, cudaMemcpyHostToDevice, st);
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = K;
        c.m[0] = {head_stage_, n, head_.scale, out + r0, ld_out};
        wg::gemm(c, act, rows, ws, st);
    }
}

uint64_t MuseGlimmerModel::position_bytes(int card) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l] && (card < 0 || card_of(l) == card)) n += 2 * cell_bytes(g, kv_, false);
    return n;
}

uint64_t MuseGlimmerModel::pool_room(int card) const {
    size_t free_b = 0, total_b = 0;
    const core::OnDevice on(device_of(card));
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const uint64_t spare = pool_spares_[(size_t) card];
    return free_b > spare ? free_b - spare : 0;
}

uint64_t far_slab_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool split, int64_t kv_near,
                        KvPagerMode pager, int64_t far_budget) {
    if (split || sessions > 1 || kv_near <= 0 || kv_near >= context) return 0;
    int n_global = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) ++n_global;
    const size_t cb = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t prefill_slab = 4 * (size_t) kPromptStripCells * cb;
    size_t slab_bytes = 0;
    if (pager == KvPagerMode::Off) {
        const int64_t fcells = context - kv_near;
        slab_bytes = 4 * (size_t) fcells * cb;
    } else if (pager == KvPagerMode::Hot) {
        slab_bytes = prefill_slab;
    } else if (pager == KvPagerMode::KvMem) {
        const int64_t fcells = std::min<int64_t>(context - kv_near, far_budget);
        const int fslots = std::min<int>(n_global, kMaxGlobalLayers);
        const size_t decode_slab = (size_t) fslots * 2 * (size_t) fcells * cb;
        slab_bytes = std::max(decode_slab, prefill_slab);
    }
    return slab_bytes > 0 ? core::cuda_malloc_bytes(slab_bytes) : 0;
}

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells, bool paged, uint64_t extra_lent) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8, paged) + extra_lent;
    return region > lent ? region - lent : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "museglimmer: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    Geometry g = pack.geo;
    g.hierarchical = ask.kv == "zha";
    if (g.hierarchical && (req.sessions > 1 || ask.cards.size() > 1 || req.spec > 0 || req.draft)) {
        p.reason = "--kv zha needs one session, one GPU and --spec 0";
        return;
    }
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (split && g.native) {
        p.reason = "museglimmer: native GGUF packs require a single card";
        return;
    }
    if (split) {
        plan_split_memory(ask, pack, want, kv, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.weights = card_weights(pack, want, req.draft);
    if (!g.native) {
        // dense STQ: whatever stq_mapped_names() puts in pinned host memory is not charged to the card's weights
        for (const auto& n : stq_mapped_names(g, req.draft && g.draft.layers > 0, stq_mapped_mode()))
            if (const TensorRef* t = pack.find(n)) c.weights -= core::cuda_malloc_bytes(t->bytes);
    } else if (req.host_tables) {
        if (const TensorRef* t = pack.find("token_embd.weight")) {
            c.weights -= core::cuda_malloc_bytes(t->bytes);
            p.host.pinned += t->bytes;
        }
    }
    if (req.host_head) {
        if (const TensorRef* t = pack.find("output.weight")) {
            c.weights -= core::cuda_malloc_bytes(t->bytes);
            p.host.pinned += t->bytes;
            const int64_t sr = std::min<int64_t>(kHostHeadChunk, g.vocab_rows());
            c.weights += core::cuda_malloc_bytes((uint64_t) basalt::kernels::nvfp4p::bytes(sr, g.n_embd));
        }
    }
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const bool drafter = req.draft && g.draft.layers > 0;
    int64_t kv_near = want;
    KvPagerMode pager = KvPagerMode::Off;
    int64_t far_budget = 16384, sink = 256, recent = 8192;
    std::string pager_err;
    if (!resolve_pager(req, g, want, false, kv_near, pager, far_budget, sink, recent, pager_err)) {
        p.why = "museglimmer: " + pager_err;
        p.cards.push_back(c);
        p.host.available = ask.host_available;
        return;
    }
    const bool streaming = kv_near < want;
    const bool paged = pager != KvPagerMode::Off;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int64_t stage_cells = paged ? std::min<int64_t>(want, kPromptStripCells) : (kv != KvType::F16 || streaming) ? want : 0;
    const uint64_t extra_lent = far_slab_bytes(g, want, kv, (int) n_sess, false, kv_near, pager, far_budget);
    c.reserve = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, drafter, stage_cells, paged, extra_lent);
    const int rows = verify_rows(pack, req, false);
    Pack shape_pack = pack;
    shape_pack.geo = g;
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_near, pager, far_budget) +
                            (g.hierarchical ? core::cuda_malloc_bytes(zha::scratch_bytes(false, g.n_kv, (int) std::count(g.swa.begin(), g.swa.end(), false))) : 0);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t conv = exact_slot(g, (int) n_sess, drafter)
                              ? conversation_budget(shape_pack, want, kv, (int) n_sess, drafter, gran)
                              : kSessionOwn + conv_bytes(g, want, kv, drafter, rows, kv_near);
    uint64_t need = shared + c.reserve + conv;
    if (g.native)
        p.host.pinned += place_native(pack, c.free, need + slot_room(g, req.sessions, kv, drafter),
                                     mapped_budget(ask.host_available, req.resident_budget), c.weights, nullptr);
    if (g.hierarchical) p.host.pinned += 2ull * want * std::count(g.swa.begin(), g.swa.end(), false) * zha::row_bytes(false, g.n_kv);
    c.workspace = shared;
    c.kv_full = conv;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) c.kv_per_token += 2 * cell_bytes(g, kv, false);
    if (streaming) p.host.pinned += n_sess * (uint64_t) (want - kv_near) * c.kv_per_token;
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape = kv_floor_shape(shape_pack, kv, want, (int) n_sess, drafter, rows, gran, 0, -1, true, kv_near);
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(kv_near)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows, kv_near, pager, far_budget) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, kv_near, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

uint64_t drafter_card_bytes(const Pack& pack, bool host_tables) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (host_tables && (name == "dflash.selector.pred" || name == "dflash.selector.succ")) continue;
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    }
    return n;
}

}  // namespace basalt::models::museglimmer
