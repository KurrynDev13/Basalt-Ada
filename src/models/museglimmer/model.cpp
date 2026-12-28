// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every weight to the main card as the release stores it, the
// norms' BF16 weights made fp32 factors, the context sized from what the weights leave, the sessions' caches from the KV
// pool.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/ablation.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/models/vram_reserve.hpp"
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

// One conversation's caches and fixed region at `context` positions.
uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows) {
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l)
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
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
                                  bool main) {
    const Geometry& g = pack.geo;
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
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * full_b, gran) +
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
    if (ffn_copy_stream_) cudaStreamDestroy(ffn_copy_stream_);
    for (cudaEvent_t e : ffn_copy_done_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ffn_compute_done_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ffn_fork_)
        if (e) cudaEventDestroy(e);
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    for (void* host : pinned_) cudaFreeHost(host);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MuseGlimmerModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(load_dev_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({load_dev_, p});
    return p;
}

// The staging buffer's copy schedule. One whole FFN of staging room, holding the current streamed FFN's three matrices
// side by side (each at a 256 B aligned offset). One set of events per streamed FFN, recorded fresh inside the body, so
// the sequence is always recorded and never replayed on an event from outside. ffn_prefetch, on the compute stream `st`:
//   - record fork[index] on `st` and have the copy stream wait for it: the copy starts only after the compute stream has
//     queued everything before it (the previous layer's work);
//   - have the copy stream wait for compute_done[index - 1] when that exists (the previous streamed FFN has finished its
//     down product, so the slot is free);
//   - the three cudaMemcpyAsync of the layer's whole FFN into the slot on the copy stream, and copy_done[index].
// There is no wait here: the compute stream goes on through the resident layers while the copy runs. The wait is at the
// consumer (ffn_consume, just before the streamed layer's gate/up); waiting at the prefetch site would serialize every
// copy with the compute. After the layer's down product, ffn_release records compute_done[index] on the compute stream:
// the slot is free again and ffn_prefetch queues the next streamed FFN's copy into it.
void MuseGlimmerModel::ffn_prefetch(int index, cudaStream_t st) const {
    if (index < 0 || index >= (int) ffn_stream_.size() || !ffn_stage_ || !ffn_copy_stream_) return;
    const StreamedFfn& f = ffn_stream_[(size_t) index];
    cudaEventRecord(ffn_fork_[(size_t) index], st);
    cudaStreamWaitEvent(ffn_copy_stream_, ffn_fork_[(size_t) index], 0);
    if (index > 0) cudaStreamWaitEvent(ffn_copy_stream_, ffn_compute_done_[(size_t) (index - 1)], 0);
    for (int k = 0; k < 3; ++k)
        cudaMemcpyAsync(ffn_stage_ + f.off[k], f.host[k], f.bytes[k], cudaMemcpyHostToDevice, ffn_copy_stream_);
    cudaEventRecord(ffn_copy_done_[(size_t) index], ffn_copy_stream_);
}

// The consumer's wait: `st` waits for the copy of streamed FFN `index` to finish, right before the streamed layer's
// gate/up read the staging buffer. This is the only place the compute stream waits on the DMA.
void MuseGlimmerModel::ffn_consume(int index, cudaStream_t st) const {
    if (index >= 0 && index < (int) ffn_copy_done_.size() && ffn_copy_done_[(size_t) index])
        cudaStreamWaitEvent(st, ffn_copy_done_[(size_t) index], 0);
}

void MuseGlimmerModel::ffn_release(int index, cudaStream_t st) const {
    if (index >= 0 && index < (int) ffn_compute_done_.size()) cudaEventRecord(ffn_compute_done_[(size_t) index], st);
}

const StreamedFfn* MuseGlimmerModel::streamed_ffn(int l) const {
    for (const StreamedFfn& f : ffn_stream_)
        if (f.layer == l) return &f;
    return nullptr;
}

int MuseGlimmerModel::streamed_index(int l) const {
    for (size_t i = 0; i < ffn_stream_.size(); ++i)
        if (ffn_stream_[i].layer == l) return (int) i;
    return -1;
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

bool MuseGlimmerModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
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

// An 8-bit pack's matrix: its MXFP8 blocks as stored, one read; no tensor scale.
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

// kernels' modules, library handles and streams, where a start does not count each region
constexpr uint64_t kUncounted = 256 * kMiB;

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

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8, int rows) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    return attach_bytes(p, context, kv, sessions, drafter, rows) + (exact_slot(g, sessions, drafter) ? 0 : kUncounted);
}

namespace {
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

}  // namespace

// ---- the interleaved FFN placement policy ---------------------------------------------------------------------------

namespace {
bool& ffn_stream_off_flag() {
    static bool off = false;
    return off;
}
}  // namespace

// Test hook only: a test compares one start's output against the streamed placement's by planning them without it.
// Nothing a real start reads reaches this.
void ffn_stream_off_for_test(bool off) { ffn_stream_off_flag() = off; }

bool ffn_stream_enabled() { return !ffn_stream_off_flag(); }

std::vector<int> ffn_spread_layers(int n_layers, int m, int first, int min_gap, int max_small) {
    std::vector<int> out;
    if (m < 1 || n_layers <= first) return out;
    // M <= max_small: at least `min_gap` layers apart; more: as uniform as the span allows.
    const int gap = m > 1 ? (m <= max_small ? std::max(min_gap, (n_layers - 1 - first) / (m - 1))
                                           : std::max(1, (n_layers - 1 - first) / (m - 1)))
                          : 0;
    const auto tap = [](int l) {
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) return true;
        return false;
    };
    for (int i = 0; i < m; ++i) {
        int p = m > 1 ? first + i * gap : first;
        while (p < n_layers && (tap(p) || (!out.empty() && p - out.back() < gap))) ++p;
        if (p >= n_layers) {
            out.clear();
            return out;
        }
        out.push_back(p);
    }
    return out;
}

uint64_t ffn_staging_bytes(const Pack& pack) {
    if (!pack.geo.native) return 0;
    uint64_t most = 0;
    for (int l = 0; l < pack.geo.n_layers; ++l) {
        uint64_t sum = 0;
        bool ok = true;
        for (const char* suffix : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
            const TensorRef* t = pack.find("blk." + std::to_string(l) + suffix);
            if (!t) {
                ok = false;
                break;
            }
            sum += (t->bytes + 255) & ~(uint64_t) 255;   // each matrix 256 B aligned in the buffer
        }
        if (ok) most = std::max(most, sum);
    }
    return core::cuda_malloc_bytes(most);
}

bool ffn_stream_worth(uint64_t spill, uint64_t stage, uint64_t vision_extra) {
    if (stage == 0 || spill <= stage) return false;
    // The spill the projections themselves cause: the card had already given the vision workspace up before the
    // placement, so only what the weights spill past the staging buffer beyond it pays for the streamed FFNs.
    const uint64_t projection = spill > vision_extra ? spill - vision_extra : 0;
    return projection > stage;
}

namespace {

// The smallest gap between two streamed FFNs that still pays: the copy of one FFN has to be hidden by the resident layers
// in between, and a tight spread both loses that window and moves more weight over PCIe than the lexicographic placement.
constexpr int kMinStreamGap = 4;

}  // namespace

FfnStreamPlan plan_ffn_stream(const Pack& pack, uint64_t shortfall, uint64_t room) {
    FfnStreamPlan best;
    if (!pack.geo.native || shortfall == 0) return best;
    const int n_layers = pack.geo.n_layers;
    for (int m = 1; m <= n_layers; ++m) {
        const std::vector<int> sel = ffn_spread_layers(n_layers, m);
        if ((int) sel.size() != m) break;   // no room for m spaced layers: fewer fit even less
        // Reject a candidate whose spread closes the gap below kMinStreamGap: the resident window has to hide the copy.
        // Larger M only shrinks the gap, so when nothing within the limit covers the shortfall the plan stays empty
        // (m = 0) and place_native leaves the lexicographic placement and its budget untouched.
        int gap = kMinStreamGap;
        for (size_t i = 1; i < sel.size(); ++i) gap = std::min(gap, sel[i] - sel[i - 1]);
        if (gap < kMinStreamGap) continue;
        uint64_t pinned = 0, total = 0;
        bool fits = true;
        for (const int l : sel) {
            for (const char* suffix : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
                const TensorRef* t = pack.find("blk." + std::to_string(l) + suffix);
                if (!t) {
                    fits = false;
                    break;
                }
                const uint64_t rounded = core::cuda_malloc_bytes(t->bytes);
                if (rounded > room - pinned) {
                    fits = false;
                    break;
                }
                pinned += rounded;
                total += t->bytes;
            }
            if (!fits) break;
        }
        if (!fits) continue;
        if (total >= shortfall) {
            best.m = m;
            best.layers = sel;
            best.bytes = pinned;
            return best;
        }
    }
    return best;
}

namespace {

// The layer index of a "blk.<l>.<...>" tensor name, or -1.
int blk_layer(const std::string& name) {
    if (!name.starts_with("blk.")) return -1;
    return std::atoi(name.c_str() + 4);
}

// Whether `name` is one of the three FFN matrices of a layer.
bool is_ffn_matrix(const std::string& name) {
    if (!name.starts_with("blk.")) return false;
    const size_t dot = name.find('.', 4);
    return dot != std::string::npos && name.compare(dot + 1, 4, "ffn_") == 0;
}

// Keep the single-card math. A GGUF embedding only needs one row per token, so move it first.
// If necessary, let the same GPU kernels read a bounded set of projections over PCIe.
//
// When the spill is a real one, the mapped set is the WHOLE FFN (ffn_gate, ffn_up, ffn_down) of M layers spread over the
// layers (avoiding the DFlash tap layers) instead of single matrices in lexicographic order, which cuts a layer's FFN in
// half: an ffn_gate over PCIe with its ffn_up resident reads the layer's MLP from two places and has no whole block to
// copy. A whole FFN is one contiguous copy into the staging buffer, so the copies hide behind the resident layers'
// compute. Attention matrices stay resident as long as possible: the policy never takes an attn_* matrix while a whole
// FFN still fits, and only falls back to the lexicographic sweep for what is left after the whole FFNs. The staging
// buffer is paid out of `need` before the placement, so the planner maps one more whole FFN to pay for it and the KV
// pool's budget is untouched. `vision_extra` is the card the vision workspace takes: it is already in `need`, so the
// spill measured here grows with it and the gate takes it back out before enabling the policy.
NativePlacement place_native(const Pack& pack, uint64_t free, uint64_t need, uint64_t budget, uint64_t& weights,
                             std::set<std::string>* mapped, uint64_t vision_extra = 0, bool staging = true) {
    NativePlacement out;
    if (!pack.geo.native || free <= need) return out;
    // WDDM and CUDA allocations can reduce free memory between planning and loading.
    need += std::min<uint64_t>(128 * kMiB, free - need);
    uint64_t pinned = 0;
    const auto short_of = [&]() -> bool { return weights > free - need; };
    const auto take = [&](const TensorRef& t) -> bool {
        if (!short_of() || t.bytes > budget - pinned) return false;
        pinned += t.bytes;
        weights -= core::cuda_malloc_bytes(t.bytes);
        if (mapped) mapped->insert(t.name);
        return true;
    };
    if (const auto* t = pack.find("token_embd.weight")) take(*t);
    if (short_of()) {
        // The spill past the embedding. Only a spill bigger than the staging buffer is a real one: a smaller one the
        // leftover cache (attach) absorbs whole. The policy fires only when the spill is a real one AND the projections,
        // not the vision workspace, are what cause it. `staging` is the eligibility attach() sets up the staging buffer
        // under (exact_slot: one session, no drafter, one card): without it the reservation would pay for a buffer that is
        // never allocated and the streamed FFNs would read mapped RAM.
        const uint64_t stage = staging && ffn_stream_enabled() ? ffn_staging_bytes(pack) : 0;
        const uint64_t spill = weights - (free - need);
        if (ffn_stream_worth(spill, stage, vision_extra)) {
            // The shortfall the streamed FFNs must cover is the spill PLUS the staging buffer (the card gives the staging
            // bytes to the buffer, so the mapped set has to relieve `spill + stage`), measured before `need` grows: an
            // empty plan (the min-gap gate refused every M) then costs no staging bytes and leaves the lexicographic
            // placement exactly as it was.
            const FfnStreamPlan plan = plan_ffn_stream(pack, spill + stage, budget - pinned);
            if (plan.m > 0) {
                need += stage;   // the staging is paid from `need`, not from the KV pool's budget
                for (const int l : plan.layers) {
                    const std::string b = "blk." + std::to_string(l);
                    const TensorRef* t[3] = {pack.find(b + ".ffn_gate.weight"), pack.find(b + ".ffn_up.weight"),
                                             pack.find(b + ".ffn_down.weight")};
                    if (!t[0] || !t[1] || !t[2]) break;
                    // A streamed FFN is whole or not at all: the three are placed together (a half-placed FFN would read
                    // one matrix over PCIe per token, exactly what the policy exists to avoid).
                    uint64_t bytes = 0;
                    for (const TensorRef* x : t) bytes += x->bytes;
                    if (bytes > budget - pinned) break;
                    for (const TensorRef* x : t) {
                        pinned += x->bytes;
                        weights -= core::cuda_malloc_bytes(x->bytes);
                        if (mapped) mapped->insert(x->name);
                    }
                    out.streamed_layers.push_back(l);
                    if (!short_of()) break;
                }
                if (out.streamed_layers.empty())
                    need -= stage;   // nothing streamed: the lexicographic sweep as it was
                else
                    out.staging = stage;
            }
        }
    }
    // The lexicographic sweep for what is left. A matrix of a streamed FFN is never taken here: a streamed FFN stays whole
    // in mapped RAM, and the leftover cache in attach respects the same rule.
    std::set<int> streamed(out.streamed_layers.begin(), out.streamed_layers.end());
    for (const auto& [name, t] : pack.tensors) {
        if (!short_of()) break;
        if (!name.starts_with("blk.") || t.shape.size() != 2) continue;
        if (!streamed.empty() && is_ffn_matrix(name) && streamed.count(blk_layer(name))) continue;
        take(t);
    }
    out.pinned = pinned;
    return out;
}


uint64_t slot_room(const Geometry& g, int sessions, KvType kv, bool draft) {
    return (uint64_t) std::max(0, sessions - 1) * conv_bytes(g, 256, kv, draft, kRows);
}

// The three figures a native start hands place_native: the room the start needs besides its weights (the shared scratch,
// the reserve, the image encoder's workspace, one conversation's budget and the extra slots' room), the card's weight
// bytes and the vision workspace's share, which is already in `need`. plan() and the placement test hook read them from
// here, so the hook cannot budget a start the engine would plan differently.
struct PlaceFit {
    uint64_t need = 0, weights = 0, vision_extra = 0;
};
PlaceFit native_fit(const Pack& pack, int64_t want, KvType kv, int sessions, bool draft, bool vision, uint64_t reserve_bytes,
                    uint64_t gran) {
    const Geometry& g = pack.geo;
    PlaceFit f;
    f.vision_extra = vision_room(pack, vision, draft);
    f.need = shared_bytes(g, want, kv, sessions, draft, pack.has_stq, pack.mx8, kRows) + reserve_bytes + f.vision_extra +
             conversation_budget(pack, want, kv, sessions, draft, gran) + slot_room(g, sessions, kv, draft);
    f.weights = card_weights(pack, want, draft);
    return f;
}

uint64_t mapped_budget(uint64_t available, uint64_t limit) {
    const uint64_t room = available > 4 * kGiB ? available - 4 * kGiB : 0;
    return std::min(room, limit ? limit : 4 * kGiB);
}
}  // namespace

// Test hook: plan()'s placement arithmetic for `req` on a card with `free` bytes free and `host_available` bytes of RAM,
// with no side effects, so a test can check whether the fixture it is about to start reaches a qualifying spill and
// whether the start fits the card at all.
PlacementPreview placement_for_test(const Pack& pack, const model::LoadRequest& req, uint64_t free, uint64_t host_available) {
    const Geometry& g = pack.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    const bool draft = req.draft && g.draft.layers > 0;
    const int slots = std::max(req.sessions, 1);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    PlaceFit f = native_fit(pack, want, kv_type_of(req.kv), slots, draft, req.vision, (uint64_t) reserve.mib * kMiB, gran);
    uint64_t weights = f.weights;
    PlacementPreview out;
    out.plan = place_native(pack, free, f.need, mapped_budget(host_available, req.resident_budget), weights, nullptr,
                            f.vision_extra, exact_slot(g, slots, draft));
    out.fits = g.native && req.ablate_file.empty() && !(weights > free || f.need > free - weights);
    return out;
}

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
    AblationBank ablation;
    uint64_t ablation_bytes = 0;
    if (!req.ablate_file.empty()) {
        if (!load_ablation_file(req.ablate_file, g.n_layers, g.n_embd, ablation, err)) return fail(err);
        ablation_bytes = (uint64_t) (ablation.attn_active + ablation.mlp_active) * (uint64_t) E * sizeof(float);
    }
    if (g.native) {
        const bool draft = req.draft && g.draft.layers > 0;
        size_t free = 0, total = 0;
        core::gpu_mem_info(&free, &total);
        const auto reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                           models::kMuseglimmerReserve.mib, 0);
        const int slots = std::max(req.sessions, 1);
        const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
        // The same figures the dry run (plan_memory) and the placement test hook budget from.
        PlaceFit fit = native_fit(pack_, want, kv_, slots, draft, req.vision, (uint64_t) reserve.mib * kMiB, gran);
        const uint64_t need = fit.need;
        uint64_t weights = fit.weights + ablation_bytes;
        // The staging buffer is paid out of `need` before place_native: the planner then moves one more whole FFN to
        // mapped RAM to pay for it and the KV pool's budget is untouched. place_native adds it itself, only when a
        // projection spill is big enough to stream, so a start with no spill plans exactly as before.
        const uint64_t vision_extra = fit.vision_extra;
        const NativePlacement placed = place_native(pack_, free, need, mapped_budget(platform::available_memory(), req.resident_budget),
                                                    weights, &mapped_, vision_extra, exact_slot(g, slots, draft));
        ffn_stage_total_ = placed.staging;   // `need` paid this
        ffn_stream_layers_ = placed.streamed_layers;
        if (weights > free || need > free - weights)
            return fail("GGUF weights and context exceed available VRAM and mapped RAM budget; try --spec 0 or a smaller quant");
        if (placed.pinned) basalt::log::info("basalt museglimmer", "GGUF: %llu MiB in mapped RAM (%zu matrices before caching)",
                                             (unsigned long long) (placed.pinned >> 20), mapped_.size());
        if (ffn_stage_total_) {
            std::string list;
            for (const int l : ffn_stream_layers_) list += (list.empty() ? "" : " ") + std::to_string(l);
            basalt::log::info("basalt museglimmer", "FFN stream: M=%zu layers %s, staging %llu MiB, mapped %llu MiB (%zu matrices)",
                              ffn_stream_layers_.size(), list.c_str(), (unsigned long long) (ffn_stage_total_ >> 20),
                              (unsigned long long) (placed.pinned >> 20), mapped_.size());
        }
    }
    if (pack_.mx8 ? !mx8_mat("token_embd", Vr, E, reads, file, embd_, err) || !mx8_mat("output", Vr, E, reads, file, head_, err)
                  : !mat("token_embd", Vr, E, reads, file, embd_, err) || !mat("output", Vr, E, reads, file, head_, err))
        return fail(err);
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
        if (!ablation.layers.empty()) {
            const auto up_vec = [&](const std::vector<float>& v, float sc, const float*& dst, float& ds) {
                if (v.empty()) return true;
                const size_t nb = (size_t) E * sizeof(float);
                float* d = static_cast<float*>(device_buf(nb));
                if (!d || core::device_copy(d, v.data(), nb, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                dst = d, ds = sc, weight_bytes_ += nb;
                return true;
            };
            const AblationLayer& al = ablation.layers[(size_t) l];
            if (!up_vec(al.attn, al.attn_scale, w.ablate_attn, w.ablate_attn_s) ||
                !up_vec(al.mlp, al.mlp_scale, w.ablate_mlp, w.ablate_mlp_s))
                return fail("out of device memory for ablation at layer " + std::to_string(l));
        }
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
    if (!ablation.layers.empty())
        basalt::log::info("basalt museglimmer", "ablation%s%s: %d attn, %d mlp layers active (%.2f MiB)",
                          ablation.recipe.empty() ? "" : " ", ablation.recipe.c_str(),
                          ablation.attn_active, ablation.mlp_active, (double) ablation_bytes / (double) kMiB);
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
        const int64_t stage_cells = !cut_.split() && kv_ != KvType::F16 ? want : 0;
        vision_extra = vision_room(pack_, true, has_drafter(), stage_cells);
        basalt::log::info("basalt museglimmer", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, %.2f GiB of it lent by "
                          "the prompt path's buffers",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, has_drafter(), pack_.has_stq, stage_cells, pack_.mx8) / (double) kGiB);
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
        shared_bytes(g, want, kv_, (int) n_sess, has_drafter(), pack_.has_stq, pack_.mx8, verify_rows()) + spare + vision_extra +
        conversation_budget(pack_, want, kv_, (int) n_sess, has_drafter(), gran);
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(pack_, kv_, want, (int) n_sess, has_drafter(), verify_rows(), gran);
    floor_shapes_ = {floor_shape_};
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(want)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extras_ = {laid[0].extra};
    ctx_ = want;
    basalt::log::info("basalt museglimmer", "weights: %.2f GiB of %s on the card (projections, embedding and head); context %lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB,
                      g.native ? "GGUF" : pack_.has_stq ? "STQ_PAIR1 + NVFP4" : pack_.mx8 ? "MXFP8" : "NVFP4 as the release stores them", (long long) ctx_,
                      (unsigned long long) n_sess, g.hierarchical ? "zha" : kv_name(kv_));
    return {};
}

uint64_t place_vision_copies(std::vector<VisionCopy>& copies, uint64_t prompt, uint64_t region,
                             const std::vector<LayerWeights>& layers, bool whole_ffn) {
    // With the interleaved FFN stream planned, a layer's whole FFN is one unit: the decode path reads a whole FFN or
    // nothing, so the workspace must not take ffn_gate alone and leave ffn_up/ffn_down mapped. The load order is
    // preserved, so attach's leftover cache still walks vision_copies_ in the same order. Without a plan the workspace
    // caches matrix by matrix, as before.
    const int n_lay = (int) layers.size();
    const auto layer_of = [&](const Mat* m) {
        if (!whole_ffn) return -1;
        for (int l = 0; l < n_lay; ++l)
            if (m == &layers[(size_t) l].gate || m == &layers[(size_t) l].up || m == &layers[(size_t) l].down) return l;
        return -1;
    };
    const auto fits_next = [&](uint64_t at, const VisionCopy& c, uint64_t& offset) {
        const uint64_t padding = (256 - at % 256) % 256;
        if (at > region || padding > region - at) return false;
        offset = at + padding;
        return c.bytes <= region - offset;
    };
    std::vector<VisionCopy> out;
    std::set<int> done_ffn;
    uint64_t end = prompt, used = 0;
    for (const VisionCopy& c : copies) {
        const int l = layer_of(c.mat);
        if (l < 0) {
            uint64_t off = 0;
            // A matrix that does not fit leaves `end` where it was and the next, smaller one is still tried.
            if (!fits_next(end, c, off)) continue;
            VisionCopy copy = c;
            copy.offset = off;
            end = off + copy.bytes;
            used += copy.bytes;
            out.push_back(copy);
            continue;
        }
        if (done_ffn.count(l)) continue;
        done_ffn.insert(l);
        // The layer's three FFN matrices, in load order: all three are placed, or none is.
        std::vector<const VisionCopy*> three;
        for (const VisionCopy& k : copies)
            if (layer_of(k.mat) == l) three.push_back(&k);
        if (three.size() != 3) continue;   // not a whole FFN in the table: the matrices stay mapped
        uint64_t try_end = end, add = 0;
        std::vector<VisionCopy> placed;
        bool fits = true;
        for (const VisionCopy* v : three) {
            uint64_t off = 0;
            if (!fits_next(try_end, *v, off)) {
                fits = false;
                break;
            }
            VisionCopy copy = *v;
            copy.offset = off;
            try_end = off + copy.bytes;
            add += copy.bytes;
            placed.push_back(copy);
        }
        if (!fits) continue;   // the whole FFN does not fit: all three stay mapped (and over PCIe as one FFN); a later,
                               // smaller matrix may still fit the room that is left
        end = try_end;
        used += add;
        for (const VisionCopy& c2 : placed) out.push_back(c2);
    }
    copies = std::move(out);
    return used;
}
bool MuseGlimmerModel::restore_projections() const {
    for (const auto& c : vision_copies_)
        if (core::device_copy(shared_region_ + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

model::Result MuseGlimmerModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int cards = cut_.cards();
    const bool cache = cards == 1 && geo().native && req.sessions <= 1 && !mapped_copies_.empty();
    if (cache && mapped_copies_.front().mat == &embd_)
        std::rotate(mapped_copies_.begin(), mapped_copies_.begin() + 1, mapped_copies_.end());
    if (cache && vis_.staged()) {
        vision_copies_ = mapped_copies_;
        const uint64_t region = vis_.region_bytes();
        const int64_t stage_cells = kv_ != KvType::F16 ? ctx_ : 0;
        const uint64_t cached = place_vision_copies(
            vision_copies_, PromptPath::bytes(geo(), has_drafter(), pack_.has_stq, stage_cells, pack_.mx8), region, layers_,
            ffn_stage_total_ != 0);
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
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_streams_[(size_t) c], cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "museglimmer: cannot create a stream"};
    }
    // what one conversation of the whole context maps on card c, its window graphs counted
    const auto one_conv = [&](int c) { return floor_shapes_[(size_t) c].plan.conv(ctx_) + kSessionGraphs; };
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
        // beside a drafter, what plan() leaves for the allocations nobody counts (shared_bytes) stays free too
        const uint64_t uncounted = has_drafter() ? kUncounted : 0;
        const uint64_t keep = one_conv(0) + floor_extras_[0] + uncounted + ffn_stage_total_;
        uint64_t room = pool_room(), remaining = 0, cached = 0;
        size_t count = 0;
        struct ExtraCached {
            Mat* mat;
            const void* host;
            void* dst;
            uint64_t bytes;
            int ffn;   ///< the whole-FFN layer it is one matrix of, -1 for a single matrix
        };
        std::vector<ExtraCached> extra_cached;
        // When the interleaved FFN policy is on, a streamed FFN is a whole-FFN unit: the leftover cache must not take
        // ffn_gate alone and leave ffn_up/ffn_down over PCIe (which would break the streamed block and make the layer read
        // over the bus anyway). A layer's three FFN matrices are cached together or not at all. Attention matrices and the
        // embedding keep the matrix-by-matrix rule. With no plan the cache stays matrix by matrix, as before the policy.
        std::vector<int> ffn_of(mapped_copies_.size(), -1);   // a mapped FFN matrix's layer, -1 otherwise
        std::map<int, std::vector<size_t>> ffn_at;             // that layer's three indices in mapped_copies_
        const int n_lay = geo().n_layers;
        for (size_t i = 0; ffn_stage_total_ != 0 && i < mapped_copies_.size(); ++i) {
            for (int l = 0; l < n_lay; ++l) {
                const LayerWeights& w = layers_[(size_t) l];
                const Mat* m = mapped_copies_[i].mat;
                if (m == &w.gate || m == &w.up || m == &w.down) {
                    ffn_of[i] = l;
                    ffn_at[l].push_back(i);
                    break;
                }
            }
        }
        std::set<size_t> done;   // already handled (cached whole or skipped whole)
        std::set<int> cached_ffn;   // layers whose whole FFN is resident (leftover cache or vision workspace)
        std::map<int, int> shared_ffn;   // how many of a layer's three FFN matrices the vision workspace holds
        auto shared = vision_copies_.begin();   // place_vision_copies preserves the load order
        for (size_t i = 0; i < mapped_copies_.size(); ++i) {
            const VisionCopy& c = mapped_copies_[i];
            if (shared_region_ && shared != vision_copies_.end() && shared->mat == c.mat) {
                ++shared;
                cached += c.bytes;
                // The vision workspace makes a matrix resident too: a whole FFN it holds is not read over PCIe, so the
                // streamed list must not keep that layer (all three or none: place_vision_copies places a whole FFN).
                if (ffn_of[i] >= 0 && ffn_at[ffn_of[i]].size() == 3 && ++shared_ffn[ffn_of[i]] == 3)
                    cached_ffn.insert(ffn_of[i]);
                continue;
            }
            if (done.count(i)) continue;
            const int ffn_layer = ffn_of[i];
            if (ffn_layer >= 0 && ffn_at[ffn_layer].size() == 3) {
                // Try the whole FFN: all three must fit in the room left, else none is cached.
                const std::vector<size_t>& at = ffn_at[ffn_layer];
                uint64_t need_room = 0;
                for (const size_t k : at) need_room += core::cuda_malloc_bytes(mapped_copies_[k].bytes);
                if (room >= keep && need_room <= room - keep) {
                    bool ok = true;
                    std::vector<uint8_t*> dsts;
                    for (const size_t k : at) {
                        auto* dst = static_cast<uint8_t*>(device_buf(mapped_copies_[k].bytes));
                        if (!dst) {
                            ok = false;
                            cudaGetLastError();
                            break;
                        }
                        dsts.push_back(dst);
                    }
                    room = pool_room();
                    if (ok && room >= keep) {
                        for (size_t n = 0; n < at.size(); ++n) {
                            const VisionCopy& v = mapped_copies_[at[n]];
                            if (core::device_copy(dsts[n], v.host, v.bytes, cudaMemcpyHostToDevice) != cudaSuccess)
                                return {model::Status::Error, "museglimmer: cannot cache a mapped weight"};
                            v.mat->w = dsts[n];
                            cached += v.bytes;
                            extra_cached.push_back({v.mat, v.host, dsts[n], v.bytes, ffn_layer});
                        }
                        for (const size_t k : at) done.insert(k);
                        cached_ffn.insert(ffn_layer);
                        continue;
                    }
                    for (uint8_t* d : dsts) {
                        cudaFree(d);
                        dev_.pop_back();
                    }
                    room = pool_room();
                }
                // The whole FFN does not fit: leave all three mapped and count them over PCIe.
                for (const size_t k : at) {
                    done.insert(k);
                    remaining += mapped_copies_[k].bytes;
                    ++count;
                }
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
                        extra_cached.push_back({c.mat, c.host, dst, c.bytes, -1});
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
        // left pool_room() below what one full-context conversation needs. A whole FFN is one unit here too: the rollback
        // evicts its three matrices together (all or none back to mapped RAM) and updates cached_ffn with them, so the
        // streamed list below still has every layer whose FFN is really mapped and the next decode copies it to staging.
        size_t evicted = 0;
        const auto evict = [&](const ExtraCached& back) {
            back.mat->w = static_cast<uint8_t*>(const_cast<void*>(back.host));
            cudaFree(back.dst);
            dev_.pop_back();
            cached -= back.bytes;
            remaining += back.bytes;
            ++count;
            ++evicted;
        };
        while (!extra_cached.empty() && pool_room(0) < keep && !dev_.empty() && dev_.back().second == extra_cached.back().dst) {
            if (extra_cached.back().ffn < 0) {
                evict(extra_cached.back());
                extra_cached.pop_back();
                continue;
            }
            const int ffn_layer = extra_cached.back().ffn;
            size_t n = 0;   // that FFN's cached matrices, newest first (the three are device allocations too)
            for (auto it = extra_cached.rbegin(); it != extra_cached.rend() && it->ffn == ffn_layer; ++it) ++n;
            if (n != 3) break;   // a partial FFN cannot be given back only in part
            for (size_t k = 0; k < n; ++k) {
                evict(extra_cached.back());
                extra_cached.pop_back();
            }
            cached_ffn.erase(ffn_layer);
        }
        if (evicted)
            basalt::log::info("basalt museglimmer", "GGUF: released %zu cached %s back to mapped RAM to preserve KV room",
                              evicted, evicted == 1 ? "matrix" : "matrices");
        basalt::log::info("basalt museglimmer", "GGUF text: %.2f GiB on device including %llu MiB cached, %llu MiB (%zu %s) over PCIe",
                          (double) (weight_bytes_ + cached) / (double) kGiB, (unsigned long long) (cached >> 20),
                          (unsigned long long) (remaining >> 20), count, count == 1 ? "matrix" : "matrices");
        // A streamed layer whose whole FFN is resident now (left by the leftover cache, or held by the vision workspace) is
        // dropped from the streamed list, so the staging copy is only for the layers that really stay over PCIe.
        if (!cached_ffn.empty())
            ffn_stream_layers_.erase(std::remove_if(ffn_stream_layers_.begin(), ffn_stream_layers_.end(),
                                                    [&](int l) { return cached_ffn.count(l) != 0; }),
                                     ffn_stream_layers_.end());
    }
    // The staging buffer and its copy stream: one contiguous device buffer holding a streamed layer's whole FFN (gate, up,
    // down, each 256 B aligned), copied on its own stream with one event triple per streamed FFN. The budget was already
    // paid from `need` before place_native; this allocates it after the sessions' scratch and the leftover cache, before
    // graph capture (so the buffer's address is fixed for any captured graph).
    if (cache && ffn_stage_total_) {
        const auto host_of = [&](const Mat* m) -> const void* {
            for (const VisionCopy& c : mapped_copies_)
                if (c.mat == m) return c.host;
            return nullptr;
        };
        // A mat is mapped-backing only: the vision workspace and the leftover cache repoint w at their device copies while
        // mapped_copies_ still lists it, and such an FFN is resident already (not read per token over the bus).
        const auto is_mapped = [&](const Mat* m) {
            const void* h = host_of(m);
            return h != nullptr && m->w == h;
        };
        std::vector<StreamedFfn> stream;
        for (const int l : ffn_stream_layers_) {
            StreamedFfn f;
            f.layer = l;
            const LayerWeights& w = layers_[(size_t) l];
            f.mat[0] = &w.gate, f.mat[1] = &w.up, f.mat[2] = &w.down;
            const TensorRef* t[3] = {pack_.find("blk." + std::to_string(l) + ".ffn_gate.weight"),
                                     pack_.find("blk." + std::to_string(l) + ".ffn_up.weight"),
                                     pack_.find("blk." + std::to_string(l) + ".ffn_down.weight")};
            if (!t[0] || !t[1] || !t[2]) continue;
            // Only a layer whose three FFNs are still mapped is streamed: a leftover-cached whole FFN is resident already.
            bool mapped_all = true;
            uint64_t off = 0;
            for (int k = 0; k < 3; ++k) {
                off = (off + 255) & ~(uint64_t) 255;
                f.off[k] = off;
                f.bytes[k] = t[k]->bytes;
                f.host[k] = host_of(f.mat[k]);
                if (!is_mapped(f.mat[k])) mapped_all = false;
                off += f.bytes[k];
            }
            if (!mapped_all) continue;
            stream.push_back(f);
        }
        if (!stream.empty()) {
            auto* stage = static_cast<uint8_t*>(device_buf(ffn_stage_total_));
            const size_t n = stream.size();
            ffn_copy_done_.assign(n, nullptr);
            ffn_compute_done_.assign(n, nullptr);
            ffn_fork_.assign(n, nullptr);
            bool ev_ok = stage && cudaStreamCreateWithFlags(&ffn_copy_stream_, cudaStreamNonBlocking) == cudaSuccess;
            for (size_t i = 0; ev_ok && i < n; ++i)
                ev_ok = cudaEventCreateWithFlags(&ffn_copy_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ffn_compute_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ffn_fork_[i], cudaEventDisableTiming) == cudaSuccess;
            if (ev_ok) {
                ffn_stage_ = stage;
                ffn_stream_ = std::move(stream);
                std::string list;
                for (const StreamedFfn& f : ffn_stream_) list += (list.empty() ? "" : " ") + std::to_string(f.layer);
                basalt::log::info("basalt museglimmer", "FFN stream stage: %llu MiB for %zu streamed FFNs (layers %s), copy stream "
                                  "and %zu event triples; prefetch at layer 0, then after each previous down; wait at the "
                                  "consumer layer's gate/up",
                                  (unsigned long long) (ffn_stage_total_ >> 20), ffn_stream_.size(), list.c_str(), n);
            } else {
                cudaGetLastError();
                // Release what the failed setup made: the staging buffer and the events and stream created so far, so
                // the mapped-RAM fallback starts with the workspace exactly as it was.
                for (cudaEvent_t& e : ffn_copy_done_) {
                    if (e) cudaEventDestroy(e);
                    e = nullptr;
                }
                for (cudaEvent_t& e : ffn_compute_done_) {
                    if (e) cudaEventDestroy(e);
                    e = nullptr;
                }
                for (cudaEvent_t& e : ffn_fork_) {
                    if (e) cudaEventDestroy(e);
                    e = nullptr;
                }
                if (ffn_copy_stream_) {
                    cudaStreamDestroy(ffn_copy_stream_);
                    ffn_copy_stream_ = nullptr;
                }
                if (stage) {
                    cudaFree(stage);
                    if (!dev_.empty() && dev_.back().second == stage) dev_.pop_back();
                }
                ffn_stage_total_ = 0;
                basalt::log::warn("basalt museglimmer", "cannot set up the FFN staging buffer: streamed FFNs read mapped RAM");
            }
        }
    }
    std::vector<core::KvFloorCheck> floors;
    uint64_t all = 0;
    for (int c = 0; c < cards; ++c) {
        const core::OnDevice on(device_of(c));
        const uint64_t budget = pool_room(c);
        const core::KvFloorPlan one{1, ctx_, [&, c](int64_t p) { return floor_shapes_[(size_t) c].plan.conv(p) + kSessionGraphs; }};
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
    return {};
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

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8);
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
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const bool drafter = req.draft && g.draft.layers > 0;
    c.reserve = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, drafter, kv != KvType::F16 ? want : 0);
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    Pack shape_pack = pack;
    shape_pack.geo = g;
    const uint64_t shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows) +
                            (g.hierarchical ? core::cuda_malloc_bytes(zha::scratch_bytes(false, g.n_kv, (int) std::count(g.swa.begin(), g.swa.end(), false))) : 0);
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t conv = exact_slot(g, (int) n_sess, drafter)
                              ? conversation_budget(shape_pack, want, kv, (int) n_sess, drafter, gran)
                              : kSessionOwn + conv_bytes(g, want, kv, drafter, rows);
    uint64_t need = shared + c.reserve + conv;
    uint64_t staging = 0;   // the FFN staging buffer the placement reserved; attach allocates it out of the workspace
    if (g.native) {
        const NativePlacement placed = place_native(pack, c.free, need + slot_room(g, req.sessions, kv, drafter),
                                                    mapped_budget(ask.host_available, req.resident_budget), c.weights, nullptr,
                                                    vision_room(pack, req.vision, drafter),
                                                    exact_slot(g, (int) n_sess, drafter));
        p.host.pinned = placed.pinned;
        need += placed.staging;   // the placement pays the staging buffer out of `need`
        staging = placed.staging;
    }
    if (g.hierarchical) p.host.pinned += 2ull * want * std::count(g.swa.begin(), g.swa.end(), false) * zha::row_bytes(false, g.n_kv);
    c.workspace = shared + staging;
    c.kv_full = conv;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) c.kv_per_token += 2 * cell_bytes(g, kv, false);
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape = kv_floor_shape(shape_pack, kv, want, (int) n_sess, drafter, rows, gran);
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
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows) + c.reserve + staging;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
