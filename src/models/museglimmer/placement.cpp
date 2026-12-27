// src/models/museglimmer/placement.cpp - what one card holds of a pack: the layers' allocations, token_embd's place and
// the sum of the weights.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/vision/encoder.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::museglimmer {
namespace {
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;

// The layer of a projection that goes in its layer's slab, or -1: only the five the loader reads.
int slab_layer(const std::string& name, const TensorRef& t, int n_layers) {
    int rate = 0;
    if (!name.starts_with("blk.") || (t.type != kTypeNvfp4Planes && !stq_pair_type(t.type, rate))) return -1;
    const int l = std::atoi(name.c_str() + 4);
    if (l < 0 || l >= n_layers) return -1;
    const std::string b = "blk." + std::to_string(l) + ".";
    for (const char* p : {"attn_qgkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
        if (name == b + p + ".weight") return l;
    return -1;
}
}  // namespace

std::vector<uint64_t> layer_slabs(const Pack& pack) {
    if (pack.geo.native || pack.mx8) return {};
    std::vector<uint64_t> slabs((size_t) pack.geo.n_layers, 0);
    for (const auto& [name, t] : pack.tensors)
        if (const int l = slab_layer(name, t, pack.geo.n_layers); l >= 0) slabs[(size_t) l] += slab_step(t.bytes);
    return slabs;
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

uint64_t place_embedding(const Pack& pack, uint64_t free, uint64_t need, uint64_t budget, uint64_t& weights) {
    if (pack.geo.native || pack.mx8 || free == 0) return 0;
    if (weights + need + 128 * kMiB <= free) return 0;
    const TensorRef* t = pack.find("token_embd.weight");
    if (!t || t->type != kTypeNvfp4Planes || budget < t->bytes) return 0;
    const uint64_t on_card = core::cuda_malloc_bytes(t->bytes);
    if (weights < on_card) return 0;
    weights -= on_card;
    return t->bytes;
}

uint64_t embedding_budget(const Pack& pack, bool vision, uint64_t held) {
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = vision ? pack.file.meta().get("gguf_kv") : nullptr;
    if (kv && vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) held += vision::host_bytes(vg);
    const uint64_t budget = platform::ram_budget();
    return budget - std::min(budget, held);
}

uint64_t card_weights(const Pack& pack, int64_t want, bool drafter) {
    const Geometry& g = pack.geo;
    uint64_t weights = 0;
    const std::vector<uint64_t> slabs = layer_slabs(pack);
    for (const uint64_t s : slabs) weights += core::cuda_malloc_bytes(s);
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // the drafter's below; vision staged in RAM
        if (g.native && name.ends_with(".scale")) continue;  // GGUF multipliers stay on the host
        if (!slabs.empty() && slab_layer(name, t, g.n_layers) >= 0) continue;   // in its layer's slab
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

uint64_t MuseGlimmerModel::host_embedding_bytes() const {
    for (const auto& c : mapped_copies_)
        if (c.mat == &embd_ && embd_.w == c.host) return c.bytes;   // attach() may have put a GGUF pack's back on the card
    return 0;
}

}  // namespace basalt::models::museglimmer
