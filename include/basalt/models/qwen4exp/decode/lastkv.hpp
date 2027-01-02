// include/basalt/models/qwen4exp/decode/lastkv.hpp - the LastKV adapter weights of a qwen4exp pack (its `lastkv`
// section, meta.lastkv; tools/convert/lastkv_attach.py).
//
// The section holds, per consumer QSA layer, the F32 adapter tensors raw (256-byte aligned).  The loader copies the
// whole section into one device allocation and exposes raw views; the QSA decode path uses them.  Config parsing,
// tensor-table validation and the offset plan are host only so the CPU tests check them without a device.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace basalt::core {

struct LastkvConfig {
    int donor_layer = -1;
    std::vector<int> consumer_layers;   ///< consumer QSA layers, in tensor-table order
    int chunk_size = 0, sink_tokens = 0;
    std::string prev_chunk_mode;
    int rotary_dim = 0, head_dim = 0, n_head = 0, n_kv = 0, dyn_rank = 0;
    bool use_cross_head_dual_donor = false, use_dyn_adapter = false, use_kv_adapter = false, keep_own_indexer = false;

    /// QSA ordinal of the donor layer (QSA layers are interval-1, 2*interval-1, ...; ordinal 0 is layer interval-1).
    int donor_qsa_ordinal(int interval) const { return (donor_layer - (interval - 1)) / interval; }

    /// Parses meta.lastkv.meta and checks it against a qwen4exp geometry; false with `err` when unsupported.
    static bool from_meta(const Json& meta, const ModelGeometry& g, LastkvConfig& out, std::string& err);
};

inline constexpr uint64_t kLastkvAbsentOffset = ~uint64_t{0};   ///< optional tensor not present in the pack

/// One consumer layer's tensor offsets inside the `lastkv` section.
struct LastkvLayerOffsets {
    uint64_t alpha_k = 0, alpha_v = 0, alpha_idx = 0;
    uint64_t mk_nope_hi = 0, mk_nope_lo = 0;
    uint64_t mk_rope_a_hi = 0, mk_rope_a_lo = 0, mk_rope_b_hi = 0, mk_rope_b_lo = 0;
    uint64_t mv_hi = 0, mv_lo = 0;
    uint64_t dynq_w1 = 0, dynq_w2 = 0, dynq_w3 = 0;
    uint64_t dyno_w1 = 0, dyno_w2 = 0, dyno_wq = 0;
};

/// One consumer layer's F32 tensor views in the section's device buffer.
struct LastkvLayerWeights {
    const float* alpha_k = nullptr;      ///< alpha_k_logits[2]
    const float* alpha_v = nullptr;      ///< alpha_v_logits[2]
    const float* alpha_idx = nullptr;    ///< alpha_idx_logits[1]
    const float* mk_nope_hi = nullptr;   ///< [384, 384]
    const float* mk_nope_lo = nullptr;   ///< [384, 384]
    const float* mk_rope_a_hi = nullptr; ///< [2, 2, 32]
    const float* mk_rope_a_lo = nullptr; ///< [2, 2, 32]
    const float* mk_rope_b_hi = nullptr; ///< [2, 2, 32]
    const float* mk_rope_b_lo = nullptr; ///< [2, 2, 32]
    const float* mv_hi = nullptr;        ///< [512, 512]
    const float* mv_lo = nullptr;        ///< [512, 512]
    const float* dynq_w1 = nullptr;      ///< [16, 192, 128]
    const float* dynq_w2 = nullptr;      ///< [16, 128, 384]
    const float* dynq_w3 = nullptr;      ///< [16, 192, 128]
    const float* dyno_w1 = nullptr;      ///< [16, 512, 128]
    const float* dyno_w2 = nullptr;      ///< [16, 128, 256]
    const float* dyno_wq = nullptr;      ///< [16, 192, 128]
};

namespace lastkv_detail {

struct TensorSpec {
    const char* name;
    uint64_t LastkvLayerOffsets::* field;
    int rank;
    int64_t dims[3];
    bool optional = false;
};

inline bool int_field(const Json& m, const char* key, int& out, std::string& err) {
    const Json* v = m.get(key);
    if (v == nullptr || v->type != Json::Type::Int || v->neg || v->u > 2147483647ull) {
        err = std::string("lastkv: meta.lastkv.meta.") + key + " must be a non-negative integer";
        return false;
    }
    out = (int) v->u;
    return true;
}

inline bool bool_field(const Json& m, const char* key, bool& out, std::string& err) {
    const Json* v = m.get(key);
    if (v == nullptr || v->type != Json::Type::Bool) {
        err = std::string("lastkv: meta.lastkv.meta.") + key + " must be a bool";
        return false;
    }
    out = v->b;
    return true;
}

inline bool shape_matches(const Json* shape, const TensorSpec& s) {
    if (shape == nullptr || !shape->is_array() || shape->count != (uint64_t) s.rank ||
        shape->items.size() != (size_t) s.rank)
        return false;
    for (int i = 0; i < s.rank; ++i) {
        const Json& d = shape->items[(size_t) i];
        if (d.type != Json::Type::Int || d.neg || d.u != (uint64_t) s.dims[i]) return false;
    }
    return true;
}

inline bool tensor_entry(const Json* layer, const char* lname, const TensorSpec& s, uint64_t limit,
                         uint64_t& off, std::string& err) {
    const Json* t = layer != nullptr ? layer->get(s.name) : nullptr;
    if (t == nullptr) {
        if (s.optional) { off = kLastkvAbsentOffset; return true; }
        err = std::string("lastkv: layer ") + lname + " has no tensor " + s.name;
        return false;
    }
    if (!t->is_object()) {
        err = std::string("lastkv: layer ") + lname + " has no tensor " + s.name;
        return false;
    }
    const Json* type = t->get("type");
    if (type == nullptr || !type->is_string() || type->s != "F32") {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " is not F32";
        return false;
    }
    if (!shape_matches(t->get("shape"), s)) {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " has the wrong shape";
        return false;
    }
    const Json* o = t->get("offset");
    const Json* b = t->get("bytes");
    if (o == nullptr || o->type != Json::Type::Int || o->neg || b == nullptr || b->type != Json::Type::Int || b->neg) {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " has an invalid offset or bytes";
        return false;
    }
    uint64_t elems = 1;
    for (int i = 0; i < s.rank; ++i) {
        const uint64_t d = (uint64_t) s.dims[i];
        if (d != 0 && elems > std::numeric_limits<uint64_t>::max() / d) {
            err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " overflows";
            return false;
        }
        elems *= d;
    }
    if (elems > std::numeric_limits<uint64_t>::max() / 4) {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " overflows";
        return false;
    }
    const uint64_t want = elems * 4;
    if (b->u64() != want) {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " has the wrong byte size";
        return false;
    }
    if (o->u64() % 4 != 0 || o->u64() > limit || want > limit - o->u64()) {
        err = std::string("lastkv: layer ") + lname + " tensor " + s.name + " lies outside the section";
        return false;
    }
    off = o->u64();
    return true;
}

}  // namespace lastkv_detail

/// Checks meta.lastkv's layer tensor tables against the config and the section's bytes, filling one offset plan per
/// consumer layer.  Host only: the loader and the CPU test both run it.
inline bool lastkv_plan(const Json& meta, const LastkvConfig& config, uint64_t section_bytes,
                        std::vector<LastkvLayerOffsets>& out, std::string& err) {
    using namespace lastkv_detail;
    out.clear();
    const Json* lkv = meta.get("lastkv");
    if (lkv == nullptr || !lkv->is_object()) { err = "lastkv: the pack has no meta.lastkv"; return false; }
    const Json* fmt = lkv->get("format");
    if (fmt != nullptr && (!fmt->is_string() || fmt->s != "tensors")) {
        err = "lastkv: meta.lastkv.format is not 'tensors'";
        return false;
    }
    const Json* rb = lkv->get("bytes");
    if (rb == nullptr || rb->type != Json::Type::Int || rb->neg || rb->u64() == 0 || rb->u64() > section_bytes) {
        err = "lastkv: meta.lastkv.bytes is missing or past the section";
        return false;
    }
    const uint64_t record_bytes = rb->u64();
    const Json* layers = lkv->get("layers");
    if (layers == nullptr || !layers->is_object()) { err = "lastkv: meta.lastkv has no tensor table"; return false; }

    static const TensorSpec kSpecs[] = {
        {"alpha_k_logits", &LastkvLayerOffsets::alpha_k, 1, {2, 0, 0}, true},
        {"alpha_v_logits", &LastkvLayerOffsets::alpha_v, 1, {2, 0, 0}, true},
        {"alpha_idx_logits", &LastkvLayerOffsets::alpha_idx, 1, {1, 0, 0}, true},
        {"mk_nope_hi", &LastkvLayerOffsets::mk_nope_hi, 2, {384, 384, 0}},
        {"mk_nope_lo", &LastkvLayerOffsets::mk_nope_lo, 2, {384, 384, 0}, true},
        {"mk_rope_a_hi", &LastkvLayerOffsets::mk_rope_a_hi, 3, {2, 2, 32}},
        {"mk_rope_a_lo", &LastkvLayerOffsets::mk_rope_a_lo, 3, {2, 2, 32}, true},
        {"mk_rope_b_hi", &LastkvLayerOffsets::mk_rope_b_hi, 3, {2, 2, 32}},
        {"mk_rope_b_lo", &LastkvLayerOffsets::mk_rope_b_lo, 3, {2, 2, 32}, true},
        {"mv_hi", &LastkvLayerOffsets::mv_hi, 2, {512, 512, 0}},
        {"mv_lo", &LastkvLayerOffsets::mv_lo, 2, {512, 512, 0}, true},
        {"dynq_w1", &LastkvLayerOffsets::dynq_w1, 3, {16, 192, 128}},
        {"dynq_w2", &LastkvLayerOffsets::dynq_w2, 3, {16, 128, 384}},
        {"dynq_w3", &LastkvLayerOffsets::dynq_w3, 3, {16, 192, 128}},
        {"dyno_w1", &LastkvLayerOffsets::dyno_w1, 3, {16, 512, 128}},
        {"dyno_w2", &LastkvLayerOffsets::dyno_w2, 3, {16, 128, 256}},
        {"dyno_wq", &LastkvLayerOffsets::dyno_wq, 3, {16, 192, 128}},
    };

    const uint64_t limit = std::min(section_bytes, record_bytes);
    out.resize(config.consumer_layers.size());
    for (size_t i = 0; i < config.consumer_layers.size(); ++i) {
        const std::string lname = std::to_string(config.consumer_layers[i]);
        const Json* layer = layers->get(lname);
        if (layer == nullptr || !layer->is_object()) {
            err = "lastkv: meta.lastkv.layers has no layer " + lname;
            return false;
        }
        for (const TensorSpec& s : kSpecs) {
            uint64_t off = 0;
            if (!tensor_entry(layer, lname.c_str(), s, limit, off, err)) return false;
            out[i].*s.field = off;
        }
    }
    return true;
}

inline bool LastkvConfig::from_meta(const Json& meta, const ModelGeometry& g, LastkvConfig& out, std::string& err) {
    using namespace lastkv_detail;
    out = LastkvConfig{};
    const Json* lkv = meta.get("lastkv");
    if (lkv == nullptr || !lkv->is_object()) { err = "lastkv: the pack has no meta.lastkv"; return false; }
    const Json* m = lkv->get("meta");
    if (m == nullptr || !m->is_object()) { err = "lastkv: meta.lastkv has no meta object"; return false; }

    if (g.n_layers != 40 || g.qsa_interval != 4) {
        err = "lastkv: requires qwen4exp's 40-layer, interval-4 geometry";
        return false;
    }
    if (g.head_dim != 256 || g.n_rot != 64 || g.n_head != 16 || g.n_head_kv != 2) {
        err = "lastkv: requires qwen4exp's 256 head_dim, 64 rotary_dim, 16 heads and 2 KV heads";
        return false;
    }

    if (!int_field(*m, "donor_layer", out.donor_layer, err) ||
        !int_field(*m, "chunk_size", out.chunk_size, err) ||
        !int_field(*m, "sink_tokens", out.sink_tokens, err) ||
        !int_field(*m, "rotary_dim", out.rotary_dim, err) ||
        !int_field(*m, "head_dim", out.head_dim, err) ||
        !int_field(*m, "n_head", out.n_head, err) ||
        !int_field(*m, "n_kv", out.n_kv, err) ||
        !int_field(*m, "dyn_rank", out.dyn_rank, err))
        return false;

    const Json* mode = m->get("prev_chunk_mode");
    if (mode == nullptr || !mode->is_string()) {
        err = "lastkv: meta.lastkv.meta.prev_chunk_mode must be a string";
        return false;
    }
    out.prev_chunk_mode = mode->s;
    if (!bool_field(*m, "use_cross_head_dual_donor", out.use_cross_head_dual_donor, err) ||
        !bool_field(*m, "use_dyn_adapter", out.use_dyn_adapter, err) ||
        !bool_field(*m, "use_kv_adapter", out.use_kv_adapter, err) ||
        !bool_field(*m, "keep_own_indexer", out.keep_own_indexer, err))
        return false;
    if (!out.use_dyn_adapter || !out.use_kv_adapter || !out.keep_own_indexer) {
        err = "lastkv: use_dyn_adapter, use_kv_adapter and keep_own_indexer must be true";
        return false;
    }
    if (const Json* policy = m->get("kv_policy")) {
        if (!policy->is_string() || policy->s != "custom") {
            err = "lastkv: unsupported kv_policy (only 'custom' or absent)";
            return false;
        }
    }
    if (const Json* blend = m->get("use_prev_chunk_blend")) {
        if (blend->type != Json::Type::Bool) {
            err = "lastkv: meta.lastkv.meta.use_prev_chunk_blend must be a bool";
            return false;
        }
        if (blend->b) {
            err = "lastkv: use_prev_chunk_blend=true is unsupported (sliding_1c does not blend the previous chunk)";
            return false;
        }
    }

    const Json* cl = m->get("consumer_layers");
    if (cl == nullptr || !cl->is_array() || cl->count != cl->items.size() || cl->items.empty()) {
        err = "lastkv: meta.lastkv.meta.consumer_layers must be a non-empty array";
        return false;
    }
    out.consumer_layers.clear();
    for (const Json& x : cl->items) {
        if (x.type != Json::Type::Int || x.neg || x.u > 2147483647ull) {
            err = "lastkv: meta.lastkv.meta.consumer_layers has a non-integer layer";
            return false;
        }
        out.consumer_layers.push_back((int) x.u);
    }
    if (!std::is_sorted(out.consumer_layers.begin(), out.consumer_layers.end()) ||
        std::adjacent_find(out.consumer_layers.begin(), out.consumer_layers.end()) != out.consumer_layers.end()) {
        err = "lastkv: meta.lastkv.meta.consumer_layers must be strictly increasing";
        return false;
    }

    if (out.head_dim != 256 || out.rotary_dim != 64 || out.n_head != 16 || out.n_kv != 2 || out.dyn_rank != 128) {
        err = "lastkv: unsupported head/rotary/rank widths (need head_dim 256, rotary_dim 64, n_head 16, n_kv 2, dyn_rank 128)";
        return false;
    }
    if (out.chunk_size < 1 || out.sink_tokens > out.chunk_size) {
        err = "lastkv: chunk_size and sink_tokens are out of range";
        return false;
    }
    if (out.prev_chunk_mode != "sliding_1c") {
        err = "lastkv: unsupported prev_chunk_mode '" + out.prev_chunk_mode + "' (only sliding_1c)";
        return false;
    }
    if (!out.use_cross_head_dual_donor) {
        err = "lastkv: use_cross_head_dual_donor must be true";
        return false;
    }
    if (out.donor_layer < 0 || out.donor_layer >= g.n_layers || !is_qsa_layer(g, out.donor_layer)) {
        err = "lastkv: donor_layer is not a qwen4exp QSA layer";
        return false;
    }
    const Json* c2d = m->get("consumer_to_donor");
    if (c2d == nullptr || !c2d->is_object()) {
        err = "lastkv: meta.lastkv.meta.consumer_to_donor must be an object";
        return false;
    }
    if (c2d->members.size() != out.consumer_layers.size()) {
        err = "lastkv: consumer_to_donor must map exactly the consumer layers to donor_layer";
        return false;
    }
    for (const int l : out.consumer_layers) {
        const Json* d = c2d->get(std::to_string(l));
        if (d == nullptr || d->type != Json::Type::Int || d->neg || d->u != (uint64_t) out.donor_layer) {
            err = "lastkv: consumer_to_donor must map every consumer layer to donor_layer";
            return false;
        }
    }
    std::vector<int> covered = out.consumer_layers;
    covered.push_back(out.donor_layer);
    std::sort(covered.begin(), covered.end());
    std::vector<int> expected;
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (is_qsa_layer(g, l)) expected.push_back((int) l);
    if (covered != expected) {
        err = "lastkv: donor and consumer layers must cover every QSA layer exactly once";
        return false;
    }
    return true;
}

/// The section's weights on the current device, owned as one allocation (RAII).
class LastkvWeights {
public:
    LastkvWeights() = default;
    ~LastkvWeights();
    LastkvWeights(const LastkvWeights&) = delete;
    LastkvWeights& operator=(const LastkvWeights&) = delete;

    /// Reads the config, validates the tensor table, copies the whole section to the current device and fills the
    /// per-consumer-layer views.  False with `err` on a malformed table or a failed copy; nothing is kept.
    bool load(const FileRange& section, const Json& meta, const ModelGeometry& g, std::string& err);

    bool on() const { return w_ != nullptr; }
    const LastkvConfig& config() const { return c_; }
    /// The consumer layer's views, or null when it is not a consumer.
    const LastkvLayerWeights* layer(int64_t l) const;
    const std::vector<LastkvLayerWeights>& layers() const { return layers_; }

private:
    LastkvConfig c_;
    std::vector<void*> allocs_;
    const uint8_t* w_ = nullptr;
    std::vector<LastkvLayerWeights> layers_;
};

inline const LastkvLayerWeights* LastkvWeights::layer(int64_t l) const {
    for (size_t i = 0; i < c_.consumer_layers.size(); ++i)
        if ((int64_t) c_.consumer_layers[i] == l && i < layers_.size()) return &layers_[i];
    return nullptr;
}

}  // namespace basalt::core
