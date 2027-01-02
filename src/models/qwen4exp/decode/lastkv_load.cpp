// src/models/qwen4exp/decode/lastkv_load.cpp - the LastKV section read, validated and copied to one device buffer.
#include "basalt/models/qwen4exp/decode/lastkv.hpp"

#include "basalt/core/device_take.hpp"

#include <cuda_runtime.h>

#include <limits>

namespace basalt::core {

LastkvWeights::~LastkvWeights() {
    for (void* p : allocs_) cudaFree(p);
}

bool LastkvWeights::load(const FileRange& section, const Json& meta, const ModelGeometry& g, std::string& err) {
    w_ = nullptr;
    layers_.clear();
    c_ = LastkvConfig{};
    const uint64_t section_bytes = section.bytes != 0 ? section.bytes : section.size();
    if (!LastkvConfig::from_meta(meta, g, c_, err)) return false;
    std::vector<LastkvLayerOffsets> offs;
    if (!lastkv_plan(meta, c_, section_bytes, offs, err)) return false;
    if (section_bytes == 0 || section_bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "lastkv: the section's size is out of range";
        return false;
    }
    std::vector<uint8_t> host((size_t) section_bytes);
    if (!read_range_at(section, 0, host.data(), section_bytes, err)) return false;

    bool ok = true;
    void* const buf = device_take(allocs_, (size_t) section_bytes, ok);
    if (!ok || buf == nullptr) {
        err = "lastkv: out of device memory for the weights";
        return false;
    }
    if (const cudaError_t rc = cudaMemcpy(buf, host.data(), (size_t) section_bytes, cudaMemcpyHostToDevice);
        rc != cudaSuccess) {
        err = std::string("lastkv: copying the section to the device: ") + cudaGetErrorString(rc);
        return false;
    }
    w_ = static_cast<const uint8_t*>(buf);
    layers_.resize(offs.size());
    for (size_t i = 0; i < offs.size(); ++i) {
        const LastkvLayerOffsets& o = offs[i];
        LastkvLayerWeights& L = layers_[i];
        const auto at = [&](uint64_t off) -> const float* {
            return off == kLastkvAbsentOffset ? nullptr : reinterpret_cast<const float*>(w_ + off);
        };
        L.alpha_k = at(o.alpha_k);
        L.alpha_v = at(o.alpha_v);
        L.alpha_idx = at(o.alpha_idx);
        L.mk_nope_hi = at(o.mk_nope_hi);
        L.mk_nope_lo = at(o.mk_nope_lo);
        L.mk_rope_a_hi = at(o.mk_rope_a_hi);
        L.mk_rope_a_lo = at(o.mk_rope_a_lo);
        L.mk_rope_b_hi = at(o.mk_rope_b_hi);
        L.mk_rope_b_lo = at(o.mk_rope_b_lo);
        L.mv_hi = at(o.mv_hi);
        L.mv_lo = at(o.mv_lo);
        L.dynq_w1 = at(o.dynq_w1);
        L.dynq_w2 = at(o.dynq_w2);
        L.dynq_w3 = at(o.dynq_w3);
        L.dyno_w1 = at(o.dyno_w1);
        L.dyno_w2 = at(o.dyno_w2);
        L.dyno_wq = at(o.dyno_wq);
    }
    return true;
}

}  // namespace basalt::core
