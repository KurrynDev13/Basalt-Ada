// src/models/qwen4exp/load/lora.cpp - --lora: merge a PEFT-style LoRA safetensors file into the pack's int8-row
// dense projections at start (see lora.hpp).
//
// The quantization convention reproduced here is the converter's, so merged weights are exactly what tools/convert
// would have written (checkpoint_tensors.py i8_quantize): one FP32 scale per row - the row's amax / 127 stored as
// float32 - and codes rounded against that stored scale to nearest with ties to even, clamped to +/-127; a zero
// scale's codes are zero.
//
// The order convention is the converter's too (model_sections.py gdn_index): above `first`, GGUF position p holds
// checkpoint row/col first + block_source((p - first) / d) * d + (p - first) % d, where
// block_source(b) = (b % k_heads) * (v_heads / k_heads) + b / k_heads.  The converter stores attn_qkv's value rows
// (first = 2*k*d, the q and k channels ahead of them), attn_gate's rows and ssm_out's columns in that order, while
// a LoRA's A/B matrices are in checkpoint order - so the merge reads each targeted row or column through this map.
// The geometry is the model's own (ModelGeometry's GDN fields, which the converter reads as linear_num_key_heads /
// linear_num_value_heads / linear_key_head_dim); a pack whose stored order disagrees with it is refused by name.
//
// The merge runs on the host: each tensor's codes and scales come off the device, every row is dequantized, the
// delta B @ A scaled by alpha / rank is added, and the row is requantized by the rule above; results go back in
// place.  Rows are independent and each element's sum runs over the rank in one fixed order, so a merge is
// bit-identical whatever the thread count.
#include "lora.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {

using basalt::core::Json;

// ---- the safetensors file: an 8-byte little-endian header length, a JSON header, then the tensors' bytes

struct Entry {
    std::string dtype;
    std::vector<int64_t> shape;
    int64_t begin = 0, end = 0;   // within the data section
};

bool read_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open '" + path + "'";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz < 8) {
        err = "'" + path + "' is too small to be a safetensors file";
        return false;
    }
    out.resize((size_t) sz);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read '" + path + "'";
        return false;
    }
    return true;
}

bool parse_safetensors(const std::vector<uint8_t>& buf, std::map<std::string, Entry>& entries, uint64_t& data_base,
                       const Json** metadata, std::string& err) {
    if (buf.size() < 8) {
        err = "the file is too small to be a safetensors file";
        return false;
    }
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, buf.data(), 8);
    if (hdr_len == 0 || 8 + hdr_len > buf.size()) {
        err = "invalid safetensors header length";
        return false;
    }
    Json hdr;
    if (!basalt::core::parse_json(reinterpret_cast<const char*>(buf.data() + 8), (size_t) hdr_len, hdr, err)) {
        err = "safetensors JSON header: " + err;
        return false;
    }
    if (!hdr.is_object()) {
        err = "safetensors header is not an object";
        return false;
    }
    data_base = 8 + hdr_len;
    const uint64_t data_bytes = buf.size() - data_base;
    *metadata = nullptr;
    for (const auto& kv : hdr.members) {
        const std::string& name = kv.first;
        const Json& val = kv.second;
        if (name == "__metadata__") {
            if (val.is_object()) *metadata = &val;
            continue;
        }
        if (!val.is_object()) {
            err = "safetensors entry '" + name + "' is not an object";
            return false;
        }
        const Json* dt = val.get("dtype");
        const Json* sh = val.get("shape");
        const Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->items.size() != 2) {
            err = "safetensors entry '" + name + "' is missing dtype/shape/data_offsets";
            return false;
        }
        Entry e;
        e.dtype = dt->s;
        for (const Json& s : sh->items) {
            if (!s.is_number()) {
                err = "safetensors entry '" + name + "' has a non-integer shape";
                return false;
            }
            e.shape.push_back(s.i64());
        }
        int64_t b[2] = {0, 0};
        for (int i = 0; i < 2; ++i) {
            const Json& o = off->items[i];
            if (!o.is_number()) {
                err = "safetensors entry '" + name + "' has non-integer data_offsets";
                return false;
            }
            b[i] = o.i64();
        }
        if (b[0] < 0 || b[1] < b[0] || (uint64_t) b[1] > data_bytes) {
            err = "safetensors entry '" + name + "' has out-of-range data_offsets";
            return false;
        }
        e.begin = b[0];
        e.end = b[1];
        entries.emplace(name, std::move(e));
    }
    if (entries.empty()) {
        err = "the safetensors file holds no tensors";
        return false;
    }
    return true;
}

// rank/alpha as the file states them: a number, or a string holding one (PEFT writes strings)
bool meta_number(const Json* md, const char* key, int64_t& out) {
    if (md == nullptr) return false;
    const Json* v = md->get(key);
    if (v == nullptr) return false;
    if (v->is_number()) {
        out = v->i64();
        return out > 0;
    }
    if (v->is_string()) {
        errno = 0;
        char* endp = nullptr;
        const long long n = std::strtoll(v->s.c_str(), &endp, 10);
        if (errno != 0 || endp == v->s.c_str() || *endp != '\0' || n <= 0) return false;
        out = n;
        return true;
    }
    return false;
}

// ---- the storage orders

enum class Perm { None, Rows, Cols };

// model_sections.py gdn_block_source / gdn_index for one position: the checkpoint row or column a GGUF position
// above `first` holds.  Identity below `first`.
int64_t gdn_src(int64_t pos, int64_t first, int64_t v_heads, int64_t k_heads, int64_t head) {
    if (pos < first) return pos;
    const int64_t b = (pos - first) / head;
    const int64_t lane = (pos - first) % head;
    const int64_t src_head = (b % k_heads) * (v_heads / k_heads) + b / k_heads;
    return first + src_head * head + lane;
}

// ---- the modules v1 merges: the checkpoint name -> the pack's canonical tensor, its stored order and its pattern.
// A file naming anything else is refused by that name - a silently skipped module would be a subtly wrong model,
// not a smaller one.
struct ModuleRule {
    const char* suffix;
    const char* pat;   // the canonical name's printf pattern, %lld for the layer
    Perm perm;
    bool gdn_first;    // Rows tensors whose `first` is 2*k*d (the q and k channels) rather than 0
};

const ModuleRule kRules[] = {
    {"linear_attn.in_proj_qkv", "blk.%lld.attn_qkv.weight", Perm::Rows, true},
    {"linear_attn.in_proj_z", "blk.%lld.attn_gate.weight", Perm::Rows, false},
    {"linear_attn.out_proj", "blk.%lld.ssm_out.weight", Perm::Cols, false},
    {"self_attn.q_proj", "blk.%lld.attn_q.weight", Perm::None, false},
    {"self_attn.k_proj", "blk.%lld.attn_k.weight", Perm::None, false},
    {"self_attn.v_proj", "blk.%lld.attn_v.weight", Perm::None, false},
    {"self_attn.o_proj", "blk.%lld.attn_output.weight", Perm::None, false},
    {"mlp.shared_expert.gate_proj", "blk.%lld.ffn_gate_shexp.weight", Perm::None, false},
    {"mlp.shared_expert.up_proj", "blk.%lld.ffn_up_shexp.weight", Perm::None, false},
    {"mlp.shared_expert.down_proj", "blk.%lld.ffn_down_shexp.weight", Perm::None, false},
};

std::string canonical_name(const ModuleRule& rule, int64_t layer) {
    char buf[96];
    std::snprintf(buf, sizeof buf, rule.pat, (long long) layer);
    return buf;
}

// One tensor's rows on the host: dequantize each row, add its delta (B's checkpoint row against A, scaled by
// alpha/rank), requantize by the converter's rule and store the new codes and scales back over the inputs.
// `a`/`b` are already float32; `col_src` is null unless the tensor's columns are stored permuted (Cols).
void merge_rows(int64_t in, int64_t out, int64_t rank, float lora_scale, const float* a, const float* b, Perm perm,
                int64_t first, int64_t k_heads, int64_t v_heads, int64_t head_dim,
                const std::vector<int64_t>* col_src, uint8_t* codes, float* scales) {
    unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = (int) std::min<unsigned>((hw ? hw : 1), 16);
    auto worker = [&](int64_t r0, int64_t r1) {
        std::vector<float> w((size_t) in);
        for (int64_t j = r0; j < r1; ++j) {
            const int64_t src_row = perm == Perm::Rows ? gdn_src(j, first, v_heads, k_heads, head_dim) : j;
            const float row_scale = scales[j];
            for (int64_t c = 0; c < in; ++c) w[c] = (float)(int8_t) codes[(size_t) j * in + c] * row_scale;
            const float* brow = b + (size_t) src_row * rank;
            for (int64_t kk = 0; kk < rank; ++kk) {
                const float bv = brow[kk];
                if (bv == 0.0f) continue;
                const float scaled = bv * lora_scale;
                const float* arow = a + (size_t) kk * in;
                if (col_src == nullptr) {
                    for (int64_t c = 0; c < in; ++c) w[c] += scaled * arow[c];
                } else {
                    for (int64_t c = 0; c < in; ++c) w[c] += scaled * arow[(*col_src)[c]];
                }
            }
            // i8_quantize's row rule: amax / 127 stored as float32, codes against that stored scale to nearest with
            // ties to even, clamped to +/-127; a zero scale's codes are zero.
            float amax = 0.0f;
            for (int64_t c = 0; c < in; ++c) {
                const float x = std::fabs(w[c]);
                if (x > amax) amax = x;
            }
            const float s = amax / 127.0f;
            scales[j] = s;
            int8_t* crow = reinterpret_cast<int8_t*>(codes + (size_t) j * in);
            if (s > 0.0f) {
                for (int64_t c = 0; c < in; ++c) {
                    float q = std::rintf(w[c] / s);
                    q = std::fminf(std::fmaxf(q, -127.0f), 127.0f);
                    crow[c] = (int8_t)(int) q;
                }
            } else {
                std::memset(crow, 0, (size_t) in);
            }
        }
    };
    const int64_t chunk = (out + nthreads - 1) / nthreads;
    std::vector<std::thread> ts;
    for (int t = 0; t < nthreads; ++t) {
        const int64_t r0 = (int64_t) t * chunk;
        const int64_t r1 = std::min<int64_t>(out, r0 + chunk);
        if (r0 >= r1) break;
        ts.emplace_back(worker, r0, r1);
    }
    for (std::thread& th : ts) th.join();
}

}  // namespace

bool apply_lora(const std::string& path, basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g,
                std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> buf;
    if (!read_file(path, buf, err)) return false;

    std::map<std::string, Entry> entries;
    uint64_t data_base = 0;
    const Json* metadata = nullptr;
    if (!parse_safetensors(buf, entries, data_base, &metadata, err)) {
        err = path + ": " + err;
        return false;
    }

    int64_t rank = 0, alpha = 0;
    if (!meta_number(metadata, "rank", rank) || !meta_number(metadata, "alpha", alpha)) {
        err = path + ": its metadata lacks a usable rank/alpha (PEFT writes both into the safetensors header); "
                "--lora needs them";
        return false;
    }
    const float lora_scale = (float)((double) alpha / (double) rank);

    // Collect the file's A/B pairs by canonical name.  Entries that are not LoRA tensors at all are ignored; a LoRA
    // tensor whose module v1 does not merge is refused by name.
    struct Pair {
        const ModuleRule* rule = nullptr;
        int64_t layer = 0;
        std::string canonical;
        std::string a_key, b_key;
    };
    std::map<std::string, Pair> pairs;
    const std::string prefix = "model.layers.";
    for (const auto& kv : entries) {
        const std::string& key = kv.first;
        if (key.size() <= 7) continue;
        const bool is_a = key.compare(key.size() - 7, 7, ".lora_A") == 0;
        const bool is_b = !is_a && key.compare(key.size() - 7, 7, ".lora_B") == 0;
        if (!is_a && !is_b) continue;
        const std::string base = key.substr(0, key.size() - 7);
        if (base.compare(0, prefix.size(), prefix) != 0) {
            err = key + ": not a model.layers.<n>.<module>.lora_A/B tensor";
            return false;
        }
        // The layer number accumulates from zero: no digits is "p still at the prefix", not a sentinel value that
        // the accumulation would then corrupt (-1 * 10 + 0 = -10 for layer 0).  A huge number stops growing past
        // the model's size and the dot check below refuses it.
        size_t p = prefix.size();
        int64_t layer = 0;
        while (p < base.size() && base[p] >= '0' && base[p] <= '9') {
            if (layer > g.n_layers) break;
            layer = layer * 10 + (base[p++] - '0');
        }
        if (p == prefix.size() || p >= base.size() || base[p] != '.' || layer >= g.n_layers) {
            err = key + ": not a model.layers.<n>.<module> tensor of this " + std::to_string(g.n_layers) + "-layer model";
            return false;
        }
        const std::string module = base.substr(p + 1);
        const ModuleRule* rule = nullptr;
        for (const ModuleRule& r : kRules) {
            if (module == r.suffix) {
                rule = &r;
                break;
            }
        }
        if (rule == nullptr) {
            err = key + ": module '" + module + "' is not a merge target in v1 (attention and shared-expert "
                  "projections only)";
            return false;
        }
        const std::string canon = canonical_name(*rule, layer);
        Pair& pr = pairs[canon];
        pr.rule = rule;
        pr.layer = layer;
        pr.canonical = canon;   // the map key alone is not enough: the merge looks tensors up by this field
        if (is_a) {
            if (!pr.a_key.empty()) {
                err = key + ": two lora_A tensors map to the same '" + pr.canonical + "'";
                return false;
            }
            pr.a_key = key;
        } else {
            if (!pr.b_key.empty()) {
                err = key + ": two lora_B tensors map to the same '" + pr.canonical + "'";
                return false;
            }
            pr.b_key = key;
        }
    }
    if (pairs.empty()) {
        err = path + ": holds no mappable LoRA tensors";
        return false;
    }
    for (const auto& kv : pairs) {
        const Pair& pr = kv.second;
        if (pr.a_key.empty() || pr.b_key.empty()) {
            err = pr.canonical + ": the file has " + (pr.a_key.empty() ? "lora_B but no lora_A" : "lora_A but no lora_B");
            return false;
        }
    }

    // The loader's queued reads may still be in flight when this runs; one sync before anything moves.
    cudaDeviceSynchronize();

    size_t merged = 0;
    uint64_t bytes_moved = 0;
    for (const auto& kv : pairs) {
        const Pair& pr = kv.second;
        const Entry& ae = entries.at(pr.a_key);
        const Entry& be = entries.at(pr.b_key);

        const basalt::core::WeightRef* ref = wt.find(pr.canonical);
        if (ref == nullptr) {
            err = pr.canonical + " (" + pr.a_key + "): the pack has no such tensor";
            return false;
        }
        if (ref->i8 == nullptr || ref->i8_scales == nullptr) {
            err = pr.canonical + ": is not served from an int8 copy (native GGUF blocks or absent); --lora v1 merges "
                  "only the pack's int8 projections";
            return false;
        }
        if (ae.dtype != "BF16" || be.dtype != "BF16") {
            err = pr.canonical + ": its A/B matrices are " + ae.dtype + "/" + be.dtype + "; v1 merges BF16 only";
            return false;
        }

        const int64_t in = ref->ne0, out = ref->ne1;
        if (ae.shape.size() != 2 || ae.shape[0] != rank || ae.shape[1] != in) {
            err = pr.a_key + ": is [" + std::to_string(ae.shape.size() > 0 ? ae.shape[0] : -1) + ", " +
                  std::to_string(ae.shape.size() > 1 ? ae.shape[1] : -1) + "], expected [rank=" + std::to_string(rank) +
                  ", in=" + std::to_string(in) + "]";
            return false;
        }
        if (be.shape.size() != 2 || be.shape[0] != out || be.shape[1] != rank) {
            err = pr.b_key + ": is [" + std::to_string(be.shape.size() > 0 ? be.shape[0] : -1) + ", " +
                  std::to_string(be.shape.size() > 1 ? be.shape[1] : -1) + "], expected [out=" + std::to_string(out) +
                  ", rank=" + std::to_string(rank) + "]";
            return false;
        }
        if ((uint64_t)(ae.end - ae.begin) != (uint64_t) 2 * rank * in ||
            (uint64_t)(be.end - be.begin) != (uint64_t) 2 * out * rank) {
            err = pr.canonical + ": its A/B byte sizes disagree with their shapes";
            return false;
        }

        // The permuted tensors' stored order must match the model's own GDN geometry, or the merge would read the
        // wrong rows or columns.
        int64_t first = 0, k_heads = 0, v_heads = 0, head_dim = 0;
        if (pr.rule->perm != Perm::None) {
            k_heads = g.ssm_k_heads;
            v_heads = g.ssm_v_heads;
            head_dim = g.ssm_state_size;
            if (k_heads <= 0 || v_heads % k_heads != 0 || head_dim <= 0) {
                err = pr.canonical + ": the model's GDN geometry is unusable for its stored order";
                return false;
            }
            first = pr.rule->gdn_first ? 2 * k_heads * head_dim : 0;
            const int64_t n = pr.rule->perm == Perm::Rows ? out : in;
            if (n <= first || (n - first) % head_dim != 0 || (n - first) / head_dim != v_heads) {
                err = pr.canonical + ": its stored order does not match the model's GDN geometry (" +
                      std::to_string(out) + "x" + std::to_string(in) + ", k=" + std::to_string(k_heads) + " v=" +
                      std::to_string(v_heads) + " d=" + std::to_string(head_dim) + ")";
                return false;
            }
        }

        // Its bytes off the device, merged on the host, back in place.
        std::vector<uint8_t> codes((size_t) out * (size_t) in);
        std::vector<float> scales((size_t) out);
        if (cudaMemcpy(codes.data(), ref->i8, codes.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(scales.data(), ref->i8_scales, scales.size() * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            err = pr.canonical + ": reading its int8 copy off the device failed";
            return false;
        }

        const uint16_t* a_raw = reinterpret_cast<const uint16_t*>(buf.data() + data_base + ae.begin);
        const uint16_t* b_raw = reinterpret_cast<const uint16_t*>(buf.data() + data_base + be.begin);
        std::vector<float> a_f32((size_t) rank * (size_t) in), b_f32((size_t) out * (size_t) rank);
        for (size_t i = 0; i < a_f32.size(); ++i) a_f32[i] = basalt::bf16_to_fp32(a_raw[i]);
        for (size_t i = 0; i < b_f32.size(); ++i) b_f32[i] = basalt::bf16_to_fp32(b_raw[i]);

        std::vector<int64_t> col_src;
        if (pr.rule->perm == Perm::Cols) {
            col_src.resize((size_t) in);
            for (int64_t c = 0; c < in; ++c) col_src[(size_t) c] = gdn_src(c, 0, v_heads, k_heads, head_dim);
        }

        merge_rows(in, out, rank, lora_scale, a_f32.data(), b_f32.data(), pr.rule->perm, first, k_heads, v_heads,
                   head_dim, pr.rule->perm == Perm::Cols ? &col_src : nullptr, codes.data(), scales.data());

        void* d_codes = (void*) ref->i8;
        void* d_scales = (void*) ref->i8_scales;
        if (cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            err = pr.canonical + ": writing its merged copy back to the device failed";
            return false;
        }
        bytes_moved += codes.size() + scales.size() * sizeof(float);
        ++merged;
    }

    // Everything the merge wrote must be visible before any graph captures or reads these matrices.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "the merged copies did not settle on the device";
        return false;
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt lora",
                      "merged %zu LoRA tensors (rank %lld, alpha %lld, scale %.4f) into the int8 projections "
                      "(%.0f MiB moved) in %.1f s",
                      merged, (long long) rank, (long long) alpha, (double) lora_scale,
                      (double) bytes_moved / 1048576.0, secs);
    return true;
}

}  // namespace basalt::models::qwen4exp