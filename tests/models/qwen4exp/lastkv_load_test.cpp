// tests/models/qwen4exp/lastkv_load_test.cpp - the LastKV loader's metadata parse, geometry checks and tensor-table
// shape/span validation (host only, no pack file, no device).
#include "basalt/models/qwen4exp/decode/lastkv.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Spec {
    const char* name;
    const char* shape;
    uint64_t elems;
};

static const Spec kSpecs[] = {
    {"alpha_idx_logits", "[1]", 1},
    {"alpha_k_logits", "[2]", 2},
    {"alpha_v_logits", "[2]", 2},
    {"dyno_w1", "[16,512,128]", 16ull * 512 * 128},
    {"dyno_w2", "[16,128,256]", 16ull * 128 * 256},
    {"dyno_wq", "[16,192,128]", 16ull * 192 * 128},
    {"dynq_w1", "[16,192,128]", 16ull * 192 * 128},
    {"dynq_w2", "[16,128,384]", 16ull * 128 * 384},
    {"dynq_w3", "[16,192,128]", 16ull * 192 * 128},
    {"mk_nope_hi", "[384,384]", 384ull * 384},
    {"mk_nope_lo", "[384,384]", 384ull * 384},
    {"mk_rope_a_hi", "[2,2,32]", 2ull * 2 * 32},
    {"mk_rope_a_lo", "[2,2,32]", 2ull * 2 * 32},
    {"mk_rope_b_hi", "[2,2,32]", 2ull * 2 * 32},
    {"mk_rope_b_lo", "[2,2,32]", 2ull * 2 * 32},
    {"mv_hi", "[512,512]", 512ull * 512},
    {"mv_lo", "[512,512]", 512ull * 512},
};

struct GenOpts {
    bool bad_shape = false;
    bool omit_optional = false;
    bool omit_required = false;
    bool wrong_type = false;
};

static std::string make_meta(uint64_t& bytes, const GenOpts& opt = {}) {
    static const int consumers[] = {3, 7, 11, 15, 19, 23, 31, 35, 39};
    std::string layers;
    uint64_t at = 0;
    for (int il : consumers) {
        if (!layers.empty()) layers += ",";
        layers += "\"" + std::to_string(il) + "\":{";
        bool first = true;
        for (const Spec& s : kSpecs) {
            const std::string name = s.name;
            if (opt.omit_optional &&
                (name == "alpha_k_logits" || name == "alpha_v_logits" || name == "alpha_idx_logits" ||
                 name == "mk_nope_lo" || name == "mk_rope_a_lo" || name == "mk_rope_b_lo" || name == "mv_lo"))
                continue;
            if (opt.omit_required && name == "mv_hi") continue;
            at = (at + 255) / 256 * 256;
            const uint64_t off = at;
            const uint64_t nb = s.elems * 4;
            at += nb;
            const std::string shape = (opt.bad_shape && std::string(s.name) == "mk_nope_hi") ? "[384,385]" : s.shape;
            const char* type = (opt.wrong_type && std::string(s.name) == "mv_hi") ? "BF16" : "F32";
            if (!first) layers += ",";
            first = false;
            layers += std::string("\"") + s.name + "\":{\"shape\":" + shape + ",\"offset\":" +
                      std::to_string(off) + ",\"bytes\":" + std::to_string(nb) + ",\"type\":\"" + type + "\"}";
        }
        layers += "}";
    }
    at = (at + 255) / 256 * 256;
    bytes = at;
    std::string out = "{";
    out += "\"lastkv\":{\"section\":\"lastkv\",\"format\":\"tensors\",\"meta\":{";
    out += "\"donor_layer\":27,\"consumer_layers\":[3,7,11,15,19,23,31,35,39],";
    out += "\"consumer_to_donor\":{\"3\":27,\"7\":27,\"11\":27,\"15\":27,\"19\":27,\"23\":27,\"31\":27,\"35\":27,\"39\":27},";
    out += "\"chunk_size\":2048,\"sink_tokens\":1024,\"prev_chunk_mode\":\"sliding_1c\",";
    out += "\"rotary_dim\":64,\"head_dim\":256,\"n_head\":16,\"n_kv\":2,\"dyn_rank\":128,";
    out += "\"use_cross_head_dual_donor\":true,\"use_dyn_adapter\":true,\"use_kv_adapter\":true,\"keep_own_indexer\":true},";
    out += "\"layers\":{" + layers + "},\"bytes\":" + std::to_string(at) + "}}";
    return out;
}

static std::string replace_first(std::string s, const std::string& from, const std::string& to) {
    const size_t p = s.find(from);
    if (p != std::string::npos) s.replace(p, from.size(), to);
    return s;
}

static bool parse(const std::string& text, Json& out) {
    std::string err;
    if (!parse_json(text.data(), text.size(), out, err)) {
        std::printf("FAIL   parse: %s\n", err.c_str());
        return false;
    }
    return true;
}

int main() {
    ModelGeometry g;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;

    uint64_t bytes = 0;
    const std::string valid = make_meta(bytes);
    Json meta;
    if (!parse(valid, meta)) return 1;

    LastkvConfig cfg;
    std::string err;
    check(LastkvConfig::from_meta(meta, g, cfg, err), "a valid meta.lastkv parses");
    check(cfg.donor_layer == 27 && cfg.consumer_layers.size() == 9 && cfg.consumer_layers.front() == 3 &&
              cfg.consumer_layers.back() == 39,
          "donor and consumers parsed");
    check(cfg.chunk_size == 2048 && cfg.sink_tokens == 1024 && cfg.prev_chunk_mode == "sliding_1c",
          "chunk, sink and mode parsed");
    check(cfg.rotary_dim == 64 && cfg.head_dim == 256 && cfg.n_head == 16 && cfg.n_kv == 2 && cfg.dyn_rank == 128,
          "head widths parsed");
    check(cfg.use_cross_head_dual_donor && cfg.use_dyn_adapter && cfg.use_kv_adapter && cfg.keep_own_indexer,
          "adapter flags parsed");

    std::vector<LastkvLayerOffsets> plan;
    check(lastkv_plan(meta, cfg, bytes, plan, err), "the valid layer table plans");
    check(plan.size() == 9, "one offset plan per consumer layer");
    check(plan[0].alpha_idx == 0 && plan[0].alpha_k % 4 == 0 && plan[0].mv_hi < bytes,
          "the first layer's tensor offsets land inside the section");

    {
        LastkvConfig c;
        std::string e;
        Json m;
        parse(replace_first(valid, "\"prev_chunk_mode\":\"sliding_1c\"", "\"prev_chunk_mode\":\"full\""), m);
        check(!LastkvConfig::from_meta(m, g, c, e) && e.find("prev_chunk_mode") != std::string::npos,
              "an unsupported prev_chunk_mode is refused");
        parse(replace_first(valid, "\"use_cross_head_dual_donor\":true", "\"use_cross_head_dual_donor\":false"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "use_cross_head_dual_donor=false is refused");
        parse(replace_first(valid, "\"head_dim\":256", "\"head_dim\":128"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "a head_dim other than 256 is refused");
        parse(replace_first(valid, "\"donor_layer\":27", "\"donor_layer\":23"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "a donor duplicating a consumer is refused");
        parse(replace_first(valid, "\"use_dyn_adapter\":true", "\"use_dyn_adapter\":false"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "use_dyn_adapter=false is refused");
        parse(replace_first(valid, "\"use_kv_adapter\":true", "\"use_kv_adapter\":false"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "use_kv_adapter=false is refused");
        parse(replace_first(valid, "\"keep_own_indexer\":true", "\"keep_own_indexer\":false"), m);
        check(!LastkvConfig::from_meta(m, g, c, e), "keep_own_indexer=false is refused");
        parse(replace_first(valid, "\"use_cross_head_dual_donor\":true,",
                            "\"use_prev_chunk_blend\":true,\"use_cross_head_dual_donor\":true,"), m);
        check(!LastkvConfig::from_meta(m, g, c, e) && e.find("use_prev_chunk_blend") != std::string::npos,
              "use_prev_chunk_blend=true is refused");
        parse(replace_first(valid, "\"use_cross_head_dual_donor\":true,",
                            "\"use_prev_chunk_blend\":false,\"use_cross_head_dual_donor\":true,"), m);
        check(LastkvConfig::from_meta(m, g, c, e), "use_prev_chunk_blend=false is accepted");
        parse(replace_first(valid, "\"use_cross_head_dual_donor\":true,",
                            "\"kv_policy\":\"custom\",\"use_cross_head_dual_donor\":true,"), m);
        check(LastkvConfig::from_meta(m, g, c, e), "kv_policy=custom is accepted");
        parse(replace_first(valid, "\"use_cross_head_dual_donor\":true,",
                            "\"kv_policy\":\"1kv\",\"use_cross_head_dual_donor\":true,"), m);
        check(!LastkvConfig::from_meta(m, g, c, e) && e.find("kv_policy") != std::string::npos,
              "an unsupported kv_policy is refused");
        parse(replace_first(valid, "\"3\":27", "\"3\":23"), m);
        check(!LastkvConfig::from_meta(m, g, c, e) && e.find("consumer_to_donor") != std::string::npos,
              "a consumer mapped to another donor is refused");
        ModelGeometry g48 = g;
        g48.n_layers = 48;
        parse(valid, m);
        check(!LastkvConfig::from_meta(m, g48, c, e), "a non-40-layer geometry is refused");
    }

    {
        GenOpts bad_shape;
        bad_shape.bad_shape = true;
        uint64_t b = 0;
        Json m;
        parse(make_meta(b, bad_shape), m);
        LastkvConfig c;
        std::string e;
        std::vector<LastkvLayerOffsets> p;
        check(LastkvConfig::from_meta(m, g, c, e) && !lastkv_plan(m, c, b, p, e) &&
                  e.find("wrong shape") != std::string::npos,
              "a wrong tensor shape is refused");
    }
    {
        GenOpts omit;
        omit.omit_optional = true;
        uint64_t b = 0;
        Json m;
        parse(make_meta(b, omit), m);
        LastkvConfig c;
        std::string e;
        std::vector<LastkvLayerOffsets> p;
        check(LastkvConfig::from_meta(m, g, c, e) && lastkv_plan(m, c, b, p, e) && p.size() == 9 &&
                  p[0].alpha_k == kLastkvAbsentOffset && p[0].alpha_v == kLastkvAbsentOffset &&
                  p[0].alpha_idx == kLastkvAbsentOffset && p[0].mk_nope_lo == kLastkvAbsentOffset &&
                  p[0].mk_rope_a_lo == kLastkvAbsentOffset && p[0].mk_rope_b_lo == kLastkvAbsentOffset &&
                  p[0].mv_lo == kLastkvAbsentOffset && p[0].mv_hi != kLastkvAbsentOffset,
              "sliding_1c/hi-only accepts a pack without alpha and lo tensors");
    }
    {
        GenOpts omit;
        omit.omit_required = true;
        uint64_t b = 0;
        Json m;
        parse(make_meta(b, omit), m);
        LastkvConfig c;
        std::string e;
        std::vector<LastkvLayerOffsets> p;
        check(LastkvConfig::from_meta(m, g, c, e) && !lastkv_plan(m, c, b, p, e),
              "a missing required consumer tensor is refused");
    }
    {
        GenOpts wrong_type;
        wrong_type.wrong_type = true;
        uint64_t b = 0;
        Json m;
        parse(make_meta(b, wrong_type), m);
        LastkvConfig c;
        std::string e;
        std::vector<LastkvLayerOffsets> p;
        check(LastkvConfig::from_meta(m, g, c, e) && !lastkv_plan(m, c, b, p, e),
              "a non-F32 tensor is refused");
    }
    {
        LastkvConfig c;
        std::string e;
        std::vector<LastkvLayerOffsets> p;
        check(LastkvConfig::from_meta(meta, g, c, e) && !lastkv_plan(meta, c, bytes - 4, p, e),
              "a tensor table past the section's bytes is refused");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
