#include "basalt/kernels/logprobs.hpp"
#include "models/bailingmoe3/runtime.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace basalt::models::bailingmoe3 {
namespace {

using model::Result;
using model::Status;
using Sessions = std::vector<std::unique_ptr<model::ModelSession>>;
using core::Json;

constexpr const char* kArch = "bailingmoe3";
constexpr int kContext = 131072;
constexpr size_t kRunning = kKda * (kState + kConv) * sizeof(float);
constexpr size_t kPacked = kKda * (kConv + kHeads) * sizeof(float);

model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = kLayers;
    d.n_embd = kWidth;
    d.n_vocab = kVocab;
    d.n_expert = kExperts;
    d.n_expert_used = kUsed;
    d.n_ff_exp = kHidden;
    d.n_expert_shared = 1;
    d.context_length = kContext;
    return d;
}

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

Result error(const std::string& what) { return {Status::Error, "bailingmoe3: " + what}; }

const Json& field(const Json& parent, const std::string& key) {
    if (const auto* j = parent.get(key)) return *j;
    throw std::runtime_error("missing " + key);
}

uint64_t integer(const Json& j) {
    if (j.type != Json::Type::Int || j.neg) throw std::runtime_error("expected unsigned integer");
    return j.u;
}

constexpr std::pair<const char*,double> geometry[] = {
    {"block_count",24}, {"embedding_length",1536}, {"feed_forward_length",4608}, {"vocab_size",157184},
    {"context_length",131072}, {"attention.head_count",16}, {"rope.freq_base",6000000},
    {"expert_count",128}, {"expert_used_count",8}, {"expert_group_count",8}, {"expert_group_used_count",4},
    {"expert_gating_func",2}, {"expert_weights_scale",2.5}, {"ssm.conv_kernel",4}, {"kda.head_dim",128},
    {"kda.gate_lower_bound",-5}, {"attention.q_lora_rank",256}, {"attention.kv_lora_rank",512},
    {"rope.dimension_count",64}, {"attention.key_length_mla",192}, {"attention.value_length_mla",128},
    {"expert_feed_forward_length",512}, {"expert_shared_feed_forward_length",512}, {"expert_shared_count",1},
    {"leading_dense_block_count",1}
};

void validate_pack(const Json& meta) {
    if (field(meta,"arch").s != kArch) throw std::runtime_error("requires a bailingmoe3 pack");
    const auto& g = field(meta,"geometry");
    for (auto [name,value] : geometry)
        if (field(g,name).num() != value) throw std::runtime_error(std::string("unsupported ") + name);
    for (const char* name : {"kda.safe_gate","no_kda_lora","rope_interleave","expert_weights_norm"})
        if (!field(g,name).b) throw std::runtime_error(std::string("requires ") + name);
    if (std::abs(field(g,"attention.layer_norm_rms_epsilon").num() - 1e-6) > 1e-12)
        throw std::runtime_error("unsupported RMS epsilon");
    const auto& heads = field(g,"attention.head_count_kv");
    if (heads.count != kLayers || heads.items.size() != kLayers) throw std::runtime_error("invalid layer count");
    for (int i = 0; i < kLayers; ++i)
        if (integer(heads.items[i]) != (i % 4 == 3)) throw std::runtime_error("unexpected KDA/MLA schedule");
}

struct Weights {
    const Json& tensors;
    const uint8_t* base;
    uint64_t bytes;
    std::string prefix;

    Matrix get(const std::string& key, std::initializer_list<int> dims, int expected = -1) const {
        const auto name = prefix + key;
        const auto& j = field(tensors,name);
        const auto& shape = field(j,"shape");
        if (shape.count != dims.size() || shape.items.size() != dims.size())
            throw std::runtime_error("wrong rank of " + name);
        size_t i = 0;
        for (int dim : dims)
            if (integer(shape.items[i++]) != uint64_t(dim)) throw std::runtime_error("wrong shape of " + name);
        const uint64_t type = integer(field(j,"type_id"));
        if (expected == -1 ? type != 12 && type != 14 : type != uint64_t(expected))
            throw std::runtime_error("unsupported type of " + name + " (use Moon-Beam 1.5 Q4_K_M)");
        const int cols = *dims.begin(), rows = dims.size() >= 2 ? dims.begin()[1] : 1;
        const int pitch = type == 0 ? cols * 4 : type == 6 ? cols / 32 * 22 : cols / 256 * (type == 12 ? 144 : 210);
        const uint64_t off = integer(field(j,"offset")), size = integer(field(j,"bytes"));
        if (size != uint64_t(pitch) * rows * (dims.size() == 3 ? dims.begin()[2] : 1) ||
            off > bytes || size > bytes - off || (off % 4))
            throw std::runtime_error("invalid bounds of " + name);
        return {base + off, int(type), cols, rows, pitch};
    }

    const float* floats(const std::string& key, std::initializer_list<int> dims) const {
        return reinterpret_cast<const float*>(get(key,dims,0).data);
    }
};

struct DeviceBuffer {
    uint8_t* ptr = nullptr;
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void allocate(size_t n) { check(cudaMalloc(&ptr,n)); }
};

void load_section(core::LoadPlan& reads, const core::FileRange& r, DeviceBuffer& dst, int device) {
    dst.allocate(r.bytes);
    core::LoadItem item;
    item.file = reads.file(r);
    item.off = r.offset;
    item.bytes = r.bytes;
    item.dev = dst.ptr;
    item.device = device;
    reads.add(item);
}

constexpr size_t kCachePerToken = kMla * kKv * sizeof(uint16_t);
constexpr size_t kExtra = kContext*sizeof(int32_t) + 2*kVocab*sizeof(float) + ((kVocab+31)/32)*sizeof(uint32_t);

model::CardMemory footprint(const core::ModelFile& file, int64_t context, int reserve_mib) {
    model::CardMemory m;
    m.role = "main";
    m.weights = file.range("gguf").bytes + kPacked;
    m.experts = m.experts_full = (kLayers-1)*kExperts;
    m.expert_bytes = file.range("experts").bytes;
    m.kv_per_token = kCachePerToken;
    m.kv = m.kv_full = kRunning + context*kCachePerToken;
    m.workspace = sizeof(Scratch) + context*kHeads*sizeof(float) + kExtra + prompt_bytes(0);
    m.reserve = size_t(std::max(reserve_mib,0)) << 20;
    return m;
}

struct Resources {
    Network net{};
    DeviceBuffer dense, experts, running, packed, kv, scratch, attention, history, bias, mask;
    int context = 0, device = 0;
    uint64_t expert_bytes = 0;
    cudaStream_t stream = nullptr;
    Prompt* prompt = nullptr;
    core::CapturedGraph small, medium, large;
    void capture(core::CapturedGraph& g,int cap) {
        std::string err;
        if (!g.begin(stream,err)) throw std::runtime_error(err);
        try {
            forward(net,-1,cap,true,stream);
        } catch (...) {
            g.end(stream,err);
            throw;
        }
        if (!g.end(stream,err)) throw std::runtime_error(err);
    }
    void run(int token,int pos,bool head) {
        if (!head || pos>=8192) return forward(net,token,pos,head,stream);
        const Step step{token,pos};
        check(cudaMemcpyAsync(&net.tmp->step,&step,sizeof(step),cudaMemcpyHostToDevice,stream));
        std::string err;
        const auto& g = pos<512 ? small : pos<2560 ? medium : large;
        if (!g.launch(stream,err)) throw std::runtime_error(err);
    }
    ~Resources() { destroy_prompt(prompt); if (stream) cudaStreamDestroy(stream); }

    void bind(const core::ModelFile& file, model::ModelDesc& desc) {
        const auto weights = file.range("gguf");
        Weights w{field(file.meta(),"tensors"),dense.ptr,weights.bytes,{}};
        net.embedding = w.get("token_embd.weight",{kWidth,kVocab},12);
        net.classifier = w.get("output.weight",{kWidth,kVocab},14);
        net.final_norm = w.floats("output_norm.weight",{kWidth});
        net.attention = reinterpret_cast<float*>(attention.ptr);
        net.tmp = reinterpret_cast<Scratch*>(scratch.ptr);
        std::vector<uint8_t> bytes;
        std::string err;
        if (!file.read("experts.layout",bytes,err)) throw std::runtime_error(err);
        std::istringstream layout(std::string(bytes.begin(),bytes.end()));
        std::string header;
        std::getline(layout,header);
        if (header.find("# experts v5:") != 0) throw std::runtime_error("requires v5 expert layout");
        expert_bytes = file.range("experts").bytes;
        uint64_t cursor = 0;
        float* state = reinterpret_cast<float*>(running.ptr);
        float* params = reinterpret_cast<float*>(packed.ptr);
        auto* cells = reinterpret_cast<uint16_t*>(kv.ptr);
        desc.expert_gate_up_type.resize(kLayers);
        desc.expert_down_type.resize(kLayers);
        for (int i = 0; i < kLayers; ++i) {
            auto& l = net.layers[i];
            w.prefix = "blk." + std::to_string(i) + ".";
            l.attn_norm = w.floats("attn_norm.weight",{kWidth});
            l.ffn_norm = w.floats("ffn_norm.weight",{kWidth});
            l.output = w.get("attn_output.weight",{kInner,kWidth});
            if (i % 4 == 3) {
                l.qa = w.get("attn_q_a.weight",{kWidth,256});
                l.qb = w.get("attn_q_b.weight",{256,3072});
                l.kva = w.get("attn_kv_a_mqa.weight",{kWidth,kKv});
                l.kb = w.get("attn_k_b.weight",{128,512,kHeads},6);
                l.vb = w.get("attn_v_b.weight",{512,128,kHeads});
                l.qa_norm = w.floats("attn_q_a_norm.weight",{256});
                l.kva_norm = w.floats("attn_kv_a_norm.weight",{512});
                l.head_gate = w.get("attn_gate.weight",{kWidth,kHeads});
                l.cache = cells;
                cells += size_t(context) * kKv;
            } else {
                l.q = w.get("attn_q.weight",{kWidth,kInner});
                l.k = w.get("attn_k.weight",{kWidth,kInner});
                l.v = w.get("attn_v.weight",{kWidth,kInner});
                l.decay = w.get("ssm_f_a.weight",{kWidth,kInner});
                l.z = w.get("ssm_g_a.weight",{kWidth,kInner});
                l.beta = w.get("ssm_beta.weight",{kWidth,kHeads});
                l.a = w.floats("ssm_a",{1,kHeads});
                l.dt = w.floats("ssm_dt.bias",{kInner});
                l.o_norm = w.floats("ssm_norm.weight",{128});
                for (int j = 0; j < 3; ++j)
                    l.taps[j] = w.floats(std::string("ssm_conv1d_") + "qkv"[j] + ".weight",{4,1,kInner});
                l.state = state;
                l.history = state + kState;
                state += kState + kConv;
                l.conv = params;
                l.negative_a = params + kConv;
                params += kConv + kHeads;
            }
            const int h = i ? kHidden : 4608;
            const std::string suffix = i ? "_shexp.weight" : ".weight";
            l.gate = w.get("ffn_gate" + suffix,{kWidth,h});
            l.up = w.get("ffn_up" + suffix,{kWidth,h});
            l.down = w.get("ffn_down" + suffix,{h,kWidth});
            if (!i) continue;
            l.router = w.get("ffn_gate_inp.weight",{kWidth,kExperts},0);
            l.bias = w.floats("exp_probs_b.bias",{kExperts});
            int layer, gu, down, blob;
            uint64_t off;
            if (!(layout >> layer >> gu >> down >> off >> blob) || layer != i || gu != 12 ||
                (down != 12 && down != 14) || off != cursor ||
                blob != 2*kGateBytes + kWidth*2*(down == 12 ? 144 : 210) ||
                cursor > expert_bytes || uint64_t(blob)*kExperts > expert_bytes-cursor)
                throw std::runtime_error("invalid expert layout at layer " + std::to_string(i));
            l.experts = experts.ptr + off;
            l.blob = blob;
            l.down_type = down;
            desc.expert_gate_up_type[i] = gu;
            desc.expert_down_type[i] = down;
            cursor += uint64_t(blob) * kExperts;
        }
        if (cursor != expert_bytes || (layout >> header)) throw std::runtime_error("unexpected expert data");
    }
};

class Session final : public model::ModelSession {
    Resources& r;
    int64_t next = 0;
    uint64_t counter = 0;
    bool biased = false, ready = false;
    int history_len = 0;
    kernels::SamplerParams sampling{};
    static constexpr size_t logits_size = sizeof(float)*kVocab;
    static constexpr size_t mask_size = sizeof(uint32_t)*((kVocab+31)/32);

    void begin(const int32_t* tokens, int n, int64_t pos) {
        check(cudaSetDevice(r.device));
        if (!tokens || n <= 0 || pos < 0 || pos > r.context - n)
            throw std::runtime_error("invalid token window or context limit reached");
        if (pos && pos != next) throw std::runtime_error("recurrent state requires a contiguous sequence");
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= kVocab) throw std::runtime_error("invalid token ID");
        if (!pos) {
            check(cudaMemsetAsync(r.running.ptr,0,kRunning,r.stream));
            next = 0;
            counter = 0;
        }
        ready = false;
    }

    void draw(int32_t& token, const uint32_t* mask = nullptr, const float* bias = nullptr) {
        auto sp = sampling;
        sp.counter = counter++;
        auto* t = r.net.tmp;
        if (mask) {
            check(cudaMemcpyAsync(r.mask.ptr,mask,mask_size,cudaMemcpyHostToDevice,r.stream));
            sp.allow_mask = reinterpret_cast<uint32_t*>(r.mask.ptr);
        }
        if (bias) check(cudaMemcpyAsync(r.bias.ptr+logits_size,bias,logits_size,cudaMemcpyHostToDevice,r.stream));
        if (bias || biased) sp.logit_bias = reinterpret_cast<float*>(r.bias.ptr + (bias ? logits_size : 0));
        kernels::sample_tokens(t->logits,1,kVocab,reinterpret_cast<int*>(r.history.ptr),history_len,sp,&t->pick,r.stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(&token,&t->pick,sizeof(token),cudaMemcpyDeviceToHost,r.stream));
        check(cudaStreamSynchronize(r.stream));
    }

public:
    explicit Session(Resources& resources) : r(resources) {}
    bool shares_prompt_prefixes() const override { return false; }
    std::vector<CardExperts> experts_by_card() const override {
        return {{r.device,(kLayers-1)*kExperts,r.expert_bytes}};
    }
    std::vector<CardKv> kv_by_card() const override {
        return {{r.device,kRunning + r.context*kCachePerToken}};
    }
    bool can_resume(int64_t pos,int64_t) const override { return pos == 0 || pos == next; }

    Result prefill_chunk(const model::PrefillRequest& p) override try {
        begin(p.tokens,p.n_tokens,p.pos);
        for (int i = 0; i < p.n_tokens;) {
            const int n = std::min(kChunk,p.n_tokens-i);
            if (n >= 8) process_prompt(r.prompt,r.net,p.tokens+i,n,int(next));
            else for (int j = 0; j < n; ++j) forward(r.net,p.tokens[i+j],int(next)+j,false,r.stream);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(r.stream));
            next += n;
            i += n;
            if (p.progress) p.progress(i);
            if (p.stop && p.stop()) break;
        }
        return {};
    } catch (const std::exception& e) { next = -1; return error(e.what()); }

    Result decode_window(const model::DecodeRequest& p) override try {
        begin(p.tokens,p.n_tokens,p.pos);
        sampling = p.sampling ? *p.sampling : kernels::SamplerParams{};
        if (!p.sampling) sampling.greedy = true;
        history_len = p.history ? p.history_len : 0;
        if (history_len < 0 || history_len > kContext) throw std::runtime_error("penalty history too long");
        for (int i = 0; i < p.n_tokens; ++i) {
            const bool last = i+1 == p.n_tokens;
            r.run(p.tokens[i],int(next++),last || p.row_tokens);
            if (!last && !p.row_tokens) continue;
            if (history_len)
                check(cudaMemcpyAsync(r.history.ptr,p.history+size_t(i)*history_len,history_len*sizeof(int32_t),
                                      cudaMemcpyHostToDevice,r.stream));
            if (last && p.logits)
                check(cudaMemcpyAsync(p.logits,r.net.tmp->logits,logits_size,cudaMemcpyDeviceToHost,r.stream));
            if (p.row_tokens || (last && p.next_token)) {
                int32_t token;
                draw(token);
                if (p.row_tokens) p.row_tokens[i] = token;
                if (last && p.next_token) *p.next_token = token;
            }
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(r.stream));
        ready = true;
        return {};
    } catch (const std::exception& e) { next = -1; return error(e.what()); }

    Result copy_logits(int row, float* out) override try {
        if (!ready || row != 0 || !out) return error("no logits for that row");
        check(cudaMemcpy(out,r.net.tmp->logits,logits_size,cudaMemcpyDeviceToHost));
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result set_logit_bias(const float* bias) override try {
        if (bias) check(cudaMemcpy(r.bias.ptr,bias,logits_size,cudaMemcpyHostToDevice));
        biased = bias != nullptr;
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override try {
        if (!ready || row != 0) return error("no logits for that row");
        draw(token,mask,bias);
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override try {
        if (!ready || row || n != 1 || !picks || !out || top < 0 || top > kernels::kLogprobMaxTop)
            return error("invalid logprob request");
        auto* t = r.net.tmp;
        check(cudaMemcpyAsync(&t->pick,picks,sizeof(int32_t),cudaMemcpyHostToDevice,r.stream));
        static_assert(sizeof(t->expert) >= ((kVocab+2047)/2048)*(4+2*kernels::kLogprobMaxTop)*sizeof(float));
        kernels::row_logprobs(t->logits,1,kVocab,&t->pick,top,t->delta,t->expert,r.stream);
        check(cudaMemcpyAsync(out,t->delta,kernels::kLogprobStride*sizeof(float),cudaMemcpyDeviceToHost,r.stream));
        check(cudaStreamSynchronize(r.stream));
        return {};
    } catch (const std::exception& e) { return error(e.what()); }
};

class Loaded final : public model::LoadedModel {
    model::ModelDesc desc_ = description();
    Resources r;
public:
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return r.context; }

    Result plan(const model::LoadRequest& req, core::LoadPlan& reads, Sessions&) override try {
        if (req.paths.size() != 1 || req.sessions > 1 || req.gpus.cards.size() > 1 || req.vision ||
            !req.adapters.empty() || req.spec > 1 || req.draft)
            return error("requires one text pack, one GPU, one slot and no speculative decoding");
        if (req.max_context < 0 || req.max_context > kContext) return error("context exceeds 131072");
        core::ModelFile file;
        std::string err;
        if (!file.open(req.paths[0],err) || !file.load_meta(err)) return error(err);
        validate_pack(file.meta());
        const auto dense = file.range("gguf"), experts = file.range("experts");
        if (!dense.bytes || dense.bytes > (1ull<<30) || !experts.bytes || experts.bytes > (5ull<<30) ||
            !file.find("experts.layout") || file.find("experts.layout")->bytes > 65536)
            return error("invalid or missing model sections");
        r.context = req.max_context ? int(req.max_context) : 8192;
        check(cudaGetDevice(&r.device));
        check(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking));
        const size_t cells = size_t(r.context)*kMla*kKv*sizeof(uint16_t);
        const size_t scores = size_t(r.context)*kHeads*sizeof(float);
        const auto mem = footprint(file,r.context,req.vram_reserve_mib);
        const size_t need = mem.used();
        size_t free, total;
        check(cudaMemGetInfo(&free,&total));
        const size_t reserve = mem.reserve;
        if (need + reserve > free)
            return error("requires " + std::to_string((need+reserve+1048575)>>20) + " MiB including reserve, " +
                         std::to_string(free>>20) + " MiB free. Reduce --max-context or free GPU memory.");
        log::info("basalt bailingmoe3","Moon-Beam 1.5 Q4_K_M, %d tokens, %zu MiB on cuda%d",
                  r.context,need>>20,r.device);
        load_section(reads,dense,r.dense,r.device);
        load_section(reads,experts,r.experts,r.device);
        r.running.allocate(kRunning);
        r.packed.allocate(kPacked);
        r.scratch.allocate(sizeof(Scratch));
        r.attention.allocate(scores);
        r.kv.allocate(cells);
        r.history.allocate(kContext*sizeof(int32_t));
        r.bias.allocate(2*kVocab*sizeof(float));
        r.mask.allocate(((kVocab+31)/32)*sizeof(uint32_t));
        r.bind(file,desc_);
        return {};
    } catch (const std::exception& e) { return error(e.what()); }

    Result attach(const model::LoadRequest&, Sessions& sessions) override try {
        for (const auto& l : r.net.layers) if (!l.cache) prepare_kda(l,r.stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(r.stream));
        check(cudaMemsetAsync(r.kv.ptr,0,r.context*kCachePerToken,r.stream));
        r.prompt = create_prompt(r.net,r.stream);
        r.capture(r.small,std::min(r.context,512));
        if (r.context>512) r.capture(r.medium,std::min(r.context,2560));
        if (r.context>2560) r.capture(r.large,std::min(r.context,8192));
        sessions.push_back(std::make_unique<Session>(r));
        return {};
    } catch (const std::exception& e) { return error(e.what()); }
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override {
        for (auto [name,value] : geometry) {
            const auto* v = g.get(std::string(kArch)+"."+name);
            if (!v || !v->is_num() || v->num() != value)
                return std::string("Moon-Beam 1.5: missing or unsupported ") + name;
        }
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        if (!ask.file || ask.cards.size() != 1 || ask.context <= 0 || ask.context > kContext) {
            out.reason = "requires one Moon-Beam pack, one GPU and context in 1..131072";
            return;
        }
        const auto& card = ask.cards.front();
        auto m = footprint(*ask.file,ask.context,ask.req.vram_reserve_mib);
        m.device = card.device;
        m.free = card.free;
        m.total = card.total;
        out.context = ask.context;
        out.longest = kContext;
        out.kv = "fp16";
        out.experts_total = m.experts;
        out.experts_total_bytes = m.expert_bytes;
        out.host.available = ask.host_available;
        out.cards.push_back(m);
        if (m.used() + m.reserve > m.free)
            out.why = "insufficient GPU memory for all resident weights and the requested context";
    }
    int max_slots() const override { return 1; }
    int planned_spec(const program::CommonOptions&) const override { return 0; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens",kArch}; }
    program::GpuModes gpu_modes() const override { return {1,0,0,false}; }
    PreTokenizer pretokenizer() const override {
        return {"bailingmoe2",program::tokenizer::pretok_single_digit,false};
    }
    model::TokenNames token_names() const override {
        return {{"<|role_end|>","<|endoftext|>"},"<role>","","","ASSISTANT","SYSTEM"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = f.trigger = "<tool_call>";
        f.call_close = "</tool_call>";
        f.param_open = "<arg_key>";
        f.param_mid_text = f.param_mid_value = "</arg_key>\n<arg_value>";
        f.param_close = f.text_end = "</arg_value>";
        f.fn_close = "\n";
        return f;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::bailingmoe3
