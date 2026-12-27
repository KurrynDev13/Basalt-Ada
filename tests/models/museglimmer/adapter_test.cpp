// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/program/grammar/reply_form.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    check(a != nullptr, "make_adapter() returns an adapter");
    if (!a) return 1;
    check(std::strcmp(a->arch(), mg::kArch) == 0, "the adapter answers for museglimmer");
    check(std::strcmp(a->pretokenizer().name, "museglimmer") == 0 && a->pretokenizer().ignore_merges,
          "its own split, ignoring merges as the release's tokenizer.json sets it");
    const program::GpuModes m = a->gpu_modes();
    check(m.peer == 0 && m.split == 8 && m.tensor == 0 && m.split_main_first, "a split over up to 8 cards, the main card first");
    const model::KvFormats kf = a->kv_formats();
    check(kf.size() == 4 && std::strcmp(kf[0].name, "fp16") == 0 && std::strcmp(kf[1].name, "fp8") == 0 &&
              std::strcmp(kf[2].name, "int8") == 0 && std::strcmp(kf[3].name, "nvfp4") == 0,
          "fp16 by default, fp8, int8 or nvfp4 on --kv");
    const model::TokenNames n = a->token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|eot|>" && n.eos[1] == "<|end_of_text|>", "a reply ends on <|eot|>, not <|eom|>");
    check(n.turn == "<|start|>" && n.reply_role == "assistant" && n.system_role == "system", "the Atem turn and roles");
    check(n.image_pad == "<|patch|>" && n.video_pad == "<|video|>", "the media placeholders");
    const program::grammar::ToolForm tf = a->tool_form();
    check(tf.trigger == "<atem:function_calls>" && tf.text_end == "</atem:parameter>",
          "the Atem call form names its trigger and raw-value close");
    check(tf.call_head == " to=" && tf.call_join == "<|eom|><|start|>assistant to=" && tf.call_join_end == "<|message|>",
          "a later call is a message of its own, after <|eom|>");
    check(a->reply_form().answer_header == " to=user<|message|>", "a JSON answer is held from the answer's message on");
    check(a->max_slots() > 1, "slots");
    {
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 0, "--spec 16 without a drafter turns off");
        o.kv = "nvfp4";
        check(!a->finish_flags(o).has_value() && o.kv == "nvfp4", "--kv nvfp4 is taken");
        o.kv = "k8v5";
        check(a->finish_flags(o).has_value(), "an unknown --kv is refused");
        o.kv = "int8", o.spec = 99;
        check(a->finish_flags(o).has_value(), "--spec past the widest window is refused");
    }
    {   // the layer slabs and token_embd's place on a tight card (model.hpp), over a made-up tensor table
        mg::Pack p;
        p.geo.n_layers = 2;
        const auto add = [&](const std::string& name, int type, uint64_t bytes) {
            mg::TensorRef t;
            t.name = name, t.type = type, t.bytes = bytes;
            p.tensors[name] = t;
        };
        constexpr uint64_t MiB = 1ull << 20, embd = 721 * MiB + 100;
        add("token_embd.weight", 45, embd);
        for (int l = 0; l < 2; ++l)   // layer 0 STQ_PAIR1, layer 1 NVFP4
            for (const char* proj : {"attn_qgkv", "attn_output", "ffn_gate", "ffn_up", "ffn_down"})
                add("blk." + std::to_string(l) + "." + proj + ".weight", l == 0 ? 195 : 45, 5 * MiB + 10);
        add("blk.0.attn_norm.weight", 30, 13312);
        const std::vector<uint64_t> s = mg::layer_slabs(p);
        check(s.size() == 2 && s[0] == 5 * mg::slab_step(5 * MiB + 10) && s[1] == s[0], "a slab holds a layer's five STQ or NVFP4 matrices, no norm");
        check(core::cuda_malloc_bytes(s[0]) < 5 * core::cuda_malloc_bytes(5 * MiB + 10), "a slab takes less than five allocations");
        add("blk.0.attn_extra.weight", 45, 5 * MiB);
        check(mg::layer_slabs(p) == s, "a matrix the loader does not read takes no room in a slab");
        p.tensors.erase("blk.0.attn_extra.weight");
        const uint64_t all = 12000 * MiB, need = 2000 * MiB, margin = 128 * MiB;
        uint64_t w = all;
        check(mg::place_embedding(p, all + need + margin, need, UINT64_MAX, w) == 0 && w == all, "a card with room keeps token_embd");
        check(mg::place_embedding(p, all + need + margin - 1, need, embd, w) == embd && w == all - core::cuda_malloc_bytes(embd),
              "a tight card maps token_embd when the RAM just holds it");
        w = all;
        check(mg::place_embedding(p, all, need, embd - 1, w) == 0 && w == all, "too little page-locked RAM keeps it on the card");
        check(mg::place_embedding(p, all, need, UINT64_MAX, w) == embd, "a tight card maps it when the OS gives no RAM reading");
        w = all;
        check(mg::place_embedding(p, 0, need, UINT64_MAX, w) == 0 && w == all, "an unknown card keeps it on the card");
        p.geo.native = true;
        check(mg::layer_slabs(p).empty() && mg::place_embedding(p, all, need, UINT64_MAX, w) == 0, "a GGUF pack has its own placement");
        p.geo.native = false, p.mx8 = true;
        check(mg::layer_slabs(p).empty() && mg::place_embedding(p, all, need, UINT64_MAX, w) == 0, "an 8-bit pack is unchanged");
    }
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        core::ModelFile file;
        std::string err;
        if (!file.open(pack, err) || !file.load_meta(err) || !file.register_gguf_view(err)) {
            std::printf("FAIL: %s: %s\n", pack.c_str(), err.c_str());
            ++g_failures;
        } else {
            const GgufFile gg(pack);
            check(mg::validate_meta(gg).empty(), "the pack's metadata validates");
            const model::ModelDesc d = mg::describe_meta(gg);
            check(d.arch == "museglimmer" && d.n_layers == 52 && d.n_embd == 6656 && d.n_vocab == 202048,
                  "the pack's geometry: 52 layers, 6656 wide, 202048 tokens");
            const int block = gg.get("museglimmer.dflash.block_size") ? 16 : 0;
            program::CommonOptions o;
            o.model = pack;
            check(!a->finish_flags(o).has_value() && o.spec == block && a->planned_spec(o) == block,
                  "a pack with the drafter runs windows of its block (16) by default, one without plain decode");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
