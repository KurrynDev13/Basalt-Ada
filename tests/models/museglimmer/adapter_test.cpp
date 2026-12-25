// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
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
    // The interleaved FFN placement policy: whole FFNs, uniformly spaced, tap layers avoided, a first streamed layer at
    // least 8, and at least 12 layers apart while M <= 4; the smallest M that covers the shortfall, and only while the
    // spread keeps the minimum gap.
    {
        for (int m = 1; m <= 4; ++m) {
            const std::vector<int> sel = mg::ffn_spread_layers(52, m);
            check((int) sel.size() == m, ("ffn_spread_layers places " + std::to_string(m) + " layers").c_str());
            if (sel.empty()) continue;
            check(sel.front() >= 8, ("the first streamed layer is at least layer 8 (M=" + std::to_string(m) + ")").c_str());
            bool tap = false;
            for (int l : sel)
                for (int j = 0; j < mg::kTaps; ++j) tap = tap || l == mg::kTapLayers[j];
            check(!tap, ("no streamed layer is a DFlash tap layer (M=" + std::to_string(m) + ")").c_str());
            bool spaced = true;
            for (size_t i = 1; i < sel.size(); ++i) spaced = spaced && sel[i] - sel[i - 1] >= 12;
            check(spaced, ("streamed layers are at least 12 apart while M <= 4 (M=" + std::to_string(m) + ")").c_str());
        }
        {
            const std::vector<int> sel = mg::ffn_spread_layers(52, 5);
            check(sel.size() == 5 && sel.front() >= 8, "M = 5 relaxes the spacing but keeps the first layer >= 8");
            bool tap = false;
            for (int l : sel)
                for (int j = 0; j < mg::kTaps; ++j) tap = tap || l == mg::kTapLayers[j];
            check(!tap, "M = 5 still avoids the DFlash tap layers");
        }
        // A synthetic pack with a known FFN size: the policy picks the smallest M whose whole FFNs cover the shortfall.
        mg::Pack pack;
        mg::Geometry& g = pack.geo;
        g.native = true;
        g.n_layers = 52;
        const uint64_t one_ffn = 40 * (1ull << 20) * 3;   // 120 MiB a layer
        for (int l = 0; l < 52; ++l)
            for (const char* suffix : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
                mg::TensorRef t;
                t.name = "blk." + std::to_string(l) + suffix;
                t.shape = {256, 256};
                t.bytes = one_ffn / 3;
                pack.tensors.emplace(t.name, std::move(t));
            }
        const uint64_t stage = mg::ffn_staging_bytes(pack);
        check(stage >= one_ffn, "ffn_staging_bytes holds one whole FFN and rounds up");
        {
            const auto p1 = mg::plan_ffn_stream(pack, 1, 1ull << 30);
            check(p1.m == 1 && p1.layers == mg::ffn_spread_layers(52, 1), "a small shortfall streams the smallest M (1)");
            const auto p3 = mg::plan_ffn_stream(pack, one_ffn * 3, 1ull << 30);
            check(p3.m >= 3, "a shortfall of three whole FFNs streams at least M=3");
            bool whole = true;
            for (int l : p3.layers)
                whole = whole && pack.find("blk." + std::to_string(l) + ".ffn_gate.weight") &&
                        pack.find("blk." + std::to_string(l) + ".ffn_up.weight") &&
                        pack.find("blk." + std::to_string(l) + ".ffn_down.weight");
            check(whole, "every streamed layer is a whole FFN (gate, up, down)");
            const auto none = mg::plan_ffn_stream(pack, 0, 1ull << 30);
            check(none.m == 0 && none.layers.empty(), "no shortfall: the policy is a no-op");
        }
        // The gate: the policy fires only when the projection spill, not the vision workspace, pays for the staging.
        check(!mg::ffn_stream_worth(stage, stage, 0) && !mg::ffn_stream_worth(0, stage, 0),
              "a spill at or under the staging buffer does not fire the policy");
        check(mg::ffn_stream_worth(stage + 1, stage, 0), "a projection spill past the staging buffer fires the policy");
        check(!mg::ffn_stream_worth(33 * (1ull << 20) + (676 * (1ull << 20)), stage, 676 * (1ull << 20)),
              "a spill the vision workspace alone grew does not fire the policy");
        check(mg::ffn_stream_worth(501 * (1ull << 20) + (676 * (1ull << 20)), stage, 676 * (1ull << 20)),
              "a projection spill past the staging still fires with vision on");
        check(mg::ffn_stream_worth(3 * stage, stage, 0) && !mg::ffn_stream_worth(100 * (1ull << 20), 0, 0),
              "a spill three times the staging fires it, and no staging buffer never fires");
        // The min-gap gate: a candidate M whose spread drops the gap below 4 layers is rejected. At 52 layers the span admits
        // up to M = 11 (gap 4); M = 12 would need gap 3, so a shortfall only M >= 12 can cover gets an empty plan.
        {
            const auto p5 = mg::plan_ffn_stream(pack, one_ffn * 5, 1ull << 30);
            check(p5.m == 5, "a shortfall only M = 5 covers is streamed");
            bool gap_ok = p5.layers.size() == 5;
            for (size_t i = 1; i < p5.layers.size(); ++i) gap_ok = gap_ok && p5.layers[i] - p5.layers[i - 1] >= 4;
            check(gap_ok, "the streamed layers are at least 4 apart");
            const auto p11 = mg::plan_ffn_stream(pack, one_ffn * 11, 4ull << 30);
            check(p11.m == 11, "a shortfall of eleven whole FFNs is still streamed (gap 4)");
            bool g4 = p11.layers.size() == 11;
            for (size_t i = 1; i < p11.layers.size(); ++i) g4 = g4 && p11.layers[i] - p11.layers[i - 1] >= 4;
            check(g4, "M = 11 keeps the gap at the gate's minimum (4)");
            const auto p12 = mg::plan_ffn_stream(pack, one_ffn * 12, 4ull << 30);
            check(p12.m == 0 && p12.layers.empty() && p12.bytes == 0,
                  "a shortfall needing M = 12 (gap 3) returns an empty plan (the min-gap gate)");
            const auto p20 = mg::plan_ffn_stream(pack, one_ffn * 20, 4ull << 30);
            check(p20.m == 0 && p20.layers.empty(), "a bigger shortfall is refused too, not squeezed into a small gap");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
