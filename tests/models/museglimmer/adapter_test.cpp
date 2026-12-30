// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"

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
        program::CommonOptions o;   // no pack: no drafter, so --spec falls back to plain decode unless prompt lookup is on
        o.spec = 16, o.spec_given = true;
        check(!a->finish_flags(o).has_value() && o.spec == 16 && a->planned_spec(o) == 16,
              "--spec 16 without a drafter keeps a prompt-lookup window");
        program::CommonOptions p;   // --suffix-draft 0: no lookup, so --spec off
        p.spec = 16, p.spec_given = true, p.suffix_draft = 0;
        check(!a->finish_flags(p).has_value() && p.spec == 0 && a->planned_spec(p) == 0,
              "--spec 16 without a drafter and --suffix-draft 0 turns off");
        program::CommonOptions n;   // --ngram-draft 24 --spec 8: the n-gram lookup opens the window without --suffix-draft
        n.spec = 8, n.spec_given = true, n.suffix_draft = 0, n.ngram_draft = 24;
        check(!a->finish_flags(n).has_value() && n.spec == 8 && a->planned_spec(n) == 8,
              "--spec 8 with --ngram-draft 24 and no drafter keeps the lookup window without --suffix-draft");
        program::CommonOptions n0;   // --ngram-draft 0 and --suffix-draft 0: no lookup, so --spec off
        n0.spec = 8, n0.spec_given = true, n0.suffix_draft = 0, n0.ngram_draft = 0;
        check(!a->finish_flags(n0).has_value() && n0.spec == 0 && a->planned_spec(n0) == 0,
              "--spec 8 with --ngram-draft 0 and --suffix-draft 0 turns off");
        program::CommonOptions q;
        q.spec = 1, q.spec_given = true;
        check(!a->finish_flags(q).has_value() && q.spec == 1 && a->planned_spec(q) == 0,
              "--spec 1 stays plain decode");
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
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
