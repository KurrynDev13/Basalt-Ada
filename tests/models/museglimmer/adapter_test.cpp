// tests/models/museglimmer/adapter_test.cpp - what the Muse Glimmer adapter answers (CPU only): its architecture, its
// caches, its turn and tool tokens, its card modes and its --spec checks; with a pack (argument or
// BASALT_MUSEGLIMMER_PACK), the pack's metadata and geometry. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/vision/vision.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/memory.hpp"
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
            // --kv-resident: the streamed cells are page-locked host memory, so a plan whose streamed cache is past the
            // host's RAM is refused, and one within it holds (the dry run, model.cpp plan_memory)
            const auto plan = [&](int64_t kv_resident, uint64_t host, bool vision = false) {
                model::MemoryAsk ask;
                ask.req.paths = {pack};
                ask.req.max_context = 8192;
                ask.req.kv = "nvfp4";
                ask.req.kv_resident = kv_resident;
                ask.req.vision = vision;
                ask.file = &file;
                ask.cards.push_back({0, 0, 64ull << 30, 64ull << 30});
                ask.host_available = host;
                ask.kv = "nvfp4";
                ask.context = 8192;
                model::MemoryPlan p;
                a->plan_memory(ask, p);
                return p;
            };
            const model::MemoryPlan hosted = plan(1024, 1ull << 40);
            check(hosted.why.empty() && hosted.host.pinned > 0, "--kv-resident 1024 fits 1 TiB of host RAM");
            const model::MemoryPlan visioned = plan(1024, 1ull << 40, true);
            // a text-only pack has no tower to stage, so --vision changes nothing there; the tower's presence comes from
            // the pack's metadata (vision::read_geometry), not from the byte estimator this check verifies
            mg::Pack opened;
            std::string perr;
            check(mg::open_pack(pack, opened, perr), "the pack opens");
            mg::vision::Geometry vg;
            std::string verr;
            const core::Json* kv = opened.file.meta().get("gguf_kv");
            const bool has_tower = kv && mg::vision::read_geometry(*kv, opened.geo.n_embd, opened.geo.rms_eps, vg, verr);
            if (has_tower)
                check(visioned.host.pinned > hosted.host.pinned,
                      "--vision counts the encoder's page-locked weights in the dry run's host figure");
            else
                check(visioned.host.pinned == hosted.host.pinned,
                      "a pack without the vision tower stages no encoder weights, so --vision leaves the pinned figure");
            // the dry run's host budget follows the start's RAM policy (platform::ram_usable): the host keeps the full
            // --ram-reserve-mib while the leaf cgroup keeps at most 2 GiB of it
            {
                model::MemoryAsk cg;
                cg.host_available = 8ULL << 30;   // a reading capped by the leaf cgroup
                cg.host_pinnable = 32ULL << 30;   // the host's own page-locked room
                cg.host_pinnable_known = true;
                cg.host_cgroup_available = 8ULL << 30;
                check(mg::host_budget(cg, 6ULL << 30) == (6ULL << 30),
                      "32 GiB host under an 8 GiB leaf cgroup with a 6 GiB reserve leaves a 6 GiB host budget");
                model::MemoryAsk exhausted = cg;   // a detailed reading with 0 page-locked bytes left
                exhausted.host_pinnable = 0;
                check(mg::host_budget(exhausted, 2ULL << 30) == 0,
                      "a supplied zero pinnable reading is the exhausted budget, not available RAM");
                model::MemoryAsk legacy;
                legacy.host_available = 8ULL << 30;   // only the injected reading (the planner-test path)
                check(mg::host_budget(legacy, 6ULL << 30) == (2ULL << 30),
                      "an ask carrying only host_available keeps the reading less the full reserve");
                cg.host_cgroup_available = ~uint64_t{0};
                check(mg::host_budget(cg, 6ULL << 30) == (26ULL << 30),
                      "no cgroup limit: the host room less the full reserve");
            }
            // the dry run's host-RAM refusal follows the same policy: 32 GiB host under an 8 GiB leaf cgroup with a 6 GiB
            // reserve allows 6 GiB of page-locked host memory, not the 2 GiB a flat reading less the reserve gives
            {
                const uint64_t saved = platform::ram_reserve();
                platform::set_ram_reserve(6ULL << 30);
                model::MemoryAsk ask;
                ask.req.paths = {pack};
                ask.req.max_context = 131072;
                ask.req.kv = "int8";
                ask.req.kv_resident = 1024;
                ask.req.sessions = 3;   // 3 x ~877 MiB of streamed cells: fits 6 GiB, not 2 GiB
                ask.file = &file;
                ask.cards.push_back({0, 0, 64ULL << 30, 64ULL << 30});
                ask.kv = "int8";
                ask.context = 131072;
                ask.host_available = 8ULL << 30;    // the reading the leaf cgroup caps
                ask.host_pinnable = 32ULL << 30;    // the host's own page-locked room
                ask.host_pinnable_known = true;
                ask.host_cgroup_available = 8ULL << 30;
                ask.host_known = true;
                model::MemoryPlan cg_plan;
                a->plan_memory(ask, cg_plan);
                check(cg_plan.reason.empty() && cg_plan.why.empty() && !cg_plan.cards.empty() &&
                          cg_plan.host.pinned > (2ULL << 30),
                      "the dry run keeps the cgroup leaf's 2 GiB reserve cap (fits 6 GiB past a 6 GiB reserve)");
                platform::set_ram_reserve(saved);
            }
            const model::MemoryPlan short_ = plan(1024, hosted.host.pinned / 2);
            check(!short_.why.empty() && short_.why.find("page-locked host memory") != std::string::npos,
                  "--kv-resident 1024 past the host's RAM is refused, not reported as fitting");
            // the dry run's budget is the reading less --ram-reserve-mib, and a known zero reading is exhaustion, not an
            // unknown one
            const uint64_t reserve = platform::ram_reserve();
            const model::MemoryPlan reserved = plan(1024, hosted.host.pinned + reserve / 2);
            check(!reserved.why.empty() && reserved.why.find("page-locked host memory") != std::string::npos,
                  "raw RAM that fits only before --ram-reserve-mib is refused by the dry run");
            const model::MemoryPlan zero_unknown = plan(1024, 0);
            check(zero_unknown.why.empty(), "an unread host RAM (0, unknown) is not reported as exhaustion");
            {
                model::MemoryAsk ask;
                ask.req.paths = {pack};
                ask.req.max_context = 8192;
                ask.req.kv = "nvfp4";
                ask.req.kv_resident = 1024;
                ask.file = &file;
                ask.cards.push_back({0, 0, 64ull << 30, 64ull << 30});
                ask.host_available = 0;
                ask.host_known = true;
                ask.kv = "nvfp4";
                ask.context = 8192;
                model::MemoryPlan p;
                a->plan_memory(ask, p);
                check(!p.why.empty() && p.why.find("page-locked host memory") != std::string::npos,
                      "a known zero host reading refuses nonzero streamed KV");
            }
            // --kv zha keeps the global layers' caches itself: a resident count that would stream cells is refused by
            // the dry run as the start refuses it, while 0 and the whole context pass
            const auto zha = [&](int64_t kv_resident) {
                model::MemoryAsk ask;
                ask.req.paths = {pack};
                ask.req.max_context = 8192;
                ask.req.kv = "zha";
                ask.req.kv_resident = kv_resident;
                ask.file = &file;
                ask.cards.push_back({0, 0, 64ull << 30, 64ull << 30});
                ask.host_available = 1ull << 40;
                ask.kv = "zha";
                ask.context = 8192;
                model::MemoryPlan p;
                a->plan_memory(ask, p);
                return p;
            };
            const model::MemoryPlan zha_streamed = zha(1024);
            check(zha_streamed.why.find("--kv zha cannot be streamed") != std::string::npos,
                  "--kv zha with --kv-resident 1024 below the context is refused by the dry run");
            for (const int64_t resident : {int64_t{0}, int64_t{8192}}) {
                const model::MemoryPlan ok = zha(resident);
                const std::string label = "--kv zha with --kv-resident " + std::to_string(resident) + " is planned (" + ok.why + ")";
                check(ok.reason.empty() && ok.why.empty() && !ok.cards.empty(), label.c_str());
                check(ok.why.find("--kv zha cannot be streamed") == std::string::npos,
                      "--kv zha with no streamed cells is not refused as streamed");
            }
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
