// tests/models/museglimmer/forward_test.cpp - the text model end to end on a pack: the greedy tokens of a short prompt
// as Meta's weights in float pick them, and the same logits bits when the window is run again or the prompt is read in
// two calls cut inside a chunk. Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77
// without either. Cases follow PierpaoloPernici's community port.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    // Counting the shared workspace queries the device's window GEMM occupancy.
    {
        mg::Pack synthetic;
        mg::Geometry& g = synthetic.geo;
        g.n_layers = 52, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968;
        g.n_head = 32, g.n_kv = 2, g.hd = 256, g.window = 2048;
        g.draft.layers = 5, g.draft.block = 16, g.draft.n_head = 32, g.draft.n_kv = 2, g.draft.hd = 256;
        g.draft.n_ff = 19968, g.draft.window = 2048, g.draft.conv_group = 64, g.draft.rank = 64, g.draft.top_k = 16;
        model::LoadRequest one;
        one.sessions = 1, one.spec = mg::kRows, one.draft = true;
        const int wide = mg::verify_rows(synthetic, one, false);
        check(wide == mg::kBatchRows && mg::verify_rows(synthetic, one, true) == mg::kRows, "only a single card expands lookup");
        check(mg::pool_fixed_bytes(g, true, wide) - mg::pool_fixed_bytes(g, true) ==
                  (uint64_t) (wide - mg::kRows) * g.n_vocab * sizeof(float), "extra lookup logits fit beside the same draft rings");
        one.sessions = 2;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "batch slots keep the block width");
        one.sessions = 1, one.spec = 8;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "a shorter draft keeps the block width");
        one.spec = mg::kRows, synthetic.has_stq = true;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "STQ keeps the block width");
        synthetic.has_stq = false, synthetic.mx8 = true;
        check(mg::verify_rows(synthetic, one, false) == mg::kRows, "an 8-bit pack keeps the block width");
        synthetic.mx8 = false;
        const uint64_t pp_off = mg::PromptPath::bytes(g, false);
        const uint64_t pp_on = mg::PromptPath::bytes(g, true);
        const uint64_t att_off = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false);
        const uint64_t att_on = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true, wide);
        const uint64_t att_short = mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true);
        std::printf("attach MiB, plain %.2f, short %.2f, full %.2f\n", att_off / 1048576., att_short / 1048576., att_on / 1048576.);
        check(att_on > att_short && att_short - att_off > pp_on - pp_off && att_short > att_off,
              "the drafter has scratch beyond its prompt buffers and wide lookup reserves more rows");
        const uint64_t lat_off = mg::later_card_bytes(g, 1, false);
        const uint64_t lat_on = mg::later_card_bytes(g, 1, true);
        check(pp_off < pp_on && (pp_on - pp_off) > (190ull << 20),
              "PromptPath::bytes skips drafter and cuBLAS buffers when drafting is off");
        check(att_off < att_on && (att_on - att_off) > (240ull << 20),
              "attach_bytes skips drafter scratch and session buffers when drafting is off");
        check(lat_off < lat_on, "later_card_bytes skips drafter prompt buffers when drafting is off");
        g.draft.layers = 0;
        check(mg::PromptPath::bytes(g, false) == mg::PromptPath::bytes(g, true) &&
                  mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, false) ==
                      mg::attach_bytes(synthetic, 16384, mg::KvType::N4, 1, true),
              "packs without a drafter match regardless of the drafter flag");
    }
    const std::unique_ptr<model::ModelAdapter> a = mg::make_adapter();
    bool own_rounding = false;   // an STQ or 8-bit pack: its own rounding, not the frozen tokens' NVFP4
    mg::Pack stream_pack;        // the pack's geometry and tensor table, for the stream fixture's dry run
    bool have_pack = false;
    {
        std::string perr;
        have_pack = mg::open_pack(pack, stream_pack, perr);
        if (have_pack) own_rounding = stream_pack.has_stq || stream_pack.mx8;
    }
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 1024;
    req.sessions = 1;
    if (argc > 2) {
        req.vision = true;
        req.max_context = 65536;
        req.kv_floor = core::kKvFloorFull;
        req.kv = argc > 3 ? argv[3] : "int8";
        req.vram_reserve_given = true;
        req.vram_reserve_mib = 256;
    }
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    // "The capital of France is": the float reference picks " Paris", then ".", " The", " capital"
    const int32_t prompt[5] = {954, 7963, 323, 11698, 373};
    const auto window = [&](const int32_t* tokens, int n, int64_t pos, int32_t& next, std::vector<float>* logits) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = n, r.pos = pos, r.next_token = &next;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    int32_t next = -1;
    std::vector<float> first, again;
    window(prompt, 5, 0, next, &first);
    check(next == 13796, "the prompt's last row picks 13796 (Paris)");
    bool finite = !first.empty();
    for (float v : first)
        if (!std::isfinite(v)) { finite = false; break; }
    check(finite, "every logit is finite");
    const int32_t want[3] = {26, 589, 7963};
    int32_t tok = next;
    for (int i = 0; i < 3; ++i) {
        int32_t n2 = -1;
        window(&tok, 1, 5 + i, n2, nullptr);
        if (!own_rounding) check(n2 == want[i], "token " + std::to_string(i + 2) + " is " + std::to_string(want[i]));
        else check(n2 >= 0 && n2 < nv, "STQ or 8-bit token " + std::to_string(i + 2) + " is valid (" + std::to_string(n2) + ")");
        tok = n2;
    }
    int32_t n3 = -1;
    window(prompt, 5, 0, n3, &again);
    check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
          "the window again from position 0: the same logits bits");
    if (req.vision) {
        const auto& loaded = static_cast<const mg::MuseGlimmerModel&>(*started.model);
        std::printf("vision workspace: %s\n", loaded.shared_region() ? "shared with GGUF weights" : "ordinary dynamic allocation");
        std::ifstream image(argv[2], std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(image)), std::istreambuf_iterator<char>());
        if (data.empty()) return 1;
        std::vector<float> rows;
        int n = 0;
        model::ImageGrid grid{};
        const auto result = s.encode_image(data.data(), data.size(), rows, n, grid);
        s.images_done();
        check(result.ok() && n > 0, result.ok() ? "encode a picture" : result.message);
        window(prompt, 5, 0, n3, &again);
        check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
              "replay the captured window after vision with bit-identical logits");
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total) == cudaSuccess && free >= (size_t(req.vram_reserve_mib) << 20),
              "VRAM reserve survives full KV allocation, graph capture and vision");
    }
    // a prompt read in one call, or cut inside a chunk with a call for the rest (the server's turn checkpoint): the
    // same logits bits for the window after it
    std::vector<int32_t> text(40);
    for (size_t i = 0; i < text.size(); ++i) text[i] = prompt[i % 5];
    const auto read = [&](int64_t pos, int n) {
        model::PrefillRequest r;
        r.tokens = text.data() + pos, r.n_tokens = n, r.pos = pos;
        if (const model::Result e = s.prefill_chunk(r); !e.ok()) {
            std::fprintf(stderr, "prefill: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    const auto save_state = [&](int64_t pos) {
        core::RunningState rs;
        if (const model::Result e = s.running_state(pos, true, rs); !e.ok()) {
            std::fprintf(stderr, "running_state: %s\n", e.message.c_str());
            std::exit(1);
        }
        std::vector<uint8_t> bytes(rs.bytes());
        std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!core::running_copy_out(rs, bytes.data(), e)) {
            std::fprintf(stderr, "copy out: %s\n", e.c_str());
            std::exit(1);
        }
        return bytes;
    };
    std::vector<float> whole, cut;
    read(0, 39);
    const std::vector<uint8_t> at_whole = save_state(38);
    window(text.data() + 39, 1, 39, n3, &whole);
    read(0, 38);
    const std::vector<uint8_t> at_cut = save_state(38);
    check(at_whole == at_cut,
          "a checkpoint saved one row behind a one-call read has the bytes of the one at the cut");
    read(38, 1);
    check(save_state(38) == at_cut,
          "a checkpoint saved one row behind the read end has the bytes of the one at the cut");
    window(text.data() + 39, 1, 39, n3, &cut);
    check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
          "a prompt cut one row before its end: the same logits bits as in one call");
    if (req.kv == "zha") {
        text.resize(1281);
        for (size_t i = 0; i < text.size(); ++i) text[i] = 1000 + int32_t((i * 7919) % 30000);
        read(0, 1280);
        std::vector<core::ConversationKv> saved;
        core::RunningState state;
        std::string why;
        check(s.running_state(1280, true, state).ok(), "snapshot ZHA rings");
        std::vector<uint8_t> bytes(state.bytes());
        check(core::running_copy_out(state, bytes.data(), why), "copy ZHA rings");
        check(s.save_cells(saved, 1280).ok(), "save ZHA leaves");
        window(text.data() + 1280, 1, 1280, n3, &whole);
        std::swap(text[0], text[5]);
        read(0, 97);
        std::swap(text[0], text[5]);
        check(s.restore_cells(saved, 1280).ok(), "restore ZHA leaves");
        core::RunningState restored;
        check(s.running_state(1280, false, restored).ok() && restored.bytes() == bytes.size() &&
                  core::running_copy_in(restored, bytes.data(), why) &&
                  s.running_restored(1280, bytes.data()).ok(), "restore ZHA rings and summaries");
        window(text.data() + 1280, 1, 1280, n3, &cut);
        check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
              "ZHA logits after restoring a different conversation");
        read(0, 1100);
        read(1100, 180);
        window(text.data() + 1280, 1, 1280, n3, &cut);
        float delta = 0.f;
        for (size_t i = 0; i < whole.size(); ++i) delta = std::max(delta, std::abs(whole[i] - cut[i]));
        std::printf("split max logit diff %.8g\n", delta);
        std::vector<core::ConversationKv> other;
        if (s.save_cells(other, 1280).ok()) {
            for (size_t i = 0; i < saved.size(); ++i) {
                if (saved[i].k != other[i].k || saved[i].v != other[i].v) {
                    std::printf("first differing global layer %zu\n", i);
                    break;
                }
            }
        }
        check(std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0,
              "logits match across a split through a far chunk");
    }
    // Greedy identity with and without the interleaved FFN stream, at the context where the spill happens. A >= 4K-token
    // prompt read there, 16 greedy tokens: the same tokens and the same logits bits whether the streamed whole FFNs are
    // copied into the staging buffer (stream on) or read straight from mapped RAM (stream off, through the internal test
    // hook: the placement is the lexicographic one, as before the policy). The stream is a placement plus a copy
    // schedule: the kernels read the same bytes, so the bits must not move.
    //
    // What the policy decides is asserted, not assumed: the min-gap gate (kMinStreamGap in plan_ffn_stream) only streams
    // when the streamed layers can be spread at least 4 layers apart. The 256K start here (fp16 KV, the default, no --kv)
    // needs a spread the gate refuses, so its plan is EMPTY and the placement stays the lexicographic one: still identical
    // bits, no streamed layer. A second start with --kv nvfp4 (the spill the server sees at 262144) DOES stream on a card
    // where it spills, so identity with the stream active is covered there. Both starts are compared on every supported
    // pack, but the stream-specific assertions run only when the same flags plan a spill on this card (run_greedy asks the
    // placement before the start, so a non-native pack or a card with room to spare does not fail the test), and a start
    // the card cannot hold (the same pre-start check plan() refuses on) is skipped rather than failed.
    {
        // the first model (1024 ctx) is not needed any more: free its VRAM for the 256K identities. The sessions go first:
        // a session's prompt path holds a pointer to the model and its destructor reads it (prompt.cpp), so resetting the
        // model before the sessions would dangle.
        cudaDeviceSynchronize();
        started.sessions.clear();
        started.model.reset();
        // The policy's answer at a start: the streamed layers must be a gap-10 spread avoiding the tap layers, or nothing
        // at all because the min-gap gate refused the spill.
        const auto policy_check = [&](const char* label, const mg::MuseGlimmerModel& m2, const std::vector<int>& sel) {
            int gap = 1000;
            for (size_t i = 1; i < sel.size(); ++i) gap = std::min(gap, sel[i] - sel[i - 1]);
            const uint64_t stage = mg::ffn_staging_bytes(m2.pack());
            std::printf("note %s: %zu streamed layers, min gap %d, staging %llu MiB, %llu MiB on the card, %d layers\n",
                        label, sel.size(), sel.empty() ? 0 : gap, (unsigned long long) (stage >> 20),
                        (unsigned long long) (m2.weight_bytes() >> 20), m2.geo().n_layers);
            if (sel.empty()) {
                const mg::FfnStreamPlan many = mg::plan_ffn_stream(m2.pack(), stage * 13, 1ull << 32);
                check(many.m == 0, std::string(label) + ": nothing streamed, and the min-gap gate refuses a spill of thirteen "
                                              "whole FFNs (no M with the minimum gap covers it)");
                check(!m2.has_ffn_stream(), std::string(label) + ": an empty plan pays no staging buffer");
                return;
            }
            bool tap = false, whole = true;
            for (const int l : sel) {
                for (int j = 0; j < mg::kTaps; ++j) tap = tap || l == mg::kTapLayers[j];
                whole = whole && m2.streamed_ffn(l) != nullptr;
            }
            check(!tap, std::string(label) + ": the streamed layers avoid the DFlash tap layers");
            check(sel.front() >= 8, std::string(label) + ": the first streamed layer is at least layer 8");
            check(sel.size() == 1 || gap >= 4, std::string(label) + ": the streamed layers keep the minimum gap (min-gap gate)");
            check(whole, std::string(label) + ": every streamed layer is a whole FFN (its staging entry exists)");
            check(m2.has_ffn_stream(), std::string(label) + ": a non-empty plan really sets up the staging buffer");
        };
        const auto run_greedy = [&](const char* kv, bool stream, std::vector<int32_t>& tokens,
                                    std::vector<float>& logits, std::vector<int>& layers) -> bool {
            mg::ffn_stream_off_for_test(!stream);
            model::LoadRequest r2;
            r2.paths = {pack};
            r2.max_context = 262144;
            r2.sessions = 1;
            r2.kv = kv ? kv : "";
            r2.vram_reserve_given = true;
            r2.vram_reserve_mib = 128;
            // Establish whether this fixture is a qualifying spill and whether the card can hold the start at all, before
            // anything is allocated, from the same figures plan() reads: the card's free memory and the host RAM
            // available. Once the start has placed its weights the card is full, so a measurement taken after it says
            // nothing about the fixture. A non-native pack or a card with room to spare plans no spill, and then the start
            // must stream nothing; a qualifying spill must really stream, so a placement that bypassed the policy fails
            // here. A start plan() would refuse on this card is skipped.
            mg::NativePlacement plan;
            bool planned = false;
            if (stream) {
                mg::PlacementPreview preview;
                bool previewed = false;
                size_t free = 0, total = 0;
                if (have_pack && core::gpu_mem_info(&free, &total) == cudaSuccess) {
                    preview = mg::placement_for_test(stream_pack, r2, free, platform::available_memory());
                    previewed = true;
                }
                if (previewed && stream_pack.geo.native && !preview.fits) {
                    mg::ffn_stream_off_for_test(false);
                    std::printf("skip %s: the 256K start does not fit this card\n", kv ? kv : "default KV");
                    return false;
                }
                plan = preview.plan;
                planned = have_pack && stream_pack.geo.native && plan.staging != 0 && !plan.streamed_layers.empty();
            }
            model::Started st2;
            if (const model::Result e = a->start(r2, st2); !e.ok()) {
                mg::ffn_stream_off_for_test(false);
                std::fprintf(stderr, "start (kv=%s stream=%d): %s\n", kv ? kv : "default", (int) stream,
                             e.message.c_str());
                std::exit(1);
            }
            const auto& m2 = static_cast<const mg::MuseGlimmerModel&>(*st2.model);
            layers = m2.ffn_stream_layers();
            if (stream) {
                const std::string label = std::string(kv ? kv : "default KV") +
                                          (planned ? "" : " (not a qualifying spill on this card)");
                std::printf("note %s: native %d, one FFN %llu MiB, the flags plan %zu streamed layers with %llu MiB of "
                            "staging, the start streamed %zu\n",
                            kv ? kv : "default KV", have_pack ? (int) stream_pack.geo.native : 0,
                            (unsigned long long) (have_pack ? mg::ffn_staging_bytes(stream_pack) >> 20 : 0),
                            plan.streamed_layers.size(), (unsigned long long) (plan.staging >> 20), layers.size());
                if (planned) {
                    check(!layers.empty(), label + ": the flags plan a spill, so the start really streams whole FFNs");
                    policy_check(label.c_str(), m2, layers);
                } else {
                    check(layers.empty() && !m2.has_ffn_stream(),
                          label + ": no qualifying spill, so nothing is streamed and the active-stream assertions are skipped");
                }
            }
            model::ModelSession& s2 = *st2.sessions.front();
            if (const model::Result e = s2.prepare(); !e.ok()) {
                std::fprintf(stderr, "session (stream=%d): %s\n", (int) stream, e.message.c_str());
                std::exit(1);
            }
            // a 4K-token prompt: the five anchor tokens repeated, greedy from position 0
            std::vector<int32_t> p4k(4096);
            for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = prompt[i % 5];
            model::PrefillRequest pr;
            pr.tokens = p4k.data(), pr.n_tokens = (int) p4k.size(), pr.pos = 0;
            if (const model::Result e = s2.prefill_chunk(pr); !e.ok()) {
                std::fprintf(stderr, "prefill (kv=%s stream=%d): %s\n", kv ? kv : "default", (int) stream, e.message.c_str());
                std::exit(1);
            }
            // 16 greedy tokens, the logits of each row kept
            tokens.clear();
            logits.clear();
            int32_t tok = 0;
            std::vector<float> lrow((size_t) nv);
            for (int i = 0; i < 16; ++i) {
                model::DecodeRequest dr;
                dr.tokens = i == 0 ? p4k.data() + p4k.size() - 1 : &tok;
                dr.n_tokens = 1;
                dr.pos = (int64_t) p4k.size() - 1 + i;
                dr.next_token = &tok;
                dr.logits = lrow.data();
                if (const model::Result e = s2.decode_window(dr); !e.ok()) {
                    std::fprintf(stderr, "decode (kv=%s stream=%d): %s\n", kv ? kv : "default", (int) stream, e.message.c_str());
                    std::exit(1);
                }
                tokens.push_back(tok);
                logits.insert(logits.end(), lrow.begin(), lrow.end());
            }
            mg::ffn_stream_off_for_test(false);
            return true;
        };
        // (a) the default 256K start: fp16 KV, a spill the min-gap gate refuses. Bits must not move either way.
        {
            std::vector<int32_t> tok_on, tok_off;
            std::vector<float> log_on, log_off;
            std::vector<int> layers_on, layers_off;
            if (run_greedy(nullptr, true, tok_on, log_on, layers_on)) {
                run_greedy(nullptr, false, tok_off, log_off, layers_off);
                check(layers_off.empty(), "the stream hook off plans without streamed layers (the lexicographic placement)");
                check(tok_on == tok_off, "greedy identity over a 4K prompt at 256K: the same tokens with and without the FFN stream");
                const bool same = log_on.size() == log_off.size() &&
                                  std::memcmp(log_on.data(), log_off.data(), log_on.size() * sizeof(float)) == 0;
                check(same, "greedy identity over a 4K prompt at 256K: the same logits bits with and without the FFN stream");
            }
        }
        // (b) the same start with --kv nvfp4 (what the server runs at 262144): on a card where that spills the stream IS
        // active. The active-stream assertions run only when the flags plan a spill on this card (see run_greedy); the
        // greedy identity over the 4K prompt is checked for every supported pack.
        {
            std::vector<int32_t> tok_on, tok_off;
            std::vector<float> log_on, log_off;
            std::vector<int> layers_on, layers_off;
            if (run_greedy("nvfp4", true, tok_on, log_on, layers_on)) {
                run_greedy("nvfp4", false, tok_off, log_off, layers_off);
                check(layers_off.empty(), "the stream hook off plans without streamed layers at nvfp4 too");
                check(tok_on == tok_off, "greedy identity over a 4K prompt at 256K nvfp4: the same tokens with and without the stream");
                const bool same = log_on.size() == log_off.size() &&
                                  std::memcmp(log_on.data(), log_off.data(), log_on.size() * sizeof(float)) == 0;
                check(same, "greedy identity over a 4K prompt at 256K nvfp4: the same logits bits with and without the stream");
            }
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
