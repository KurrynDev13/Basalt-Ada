// tests/models/museglimmer/kv_state_test.cpp - a session's KV through a conversation checkpoint after the prompt has
// wrapped the window layers' rings, at --kv int8, fp16 and nvfp4: the drafter still offers its block on the wrapped cache, the
// saved state is running_bytes() long, restored it saves to the same bytes and decodes the same greedy tokens; filled to
// within 12 positions of the context end, fewer than a drafter block, the drafter offers nothing and the last positions
// still decode. With --kv-resident the global layers' cells past the resident ones live in page-locked host memory: the
// same prompt, the same greedy tokens as the all-resident session, and the parked cells read back and written again.
// Needs a Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) and a GPU; exits 77 without either; the drafter's
// checks need a pack that carries it. The cases follow PierpaoloPernici's community port (its kv_state_test).
#include "models/museglimmer/adapter.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}

std::vector<int32_t> greedy(model::ModelSession& s, int32_t tok, int64_t pos, int n) {
    std::vector<int32_t> out;
    for (int i = 0; i < n; ++i) {
        int32_t next = -1;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = pos + i, r.next_token = &next;
        need(s.decode_window(r), "decode");
        out.push_back(next);
        tok = next;
    }
    return out;
}

std::vector<uint8_t> save(model::ModelSession& s, int64_t pos) {
    core::RunningState rs;
    need(s.running_state(pos, true, rs), "running_state");
    std::vector<uint8_t> bytes(rs.bytes());
    std::memcpy(bytes.data(), rs.head.data(), rs.head.size());
    std::string err;
    if (!core::running_copy_out(rs, bytes.data(), err)) {
        std::fprintf(stderr, "copy out: %s\n", err.c_str());
        std::exit(1);
    }
    return bytes;
}

bool restore(model::ModelSession& s, const std::vector<uint8_t>& bytes, int64_t pos) {
    core::RunningState rs;
    if (!s.running_state(pos, false, rs).ok() || rs.bytes() != bytes.size()) return false;
    std::string err;
    if (!core::running_copy_in(rs, bytes.data(), err)) return false;
    return s.running_restored(pos, bytes.data()).ok();
}

int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

void run(const std::string& pack, const char* kv, bool drafter, int64_t kv_resident = 0) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192, kPrompt = 6600;   // past a window layer's ring of 4128 cells: the prompt wraps it
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.draft = drafter;
    req.spec = drafter ? 16 : 0;
    req.kv_resident = kv_resident;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    const std::string at_kv = std::string(" (--kv ") + kv + (kv_resident > 0 ? ", --kv-resident " + std::to_string(kv_resident) : "") + ")";
    std::vector<int32_t> prompt(kPrompt);
    for (int i = 0; i < kPrompt; ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = kPrompt - 1;
    p.total_tokens = kPrompt - 1;
    need(s.prefill_chunk(p), "prefill");
    const std::vector<int32_t> lead = greedy(s, prompt.back(), kPrompt - 1, 8);
    const int64_t at = kPrompt - 1 + 8;
    int32_t ids[32] = {};
    float conf[32] = {};
    int nd = 0;
    if (drafter) {
        need(s.draft_begin(lead.back(), at, 15), "draft_begin");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end");
        check(nd == 15, "the drafter offers 15 drafts past the ring wrap" + at_kv);
    }
    const std::vector<uint8_t> state = save(s, at);
    check(state.size() == s.running_bytes(), "the saved state of the wrapped rings is running_bytes() long" + at_kv);
    const std::vector<int32_t> first = greedy(s, lead.back(), at, 24);
    check(restore(s, state, at), "the wrapped state goes back" + at_kv);
    check(save(s, at) == state, "saved again it has the same bytes" + at_kv);
    check(greedy(s, lead.back(), at, 24) == first, "the same greedy tokens after restoring the wrapped rings" + at_kv);
    // the 13 global layers' cells parked and put back: their bytes are the format's cells, and the tokens do not change
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, at), "save_cells");
    const std::string name = kv;
    const size_t cell = name == "nvfp4" ? 144 : name == "int8" ? 272 : 512;
    check(cells.size() == 13 && cells[0].k.size() == (size_t) at * cell && cells[0].v.size() == (size_t) at * cell,
          "a parked conversation holds " + std::to_string(cell) + " bytes a position and layer" + at_kv);
    need(s.restore_cells(cells, at), "restore_cells");
    check(restore(s, state, at) && greedy(s, lead.back(), at, 24) == first,
          "the same greedy tokens after parking and restoring the global cells" + at_kv);
    // within 12 positions of the context end: fewer than a drafter block remain
    const int64_t next = at + 24, end = kContext - 12;
    std::vector<int32_t> more((size_t) (end - next));
    for (size_t i = 0; i < more.size(); ++i) more[i] = token_at(next + (int64_t) i);
    model::PrefillRequest q;
    q.tokens = more.data();
    q.n_tokens = (int) more.size();
    q.pos = next;
    q.total_tokens = (int) more.size();
    need(s.prefill_chunk(q), "prefill to the end");
    if (drafter) {
        nd = -1;
        need(s.draft_begin(prompt[0], end, 15), "draft_begin near the end");
        need(s.draft_end(ids, conf, 15, nd, {}), "draft_end near the end");
        check(nd == 0, "12 positions from the context end the drafter offers nothing" + at_kv);
    }
    const std::vector<int32_t> last = greedy(s, prompt[0], end, 4);
    check(last.size() == 4 && last[0] >= 0, "the last positions still decode" + at_kv);
}

// The global layers' cells past `kv_resident` live in page-locked host memory: the prompt and the greedy tokens must be
// the all-resident session's, and a parked conversation of the streamed state must give them back.
std::vector<int32_t> tokens(const std::string& pack, const char* kv, int64_t kv_resident, int n) {
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    constexpr int kContext = 8192;
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = kContext;
    req.sessions = 1;
    req.kv = kv;
    req.draft = false;
    req.spec = 0;
    req.kv_resident = kv_resident;
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(kContext), "kv_back");
    std::vector<int32_t> prompt(2048);
    for (int i = 0; i < (int) prompt.size(); ++i) prompt[(size_t) i] = token_at(i);
    model::PrefillRequest p;
    p.tokens = prompt.data();
    p.n_tokens = (int) prompt.size();
    p.total_tokens = (int) prompt.size();
    need(s.prefill_chunk(p), "prefill");
    std::vector<int32_t> out = greedy(s, prompt.back(), 2048, n);
    const std::string at_kv = std::string(" (--kv ") + kv + (kv_resident > 0 ? ", --kv-resident " + std::to_string(kv_resident) : "") + ")";
    // the streamed cells parked and put back: the live cache overwritten by another prompt first, so a restore that
    // writes nothing cannot pass, and the restored cells read back as the bytes saved, giving the same tokens after
    std::vector<core::ConversationKv> cells;
    need(s.save_cells(cells, 2048 + n), "save_cells");
    check(cells.size() == 13, "a parked conversation holds the 13 global layers' cells" + at_kv);
    // another prompt: the live cells (the card's, `kept` of them, and the host's) all differ from the parked ones
    std::vector<int32_t> other(2048);
    for (int i = 0; i < (int) other.size(); ++i) other[(size_t) i] = token_at(i + 12345);
    model::PrefillRequest o;
    o.tokens = other.data();
    o.n_tokens = (int) other.size();
    o.total_tokens = (int) other.size();
    need(s.prefill_chunk(o), "prefill the other prompt");
    std::vector<core::ConversationKv> live;
    need(s.save_cells(live, 2048 + n), "save_cells of the other prompt");
    bool differ = live.size() == 13 && cells.size() == 13;
    for (size_t i = 0; differ && i < cells.size(); ++i)
        if (live[i].k == cells[i].k && live[i].v == cells[i].v) differ = false;
    check(differ, "another prompt's cells differ from the parked ones" + at_kv);
    need(s.restore_cells(cells, 2048 + n), "restore_cells");
    std::vector<core::ConversationKv> back;
    need(s.save_cells(back, 2048 + n), "save_cells of the restored cells");
    bool same = back.size() == cells.size();
    for (size_t i = 0; same && i < cells.size(); ++i)
        if (back[i].k != cells[i].k || back[i].v != cells[i].v) same = false;
    check(same, "the restored global layers' cells are the bytes saved" + at_kv);
    for (int32_t t : greedy(s, out.back(), 2048 + n, 8)) out.push_back(t);
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or BASALT_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    program::CommonOptions o;
    o.model = pack;
    const bool drafter = models::museglimmer::make_adapter()->planned_spec(o) > 0;
    if (!drafter) std::printf("note: %s carries no drafter; its checks are left out\n", pack.c_str());
    for (const char* kv : {"int8", "fp16", "nvfp4"}) run(pack, kv, drafter);
    // --kv-resident: the streamed cells must not change a token, and a parked conversation must read and write them
    for (const char* kv : {"int8", "nvfp4"}) {
        const std::vector<int32_t> base_toks = tokens(pack, kv, 0, 8);
        const std::vector<int32_t> streamed_toks = tokens(pack, kv, 1024, 8);
        check(base_toks == streamed_toks, std::string("--kv-resident 1024 gives the all-resident session's tokens (--kv ") + kv + ")");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
