// src/models/mistral5/experts_diag.hpp - lock-free doorbell & host phase tracking and stall-report formatting for
// Mistral 5's off-card expert hand-off (TierExperts).
//
// Factored out of experts.cpp so CPU tests can pin stall_report formatting, ring word decoding, and nested host phase
// restoration without a CUDA device.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::models::mistral5 {

enum class DoorbellPhase : uint8_t {
    Idle = 0,
    Nap,
    PeerLaunch,
    VisitReads,
    Quant,
    FinishVisitPool,
    FinishVisitSsd,
    Pool,
    PeerFinish,
};

enum class HostPhase : uint8_t {
    Idle = 0,
    BeginWindow,
    AwaitReads,
    Place,
    LearnSync,
    LearnMergeFence,
    LearnLookup,
    LearnAwaitReads,
    IssueCopies,
    PromptBegin,
};

inline const char* doorbell_phase_name(DoorbellPhase p) noexcept {
    switch (p) {
        case DoorbellPhase::Idle: return "idle";
        case DoorbellPhase::Nap: return "nap";
        case DoorbellPhase::PeerLaunch: return "peer_launch";
        case DoorbellPhase::VisitReads: return "visit_reads";
        case DoorbellPhase::Quant: return "quant";
        case DoorbellPhase::FinishVisitPool: return "finish_visit_pool";
        case DoorbellPhase::FinishVisitSsd: return "finish_visit_ssd";
        case DoorbellPhase::Pool: return "pool";
        case DoorbellPhase::PeerFinish: return "peer_finish";
    }
    return "unknown";
}

inline const char* host_phase_name(HostPhase p) noexcept {
    switch (p) {
        case HostPhase::Idle: return "idle";
        case HostPhase::BeginWindow: return "begin_window";
        case HostPhase::AwaitReads: return "await_reads";
        case HostPhase::Place: return "place";
        case HostPhase::LearnSync: return "learn_sync";
        case HostPhase::LearnMergeFence: return "learn_merge_fence";
        case HostPhase::LearnLookup: return "learn_lookup";
        case HostPhase::LearnAwaitReads: return "learn_await_reads";
        case HostPhase::IssueCopies: return "issue_copies";
        case HostPhase::PromptBegin: return "prompt_begin";
    }
    return "unknown";
}

struct DoorbellDiagState {
    std::atomic<uint8_t> db_phase{static_cast<uint8_t>(DoorbellPhase::Idle)};
    std::atomic<int32_t> db_layer{-1};
    std::atomic<int32_t> db_rows{0};
    std::atomic<int32_t> db_misses{0};
    std::atomic<uint64_t> visits{0};
    std::atomic<uint8_t> host_phase{static_cast<uint8_t>(HostPhase::Idle)};
    std::atomic<int32_t> host_layer{-1};

    void set_db(DoorbellPhase p) noexcept { db_phase.store(static_cast<uint8_t>(p), std::memory_order_relaxed); }

    void begin_visit(int32_t layer, int32_t rows) noexcept {
        db_layer.store(layer, std::memory_order_relaxed);
        db_rows.store(rows, std::memory_order_relaxed);
        db_misses.store(0, std::memory_order_relaxed);
    }

    void set_misses(int32_t misses) noexcept { db_misses.store(misses, std::memory_order_relaxed); }

    void complete_visit() noexcept { visits.fetch_add(1, std::memory_order_relaxed); }
};

struct ScopedHostPhase {
    DoorbellDiagState& state;
    uint8_t prev_phase;
    int32_t prev_layer;

    ScopedHostPhase(DoorbellDiagState& s, HostPhase p, int32_t layer = -1) noexcept
        : state(s),
          prev_phase(s.host_phase.load(std::memory_order_relaxed)),
          prev_layer(s.host_layer.load(std::memory_order_relaxed)) {
        s.host_layer.store(layer, std::memory_order_relaxed);
        s.host_phase.store(static_cast<uint8_t>(p), std::memory_order_relaxed);
    }

    ~ScopedHostPhase() {
        state.host_layer.store(prev_layer, std::memory_order_relaxed);
        state.host_phase.store(prev_phase, std::memory_order_relaxed);
    }

    ScopedHostPhase(const ScopedHostPhase&) = delete;
    ScopedHostPhase& operator=(const ScopedHostPhase&) = delete;
};

struct DoorbellSnapshot {
    uint32_t ring = 0;
    uint32_t ticket = 0;
    uint32_t done = 0;
    uint32_t abort = 0;
    DoorbellPhase db_phase = DoorbellPhase::Idle;
    int32_t db_layer = -1;
    int32_t db_rows = 0;
    int32_t db_misses = 0;
    uint64_t visits = 0;
    bool napping = false;
    bool parked = false;
    uint32_t wakes = 0;
    HostPhase host_phase = HostPhase::Idle;
    int32_t host_layer = -1;
    bool off_card = false;
    bool visit_reads = false;
    bool failed = false;
    int peer_lost = 0;
};

inline DoorbellSnapshot capture_doorbell_snapshot(const DoorbellDiagState& st, uint32_t ring, uint32_t ticket,
                                                  uint32_t done, uint32_t abort, bool napping, bool parked,
                                                  uint32_t wakes, bool off_card, bool visit_reads, bool failed,
                                                  int peer_lost = 0) noexcept {
    DoorbellSnapshot snap;
    snap.ring = ring;
    snap.ticket = ticket;
    snap.done = done;
    snap.abort = abort;
    snap.db_phase = static_cast<DoorbellPhase>(st.db_phase.load(std::memory_order_relaxed));
    snap.db_layer = st.db_layer.load(std::memory_order_relaxed);
    snap.db_rows = st.db_rows.load(std::memory_order_relaxed);
    snap.db_misses = st.db_misses.load(std::memory_order_relaxed);
    snap.visits = st.visits.load(std::memory_order_relaxed);
    snap.napping = napping;
    snap.parked = parked;
    snap.wakes = wakes;
    snap.host_phase = static_cast<HostPhase>(st.host_phase.load(std::memory_order_relaxed));
    snap.host_layer = st.host_layer.load(std::memory_order_relaxed);
    snap.off_card = off_card;
    snap.visit_reads = visit_reads;
    snap.failed = failed;
    snap.peer_lost = peer_lost;
    return snap;
}

inline std::string format_doorbell_stall_line(const DoorbellSnapshot& s) {
    char ring_buf[96];
    const char* bell_state = "caught up";
    if (s.ring != 0) {
        bell_state = "pending";
        const unsigned mode = static_cast<unsigned>(s.ring & 0xffu);
        const unsigned layer = static_cast<unsigned>((s.ring >> 8) & 0xffu);
        const unsigned rows = static_cast<unsigned>(s.ring >> 16);
        std::snprintf(ring_buf, sizeof(ring_buf), "0x%08x (mode=%u layer=%u rows=%u)",
                      static_cast<unsigned>(s.ring), mode, layer, rows);
    } else {
        if (s.ticket != s.done) bell_state = "in flight";
        std::snprintf(ring_buf, sizeof(ring_buf), "0");
    }

    char host_buf[64];
    if (s.host_layer >= 0) {
        std::snprintf(host_buf, sizeof(host_buf), "%s(layer=%d)", host_phase_name(s.host_phase),
                      static_cast<int>(s.host_layer));
    } else {
        std::snprintf(host_buf, sizeof(host_buf), "%s", host_phase_name(s.host_phase));
    }

    char out[512];
    int n = std::snprintf(
        out, sizeof(out),
        "  mistral5 doorbell: ring=%s ticket=%u done=%u abort=%u (%s); server=%s layer=%d rows=%d misses=%d "
        "visits=%llu (napping=%d parked=%d wakes=%u); host=%s; off=%d visit_reads=%d",
        ring_buf, static_cast<unsigned>(s.ticket), static_cast<unsigned>(s.done), static_cast<unsigned>(s.abort),
        bell_state, doorbell_phase_name(s.db_phase), static_cast<int>(s.db_layer), static_cast<int>(s.db_rows),
        static_cast<int>(s.db_misses), static_cast<unsigned long long>(s.visits), s.napping ? 1 : 0,
        s.parked ? 1 : 0, static_cast<unsigned>(s.wakes), host_buf, s.off_card ? 1 : 0, s.visit_reads ? 1 : 0);
    std::string line = n > 0 ? std::string(out, static_cast<size_t>(n)) : std::string();
    if (s.failed) line += "; failed=1";
    if (s.peer_lost != 0) line += "; peer_lost=" + std::to_string(s.peer_lost);
    line += '\n';
    return line;
}

}  // namespace basalt::models::mistral5
