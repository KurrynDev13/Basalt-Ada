// src/models/mistral5/experts_diag_test.cpp - CPU tests for Mistral 5 doorbell stall-report diagnostics.
#include "models/mistral5/experts_diag.hpp"

#include <cstdio>
#include <string>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

bool contains(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

void test_caught_up_snapshot() {
    DoorbellDiagState st;
    st.begin_visit(23, 4);
    st.set_misses(6);
    st.set_db(DoorbellPhase::Nap);
    st.complete_visit();
    const DoorbellSnapshot snap =
        capture_doorbell_snapshot(st, /*ring=*/0, /*ticket=*/14210, /*done=*/14210, /*abort=*/0,
                                  /*napping=*/true, /*parked=*/false, /*wakes=*/812,
                                  /*off_card=*/true, /*visit_reads=*/true, /*failed=*/false);
    const std::string line = format_doorbell_stall_line(snap);
    check(contains(line, "  mistral5 doorbell: ring=0 ticket=14210 done=14210 abort=0 (caught up);"),
          "caught-up bell words formatted cleanly");
    check(contains(line, "server=nap layer=23 rows=4 misses=6 visits=1 (napping=1 parked=0 wakes=812);"),
          "server phase and nap stats formatted cleanly");
    check(contains(line, "host=idle; off=1 visit_reads=1\n"), "host idle and flags formatted cleanly");
    check(!contains(line, "failed=") && !contains(line, "peer_lost="), "optional failure/peer fields omitted when clear");
}

void test_pending_ring_decoding() {
    DoorbellDiagState st;
    st.begin_visit(11, 2);
    st.set_misses(3);
    st.set_db(DoorbellPhase::VisitReads);
    const uint32_t ring = 1u | (12u << 8) | (4u << 16);
    const DoorbellSnapshot snap =
        capture_doorbell_snapshot(st, ring, /*ticket=*/99, /*done=*/98, /*abort=*/0,
                                  /*napping=*/false, /*parked=*/false, /*wakes=*/5,
                                  /*off_card=*/true, /*visit_reads=*/true, /*failed=*/false);
    const std::string line = format_doorbell_stall_line(snap);
    check(contains(line, "ring=0x00040c01 (mode=1 layer=12 rows=4) ticket=99 done=98 abort=0 (pending);"),
          "pending ring word decodes mode, layer, and rows");
    check(contains(line, "server=visit_reads layer=11 rows=2 misses=3"),
          "active visit_reads phase reports layer, rows, and misses");
}

void test_in_flight_ssd_wait_and_failure_flags() {
    DoorbellDiagState st;
    st.begin_visit(19, 8);
    st.set_misses(5);
    st.set_db(DoorbellPhase::FinishVisitSsd);
    const DoorbellSnapshot snap =
        capture_doorbell_snapshot(st, /*ring=*/0, /*ticket=*/501, /*done=*/500, /*abort=*/1,
                                  /*napping=*/false, /*parked=*/true, /*wakes=*/42,
                                  /*off_card=*/true, /*visit_reads=*/true, /*failed=*/true, /*peer_lost=*/0x302);
    const std::string line = format_doorbell_stall_line(snap);
    check(contains(line, "ring=0 ticket=501 done=500 abort=1 (in flight);"),
          "in-flight visit distinguishes ring==0 with ticket!=done");
    check(contains(line, "server=finish_visit_ssd layer=19 rows=8 misses=5"),
          "SSD wait inside compute_as_landed reports finish_visit_ssd");
    check(contains(line, "; failed=1; peer_lost=770\n"), "failed and peer_lost suffixes appear when set");
}

void test_scoped_host_phase_nesting() {
    DoorbellDiagState st;
    check(static_cast<HostPhase>(st.host_phase.load()) == HostPhase::Idle && st.host_layer.load() == -1,
          "initial host phase is idle");
    {
        ScopedHostPhase outer(st, HostPhase::BeginWindow);
        check(static_cast<HostPhase>(st.host_phase.load()) == HostPhase::BeginWindow,
              "outer ScopedHostPhase sets begin_window");
        {
            ScopedHostPhase mid(st, HostPhase::LearnLookup, 17);
            const DoorbellSnapshot snap = capture_doorbell_snapshot(st, 0, 1, 1, 0, false, false, 0, true, false, false);
            check(contains(format_doorbell_stall_line(snap), "host=learn_lookup(layer=17);"),
                  "nested ScopedHostPhase formats host phase with layer");
        }
        check(static_cast<HostPhase>(st.host_phase.load()) == HostPhase::BeginWindow && st.host_layer.load() == -1,
              "inner ScopedHostPhase restores outer phase and layer");
    }
    check(static_cast<HostPhase>(st.host_phase.load()) == HostPhase::Idle && st.host_layer.load() == -1,
          "outer ScopedHostPhase restores idle");
}

void test_all_phase_names_defined() {
    for (DoorbellPhase p : {DoorbellPhase::Idle, DoorbellPhase::Nap, DoorbellPhase::PeerLaunch,
                            DoorbellPhase::VisitReads, DoorbellPhase::Quant, DoorbellPhase::FinishVisitPool,
                            DoorbellPhase::FinishVisitSsd, DoorbellPhase::Pool, DoorbellPhase::PeerFinish}) {
        check(std::string(doorbell_phase_name(p)) != "unknown", "doorbell phase name defined");
    }
    for (HostPhase p : {HostPhase::Idle, HostPhase::BeginWindow, HostPhase::AwaitReads, HostPhase::Place,
                        HostPhase::LearnSync, HostPhase::LearnMergeFence, HostPhase::LearnLookup,
                        HostPhase::LearnAwaitReads, HostPhase::IssueCopies, HostPhase::PromptBegin}) {
        check(std::string(host_phase_name(p)) != "unknown", "host phase name defined");
    }
}

}  // namespace

int main() {
    test_caught_up_snapshot();
    test_pending_ring_decoding();
    test_in_flight_ssd_wait_and_failure_flags();
    test_scoped_host_phase_nesting();
    test_all_phase_names_defined();
    return g_fail == 0 ? 0 : 1;
}
