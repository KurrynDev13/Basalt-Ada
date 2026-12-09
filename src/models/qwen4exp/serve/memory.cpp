// src/models/qwen4exp/serve/memory.cpp - memory operations for the persistent engine.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/platform/vram_backing.hpp"
#include "qfn_state.hpp"

#include "basalt/core/host_plan.hpp"

namespace basalt::models::qwen4exp::serve {

// Windows: the commit WDDM charges for every GPU allocation is given back between requests, once more has been
// allocated since the last sweep
void QfnRuntime::vram_commit_sweep() {
    if (!o.release_vram_commit || !basalt::platform::vram_backing_supported()) return;
    // the walk over the address space costs a request that comes right after the last one: only when the
    // device holds more than at the last sweep
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const size_t used = total_b - free_b;
    if (used <= vram_sweep_used) return;
    vram_sweep_used = used;
    const basalt::platform::BackingSweep sweep = basalt::platform::release_vram_backing();
    if (sweep.released_bytes >= (64ull << 20))
        basalt::log::info("basalt serve", "VRAM commit: %.2f GiB more given back (%.2f GiB in all)",
                          (double) sweep.released_bytes / 1073741824.0, (double) sweep.total_released / 1073741824.0);
}

// the prompt path's loan with `live` slots: its chunk as large as fits, and the first slot it covers
int32_t QfnRuntime::loan_plan(int64_t live, int64_t& chunk) {
    PfPart& p = pf_parts[0];
    auto fits = [&](int64_t c) {
        const int64_t k = part_slots(p, c);
        return k > 0 && k + 128 <= live && !(o.prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it
    int64_t c = chunk_full;
    if (o.prefill_auto && !fits(c)) {
        c = engine_local::biggest_chunk(chunk_full, fits);
        if (c == 0) c = 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - part_slots(p, c));
}

void QfnRuntime::relend() {   // the prompt path's loan: the end of the slots left, its chunk as large as fits
    if (pf_parts.empty() || pf_parts[0].first < 0) return;
    PfPart& p = pf_parts[0];
    int64_t c = 0;
    p.first = loan_plan(xcache.slots(), c);
    o.prefill_chunk = c;
    p.first_now = -1;   // laid out again at the next loan
}

// The resident RAM mode holds only the experts no slot holds, so an expert in a slot about to go has no RAM
// copy: it is copied from its slot into a RAM home first and read from there like the compact copy's.  Refused
// (nothing copied) when the RAM above the floor cannot take them.  `live`: the slots that stay.
bool QfnRuntime::home_given_up(int64_t live, std::string& e) {
    if (!src.complement_ready()) return true;
    // the slots the loan will overwrite keep a RAM copy too, so a prompt never costs a file read
    int64_t from = live;
    if (!pf_parts.empty() && pf_parts[0].first >= 0) {
        int64_t c = 0;
        from = std::min<int64_t>(live, loan_plan(live, c));
    }
    std::vector<std::pair<int32_t, int32_t>> give;
    std::vector<int32_t> slots;
    for (size_t i = 0; i < host_res.size(); ++i) {
        const int64_t layer = (int64_t) i / g.n_expert, ex = (int64_t) i % g.n_expert;
        if (host_res[i] >= from && !src.has_resident(layer, ex)) {
            give.emplace_back((int32_t) layer, (int32_t) ex);
            slots.push_back(host_res[i]);
        }
    }
    if (give.empty()) return true;
    std::vector<uint8_t*> dst;
    if (!src.homes_take(give, e, dst)) return false;
    for (size_t k = 0; k < give.size(); ++k) {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_bytes(give[k].first);
        if (cudaMemcpyAsync(dst[k], xcache.device_slot(slots[k]), bytes, cudaMemcpyDeviceToHost, 0) != cudaSuccess) {
            e = std::string("copying an expert to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
            (void) cudaDeviceSynchronize();   // queued copies stop writing before their regions are freed
            (void) cudaGetLastError();
            src.homes_abort();
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("copying the experts to RAM failed: ") + cudaGetErrorString(cudaGetLastError());
        (void) cudaDeviceSynchronize();
        (void) cudaGetLastError();
        src.homes_abort();
        return false;
    }
    src.homes_commit();
    basalt::log::info("basalt serve", "VRAM: %zu experts moved from the cache to RAM (%.0f MiB held)", give.size(),
                 (double) src.homes_bytes() / 1048576.0);
    return true;
}

// `for_sleep` (SLEEP and WAKE): the cache goes to its smallest size and comes back to the same placement, with no
// request between the two, so neither --vram-elastic (any segmented cache does) nor a peer card's tier stands in
// the way
bool QfnRuntime::vram_command(const std::string& cmd, std::string& e, bool for_sleep, std::string* reply) {
    // `VRAM` alone: the reserve the engine started with (--vram-reserve-mib)
    char* end = nullptr;
    const bool bare = cmd.find_first_not_of(' ', 4) == std::string::npos;
    const long long reserve = bare ? (long long) o.vram_reserve_mib : std::strtoll(cmd.c_str() + 4, &end, 10);
    if (!bare && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
    if (reserve < vram_floor_mib() && !for_sleep) {
        e = "VRAM: a reserve below " + std::to_string(vram_floor_mib()) + " MiB is too small for what is allocated "
            "after loading; the smallest safe value is " + std::to_string(vram_floor_mib());
        return false;
    }
    if ((!o.vram_elastic && !for_sleep) || !xcache.segmented()) {
        e = for_sleep ? "SLEEP needs a segmented expert cache (an elastic KV cache or --vram-elastic)"
                      : "VRAM needs an engine started with --vram-elastic (one NVIDIA GPU, --serve)";
        return false;
    }
    if (peer.valid() && !for_sleep) { e = "VRAM: not with a peer card (gpu-mode peer)"; return false; }
    if (!finish_loan_return(true, e)) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "VRAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);                     // the adaptive tier's swaps in flight land first
    if (!xq_drain()) { e = "VRAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("VRAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const auto t0 = Clock::now();
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const int64_t want_free = (int64_t) reserve << 20, mapped = xcache.mapped_bytes();
    const int64_t before = xcache.slots();
    // what stays at least: the prompt path's smallest loan (256 tokens) and the 128 slots it must leave
    const int64_t floor_slots = std::min<int64_t>(xcache.full_slots(),
        128 + (pf_parts.empty() || pf_parts[0].first < 0 ? 0 : part_slots(pf_parts[0], 256)));
    std::string note;
    if ((int64_t) free_b < want_free) {
        const int64_t floor_b = xcache.bytes_of(floor_slots);
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < floor_b) {
            keep = floor_b;
            note = " (the cache keeps its smallest size: the prompt path's buffers)";
        }
        if (!home_given_up(xcache.slots_after_shrink(keep), e)) { e = "VRAM: " + e + " (nothing changed)"; return false; }
        // the homes are committed by now: whatever the shrink left or took is followed from the cache itself
        const bool shrunk = xcache.shrink(keep, e);
        const int64_t live = xcache.slots();
        for (size_t i = 0; i < host_res.size(); ++i)
            if (host_res[i] >= live) {
                vram_evicted.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        res_upload();
        if (!shrunk) return false;
    } else if (mapped < xcache.full_bytes()) {
        std::string gerr;
        if (!xcache.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = xcache.slots();
        std::string ferr;
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        struct Fill { int32_t slot; const uint8_t* b; int64_t bytes; };
        std::vector<Fill> fills;
        for (const auto& [i, slot] : vram_evicted) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / g.n_expert;
            int64_t pick = i;
            if (host_res[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                pick = -1;
                float best = -1.0f;
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    const size_t j = (size_t) (layer * g.n_expert + ex);
                    if (host_res[j] >= 0 || (src.complement_ready() && !src.has_resident(layer, ex))) continue;
                    const float u = drive.d.usage.empty() ? 0.0f : drive.d.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            const uint8_t* b = srcp->blob(layer, pick % g.n_expert);
            if (b == nullptr) {
                e = "VRAM: refilling the cache failed: an expert has no RAM copy";
                return false;
            }
            fills.push_back({slot, b, (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(layer)});
            host_res[(size_t) pick] = slot;
        }
        // after a SLEEP the RAM copy is registered again in address order (WAKE): the copies follow it
        const bool repinning = src.complement_unpinned();
        if (repinning)
            std::sort(fills.begin(), fills.end(),
                      [](const Fill& x, const Fill& y) { return std::less<const uint8_t*>()(x.b, y.b); });
        for (const Fill& f : fills) {
            if (repinning && !src.repin_wait(f.b, (uint64_t) f.bytes)) {
                e = "VRAM: the RAM copy could not be registered again";
                return false;
            }
            if (!xcache.fill_slot_queued(f.slot, f.b, ferr, f.bytes)) {
                e = "VRAM: refilling the cache failed: " + ferr;
                return false;
            }
        }
        vram_evicted.swap(keep_out);
        if (!xcache.sync_queued(ferr)) { e = "VRAM: " + ferr; return false; }
        res_upload();
        relend();
        // the slots hold the experts again: every expert in a slot below the loan has its RAM home freed (the
        // copy is the slots' now: those given up, those the loan range kept, and those the adaptive tier moved
        // back).  The loan's own slots keep theirs: a prompt overwrites them and reads those experts from RAM.
        if (src.complement_ready()) {
            const int64_t loan_from = pf_parts.empty() || pf_parts[0].first < 0 ? INT64_MAX : pf_parts[0].first;
            size_t released = 0;
            for (size_t j = 0; j < host_res.size(); ++j)
                if (host_res[j] >= 0 && host_res[j] < loan_from &&
                    src.home_release((int64_t) j / g.n_expert, (int64_t) j % g.n_expert))
                    ++released;
            const uint64_t freed = src.homes_reclaim() + src.homes_compact();
            basalt::log::info("basalt serve", "VRAM: %zu RAM homes released, %.0f MiB freed, %.0f MiB kept for the "
                              "prompt loan (slots from %lld)", released, (double) freed / 1048576.0,
                              (double) src.homes_bytes() / 1048576.0, (long long) std::min<int64_t>(loan_from, live));
        }
    }
    relend();
    basalt::core::gpu_mem_info(&free_b, &total_b);
    basalt::log::info("basalt serve", "VRAM %lld MiB kept free: the expert cache %lld -> %lld of %lld slots "
                         "(%.2f of %.2f GiB), %lld MiB free now, prompt chunk %lld, in %.0f ms%s",
                 reserve, (long long) before, (long long) xcache.slots(), (long long) xcache.full_slots(),
                 (double) xcache.mapped_bytes() / 1073741824.0, (double) xcache.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20), (long long) o.prefill_chunk,
                 std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), note.c_str());
    char line[400];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld "
                  "ram_homes_mib=%lld\n", reserve, (long long) gpu_slots(), (long long) xcache.full_slots(),
                  (long long) (xcache.mapped_bytes() >> 20), (long long) (xcache.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) o.prefill_chunk, (long long) (src.homes_bytes() >> 20));
    if (reply != nullptr) *reply = line;
    else std::fputs(line, stdout);
    return true;
}

bool QfnRuntime::ram_barrier(std::string& e) {
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "RAM: a prompt's loan is still out"; return false; }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "RAM: an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("RAM: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) src.commit_exchanges();
    return true;
}

bool QfnRuntime::ram_command(const std::string& cmd, std::string& e) {
    e.clear();
    const char* rest = cmd.c_str() + 3;
    while (*rest == ' ') ++rest;

    auto print_status = [&]() {
        const uint64_t avail = basalt::platform::available_memory();
        const int64_t exp_mib = (int64_t) (src.complement_ready() ? (src.resident_bytes() >> 20) : 0);
        const int64_t kv_mib = kv_ssd != nullptr ? (int64_t) (kv_ssd->l2_bytes() >> 20) : -1;
        const int64_t avail_mib = (int64_t) (avail >> 20);
        const int64_t soft_mib = (int64_t) ((uint64_t) (o.ram_soft_free_gib * 1024.0));
        std::printf("RAM experts=%lld kv_l2=%lld avail=%lld soft_free=%lld elastic=%d mode=%s\n",
                    (long long) exp_mib, (long long) kv_mib, (long long) avail_mib, (long long) soft_mib,
                    ram_elastic_enabled() ? 1 : 0, ram_manual_override ? "manual" : "auto");
    };

    if (*rest == '\0') {
        print_status();
        return true;
    }
    if (std::strcmp(rest, "auto") == 0) {
        ram_manual_override = false;
        ram_ok_since = Clock::now();
        print_status();
        return true;
    }
    if (!ram_elastic_enabled()) {
        e = "RAM: engine not started with --ram-elastic";
        return false;
    }

    char* e1 = nullptr;
    const long long exp_mib = std::strtoll(rest, &e1, 10);
    if (e1 == rest || exp_mib < 0) {
        e = "expected: RAM [auto | <experts_mib> [kv_l2_mib]]";
        return false;
    }
    bool have_kv = false;
    long long kv_mib = 0;
    while (*e1 == ' ') ++e1;
    if (*e1 != '\0') {
        char* e2 = nullptr;
        kv_mib = std::strtoll(e1, &e2, 10);
        if (e2 == e1 || kv_mib < 0 || *e2 != '\0') {
            e = "expected: RAM [auto | <experts_mib> [kv_l2_mib]]";
            return false;
        }
        have_kv = true;
    }

    if (!ram_barrier(e)) return false;
    ram_manual_override = true;

    const auto t0 = Clock::now();
    const uint64_t exp_before = src.resident_bytes();
    const uint64_t target_exp = (uint64_t) exp_mib << 20;
    const std::vector<float>* usage_ptr = drive.d.usage.empty() ? nullptr : &drive.d.usage;
    const auto& rank = stages.empty() ? profile : profile_all;
    bool ok = true;
    if (target_exp < exp_before) {
        ok = src.shrink_resident_to(target_exp, usage_ptr, e);
    } else if (target_exp > exp_before) {
        ok = src.grow_resident_to(target_exp, host_res, usage_ptr, &rank, 1024, e);
    }
    if (!ok) return false;
    basalt::platform::watch_resident_ram(true, src.resident_bytes());

    if (have_kv && kv_ssd != nullptr) {
        if (!kv_ssd->resize_l2((uint64_t) kv_mib << 20, e)) return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    basalt::log::info("basalt serve", "RAM manual: experts %.2f -> %.2f GiB, kv_l2 %lld MiB in %.0f ms",
                      (double) exp_before / 1073741824.0, (double) src.resident_bytes() / 1073741824.0,
                      kv_ssd != nullptr ? (long long) (kv_ssd->l2_bytes() >> 20) : -1LL, ms);
    print_status();
    return true;
}

void QfnRuntime::ram_elastic_tick(bool allow_grow) {
    if (!ram_elastic_enabled() || ram_manual_override || batch_on()) return;
    const uint64_t avail = basalt::platform::available_memory();
    if (avail == 0) return;
    const basalt::platform::MemoryStalls stalls = basalt::platform::memory_stalls();

    const uint64_t soft_free = (uint64_t) (o.ram_soft_free_gib * 1073741824.0);
    const uint64_t hysteresis = std::min<uint64_t>(6ull << 30, std::max<uint64_t>(1ull << 30, soft_free / 2));
    const uint64_t min_exp = std::max(src.elastic_floor_bytes(), (uint64_t) (o.ram_min_experts_gib * 1073741824.0));
    constexpr uint64_t kMinKvBytes = 64ull << 20;
    constexpr uint64_t kKvSlabStep = 64ull << 20;
    constexpr uint64_t kExpertSlabStep = 256ull << 20;

    const bool psi_high = avail < soft_free + hysteresis && stalls.known && stalls.full >= 5.0;
    if (avail < soft_free || psi_high) {
        ram_ok_since = Clock::now();
        uint64_t deficit = avail < soft_free ? (soft_free - avail) : (512ull << 20);
        deficit = std::max<uint64_t>(deficit, 256ull << 20);

        const uint64_t exp_before = src.resident_bytes();
        const uint64_t kv_before = kv_ssd != nullptr ? kv_ssd->l2_bytes() : 0;
        const bool can_shrink_exp = exp_before > min_exp;
        const bool can_shrink_kv = kv_ssd != nullptr && kv_before > kMinKvBytes;
        if (!can_shrink_exp && !can_shrink_kv) return;

        std::string e;
        if (!ram_barrier(e)) {
            basalt::log::warn("basalt serve", "RAM elastic shrink skipped: %s", e.c_str());
            return;
        }
        const auto t0 = Clock::now();
        const std::vector<float>* usage_ptr = drive.d.usage.empty() ? nullptr : &drive.d.usage;

        if (can_shrink_exp) {
            const uint64_t target = exp_before > min_exp + deficit ? exp_before - deficit : min_exp;
            if (!src.shrink_resident_to(target, usage_ptr, e)) {
                basalt::log::warn("basalt serve", "RAM elastic expert shrink failed: %s", e.c_str());
            } else {
                basalt::platform::watch_resident_ram(true, src.resident_bytes());
            }
        }
        const uint64_t shed_exp = exp_before > src.resident_bytes() ? exp_before - src.resident_bytes() : 0;
        if (deficit > shed_exp && can_shrink_kv) {
            const uint64_t rem = deficit - shed_exp;
            const uint64_t target_kv = kv_before > kMinKvBytes + rem ? kv_before - rem : kMinKvBytes;
            if (!kv_ssd->resize_l2(target_kv, e)) {
                basalt::log::warn("basalt serve", "RAM elastic KV-L2 shrink failed: %s", e.c_str());
            }
        }
        const uint64_t kv_after = kv_ssd != nullptr ? kv_ssd->l2_bytes() : 0;
        if (src.resident_bytes() != exp_before || kv_after != kv_before) {
            basalt::log::info("basalt serve",
                              "RAM elastic: MemAvailable %.2f GiB (soft_free %.2f GiB, PSI some=%.1f%% full=%.1f%%) -> "
                              "experts %.2f -> %.2f GiB, kv_l2 %lld -> %lld MiB in %.0f ms",
                              (double) avail / 1073741824.0, (double) soft_free / 1073741824.0,
                              stalls.known ? stalls.some : 0.0, stalls.known ? stalls.full : 0.0,
                              (double) exp_before / 1073741824.0, (double) src.resident_bytes() / 1073741824.0,
                              (long long) (kv_before >> 20), (long long) (kv_after >> 20),
                              std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            stats_tick(true);
        }
        return;
    }

    if (!allow_grow || avail <= soft_free + hysteresis) {
        if (avail <= soft_free + hysteresis) ram_ok_since = Clock::now();
        return;
    }
    if (Clock::now() - ram_ok_since < std::chrono::seconds(o.ram_grow_delay_s)) return;

    const uint64_t spare = avail - (soft_free + hysteresis);
    const std::vector<float>* usage_ptr = drive.d.usage.empty() ? nullptr : &drive.d.usage;
    const auto& rank = stages.empty() ? profile : profile_all;

    if (kv_ssd != nullptr && kv_ssd->l2_bytes() < kv_ssd->max_l2_bytes() && spare >= (128ull << 20)) {
        std::string e;
        if (!ram_barrier(e)) return;
        const uint64_t before = kv_ssd->l2_bytes();
        const uint64_t target = std::min(kv_ssd->max_l2_bytes(), before + kKvSlabStep);
        if (kv_ssd->resize_l2(target, e) && kv_ssd->l2_bytes() > before) {
            basalt::log::info("basalt serve",
                              "RAM elastic: MemAvailable %.2f GiB -> KV-L2 regrown %lld -> %lld MiB",
                              (double) avail / 1073741824.0, (long long) (before >> 20),
                              (long long) (kv_ssd->l2_bytes() >> 20));
            stats_tick(true);
        }
        return;
    }

    if (src.resident_bytes() < ram_expert_max_bytes && spare >= (512ull << 20)) {
        std::string e;
        if (!ram_barrier(e)) return;
        const uint64_t before = src.resident_bytes();
        const uint64_t target = std::min(ram_expert_max_bytes, before + kExpertSlabStep);
        if (src.grow_resident_to(target, host_res, usage_ptr, &rank, /*max_slabs=*/1, e) &&
            src.resident_bytes() > before) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes());
            basalt::log::info("basalt serve",
                              "RAM elastic: MemAvailable %.2f GiB -> experts regrown %.2f -> %.2f GiB",
                              (double) avail / 1073741824.0, (double) before / 1073741824.0,
                              (double) src.resident_bytes() / 1073741824.0);
            stats_tick(true);
        }
    }
}

int QfnRuntime::init_memory() {
    if (o.resident_budget > 0) ram_expert_max_bytes = o.resident_budget;
    else ram_expert_max_bytes = src.expert_bytes();
    ram_ok_since = Clock::now();
    // the load's own buffers and the RAM held for buffers nothing made are gone: RAM still free keeps the next-hottest
    // experts the copy left out
    if (const uint64_t held = basalt::core::host_plan_release(); held > 0)
        basalt::log::info("basalt serve", "RAM: %.2f GiB held for host buffers not made, given back",
                          (double) held / 1073741824.0);
    if (srcp == &src && src.complement_ready() && o.resident_budget == 0) {
        int64_t n_top = 0;
        const uint64_t add = src.top_up(stages.empty() ? profile : profile_all, [&](int32_t l, int32_t e) {
            return host_res[(size_t) l * g.n_expert + (size_t) e] >= 0 || (peer.valid() && peer.has(l, e));
        }, o.resident_pin, n_top);
        if (add > 0) {
            basalt::platform::watch_resident_ram(true, src.resident_bytes() + add);
            basalt::log::info("basalt generate", "RAM top-up: +%.2f GiB, %lld experts (total %.2f GiB)",
                         (double) add / 1073741824.0, (long long) n_top,
                         (double) (src.resident_bytes() + add) / 1073741824.0);
        }
    }
    report_expert_tiers();
    // from here the RAM guard watches: below its floor the engine sheds and new requests wait, and a running
    // request stops only once the RAM is critical.  The checkpoints stay through a shed: a live request's rewind and
    // the deferred copy in flight use them.
    start_guard();

    // a VRAM shrink's RAM homes stop 256 MiB above the reserve
    src.set_homes_reserve(256ull << 20);
    if (const uint64_t avail = basalt::platform::available_memory(); avail > 0)
        basalt::log::info("basalt serve", "RAM %.2f GiB free, guard %.2f GiB", (double) avail / 1073741824.0,
                          (double) guard_floor / 1073741824.0);
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
