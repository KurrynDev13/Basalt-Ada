// src/models/qwen4exp/prefill/expert_routed.cpp - a chunk below stream_all_min() on the fused native kernels.
//
// MMQ takes such a chunk's experts in groups of 16, several launches and a pair of events per expert each: some 300 driver
// calls a layer, which on Windows is 5 to 6 ms of the launching thread - as long as the layer's experts take, whatever the
// chunk.  The fused kernels (moe_fused_iq.hpp) read a whole batch of experts through a pointer table.  The streamed walk
// has fused::group order the rows on the GPU; here the routing is on the host already, so the host writes the same tables,
// with the experts numbered in the order they run: those in the VRAM cache, those copied ahead of the routing, then the
// streamed ones as they arrive.  The CPU's experts have the last rows and no number.
#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/prefill/stage_prof.hpp"
#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// the rows of the experts in the order they run, the CPU's last (group() places the rows by m.off)
void Prefill::Run::Chunk::Experts::Group::routed_order() {
    const int64_t E = m.g->n_expert;
    const std::vector<int32_t>* ahead = ahead_n > 0 && m.ahead_layer[l & 1] == l ? &m.ahead_slot[l & 1] : nullptr;
    std::vector<int32_t> late, streamed;
    order.clear();
    for (int32_t e = 0; e < E; ++e) {
        if (m.cnt[(size_t) e] == 0 || (!on_cpu.empty() && on_cpu[(size_t) e])) continue;
        if (m.host_res && m.cache && m.host_res[(size_t) l * E + e] >= 0) order.push_back(e);
        else if (ahead != nullptr && (*ahead)[(size_t) e] >= 0) late.push_back(e);
        else streamed.push_back(e);
    }
    n_here = order.size();
    n_late = late.size();
    order.insert(order.end(), late.begin(), late.end());
    order.insert(order.end(), streamed.begin(), streamed.end());
    int32_t r = 0;
    std::fill(m.off.begin(), m.off.end(), 0);
    for (int32_t e : order) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
    for (int32_t e = 0; e < E && !on_cpu.empty(); ++e)
        if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
    m.off[(size_t) E] = r;
}

bool Prefill::Run::Chunk::Experts::Group::routed_walk() {
    const int E = (int) m.g->n_expert;
    const int64_t n = T * K;
    StageProf& prof = StageProf::get();
    // ---- the grouping tables, as moe_fused.cu's scan_kernel writes them, for the experts' numbers
    {
        int32_t* const h = m.grp_host + 3 * m.grp_tk;
        const fused::HostTables t = fused::host_tables(h, E);
        int32_t rows = 0, tiles = 0;
        for (int v = 0; v < E; ++v) {
            const int32_t c = v < (int) order.size() ? m.cnt[(size_t) order[(size_t) v]] : 0;
            t.cnt[v] = c;
            t.off[v] = rows;
            t.ts[v] = tiles;
            for (int32_t i = 0; i < c; i += fused::kTileRows) {
                t.tiles[2 * tiles] = v;
                t.tiles[2 * tiles + 1] = rows + i;
                ++tiles;
            }
            rows += c;
        }
        t.off[E] = rows;
        t.ts[E] = tiles;
        copy_i32(reinterpret_cast<int32_t*>(m.GU), m.grp_dev + 3 * m.grp_tk, (int64_t) (t.tiles - h) + 2 * tiles, m.cs);
    }
    fused::quantize_act_native(m.mixed32(T, m.cs), T, N, m.Xq, m.cs);
    pmark("moe_tables", m.cs);
    const auto& f = lay.fmt[(size_t) l];
    const fused::NativeGeom ng{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off, f.up_type, f.up_row};
    const auto run_batch = [&](size_t v0, size_t v1, auto blob_of) {
        fused::Batch b;
        b.e0 = (int) v0;
        b.e1 = (int) v1;
        for (size_t v = v0; v < v1; ++v) b.blob[v - v0] = blob_of(v);
        fused::experts_native(b, ng, E, n, m.GU, m.Xq, m.src_dev, m.H, nullptr, m.cs, reinterpret_cast<uint16_t*>(m.Dm));
        core::progress_beat();
    };
    // ---- the streamed experts' copies, half of the staging slots at a time
    const size_t s0 = n_here + n_late, half = (size_t) STAGE / 2, parts = (order.size() - s0 + half - 1) / half;
    const auto slot_at = [&](size_t v) { return (int) ((v - s0) % (2 * half)); };
    {
        std::vector<Stager::Job> js;
        job_of.assign(order.size(), -1);
        for (size_t v = s0; v < order.size(); ++v) {
            if (m.src->pinned(l, order[v])) continue;
            const uint8_t* b = m.src->blob(l, order[v]);
            if (!b) { err = "prefill: expert source has no blob"; return false; }
            job_of[v] = (int) js.size();
            js.push_back(make_job(*m.src, l, order[v], b, (size_t) lay.blob_bytes(l)));
        }
        if (!js.empty()) {
            m.stager->start(std::move(js));
            stager_done.st = m.stager.get();
        }
    }
    const auto copy_part = [&](size_t p) {
        const size_t v0 = s0 + p * half, v1 = std::min(order.size(), v0 + half);
        int waited = -1;
        for (size_t v = v0; v < v1; ++v) {
            const int sl = slot_at(v);
            const uint8_t* b = job_of[v] < 0 ? m.src->blob(l, order[v]) : m.stager->wait(job_of[v]);
            if (!b) { err = "prefill: expert source has no blob"; return false; }
            if (m.stage_live[sl] && m.used_of[sl] != waited) cudaStreamWaitEvent(m.copy, m.used[waited = m.used_of[sl]], 0);
            if (v == v0) prof.span("part copies", m.copy, true);
            if (cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy) != cudaSuccess) {
                err = "prefill: an expert's copy to the card failed";
                return false;
            }
            if (job_of[v] < 0) ++owner.stats_.experts_dma;
            else m.stager->issued_one(job_of[v], m.copy);
            m.stage_live[sl] = true;
            ++owner.stats_.experts_streamed;
        }
        prof.span("part copies", m.copy, false);
        cudaEventRecord(m.copied[slot_at(v0)], m.copy);   // the copies land in order: the last covers the others
        return true;
    };
    for (size_t p = 0; p < std::min<size_t>(2, parts); ++p)
        if (!copy_part(p)) return false;
    // ---- the products: what is on the card first, while the link works
    const auto release = [&](int rel, size_t v0, size_t v1, auto slot_of) {
        cudaEventRecord(m.used[rel], m.cs);
        for (size_t v = v0; v < v1; ++v) m.used_of[slot_of(v)] = rel;
    };
    for (size_t v = 0; v < n_here; v += fused::kMaxBatch)
        run_batch(v, std::min(n_here, v + fused::kMaxBatch), [&](size_t i) { return m.cache->device_slot(m.host_res[(size_t) l * E + order[i]]); });
    owner.stats_.experts_resident += (int64_t) n_here;
    pmark("moe_resident", m.cs);
    // the first two parts free the staging slots for the next ones, so they go before the experts copied ahead, whose
    // products are the longest (they have the most rows) and need no slot back
    const auto run_part = [&](size_t p) {
        const size_t v0 = s0 + p * half, v1 = std::min(order.size(), v0 + half);
        cudaStreamWaitEvent(m.cs, m.copied[slot_at(v0)], 0);
        run_batch(v0, v1, [&](size_t i) { return m.stage_dev[slot_at(i)]; });
        release(slot_at(v0), v0, v1, slot_at);
        return p + 2 >= parts || copy_part(p + 2);
    };
    size_t p = 0;
    for (; p < std::min<size_t>(2, parts); ++p)
        if (!run_part(p)) return false;
    if (n_late > 0) {
        const auto slot_of = [&](size_t v) { return m.ahead_slot[l & 1][(size_t) order[v]]; };
        cudaStreamWaitEvent(m.cs, m.copied[m.ahead_last[l & 1]], 0);
        for (size_t v = n_here; v < s0; v += fused::kMaxBatch)
            run_batch(v, std::min(s0, v + fused::kMaxBatch), [&](size_t i) { return m.stage_dev[slot_of(i)]; });
        release(slot_of(n_here), n_here, s0, slot_of);
        n_ahead = (int64_t) n_late;
    }
    pmark("moe_ahead", m.cs);
    for (; p < parts; ++p)
        if (!run_part(p)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "prefill: launching the layer's experts failed"; return false; }
    return true;
}

}  // namespace basalt::prefill
