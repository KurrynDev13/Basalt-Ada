// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

#include <cstdlib>
#include <stdexcept>

namespace basalt::models::museglimmer {

bool KvPager::init(int64_t context, int64_t kv_near, int64_t far_cells_alloc, int64_t sink, int64_t recent,
                   bool enable_kvmem, KvType kvt, int n_kv_heads, int64_t far_budget,
                   const PagerLayers& layers, std::string& err) {
    max_pages = (int32_t) ((context + kKvPageMask) / kKvPageCells);
    near_pages = (int32_t) (kv_near / kKvPageCells);
    far_pages = (int32_t) (far_cells_alloc / kKvPageCells);
    sink_pages = (int32_t) (sink / kKvPageCells);
    recent_pages = (int32_t) (recent / kKvPageCells);
    kvmem = enable_kvmem;
    kv_type = kvt;
    n_kv = n_kv_heads;
    far_budget_pages = (int32_t) std::clamp<int64_t>(far_budget / kKvPageCells, 1, kMaxStickyPages);
    pl = layers;
    const char* stats_env = std::getenv("BASALT_KVMEM_STATS");
    stats_enabled = stats_env && stats_env[0] != '\0' && stats_env[0] != '0';
    h_page_table.assign((size_t) max_pages, kPageInvalid);
    near_to_logical.assign((size_t) near_pages, -1);
    far_to_logical.assign((size_t) far_pages, -1);
    lrfu_score.assign((size_t) max_pages, 0.0f);
    last_touch.assign((size_t) max_pages, 0);
    if (cudaMalloc((void**) &d_page_table, (size_t) max_pages * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for KV page table";
        return false;
    }
    cudaMemset(d_page_table, 0xff, (size_t) max_pages * sizeof(uint32_t));
    const size_t chunk_ptrs_n = (size_t) pl.n_layers * 2 * (size_t) kMaxFarChunks;
    h_host_chunk_ptrs.assign(chunk_ptrs_n, nullptr);
    h_dev_chunk_ptrs.assign(chunk_ptrs_n, nullptr);
    if (cudaMalloc((void**) &d_far_chunk_ptrs, chunk_ptrs_n * sizeof(uint8_t*)) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for far KV chunk table";
        return false;
    }
    cudaMemset(d_far_chunk_ptrs, 0, chunk_ptrs_n * sizeof(uint8_t*));
    for (int gi = 0; gi < pl.n_layers; ++gi) {
        pl.far_k_chunks[gi] = d_far_chunk_ptrs + chunk_tab_off(gi, 0);
        pl.far_v_chunks[gi] = d_far_chunk_ptrs + chunk_tab_off(gi, 1);
    }
    if (kvmem) {
        const size_t bk_bytes = (size_t) pl.n_layers * (size_t) max_pages * (size_t) n_kv * (2 * kHeadDim) * 2;
        const size_t sticky_slots = (size_t) pl.n_layers * (size_t) far_budget_pages;
        bool ok = cudaMalloc(&d_bbox_k, bk_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_hdr, sizeof(KvMemStepHdr)) == cudaSuccess &&
                  cudaMalloc((void**) &d_layer_hdr, (size_t) pl.n_layers * sizeof(KvMemLayerHdr)) == cudaSuccess &&
                  cudaMalloc((void**) &d_near_sealed_pp, (size_t) std::max<int32_t>(near_pages, 1) * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_far_valid_fp, (size_t) std::max<int32_t>(far_pages, 1) * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_far_valid_lp, (size_t) std::max<int32_t>(far_pages, 1) * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_lrfu_score, (size_t) max_pages * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_hit_counts, (size_t) max_pages * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_head_max_ord, (size_t) kRows * kMaxHeads * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_route_subbox, (size_t) max_pages) == cudaSuccess &&
                  cudaMalloc((void**) &d_route_scores, (size_t) max_pages * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_lp_scores, (size_t) max_pages * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_cached_fp, sticky_slots * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_cached_age, sticky_slots * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_active_slots, sticky_slots * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_gather_src_fp, sticky_slots * 4) == cudaSuccess &&
                  cudaMalloc((void**) &d_gather_dst_slot, sticky_slots * 4) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for KVMem v2 bbox-K and sticky cache buffers";
            return false;
        }
        cudaMemset(d_layer_hdr, 0, (size_t) pl.n_layers * sizeof(KvMemLayerHdr));
        cudaMemset(d_lrfu_score, 0, (size_t) max_pages * 4);
        cudaMemset(d_hit_counts, 0, (size_t) max_pages * 4);
        cudaMemset(d_cached_fp, 0xff, sticky_slots * 4);
        cudaMemset(d_cached_age, 0, sticky_slots * 4);
        h_hit_counts.assign((size_t) max_pages, 0);
        h_near_sealed_pp.reserve((size_t) near_pages);
        h_far_valid_fp.reserve((size_t) far_pages);
        h_far_valid_lp.reserve((size_t) far_pages);
        bool pin_ok =
            cudaHostAlloc((void**) &h_hdr_ring, (size_t) kStage * sizeof(KvMemStepHdr), cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_near_sealed_pin, (size_t) std::max<int32_t>(near_pages, 1) * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_far_valid_fp_pin, (size_t) std::max<int32_t>(far_pages, 1) * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_far_valid_lp_pin, (size_t) std::max<int32_t>(far_pages, 1) * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_hit_counts_pin, (size_t) max_pages * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &h_lrfu_pin, (size_t) max_pages * 4, cudaHostAllocPortable) == cudaSuccess &&
            cudaEventCreateWithFlags(&meta_list_ev, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&hit_readback_ev, cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; pin_ok && i < kStage; ++i) {
            pin_ok = cudaEventCreateWithFlags(&stage_meta_ev[i], cudaEventDisableTiming) == cudaSuccess;
        }
        if (!pin_ok) {
            cudaGetLastError();
            err = "out of pinned host memory for KVMem staging ring";
            return false;
        }
        std::memset(h_hit_counts_pin, 0, (size_t) max_pages * 4);
        std::memset(h_lrfu_pin, 0, (size_t) max_pages * 4);
    }
    return true;
}

KvPager::~KvPager() {
    if (stats_enabled && stat_steps > 0) {
        const double avg_sel = (double) stat_sel_sum / (double) stat_steps;
        const double avg_miss = (double) stat_miss_sum / (double) stat_steps;
        const double hit_pct = stat_sel_sum > 0 ? 100.0 * (1.0 - (double) stat_miss_sum / (double) stat_sel_sum) : 100.0;
        basalt::log::info("basalt museglimmer", "KVMem v2 sticky stats: steps=%llu avg_sel=%.1f avg_miss=%.1f sticky_hit=%.1f%%",
                          (unsigned long long) stat_steps, avg_sel, avg_miss, hit_pct);
    }
    free_all_far_chunks(nullptr);
    if (d_far_chunk_ptrs) cudaFree(d_far_chunk_ptrs);
    if (d_page_table) cudaFree(d_page_table);
    if (d_bbox_k) cudaFree(d_bbox_k);
    if (d_hdr) cudaFree(d_hdr);
    if (d_layer_hdr) cudaFree(d_layer_hdr);
    if (d_near_sealed_pp) cudaFree(d_near_sealed_pp);
    if (d_far_valid_fp) cudaFree(d_far_valid_fp);
    if (d_far_valid_lp) cudaFree(d_far_valid_lp);
    if (d_lrfu_score) cudaFree(d_lrfu_score);
    if (d_hit_counts) cudaFree(d_hit_counts);
    if (d_head_max_ord) cudaFree(d_head_max_ord);
    if (d_route_subbox) cudaFree(d_route_subbox);
    if (d_route_scores) cudaFree(d_route_scores);
    if (d_lp_scores) cudaFree(d_lp_scores);
    if (d_cached_fp) cudaFree(d_cached_fp);
    if (d_cached_age) cudaFree(d_cached_age);
    if (d_active_slots) cudaFree(d_active_slots);
    if (d_gather_src_fp) cudaFree(d_gather_src_fp);
    if (d_gather_dst_slot) cudaFree(d_gather_dst_slot);
    for (int i = 0; i < kStage; ++i)
        if (stage_meta_ev[i]) cudaEventDestroy(stage_meta_ev[i]);
    if (meta_list_ev) cudaEventDestroy(meta_list_ev);
    if (hit_readback_ev) cudaEventDestroy(hit_readback_ev);
    if (h_hdr_ring) cudaFreeHost(h_hdr_ring);
    if (h_near_sealed_pin) cudaFreeHost(h_near_sealed_pin);
    if (h_far_valid_fp_pin) cudaFreeHost(h_far_valid_fp_pin);
    if (h_far_valid_lp_pin) cudaFreeHost(h_far_valid_lp_pin);
    if (h_hit_counts_pin) cudaFreeHost(h_hit_counts_pin);
    if (h_lrfu_pin) cudaFreeHost(h_lrfu_pin);
}

void KvPager::invalidate_sticky_all(cudaStream_t st) {
    if (!kvmem || !d_cached_fp) return;
    const size_t bytes = (size_t) pl.n_layers * (size_t) far_budget_pages * 4;
    cudaMemsetAsync(d_cached_fp, 0xff, bytes, st);
    if (d_cached_age) cudaMemsetAsync(d_cached_age, 0, bytes, st);
}

void KvPager::invalidate_sticky_layers(int n_layers, cudaStream_t st) {
    if (!kvmem || !d_cached_fp || n_layers <= 0) return;
    const int n = std::min(n_layers, pl.n_layers);
    const size_t bytes = (size_t) n * (size_t) far_budget_pages * 4;
    cudaMemsetAsync(d_cached_fp, 0xff, bytes, st);
    if (d_cached_age) cudaMemsetAsync(d_cached_age, 0, bytes, st);
}

void KvPager::invalidate_sticky_fp(int32_t fp0, int32_t fp1, cudaStream_t st) {
    if (!kvmem || !d_cached_fp) return;
    kvmem_invalidate_fp(d_cached_fp, pl.n_layers * far_budget_pages, fp0, fp1, st);
}

void KvPager::record_stats_if_enabled(int64_t pos) {
    if (!kvmem || !stats_enabled || !d_layer_hdr) return;
    KvMemLayerHdr lh[kMaxGlobalLayers]{};
    if (cudaMemcpy(lh, d_layer_hdr, (size_t) pl.n_layers * sizeof(KvMemLayerHdr), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    uint64_t sel = 0, miss = 0;
    for (int i = 0; i < pl.n_layers; ++i) {
        sel += (uint64_t) std::max<int32_t>(0, lh[i].select_pages);
        miss += (uint64_t) std::max<int32_t>(0, lh[i].n_miss);
    }
    if (sel == 0) return;
    ++stat_steps;
    stat_sel_sum += sel;
    stat_miss_sum += miss;
    if (stat_steps <= 5 || (stat_steps & 7u) == 0) {
        const double hit_pct = 100.0 * (1.0 - (double) miss / (double) sel);
        basalt::log::info("basalt museglimmer", "[kvmem-stats] step=%llu pos=%lld avg_sel=%.1f avg_miss=%.1f hit=%.1f%%",
                          (unsigned long long) stat_steps, (long long) pos,
                          (double) sel / (double) pl.n_layers, (double) miss / (double) pl.n_layers, hit_pct);
    }
}

void KvPager::ensure_far_chunk(int cid, cudaStream_t st) {
    if (cid < 0 || cid >= kMaxFarChunks) throw std::runtime_error("museglimmer kv_pager: far chunk index out of range");
    if (far_chunks[cid].host != nullptr) return;
    const int64_t total_far_cells = (int64_t) far_pages * kKvPageCells;
    const int64_t rem = total_far_cells - (int64_t) cid * kFarChunkCells;
    const int64_t chunk_cells = std::min<int64_t>(kFarChunkCells, std::max<int64_t>(kKvPageCells, rem));
    const size_t layer_bytes = (size_t) chunk_cells * (size_t) pl.far_cs;
    const size_t total_bytes = (size_t) pl.n_layers * 2 * layer_bytes;
    void* host = nullptr;
    void* dp = nullptr;
    if (cudaHostAlloc(&host, total_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&dp, host, 0) != cudaSuccess) {
        if (host) cudaFreeHost(host);
        cudaGetLastError();
        throw std::runtime_error("out of pinned host memory for lazy far-KV chunk #" + std::to_string(cid) +
                                 " (" + std::to_string(total_bytes >> 20) + " MiB)");
    }
    far_chunks[cid].host = host;
    far_chunks[cid].dev = static_cast<uint8_t*>(dp);
    far_chunks[cid].cells = chunk_cells;
    uint8_t* hp = static_cast<uint8_t*>(host);
    uint8_t* dv = static_cast<uint8_t*>(dp);
    for (int gi = 0; gi < pl.n_layers; ++gi) {
        h_host_chunk_ptrs[chunk_tab_off(gi, 0) + (size_t) cid] = hp;
        h_dev_chunk_ptrs[chunk_tab_off(gi, 0) + (size_t) cid] = dv;
        hp += layer_bytes;
        dv += layer_bytes;
        h_host_chunk_ptrs[chunk_tab_off(gi, 1) + (size_t) cid] = hp;
        h_dev_chunk_ptrs[chunk_tab_off(gi, 1) + (size_t) cid] = dv;
        hp += layer_bytes;
        dv += layer_bytes;
    }
    cudaMemcpyAsync(d_far_chunk_ptrs, h_dev_chunk_ptrs.data(), h_dev_chunk_ptrs.size() * sizeof(uint8_t*),
                    cudaMemcpyHostToDevice, st);
    basalt::log::info("basalt museglimmer", "lazy far-KV chunk #%d allocated: %lld cells (%.1f MiB pinned)",
                      cid, (long long) chunk_cells, (double) total_bytes / 1048576.0);
}

void KvPager::free_all_far_chunks(cudaStream_t st) {
    int n_freed = 0;
    for (int cid = 0; cid < kMaxFarChunks; ++cid)
        if (far_chunks[cid].host) ++n_freed;
    if (n_freed == 0) return;
    if (st) cudaStreamSynchronize(st);
    for (int cid = 0; cid < kMaxFarChunks; ++cid) {
        if (far_chunks[cid].host) {
            cudaFreeHost(far_chunks[cid].host);
            far_chunks[cid] = FarChunk{};
        }
    }
    std::fill(h_host_chunk_ptrs.begin(), h_host_chunk_ptrs.end(), nullptr);
    std::fill(h_dev_chunk_ptrs.begin(), h_dev_chunk_ptrs.end(), nullptr);
    if (st && d_far_chunk_ptrs) {
        cudaMemsetAsync(d_far_chunk_ptrs, 0, h_dev_chunk_ptrs.size() * sizeof(uint8_t*), st);
    }
    basalt::log::info("basalt museglimmer", "lazy far-KV reclaimed all %d chunk(s) to OS", n_freed);
}

void KvPager::reclaim_unused_far_chunks(cudaStream_t st) {
    int max_cid = -1;
    for (int32_t fp = 0; fp < far_pages; ++fp) {
        if (far_to_logical[(size_t) fp] >= 0) {
            const int cid = fp >> kFarChunkPageShift;
            if (cid > max_cid) max_cid = cid;
        }
    }
    const int keep_max = max_cid < 0 ? -1 : (max_cid + 1);   // 1-chunk hysteresis when non-empty
    int n_freed = 0;
    for (int cid = keep_max + 1; cid < kMaxFarChunks; ++cid)
        if (far_chunks[cid].host) ++n_freed;
    if (n_freed == 0) return;
    if (st) cudaStreamSynchronize(st);
    for (int cid = keep_max + 1; cid < kMaxFarChunks; ++cid) {
        if (!far_chunks[cid].host) continue;
        cudaFreeHost(far_chunks[cid].host);
        far_chunks[cid] = FarChunk{};
        for (int gi = 0; gi < pl.n_layers; ++gi) {
            h_host_chunk_ptrs[chunk_tab_off(gi, 0) + (size_t) cid] = nullptr;
            h_dev_chunk_ptrs[chunk_tab_off(gi, 0) + (size_t) cid] = nullptr;
            h_host_chunk_ptrs[chunk_tab_off(gi, 1) + (size_t) cid] = nullptr;
            h_dev_chunk_ptrs[chunk_tab_off(gi, 1) + (size_t) cid] = nullptr;
        }
    }
    if (st && d_far_chunk_ptrs) {
        cudaMemcpyAsync(d_far_chunk_ptrs, h_dev_chunk_ptrs.data(), h_dev_chunk_ptrs.size() * sizeof(uint8_t*),
                        cudaMemcpyHostToDevice, st);
    }
    basalt::log::info("basalt museglimmer", "lazy far-KV trimmed %d unused chunk(s) (max_active_cid=%d)", n_freed, max_cid);
}

void KvPager::reset(cudaStream_t st) {
    std::fill(h_page_table.begin(), h_page_table.end(), kPageInvalid);
    std::fill(near_to_logical.begin(), near_to_logical.end(), -1);
    std::fill(far_to_logical.begin(), far_to_logical.end(), -1);
    std::fill(lrfu_score.begin(), lrfu_score.end(), 0.0f);
    std::fill(last_touch.begin(), last_touch.end(), 0);
    touch_clock = 0;
    sealed_pages = 0;
    last_meta_w0_page = -1;
    ++meta_version;
    decode_windows = 0;
    hit_readback_pending = false;
    if (kvmem) {
        cudaMemsetAsync(d_lrfu_score, 0, (size_t) max_pages * 4, st);
        cudaMemsetAsync(d_hit_counts, 0, (size_t) max_pages * 4, st);
        invalidate_sticky_all(st);
    }
    dirty = true;
    sync_table(st);
    free_all_far_chunks(st);
}

void KvPager::trim(int64_t positions, cudaStream_t st) {
    if (positions <= 0) {
        reset(st);
        return;
    }
    const int32_t keep_pages = (int32_t) ((positions + kKvPageMask) / kKvPageCells);
    bool changed = false;
    for (int32_t lp = keep_pages; lp < max_pages; ++lp) {
        const uint32_t entry = h_page_table[(size_t) lp];
        if (entry == kPageInvalid) continue;
        const int32_t slot = (int32_t) (entry & 0x7fffffffu);
        if (entry & kPageInFar) {
            if (slot >= 0 && slot < far_pages && far_to_logical[(size_t) slot] == lp) far_to_logical[(size_t) slot] = -1;
        } else {
            if (slot >= 0 && slot < near_pages && near_to_logical[(size_t) slot] == lp) near_to_logical[(size_t) slot] = -1;
        }
        h_page_table[(size_t) lp] = kPageInvalid;
        lrfu_score[(size_t) lp] = 0.0f;
        last_touch[(size_t) lp] = 0;
        changed = true;
    }
    const int32_t full_sealed = (int32_t) (positions >> kKvPageShift);
    if (sealed_pages > full_sealed) sealed_pages = full_sealed;
    if (changed) {
        hit_readback_pending = false;
        dirty = true;
        ++meta_version;
        invalidate_sticky_all(st);
        sync_table(st);
        reclaim_unused_far_chunks(st);
    }
}

int32_t KvPager::alloc_free_far() const {
    for (int32_t fp = 0; fp < far_pages; ++fp)
        if (far_to_logical[(size_t) fp] < 0) return fp;
    return -1;
}

int32_t KvPager::pick_near_victim(int32_t protect_lo, int32_t protect_hi, int32_t w_lo, int32_t w_hi) const {
    int32_t best = -1;
    float best_score = 1e30f;
    uint64_t best_touch = UINT64_MAX;
    for (int32_t pp = 0; pp < near_pages; ++pp) {
        const int32_t lp = near_to_logical[(size_t) pp];
        if (lp < 0) return pp;
        if (lp < sink_pages) continue;
        if (lp >= protect_lo && lp <= protect_hi) continue;
        if (lp >= w_lo && lp <= w_hi) continue;
        const float sc = lrfu_score[(size_t) lp];
        const uint64_t tc = last_touch[(size_t) lp];
        if (best < 0 || sc < best_score || (sc == best_score && tc < best_touch)) {
            best = pp;
            best_score = sc;
            best_touch = tc;
        }
    }
    if (best >= 0) return best;
    // Fallback if sink+recent covers everything except write window: pick oldest outside [w_lo, w_hi]
    for (int32_t pp = 0; pp < near_pages; ++pp) {
        const int32_t lp = near_to_logical[(size_t) pp];
        if (lp >= w_lo && lp <= w_hi) continue;
        const uint64_t tc = last_touch[(size_t) lp];
        if (best < 0 || tc < best_touch) {
            best = pp;
            best_touch = tc;
        }
    }
    return best;
}

void KvPager::prepare_write(int64_t pos_begin, int64_t pos_end, cudaStream_t st, bool skip_sticky_inv) {
    if (pos_end <= pos_begin) return;
    const int32_t w_lo = (int32_t) (pos_begin >> kKvPageShift);
    const int32_t w_hi = (int32_t) ((pos_end - 1) >> kKvPageShift);
    if (w_hi >= max_pages) throw std::runtime_error("museglimmer kv_pager: write past max_pages");
    // Seal-Before-Evict: ensure all committed pages before w_lo are sealed in VRAM before any eviction to far RAM.
    if (kvmem && sealed_pages < w_lo) {
        seal_committed((int64_t) w_lo << kKvPageShift, st);
    }
    const int32_t protect_lo = std::max<int32_t>(0, w_hi - recent_pages + 1);
    const int32_t protect_hi = w_hi;
    for (int32_t lp = w_lo; lp <= w_hi; ++lp) {
        const uint32_t entry = h_page_table[(size_t) lp];
        if (entry == kPageInvalid) {
            int32_t pp = -1;
            for (int32_t i = 0; i < near_pages; ++i) {
                if (near_to_logical[(size_t) i] < 0) {
                    pp = i;
                    break;
                }
            }
            if (pp < 0) {
                pp = pick_near_victim(protect_lo, protect_hi, w_lo, w_hi);
                const int32_t fp = alloc_free_far();
                if (pp < 0 || fp < 0) throw std::runtime_error("museglimmer kv_pager: out of physical pages");
                ensure_far_chunk(fp >> kFarChunkPageShift, st);
                const int32_t lp_v = near_to_logical[(size_t) pp];
                copy_page_near_to_far(pl, pp, fp, st);
                if (!skip_sticky_inv) invalidate_sticky_fp(fp, -1, st);
                h_page_table[(size_t) lp_v] = kPageInFar | (uint32_t) fp;
                far_to_logical[(size_t) fp] = lp_v;
                near_to_logical[(size_t) pp] = -1;
            }
            h_page_table[(size_t) lp] = (uint32_t) pp;
            near_to_logical[(size_t) pp] = lp;
            dirty = true;
        } else if (entry & kPageInFar) {
            const int32_t fp = (int32_t) (entry & 0x7fffffffu);
            int32_t pp = -1;
            for (int32_t i = 0; i < near_pages; ++i) {
                if (near_to_logical[(size_t) i] < 0) {
                    pp = i;
                    break;
                }
            }
            if (pp >= 0) {
                copy_page_far_to_near(pl, fp, pp, st);
                if (!skip_sticky_inv) invalidate_sticky_fp(fp, -1, st);
                far_to_logical[(size_t) fp] = -1;
                near_to_logical[(size_t) pp] = lp;
                h_page_table[(size_t) lp] = (uint32_t) pp;
            } else {
                pp = pick_near_victim(protect_lo, protect_hi, w_lo, w_hi);
                if (pp < 0) throw std::runtime_error("museglimmer kv_pager: no victim page for promotion");
                const int32_t lp_v = near_to_logical[(size_t) pp];
                swap_pages_near_far(pl, pp, fp, st);
                if (!skip_sticky_inv) invalidate_sticky_fp(fp, -1, st);
                near_to_logical[(size_t) pp] = lp;
                far_to_logical[(size_t) fp] = lp_v;
                h_page_table[(size_t) lp] = (uint32_t) pp;
                h_page_table[(size_t) lp_v] = kPageInFar | (uint32_t) fp;
            }
            dirty = true;
        }
        last_touch[(size_t) lp] = ++touch_clock;
    }
    if (dirty) {
        ++meta_version;
        sync_table(st);
    }
}

void KvPager::seal_committed(int64_t committed_pos, cudaStream_t st) {
    if (!kvmem) return;
    const int32_t target = (int32_t) (committed_pos >> kKvPageShift);
    if (target <= sealed_pages) return;
    if (dirty) sync_table(st);
    seal_pages_bbox_k(pl, d_page_table, kv_type, n_kv, d_bbox_k, max_pages, sealed_pages, target, st);
    sealed_pages = target;
    ++meta_version;
}

void KvPager::stage_step_meta(int64_t w0, int64_t max_pos, cudaStream_t st) {
    if (!kvmem) return;
    const int32_t w0_page = (int32_t) (w0 >> kKvPageShift);
    const int32_t hi_page = (int32_t) (max_pos >> kKvPageShift);
    if (w0_page != last_meta_w0_page || uploaded_meta_version != meta_version) {
        h_near_sealed_pp.clear();
        h_far_valid_fp.clear();
        h_far_valid_lp.clear();
        for (int32_t lp = 0; lp < w0_page; ++lp) {
            const uint32_t entry = h_page_table[(size_t) lp];
            if (entry == kPageInvalid) continue;
            const int32_t slot = (int32_t) (entry & 0x7fffffffu);
            if (entry & kPageInFar) {
                h_far_valid_fp.push_back(slot);
                h_far_valid_lp.push_back(lp);
            } else {
                h_near_sealed_pp.push_back(slot);
            }
        }
        core::window_sync::host_sync(meta_list_ev);
        if (!h_near_sealed_pp.empty()) {
            const size_t bytes = h_near_sealed_pp.size() * 4;
            std::memcpy(h_near_sealed_pin, h_near_sealed_pp.data(), bytes);
            cudaMemcpyAsync(d_near_sealed_pp, h_near_sealed_pin, bytes, cudaMemcpyHostToDevice, st);
        }
        if (!h_far_valid_fp.empty()) {
            const size_t bytes = h_far_valid_fp.size() * 4;
            std::memcpy(h_far_valid_fp_pin, h_far_valid_fp.data(), bytes);
            std::memcpy(h_far_valid_lp_pin, h_far_valid_lp.data(), bytes);
            cudaMemcpyAsync(d_far_valid_fp, h_far_valid_fp_pin, bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_far_valid_lp, h_far_valid_lp_pin, bytes, cudaMemcpyHostToDevice, st);
        }
        cudaEventRecord(meta_list_ev, st);
        last_meta_w0_page = w0_page;
        uploaded_meta_version = meta_version;
    }
    const int slot = (int) (stage_meta_n++ % kStage);
    core::window_sync::host_sync(stage_meta_ev[slot]);
    KvMemStepHdr& hdr = h_hdr_ring[slot];
    hdr = KvMemStepHdr{};
    hdr.w0_page = w0_page;
    hdr.n_near_sealed = (int32_t) h_near_sealed_pp.size();
    hdr.n_tail_pages = std::min<int32_t>(4, std::max<int32_t>(1, hi_page - w0_page + 1));
    for (int32_t i = 0; i < hdr.n_tail_pages; ++i) {
        const int32_t lp = w0_page + i;
        hdr.tail_lp[i] = lp;
        const uint32_t entry = h_page_table[(size_t) lp];
        hdr.tail_pp[i] = (int32_t) (entry & 0x7fffffffu);
    }
    hdr.n_far_sealed = (int32_t) h_far_valid_fp.size();
    hdr.select_pages = std::min<int32_t>(hdr.n_far_sealed, far_budget_pages);
    const int32_t near_total_pages = hdr.n_near_sealed + hdr.n_tail_pages;
    hdr.near_chunks = std::min<int32_t>(kKvMemNearChunks, std::max<int32_t>(1, near_total_pages * 4));
    hdr.far_chunks = hdr.select_pages > 0 ? std::min<int32_t>(kKvMemNearChunks, hdr.select_pages * 4) : 0;
    cudaMemcpyAsync(d_hdr, &hdr, sizeof(hdr), cudaMemcpyHostToDevice, st);
    cudaEventRecord(stage_meta_ev[slot], st);
}

void KvPager::maybe_promote(int64_t cur_pos, cudaStream_t st) {
    if (!kvmem) return;
    if ((++decode_windows & 15u) != 0) return;
    if (sealed_pages <= near_pages) return;
    if (hit_readback_pending) {
        if (cudaEventQuery(hit_readback_ev) != cudaSuccess) return;
        hit_readback_pending = false;
        for (int32_t lp = 0; lp < sealed_pages; ++lp) {
            lrfu_score[(size_t) lp] = lrfu_score[(size_t) lp] * 0.90f + (float) h_hit_counts_pin[lp];
        }
        const int32_t cur_page = (int32_t) (cur_pos >> kKvPageShift);
        const int32_t protect_lo = std::max<int32_t>(0, cur_page - recent_pages + 1);
        for (int sw = 0; sw < 2; ++sw) {
            int32_t hot_fp = -1, hot_lp = -1;
            float hot_sc = -1.f;
            for (int32_t fp = 0; fp < far_pages; ++fp) {
                const int32_t lp = far_to_logical[(size_t) fp];
                if (lp < 0 || lp >= sealed_pages) continue;
                const float sc = lrfu_score[(size_t) lp];
                if (sc > hot_sc) {
                    hot_sc = sc;
                    hot_fp = fp;
                    hot_lp = lp;
                }
            }
            int32_t cold_pp = -1, cold_lp = -1;
            float cold_sc = 1e30f;
            for (int32_t pp = 0; pp < near_pages; ++pp) {
                const int32_t lp = near_to_logical[(size_t) pp];
                if (lp < 0 || lp >= sealed_pages) continue;
                if (lp < sink_pages || lp >= protect_lo) continue;
                const float sc = lrfu_score[(size_t) lp];
                if (sc < cold_sc) {
                    cold_sc = sc;
                    cold_pp = pp;
                    cold_lp = lp;
                }
            }
            if (hot_fp < 0 || cold_pp < 0) break;
            if (hot_sc <= cold_sc * 1.25f + 1.0f) break;
            swap_pages_near_far(pl, cold_pp, hot_fp, st);
            invalidate_sticky_fp(hot_fp, -1, st);
            near_to_logical[(size_t) cold_pp] = hot_lp;
            far_to_logical[(size_t) hot_fp] = cold_lp;
            h_page_table[(size_t) hot_lp] = (uint32_t) cold_pp;
            h_page_table[(size_t) cold_lp] = kPageInFar | (uint32_t) hot_fp;
            dirty = true;
            ++meta_version;
        }
        std::memcpy(h_lrfu_pin, lrfu_score.data(), (size_t) max_pages * 4);
        cudaMemcpyAsync(d_lrfu_score, h_lrfu_pin, (size_t) max_pages * 4, cudaMemcpyHostToDevice, st);
        if (dirty) sync_table(st);
    }
    cudaMemcpyAsync(h_hit_counts_pin, d_hit_counts, (size_t) max_pages * 4, cudaMemcpyDeviceToHost, st);
    cudaMemsetAsync(d_hit_counts, 0, (size_t) max_pages * 4, st);
    cudaEventRecord(hit_readback_ev, st);
    hit_readback_pending = true;
}

void KvPager::reset_linear(int64_t positions, cudaStream_t st) {
    std::fill(h_page_table.begin(), h_page_table.end(), kPageInvalid);
    std::fill(near_to_logical.begin(), near_to_logical.end(), -1);
    std::fill(far_to_logical.begin(), far_to_logical.end(), -1);
    std::fill(lrfu_score.begin(), lrfu_score.end(), 0.0f);
    std::fill(last_touch.begin(), last_touch.end(), 0);
    touch_clock = 0;
    const int32_t n_pages = (int32_t) ((positions + kKvPageMask) / kKvPageCells);
    for (int32_t lp = 0; lp < n_pages; ++lp) {
        if (lp < near_pages) {
            h_page_table[(size_t) lp] = (uint32_t) lp;
            near_to_logical[(size_t) lp] = lp;
        } else {
            const int32_t fp = lp - near_pages;
            ensure_far_chunk(fp >> kFarChunkPageShift, st);
            h_page_table[(size_t) lp] = kPageInFar | (uint32_t) fp;
            far_to_logical[(size_t) fp] = lp;
        }
        last_touch[(size_t) lp] = ++touch_clock;
    }
    sealed_pages = 0;
    last_meta_w0_page = -1;
    ++meta_version;
    invalidate_sticky_all(st);
    dirty = true;
    sync_table(st);
    reclaim_unused_far_chunks(st);
}

void KvPager::sync_table(cudaStream_t st) {
    if (!dirty || !d_page_table) return;
    cudaMemcpyAsync(d_page_table, h_page_table.data(), (size_t) max_pages * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    dirty = false;
}

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cut().cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        for (int l = m_.cut().begin(card); l < m_.cut().end(card); ++l)
            if (g_.swa[(size_t) l]) {
                // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
                // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
                // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
                // KV pool): the same two runs hold every window layer's cells.
                const SegKv& c = caches_[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    draft_reset(pos);   // the drafter's rings are not part of a checkpoint: its context starts again here
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    cudaStreamSynchronize(stream_);
    if (!split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    kv.clear();
    int gi = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const int cur_gi = gi++;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const SegKv& c = caches_[(size_t) l];
        const int64_t cs = c.cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, const void* far_dev, int is_v, core::ConversationBuffer& to) {
            if (pager_) {
                const int32_t n_pages = (int32_t) ((positions + kKvPageMask) / kKvPageCells);
                for (int32_t lp = 0; lp < n_pages; ++lp) {
                    const int64_t c0 = (int64_t) lp * kKvPageCells;
                    const int64_t cnt = std::min<int64_t>(kKvPageCells, positions - c0);
                    const uint32_t entry = pager_->h_page_table[(size_t) lp];
                    const bool in_far = (entry & kPageInFar) != 0;
                    const int32_t slot = (int32_t) (entry & 0x7fffffffu);
                    const size_t off_bytes = (size_t) c0 * row;
                    const size_t len_bytes = (size_t) cnt * row;
                    if (in_far) {
                        const int cid = slot >> kFarChunkPageShift;
                        const int64_t cell_in_chunk = (int64_t) (slot & kFarChunkPageMask) * kKvPageCells;
                        const uint8_t* hbase = pager_->h_host_chunk_ptrs[pager_->chunk_tab_off(cur_gi, is_v) + (size_t) cid];
                        const bool ok = to.visit(off_bytes, len_bytes, [&](uint8_t* p, size_t n, size_t at) {
                            const size_t rel = at - off_bytes;
                            std::memcpy(p, hbase + (size_t) cell_in_chunk * row + rel, n);
                            return true;
                        });
                        if (!ok) return false;
                    } else {
                        const int64_t p0 = (int64_t) slot * kKvPageCells;
                        const bool ok = to.visit(off_bytes, len_bytes, [&](uint8_t* p, size_t n, size_t at) {
                            const size_t rel = at - off_bytes;
                            return core::cells_copy(p, const_cast<uint8_t*>(static_cast<const uint8_t*>(dev)),
                                                    (size_t) p0 * row + rel, n, row, cs, true);
                        });
                        if (!ok) return false;
                    }
                }
                return true;
            }
            const int64_t near_n = c.kv_near > 0 ? std::min(positions, c.kv_near) : positions;
            const size_t near_bytes = (size_t) near_n * row;
            bool ok_near = near_bytes == 0 || to.visit(0, near_bytes, [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
            if (!ok_near) return false;
            if (near_bytes >= run) return true;
            return to.visit(near_bytes, run - near_bytes, [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) far_dev, at - near_bytes, n, row, c.far_cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
        if (!down(c.k, c.far_k, 0, k.k) || !down(c.v, c.far_v, 1, k.v))
            return {model::Status::Error, "museglimmer: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cudaStreamSynchronize(stream_);
    if (pager_) pager_->reset_linear(positions, stream_);
    draft_reset(positions);
    if (!split_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
        const SegKv& c = caches_[(size_t) l];
        const int64_t cs = c.cs;
        const size_t row = cell_bytes();
        const int64_t near_n = c.kv_near > 0 ? std::min(positions, c.kv_near) : positions;
        const size_t near_bytes = (size_t) near_n * row;
        const auto up = [&](void* dev, void* far_dev, int is_v, const core::ConversationBuffer& from) {
            bool ok_near = near_bytes == 0 || from.visit(0, near_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
            if (!ok_near) return false;
            if (near_bytes >= run) return true;
            if (pager_) {
                const size_t chunk_bytes = (size_t) kFarChunkCells * row;
                return from.visit(near_bytes, run - near_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                    size_t far_off = at - near_bytes;
                    size_t done = 0;
                    while (done < n) {
                        const int cid = (int) (far_off / chunk_bytes);
                        const size_t in_chunk = far_off % chunk_bytes;
                        const size_t take = std::min(n - done, chunk_bytes - in_chunk);
                        uint8_t* hbase = pager_->h_host_chunk_ptrs[pager_->chunk_tab_off((int) i, is_v) + (size_t) cid];
                        std::memcpy(hbase + in_chunk, p + done, take);
                        far_off += take;
                        done += take;
                    }
                    return true;
                });
            }
            return from.visit(near_bytes, run - near_bytes, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) far_dev, at - near_bytes, n, row, c.far_cs, false);
            });
        };
        const core::OnDevice on(m_.device_of(m_.card_of(l)));
        if (!up(c.k, c.far_k, 0, kv[i].k) || !up(c.v, c.far_v, 1, kv[i].v))
            return {model::Status::Error, "museglimmer: writing a cache back failed"};
        ++i;
    }
    if (pager_) pager_->seal_committed(positions, stream_);
    if (g_.hierarchical) m_.hierarchy().rebuild(positions, stream_);
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (vision_spilled_) {
        if (model::Result r = restore_kv_after_vision(); !r.ok()) return r;
    }
    // With --kv-pager, logical pages may map to any physical slot in [0, near_pages); back the full near pool whenever non-empty.
    const int64_t vram_pos = (pager_ && positions > 0) ? m_.kv_resident() : std::min<int64_t>(positions, m_.kv_resident());
    for (int c = 0; c < m_.cut().cards(); ++c) {   // each card's layers from its own pool
        bool refused = false;
        std::string err;
        const core::OnDevice on(m_.device_of(c));
        if (!pooled_[(size_t) c].back(vram_pos, m_.kv_pool(c), m_.clear_stream(c), refused, err))
            return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        split_sync();
        graphs_.clear();
        direct_.clear();
        split_graphs_.clear();
        draft_reset(0);   // the drafter's rings go with the fixed region
    }
    // Keep the full near pool mapped on partial trim when paged so surviving logical pages at arbitrary physical slots stay valid.
    const int64_t vram_pos = (pager_ && positions > 0) ? m_.kv_resident() : std::min<int64_t>(positions, m_.kv_resident());
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(vram_pos, m_.kv_pool(c));
    }
    if (positions <= 0 && vision_spilled_) {
        vision_spilled_ = false;
        std::vector<uint8_t>().swap(vision_spill_);
    }
    if (pager_) pager_->trim(positions, stream_);
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, backing = 0;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        backing += pooled_[(size_t) c].backing();
    }
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)", (double) free / 1048576.0,
                  (double) budget / 1048576.0, (long long) pooled_[0].backed(), (double) backing / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_.empty() || pooled_[0].empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.kv_resident());
    std::vector<core::KvCardNeed> cards;
    cards.reserve((size_t) m_.cut().cards());
    for (int c = 0; c < m_.cut().cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pooled_[(size_t) c];
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards.push_back({want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->pooled_[(size_t) c].pool_held()});
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c) v.push_back({m_.device_of(c), pooled_[(size_t) c].backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cut().cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes()) v.push_back({m_.device_of(c), held});
    return v;
}

}  // namespace basalt::models::museglimmer
