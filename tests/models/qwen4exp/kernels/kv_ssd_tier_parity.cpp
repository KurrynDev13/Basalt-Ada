// tests/models/qwen4exp/kernels/kv_ssd_tier_parity.cpp - CUDA-graph 3-tier KV (L1 VRAM + L2 RAM + L3 io_uring SSD) parity test.
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/kv_ssd_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

struct Pools {
    k::KvHostPools p{};
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt) {
        const size_t rows = static_cast<size_t>(pages) * static_cast<size_t>(s.n_head_kv) *
                            static_cast<size_t>(s.page_size);
        if (fmt == k::kKvHybrid) {
            p.k_q = dalloc<int8_t>(rows * static_cast<size_t>(s.head_dim));
            p.k_scale = dalloc<uint16_t>(rows * 4);
            p.v_q4 = dalloc<uint8_t>(rows * k::kv_q4_bytes_per_head(static_cast<int>(s.head_dim)));
        } else {
            p.k_q = dalloc<int8_t>(rows * static_cast<size_t>(s.head_dim));
            p.v_q = dalloc<int8_t>(rows * static_cast<size_t>(s.head_dim));
            p.k_scale = dalloc<uint16_t>(rows * 4);
            p.v_scale = dalloc<uint16_t>(rows * 4);
        }
    }
    void free_all() {
        if (p.k_q) cudaFree(p.k_q);
        if (p.v_q) cudaFree(p.v_q);
        if (p.k_scale) cudaFree(p.k_scale);
        if (p.v_scale) cudaFree(p.v_scale);
        if (p.v_q4) cudaFree(p.v_q4);
        p = {};
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.k_q = p.k_q;
        a.v_q = p.v_q;
        a.k_scale = p.k_scale;
        a.v_scale = p.v_scale;
        a.v_q4 = p.v_q4;
        a.page_table = table;
        return a;
    }
};

void append_cell(const Pools& pl, const int32_t* table, const int32_t* step, const float* kc, const float* vc,
                 const k::QsaShapes& s, int fmt, const k::KvHostPools* host) {
    if (fmt == k::kKvHybrid) {
        const k::KvHostPools hk = host ? k::kv_hybrid_k_host(*host) : k::KvHostPools{};
        const k::KvHostPools hv = host ? k::kv_hybrid_v_host(*host) : k::KvHostPools{};
        k::kv_append_q8_step(pl.p.k_q, pl.p.k_q, pl.p.k_scale, pl.p.k_scale, table, step, kc, kc, s, nullptr,
                             host ? &hk : nullptr);
        k::kv_append_q4_step(pl.p.v_q4, pl.p.v_q4, table, step, vc, vc, s, nullptr, host ? &hv : nullptr);
    } else {
        k::kv_append_q8_step(pl.p.k_q, pl.p.v_q, pl.p.k_scale, pl.p.v_scale, table, step, kc, vc, s, nullptr, host);
    }
}

std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back(static_cast<int32_t>(c));
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1);
    while (static_cast<int64_t>(blocks.size()) < want_full + (part ? 1 : 0)) {
        blocks.insert(any(rng));
    }
    const int64_t partial_block = part ? *std::next(blocks.begin(), static_cast<long>(rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = (b == partial_block) ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back(static_cast<int32_t>(b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back(static_cast<int32_t>(c));
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool compare_dev_buffers(const void* a, const void* b, size_t bytes, const char* label) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    ck(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost), "cmp a");
    ck(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost), "cmp b");
    if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
        for (size_t i = 0; i < bytes; ++i) {
            if (ha[i] != hb[i]) {
                std::printf("FAIL %s differs at byte %zu (got %02x vs %02x)\n", label, i, hb[i], ha[i]);
                return false;
            }
        }
    }
    return true;
}

bool run_format(int fmt, const std::string& base_dir) {
    const char* name = (fmt == k::kKvHybrid) ? "k8v4" : "int8";
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192;          // > 4096 write-ring blocks (2x wrap) and > n_slots (L1 evicts)
    const int64_t N = n_blocks * s.page_size;
    const int64_t n_slots = 4352;           // >= NQ * 514 distinct blocks in 1 resolve call, < n_blocks
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;

    const std::string kv_path = base_dir + "/parity_" + name + ".kvssd";
    basalt::platform::remove_file(kv_path);

    Pools ref, slots, stage;
    ref.alloc(n_blocks, s, fmt);
    slots.alloc(n_slots, s, fmt);
    stage.alloc(n_blocks, s, fmt);

    int32_t* ident = dalloc<int32_t>(n_blocks);
    {
        std::vector<int32_t> t(n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[i] = static_cast<int32_t>(i);
        ck(cudaMemcpy(ident, t.data(), n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }

    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>(n_blocks);
    m.slot_block = dalloc<int32_t>(n_slots);
    m.slot_stamp = dalloc<int32_t>(n_slots);
    m.slot_ref = dalloc<int32_t>(n_slots);
    m.miss_block = dalloc<int32_t>(n_slots);
    m.miss_slot = dalloc<int32_t>(n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);

    k::KvSsdTier::Config cfg{};
    cfg.n_layers = 1;
    cfg.max_blocks = n_blocks;
    cfg.fmt = fmt;
    cfg.shapes = s;
    cfg.ram_bytes = 512ull * 4096ull;   // 2 MiB tiny L2 pool -> forces heavy L2->SSD evictions
    cfg.persistent_paths = {kv_path};
    cfg.truncate_persistent = true;
    cfg.allow_tmpfs = basalt::platform::kv_ssd_is_tmpfs(base_dir);

    k::KvSsdTier tier;
    std::string err;
    if (!tier.init(cfg, err)) {
        std::printf("FAIL %s tier.init: %s\n", name, err.c_str());
        return false;
    }
    const k::KvHostPools tier_host = tier.layer_host_pools(0);

    float* kc = dalloc<float>(H * D);
    float* vc = dalloc<float>(H * D);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>(NQ * k::kStepCount);
    int32_t* ids = dalloc<int32_t>(NQ * cap);
    float* q = dalloc<float>(NQ * NH * D);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(NQ * scr);
    float* out_ref = dalloc<float>(NQ * NH * D);
    float* out_ssd = dalloc<float>(NQ * NH * D);

    std::mt19937 rng(100 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hk(H * D), hv(H * D), hq(NQ * NH * D);

    // 1. Append all 5,120 blocks (20,480 cells) across prefill flush + decode L2/eviction ingest.
    int64_t next_ingest_blk = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (auto& x : hk) x = nd(rng) * ((pos % 19 == 0) ? 25.f : 1.f);
        for (auto& x : hv) x = nd(rng);
        const int32_t st[4] = {static_cast<int32_t>(pos), static_cast<int32_t>(pos + 1),
                               static_cast<int32_t>((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "kc");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "vc");
        if (fmt == k::kKvHybrid) k::fwht256_inplace_cuda(vc, H, nullptr);
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        append_cell(ref, ident, step, kc, vc, s, fmt, nullptr);
        append_cell(slots, m.page_table, step, kc, vc, s, fmt, &tier_host);

        if ((pos + 1) % s.page_size == 0) {
            const int64_t blk_done = (pos + 1) / s.page_size;
            if (blk_done == 1024 || (blk_done > 1024 && (blk_done - next_ingest_blk >= 32 || blk_done == n_blocks))) {
                ck(cudaDeviceSynchronize(), "pre-ingest sync");
                const bool flush = (blk_done == 1024);
                if (!tier.ingest_written_blocks(0, next_ingest_blk, blk_done, flush, err)) {
                    std::printf("FAIL %s ingest [%lld,%lld): %s\n", name, static_cast<long long>(next_ingest_blk),
                                static_cast<long long>(blk_done), err.c_str());
                    return false;
                }
                next_ingest_blk = blk_done;
            }
        }
    }

    // 2. Capture kv_ssd_resolve + attention inside a CUDA graph (fixed n_q = NQ, varying steps/ids buffers).
    cudaStream_t cap_stream = nullptr;
    ck(cudaStreamCreate(&cap_stream), "stream create");
    auto build_graph = [&](const k::KvSsdLayerView& lv, cudaGraph_t& g, cudaGraphExec_t& ge) {
        ck(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), "begin capture");
        k::kv_ssd_resolve(m, slots.attn(m.page_table), tier_host, fmt, lv, ids, steps, NQ, cap, s, cap_stream);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_ssd, NQ, cap_stream);
        ck(cudaStreamEndCapture(cap_stream, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate");
    };

    cudaGraph_t g1 = nullptr;
    cudaGraphExec_t ge1 = nullptr;
    build_graph(tier.layer_view(0), g1, ge1);
    tier.set_active(true);

    std::vector<float> a(NQ * NH * D), b2(NQ * NH * D);
    for (int batch = 0; batch < 40; ++batch) {
        std::vector<int32_t> hids(static_cast<size_t>(NQ * cap), 0), hst(NQ * 4, 0);
        for (int t = 0; t < NQ; ++t) {
            const int64_t p = N - NQ + t;
            const int64_t width = cap;
            const std::vector<int32_t> sel = selection(p + 1, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + static_cast<size_t>(t) * cap);
            hst[t * 4 + 0] = static_cast<int32_t>(p);
            hst[t * 4 + 1] = static_cast<int32_t>(p + 1);
            hst[t * 4 + 2] = static_cast<int32_t>((p + 1) / 4);
            hst[t * 4 + 3] = static_cast<int32_t>(width);
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");

        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, NQ, nullptr);
        ck(cudaDeviceSynchronize(), "ref attn");

        ck(cudaGraphLaunch(ge1, cap_stream), "graph launch");
        ck(cudaStreamSynchronize(cap_stream), "graph sync");

        if (k::kv_stream_counters(m).overflow) {
            std::printf("FAIL %s L1 map overflow at batch %d\n", name, batch);
            return false;
        }
        ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "copy ref");
        ck(cudaMemcpy(b2.data(), out_ssd, b2.size() * 4, cudaMemcpyDeviceToHost), "copy ssd");
        if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
            std::printf("FAIL %s live CUDA-graph decode mismatch at batch %d\n", name, batch);
            return false;
        }
    }
    tier.set_active(false);
    const k::KvSsdStats st1 = tier.stats();

    // 3. Flush dirty L2 blocks, close, and cold-reopen into a brand-new KvSsdTier (L1 empty + L2 empty).
    std::vector<uint16_t> saved_ks(static_cast<size_t>(n_blocks) * 32);
    std::vector<uint16_t> saved_vs(fmt == k::kKvHybrid ? 0 : static_cast<size_t>(n_blocks) * 32);
    if (!tier.save_scales(0, n_blocks, saved_ks.data(), fmt == k::kKvHybrid ? nullptr : saved_vs.data(), err) ||
        !tier.flush_all_dirty(err)) {
        std::printf("FAIL %s flush/save_scales: %s\n", name, err.c_str());
        return false;
    }
    cudaGraphExecDestroy(ge1);
    cudaGraphDestroy(g1);
    tier.shutdown();

    k::KvSsdTier cold_tier;
    k::KvSsdTier::Config cold_cfg = cfg;
    cold_cfg.truncate_persistent = false;
    cold_cfg.initial_valid_blocks = n_blocks;
    if (!cold_tier.init(cold_cfg, err) ||
        !cold_tier.load_scales(0, n_blocks, saved_ks.data(), fmt == k::kKvHybrid ? nullptr : saved_vs.data(), err)) {
        std::printf("FAIL %s cold reopen: %s\n", name, err.c_str());
        return false;
    }
    k::kv_stream_reset(m, nullptr);
    ck(cudaDeviceSynchronize(), "reset L1");

    const k::KvHostPools cold_host = cold_tier.layer_host_pools(0);
    cudaGraph_t g2 = nullptr;
    cudaGraphExec_t ge2 = nullptr;
    {
        ck(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), "begin cold capture");
        k::kv_ssd_resolve(m, slots.attn(m.page_table), cold_host, fmt, cold_tier.layer_view(0), ids, steps, NQ, cap, s,
                          cap_stream);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_ssd, NQ, cap_stream);
        ck(cudaStreamEndCapture(cap_stream, &g2), "end cold capture");
        ck(cudaGraphInstantiate(&ge2, g2, nullptr, nullptr, 0), "instantiate cold");
    }
    cold_tier.set_active(true);

    for (int batch = 0; batch < 20; ++batch) {
        std::vector<int32_t> hids(static_cast<size_t>(NQ * cap), 0), hst(NQ * 4, 0);
        for (int t = 0; t < NQ; ++t) {
            const int64_t p = N - NQ + t;
            const std::vector<int32_t> sel = selection(p + 1, cap, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + static_cast<size_t>(t) * cap);
            hst[t * 4 + 0] = static_cast<int32_t>(p);
            hst[t * 4 + 1] = static_cast<int32_t>(p + 1);
            hst[t * 4 + 2] = static_cast<int32_t>((p + 1) / 4);
            hst[t * 4 + 3] = static_cast<int32_t>(cap);
        }
        for (auto& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "cold ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "cold steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "cold q");

        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, NQ, nullptr);
        ck(cudaDeviceSynchronize(), "cold ref");

        ck(cudaGraphLaunch(ge2, cap_stream), "cold graph");
        ck(cudaStreamSynchronize(cap_stream), "cold sync");

        if (k::kv_stream_counters(m).overflow) {
            std::printf("FAIL %s cold L1 map overflow at batch %d\n", name, batch);
            return false;
        }
        ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "cold copy ref");
        ck(cudaMemcpy(b2.data(), out_ssd, b2.size() * 4, cudaMemcpyDeviceToHost), "cold copy ssd");
        if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
            std::printf("FAIL %s cold-reopen CUDA-graph decode mismatch at batch %d\n", name, batch);
            return false;
        }
    }
    cold_tier.set_active(false);
    const k::KvSsdStats st2 = cold_tier.stats();
    if (st2.ssd_reads == 0) {
        std::printf("FAIL %s cold reopen performed 0 SSD reads\n", name);
        return false;
    }

    // 4. Verify stage_to_device matches ref pool bit-for-bit.
    if (!cold_tier.stage_to_device(0, stage.attn(ident), n_blocks, s, cap_stream, err)) {
        std::printf("FAIL %s stage_to_device: %s\n", name, err.c_str());
        return false;
    }
    const size_t k_total = static_cast<size_t>(n_blocks) * 2048;
    const size_t s_total = static_cast<size_t>(n_blocks) * 64;
    if (!compare_dev_buffers(ref.p.k_q, stage.p.k_q, k_total, "stage k_q") ||
        !compare_dev_buffers(ref.p.k_scale, stage.p.k_scale, s_total, "stage k_scale")) {
        return false;
    }
    if (fmt == k::kKvHybrid) {
        if (!compare_dev_buffers(ref.p.v_q4, stage.p.v_q4, static_cast<size_t>(n_blocks) * 1152, "stage v_q4")) {
            return false;
        }
    } else {
        if (!compare_dev_buffers(ref.p.v_q, stage.p.v_q, k_total, "stage v_q") ||
            !compare_dev_buffers(ref.p.v_scale, stage.p.v_scale, s_total, "stage v_scale")) {
            return false;
        }
    }

    cudaGraphExecDestroy(ge2);
    cudaGraphDestroy(g2);
    const bool used_uring = cold_tier.uses_io_uring();
    const bool used_direct = cold_tier.bypasses_cache();
    cold_tier.shutdown();

    // 5. Multi-slab L2 resize parity (4 MiB -> 2 MiB -> 0 -> 4 MiB) with dirty tail flushes.
    {
        const std::string resize_kv_path = base_dir + "/parity_resize_" + name + ".kvssd";
        basalt::platform::remove_file(resize_kv_path);
        if (!basalt::platform::kv_ssd_clone_file(kv_path, resize_kv_path, err)) {
            std::printf("FAIL %s clone for resize test: %s\n", name, err.c_str());
            return false;
        }
        k::KvSsdTier rtier;
        k::KvSsdTier::Config rcfg = cfg;
        rcfg.ram_bytes = 4ull << 20;      // 4 x 1 MiB slabs = 1,024 L2 slots
        rcfg.l2_slab_bytes = 1ull << 20;
        rcfg.persistent_paths = {resize_kv_path};
        rcfg.truncate_persistent = false;
        rcfg.initial_valid_blocks = n_blocks;
        if (!rtier.init(rcfg, err) ||
            !rtier.load_scales(0, n_blocks, saved_ks.data(), fmt == k::kKvHybrid ? nullptr : saved_vs.data(), err)) {
            std::printf("FAIL %s resize tier.init: %s\n", name, err.c_str());
            return false;
        }
        // Overwrite last 1,536 blocks (filling all 1,024 L2 slots dirty + spilling 512) before shrinking.
        const k::KvHostPools rhost = rtier.layer_host_pools(0);
        for (int64_t pos = N - 6144; pos < N; ++pos) {
            for (auto& x : hk) x = nd(rng) * 2.f;
            for (auto& x : hv) x = nd(rng);
            const int32_t st[4] = {static_cast<int32_t>(pos), static_cast<int32_t>(pos + 1),
                                   static_cast<int32_t>((pos + 1) / 4), 0};
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "rkc");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "rvc");
            if (fmt == k::kKvHybrid) k::fwht256_inplace_cuda(vc, H, nullptr);
            ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "rstep");
            append_cell(ref, ident, step, kc, vc, s, fmt, nullptr);
            append_cell(slots, m.page_table, step, kc, vc, s, fmt, &rhost);
        }
        ck(cudaDeviceSynchronize(), "r-sync");
        if (!rtier.ingest_written_blocks(0, n_blocks - 1536, n_blocks, false, err)) {
            std::printf("FAIL %s resize ingest: %s\n", name, err.c_str());
            return false;
        }
        if (rtier.l2_bytes() != (4ull << 20)) {
            std::printf("FAIL %s expected initial l2_bytes=4MiB, got %llu\n", name,
                        static_cast<unsigned long long>(rtier.l2_bytes()));
            return false;
        }
        const uint64_t targets[] = {2ull << 20, 0ull, 4ull << 20};
        for (uint64_t tgt : targets) {
            if (!rtier.resize_l2(tgt, err) || rtier.l2_bytes() != tgt) {
                std::printf("FAIL %s resize_l2(%llu): %s (got %llu)\n", name,
                            static_cast<unsigned long long>(tgt), err.c_str(),
                            static_cast<unsigned long long>(rtier.l2_bytes()));
                return false;
            }
            k::kv_stream_reset(m, nullptr);
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ger = nullptr;
            ck(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), "rcap");
            k::kv_ssd_resolve(m, slots.attn(m.page_table), rhost, fmt, rtier.layer_view(0), ids, steps, NQ, cap, s,
                              cap_stream);
            k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_ssd, NQ, cap_stream);
            ck(cudaStreamEndCapture(cap_stream, &gr), "rendcap");
            ck(cudaGraphInstantiate(&ger, gr, nullptr, nullptr, 0), "rinst");
            rtier.set_active(true);
            for (int b_i = 0; b_i < 6; ++b_i) {
                std::vector<int32_t> hids(static_cast<size_t>(NQ * cap), 0), hst(NQ * 4, 0);
                for (int t = 0; t < NQ; ++t) {
                    const int64_t p = N - NQ + t;
                    const std::vector<int32_t> sel = selection(p + 1, cap, rng);
                    std::copy(sel.begin(), sel.end(), hids.begin() + static_cast<size_t>(t) * cap);
                    hst[t * 4 + 0] = static_cast<int32_t>(p);
                    hst[t * 4 + 1] = static_cast<int32_t>(p + 1);
                    hst[t * 4 + 2] = static_cast<int32_t>((p + 1) / 4);
                    hst[t * 4 + 3] = static_cast<int32_t>(cap);
                }
                for (auto& x : hq) x = nd(rng);
                ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "rids");
                ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "rsteps");
                ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "rq");
                k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, NQ, nullptr);
                ck(cudaDeviceSynchronize(), "rref");
                ck(cudaGraphLaunch(ger, cap_stream), "rlaunch");
                ck(cudaStreamSynchronize(cap_stream), "rsync");
                ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "rcpref");
                ck(cudaMemcpy(b2.data(), out_ssd, b2.size() * 4, cudaMemcpyDeviceToHost), "rcpssd");
                if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                    std::printf("FAIL %s resize_l2(%llu) decode mismatch\n", name,
                                static_cast<unsigned long long>(tgt));
                    return false;
                }
            }
            rtier.set_active(false);
            cudaGraphExecDestroy(ger);
            cudaGraphDestroy(gr);
        }
        if (rtier.stats().l2_hits == 0 || rtier.stats().ssd_reads == 0) {
            std::printf("FAIL %s resize_l2 missing L2 hits (%llu) or SSD reads (%llu)\n", name,
                        static_cast<unsigned long long>(rtier.stats().l2_hits),
                        static_cast<unsigned long long>(rtier.stats().ssd_reads));
            return false;
        }
        rtier.shutdown();
        basalt::platform::remove_file(resize_kv_path);
    }

    cudaStreamDestroy(cap_stream);
    basalt::platform::remove_file(kv_path);

    ref.free_all();
    slots.free_all();
    stage.free_all();
    cudaFree(ident);
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_ssd);

    std::printf(
        "kv_ssd_tier_parity (%s): PASS (live l2_hits=%llu ssd_reads=%llu ssd_writes=%llu dirty_evict=%llu | "
        "cold ssd_reads=%llu, io_uring=%d O_DIRECT=%d)\n",
        name, static_cast<unsigned long long>(st1.l2_hits), static_cast<unsigned long long>(st1.ssd_reads),
        static_cast<unsigned long long>(st1.ssd_writes), static_cast<unsigned long long>(st1.dirty_evictions),
        static_cast<unsigned long long>(st2.ssd_reads), used_uring ? 1 : 0, used_direct ? 1 : 0);
    return true;
}

}  // namespace

int main() {
    const std::string base = std::string(BASALT_TEST_TMPDIR) + "/kv_ssd_tier_parity_dir";
    basalt::platform::make_dirs(base);
    if (!run_format(k::kKvInt8, base)) return 1;
    if (!run_format(k::kKvHybrid, base)) return 1;
    std::printf("kv_ssd_tier_parity: ALL PASS\n");
    return 0;
}
