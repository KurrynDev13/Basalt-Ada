// include/basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp - 3-tier (VRAM L1 -> Pinned RAM L2 -> SSD L3) KV cache for qwen4exp.
//
// Supports both INT8 (`kKvInt8`) and hybrid K8V4 (`kKvHybrid`) QSA layers. Keeps FP16 scales in pinned device-mapped
// RAM (64 B/head-block) and splits the 4,096 B code block payload across:
//   - L1: existing VRAM `QsaAttnPools` + `KvStreamMap` (`--kv-resident`)
//   - L2: shared global pinned RAM pool (`--kv-ram-mib`) with CLOCK eviction and lazy spill-over
//   - L3: per-layer `basalt::platform::KvSsdStore` (Linux `io_uring` + `O_DIRECT` + `FS_NOCOW_FL`), either ephemeral
//         temp files or persistent named session files for near-instant cold resume.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

inline constexpr int kKvSsdMaxMisses = 5120;         ///< max misses in one resolve call (`8 * 514 = 4112` + margin)
inline constexpr int64_t kKvSsdWriteRingBlocks = 4096;

struct alignas(64) KvSsdDoorbell {
    volatile uint32_t req_seq = 0;
    volatile uint32_t done_seq = 0;
    volatile int32_t req_count = 0;
    volatile int32_t req_error = 0;
    int32_t req_blocks[kKvSsdMaxMisses]{};
};

struct KvSsdLayerView {
    KvSsdDoorbell* doorbell_dev = nullptr;
    uint8_t* staging_codes_dev = nullptr;
};

struct KvSsdStats {
    uint64_t l2_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t ssd_writes = 0;
    uint64_t dirty_evictions = 0;
};

class KvSsdTier {
public:
    KvSsdTier();
    ~KvSsdTier();
    KvSsdTier(const KvSsdTier&) = delete;
    KvSsdTier& operator=(const KvSsdTier&) = delete;

    struct Config {
        int n_layers = 0;
        int64_t max_blocks = 0;
        int fmt = kKvInt8;   ///< kKvInt8 or kKvHybrid
        QsaShapes shapes{};
        uint64_t ram_bytes = 2048ull << 20;
        uint64_t l2_slab_bytes = 64ull << 20;        ///< L2 slab granularity for live resize_l2()
        std::string ssd_dir;
        std::vector<std::string> persistent_paths;   ///< optional; empty => ephemeral `open_temp`
        bool truncate_persistent = true;
        int64_t initial_valid_blocks = 0;            ///< when reopening existing persistent files
        bool allow_tmpfs = false;
    };

    bool init(const Config& cfg, std::string& err);
    void shutdown();

    bool initialized() const;
    int fmt() const;
    int n_layers() const;
    int64_t max_blocks() const;
    int64_t l2_slots() const;
    uint64_t l2_bytes() const;
    uint64_t max_l2_bytes() const;
    int64_t ring_blocks() const;

    /// Resizes the shared L2 RAM pool between requests (`active == false`), flushing dirty blocks in dropped
    /// tail slabs to NVMe and freeing/allocating aligned 64 MiB slabs.
    bool resize_l2(uint64_t target_bytes, std::string& err);

    /// Host write-ring + pinned identity scale pointers for `layer` (passed into KV append kernels).
    KvHostPools layer_host_pools(int layer) const;
    KvSsdLayerView layer_view(int layer) const;

    /// Toggles low-latency worker polling during an active decode/verify request (0% CPU idle when false).
    void set_active(bool active);

    /// Ingests blocks `[b0, b1)` written into `layer`'s write-ring into L2 (dirty), or flushes directly to SSD when
    /// `flush_to_ssd` is true (chunked prefill path). `b1 - b0` must be <= `ring_blocks()`.
    bool ingest_written_blocks(int layer, int64_t b0, int64_t b1, bool flush_to_ssd, std::string& err);

    /// Stages blocks `[0, n_blocks)` of `layer` from L2/SSD into prefill `stage` (GPU) + identity scales.
    bool stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, const QsaShapes& s, void* stream,
                         std::string& err);

    /// Flushes all dirty L2 blocks across all layers to SSD and `sync()`s their files.
    bool flush_all_dirty(std::string& err);

    /// Closes `layer`'s store, opens persistent `path`, clears `layer` L2 entries, and marks `[0, valid_blocks)` on disk.
    bool rebind_layer_file(int layer, const std::string& path, bool truncate, int64_t valid_blocks, std::string& err);

    /// Discards all cached L2 and on-disk block state across every layer for a fresh sequence reset.
    void reset_all();

    /// Copies the host identity scale arrays of `layer` for blocks `[0, n_blocks)` into caller host buffers.
    bool save_scales(int layer, int64_t n_blocks, void* dst_k_scale, void* dst_v_scale, std::string& err) const;
    bool load_scales(int layer, int64_t n_blocks, const void* src_k_scale, const void* src_v_scale, std::string& err);

    /// Prepares `layer` for appending/overwriting starting at cell `pos`: if `pos` is mid-block, unpacks the leading
    /// cells of `pos / page_size` into the write-ring slot, then invalidates L2/SSD entries at or past that block so
    /// in-flight window reads see the write ring until committed blocks are re-ingested.
    bool prepare_append(int layer, int64_t pos, std::string& err);

    KvSsdStats stats() const;
    bool uses_io_uring() const;
    bool bypasses_cache() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// CUDA-graph-capturable 3-tier resolve: checks L1 map -> rings doorbell on misses -> copies staging + scales to VRAM.
void kv_ssd_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host_scales, int fmt,
                    const KvSsdLayerView& view, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream);

}  // namespace basalt::kernels
