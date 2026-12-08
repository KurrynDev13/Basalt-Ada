// src/models/qwen4exp/kernels/kv_ssd_tier.cu - see include/basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp.
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/platform/kv_ssd_store.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::kernels {
namespace {

using basalt::platform::kKvSsdBlockBytes;
using basalt::platform::KvSsdStore;
using basalt::platform::kv_ssd_alloc_aligned;
using basalt::platform::kv_ssd_free_aligned;

constexpr int kKBytesPerBlock = 2048;   // 2 kv_heads * 4 page_size * 256 B INT8 K
constexpr int kVInt8BytesPerBlock = 2048;
constexpr int kVK4BytesPerBlock = 1152; // 2 kv_heads * 4 page_size * 144 B Q4_0 V
constexpr int kScaleBytesPerBlock = 64; // 2 kv_heads * 4 page_size * 4 groups * 2 B

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_ssd_tier: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_last(const char* what) { check_cuda(cudaGetLastError(), what); }

// Kernel 2 (single block): copy miss_block list to mapped doorbell and wait until host worker fills staging_codes.
__global__ void ssd_wait_kernel(const int32_t* __restrict__ ctl, const int32_t* __restrict__ miss_block,
                                KvSsdDoorbell* db) {
    const int nmiss = ctl[2];
    if (nmiss <= 0) return;
    const int count = nmiss < kKvSsdMaxMisses ? nmiss : kKvSsdMaxMisses;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        db->req_blocks[i] = miss_block[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        db->req_count = count;
        db->req_error = 0;
        __threadfence_system();
        const uint32_t target = db->req_seq + 1u;
        db->req_seq = target;
        __threadfence_system();
        while (static_cast<int32_t>(db->done_seq - target) < 0) {
            __nanosleep(64);
        }
        __threadfence_system();
    }
    __syncthreads();
}

// Kernel 3: unpack staged 4,096 B code blocks + pinned identity FP16 scales into L1 VRAM slots.
__global__ void ssd_copy_kernel(KvStreamMap m, QsaAttnPools slots, KvHostPools host_scales, int fmt,
                                const uint8_t* __restrict__ staging_codes) {
    const int nmiss = m.ctl[2];
    if (nmiss <= 0) return;
    const int count = nmiss < kKvSsdMaxMisses ? nmiss : kKvSsdMaxMisses;
    const bool hybrid = (fmt == kKvHybrid);
    const int v_uint4 = (hybrid ? kVK4BytesPerBlock : kVInt8BytesPerBlock) / 16;   // 72 or 128
    constexpr int k_uint4 = kKBytesPerBlock / 16;                                // 128
    constexpr int s_uint4 = kScaleBytesPerBlock / 16;                            // 4

    for (int k = blockIdx.x; k < count; k += gridDim.x) {
        const long long b = m.miss_block[k];
        const long long sl = m.miss_slot[k];
        const uint4* src_k = reinterpret_cast<const uint4*>(staging_codes + static_cast<size_t>(k) * kKvSsdBlockBytes);
        const uint4* src_v = reinterpret_cast<const uint4*>(staging_codes + static_cast<size_t>(k) * kKvSsdBlockBytes +
                                                            kKBytesPerBlock);

        uint4* dst_kq = reinterpret_cast<uint4*>(const_cast<int8_t*>(slots.k_q)) +
                        sl * (kKBytesPerBlock / 16);
        for (int i = threadIdx.x; i < k_uint4; i += blockDim.x) dst_kq[i] = src_k[i];

        uint4* dst_vq = reinterpret_cast<uint4*>(
            hybrid ? const_cast<uint8_t*>(slots.v_q4) : reinterpret_cast<uint8_t*>(const_cast<int8_t*>(slots.v_q))) +
            sl * ((hybrid ? kVK4BytesPerBlock : kVInt8BytesPerBlock) / 16);
        for (int i = threadIdx.x; i < v_uint4; i += blockDim.x) dst_vq[i] = src_v[i];

        const uint4* src_ks =
            reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(host_scales.k_scale) + b * kScaleBytesPerBlock);
        uint4* dst_ks = reinterpret_cast<uint4*>(const_cast<uint16_t*>(slots.k_scale)) + sl * (kScaleBytesPerBlock / 16);
        for (int i = threadIdx.x; i < s_uint4; i += blockDim.x) dst_ks[i] = src_ks[i];

        if (!hybrid) {
            const uint4* src_vs = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(host_scales.v_scale) + b * kScaleBytesPerBlock);
            uint4* dst_vs =
                reinterpret_cast<uint4*>(const_cast<uint16_t*>(slots.v_scale)) + sl * (kScaleBytesPerBlock / 16);
            for (int i = threadIdx.x; i < s_uint4; i += blockDim.x) dst_vs[i] = src_vs[i];
        }
    }
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

struct L2Slot {
    int32_t layer = -1;
    int32_t block = -1;
    uint8_t ref = 0;
    uint8_t dirty = 0;
};

struct LayerState {
    // Write ring (device-mapped host memory, wrapped modulo ring_blocks) + full identity scale arrays.
    int8_t* k_q_ring_h = nullptr;
    int8_t* v_q_ring_h = nullptr;
    uint8_t* v_q4_ring_h = nullptr;
    uint16_t* k_scale_h = nullptr;
    uint16_t* v_scale_h = nullptr;

    int8_t* k_q_ring_d = nullptr;
    int8_t* v_q_ring_d = nullptr;
    uint8_t* v_q4_ring_d = nullptr;
    uint16_t* k_scale_d = nullptr;
    uint16_t* v_scale_d = nullptr;

    KvSsdDoorbell* db_h = nullptr;
    KvSsdDoorbell* db_d = nullptr;
    uint32_t last_seq = 0;

    std::vector<int32_t> block_to_l2;
    std::vector<uint8_t> block_on_disk;
    std::unique_ptr<KvSsdStore> store;
};

}  // namespace

struct KvSsdTier::Impl {
    bool ok = false;
    Config cfg{};
    int64_t ring_blocks = 0;
    int64_t l2_slots_n = 0;

    // Aligned 40 MiB staging block: first half GPU-visible (`kKvSsdMaxMisses` blocks), second half scratch for batched SSD reads.
    uint8_t* staging_all_h = nullptr;
    uint8_t* staging_dev = nullptr;
    uint8_t* ssd_scratch_h = nullptr;
    bool staging_cuda_reg = false;

    std::vector<uint8_t*> l2_slabs;
    int64_t l2_slab_slots = 16384;   // 64 MiB default slab (adjusted when init budget is smaller)
    std::vector<L2Slot> l2_slots;
    int64_t hand = 0;

    uint8_t* l2_slot_ptr(int64_t idx) const {
        return l2_slabs[static_cast<size_t>(idx / l2_slab_slots)] +
               static_cast<size_t>(idx % l2_slab_slots) * kKvSsdBlockBytes;
    }

    std::vector<LayerState> layers;

    std::mutex mu;
    std::condition_variable cv;
    bool active = false;
    bool stop = false;
    std::thread worker;

    std::atomic<uint64_t> l2_hits{0};
    std::atomic<uint64_t> ssd_reads{0};
    std::atomic<uint64_t> ssd_writes{0};
    std::atomic<uint64_t> dirty_evictions{0};

    void pack_ring_block(int layer, int64_t blk, uint8_t* dst) const {
        const LayerState& L = layers[layer];
        const int64_t rb = blk % ring_blocks;
        std::memcpy(dst, L.k_q_ring_h + rb * kKBytesPerBlock, kKBytesPerBlock);
        if (cfg.fmt == kKvHybrid) {
            std::memcpy(dst + kKBytesPerBlock, L.v_q4_ring_h + rb * kVK4BytesPerBlock, kVK4BytesPerBlock);
            std::memset(dst + kKBytesPerBlock + kVK4BytesPerBlock, 0,
                        kKvSsdBlockBytes - kKBytesPerBlock - kVK4BytesPerBlock);
        } else {
            std::memcpy(dst + kKBytesPerBlock, L.v_q_ring_h + rb * kVInt8BytesPerBlock, kVInt8BytesPerBlock);
        }
    }

    int64_t alloc_l2_slot_locked(std::string& err) {
        if (l2_slots_n <= 0) return -1;
        // Up to 2 full sweeps of CLOCK.
        for (int64_t step = 0; step < 2 * l2_slots_n; ++step) {
            const int64_t idx = hand;
            hand = (hand + 1) % l2_slots_n;
            L2Slot& s = l2_slots[idx];
            if (s.layer < 0) return idx;
            if (s.ref != 0) {
                s.ref = 0;
                continue;
            }
            // Evict victim slot `idx`.
            if (s.dirty != 0) {
                const uint32_t blk = static_cast<uint32_t>(s.block);
                uint8_t* src = l2_slot_ptr(idx);
                // Copy through registered staging scratch or direct aligned slab pointer.
                if (!layers[s.layer].store->write_blocks_batch(&blk, 1, src, kKvSsdBlockBytes, err)) {
                    return -1;
                }
                layers[s.layer].block_on_disk[s.block] = 1;
                dirty_evictions.fetch_add(1, std::memory_order_relaxed);
                ssd_writes.fetch_add(1, std::memory_order_relaxed);
            }
            layers[s.layer].block_to_l2[s.block] = -1;
            s.layer = -1;
            s.block = -1;
            s.dirty = 0;
            s.ref = 0;
            return idx;
        }
        return -1;
    }

    int64_t put_in_l2_locked(int layer, int32_t block, const uint8_t* data, bool dirty, std::string& err) {
        if (l2_slots_n <= 0) return -1;
        LayerState& L = layers[layer];
        int32_t sl = L.block_to_l2[block];
        if (sl >= 0) {
            std::memcpy(l2_slot_ptr(sl), data, kKvSsdBlockBytes);
            l2_slots[sl].ref = 1;
            if (dirty) l2_slots[sl].dirty = 1;
            else l2_slots[sl].dirty = 0;
            return sl;
        }
        const int64_t idx = alloc_l2_slot_locked(err);
        if (idx < 0) return -1;
        std::memcpy(l2_slot_ptr(idx), data, kKvSsdBlockBytes);
        l2_slots[idx] = {layer, block, 1, static_cast<uint8_t>(dirty ? 1 : 0)};
        L.block_to_l2[block] = static_cast<int32_t>(idx);
        return idx;
    }

    bool fulfill_miss_batch_locked(int layer, std::string& err) {
        LayerState& L = layers[layer];
        const int raw_cnt = L.db_h->req_count;
        const int count = raw_cnt < kKvSsdMaxMisses ? (raw_cnt > 0 ? raw_cnt : 0) : kKvSsdMaxMisses;
        std::vector<std::pair<int, uint32_t>> ssd_items;
        ssd_items.reserve(static_cast<size_t>(count));

        for (int i = 0; i < count; ++i) {
            const int32_t b = L.db_h->req_blocks[i];
            if (b < 0 || b >= cfg.max_blocks) {
                std::memset(staging_all_h + static_cast<size_t>(i) * kKvSsdBlockBytes, 0, kKvSsdBlockBytes);
                continue;
            }
            const int32_t l2_sl = L.block_to_l2[b];
            if (l2_sl >= 0) {
                std::memcpy(staging_all_h + static_cast<size_t>(i) * kKvSsdBlockBytes,
                            l2_slot_ptr(l2_sl), kKvSsdBlockBytes);
                l2_slots[l2_sl].ref = 1;
                l2_hits.fetch_add(1, std::memory_order_relaxed);
            } else if (L.block_on_disk[b] != 0) {
                ssd_items.emplace_back(i, static_cast<uint32_t>(b));
            } else {
                // Newly written block may not have been ingested yet if a race happened, fall back cleanly to write-ring.
                pack_ring_block(layer, b, staging_all_h + static_cast<size_t>(i) * kKvSsdBlockBytes);
            }
        }

        if (!ssd_items.empty()) {
            std::vector<uint32_t> ssd_blocks(ssd_items.size());
            for (size_t j = 0; j < ssd_items.size(); ++j) ssd_blocks[j] = ssd_items[j].second;
            if (!L.store->read_blocks_batch(ssd_blocks.data(), static_cast<uint32_t>(ssd_blocks.size()), ssd_scratch_h,
                                            kKvSsdBlockBytes, err)) {
                return false;
            }
            ssd_reads.fetch_add(ssd_blocks.size(), std::memory_order_relaxed);
            for (size_t j = 0; j < ssd_items.size(); ++j) {
                const int i = ssd_items[j].first;
                std::memcpy(staging_all_h + static_cast<size_t>(i) * kKvSsdBlockBytes,
                            ssd_scratch_h + j * kKvSsdBlockBytes, kKvSsdBlockBytes);
            }
        }

        // Release GPU before promoting SSD blocks into L2 (overlaps eviction/memcpy with GPU compute).
        std::atomic_thread_fence(std::memory_order_release);
        L.db_h->done_seq = L.db_h->req_seq;
        L.last_seq = L.db_h->req_seq;

        if (!ssd_items.empty() && l2_slots_n > 0) {
            for (size_t j = 0; j < ssd_items.size(); ++j) {
                const int32_t blk = static_cast<int32_t>(ssd_items[j].second);
                const uint8_t* ptr = ssd_scratch_h + j * kKvSsdBlockBytes;
                if (put_in_l2_locked(layer, blk, ptr, false, err) < 0) {
                    return false;
                }
            }
        }
        return true;
    }

    void worker_loop() {
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || active; });
                if (stop) break;
            }
            int idle_spins = 0;
            while (true) {
                bool did_work = false;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    if (stop || !active) break;
                    for (int l = 0; l < cfg.n_layers; ++l) {
                        LayerState& L = layers[l];
                        const uint32_t req = L.db_h->req_seq;
                        if (req != L.last_seq) {
                            std::atomic_thread_fence(std::memory_order_acquire);
                            std::string err;
                            if (!fulfill_miss_batch_locked(l, err)) {
                                L.db_h->req_error = 1;
                                basalt::log::error("kv_ssd", "worker miss read failed layer %d: %s", l, err.c_str());
                                std::atomic_thread_fence(std::memory_order_release);
                                L.db_h->done_seq = req;
                                L.last_seq = req;
                            }
                            did_work = true;
                        }
                    }
                }
                if (did_work) {
                    idle_spins = 0;
                } else if (++idle_spins < 2000) {
                    cpu_relax();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(25));
                }
            }
        }
    }

    template <typename T>
    static bool alloc_mapped(size_t count, T*& h_ptr, T*& d_ptr, std::string& err) {
        const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
        void* h = nullptr;
        void* d = nullptr;
        cudaError_t e = cudaHostAlloc(&h, bytes, cudaHostAllocMapped);
        if (e != cudaSuccess) {
            err = std::string("cudaHostAlloc failed: ") + cudaGetErrorString(e);
            return false;
        }
        std::memset(h, 0, bytes);
        e = cudaHostGetDevicePointer(&d, h, 0);
        if (e != cudaSuccess) {
            cudaFreeHost(h);
            err = std::string("cudaHostGetDevicePointer failed: ") + cudaGetErrorString(e);
            return false;
        }
        h_ptr = static_cast<T*>(h);
        d_ptr = static_cast<T*>(d);
        return true;
    }

    void free_all() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();

        for (LayerState& L : layers) {
            if (L.store) L.store->close();
            if (L.k_q_ring_h) cudaFreeHost(L.k_q_ring_h);
            if (L.v_q_ring_h) cudaFreeHost(L.v_q_ring_h);
            if (L.v_q4_ring_h) cudaFreeHost(L.v_q4_ring_h);
            if (L.k_scale_h) cudaFreeHost(L.k_scale_h);
            if (L.v_scale_h) cudaFreeHost(L.v_scale_h);
            if (L.db_h) cudaFreeHost(L.db_h);
        }
        layers.clear();

        for (uint8_t* slab : l2_slabs) {
            if (slab != nullptr) kv_ssd_free_aligned(slab);
        }
        l2_slabs.clear();
        l2_slots.clear();
        l2_slots_n = 0;

        if (staging_cuda_reg && staging_all_h) {
            (void) cudaHostUnregister(staging_all_h);
            staging_cuda_reg = false;
        }
        if (staging_all_h) {
            kv_ssd_free_aligned(staging_all_h);
            staging_all_h = nullptr;
            staging_dev = nullptr;
            ssd_scratch_h = nullptr;
        }
        ok = false;
    }
};

KvSsdTier::KvSsdTier() : impl_(new Impl) {}
KvSsdTier::~KvSsdTier() {
    shutdown();
    delete impl_;
}

bool KvSsdTier::init(const Config& cfg, std::string& err) {
    shutdown();
    if (cfg.n_layers <= 0 || cfg.max_blocks <= 0) {
        err = "KvSsdTier: invalid n_layers or max_blocks";
        return false;
    }
    if (cfg.fmt != kKvInt8 && cfg.fmt != kKvHybrid) {
        err = "KvSsdTier: only int8 and k8v4 formats are supported";
        return false;
    }
    if (cfg.shapes.n_head_kv != 2 || cfg.shapes.page_size != 4 || cfg.shapes.head_dim != 256) {
        err = "KvSsdTier: requires QSA geometry (n_head_kv=2, page_size=4, head_dim=256)";
        return false;
    }
    if (!cfg.persistent_paths.empty() && static_cast<int>(cfg.persistent_paths.size()) != cfg.n_layers) {
        err = "KvSsdTier: persistent_paths size must match n_layers";
        return false;
    }

    impl_->cfg = cfg;
    impl_->stop = false;
    impl_->active = false;
    impl_->ring_blocks = kKvSsdWriteRingBlocks;
    const int64_t init_slots = static_cast<int64_t>(cfg.ram_bytes / kKvSsdBlockBytes);
    const int64_t req_slab_slots = std::max<int64_t>(
        1, static_cast<int64_t>((cfg.l2_slab_bytes > 0 ? cfg.l2_slab_bytes : (64ull << 20)) / kKvSsdBlockBytes));
    impl_->l2_slab_slots = init_slots > 0 ? std::min(init_slots, req_slab_slots) : req_slab_slots;
    const int64_t n_slabs = init_slots > 0 ? (init_slots / impl_->l2_slab_slots) : 0;
    impl_->l2_slots_n = n_slabs * impl_->l2_slab_slots;
    impl_->hand = 0;

    // 2x staging buffer: [0..kKvSsdMaxMisses) mapped to CUDA, [kKvSsdMaxMisses..2*kKvSsdMaxMisses) SSD batch read buf.
    const size_t st_bytes = static_cast<size_t>(2 * kKvSsdMaxMisses) * kKvSsdBlockBytes;
    impl_->staging_all_h = static_cast<uint8_t*>(kv_ssd_alloc_aligned(st_bytes));
    if (impl_->staging_all_h == nullptr) {
        err = "KvSsdTier: failed to allocate aligned staging buffer";
        shutdown();
        return false;
    }
    std::memset(impl_->staging_all_h, 0, st_bytes);
    cudaError_t ce = cudaHostRegister(impl_->staging_all_h, st_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (ce != cudaSuccess) {
        err = std::string("KvSsdTier: cudaHostRegister staging failed: ") + cudaGetErrorString(ce);
        shutdown();
        return false;
    }
    impl_->staging_cuda_reg = true;
    void* dev_p = nullptr;
    ce = cudaHostGetDevicePointer(&dev_p, impl_->staging_all_h, 0);
    if (ce != cudaSuccess) {
        err = std::string("KvSsdTier: cudaHostGetDevicePointer staging failed: ") + cudaGetErrorString(ce);
        shutdown();
        return false;
    }
    impl_->staging_dev = static_cast<uint8_t*>(dev_p);
    impl_->ssd_scratch_h = impl_->staging_all_h + static_cast<size_t>(kKvSsdMaxMisses) * kKvSsdBlockBytes;

    if (n_slabs > 0) {
        const size_t slab_bytes = static_cast<size_t>(impl_->l2_slab_slots) * kKvSsdBlockBytes;
        impl_->l2_slabs.reserve(static_cast<size_t>(n_slabs));
        for (int64_t s_i = 0; s_i < n_slabs; ++s_i) {
            uint8_t* slab = static_cast<uint8_t*>(kv_ssd_alloc_aligned(slab_bytes));
            if (slab == nullptr) {
                err = "KvSsdTier: failed to allocate L2 slab (" + std::to_string(slab_bytes >> 20) + " MiB)";
                shutdown();
                return false;
            }
            impl_->l2_slabs.push_back(slab);
        }
        impl_->l2_slots.assign(static_cast<size_t>(impl_->l2_slots_n), L2Slot{});
    }

    const size_t k_ring_bytes = static_cast<size_t>(impl_->ring_blocks) * kKBytesPerBlock;
    const size_t v_ring_bytes = static_cast<size_t>(impl_->ring_blocks) * kVInt8BytesPerBlock;
    const size_t v_q4_ring_bytes = static_cast<size_t>(impl_->ring_blocks) * kVK4BytesPerBlock;
    const size_t scale_elems = static_cast<size_t>(cfg.max_blocks) * (kScaleBytesPerBlock / sizeof(uint16_t));

    impl_->layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        LayerState& L = impl_->layers[l];
        if (!Impl::alloc_mapped(k_ring_bytes, L.k_q_ring_h, L.k_q_ring_d, err) ||
            !Impl::alloc_mapped(scale_elems, L.k_scale_h, L.k_scale_d, err) ||
            !Impl::alloc_mapped(1, L.db_h, L.db_d, err)) {
            shutdown();
            return false;
        }
        if (cfg.fmt == kKvHybrid) {
            if (!Impl::alloc_mapped(v_q4_ring_bytes, L.v_q4_ring_h, L.v_q4_ring_d, err)) {
                shutdown();
                return false;
            }
        } else {
            if (!Impl::alloc_mapped(v_ring_bytes, L.v_q_ring_h, L.v_q_ring_d, err) ||
                !Impl::alloc_mapped(scale_elems, L.v_scale_h, L.v_scale_d, err)) {
                shutdown();
                return false;
            }
        }
        L.block_to_l2.assign(static_cast<size_t>(cfg.max_blocks), -1);
        L.block_on_disk.assign(static_cast<size_t>(cfg.max_blocks), 0);
        if (cfg.initial_valid_blocks > 0) {
            const int64_t vb = std::min(cfg.initial_valid_blocks, cfg.max_blocks);
            std::fill(L.block_on_disk.begin(), L.block_on_disk.begin() + vb, uint8_t{1});
        }

        L.store = std::make_unique<KvSsdStore>();
        if (!cfg.persistent_paths.empty()) {
            if (!L.store->open_named(cfg.persistent_paths[l], cfg.truncate_persistent, err, cfg.allow_tmpfs)) {
                shutdown();
                return false;
            }
        } else {
            if (!L.store->open_temp(cfg.ssd_dir, err, cfg.allow_tmpfs)) {
                shutdown();
                return false;
            }
        }
        if (!L.store->register_buffer(impl_->staging_all_h, st_bytes, err)) {
            shutdown();
            return false;
        }
    }

    impl_->worker = std::thread([this] { impl_->worker_loop(); });
    impl_->ok = true;
    return true;
}

void KvSsdTier::shutdown() { impl_->free_all(); }

bool KvSsdTier::initialized() const { return impl_->ok; }
int KvSsdTier::fmt() const { return impl_->cfg.fmt; }
int KvSsdTier::n_layers() const { return impl_->cfg.n_layers; }
int64_t KvSsdTier::max_blocks() const { return impl_->cfg.max_blocks; }
int64_t KvSsdTier::l2_slots() const { return impl_->l2_slots_n; }
uint64_t KvSsdTier::l2_bytes() const { return static_cast<uint64_t>(impl_->l2_slots_n) * kKvSsdBlockBytes; }
uint64_t KvSsdTier::max_l2_bytes() const { return impl_->cfg.ram_bytes; }
int64_t KvSsdTier::ring_blocks() const { return impl_->ring_blocks; }

bool KvSsdTier::resize_l2(uint64_t target_bytes, std::string& err) {
    if (!impl_->ok) { err = "KvSsdTier: not initialized"; return false; }
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->active) {
        err = "KvSsdTier::resize_l2 cannot run while active";
        return false;
    }
    const uint64_t slab_bytes = static_cast<uint64_t>(impl_->l2_slab_slots) * kKvSsdBlockBytes;
    const int64_t max_slots = impl_->cfg.max_blocks * static_cast<int64_t>(impl_->cfg.n_layers);
    const int64_t max_slabs = std::max<int64_t>(
        1, (max_slots + impl_->l2_slab_slots - 1) / impl_->l2_slab_slots);
    const int64_t want_slabs = std::min<int64_t>(
        max_slabs, static_cast<int64_t>(target_bytes / slab_bytes));
    const int64_t have_slabs = static_cast<int64_t>(impl_->l2_slabs.size());
    if (want_slabs == have_slabs) return true;

    if (want_slabs < have_slabs) {
        const int64_t new_slots = want_slabs * impl_->l2_slab_slots;
        std::vector<std::vector<uint32_t>> dirty_blks(static_cast<size_t>(impl_->cfg.n_layers));
        std::vector<std::vector<int64_t>> dirty_slots(static_cast<size_t>(impl_->cfg.n_layers));
        for (int64_t sl = new_slots; sl < impl_->l2_slots_n; ++sl) {
            const L2Slot& s = impl_->l2_slots[sl];
            if (s.layer < 0) continue;
            if (s.dirty != 0) {
                dirty_blks[s.layer].push_back(static_cast<uint32_t>(s.block));
                dirty_slots[s.layer].push_back(sl);
            }
        }
        for (int l = 0; l < impl_->cfg.n_layers; ++l) {
            const auto& blks = dirty_blks[l];
            const auto& slots = dirty_slots[l];
            size_t done = 0;
            while (done < blks.size()) {
                const size_t n = std::min<size_t>(blks.size() - done, kKvSsdMaxMisses);
                for (size_t i = 0; i < n; ++i) {
                    std::memcpy(impl_->ssd_scratch_h + i * kKvSsdBlockBytes,
                                impl_->l2_slot_ptr(slots[done + i]), kKvSsdBlockBytes);
                }
                if (!impl_->layers[l].store->write_blocks_batch(blks.data() + done, static_cast<uint32_t>(n),
                                                                impl_->ssd_scratch_h, kKvSsdBlockBytes, err)) {
                    return false;
                }
                impl_->ssd_writes.fetch_add(n, std::memory_order_relaxed);
                impl_->dirty_evictions.fetch_add(n, std::memory_order_relaxed);
                for (size_t i = 0; i < n; ++i) {
                    impl_->l2_slots[slots[done + i]].dirty = 0;
                    impl_->layers[l].block_on_disk[blks[done + i]] = 1;
                }
                done += n;
            }
        }
        for (int64_t sl = new_slots; sl < impl_->l2_slots_n; ++sl) {
            const L2Slot& s = impl_->l2_slots[sl];
            if (s.layer >= 0 && impl_->layers[s.layer].block_to_l2[s.block] == sl) {
                impl_->layers[s.layer].block_to_l2[s.block] = -1;
            }
        }
        for (int64_t s_i = have_slabs - 1; s_i >= want_slabs; --s_i) {
            kv_ssd_free_aligned(impl_->l2_slabs[static_cast<size_t>(s_i)]);
            impl_->l2_slabs.pop_back();
        }
        impl_->l2_slots.resize(static_cast<size_t>(new_slots));
        impl_->l2_slots_n = new_slots;
        impl_->hand = new_slots > 0 ? (impl_->hand % new_slots) : 0;
        basalt::platform::release_free_heap();
        return true;
    }

    for (int64_t s_i = have_slabs; s_i < want_slabs; ++s_i) {
        uint8_t* slab = static_cast<uint8_t*>(kv_ssd_alloc_aligned(static_cast<size_t>(slab_bytes)));
        if (slab == nullptr) break;
        impl_->l2_slabs.push_back(slab);
        impl_->l2_slots.resize(static_cast<size_t>(impl_->l2_slabs.size()) * static_cast<size_t>(impl_->l2_slab_slots),
                               L2Slot{});
        impl_->l2_slots_n = static_cast<int64_t>(impl_->l2_slots.size());
    }
    return true;
}

KvHostPools KvSsdTier::layer_host_pools(int layer) const {
    const LayerState& L = impl_->layers[layer];
    KvHostPools h{};
    h.k_q = L.k_q_ring_d;
    h.k_scale = L.k_scale_d;
    h.v_q = L.v_q_ring_d;
    h.v_scale = L.v_scale_d;
    h.v_q4 = L.v_q4_ring_d;
    h.ring_blocks = impl_->ring_blocks;
    return h;
}

KvSsdLayerView KvSsdTier::layer_view(int layer) const {
    const LayerState& L = impl_->layers[layer];
    return {L.db_d, impl_->staging_dev};
}

void KvSsdTier::set_active(bool active) {
    if (!impl_->ok) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->active = active;
    }
    impl_->cv.notify_all();
}

bool KvSsdTier::ingest_written_blocks(int layer, int64_t b0, int64_t b1, bool flush_to_ssd, std::string& err) {
    if (!impl_->ok) { err = "KvSsdTier: not initialized"; return false; }
    if (b1 <= b0) return true;
    if (b0 < 0 || b1 > impl_->cfg.max_blocks || (b1 - b0) > impl_->ring_blocks) {
        err = "KvSsdTier: ingest range out of bounds";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    LayerState& L = impl_->layers[layer];
    if (flush_to_ssd) {
        // Prefill flush in sequential chunks using the 4096-aligned ssd_scratch_h buffer (up to kKvSsdMaxMisses blocks).
        int64_t cur = b0;
        while (cur < b1) {
            const int64_t chunk = std::min<int64_t>(b1 - cur, kKvSsdMaxMisses);
            for (int64_t i = 0; i < chunk; ++i) {
                uint8_t* dst = impl_->ssd_scratch_h + static_cast<size_t>(i) * kKvSsdBlockBytes;
                impl_->pack_ring_block(layer, cur + i, dst);
                // Keep existing L2 entry coherent if a trailing partial block was already in L2.
                const int32_t sl = L.block_to_l2[cur + i];
                if (sl >= 0) {
                    std::memcpy(impl_->l2_slot_ptr(sl), dst, kKvSsdBlockBytes);
                    impl_->l2_slots[sl].dirty = 0;
                    impl_->l2_slots[sl].ref = 1;
                }
            }
            if (!L.store->write_blocks_contig(static_cast<uint32_t>(cur), static_cast<uint32_t>(chunk),
                                              impl_->ssd_scratch_h, err)) {
                return false;
            }
            std::fill(L.block_on_disk.begin() + cur, L.block_on_disk.begin() + cur + chunk, uint8_t{1});
            impl_->ssd_writes.fetch_add(static_cast<uint64_t>(chunk), std::memory_order_relaxed);
            cur += chunk;
        }
        return true;
    }

    uint8_t tmp[kKvSsdBlockBytes];
    for (int64_t b = b0; b < b1; ++b) {
        impl_->pack_ring_block(layer, b, tmp);
        if (impl_->l2_slots_n > 0) {
            if (impl_->put_in_l2_locked(layer, static_cast<int32_t>(b), tmp, true, err) < 0) return false;
        } else {
            // 0 MiB L2 fallback: write directly through scratch buffer.
            std::memcpy(impl_->ssd_scratch_h, tmp, kKvSsdBlockBytes);
            const uint32_t blk = static_cast<uint32_t>(b);
            if (!L.store->write_blocks_batch(&blk, 1, impl_->ssd_scratch_h, kKvSsdBlockBytes, err)) return false;
            L.block_on_disk[b] = 1;
            impl_->ssd_writes.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return true;
}

bool KvSsdTier::stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, const QsaShapes& s,
                                void* stream, std::string& err) {
    (void) s;
    if (!impl_->ok) { err = "KvSsdTier: not initialized"; return false; }
    if (n_blocks <= 0) return true;
    if (n_blocks > impl_->cfg.max_blocks) { err = "KvSsdTier: stage n_blocks exceeds max_blocks"; return false; }

    std::lock_guard<std::mutex> lk(impl_->mu);
    LayerState& L = impl_->layers[layer];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const bool hybrid = (impl_->cfg.fmt == kKvHybrid);
    const size_t v_bpb = hybrid ? kVK4BytesPerBlock : kVInt8BytesPerBlock;

    // Copy scales once (always identity in pinned host memory).
    const size_t scale_bytes = static_cast<size_t>(n_blocks) * kScaleBytesPerBlock;
    if (cudaMemcpyAsync(const_cast<uint16_t*>(stage.k_scale), L.k_scale_h, scale_bytes, cudaMemcpyHostToDevice, cs) !=
            cudaSuccess ||
        (!hybrid && cudaMemcpyAsync(const_cast<uint16_t*>(stage.v_scale), L.v_scale_h, scale_bytes,
                                    cudaMemcpyHostToDevice, cs) != cudaSuccess)) {
        err = std::string("KvSsdTier::stage_to_device scale copy failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    // Stream K/V codes in up to 1,024-block (4 MiB) chunks so temporary host scratch stays tiny.
    constexpr int64_t kChunk = 1024;
    std::vector<uint8_t> k_buf(static_cast<size_t>(kChunk) * kKBytesPerBlock);
    std::vector<uint8_t> v_buf(static_cast<size_t>(kChunk) * v_bpb);
    std::vector<int32_t> ssd_pos;
    std::vector<uint32_t> ssd_blks;

    for (int64_t b0 = 0; b0 < n_blocks; b0 += kChunk) {
        const int64_t n = std::min(kChunk, n_blocks - b0);
        ssd_pos.clear();
        ssd_blks.clear();

        for (int64_t i = 0; i < n; ++i) {
            const int64_t b = b0 + i;
            const int32_t sl = L.block_to_l2[b];
            if (sl >= 0) {
                const uint8_t* p = impl_->l2_slot_ptr(sl);
                std::memcpy(k_buf.data() + static_cast<size_t>(i) * kKBytesPerBlock, p, kKBytesPerBlock);
                std::memcpy(v_buf.data() + static_cast<size_t>(i) * v_bpb, p + kKBytesPerBlock, v_bpb);
                impl_->l2_slots[sl].ref = 1;
            } else if (L.block_on_disk[b] != 0) {
                ssd_pos.push_back(static_cast<int32_t>(i));
                ssd_blks.push_back(static_cast<uint32_t>(b));
            } else {
                std::memset(k_buf.data() + static_cast<size_t>(i) * kKBytesPerBlock, 0, kKBytesPerBlock);
                std::memset(v_buf.data() + static_cast<size_t>(i) * v_bpb, 0, v_bpb);
            }
        }
        if (!ssd_blks.empty()) {
            if (!L.store->read_blocks_batch(ssd_blks.data(), static_cast<uint32_t>(ssd_blks.size()),
                                            impl_->ssd_scratch_h, kKvSsdBlockBytes, err)) {
                return false;
            }
            impl_->ssd_reads.fetch_add(ssd_blks.size(), std::memory_order_relaxed);
            for (size_t j = 0; j < ssd_pos.size(); ++j) {
                const size_t i = static_cast<size_t>(ssd_pos[j]);
                const uint8_t* p = impl_->ssd_scratch_h + j * kKvSsdBlockBytes;
                std::memcpy(k_buf.data() + i * kKBytesPerBlock, p, kKBytesPerBlock);
                std::memcpy(v_buf.data() + i * v_bpb, p + kKBytesPerBlock, v_bpb);
            }
        }

        uint8_t* dst_k = reinterpret_cast<uint8_t*>(const_cast<int8_t*>(stage.k_q)) +
                         static_cast<size_t>(b0) * kKBytesPerBlock;
        uint8_t* dst_v =
            (hybrid ? const_cast<uint8_t*>(stage.v_q4)
                    : reinterpret_cast<uint8_t*>(const_cast<int8_t*>(stage.v_q))) +
            static_cast<size_t>(b0) * v_bpb;
        if (cudaMemcpyAsync(dst_k, k_buf.data(), static_cast<size_t>(n) * kKBytesPerBlock, cudaMemcpyHostToDevice, cs) !=
                cudaSuccess ||
            cudaMemcpyAsync(dst_v, v_buf.data(), static_cast<size_t>(n) * v_bpb, cudaMemcpyHostToDevice, cs) !=
                cudaSuccess) {
            err = std::string("KvSsdTier::stage_to_device upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = std::string("KvSsdTier::stage_to_device sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool KvSsdTier::flush_all_dirty(std::string& err) {
    if (!impl_->ok) return true;
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<std::vector<uint32_t>> per_layer_blks(static_cast<size_t>(impl_->cfg.n_layers));
    std::vector<std::vector<int64_t>> per_layer_slots(static_cast<size_t>(impl_->cfg.n_layers));

    for (int64_t sl = 0; sl < impl_->l2_slots_n; ++sl) {
        const L2Slot& s = impl_->l2_slots[sl];
        if (s.layer >= 0 && s.dirty != 0) {
            per_layer_blks[s.layer].push_back(static_cast<uint32_t>(s.block));
            per_layer_slots[s.layer].push_back(sl);
        }
    }

    for (int l = 0; l < impl_->cfg.n_layers; ++l) {
        const auto& blks = per_layer_blks[l];
        const auto& slots = per_layer_slots[l];
        size_t done = 0;
        while (done < blks.size()) {
            const size_t n = std::min<size_t>(blks.size() - done, kKvSsdMaxMisses);
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(impl_->ssd_scratch_h + i * kKvSsdBlockBytes,
                            impl_->l2_slot_ptr(slots[done + i]), kKvSsdBlockBytes);
            }
            if (!impl_->layers[l].store->write_blocks_batch(blks.data() + done, static_cast<uint32_t>(n),
                                                            impl_->ssd_scratch_h, kKvSsdBlockBytes, err)) {
                return false;
            }
            impl_->ssd_writes.fetch_add(n, std::memory_order_relaxed);
            for (size_t i = 0; i < n; ++i) {
                impl_->l2_slots[slots[done + i]].dirty = 0;
                impl_->layers[l].block_on_disk[blks[done + i]] = 1;
            }
            done += n;
        }
        if (!impl_->layers[l].store->sync(err)) return false;
    }
    return true;
}

bool KvSsdTier::rebind_layer_file(int layer, const std::string& path, bool truncate, int64_t valid_blocks,
                                  std::string& err) {
    if (!impl_->ok || layer < 0 || layer >= impl_->cfg.n_layers) {
        err = "KvSsdTier::rebind_layer_file: invalid layer";
        return false;
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    LayerState& L = impl_->layers[layer];
    for (int64_t sl = 0; sl < impl_->l2_slots_n; ++sl) {
        if (impl_->l2_slots[sl].layer == layer) impl_->l2_slots[sl] = L2Slot{};
    }
    std::fill(L.block_to_l2.begin(), L.block_to_l2.end(), -1);
    std::fill(L.block_on_disk.begin(), L.block_on_disk.end(), uint8_t{0});

    L.store->close();
    if (!L.store->open_named(path, truncate, err, impl_->cfg.allow_tmpfs)) return false;
    const size_t st_bytes = static_cast<size_t>(2 * kKvSsdMaxMisses) * kKvSsdBlockBytes;
    if (!L.store->register_buffer(impl_->staging_all_h, st_bytes, err)) return false;

    if (valid_blocks > 0) {
        const int64_t vb = std::min(valid_blocks, impl_->cfg.max_blocks);
        std::fill(L.block_on_disk.begin(), L.block_on_disk.begin() + vb, uint8_t{1});
    }
    return true;
}

void KvSsdTier::reset_all() {
    if (!impl_->ok) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::fill(impl_->l2_slots.begin(), impl_->l2_slots.end(), L2Slot{});
    impl_->hand = 0;
    for (LayerState& L : impl_->layers) {
        std::fill(L.block_to_l2.begin(), L.block_to_l2.end(), -1);
        std::fill(L.block_on_disk.begin(), L.block_on_disk.end(), uint8_t{0});
    }
}

bool KvSsdTier::save_scales(int layer, int64_t n_blocks, void* dst_k_scale, void* dst_v_scale, std::string& err) const {
    if (!impl_->ok || layer < 0 || layer >= impl_->cfg.n_layers || n_blocks < 0 || n_blocks > impl_->cfg.max_blocks) {
        err = "KvSsdTier::save_scales: invalid arguments";
        return false;
    }
    if (n_blocks == 0) return true;
    const LayerState& L = impl_->layers[layer];
    const size_t bytes = static_cast<size_t>(n_blocks) * kScaleBytesPerBlock;
    if (dst_k_scale != nullptr) std::memcpy(dst_k_scale, L.k_scale_h, bytes);
    if (dst_v_scale != nullptr && L.v_scale_h != nullptr) std::memcpy(dst_v_scale, L.v_scale_h, bytes);
    return true;
}

bool KvSsdTier::load_scales(int layer, int64_t n_blocks, const void* src_k_scale, const void* src_v_scale,
                            std::string& err) {
    if (!impl_->ok || layer < 0 || layer >= impl_->cfg.n_layers || n_blocks < 0 || n_blocks > impl_->cfg.max_blocks) {
        err = "KvSsdTier::load_scales: invalid arguments";
        return false;
    }
    if (n_blocks == 0) return true;
    LayerState& L = impl_->layers[layer];
    const size_t bytes = static_cast<size_t>(n_blocks) * kScaleBytesPerBlock;
    if (src_k_scale != nullptr) std::memcpy(L.k_scale_h, src_k_scale, bytes);
    if (src_v_scale != nullptr && L.v_scale_h != nullptr) std::memcpy(L.v_scale_h, src_v_scale, bytes);
    return true;
}

bool KvSsdTier::prepare_append(int layer, int64_t pos, std::string& err) {
    if (!impl_->ok) { err = "KvSsdTier: not initialized"; return false; }
    if (layer < 0 || layer >= impl_->cfg.n_layers || pos < 0) {
        err = "KvSsdTier::prepare_append: invalid arguments";
        return false;
    }
    const int64_t page = impl_->cfg.shapes.page_size;
    const int64_t blk = pos / page;
    if (blk >= impl_->cfg.max_blocks) return true;

    std::lock_guard<std::mutex> lk(impl_->mu);
    LayerState& L = impl_->layers[layer];
    if (pos % page != 0) {
        const uint8_t* src = nullptr;
        const int32_t sl = L.block_to_l2[blk];
        if (sl >= 0) {
            src = impl_->l2_slot_ptr(sl);
        } else if (L.block_on_disk[blk] != 0) {
            const uint32_t b = static_cast<uint32_t>(blk);
            if (!L.store->read_blocks_batch(&b, 1, impl_->ssd_scratch_h, kKvSsdBlockBytes, err)) return false;
            impl_->ssd_reads.fetch_add(1, std::memory_order_relaxed);
            src = impl_->ssd_scratch_h;
        }
        if (src != nullptr) {
            const int64_t rb = blk % impl_->ring_blocks;
            std::memcpy(L.k_q_ring_h + rb * kKBytesPerBlock, src, kKBytesPerBlock);
            if (impl_->cfg.fmt == kKvHybrid) {
                std::memcpy(L.v_q4_ring_h + rb * kVK4BytesPerBlock, src + kKBytesPerBlock, kVK4BytesPerBlock);
            } else {
                std::memcpy(L.v_q_ring_h + rb * kVInt8BytesPerBlock, src + kKBytesPerBlock, kVInt8BytesPerBlock);
            }
        }
    }
    for (int64_t sl = 0; sl < impl_->l2_slots_n; ++sl) {
        if (impl_->l2_slots[sl].layer == layer && impl_->l2_slots[sl].block >= blk) {
            L.block_to_l2[impl_->l2_slots[sl].block] = -1;
            impl_->l2_slots[sl] = L2Slot{};
        }
    }
    std::fill(L.block_on_disk.begin() + blk, L.block_on_disk.end(), uint8_t{0});
    return true;
}

KvSsdStats KvSsdTier::stats() const {
    return {
        impl_->l2_hits.load(std::memory_order_relaxed),
        impl_->ssd_reads.load(std::memory_order_relaxed),
        impl_->ssd_writes.load(std::memory_order_relaxed),
        impl_->dirty_evictions.load(std::memory_order_relaxed),
    };
}

bool KvSsdTier::uses_io_uring() const {
    return !impl_->layers.empty() && impl_->layers[0].store && impl_->layers[0].store->uses_io_uring();
}

bool KvSsdTier::bypasses_cache() const {
    return !impl_->layers.empty() && impl_->layers[0].store && impl_->layers[0].store->bypasses_cache();
}

void kv_ssd_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host_scales, int fmt,
                    const KvSsdLayerView& view, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream) {
    if (n_q <= 0) return;
    if (fmt != kKvInt8 && fmt != kKvHybrid) {
        basalt::log::error("basalt", "kv_ssd_resolve: unsupported KV format %d", fmt);
        std::exit(1);
    }
    kv_stream_resolve_map(m, ids, steps, n_q, cap, s, stream);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    ssd_wait_kernel<<<1, 256, 0, cs>>>(m.ctl, m.miss_block, view.doorbell_dev);
    check_last("ssd_wait");
    ssd_copy_kernel<<<96, 128, 0, cs>>>(m, slots, host_scales, fmt, view.staging_codes_dev);
    check_last("ssd_copy");
}

}  // namespace basalt::kernels
