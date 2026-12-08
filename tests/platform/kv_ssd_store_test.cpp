// tests/platform/kv_ssd_store_test.cpp - unit test for KvSsdStore (io_uring, O_DIRECT, persistent & reflink files).
#include "basalt/platform/kv_ssd_store.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using basalt::platform::kKvSsdBlockBytes;
using basalt::platform::KvSsdStore;
using basalt::platform::kv_ssd_alloc_aligned;
using basalt::platform::kv_ssd_clone_file;
using basalt::platform::kv_ssd_free_aligned;
using basalt::platform::kv_ssd_is_tmpfs;

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void fill_block(uint8_t* dst, uint32_t block_idx, uint64_t epoch) {
    uint64_t* words = reinterpret_cast<uint64_t*>(dst);
    constexpr size_t n_words = kKvSsdBlockBytes / sizeof(uint64_t);
    for (size_t i = 0; i < n_words; ++i) {
        words[i] = splitmix64((static_cast<uint64_t>(block_idx) << 20) ^ (epoch << 40) ^ i);
    }
}

bool check_block(const uint8_t* got, uint32_t block_idx, uint64_t epoch, uint32_t& mismatch_off) {
    uint8_t expected[kKvSsdBlockBytes];
    fill_block(expected, block_idx, epoch);
    if (std::memcmp(got, expected, kKvSsdBlockBytes) == 0) return true;
    for (uint32_t i = 0; i < kKvSsdBlockBytes; ++i) {
        if (got[i] != expected[i]) {
            mismatch_off = i;
            break;
        }
    }
    return false;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    explicit AlignedBuf(size_t bytes) : ptr(static_cast<uint8_t*>(kv_ssd_alloc_aligned(bytes))) {}
    ~AlignedBuf() { kv_ssd_free_aligned(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

}  // namespace

int main() {
    const std::string base = std::string(BASALT_TEST_TMPDIR) + "/kv_ssd_store_test_dir";
    basalt::platform::make_dirs(base);

    // 1. Verify tmpfs guard if /tmp is tmpfs on this host.
    if (kv_ssd_is_tmpfs("/tmp")) {
        KvSsdStore guarded;
        std::string gerr;
        if (guarded.open_temp("/tmp", gerr, false)) {
            std::printf("FAIL: open_temp accepted tmpfs /tmp without allow_tmpfs\n");
            return 1;
        }
        std::printf("kv_ssd_store_test: tmpfs guard verified (%s)\n", gerr.c_str());
    }

    // 2. Ephemeral unlinked store + registered buffer + batched random read + random overwrite.
    {
        KvSsdStore store;
        std::string err;
        const bool allow_tmpfs = kv_ssd_is_tmpfs(base);
        if (!store.open_temp(base, err, allow_tmpfs)) {
            std::printf("FAIL: open_temp(%s): %s\n", base.c_str(), err.c_str());
            return 1;
        }
        constexpr uint32_t n_blocks = 2048;   // 8 MiB
        AlignedBuf src(static_cast<size_t>(n_blocks) * kKvSsdBlockBytes);
        AlignedBuf stage(64u * kKvSsdBlockBytes);
        if (!src.ptr || !stage.ptr) {
            std::printf("FAIL: aligned alloc failed\n");
            return 1;
        }
        for (uint32_t b = 0; b < n_blocks; ++b) fill_block(src.ptr + static_cast<size_t>(b) * kKvSsdBlockBytes, b, 1);

        if (!store.write_blocks_contig(0, n_blocks, src.ptr, err) || !store.sync(err)) {
            std::printf("FAIL: write_blocks_contig: %s\n", err.c_str());
            return 1;
        }
        if (!store.register_buffer(stage.ptr, 64u * kKvSsdBlockBytes, err)) {
            std::printf("FAIL: register_buffer: %s\n", err.c_str());
            return 1;
        }
        std::printf("kv_ssd_store_test: ephemeral open (uses_io_uring=%d, bypasses_cache=%d, blocks=%llu)\n",
                    store.uses_io_uring() ? 1 : 0, store.bypasses_cache() ? 1 : 0,
                    static_cast<unsigned long long>(store.file_blocks()));

        uint32_t batch[64];
        for (uint32_t round = 0; round < 16; ++round) {
            for (uint32_t i = 0; i < 64; ++i) {
                batch[i] = static_cast<uint32_t>(splitmix64(round * 1000ull + i) % n_blocks);
            }
            if (!store.read_blocks_batch(batch, 64, stage.ptr, kKvSsdBlockBytes, err)) {
                std::printf("FAIL: read_blocks_batch: %s\n", err.c_str());
                return 1;
            }
            for (uint32_t i = 0; i < 64; ++i) {
                uint32_t off = 0;
                if (!check_block(stage.ptr + static_cast<size_t>(i) * kKvSsdBlockBytes, batch[i], 1, off)) {
                    std::printf("FAIL: ephemeral mismatch block %u off %u\n", batch[i], off);
                    return 1;
                }
            }
        }

        // Overwrite 32 distinct blocks randomly (within registered stage buffer).
        uint32_t ow_blocks[32];
        for (uint32_t i = 0; i < 32; ++i) {
            ow_blocks[i] = (i * 61u + 7u) % n_blocks;
            fill_block(stage.ptr + static_cast<size_t>(i) * kKvSsdBlockBytes, ow_blocks[i], 2);
        }
        if (!store.write_blocks_batch(ow_blocks, 32, stage.ptr, kKvSsdBlockBytes, err) || !store.sync(err)) {
            std::printf("FAIL: write_blocks_batch: %s\n", err.c_str());
            return 1;
        }
        AlignedBuf verify_buf(32u * kKvSsdBlockBytes);
        if (!store.read_blocks_batch(ow_blocks, 32, verify_buf.ptr, kKvSsdBlockBytes, err)) {
            std::printf("FAIL: verify overwrite read: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t i = 0; i < 32; ++i) {
            uint32_t off = 0;
            if (!check_block(verify_buf.ptr + static_cast<size_t>(i) * kKvSsdBlockBytes, ow_blocks[i], 2, off)) {
                std::printf("FAIL: overwrite mismatch block %u off %u\n", ow_blocks[i], off);
                return 1;
            }
        }
        store.close();
    }

    // 3. Persistent open_named + close + cold reopen + FICLONE reflink isolation.
    const std::string p1 = base + "/session_base.kvssd";
    const std::string p2 = base + "/session_branch.kvssd";
    basalt::platform::remove_file(p1);
    basalt::platform::remove_file(p2);
    {
        constexpr uint32_t n_blocks = 512;
        AlignedBuf buf(static_cast<size_t>(n_blocks) * kKvSsdBlockBytes);
        for (uint32_t b = 0; b < n_blocks; ++b) fill_block(buf.ptr + static_cast<size_t>(b) * kKvSsdBlockBytes, b, 3);

        KvSsdStore wstore;
        std::string err;
        const bool allow_tmpfs = kv_ssd_is_tmpfs(base);
        if (!wstore.open_named(p1, true, err, allow_tmpfs) ||
            !wstore.write_blocks_contig(0, n_blocks, buf.ptr, err) || !wstore.sync(err)) {
            std::printf("FAIL: open_named write: %s\n", err.c_str());
            return 1;
        }
        wstore.close();

        KvSsdStore rstore;
        if (!rstore.open_named(p1, false, err, allow_tmpfs)) {
            std::printf("FAIL: open_named reopen: %s\n", err.c_str());
            return 1;
        }
        if (rstore.file_blocks() < n_blocks) {
            std::printf("FAIL: reopened file_blocks=%llu < %u\n",
                        static_cast<unsigned long long>(rstore.file_blocks()), n_blocks);
            return 1;
        }
        AlignedBuf rbuf(static_cast<size_t>(n_blocks) * kKvSsdBlockBytes);
        std::vector<uint32_t> idxs(n_blocks);
        for (uint32_t b = 0; b < n_blocks; ++b) idxs[b] = b;
        if (!rstore.read_blocks_batch(idxs.data(), n_blocks, rbuf.ptr, kKvSsdBlockBytes, err)) {
            std::printf("FAIL: reopened read_blocks_batch: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t b = 0; b < n_blocks; ++b) {
            uint32_t off = 0;
            if (!check_block(rbuf.ptr + static_cast<size_t>(b) * kKvSsdBlockBytes, b, 3, off)) {
                std::printf("FAIL: reopened mismatch block %u off %u\n", b, off);
                return 1;
            }
        }
        rstore.close();

        // Clone p1 -> p2, mutate p2 blocks 0..15, confirm p1 stays bit-exact (reflink copy-on-write safety).
        if (!kv_ssd_clone_file(p1, p2, err)) {
            std::printf("FAIL: kv_ssd_clone_file: %s\n", err.c_str());
            return 1;
        }
        KvSsdStore bstore;
        if (!bstore.open_named(p2, false, err, allow_tmpfs)) {
            std::printf("FAIL: open_named clone: %s\n", err.c_str());
            return 1;
        }
        AlignedBuf patch(16u * kKvSsdBlockBytes);
        uint32_t p_idx[16];
        for (uint32_t i = 0; i < 16; ++i) {
            p_idx[i] = i;
            fill_block(patch.ptr + static_cast<size_t>(i) * kKvSsdBlockBytes, i, 99);
        }
        if (!bstore.write_blocks_batch(p_idx, 16, patch.ptr, kKvSsdBlockBytes, err) || !bstore.sync(err)) {
            std::printf("FAIL: mutate cloned file: %s\n", err.c_str());
            return 1;
        }
        bstore.close();

        KvSsdStore check_orig;
        if (!check_orig.open_named(p1, false, err, allow_tmpfs) ||
            !check_orig.read_blocks_batch(p_idx, 16, rbuf.ptr, kKvSsdBlockBytes, err)) {
            std::printf("FAIL: read original after clone mutation: %s\n", err.c_str());
            return 1;
        }
        for (uint32_t i = 0; i < 16; ++i) {
            uint32_t off = 0;
            if (!check_block(rbuf.ptr + static_cast<size_t>(i) * kKvSsdBlockBytes, i, 3, off)) {
                std::printf("FAIL: original corrupted after clone mutation block %u\n", i);
                return 1;
            }
        }
    }
    basalt::platform::remove_file(p1);
    basalt::platform::remove_file(p2);

    std::printf("kv_ssd_store_test: ALL PASS\n");
    return 0;
}
