// include/basalt/platform/kv_ssd_store.hpp - batched O_DIRECT + io_uring block storage for KV cache tiers.
//
// Stores 4,096-byte KV blocks in either an unlinked temporary file (`open_temp`) or a named persistent session file
// (`open_named`) on a regular filesystem without claiming an exclusive SSD or kernel module. On Linux, uses
// `liburing` (registered fixed file + registered staging buffers for `IORING_OP_READ_FIXED` / `IORING_OP_WRITE_FIXED`),
// `O_DIRECT` (bypassing the OS page cache), `FS_NOCOW_FL` on newly created files (avoiding `btrfs` CoW/compression
// overhead), and refuses `tmpfs` by default so KV pages do not silently consume RAM.
//
// Alignment contract when `bypasses_cache()` is true: buffer pointers and `dst_stride` / `src_stride` passed to
// batch/contiguous read & write calls must be multiples of `kKvSsdBlockBytes` (4096).
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

inline constexpr uint32_t kKvSsdBlockBytes = 4096;
inline constexpr uint32_t kKvSsdMaxBatch = 256;

/// True if `dir` (or its closest existing ancestor) resides on a RAM-backed `tmpfs` mount (Linux `TMPFS_MAGIC`).
bool kv_ssd_is_tmpfs(const std::string& dir);

/// Platform default directory for `--kv-ssd` files when `--kv-ssd-dir` is unset (`$XDG_CACHE_HOME/basalt/kv_ssd` or
/// `$HOME/.cache/basalt/kv_ssd` on Linux).
std::string kv_ssd_default_dir();

/// Clones `src_path` to `dst_path` using zero-copy filesystem reflink (`FICLONE`) when supported, else copies chunks.
bool kv_ssd_clone_file(const std::string& src_path, const std::string& dst_path, std::string& err);

inline void* kv_ssd_alloc_aligned(size_t bytes) { return DirectFile::alloc_aligned(bytes); }
inline void kv_ssd_free_aligned(void* p) { DirectFile::free_aligned(p); }

class KvSsdStore {
public:
    KvSsdStore();
    ~KvSsdStore();
    KvSsdStore(const KvSsdStore&) = delete;
    KvSsdStore& operator=(const KvSsdStore&) = delete;

    /// Opens an unlinked temporary block store in `dir` (uses `kv_ssd_default_dir()` if `dir` is empty).
    bool open_temp(const std::string& dir, std::string& err, bool allow_tmpfs = false);

    /// Opens a persistent block store at `path`. Creates parent directories if needed; truncates if `truncate` is true.
    bool open_named(const std::string& path, bool truncate, std::string& err, bool allow_tmpfs = false);

    void close();

    bool is_open() const;
    bool uses_io_uring() const;
    bool bypasses_cache() const;
    uint64_t file_blocks() const;
    const std::string& path() const;

    /// Registers a 4096-aligned buffer for `IORING_OP_READ_FIXED` / `IORING_OP_WRITE_FIXED` (no-op when `!uses_io_uring()`).
    bool register_buffer(void* aligned_buf, size_t bytes, std::string& err);

    /// Reads `count` 4,096-byte blocks indexed by `blocks[i]` into `dst_buf + i * dst_stride`.
    bool read_blocks_batch(const uint32_t* blocks, uint32_t count, void* dst_buf, size_t dst_stride, std::string& err);

    /// Writes `count` contiguous 4,096-byte blocks starting at `start_block` from `src_buf`.
    bool write_blocks_contig(uint32_t start_block, uint32_t count, const void* src_buf, std::string& err);

    /// Writes `count` 4,096-byte blocks indexed by `blocks[i]` from `src_buf + i * src_stride`.
    bool write_blocks_batch(const uint32_t* blocks, uint32_t count, const void* src_buf, size_t src_stride,
                            std::string& err);

    /// Flushes modified file data to NVMe (`fdatasync`).
    bool sync(std::string& err);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace basalt::platform
