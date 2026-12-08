// src/platform/kv_ssd_store.cpp - see include/basalt/platform/kv_ssd_store.hpp.
#include "basalt/platform/kv_ssd_store.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <unistd.h>
#if defined(BASALT_HAS_IO_URING)
#include <liburing.h>
#include <sys/uio.h>
#endif
#elif defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {

std::string parent_dir(const std::string& p) {
    const size_t pos = p.find_last_of("/\\");
    return pos == std::string::npos ? std::string(".") : (pos == 0 ? std::string("/") : p.substr(0, pos));
}

bool valid_alignment(const void* ptr, size_t stride, bool require_aligned) {
    if (!require_aligned) return true;
    const uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
    return (u % kKvSsdBlockBytes) == 0 && (stride % kKvSsdBlockBytes) == 0;
}

#if defined(__linux__)
constexpr unsigned long kTmpfsMagic = 0x01021994ul;
std::atomic<uint64_t> g_tmp_seq{0};

void set_nocow_best_effort(int fd) {
#if defined(FS_IOC_GETFLAGS) && defined(FS_IOC_SETFLAGS) && defined(FS_NOCOW_FL)
    int flags = 0;
    if (::ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0) {
        if ((flags & FS_NOCOW_FL) == 0) {
            flags |= FS_NOCOW_FL;
            (void) ::ioctl(fd, FS_IOC_SETFLAGS, &flags);
        }
    }
#else
    (void) fd;
#endif
}

bool pread_exact(int fd, void* dst, size_t bytes, uint64_t offset, std::string& err) {
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t r = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "KvSsdStore: pread failed: " + std::string(std::strerror(errno));
            return false;
        }
        if (r == 0) {
            err = "KvSsdStore: unexpected EOF at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

bool pwrite_exact(int fd, const void* src, size_t bytes, uint64_t offset, std::string& err) {
    const uint8_t* in = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t w = ::pwrite(fd, in + done, bytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err = "KvSsdStore: pwrite failed: " + std::string(std::strerror(errno));
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}
#endif

}  // namespace

bool kv_ssd_is_tmpfs(const std::string& dir) {
#if defined(__linux__)
    std::string cur = dir.empty() ? "." : dir;
    while (!cur.empty()) {
        struct statfs sf{};
        if (::statfs(cur.c_str(), &sf) == 0) {
            return static_cast<unsigned long>(sf.f_type) == kTmpfsMagic;
        }
        if (cur == "/" || cur == ".") break;
        const std::string next = parent_dir(cur);
        if (next == cur) break;
        cur = next;
    }
#else
    (void) dir;
#endif
    return false;
}

std::string kv_ssd_default_dir() {
#if defined(_WIN32)
    const char* local = std::getenv("LOCALAPPDATA");
    if (local != nullptr && local[0] != '\0') return std::string(local) + "\\basalt\\kv_ssd";
    return temp_dir() + "\\basalt_kv_ssd";
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return std::string(xdg) + "/basalt/kv_ssd";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::string(home) + "/.cache/basalt/kv_ssd";
    }
    return "/var/tmp/basalt_kv_ssd";
#endif
}

bool kv_ssd_clone_file(const std::string& src_path, const std::string& dst_path, std::string& err) {
#if defined(__linux__)
    if (!make_dirs(parent_dir(dst_path))) {
        err = "kv_ssd_clone_file: cannot create parent directory for " + dst_path;
        return false;
    }
    const int sfd = ::open(src_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (sfd < 0) {
        err = "kv_ssd_clone_file: cannot open source " + src_path + ": " + std::strerror(errno);
        return false;
    }
    const int dfd = ::open(dst_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (dfd < 0) {
        err = "kv_ssd_clone_file: cannot open destination " + dst_path + ": " + std::strerror(errno);
        ::close(sfd);
        return false;
    }
#if defined(FICLONE)
    if (::ioctl(dfd, FICLONE, sfd) == 0) {
        ::fdatasync(dfd);
        ::close(dfd);
        ::close(sfd);
        return true;
    }
#endif
    // Fallback when cross-filesystem or filesystem lacks reflink (ext4/tmpfs).
    set_nocow_best_effort(dfd);
    std::vector<uint8_t> buf(4ull << 20);
    uint64_t off = 0;
    bool ok = true;
    while (ok) {
        const ssize_t r = ::pread(sfd, buf.data(), buf.size(), static_cast<off_t>(off));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "kv_ssd_clone_file: read failed: " + std::string(std::strerror(errno));
            ok = false;
            break;
        }
        if (r == 0) break;
        ok = pwrite_exact(dfd, buf.data(), static_cast<size_t>(r), off, err);
        off += static_cast<uint64_t>(r);
    }
    if (ok && ::fdatasync(dfd) != 0) {
        err = "kv_ssd_clone_file: fdatasync failed: " + std::string(std::strerror(errno));
        ok = false;
    }
    ::close(dfd);
    ::close(sfd);
    if (!ok) (void) ::unlink(dst_path.c_str());
    return ok;
#else
    (void) src_path;
    (void) dst_path;
    err = "kv_ssd_clone_file: unsupported on this platform";
    return false;
#endif
}

struct KvSsdStore::Impl {
    std::mutex mu;
    int fd = -1;
    bool direct = false;
    bool persistent = false;
    uint64_t blocks = 0;
    std::string path;

    void* reg_buf = nullptr;
    size_t reg_bytes = 0;

#if defined(__linux__) && defined(BASALT_HAS_IO_URING)
    struct io_uring ring{};
    bool ring_ready = false;
    bool file_registered = false;
    bool buf_registered = false;
#endif

    void close_locked() {
#if defined(__linux__) && defined(BASALT_HAS_IO_URING)
        if (ring_ready) {
            if (buf_registered) {
                (void) io_uring_unregister_buffers(&ring);
                buf_registered = false;
            }
            if (file_registered) {
                (void) io_uring_unregister_files(&ring);
                file_registered = false;
            }
            io_uring_queue_exit(&ring);
            ring_ready = false;
        }
#endif
        reg_buf = nullptr;
        reg_bytes = 0;
#if defined(__linux__)
        if (fd >= 0) ::close(fd);
#elif !defined(_WIN32)
        if (fd >= 0) ::close(fd);
#endif
        fd = -1;
        direct = false;
        persistent = false;
        blocks = 0;
        path.clear();
    }

#if defined(__linux__)
    bool init_ring_locked() {
#if defined(BASALT_HAS_IO_URING)
        const int rc = io_uring_queue_init(kKvSsdMaxBatch, &ring, 0);
        if (rc == 0) {
            ring_ready = true;
            if (io_uring_register_files(&ring, &fd, 1) == 0) {
                file_registered = true;
            }
            return true;
        }
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            basalt::log::warn("kv_ssd", "io_uring_queue_init unavailable (%s); falling back to synchronous O_DIRECT",
                              std::strerror(-rc));
        }
#endif
        return false;
    }

    bool in_registered_buf(const void* ptr, size_t bytes) const {
#if defined(BASALT_HAS_IO_URING)
        if (!ring_ready || !buf_registered || reg_buf == nullptr || bytes > reg_bytes) return false;
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t base = reinterpret_cast<uintptr_t>(reg_buf);
        return p >= base && (p - base) <= (reg_bytes - bytes);
#else
        (void) ptr;
        (void) bytes;
        return false;
#endif
    }

#if defined(BASALT_HAS_IO_URING)
    bool submit_and_wait_batch(uint32_t expected_total, const uint32_t* expected_lens, std::string& err) {
        int sub = 0;
        do {
            sub = io_uring_submit_and_wait(&ring, expected_total);
        } while (sub == -EINTR);
        if (sub < 0) {
            err = "KvSsdStore: io_uring_submit_and_wait failed: " + std::string(std::strerror(-sub));
            return false;
        }
        bool ok = true;
        for (uint32_t done = 0; done < expected_total; ++done) {
            struct io_uring_cqe* cqe = nullptr;
            int wrc = 0;
            do {
                wrc = io_uring_wait_cqe(&ring, &cqe);
            } while (wrc == -EINTR);
            if (wrc < 0 || cqe == nullptr) {
                err = "KvSsdStore: io_uring_wait_cqe failed: " + std::string(std::strerror(wrc < 0 ? -wrc : EIO));
                ok = false;
                break;
            }
            const uint32_t idx = static_cast<uint32_t>(io_uring_cqe_get_data64(cqe));
            const int32_t res = cqe->res;
            const uint32_t want = expected_lens[idx];
            io_uring_cqe_seen(&ring, cqe);
            if (res < 0 && ok) {
                err = "KvSsdStore: io_uring op failed: " + std::string(std::strerror(-res));
                ok = false;
            } else if (static_cast<uint32_t>(res) != want && ok) {
                err = "KvSsdStore: short io_uring transfer (" + std::to_string(res) + " of " +
                      std::to_string(want) + " bytes)";
                ok = false;
            }
        }
        return ok;
    }
#endif
#endif
};

KvSsdStore::KvSsdStore() : impl_(new Impl) {}
KvSsdStore::~KvSsdStore() {
    close();
    delete impl_;
}

bool KvSsdStore::open_temp(const std::string& dir, std::string& err, bool allow_tmpfs) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();

    const std::string d = dir.empty() ? kv_ssd_default_dir() : dir;
    if (!make_dirs(d)) {
        err = "KvSsdStore: cannot create directory " + d;
        return false;
    }
    if (!allow_tmpfs && kv_ssd_is_tmpfs(d)) {
        err = "KvSsdStore: " + d + " is mounted on tmpfs (RAM); pass --kv-ssd-dir on SSD storage";
        return false;
    }
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string tmp = d + "/basalt-kv-" + std::to_string(::getpid()) + "-" + std::to_string(seq) + ".tmp";
    int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) {
        err = "KvSsdStore: cannot create temp file in " + d + ": " + std::strerror(errno);
        return false;
    }
    set_nocow_best_effort(fd);
    bool direct = false;
    const int direct_fd = ::open(tmp.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC);
    if (direct_fd >= 0) {
        ::close(fd);
        fd = direct_fd;
        direct = true;
    } else if (errno == EINVAL) {
        basalt::log::warn("kv_ssd", "%s rejected O_DIRECT; falling back to buffered I/O", d.c_str());
    }
    (void) ::unlink(tmp.c_str());

    impl_->fd = fd;
    impl_->direct = direct;
    impl_->persistent = false;
    impl_->blocks = 0;
    impl_->path = tmp;
    (void) impl_->init_ring_locked();
    return true;
#else
    (void) dir;
    (void) allow_tmpfs;
    err = "KvSsdStore: not yet implemented on this OS";
    return false;
#endif
}

bool KvSsdStore::open_named(const std::string& path, bool truncate, std::string& err, bool allow_tmpfs) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();

    if (path.empty()) {
        err = "KvSsdStore: open_named requires a non-empty path";
        return false;
    }
    const std::string dir = parent_dir(path);
    if (!make_dirs(dir)) {
        err = "KvSsdStore: cannot create directory " + dir;
        return false;
    }
    if (!allow_tmpfs && kv_ssd_is_tmpfs(dir)) {
        err = "KvSsdStore: " + dir + " is mounted on tmpfs (RAM); pass --kv-ssd-dir on SSD storage";
        return false;
    }
    const int flags = O_RDWR | O_CREAT | (truncate ? O_TRUNC : 0) | O_CLOEXEC;
    int fd = ::open(path.c_str(), flags, 0600);
    if (fd < 0) {
        err = "KvSsdStore: cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = "KvSsdStore: fstat failed on " + path + ": " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    if (st.st_size == 0) set_nocow_best_effort(fd);

    bool direct = false;
    const int direct_fd = ::open(path.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC);
    if (direct_fd >= 0) {
        ::close(fd);
        fd = direct_fd;
        direct = true;
    } else if (errno == EINVAL) {
        basalt::log::warn("kv_ssd", "%s rejected O_DIRECT; falling back to buffered I/O", path.c_str());
    }

    impl_->fd = fd;
    impl_->direct = direct;
    impl_->persistent = true;
    impl_->blocks = static_cast<uint64_t>(st.st_size) / kKvSsdBlockBytes;
    impl_->path = path;
    (void) impl_->init_ring_locked();
    return true;
#else
    (void) path;
    (void) truncate;
    (void) allow_tmpfs;
    err = "KvSsdStore: not yet implemented on this OS";
    return false;
#endif
}

void KvSsdStore::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();
}

bool KvSsdStore::is_open() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->fd >= 0;
}

bool KvSsdStore::uses_io_uring() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
#if defined(__linux__) && defined(BASALT_HAS_IO_URING)
    return impl_->fd >= 0 && impl_->ring_ready;
#else
    return false;
#endif
}

bool KvSsdStore::bypasses_cache() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->fd >= 0 && impl_->direct;
}

uint64_t KvSsdStore::file_blocks() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->blocks;
}

const std::string& KvSsdStore::path() const { return impl_->path; }

bool KvSsdStore::register_buffer(void* aligned_buf, size_t bytes, std::string& err) {
#if defined(__linux__) && defined(BASALT_HAS_IO_URING)
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0) {
        err = "KvSsdStore: register_buffer called while closed";
        return false;
    }
    if (impl_->ring_ready && impl_->buf_registered) {
        (void) io_uring_unregister_buffers(&impl_->ring);
        impl_->buf_registered = false;
    }
    impl_->reg_buf = aligned_buf;
    impl_->reg_bytes = bytes;
    if (impl_->ring_ready && aligned_buf != nullptr && bytes > 0) {
        struct iovec iov{};
        iov.iov_base = aligned_buf;
        iov.iov_len = bytes;
        const int rc = io_uring_register_buffers(&impl_->ring, &iov, 1);
        if (rc == 0) {
            impl_->buf_registered = true;
        } else {
            // Non-fatal: reads still execute via unfixed IORING_OP_READ.
            basalt::log::warn("kv_ssd", "io_uring_register_buffers (%zu B) failed: %s",
                              bytes, std::strerror(-rc));
        }
    }
    return true;
#else
    (void) aligned_buf;
    (void) bytes;
    (void) err;
    return true;
#endif
}

bool KvSsdStore::read_blocks_batch(const uint32_t* blocks, uint32_t count, void* dst_buf, size_t dst_stride,
                                   std::string& err) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0) {
        err = "KvSsdStore: read called while closed";
        return false;
    }
    if (count == 0) return true;
    if (blocks == nullptr || dst_buf == nullptr || dst_stride < kKvSsdBlockBytes ||
        !valid_alignment(dst_buf, dst_stride, impl_->direct)) {
        err = "KvSsdStore: invalid or unaligned buffer in read_blocks_batch";
        return false;
    }
    uint8_t* dst = static_cast<uint8_t*>(dst_buf);
    uint32_t done = 0;
#if defined(BASALT_HAS_IO_URING)
    if (impl_->ring_ready) {
        uint32_t expected_lens[kKvSsdMaxBatch];
        while (done < count) {
            const uint32_t n = std::min(count - done, kKvSsdMaxBatch);
            for (uint32_t i = 0; i < n; ++i) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
                if (sqe == nullptr) {
                    err = "KvSsdStore: io_uring SQ ring exhausted";
                    return false;
                }
                const uint64_t off = static_cast<uint64_t>(blocks[done + i]) * kKvSsdBlockBytes;
                uint8_t* p = dst + static_cast<size_t>(done + i) * dst_stride;
                const int target_fd = impl_->file_registered ? 0 : impl_->fd;
                if (impl_->in_registered_buf(p, kKvSsdBlockBytes)) {
                    io_uring_prep_read_fixed(sqe, target_fd, p, kKvSsdBlockBytes, off, 0);
                } else {
                    io_uring_prep_read(sqe, target_fd, p, kKvSsdBlockBytes, off);
                }
                if (impl_->file_registered) sqe->flags |= IOSQE_FIXED_FILE;
                io_uring_sqe_set_data64(sqe, i);
                expected_lens[i] = kKvSsdBlockBytes;
            }
            if (!impl_->submit_and_wait_batch(n, expected_lens, err)) return false;
            done += n;
        }
        return true;
    }
#endif
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t off = static_cast<uint64_t>(blocks[i]) * kKvSsdBlockBytes;
        if (!pread_exact(impl_->fd, dst + static_cast<size_t>(i) * dst_stride, kKvSsdBlockBytes, off, err)) {
            return false;
        }
    }
    return true;
#else
    (void) blocks;
    (void) count;
    (void) dst_buf;
    (void) dst_stride;
    err = "KvSsdStore: not implemented on this OS";
    return false;
#endif
}

bool KvSsdStore::write_blocks_contig(uint32_t start_block, uint32_t count, const void* src_buf, std::string& err) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0) {
        err = "KvSsdStore: write called while closed";
        return false;
    }
    if (count == 0) return true;
    if (src_buf == nullptr || !valid_alignment(src_buf, kKvSsdBlockBytes, impl_->direct)) {
        err = "KvSsdStore: invalid or unaligned buffer in write_blocks_contig";
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(src_buf);
    constexpr uint32_t kChunkBlocks = 256;   // 1 MiB per SQE
#if defined(BASALT_HAS_IO_URING)
    if (impl_->ring_ready) {
        uint32_t expected_lens[kKvSsdMaxBatch];
        uint32_t written = 0;
        while (written < count) {
            uint32_t sqes = 0;
            while (written < count && sqes < 32) {
                const uint32_t nblk = std::min(count - written, kChunkBlocks);
                const uint32_t nbytes = nblk * kKvSsdBlockBytes;
                const uint64_t off = static_cast<uint64_t>(start_block + written) * kKvSsdBlockBytes;
                const uint8_t* p = src + static_cast<size_t>(written) * kKvSsdBlockBytes;
                struct io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
                if (sqe == nullptr) {
                    err = "KvSsdStore: io_uring SQ ring exhausted";
                    return false;
                }
                const int target_fd = impl_->file_registered ? 0 : impl_->fd;
                if (impl_->in_registered_buf(p, nbytes)) {
                    io_uring_prep_write_fixed(sqe, target_fd, p, nbytes, off, 0);
                } else {
                    io_uring_prep_write(sqe, target_fd, p, nbytes, off);
                }
                if (impl_->file_registered) sqe->flags |= IOSQE_FIXED_FILE;
                io_uring_sqe_set_data64(sqe, sqes);
                expected_lens[sqes++] = nbytes;
                written += nblk;
            }
            if (!impl_->submit_and_wait_batch(sqes, expected_lens, err)) return false;
        }
        impl_->blocks = std::max(impl_->blocks, static_cast<uint64_t>(start_block) + count);
        return true;
    }
#endif
    uint32_t written = 0;
    while (written < count) {
        const uint32_t nblk = std::min(count - written, kChunkBlocks * 4);
        const size_t nbytes = static_cast<size_t>(nblk) * kKvSsdBlockBytes;
        const uint64_t off = static_cast<uint64_t>(start_block + written) * kKvSsdBlockBytes;
        if (!pwrite_exact(impl_->fd, src + static_cast<size_t>(written) * kKvSsdBlockBytes, nbytes, off, err)) {
            return false;
        }
        written += nblk;
    }
    impl_->blocks = std::max(impl_->blocks, static_cast<uint64_t>(start_block) + count);
    return true;
#else
    (void) start_block;
    (void) count;
    (void) src_buf;
    err = "KvSsdStore: not implemented on this OS";
    return false;
#endif
}

bool KvSsdStore::write_blocks_batch(const uint32_t* blocks, uint32_t count, const void* src_buf, size_t src_stride,
                                    std::string& err) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0) {
        err = "KvSsdStore: write_batch called while closed";
        return false;
    }
    if (count == 0) return true;
    if (blocks == nullptr || src_buf == nullptr || src_stride < kKvSsdBlockBytes ||
        !valid_alignment(src_buf, src_stride, impl_->direct)) {
        err = "KvSsdStore: invalid or unaligned buffer in write_blocks_batch";
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(src_buf);
    uint64_t max_end = impl_->blocks;
    for (uint32_t i = 0; i < count; ++i) {
        max_end = std::max(max_end, static_cast<uint64_t>(blocks[i]) + 1);
    }
#if defined(BASALT_HAS_IO_URING)
    if (impl_->ring_ready) {
        uint32_t expected_lens[kKvSsdMaxBatch];
        uint32_t done = 0;
        while (done < count) {
            const uint32_t n = std::min(count - done, kKvSsdMaxBatch);
            for (uint32_t i = 0; i < n; ++i) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
                if (sqe == nullptr) {
                    err = "KvSsdStore: io_uring SQ ring exhausted";
                    return false;
                }
                const uint64_t off = static_cast<uint64_t>(blocks[done + i]) * kKvSsdBlockBytes;
                const uint8_t* p = src + static_cast<size_t>(done + i) * src_stride;
                const int target_fd = impl_->file_registered ? 0 : impl_->fd;
                if (impl_->in_registered_buf(p, kKvSsdBlockBytes)) {
                    io_uring_prep_write_fixed(sqe, target_fd, p, kKvSsdBlockBytes, off, 0);
                } else {
                    io_uring_prep_write(sqe, target_fd, p, kKvSsdBlockBytes, off);
                }
                if (impl_->file_registered) sqe->flags |= IOSQE_FIXED_FILE;
                io_uring_sqe_set_data64(sqe, i);
                expected_lens[i] = kKvSsdBlockBytes;
            }
            if (!impl_->submit_and_wait_batch(n, expected_lens, err)) return false;
            done += n;
        }
        impl_->blocks = max_end;
        return true;
    }
#endif
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t off = static_cast<uint64_t>(blocks[i]) * kKvSsdBlockBytes;
        if (!pwrite_exact(impl_->fd, src + static_cast<size_t>(i) * src_stride, kKvSsdBlockBytes, off, err)) {
            return false;
        }
    }
    impl_->blocks = max_end;
    return true;
#else
    (void) blocks;
    (void) count;
    (void) src_buf;
    (void) src_stride;
    err = "KvSsdStore: not implemented on this OS";
    return false;
#endif
}

bool KvSsdStore::sync(std::string& err) {
#if defined(__linux__)
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->fd < 0) return true;
    if (::fdatasync(impl_->fd) != 0) {
        err = "KvSsdStore: fdatasync failed: " + std::string(std::strerror(errno));
        return false;
    }
    return true;
#else
    (void) err;
    return true;
#endif
}

}  // namespace basalt::platform
