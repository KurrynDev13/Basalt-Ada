// src/ngram/row_file.cpp - see include/basalt/ngram/row_file.hpp.
#include "basalt/ngram/row_file.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace basalt::ngram {

namespace {

struct Header {
    char magic[8] = {'B', 'S', 'L', 'T', 'R', 'O', 'W', '1'};
    uint64_t table = 0;
    uint32_t row_bytes = 0;
    uint32_t zero = 0;
};
struct Block {
    uint32_t count = 0;
    uint32_t row_bytes = 0;
    uint64_t sum = 0;
};
constexpr uint32_t kMaxBlock = 1u << 20;   // rows; a count above it is damage

uint64_t hash(const void* p, size_t n, uint64_t h) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (; n > 0;) {
        uint64_t w = 0;
        const size_t k = std::min<size_t>(n, 8);
        std::memcpy(&w, b, k);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32;
        b += k;
        n -= k;
    }
    return h;
}
uint64_t block_sum(uint64_t table, const uint32_t* rows, const uint8_t* bytes, size_t n, uint32_t rb) {
    return hash(bytes, n * rb, hash(rows, n * sizeof(uint32_t), table ^ n));
}

}  // namespace

uint64_t RowFile::table_id(const std::string& path, uint64_t offset, uint64_t n_rows, uint32_t row_bytes) {
    const uint64_t bytes = n_rows * row_bytes;
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return 0;
    uint64_t h = hash(&n_rows, sizeof n_rows, row_bytes);
    uint8_t page[4096];
    const uint64_t n = std::min<uint64_t>(bytes, sizeof page);
    for (uint64_t i = 0; i < 64 && h != 0; ++i)
        h = platform::pread_all(fd, page, n, offset + (bytes - n) / 63 * i) ? hash(page, (size_t) n, h) : 0;
    platform::close_fd(fd);
    return h;
}

bool RowFile::start(std::string& err) {
    if (f_ != nullptr) std::fclose(f_);
    f_ = platform::open_file_utf8(path_, "w+b");
    if (f_ != nullptr) {
        // the file holds model-derived rows: an engine's own permissions, not the process umask's
        std::error_code ec;
        std::filesystem::permissions(path_, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write,
                                     std::filesystem::perm_options::replace, ec);
    }
    Header h;
    h.table = id_;
    h.row_bytes = row_bytes_;
    end_ = sizeof h;
    rows_ = 0;
    if (f_ != nullptr && std::fwrite(&h, sizeof h, 1, f_) == 1 && std::fflush(f_) == 0) return true;
    err = "cannot write " + path_;
    close();
    return false;
}

bool RowFile::open(const std::string& path, uint64_t table_id, uint32_t row_bytes, std::string& err) {
    close();
    path_ = path;
    id_ = table_id;
    row_bytes_ = row_bytes;
    uint64_t size = 0;
    if (!platform::file_size(path, size) || size == 0) {
        const size_t cut = path.find_last_of("/\\");
        if (cut != std::string::npos && cut > 0) (void) platform::make_dirs(path.substr(0, cut));
        return start(err);
    }
    f_ = platform::open_file_utf8(path, "r+b");
    Header h, want;
    if (f_ == nullptr || std::fread(&h, sizeof h, 1, f_) != 1 || std::memcmp(h.magic, want.magic, sizeof h.magic) != 0) {
        err = path + (f_ == nullptr ? " cannot be opened" : " is not a file of n-gram rows");
        close();
        return false;
    }
    if (h.table != table_id || h.row_bytes != row_bytes) return start(err);
    end_ = sizeof h;
    return true;
}

void RowFile::close() {
    if (f_ != nullptr) std::fclose(f_);
    f_ = nullptr;
    end_ = rows_ = 0;
}

uint64_t RowFile::load(const std::function<bool(const uint32_t*, const uint8_t*, size_t)>& take) {
    if (f_ == nullptr) return 0;
    std::vector<uint32_t> rows;
    std::vector<uint8_t> bytes;
    end_ = sizeof(Header);
    rows_ = 0;
    if (platform::fseek64(f_, (int64_t) end_) != 0) return 0;
    bool more = true;
    for (Block b; std::fread(&b, sizeof b, 1, f_) == 1;) {
        if (b.count == 0 || b.count > kMaxBlock || b.row_bytes != row_bytes_) break;
        rows.resize(b.count);
        bytes.resize((size_t) b.count * row_bytes_);
        if (std::fread(rows.data(), sizeof(uint32_t), b.count, f_) != b.count ||
            std::fread(bytes.data(), row_bytes_, b.count, f_) != b.count ||
            block_sum(id_, rows.data(), bytes.data(), b.count, row_bytes_) != b.sum)
            break;
        end_ += sizeof b + (uint64_t) b.count * (sizeof(uint32_t) + row_bytes_);
        rows_ += b.count;
        // a reader that has enough still has the blocks counted: the next append goes after the last of them
        more = more && take(rows.data(), bytes.data(), b.count);
    }
    return rows_;
}

bool RowFile::append(const uint32_t* rows, const uint8_t* bytes, size_t n) {
    if (f_ == nullptr) return false;
    for (size_t at = 0; at < n;) {
        Block b;
        b.count = (uint32_t) std::min<size_t>(n - at, kMaxBlock);
        b.row_bytes = row_bytes_;
        b.sum = block_sum(id_, rows + at, bytes + at * row_bytes_, b.count, row_bytes_);
        if (platform::fseek64(f_, (int64_t) end_) != 0 || std::fwrite(&b, sizeof b, 1, f_) != 1 ||
            std::fwrite(rows + at, sizeof(uint32_t), b.count, f_) != b.count ||
            std::fwrite(bytes + at * row_bytes_, row_bytes_, b.count, f_) != b.count || std::fflush(f_) != 0)
            return false;
        end_ += sizeof b + (uint64_t) b.count * (sizeof(uint32_t) + row_bytes_);
        rows_ += b.count;
        at += b.count;
    }
    return true;
}

bool RowFile::rewrite(const std::function<bool(RowFile&)>& fill) {
    if (f_ == nullptr) return false;
    const std::string path = path_, fresh = path_ + ".new";
    const uint64_t id = id_;
    const uint32_t rb = row_bytes_;
    std::string err;
    bool ok = false;
    {
        RowFile next;
        next.path_ = fresh;
        next.id_ = id;
        next.row_bytes_ = rb;
        ok = next.start(err) && fill(next);
    }
    close();
    ok = ok && platform::rename_replace(fresh, path);
    if (!ok) (void) platform::remove_file(fresh);
    if (!open(path, id, rb, err)) return false;
    (void) load([](const uint32_t*, const uint8_t*, size_t) { return false; });   // its end
    return ok;
}

}  // namespace basalt::ngram
