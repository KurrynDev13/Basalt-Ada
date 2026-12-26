// The saved prefix of a prompt's idle output matrix. Keep it unavailable on a failed restore.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

namespace basalt::models::mistral5 {

class PromptHead {
public:
    bool active() const { return saved_ != nullptr; }
    size_t size() const { return size_; }

    // A lack of host scratch leaves the ordinary plan intact. A failed transfer fails the read.
    template<class Read>
    bool save(size_t bytes, Read read) {
        if (active() || bytes == 0) return false;
        const size_t check = std::min(bytes, kBlock);
        if (bytes > SIZE_MAX - check) return false;
        std::unique_ptr<uint8_t[]> p(new (std::nothrow) uint8_t[bytes + check]);
        if (!p) return true;
        if (!read(p.get(), bytes)) return false;
        size_ = bytes;
        saved_ = std::move(p);
        return true;
    }

    template<class Write, class Read>
    bool restore(Write write, Read read) {
        if (!active()) return true;
        if (!write(saved_.get(), size_)) return false;
        uint8_t* check = saved_.get() + size_;
        for (size_t offset = 0; offset < size_;) {
            const size_t n = std::min(kBlock, size_ - offset);
            if (!read(check, offset, n) || std::memcmp(check, saved_.get() + offset, n)) return false;
            offset += n;
        }
        saved_.reset();
        size_ = 0;
        return true;
    }

private:
    static constexpr size_t kBlock = 4 * 1024 * 1024;
    std::unique_ptr<uint8_t[]> saved_;
    size_t size_ = 0;
};

}  // namespace basalt::models::mistral5
