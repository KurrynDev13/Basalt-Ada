// The saved prefix of a prompt's idle output matrix. Keep it unavailable on a failed restore.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>

namespace basalt::models::mistral5 {

// Unwind an opened read even when the head has not yet been borrowed. A second
// failure here must not mask the error that ended the read.
template<class Close, class Warn>
void unwind_prompt(bool open, Close close, Warn warn) noexcept {
    if (!open) return;
    try {
        std::string err;
        if (!close(err)) warn(err.c_str());
    } catch (...) {
        warn("exception during prompt cleanup");
    }
}

class PromptHead {
public:
    bool active() const { return saved_ != nullptr; }
    size_t size() const { return size_; }

    // A pass must fit entirely inside the saved prefix. Never fall through to a
    // device allocation when carving a view into the output matrix.
    uint8_t* take(uint8_t* base, size_t bytes) {
        if (!active() || bytes > SIZE_MAX - 255) return nullptr;
        const size_t padded = (std::max<size_t>(16, bytes) + 255) & ~size_t(255);
        if (padded > size_ - used_) return nullptr;
        uint8_t* ptr = base + used_;
        used_ += padded;
        return ptr;
    }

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
        size_ = used_ = 0;
        return true;
    }

private:
    static constexpr size_t kBlock = 4 * 1024 * 1024;
    std::unique_ptr<uint8_t[]> saved_;
    size_t size_ = 0, used_ = 0;
};

}  // namespace basalt::models::mistral5
