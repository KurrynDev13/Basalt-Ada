// include/basalt/ngram/table_ram.hpp - the part of the n-gram table that the machine's free RAM holds.
//
// A prompt read for the first time asks for 16 rows a token on 16 different pages: 32,000 tokens are some 250,000 random
// 4 KiB reads, more than the GPU's whole work on them where the SSD does 60,000 a second. The rows are hashed over the table,
// so no part of it is hot; every GiB of it in memory answers the same share of the rows.
//
// The table is mapped in pieces of 64 MiB, which a thread of its own reads while the engine leaves the SSD alone. The pages
// are the file's own: nothing is written, nothing counts against the commit limit, and the system may take them back at any
// time. The thread also gives pieces back by itself, well before the machine runs short (`Options::keep_free`), and takes
// them again once there is room.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>

namespace basalt::ngram {

class TableRam {
public:
    static constexpr uint64_t PIECE = 64ull << 20;

    struct Options {
        uint64_t limit = ~0ull;                   ///< the most bytes of the table to hold
        uint64_t keep_free = 0;                   ///< available RAM under which pieces are given back
        std::function<uint64_t()> available;      ///< the RAM a new piece can come from (a test's; the system's when empty)
        std::function<bool()> busy;               ///< whether requested rows are being read, or a prompt was just asked for: the filling waits
        int poll_ms = 100;                        ///< how often it looks
        int again_ms = 15000;                     ///< after giving pieces back it takes none for this long
    };

    TableRam();
    ~TableRam();
    TableRam(const TableRam&) = delete;
    TableRam& operator=(const TableRam&) = delete;

    /// Holds `[offset, offset + bytes)` of the file at `path` as far as there is room. False when its thread cannot start.
    bool start(const std::string& path, uint64_t offset, uint64_t bytes, const Options& opt, std::string& err);
    void stop();

    /// Copies `n` bytes at `at` (from the table's start) when they are in memory; false when any of them is not.
    bool read(uint64_t at, uint32_t n, uint8_t* dst) const {
        const uint64_t s = at / PIECE, in = at % PIECE;
        if (in + n <= PIECE) return copy(s, in, n, dst);
        const uint32_t head = (uint32_t) (PIECE - in);
        return copy(s, in, head, dst) && copy(s + 1, 0, n - head, dst + head);
    }
    /// Starts the cache line of `at` on its way to the CPU, when it is in memory.
    void prefetch(uint64_t at) const;
    /// Bytes of the table in memory now.
    uint64_t held() const { return held_.load(std::memory_order_relaxed); }

private:
    static constexpr uint32_t READY = 1u << 31;
    struct Piece {
        mutable std::atomic<uint32_t> state{0};   // READY, and the readers inside
        std::atomic<const uint8_t*> data{nullptr};
    };
    bool copy(uint64_t s, uint64_t in, uint32_t n, uint8_t* dst) const {
        if (s >= n_pieces_) return false;
        const Piece& p = pieces_[s];
        const bool ready = (p.state.fetch_add(1, std::memory_order_acquire) & READY) != 0;
        if (ready) std::memcpy(dst, p.data.load(std::memory_order_relaxed) + in, n);
        p.state.fetch_sub(1, std::memory_order_release);
        return ready;
    }
    void loop();
    bool fill(uint64_t s);
    void drop(uint64_t s);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<Piece[]> pieces_;
    uint64_t n_pieces_ = 0;
    std::atomic<uint64_t> held_{0};
};

}  // namespace basalt::ngram
