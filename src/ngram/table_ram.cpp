// src/ngram/table_ram.cpp - the part of the n-gram table that the machine's free RAM holds (table_ram.hpp).
#include "basalt/ngram/table_ram.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace basalt::ngram {

namespace {
using Clock = std::chrono::steady_clock;
constexpr uint64_t STEP = 2ull << 20;       // read and touched at a time: what a request for rows waits behind at most
constexpr uint64_t PAGE_BYTES = 4096;
constexpr int WRITING_MS = 100, WRITING_PAUSE_MS = 20;   // rows were asked for this recently (a reply is being written): a pause after each step
int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count(); }
}  // namespace

struct TableRam::Impl {
    std::string path;
    uint64_t offset = 0, bytes = 0;
    Options opt;
    std::vector<std::optional<platform::MappedFile>> views;
    std::thread thread;
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;                      // under `mu`
    int64_t again_at = 0;
    bool told = false;

    uint64_t available() const { return opt.available ? opt.available() : platform::available_memory(); }
    bool nap(int ms) {                      // false: stop
        std::unique_lock<std::mutex> lk(mu);
        return !cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return stop; });
    }
};

TableRam::TableRam() : impl_(new Impl) {}
TableRam::~TableRam() { stop(); }

bool TableRam::start(const std::string& path, uint64_t offset, uint64_t bytes, const Options& opt, std::string& err) {
    stop();
    if (bytes == 0 || opt.limit < PIECE) return true;
    Impl& m = *impl_;
    m.path = path;
    m.offset = offset;
    m.bytes = bytes;
    m.opt = opt;
    m.stop = false;
    m.told = false;
    m.again_at = 0;
    const uint64_t n = (bytes + PIECE - 1) / PIECE;
    pieces_.reset(new Piece[n]);
    n_pieces_ = n;
    m.views = std::vector<std::optional<platform::MappedFile>>(n);
    try {
        m.thread = std::thread([this] { loop(); });
    } catch (const std::exception& e) {
        err = std::string("n-gram table in RAM: cannot start its thread: ") + e.what();
        n_pieces_ = 0;
        pieces_.reset();
        return false;
    }
    return true;
}

void TableRam::stop() {
    Impl& m = *impl_;
    if (m.thread.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
        }
        m.cv.notify_all();
        m.thread.join();
    }
    for (uint64_t s = 0; s < n_pieces_; ++s) drop(s);
    m.views.clear();
    n_pieces_ = 0;
    pieces_.reset();
}

void TableRam::prefetch(uint64_t at) const {
    const uint64_t s = at / PIECE;
    if (s >= n_pieces_) return;
    if (const uint8_t* p = pieces_[s].data.load(std::memory_order_relaxed)) platform::prefetch(p + at % PIECE);
}

void TableRam::drop(uint64_t s) {
    Piece& p = pieces_[s];
    if ((p.state.fetch_and(~READY, std::memory_order_acq_rel) & READY) != 0) held_.fetch_sub(PIECE, std::memory_order_relaxed);
    while (p.state.load(std::memory_order_acquire) != 0) std::this_thread::yield();   // a copy of one row
    p.data.store(nullptr, std::memory_order_relaxed);
    impl_->views[s].reset();
}

// Reads piece `s` into memory, a step at a time. False when it was given up: a stop, too little RAM, or an unreadable file.
bool TableRam::fill(uint64_t s) {
    Impl& m = *impl_;
    platform::MapOptions mo;
    mo.offset = m.offset + s * PIECE;
    mo.bytes = std::min(PIECE, m.bytes - s * PIECE);
    mo.range_only = true;
    m.views[s] = platform::MappedFile::open_ro(m.path, nullptr, mo);
    if (!m.views[s]) return false;
    const uint8_t* d = m.views[s]->data();
    unsigned sum = 0;
    int64_t asked = -WRITING_MS;            // when rows were last being read
    for (uint64_t at = 0; at < mo.bytes; at += STEP) {
        const uint64_t n = std::min(STEP, mo.bytes - at);
        while (m.opt.busy && m.opt.busy()) {
            asked = now_ms();
            if (!m.nap(1)) {
                m.views[s].reset();
                return false;
            }
        }
        platform::advise_willneed(d + at, n);
        for (uint64_t b = 0; b < n; b += PAGE_BYTES) sum += *(const volatile uint8_t*) (d + at + b);
        if (!m.nap(now_ms() - asked < WRITING_MS ? WRITING_PAUSE_MS : 0) || m.available() < m.opt.keep_free) {
            m.views[s].reset();
            return false;
        }
    }
    (void) sum;
    pieces_[s].data.store(d, std::memory_order_relaxed);
    pieces_[s].state.fetch_or(READY, std::memory_order_release);
    held_.fetch_add(PIECE, std::memory_order_relaxed);
    return true;
}

void TableRam::loop() {
    Impl& m = *impl_;
    const uint64_t most = std::min<uint64_t>(n_pieces_, m.opt.limit / PIECE);
    uint64_t have = 0;                      // pieces [0, have) are held
    const int64_t t0 = now_ms();
    for (;;) {
        const uint64_t avail = m.available(), keep = m.opt.keep_free;
        if (avail < keep && have > 0) {     // back over the line by a GiB, so the next look finds room
            uint64_t give = (keep - avail + (1ull << 30) + PIECE - 1) / PIECE;
            for (; give > 0 && have > 0; --give) drop(--have);
            m.again_at = now_ms() + m.opt.again_ms;
        }
        // a piece only with two GiB over the line: what others take in a moment comes from there
        const bool room = have < most && avail > keep + (2ull << 30) + PIECE && now_ms() >= m.again_at;
        if (room && fill(have)) {
            ++have;
            continue;
        }
        if (!m.told && have > 0 && !room) {
            m.told = true;
            basalt::log::info("basalt", "n-gram table: %.1f of %.1f GiB held in free RAM after %.0f s; given back when other programs need it",
                              (double) std::min(held(), m.bytes) / 1073741824.0, (double) m.bytes / 1073741824.0, (double) (now_ms() - t0) / 1000.0);
        }
        if (!m.nap(m.opt.poll_ms)) return;
    }
}

}  // namespace basalt::ngram
