// tests/ngram/table_ram_test.cpp - CPU test of the n-gram table held in free RAM (ngram::TableRam): the file's bytes, also across
// two pieces; nothing without room; pieces given back while readers copy, and taken again; the reader's rows from it.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/table_ram.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;
namespace fs = std::filesystem;

namespace {
int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

constexpr uint32_t kRb = 90;
constexpr uint64_t kHeader = 200, kBytes = 5 * ng::TableRam::PIECE / 2 / kRb * kRb;   // two and a half pieces, off every boundary
constexpr uint64_t kGiB = 1ull << 30;
uint8_t at(uint64_t i) { return (uint8_t) ((i * 2654435761ull) >> 13); }

template <class F>
bool within(int ms, F f) {
    for (int i = 0; i < ms / 5; ++i) {
        if (f()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return f();
}
bool row_ok(const uint8_t* r, uint64_t row) {
    for (uint32_t b = 0; b < kRb; ++b)
        if (r[b] != at(row * kRb + b)) return false;
    return true;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("table_ram_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const std::string path = (dir / "table.bin").string();
    {
        std::vector<uint8_t> all(kHeader + kBytes, 0xAB);
        for (uint64_t i = 0; i < kBytes; ++i) all[kHeader + i] = at(i);
        std::ofstream(path, std::ios::binary).write((const char*) all.data(), (std::streamsize) all.size());
    }
    std::atomic<uint64_t> avail{100 * kGiB};
    ng::TableRam::Options o;
    o.keep_free = 4 * kGiB;
    o.available = [&] { return avail.load(); };
    o.poll_ms = 5;
    o.again_ms = 50;
    std::string err;
    uint8_t got[kRb];
    const uint64_t rows = kBytes / kRb, whole = 3 * ng::TableRam::PIECE;
    {
        ng::TableRam t;
        CHECK(!t.read(0, kRb, got), "rows before a start");
        CHECK(t.start(path, kHeader, kBytes, o, err), "%s", err.c_str());
        CHECK(within(20000, [&] { return t.held() == whole; }), "holds %llu bytes", (unsigned long long) t.held());
        for (uint64_t r = 0; r < rows; r += 97) CHECK(t.read(r * kRb, kRb, got) && row_ok(got, r), "row %llu", (unsigned long long) r);
        const uint64_t cross = ng::TableRam::PIECE / kRb;   // starts in the first piece, ends in the second
        CHECK(cross * kRb < ng::TableRam::PIECE && (cross + 1) * kRb > ng::TableRam::PIECE, "the test's row does not cross");
        CHECK(t.read(cross * kRb, kRb, got) && row_ok(got, cross), "the row over two pieces");
        CHECK(!t.read(kBytes + ng::TableRam::PIECE, kRb, got), "a row past the table");

        // others need the RAM: every piece goes back while readers copy, and what a reader gets stays right
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> hits{0}, bad{0};
        std::vector<std::thread> readers;
        for (int k = 0; k < 4; ++k)
            readers.emplace_back([&, k] {
                uint8_t b[kRb];
                for (uint64_t r = (uint64_t) k * 1013; !stop; r = (r + 7919) % rows)
                    if (t.read(r * kRb, kRb, b)) {
                        ++hits;
                        if (!row_ok(b, r)) ++bad;
                    }
            });
        for (int round = 0; round < 5; ++round) {
            avail = 1 * kGiB;
            CHECK(within(5000, [&] { return t.held() == 0; }), "kept %llu bytes with 1 GiB free", (unsigned long long) t.held());
            avail = 5 * kGiB;   // over the line, not far enough to take a piece
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            CHECK(t.held() == 0, "took a piece without room");
            avail = 100 * kGiB;
            CHECK(within(20000, [&] { return t.held() == whole; }), "did not take the pieces again");
        }
        stop = true;
        for (auto& th : readers) th.join();
        CHECK(hits > 0 && bad == 0, "%llu of %llu rows wrong", (unsigned long long) bad.load(), (unsigned long long) hits.load());
    }
    {   // a limit, and none
        ng::TableRam t;
        o.limit = ng::TableRam::PIECE;
        CHECK(t.start(path, kHeader, kBytes, o, err) && within(20000, [&] { return t.held() == ng::TableRam::PIECE; }), "the limit");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(t.held() == ng::TableRam::PIECE, "past the limit");
        o.limit = 0;
        CHECK(t.start(path, kHeader, kBytes, o, err) && t.held() == 0 && !t.read(0, kRb, got), "a limit of 0");
        o.limit = ~0ull;
    }
    {   // the reader: rows from memory, none from the SSD, the same bytes; zeros past the table
        ng::PleReader r;
        CHECK(r.open(path, kHeader, rows, 64, 0, err, kRb), "%s", err.c_str());
        CHECK(r.hold_in_ram(o, err), "%s", err.c_str());
        CHECK(within(20000, [&] { return r.held_in_ram() == whole; }), "the reader holds %llu", (unsigned long long) r.held_in_ram());
        std::vector<uint32_t> want;
        for (uint64_t i = 0; i < 5000; ++i) want.push_back((uint32_t) ((i * 7919) % rows));
        want.push_back((uint32_t) rows + 5);
        std::vector<uint8_t> out(want.size() * kRb, 1);
        r.reset_stats();
        CHECK(r.collect(r.issue(want.data(), want.size(), out.data()), err), "%s", err.c_str());
        for (size_t i = 0; i + 1 < want.size(); ++i) CHECK(row_ok(out.data() + i * kRb, want[i]), "the reader's row %u", want[i]);
        for (uint32_t b = 0; b < kRb; ++b) CHECK(out[(want.size() - 1) * kRb + b] == 0, "a row past the table");
        const ng::ReaderStats s = r.snapshot();
        CHECK(s.reads == 0 && s.ram_rows == want.size() - 1, "%llu reads, %llu rows from memory", (unsigned long long) s.reads, (unsigned long long) s.ram_rows);
        avail = 0;   // nothing left: the same rows from the SSD
        CHECK(within(5000, [&] { return r.held_in_ram() == 0; }), "kept bytes");
        std::vector<uint8_t> again(out.size(), 1);
        CHECK(r.collect(r.issue(want.data(), want.size(), again.data()), err) && again == out, "the same rows from the SSD");
        CHECK(r.snapshot().reads > 0, "no SSD read");
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf(g_fail ? "table_ram_test: %d failures\n" : "table_ram_test: OK\n", g_fail);
    return g_fail ? 1 : 0;
}
