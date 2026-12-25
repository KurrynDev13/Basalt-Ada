// tests/ngram/ple_row_file_test.cpp - CPU test of the n-gram rows kept across restarts (PleReader::set_row_file): a second
// reader answers the first one's rows from the file, byte for byte and without an SSD read; a damaged block ends the
// file; another table's rows are never taken; a file that is no row file is left alone; the file stays bounded.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/row_file.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

constexpr uint32_t kRows = 200000, kRb = 90;
constexpr uint64_t kHeader = 192;

uint8_t byte_of(uint32_t row, uint32_t b, uint32_t salt) { return (uint8_t) ((row * 2654435761u + b * 97u + salt) >> 7); }

void make_table(const fs::path& p, uint32_t salt) {
    std::ofstream f(p, std::ios::binary);
    std::vector<uint8_t> all(kHeader + (size_t) kRows * kRb, 0xAB);
    for (uint32_t r = 0; r < kRows; ++r)
        for (uint32_t b = 0; b < kRb; ++b) all[kHeader + (size_t) r * kRb + b] = byte_of(r, b, salt);
    f.write((const char*) all.data(), (std::streamsize) all.size());
}

struct Run {
    uint64_t reads = 0, hits = 0;
    bool ok = false;
};
// Opens the table with `file`, waits until `expect` rows are cached, reads `rows`, checks their bytes, closes.
Run run(const fs::path& table, const fs::path& file, const std::vector<uint32_t>& rows, uint64_t cache, uint64_t expect, uint32_t salt,
        bool want_file = true) {
    ng::PleReader r;
    std::string err;
    Run out;
    if (!r.open(table.string(), kHeader, kRows, 64, cache, err, kRb)) { CHECK(false, "open: %s", err.c_str()); return out; }
    const bool got = r.set_row_file(file.string(), err);
    CHECK(got == want_file, "set_row_file gave %d: %s", (int) got, err.c_str());
    for (int i = 0; i < 1000 && r.cache_size() < expect; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(r.cache_size() >= expect, "%llu rows cached of %llu", (unsigned long long) r.cache_size(), (unsigned long long) expect);
    std::vector<uint8_t> raw(rows.size() * kRb);
    CHECK(r.collect(r.issue(rows.data(), rows.size(), raw.data()), err), "collect: %s", err.c_str());
    out.ok = true;
    for (size_t i = 0; i < rows.size() && out.ok; ++i)
        for (uint32_t b = 0; b < kRb; ++b)
            if (raw[i * kRb + b] != byte_of(rows[i], b, salt)) { out.ok = false; CHECK(false, "row %u differs", rows[i]); break; }
    out.reads = r.snapshot().reads;
    out.hits = r.snapshot().cache_hits;
    r.close();
    return out;
}
std::vector<uint32_t> some(uint32_t n, uint32_t step, uint32_t from = 0) {
    std::vector<uint32_t> v(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = (from + i * step) % kRows;   // rows that straddle a page among them
    return v;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("ple_row_file_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const fs::path a = dir / "a.bin", b = dir / "b.bin", file = dir / "kept" / "rows.bin";
    make_table(a, 0);
    make_table(b, 5000);
    const std::vector<uint32_t> v = some(20000, 7);
    const Run first = run(a, file, v, 1 << 19, 0, 0);
    CHECK(first.reads > 0 && first.ok, "the first run read %llu pages", (unsigned long long) first.reads);
    const Run second = run(a, file, v, 1 << 19, 20000, 0);
    CHECK(second.reads == 0 && second.hits == v.size(), "the second run read %llu pages", (unsigned long long) second.reads);
    // more rows are appended to what is there
    const std::vector<uint32_t> w = some(9000, 11, 3);
    (void) run(a, file, w, 1 << 19, 20000, 0);
    CHECK(run(a, file, w, 1 << 19, 20000, 0).reads == 0, "the third run's rows were not kept");
    // damage: a byte of the last block flips, the blocks before it stay
    {
        std::fstream f(file, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(-100, std::ios::end);
        const char c = (char) (f.get() ^ 0x10);
        f.seekp(-100, std::ios::end);
        f.put(c);
    }
    CHECK(run(a, file, v, 1 << 19, 8192, 0).ok, "after damage");
    CHECK(run(a, file, v, 1 << 19, 20000, 0).reads == 0, "the damaged end was not replaced");
    fs::resize_file(file, fs::file_size(file) - 17);   // a write cut short
    CHECK(run(a, file, v, 1 << 19, 8192, 0).ok, "after a cut");
    // another table of the same shape: nothing of the first one's is taken, and the file is the second one's now
    CHECK(run(b, file, v, 1 << 19, 0, 5000).reads > 0, "another table's rows were taken");
    CHECK(run(b, file, v, 1 << 19, 20000, 5000).reads == 0, "the other table's rows were not kept");
    // bounded: a cache of 4096 rows through which 60,000 pass
    for (int i = 0; i < 3; ++i) CHECK(run(b, file, some(20000, 3, (uint32_t) i * 60000), 4096, 0, 5000).ok, "small cache");
    // it is written anew beside a run, which may end first on a busy machine: the next run does it then
    const uint64_t most = 2 * 4096 * (kRb + 4) + 65536;
    for (int i = 0; i < 40 && fs::file_size(file) >= most; ++i) (void) run(b, file, some(16, 1), 4096, 4000, 5000);
    CHECK(fs::file_size(file) < most, "the file grew to %llu bytes", (unsigned long long) fs::file_size(file));
    // not a row file: refused and untouched
    const fs::path other = dir / "notes.txt";
    { std::ofstream(other) << "these are somebody's notes, longer than the header of a row file"; }
    const auto size = fs::file_size(other);
    (void) run(a, other, some(100, 5), 1 << 19, 0, 0, false);
    CHECK(fs::file_size(other) == size, "a file that is no row file was changed");
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf(g_fail ? "%d checks failed\n" : "row file: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
