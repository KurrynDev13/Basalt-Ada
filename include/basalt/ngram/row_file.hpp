// include/basalt/ngram/row_file.hpp - the n-gram rows an engine has read, kept in a file across its restarts.
//
// A prompt read for the first time needs 8 to 11 rows a token from the SSD, one 4 KiB read each, and a consumer drive
// gives 60,000 a second: that is half of such a prompt's time. Texts of one kind share their n-grams, so the rows
// earlier ones needed answer half to two thirds of a new one's. The file holds them back to back, so they load at the
// drive's sequential speed.
//
// It is a header, then blocks that are only ever appended: a count, a checksum, the row numbers, the rows' bytes. The
// header names the table by its own bytes (`table_id`), so another table's rows are never taken; the first block that is
// cut short or fails its checksum ends the file.
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace basalt::ngram {

class RowFile {
public:
    RowFile() = default;
    ~RowFile() { close(); }
    RowFile(const RowFile&) = delete;
    RowFile& operator=(const RowFile&) = delete;

    /// Opens `path`, making it (and its directory) when it is missing. A row file of another table starts again empty; a file
    /// that is no row file is left alone and is an error.
    bool open(const std::string& path, uint64_t table_id, uint32_t row_bytes, std::string& err);
    void close();
    bool is_open() const { return f_ != nullptr; }

    /// Hands every saved row to `take(rows, bytes, n)`, oldest first, until it returns false. The number of rows read.
    /// Later appends go after the last whole block.
    uint64_t load(const std::function<bool(const uint32_t*, const uint8_t*, size_t)>& take);
    /// Adds `n` rows as one block (`bytes`: row_bytes each). False when the disk refuses: the file ends where it did.
    bool append(const uint32_t* rows, const uint8_t* bytes, size_t n);
    /// Empties the file through a new one beside it, which `fill` appends to and which replaces it when all of it is written.
    bool rewrite(const std::function<bool(RowFile&)>& fill);
    /// Rows in the file, those written twice counted twice.
    uint64_t rows() const { return rows_; }

    /// A name for the table at `offset` of `path`: a hash of its shape and of 64 pages spread over it. 0 when it cannot be read.
    static uint64_t table_id(const std::string& path, uint64_t offset, uint64_t n_rows, uint32_t row_bytes);

private:
    bool start(std::string& err);

    std::string path_;
    std::FILE* f_ = nullptr;
    uint64_t id_ = 0;
    uint64_t end_ = 0;     ///< where the next block goes
    uint64_t rows_ = 0;
    uint32_t row_bytes_ = 0;
};

}  // namespace basalt::ngram
