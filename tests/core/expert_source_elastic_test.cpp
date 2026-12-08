// Elastic slab-backed FileExpertSource test: shrink, heat preservation, spare preservation, DirectDecode fallback, and grow.
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

struct TempDirectory {
    fs::path path;
    TempDirectory() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("basalt-elastic-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

int run() {
    constexpr int64_t layers = 4, experts = 48, held = 4;
    TempDirectory dir;
    basalt::kernels::cpu::NativeFmt fmt;
    std::string err;
    require(basalt::kernels::cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, fmt, err), err);
    const uint64_t blob = (uint64_t) fmt.bytes;
    const uint64_t layer_bytes = blob * experts;

    std::ostringstream text;
    for (int64_t l = 0; l < layers; ++l)
        text << l << ' ' << GGML_TYPE_IQ3_XXS << ' ' << GGML_TYPE_IQ4_NL << ' ' << (uint64_t) l * layer_bytes << ' '
             << blob << '\n';

    const fs::path bin_path = dir.path / "experts.bin";
    {
        std::ofstream out(bin_path, std::ios::binary);
        std::vector<uint8_t> buf((size_t) blob);
        for (int64_t l = 0; l < layers; ++l) {
            for (int64_t e = 0; e < experts; ++e) {
                const int64_t idx = l * experts + e;
                for (size_t k = 0; k < buf.size(); ++k)
                    buf[k] = static_cast<uint8_t>((idx * 37 + static_cast<int64_t>(k) * 13 + 5) & 0xff);
                out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            }
        }
        require((bool) out, "failed writing synthetic expert file");
    }
    require(basalt::kernels::cpu::expert_layout_load_text(text.str(), layers, experts, err, 2560, 640), err);

    FileExpertSource src;
    require(src.open(FileRange(bin_path.string()), layers, experts, err), err);
    ExpertCache cache;
    require(cache.open_sized(std::vector<int64_t>((size_t) (layers * held), (int64_t) blob), layers, experts, err), err);
    std::vector<int32_t> host_res((size_t) (layers * experts), -1);
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = 0; e < held; ++e) {
            const int32_t slot = cache.admit(l, e);
            require(slot >= 0 && cache.fill_slot_blocking(slot, src.blob(l, e), err, (int64_t) blob), "cache fill");
            host_res[(size_t) (l * experts + e)] = slot;
        }
    }

    // Build explicit profile rank (experts in order of layer, e).
    std::vector<std::pair<int32_t, int32_t>> rank;
    for (int32_t e = held; e < experts; ++e)
        for (int32_t l = 0; l < layers; ++l)
            rank.emplace_back(l, e);

    // 16 MiB slabs with 4 spares: Slab 0 holds 4 spares + ~7 experts; ~24 tail slabs follow to shrink and grow.
    src.set_elastic_slab_bytes(16ull << 20);
    src.set_spares(4);
    require(src.pin_cache_complement(cache, err, /*pin=*/true, {}, -1, /*headroom=*/0, /*budget=*/0, &rank,
                                     /*elastic_slabs=*/true),
            "pin_cache_complement elastic: " + err);
    require(src.elastic_ram(), "expected elastic_ram()");
    const uint64_t initial_bytes = src.resident_bytes();
    const uint64_t floor_bytes = src.elastic_floor_bytes();
    const int64_t initial_spares = src.spares_free();
    require(floor_bytes > 0 && initial_bytes > floor_bytes * 2, "expected multiple elastic slabs");
    require(initial_spares >= 4, "expected spare slots >= 4");

    // Verify all non-GPU experts start resident & pinned and match the file bytes.
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = held; e < experts; ++e) {
            require(src.has_resident(l, e), "expected initially resident");
            const uint8_t* rb = src.resident_blob(l, e);
            require(rb != nullptr && src.equals_file(l, e, rb), "initial resident equals_file");
            if (src.pinned(l, e)) require(src.device_alias(l, e) != nullptr, "initial pinned has non-null device_alias");
        }
    }

    // Find an expert near the end of `rank` (sitting in tail slab) and mark it hot in `usage`.
    const auto tail_hot_a = rank.back();
    const auto tail_hot_b = rank[rank.size() - 2];
    std::vector<float> usage((size_t) (layers * experts), 1.0f);
    usage[(size_t) (tail_hot_a.first * experts + tail_hot_a.second)] = 500.0f;
    usage[(size_t) (tail_hot_b.first * experts + tail_hot_b.second)] = 400.0f;

    const uint64_t gen_before_shrink = src.places_generation();
    require(src.shrink_resident_to(floor_bytes, &usage, err), "shrink_resident_to: " + err);
    require(src.resident_bytes() == floor_bytes, "shrunk bytes mismatch floor_bytes");
    require(src.places_generation() > gen_before_shrink, "places_generation did not bump on shrink");
    require(src.spares_free() >= initial_spares, "lost spare places during shrink");

    // Hot experts originally in tail slabs must have migrated into Slab 0 and stay byte-exact.
    require(src.has_resident(tail_hot_a.first, tail_hot_a.second), "tail_hot_a should stay resident");
    require(src.has_resident(tail_hot_b.first, tail_hot_b.second), "tail_hot_b should stay resident");
    require(src.equals_file(tail_hot_a.first, tail_hot_a.second, src.resident_blob(tail_hot_a.first, tail_hot_a.second)),
            "tail_hot_a bytes after heat migration");
    require(src.equals_file(tail_hot_b.first, tail_hot_b.second, src.resident_blob(tail_hot_b.first, tail_hot_b.second)),
            "tail_hot_b bytes after heat migration");

    // Verify DirectDecode + blob() fallback for cold dropped experts, and spare_take/release inside Slab 0.
    int dropped_count = 0;
    std::vector<std::pair<int32_t, int32_t>> read_pairs;
    for (const auto& [l, e] : rank) {
        if (!src.has_resident(l, e)) {
            ++dropped_count;
            require(src.resident_blob(l, e) == nullptr, "dropped should not have resident_blob");
            require(!src.pinned(l, e) && src.device_alias(l, e) == nullptr, "dropped should not report pinned");
            const uint8_t* fb = src.blob(l, e);
            require(fb != nullptr && src.equals_file(l, e, fb), "dropped mmap fallback equals_file");
            if (read_pairs.size() < 4) read_pairs.emplace_back(l, e);
        }
    }
    require(dropped_count > 16, "expected many experts dropped from tail slabs");
    if (src.direct_decode_active() && !read_pairs.empty()) {
        std::vector<std::vector<uint8_t>> bufs(read_pairs.size(), std::vector<uint8_t>((size_t) blob));
        std::vector<uint8_t*> ptrs;
        for (auto& b : bufs) ptrs.push_back(b.data());
        require(src.read_blobs_direct(read_pairs.data(), ptrs.data(), static_cast<int>(read_pairs.size())),
                "read_blobs_direct fallback");
        for (size_t i = 0; i < read_pairs.size(); ++i)
            require(src.equals_file(read_pairs[i].first, read_pairs[i].second, bufs[i].data()),
                    "DirectDecode fallback bytes");
    }

    // Exercise partial 1-slab grow then full grow back up.
    const uint64_t gen_before_grow = src.places_generation();
    require(src.grow_resident_to(initial_bytes, host_res, &usage, &rank, /*max_slabs=*/1, err),
            "grow 1 slab: " + err);
    require(src.resident_bytes() > floor_bytes, "expected resident_bytes to grow after 1 slab");
    require(src.places_generation() > gen_before_grow, "places_generation did not bump on grow");

    require(src.grow_resident_to(initial_bytes * 2, host_res, &usage, &rank, /*max_slabs=*/32, err),
            "grow remaining slabs: " + err);
    int final_resident = 0;
    for (int64_t l = 0; l < layers; ++l) {
        for (int64_t e = held; e < experts; ++e) {
            if (src.has_resident(l, e)) {
                ++final_resident;
                const uint8_t* rb = src.resident_blob(l, e);
                require(rb != nullptr && src.equals_file(l, e, rb), "regrown resident equals_file");
                if (src.pinned(l, e)) require(src.device_alias(l, e) != nullptr, "regrown pinned has non-null device_alias");
            }
        }
    }
    require(final_resident == static_cast<int>(rank.size()), "expected all experts regrown cleanly");

    std::printf("expert_source_elastic_test: PASS (slabs initial=%.2f MiB floor=%.2f MiB regrown=%.2f MiB)\n",
                initial_bytes / 1048576.0, floor_bytes / 1048576.0, src.resident_bytes() / 1048576.0);
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
