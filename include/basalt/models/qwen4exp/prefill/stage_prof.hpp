#pragma once
// --exp prefill_prof=1: the GPU time of a prompt chunk's stages, by events on the compute stream (no host waits).
// A mark closes the stage before it.  Printed at the end of the prompt.
#include <cuda_runtime.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill {
struct StageProf {
    std::vector<std::pair<std::string, cudaEvent_t>> marks;
    std::vector<std::pair<std::string, std::pair<cudaEvent_t, cudaEvent_t>>> spans;   // beside the stages: work on other streams
    static bool on() {
        static const bool v = basalt::core::exp_flag("prefill_prof", 0) != 0;
        return v;
    }
    static StageProf& get() {
        static StageProf p;
        return p;
    }
    void mark(const char* name, cudaStream_t s) {
        if (!on()) return;
        cudaEvent_t e = nullptr;
        if (cudaEventCreate(&e) != cudaSuccess) return;
        cudaEventRecord(e, s);
        marks.emplace_back(name, e);
    }
    /// Opens (first call) and closes (second) a span of `s`'s work under `name`.
    void span(const char* name, cudaStream_t s, bool open) {
        if (!on() || (!open && spans.empty())) return;
        cudaEvent_t e = nullptr;
        if (cudaEventCreate(&e) != cudaSuccess) return;
        cudaEventRecord(e, s);
        if (open) {
            spans.push_back({name, {e, nullptr}});
            return;
        }
        for (size_t i = spans.size(); i-- > 0;)   // the last one open under this name
            if (spans[i].second.second == nullptr && spans[i].first == name) { spans[i].second.second = e; return; }
        cudaEventDestroy(e);
    }
    void report() {
        if (!on() || marks.size() < 2) return;
        std::map<std::string, double> ms;
        double total = 0;
        for (size_t i = 1; i < marks.size(); ++i) {
            float t = 0;
            if (cudaEventElapsedTime(&t, marks[i - 1].second, marks[i].second) == cudaSuccess) {
                ms[marks[i].first] += t;
                total += t;
            }
        }
        for (auto& k : ms) basalt::log::info("prefill prof", "%-16s %9.1f ms", k.first.c_str(), k.second);
        basalt::log::info("prefill prof", "%-16s %9.1f ms", "TOTAL", total);
        std::map<std::string, double> beside;
        for (auto& p : spans) {
            float t = 0;
            if (p.second.second != nullptr && cudaEventSynchronize(p.second.second) == cudaSuccess &&
                cudaEventElapsedTime(&t, p.second.first, p.second.second) == cudaSuccess)
                beside[p.first] += t;
            cudaEventDestroy(p.second.first);
            if (p.second.second != nullptr) cudaEventDestroy(p.second.second);
        }
        spans.clear();
        for (auto& k : beside) basalt::log::info("prefill prof", "beside: %-16s %9.1f ms", k.first.c_str(), k.second);
        for (auto& m : marks) cudaEventDestroy(m.second);
        marks.clear();
    }
};
inline void pmark(const char* name, cudaStream_t s) { StageProf::get().mark(name, s); }
}  // namespace basalt::prefill
