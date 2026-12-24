// include/basalt/models/qwen4exp/decode/launch_thread.hpp - a window's graph launched from its own thread.
//
// The launch call of a window's graph (some 700 kernels) returns long after the GPU has started on it: 0.7 ms on Windows,
// where the first layer asks the host for its CPU experts after 0.1 ms.  With the call on this thread the caller serves
// the first layers' rings meanwhile (Verifier::run_begin).
#pragma once

#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <thread>

namespace basalt::core {

class LaunchThread {
public:
    explicit LaunchThread(int device) : thread_([this, device] {
        const OnDevice on_device(device);
        for (uint32_t seen = 0;;) {
            asked_.wait(seen, std::memory_order_acquire);
            seen = asked_.load(std::memory_order_acquire);
            if (stop_) return;
            result_ = cudaGraphLaunch(exec_, stream_);
            returned_.store(seen, std::memory_order_release);
        }
    }) {}
    ~LaunchThread() {
        stop_ = true;
        ask();
        thread_.join();
    }
    LaunchThread(const LaunchThread&) = delete;
    LaunchThread& operator=(const LaunchThread&) = delete;

    /// Starts the launch; one at a time (the caller sees `returned` before the next).
    void launch(cudaGraphExec_t exec, cudaStream_t stream) {
        exec_ = exec;
        stream_ = stream;
        ask();
    }
    bool returned() const { return returned_.load(std::memory_order_acquire) == asked_.load(std::memory_order_relaxed); }
    /// The launch's result, once `returned`.
    cudaError_t result() const { return result_; }

private:
    void ask() {
        asked_.fetch_add(1, std::memory_order_release);
        asked_.notify_one();
    }
    std::atomic<uint32_t> asked_{0}, returned_{0};
    cudaGraphExec_t exec_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaError_t result_ = cudaSuccess;
    bool stop_ = false;
    std::thread thread_;   // last: it reads the members above
};

}  // namespace basalt::core
