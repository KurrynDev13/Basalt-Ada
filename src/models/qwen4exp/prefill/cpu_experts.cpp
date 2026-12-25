#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

// The most rows of an expert the CPU takes: eight jobs of MAXT.  An expert with more is a hot one, streamed once.
constexpr int32_t kCpuRowsMax = 8 * basalt::kernels::cpu::MAXT;
inline int32_t jobs_of(int32_t rows) { return (rows + basalt::kernels::cpu::MAXT - 1) / basalt::kernels::cpu::MAXT; }

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        // Experts that are not on the card and have a host copy go to the CPU, fewest rows first, until its jobs would take
        // as long as the link takes for the rest.  A job costs the CPU about the same whatever its rows (the weights are
        // decoded once for all of them), so the balance counts jobs against experts, at the ratio the share stands for: of
        // experts of one job each the CPU takes just that share.  An expert whose cache slot this read borrowed is the
        // link's work like any other; one copied ahead of the routing is on the card already.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        const std::vector<int32_t>* ahead = ahead_n > 0 && m.ahead_layer[l & 1] == l ? &m.ahead_slot[l & 1] : nullptr;
        int64_t here = 0;
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            if (ahead != nullptr && (*ahead)[(size_t) e] >= 0) { ++here; continue; }
            int fd = -1;
            uint64_t fo = 0;
            if (c <= kCpuRowsMax && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        const double share = m.cpu_share_now;
        int64_t take = 0, jobs = 0;
        while (take < (int64_t) cand.size()) {
            const int64_t with = jobs + jobs_of(cand[(size_t) take].first);
            if ((double) with * (1.0 - share) > (double) (n_stream - here - take - 1) * share + 0.5) break;
            jobs = with;
            ++take;
        }
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (int64_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[(size_t) i].second] = 1;
                rows_cpu += cand[(size_t) i].first;
            }
            n_cpu = take;
            rows_local -= rows_cpu;
        }
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_buffers() {
    // same as the layer's own allocations: under host memory pressure the watchdog names the page-locked buffer, not the layer
    core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
    const auto grow = [&](void** p, size_t& have, size_t want) {
        if (have >= want) return true;
        if (m.cpu_s != nullptr) cudaStreamSynchronize(m.cpu_s);
        if (m.cs != nullptr) cudaStreamSynchronize(m.cs);
        if (*p) cudaFreeHost(*p);
        *p = nullptr;
        have = 0;
        if (cudaHostAlloc(p, want, cudaHostAllocMapped) != cudaSuccess) return false;
        have = want;
        return true;
    };
    if (m.cpu_s == nullptr) {
        if (cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: cannot create the CPU experts' stream or event";
            return false;
        }
        if (cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming) != cudaSuccess) {
            cudaStreamDestroy(m.cpu_s);   // never a half-built pair: the retry below starts clean
            m.cpu_s = nullptr;
            err = "prefill: cannot create the CPU experts' stream or event";
            return false;
        }
    }
    const size_t in = std::min<size_t>((size_t) rows_cpu, (size_t) T);   // a token's row is fetched once
    if (!grow((void**) &m.cpu_ids, m.cpu_ids_b, (size_t) T * sizeof(int32_t)) ||
        !grow(&m.cpu_x, m.cpu_x_b, in * N * sizeof(float)) ||
        (m.cpu_rows_b < (size_t) rows_cpu * N * sizeof(float) &&
         !grow((void**) &m.cpu_rows, m.cpu_rows_b, (size_t) rows_cpu * 2 * N * sizeof(float)))) {   // headroom: few reallocations
        err = "prefill: cannot allocate the CPU experts' rows";
        return false;
    }
    core::progress_at("reading the prompt (batched): layer", l, p0);
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        if (!cpu_buffers()) return false;
        const int64_t r0c = T * K - rows_cpu;
        // the tokens the CPU's experts read, each fetched and rounded once: cpu_slot is a token's place among them
        m.cpu_slot.assign((size_t) T, -1);
        for (int64_t pr = r0c; pr < T * K; ++pr) m.cpu_slot[(size_t) src_h[(size_t) pr]] = 0;
        int32_t inputs = 0;
        for (int32_t t = 0; t < (int32_t) T; ++t)
            if (m.cpu_slot[(size_t) t] == 0) {
                m.cpu_ids[inputs] = t;
                m.cpu_slot[(size_t) t] = inputs++;
            }
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < (size_t) inputs) m.cpu_actq.resize((size_t) inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < (size_t) inputs * act_stride) m.cpu_nact.resize((size_t) inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();   // the jobs point into it: never grown past this
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            const uint8_t* const blob = m.src->blob(l, e);
            if (blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr, cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
            }
            // a job holds MAXT rows; an expert with more takes several (a row's result does not depend on its job)
            for (int32_t r0 = 0, c = m.cnt[(size_t) e]; r0 < c; r0 += kc::MAXT) {
                kc::ExpertJobMulti j;
                j.blob = blob;
                if (per_exp) j.fmt = &per_fmts->back();
                j.nt = std::min<int32_t>(kc::MAXT, c - r0);
                for (int r = 0; r < j.nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + r0 + r;
                    const size_t slot = (size_t) m.cpu_slot[(size_t) src_h[(size_t) pr]];
                    if (q2) j.act[r] = &m.cpu_actq[slot];
                    else j.nact[r] = m.cpu_nact.data() + slot * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                m.cpu_jobs.push_back(j);
            }
        }
        // the layer's FP32 rows are its FP16 rows widened, unless a block drafter's tap had the mix write both
        const bool half = !m.mixed32_ok || owner.df_taps_ == nullptr;
        gather_rows16(half ? m.mixed_h : (const uint16_t*) m.mixed32(T, m.cs), m.cpu_ids, (uint16_t*) m.cpu_x, inputs, half ? N : 2 * N, m.cpu_s);
        if (cudaEventRecord(m.cpu_ev_x, m.cpu_s) != cudaSuccess) { err = "prefill: cannot fetch the CPU experts' rows"; return false; }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, &cpu_ms = cpu_ms, q2, half, inputs, N = N, rows = rows_cpu, rows16 = rows16_l, &owner = owner, act_stride, per_fmts]() -> bool {
            const core::OnDevice od(m.device);
            const auto t0 = Clock::now();
            if (cudaEventSynchronize(m.cpu_ev_x) != cudaSuccess) return false;   // the rows are on the host
            cpu_ms[0] = ms_since(t0);
            std::vector<float> wide((size_t) N);
            for (int32_t i = 0; i < inputs; ++i) {
                const float* x = (const float*) m.cpu_x + (size_t) i * N;
                if (half) {
                    kc::f16_to_f32((const uint16_t*) m.cpu_x + (size_t) i * N, wide.data(), N);
                    x = wide.data();
                }
                if (q2) kc::act_quant_any(x, (int) N, m.cpu_actq[(size_t) i]);
                else kc::native_quant_act(cf, x, m.cpu_nact.data() + (size_t) i * act_stride);
            }
            cpu_ms[1] = ms_since(t0);
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            if (rows16) kc::f32_to_f16(m.cpu_rows, (uint16_t*) m.cpu_rows, rows * N);   // in place: each value goes to or before where it was read
            cpu_ms[2] = ms_since(t0);
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
