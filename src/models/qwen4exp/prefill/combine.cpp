#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/stage_prof.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: reading CPU expert inputs failed";
            return false;
        }
        const size_t at = (size_t) (T * K - rows_cpu) * N, vals = (size_t) rows_cpu * N;
        // By a kernel, not a copy: a copy on this stream shares the driver's queue to the card with the copies ahead that
        // follow, and the stream's next kernel then waits for all of them (33 experts: 2.4 ms a layer on Windows).
        if (rows16_l) copy_f32_wide(reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(m.Dm) + at), m.cpu_rows, (int64_t) (vals / 2), m.cs);
        else copy_f32_wide(m.Dm + at, m.cpu_rows, (int64_t) vals, m.cs);
        pmark("moe_cpu_rows", m.cs);
        owner.stats_.experts_cpu += n_cpu;
        if (StageProf::on())
            basalt::log::info("prefill prof", "layer %lld: CPU %lld of %lld experts, %zu jobs, %lld rows, %.2f ms (inputs in %.2f, rounded %.2f); %lld copied ahead and used; launched in %.2f ms",
                              (long long) l, (long long) n_cpu, (long long) n_stream, m.cpu_jobs.size(), (long long) rows_cpu, cpu_ms[2],
                              cpu_ms[0], cpu_ms[1], (long long) n_ahead, walk_ms);
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on) && !copy_ahead(l + 1)) return false;   // layer 1's upload of its PLE rows goes first
    const bool d16 = fp4_fused_l && fp4::tma_fits((int) N, (int) FF);   // the TMA down product's BF16 slot rows
    if (m.tp_sync != nullptr) {
        // TP=2: this rank's half in FP32, combined by the layer's all-reduce as it sends (slice by slice when it slices)
        m.tp_comb.Dm = d16 ? nullptr : m.Dm;
        m.tp_comb.Dm16 = d16 ? reinterpret_cast<const uint16_t*>(m.Dm) : nullptr;
        m.tp_comb.k = (int) K;
    } else if (d16) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else if (rows16_l) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K, true};
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
