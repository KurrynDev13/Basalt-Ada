// include/basalt/models/qwen4exp/serve/kv_ssd_session_store.hpp - persistent cold resumable sessions on top of KvSsdTier.
//
// Each saved conversation consists of:
//   - `<id>.kvmeta`: hash-verified binary metadata (tokens, image keys, cvec, GDN/PLE/indexer running state,
//                    `idx_pooled`, FP16 scales, checkpoints, optional MTP ring history)
//   - `<id>-L<q>.kvssd`: per-QSA-layer 4 KiB-aligned KV code store cloned from the active `.kvssd` files via FICLONE
//
// Cold resume after process restart clones `<id>-L<q>.kvssd` back into `.active-<pid>-L<q>.kvssd` (O(1) reflink on
// CoW filesystems), rebinds `KvSsdTier`, restores small metadata & running state (<1% of context bytes), resets L1 VRAM
// map, and resumes directly via io_uring + O_DIRECT demand paging without reading prior prompt tokens.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class KvSsdSessionStore {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool is_live = false;
        size_t checkpoint_index = 0;
        int64_t live_tokens = 0;
        uint64_t entry_id = 0;
    };

    struct Stats {
        size_t entries = 0, written = 0, restored = 0, evicted = 0, dropped = 0;
        uint64_t bytes = 0, written_bytes = 0, restored_bytes = 0;
    };

    KvSsdSessionStore() = default;
    ~KvSsdSessionStore() = default;
    KvSsdSessionStore(const KvSsdSessionStore&) = delete;
    KvSsdSessionStore& operator=(const KvSsdSessionStore&) = delete;

    bool open(const std::string& dir, uint64_t identity, int kv_fmt, int n_qsa_layers, uint64_t budget_bytes,
              std::string& err);
    bool enabled() const { return open_; }

    /// Longest stored prefix of `prompt[0..n)` strictly shorter than `n`.
    Match best(const int32_t* prompt, size_t n, const std::vector<basalt::core::ConversationImageKey>& images,
               bool cvec) const;

    /// True if stored copy reaches within `stale_tokens` of the chain's deepest state (or shorter than `min_tokens`).
    bool has_fresh(const std::vector<int32_t>& ids, const std::vector<basalt::core::ConversationImageKey>& images,
                   const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec,
                   int64_t min_tokens, int64_t stale_tokens) const;

    /// Flushes `kv_ssd` dirty blocks, clones `active_paths[0..n_qsa)` via FICLONE, and writes `.kvmeta` atomically.
    bool put(const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
             basalt::kernels::KvSsdTier& kv_ssd, const std::vector<std::string>& active_paths,
             const basalt::core::QsaState* mtp_kv, const std::vector<int32_t>& live_ids,
             const std::vector<basalt::core::ConversationImageKey>& live_imgs,
             const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec, std::string& err);

    /// Clones `<entry>-L<q>.kvssd` into `active_paths`, rebinds `kv_ssd`, restores scales/`idx_pooled`/running state,
    /// resets L1 VRAM map, and populates output token/checkpoint vectors.
    bool restore(const Match& m, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                 basalt::kernels::KvSsdTier& kv_ssd, const std::vector<std::string>& active_paths,
                 const basalt::core::QsaState* mtp_kv, std::vector<int32_t>& live_ids_out,
                 std::vector<basalt::core::ConversationImageKey>& live_imgs_out,
                 std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out, bool& cvec_out,
                 std::string& err);

    Stats stats() const { return stats_; }
    uint64_t meta_bytes_last() const { return last_meta_bytes_; }
    uint64_t ssd_bytes_last() const { return last_ssd_bytes_; }

private:
    struct Entry {
        uint64_t id = 0;
        std::string stem;
        int64_t live_tokens = 0;
        int64_t n_blocks = 0;
        bool cvec = true;
        uint64_t bytes = 0;
        uint64_t used = 0;
        std::vector<int32_t> live_ids;
        std::vector<basalt::core::ConversationImageKey> live_imgs;
        struct CkptMeta {
            basalt::core::ConversationCheckpoint::Source source =
                basalt::core::ConversationCheckpoint::kTurnEnd;
            std::vector<int32_t> ids;
            std::vector<basalt::core::ConversationImageKey> imgs;
        };
        std::vector<CkptMeta> checkpoints;
    };

    bool validate_entry_files_locked(const std::string& meta_path, Entry& out, std::string& err) const;
    void evict_locked();
    void drop_entry_files(const std::string& stem) const;
    std::string meta_path(const std::string& stem) const { return dir_ + "/" + stem + ".kvmeta"; }
    std::string layer_path(const std::string& stem, int q) const {
        return dir_ + "/" + stem + "-L" + std::to_string(q) + ".kvssd";
    }

    std::string dir_;
    uint64_t identity_ = 0;
    int kv_fmt_ = 0;
    int n_qsa_layers_ = 0;
    uint64_t budget_bytes_ = 0;
    bool open_ = false;
    uint64_t clock_ = 0;
    uint64_t next_id_ = 0;
    uint64_t last_meta_bytes_ = 0;
    uint64_t last_ssd_bytes_ = 0;
    std::vector<Entry> entries_;
    Stats stats_;
};

}  // namespace basalt::models::qwen4exp::serve
