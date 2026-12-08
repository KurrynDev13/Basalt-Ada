// src/models/qwen4exp/serve/kv_ssd_session_store.cpp - see include/basalt/models/qwen4exp/serve/kv_ssd_session_store.hpp.
#include "basalt/models/qwen4exp/serve/kv_ssd_session_store.hpp"

#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/kv_ssd_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::models::qwen4exp::serve {
namespace {

constexpr char kMetaMagic[8] = {'B', 'K', 'V', 'S', 'S', 'D', '0', '1'};
constexpr uint32_t kMetaVersion = 1;
constexpr size_t kScaleBytesPerBlock = 64;   // 2 kv_heads * 4 page_size * 4 groups * 2 B

struct MetaHeader {
    char magic[8]{};
    uint32_t version = kMetaVersion;
    uint32_t conv_format = basalt::core::kConversationFormat;
    uint32_t kv_fmt = 0;
    uint32_t reserved = 0;
    uint64_t identity = 0;
    uint64_t payload_hash = 0;
    int32_t n_qsa_layers = 0;
    int32_t cvec = 1;
    int64_t n_blocks = 0;
    int64_t idx_pooled_rows = 0;
    int64_t idx_dim = 0;
    uint64_t n_ids = 0;
    uint64_t n_imgs = 0;
    uint64_t n_ckpts = 0;
    uint32_t has_mtp = 0;
    uint32_t mtp_format = 0;
    int64_t mtp_cells = 0;
    int64_t mtp_heads = 0;
    int64_t mtp_head_dim = 0;
    int64_t mtp_page_size = 0;
};

struct Writer {
    std::vector<uint8_t> buf;
    void bytes(const void* p, size_t n) {
        if (n == 0) return;
        const auto* b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
    template <class T>
    void pod(const T& v) {
        bytes(&v, sizeof(T));
    }
    void blob(const uint8_t* p, size_t n) {
        pod<uint64_t>(n);
        bytes(p, n);
    }
    void conv_buf(const basalt::core::ConversationBuffer& cb) {
        const size_t n = cb.size();
        pod<uint64_t>(n);
        if (n == 0) return;
        const size_t old = buf.size();
        buf.resize(old + n);
        size_t pos = old;
        cb.visit(0, n, [&](const uint8_t* p, size_t chunk, size_t) {
            std::memcpy(buf.data() + pos, p, chunk);
            pos += chunk;
            return true;
        });
    }
    void ckpt(const basalt::core::ConversationCheckpoint& c) {
        pod<uint8_t>(static_cast<uint8_t>(c.source));
        pod<uint64_t>(c.ids.size());
        bytes(c.ids.data(), c.ids.size() * sizeof(int32_t));
        pod<uint64_t>(c.imgs.size());
        bytes(c.imgs.data(), c.imgs.size() * sizeof(basalt::core::ConversationImageKey));
        blob(c.state_a.data(), c.state_a.size());
        blob(c.state_b.data(), c.state_b.size());
        blob(c.state_c.data(), c.state_c.size());
        blob(c.state_d.data(), c.state_d.size());
        blob(c.state_e.data(), c.state_e.size());
    }
};

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t off = 0;
    bool ok(size_t need) const { return need <= n - off; }
    bool bytes(void* dst, size_t need) {
        if (!ok(need)) return false;
        if (need > 0) std::memcpy(dst, p + off, need);
        off += need;
        return true;
    }
    template <class T>
    bool pod(T& v) {
        return bytes(&v, sizeof(T));
    }
    bool blob(basalt::core::CheckpointBytes& out) {
        uint64_t sz = 0;
        if (!pod(sz) || !ok(sz)) return false;
        out.resize(static_cast<size_t>(sz));
        return bytes(out.data(), static_cast<size_t>(sz));
    }
    bool conv_buf(basalt::core::ConversationBuffer& cb) {
        uint64_t sz = 0;
        if (!pod(sz) || !ok(sz)) return false;
        cb.resize_for_overwrite(static_cast<size_t>(sz));
        size_t pos = off;
        const bool g = cb.visit(0, static_cast<size_t>(sz), [&](uint8_t* dst, size_t chunk, size_t) {
            std::memcpy(dst, p + pos, chunk);
            pos += chunk;
            return true;
        });
        off += static_cast<size_t>(sz);
        return g;
    }
    bool ckpt(basalt::core::ConversationCheckpoint& c) {
        uint8_t src = 0;
        uint64_t ni = 0, nm = 0;
        if (!pod(src) || !pod(ni) || !ok(ni * sizeof(int32_t))) return false;
        c.source = static_cast<basalt::core::ConversationCheckpoint::Source>(src);
        c.ids.resize(static_cast<size_t>(ni));
        if (!bytes(c.ids.data(), c.ids.size() * sizeof(int32_t))) return false;
        if (!pod(nm) || !ok(nm * sizeof(basalt::core::ConversationImageKey))) return false;
        c.imgs.resize(static_cast<size_t>(nm));
        if (!bytes(c.imgs.data(), c.imgs.size() * sizeof(basalt::core::ConversationImageKey))) return false;
        return blob(c.state_a) && blob(c.state_b) && blob(c.state_c) && blob(c.state_d) && blob(c.state_e);
    }
};

std::string hex_id(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

bool read_file_all(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    uint64_t sz = 0;
    if (!basalt::platform::file_size(path, sz) || sz < sizeof(MetaHeader)) {
        err = "KvSsdSessionStore: missing or truncated metadata file " + path;
        return false;
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    if (fd < 0) {
        err = "KvSsdSessionStore: cannot open " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    const bool ok = basalt::platform::pread_all(fd, out.data(), sz, 0);
    basalt::platform::close_fd(fd);
    if (!ok) {
        err = "KvSsdSessionStore: failed reading " + path;
        return false;
    }
    return true;
}

bool write_file_atomic(const std::string& path, const void* data, size_t n, std::string& err) {
    const std::string tmp = path + ".tmp";
    const int fd = basalt::platform::open_write_utf8(tmp);
    if (fd < 0) {
        err = "KvSsdSessionStore: cannot create " + tmp;
        return false;
    }
    const bool ok = basalt::platform::pwrite_all(fd, data, n, 0) && basalt::platform::sync_fd(fd);
    basalt::platform::close_fd(fd);
    if (!ok || !basalt::platform::rename_replace(tmp, path)) {
        basalt::platform::remove_file(tmp);
        err = "KvSsdSessionStore: failed writing " + path;
        return false;
    }
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

bool imgs_prefix_eq(const std::vector<basalt::core::ConversationImageKey>& full, size_t n,
                    const std::vector<basalt::core::ConversationImageKey>& sub) {
    size_t k = 0;
    for (const auto& img : full) {
        if (static_cast<size_t>(img.start) >= n) break;
        if (k >= sub.size() || !(sub[k++] == img)) return false;
    }
    return k == sub.size();
}

}  // namespace

void KvSsdSessionStore::drop_entry_files(const std::string& stem) const {
    basalt::platform::remove_file(meta_path(stem));
    for (int q = 0; q < n_qsa_layers_; ++q) {
        basalt::platform::remove_file(layer_path(stem, q));
    }
}

bool KvSsdSessionStore::validate_entry_files_locked(const std::string& path, Entry& out, std::string& err) const {
    std::vector<uint8_t> raw;
    if (!read_file_all(path, raw, err)) return false;

    MetaHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(MetaHeader));
    if (std::memcmp(hdr.magic, kMetaMagic, sizeof kMetaMagic) != 0 || hdr.version != kMetaVersion ||
        hdr.conv_format != basalt::core::kConversationFormat || hdr.kv_fmt != static_cast<uint32_t>(kv_fmt_) ||
        hdr.identity != identity_ || hdr.n_qsa_layers != n_qsa_layers_ || hdr.n_ids == 0 ||
        hdr.n_blocks < 0 || hdr.idx_pooled_rows < 0 || hdr.idx_dim <= 0) {
        err = "KvSsdSessionStore: metadata header mismatch";
        return false;
    }

    const uint8_t* payload = raw.data() + sizeof(MetaHeader);
    const size_t payload_bytes = raw.size() - sizeof(MetaHeader);
    if (basalt::core::conversation_store_hash(payload, payload_bytes, 1) != hdr.payload_hash) {
        err = "KvSsdSessionStore: metadata payload checksum failed";
        return false;
    }

    Reader rd{payload, payload_bytes, 0};
    out = Entry{};
    out.live_tokens = static_cast<int64_t>(hdr.n_ids);
    out.n_blocks = hdr.n_blocks;
    out.cvec = hdr.cvec != 0;
    out.bytes = raw.size();

    if (!rd.ok(static_cast<size_t>(hdr.n_ids) * sizeof(int32_t))) {
        err = "KvSsdSessionStore: truncated ids";
        return false;
    }
    out.live_ids.resize(static_cast<size_t>(hdr.n_ids));
    rd.bytes(out.live_ids.data(), out.live_ids.size() * sizeof(int32_t));
    if (!rd.ok(static_cast<size_t>(hdr.n_imgs) * sizeof(basalt::core::ConversationImageKey))) {
        err = "KvSsdSessionStore: truncated imgs";
        return false;
    }
    out.live_imgs.resize(static_cast<size_t>(hdr.n_imgs));
    rd.bytes(out.live_imgs.data(), out.live_imgs.size() * sizeof(basalt::core::ConversationImageKey));

    basalt::core::ConversationCheckpoint dummy;
    if (!rd.ckpt(dummy)) {
        err = "KvSsdSessionStore: truncated live state";
        return false;
    }
    const size_t scale_bytes = static_cast<size_t>(hdr.n_blocks) * kScaleBytesPerBlock;
    const size_t pooled_bytes = static_cast<size_t>(hdr.idx_pooled_rows) * static_cast<size_t>(hdr.idx_dim) * sizeof(float);
    const bool has_v_scale = (kv_fmt_ != basalt::kernels::kKvHybrid);
    for (int q = 0; q < n_qsa_layers_; ++q) {
        if (!rd.ok(pooled_bytes + scale_bytes + (has_v_scale ? scale_bytes : 0))) {
            err = "KvSsdSessionStore: truncated layer tables";
            return false;
        }
        rd.off += pooled_bytes + scale_bytes + (has_v_scale ? scale_bytes : 0);
    }

    out.checkpoints.resize(static_cast<size_t>(hdr.n_ckpts));
    for (uint64_t i = 0; i < hdr.n_ckpts; ++i) {
        basalt::core::ConversationCheckpoint c;
        if (!rd.ckpt(c)) {
            err = "KvSsdSessionStore: truncated checkpoint";
            return false;
        }
        out.checkpoints[static_cast<size_t>(i)] = {c.source, std::move(c.ids), std::move(c.imgs)};
    }
    return true;
}

bool KvSsdSessionStore::open(const std::string& dir, uint64_t identity, int kv_fmt, int n_qsa_layers,
                             uint64_t budget_bytes, std::string& err) {
    open_ = false;
    entries_.clear();
    stats_ = {};
    dir_ = dir;
    identity_ = identity;
    kv_fmt_ = kv_fmt;
    n_qsa_layers_ = n_qsa_layers;
    budget_bytes_ = budget_bytes;
    clock_ = 0;
    next_id_ = 1;

    if (!basalt::platform::make_dirs(dir_)) {
        err = "KvSsdSessionStore: cannot create " + dir_;
        return false;
    }
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) {
        err = "KvSsdSessionStore: cannot list " + dir_;
        return false;
    }

    struct Candidate {
        std::string stem;
        std::string path;
        int64_t mtime = 0;
    };
    std::vector<Candidate> metas;
    for (const auto& f : files) {
        if (ends_with(f.name, ".tmp")) {
            basalt::platform::remove_file(dir_ + "/" + f.name);
            continue;
        }
        if (ends_with(f.name, ".kvmeta")) {
            metas.push_back({f.name.substr(0, f.name.size() - 7), dir_ + "/" + f.name, f.mtime});
        }
    }
    std::sort(metas.begin(), metas.end(), [](const Candidate& a, const Candidate& b) {
        return a.mtime < b.mtime;
    });

    for (const auto& m : metas) {
        Entry e;
        std::string verr;
        if (!validate_entry_files_locked(m.path, e, verr)) {
            ++stats_.dropped;
            drop_entry_files(m.stem);
            continue;
        }
        bool ssd_ok = true;
        uint64_t ssd_total = 0;
        for (int q = 0; q < n_qsa_layers_; ++q) {
            uint64_t lsz = 0;
            if (!basalt::platform::file_size(layer_path(m.stem, q), lsz) ||
                lsz < static_cast<uint64_t>(e.n_blocks) * basalt::platform::kKvSsdBlockBytes) {
                ssd_ok = false;
                break;
            }
            ssd_total += lsz;
        }
        if (!ssd_ok) {
            ++stats_.dropped;
            drop_entry_files(m.stem);
            continue;
        }
        e.stem = m.stem;
        e.id = next_id_++;
        e.used = ++clock_;
        e.bytes += ssd_total;
        entries_.push_back(std::move(e));
        stats_.bytes += entries_.back().bytes;
    }

    evict_locked();
    stats_.entries = entries_.size();
    open_ = true;
    return true;
}

void KvSsdSessionStore::evict_locked() {
    while (stats_.bytes > budget_bytes_ && !entries_.empty()) {
        size_t victim = 0;
        for (size_t i = 1; i < entries_.size(); ++i) {
            if (entries_[i].used < entries_[victim].used) victim = i;
        }
        stats_.bytes -= entries_[victim].bytes;
        drop_entry_files(entries_[victim].stem);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
        ++stats_.evicted;
    }
    stats_.entries = entries_.size();
}

KvSsdSessionStore::Match KvSsdSessionStore::best(const int32_t* prompt, size_t n,
                                                 const std::vector<basalt::core::ConversationImageKey>& images,
                                                 bool cvec) const {
    Match m;
    if (!open_ || prompt == nullptr || n <= 1) return m;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = entries_[i];
        if (e.cvec != cvec) continue;
        const size_t lt = static_cast<size_t>(e.live_tokens);
        if (lt > static_cast<size_t>(m.tokens) && lt < n &&
            basalt::core::conversation_ids_equal(e.live_ids.data(), lt, prompt) &&
            imgs_prefix_eq(images, lt, e.live_imgs)) {
            m = {i, static_cast<int64_t>(lt), true, 0, e.live_tokens, e.id};
        }
        for (size_t c = 0; c < e.checkpoints.size(); ++c) {
            const auto& ck = e.checkpoints[c];
            const size_t ct = ck.ids.size();
            if (ct > static_cast<size_t>(m.tokens) && ct < n &&
                basalt::core::conversation_ids_equal(ck.ids.data(), ct, prompt) &&
                imgs_prefix_eq(images, ct, ck.imgs)) {
                m = {i, static_cast<int64_t>(ct), false, c, e.live_tokens, e.id};
            }
        }
    }
    return m;
}

bool KvSsdSessionStore::has_fresh(const std::vector<int32_t>& ids,
                                  const std::vector<basalt::core::ConversationImageKey>& images,
                                  const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec,
                                  int64_t min_tokens, int64_t stale_tokens) const {
    if (!open_) return true;
    if (static_cast<int64_t>(ids.size()) < min_tokens) return true;
    int64_t deepest = 0;
    for (const auto& c : checkpoints) deepest = std::max<int64_t>(deepest, static_cast<int64_t>(c.ids.size()));
    if (deepest <= 0) deepest = static_cast<int64_t>(ids.size());
    const Match m = best(ids.data(), ids.size(), images, cvec);
    return m.tokens > 0 && m.tokens + stale_tokens >= deepest;
}

bool KvSsdSessionStore::put(const basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                            basalt::kernels::KvSsdTier& kv_ssd, const std::vector<std::string>& active_paths,
                            const basalt::core::QsaState* mtp_kv, const std::vector<int32_t>& live_ids,
                            const std::vector<basalt::core::ConversationImageKey>& live_imgs,
                            const std::vector<basalt::core::ConversationCheckpoint>& checkpoints, bool cvec,
                            std::string& err) {
    if (!open_) { err = "KvSsdSessionStore: not open"; return false; }
    if (live_ids.empty() || active_paths.size() != static_cast<size_t>(n_qsa_layers_) ||
        ss.qsa_alloc != n_qsa_layers_) {
        err = "KvSsdSessionStore::put: invalid session or layer count";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("KvSsdSessionStore::put sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!kv_ssd.flush_all_dirty(err)) return false;

    const auto shapes = basalt::kernels::qsa_real_shapes();
    const int64_t live_n = static_cast<int64_t>(live_ids.size());
    const int64_t n_blocks = (live_n + shapes.page_size - 1) / shapes.page_size;
    const int64_t pooled_rows = live_n / shapes.idx_block + 1;
    const size_t pooled_bytes = static_cast<size_t>(pooled_rows) * static_cast<size_t>(g.idx_key_dim) * sizeof(float);
    const size_t scale_bytes = static_cast<size_t>(n_blocks) * kScaleBytesPerBlock;
    const bool has_v_scale = (kv_fmt_ != basalt::kernels::kKvHybrid);

    basalt::core::ConversationCheckpoint live_ckpt;
    live_ckpt.source = basalt::core::ConversationCheckpoint::kTurnEnd;
    live_ckpt.ids = live_ids;
    live_ckpt.imgs = live_imgs;
    if (!basalt::core::conversation_checkpoint_save(live_ckpt, ss, g, err)) return false;

    std::vector<basalt::core::ConversationCheckpoint> valid_ckpts;
    for (const auto& ck : checkpoints) {
        if (ck.ids.size() <= live_ids.size() &&
            std::equal(ck.ids.begin(), ck.ids.end(), live_ids.begin())) {
            valid_ckpts.push_back(ck);
        }
    }

    Writer w;
    w.bytes(live_ids.data(), live_ids.size() * sizeof(int32_t));
    w.bytes(live_imgs.data(), live_imgs.size() * sizeof(basalt::core::ConversationImageKey));
    w.ckpt(live_ckpt);

    std::vector<float> pooled_host(static_cast<size_t>(pooled_rows) * static_cast<size_t>(g.idx_key_dim));
    std::vector<uint8_t> ks(scale_bytes), vs(has_v_scale ? scale_bytes : 0);
    for (int q = 0; q < n_qsa_layers_; ++q) {
        const basalt::core::QsaState& st = ss.qsa_states[ss.qsa_ord0 + q];
        if (cudaMemcpy(pooled_host.data(), st.idx_pooled, pooled_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = std::string("KvSsdSessionStore::put idx_pooled copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!kv_ssd.save_scales(q, n_blocks, ks.data(), has_v_scale ? vs.data() : nullptr, err)) return false;
        w.bytes(pooled_host.data(), pooled_bytes);
        w.bytes(ks.data(), scale_bytes);
        if (has_v_scale) w.bytes(vs.data(), scale_bytes);
    }

    for (const auto& ck : valid_ckpts) w.ckpt(ck);

    basalt::core::ConversationKv mtp_img;
    if (mtp_kv != nullptr) {
        if (!basalt::core::conversation_kv_save(mtp_img, *mtp_kv, g, live_n, false, err)) return false;
        w.conv_buf(mtp_img.k);
        w.conv_buf(mtp_img.v);
        w.conv_buf(mtp_img.k_scale);
        w.conv_buf(mtp_img.v_scale);
    }

    MetaHeader hdr{};
    std::memcpy(hdr.magic, kMetaMagic, sizeof kMetaMagic);
    hdr.kv_fmt = static_cast<uint32_t>(kv_fmt_);
    hdr.identity = identity_;
    hdr.payload_hash = basalt::core::conversation_store_hash(w.buf.data(), w.buf.size(), 1);
    hdr.n_qsa_layers = n_qsa_layers_;
    hdr.cvec = cvec ? 1 : 0;
    hdr.n_blocks = n_blocks;
    hdr.idx_pooled_rows = pooled_rows;
    hdr.idx_dim = g.idx_key_dim;
    hdr.n_ids = live_ids.size();
    hdr.n_imgs = live_imgs.size();
    hdr.n_ckpts = valid_ckpts.size();
    if (mtp_kv != nullptr) {
        hdr.has_mtp = 1;
        hdr.mtp_format = static_cast<uint32_t>(mtp_img.format);
        hdr.mtp_cells = mtp_img.cells;
        hdr.mtp_heads = mtp_img.heads;
        hdr.mtp_head_dim = mtp_img.head_dim;
        hdr.mtp_page_size = mtp_img.page_size;
    }

    const uint64_t new_id = next_id_++;
    const std::string stem = hex_id(new_id);
    uint64_t ssd_total = 0;
    for (int q = 0; q < n_qsa_layers_; ++q) {
        const std::string dst = layer_path(stem, q);
        if (!basalt::platform::kv_ssd_clone_file(active_paths[static_cast<size_t>(q)], dst, err)) {
            drop_entry_files(stem);
            return false;
        }
        uint64_t fsz = 0;
        if (basalt::platform::file_size(dst, fsz)) ssd_total += fsz;
    }

    std::vector<uint8_t> meta_all(sizeof(MetaHeader) + w.buf.size());
    std::memcpy(meta_all.data(), &hdr, sizeof(MetaHeader));
    if (!w.buf.empty()) std::memcpy(meta_all.data() + sizeof(MetaHeader), w.buf.data(), w.buf.size());
    if (!write_file_atomic(meta_path(stem), meta_all.data(), meta_all.size(), err)) {
        drop_entry_files(stem);
        return false;
    }

    // Drop superseded snapshots of the exact same growing conversation to keep storage tidy.
    for (size_t i = entries_.size(); i-- > 0;) {
        const Entry& prev = entries_[i];
        if (prev.cvec == cvec && prev.live_ids.size() <= live_ids.size() &&
            std::equal(prev.live_ids.begin(), prev.live_ids.end(), live_ids.begin()) &&
            imgs_prefix_eq(live_imgs, prev.live_ids.size(), prev.live_imgs)) {
            stats_.bytes -= prev.bytes;
            drop_entry_files(prev.stem);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    Entry ne;
    ne.id = new_id;
    ne.stem = stem;
    ne.live_tokens = live_n;
    ne.n_blocks = n_blocks;
    ne.cvec = cvec;
    ne.bytes = meta_all.size() + ssd_total;
    ne.used = ++clock_;
    ne.live_ids = live_ids;
    ne.live_imgs = live_imgs;
    for (const auto& ck : valid_ckpts) ne.checkpoints.push_back({ck.source, ck.ids, ck.imgs});
    entries_.push_back(std::move(ne));
    stats_.bytes += entries_.back().bytes;
    ++stats_.written;
    stats_.written_bytes += meta_all.size() + ssd_total;
    last_meta_bytes_ = meta_all.size();
    last_ssd_bytes_ = ssd_total;
    evict_locked();
    return true;
}

bool KvSsdSessionStore::restore(const Match& m, basalt::core::SessionState& ss, const basalt::core::ModelGeometry& g,
                                basalt::kernels::KvSsdTier& kv_ssd, const std::vector<std::string>& active_paths,
                                const basalt::core::QsaState* mtp_kv, std::vector<int32_t>& live_ids_out,
                                std::vector<basalt::core::ConversationImageKey>& live_imgs_out,
                                std::vector<basalt::core::ConversationCheckpoint>& checkpoints_out, bool& cvec_out,
                                std::string& err) {
    if (!open_ || m.index >= entries_.size() || entries_[m.index].id != m.entry_id) {
        err = "KvSsdSessionStore::restore: stale match";
        return false;
    }
    if (active_paths.size() != static_cast<size_t>(n_qsa_layers_) || ss.qsa_alloc != n_qsa_layers_) {
        err = "KvSsdSessionStore::restore: layer count mismatch";
        return false;
    }

    Entry& entry = entries_[m.index];
    std::vector<uint8_t> raw;
    if (!read_file_all(meta_path(entry.stem), raw, err)) {
        stats_.bytes -= entry.bytes;
        drop_entry_files(entry.stem);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(m.index));
        stats_.entries = entries_.size();
        ++stats_.dropped;
        return false;
    }

    MetaHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(MetaHeader));
    const uint8_t* payload = raw.data() + sizeof(MetaHeader);
    const size_t payload_bytes = raw.size() - sizeof(MetaHeader);
    if (std::memcmp(hdr.magic, kMetaMagic, sizeof kMetaMagic) != 0 || hdr.version != kMetaVersion ||
        hdr.conv_format != basalt::core::kConversationFormat || hdr.kv_fmt != static_cast<uint32_t>(kv_fmt_) ||
        hdr.identity != identity_ || hdr.n_qsa_layers != n_qsa_layers_ ||
        basalt::core::conversation_store_hash(payload, payload_bytes, 1) != hdr.payload_hash) {
        stats_.bytes -= entry.bytes;
        drop_entry_files(entry.stem);
        entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(m.index));
        stats_.entries = entries_.size();
        ++stats_.dropped;
        err = "KvSsdSessionStore::restore: metadata verification failed";
        return false;
    }
    if ((hdr.has_mtp != 0) != (mtp_kv != nullptr)) {
        err = "KvSsdSessionStore::restore: drafter presence mismatch";
        return false;
    }

    Reader rd{payload, payload_bytes, 0};
    live_ids_out.resize(static_cast<size_t>(hdr.n_ids));
    if (!rd.bytes(live_ids_out.data(), live_ids_out.size() * sizeof(int32_t))) return false;
    live_imgs_out.resize(static_cast<size_t>(hdr.n_imgs));
    if (!rd.bytes(live_imgs_out.data(), live_imgs_out.size() * sizeof(basalt::core::ConversationImageKey))) return false;

    basalt::core::ConversationCheckpoint live_ckpt;
    if (!rd.ckpt(live_ckpt)) {
        err = "KvSsdSessionStore::restore: invalid live checkpoint";
        return false;
    }

    const size_t pooled_bytes = static_cast<size_t>(hdr.idx_pooled_rows) * static_cast<size_t>(hdr.idx_dim) * sizeof(float);
    const size_t scale_bytes = static_cast<size_t>(hdr.n_blocks) * kScaleBytesPerBlock;
    const bool has_v_scale = (kv_fmt_ != basalt::kernels::kKvHybrid);
    if (hdr.idx_dim != g.idx_key_dim || !rd.ok(static_cast<size_t>(n_qsa_layers_) * (pooled_bytes + scale_bytes + (has_v_scale ? scale_bytes : 0)))) {
        err = "KvSsdSessionStore::restore: truncated layer payload";
        return false;
    }
    std::vector<const float*> layer_pooled(static_cast<size_t>(n_qsa_layers_));
    std::vector<const uint8_t*> layer_ks(static_cast<size_t>(n_qsa_layers_));
    std::vector<const uint8_t*> layer_vs(static_cast<size_t>(n_qsa_layers_), nullptr);
    for (int q = 0; q < n_qsa_layers_; ++q) {
        layer_pooled[static_cast<size_t>(q)] = reinterpret_cast<const float*>(rd.p + rd.off);
        rd.off += pooled_bytes;
        layer_ks[static_cast<size_t>(q)] = rd.p + rd.off;
        rd.off += scale_bytes;
        if (has_v_scale) {
            layer_vs[static_cast<size_t>(q)] = rd.p + rd.off;
            rd.off += scale_bytes;
        }
    }

    checkpoints_out.resize(static_cast<size_t>(hdr.n_ckpts));
    for (uint64_t i = 0; i < hdr.n_ckpts; ++i) {
        if (!rd.ckpt(checkpoints_out[static_cast<size_t>(i)])) {
            err = "KvSsdSessionStore::restore: invalid checkpoint payload";
            return false;
        }
    }

    basalt::core::ConversationKv mtp_img;
    if (hdr.has_mtp != 0) {
        mtp_img.format = static_cast<int>(hdr.mtp_format);
        mtp_img.cells = hdr.mtp_cells;
        mtp_img.heads = hdr.mtp_heads;
        mtp_img.head_dim = hdr.mtp_head_dim;
        mtp_img.page_size = hdr.mtp_page_size;
        mtp_img.pooled_rows = 0;
        mtp_img.idx_dim = g.idx_key_dim;
        if (!rd.conv_buf(mtp_img.k) || !rd.conv_buf(mtp_img.v) ||
            !rd.conv_buf(mtp_img.k_scale) || !rd.conv_buf(mtp_img.v_scale)) {
            err = "KvSsdSessionStore::restore: truncated MTP state";
            return false;
        }
    }

    // Clone immutable saved layer files to the working `.active-*` paths and rebind KvSsdTier.
    for (int q = 0; q < n_qsa_layers_; ++q) {
        const std::string src_layer = layer_path(entry.stem, q);
        const std::string& dst_active = active_paths[static_cast<size_t>(q)];
        if (!basalt::platform::kv_ssd_clone_file(src_layer, dst_active, err)) return false;
        if (!kv_ssd.rebind_layer_file(q, dst_active, false, hdr.n_blocks, err)) return false;
        if (!kv_ssd.load_scales(q, hdr.n_blocks, layer_ks[static_cast<size_t>(q)], layer_vs[static_cast<size_t>(q)], err)) {
            return false;
        }
        const basalt::core::QsaState& st = ss.qsa_states[ss.qsa_ord0 + q];
        if (st.kv_arena != nullptr && st.kv_arena->cells() < static_cast<int64_t>(hdr.n_ids)) {
            err = "KvSsdSessionStore::restore: target KvArena has fewer backed cells than restored sequence";
            return false;
        }
        if (cudaMemcpy(st.idx_pooled, layer_pooled[static_cast<size_t>(q)], pooled_bytes, cudaMemcpyHostToDevice) !=
            cudaSuccess) {
            err = std::string("KvSsdSessionStore::restore idx_pooled copy: ") +
                  cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (st.kv_mode == 1) basalt::kernels::kv_stream_reset(st.map, nullptr);
    }

    if (!basalt::core::conversation_checkpoint_restore(live_ckpt, ss, g, err)) return false;
    if (mtp_kv != nullptr) {
        if (!basalt::core::conversation_kv_restore(mtp_img, *mtp_kv, g, static_cast<int64_t>(hdr.n_ids), false, err)) {
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("KvSsdSessionStore::restore sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    cvec_out = hdr.cvec != 0;
    entry.used = ++clock_;
    ++stats_.restored;
    stats_.restored_bytes += raw.size();
    last_meta_bytes_ = raw.size();
    last_ssd_bytes_ = entry.bytes - raw.size();
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
