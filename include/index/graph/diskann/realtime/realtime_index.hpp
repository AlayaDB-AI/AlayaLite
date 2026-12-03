// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

/**
 * @file realtime_index.hpp
 * @brief Realtime ingestion layer over the updatable DiskANN index.
 *
 * `DiskANNIndex::insert` updates the on-disk graph synchronously: one disk
 * beam search plus a read-modify-write of up to R neighbor records per vector,
 * serialized by an index-wide lock. That path is built for batch throughput,
 * not per-write latency. Production vector stores (Milvus growing segments,
 * FreshDiskANN's in-memory TempIndex, LSM-style engines) instead keep the disk
 * graph off the write path. This class does the same:
 *
 *   write  -> WAL append -> memtable (concurrent in-memory HNSW), searchable
 *             as soon as the call returns
 *   delete -> memtable tombstone, or a "hidden" mark on the disk copy that
 *             searches filter out
 *   merge  -> a background thread freezes full memtables and folds them into
 *             the disk graph with the batched in-place update path
 *             (DiskANNIndex::batch_insert / batch_remove_by_labels), then
 *             checkpoints the disk index and drops that generation's WAL file
 *   search -> disk beam search + every live memtable, merged by distance and
 *             filtered by label ownership
 *
 * Label ownership: `mem_labels_` maps each label whose current version lives in
 * a memtable to (generation, slot). A disk result is accepted only if its label
 * is neither in `mem_labels_` nor in `disk_hidden_`; a memtable result only if
 * `mem_labels_` still points at that exact slot. A short reader grace period
 * before each merge's bookkeeping cleanup guarantees no search observes a disk
 * index state older than the bookkeeping it filters against.
 *
 * Directory layout:
 *   <dir>/realtime.manifest   dim, merged generation, disk build parameters
 *   <dir>/disk/               DiskANNIndex directory (absent until the first
 *                             merge when created empty)
 *   <dir>/wal/wal_<gen>.log   one write-ahead log per memtable generation
 *
 * Merges update the disk graph in place; the disk index itself is checkpointed
 * (flushed and recorded in the manifest) only every `checkpoint_every_merges`
 * merges, on merge() and on close(), because a checkpoint rewrites the index
 * metadata, PQ codes and node cache. WAL generations are deleted only once a
 * checkpoint covers them. Crash recovery loads the last checkpoint and replays
 * every newer WAL generation (inserts as upserts, deletes as
 * delete-if-present), so every write that was durable per the WAL sync mode
 * survives; generations merged after the checkpoint are simply merged again.
 * Disk pages written after the checkpoint can disagree with its metadata; that
 * affects graph quality only, never results, because the disk search
 * bounds-checks neighbor ids, skips free slots, and every label touched after
 * the checkpoint is hidden or replaced by the replay.
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "index/graph/diskann/diskann_index.hpp"
#include "index/graph/diskann/realtime/mem_hnsw.hpp"
#include "index/graph/diskann/realtime/wal.hpp"
#include "utils/platform_fs.hpp"

namespace alaya::diskann {

/// Configuration of the realtime layer.
///
/// The disk graph's build parameters are fixed when the index directory is
/// created (build / create / create_from_disk_index) and stored in its manifest.
struct RealtimeParams {
  DiskANNLoadParams load{};            ///< disk index load parameters; `updatable` is forced on
  uint32_t memtable_capacity = 65536;  ///< vectors per memtable before it is frozen
  uint32_t max_frozen_memtables = 2;   ///< writers block once this many await merging
  realtime::MemHNSWParams memtable{};  ///< in-memory graph parameters
  realtime::WalSyncMode wal_sync = realtime::WalSyncMode::kPeriodic;
  uint32_t wal_sync_interval_ms = 50;  ///< kPeriodic fsync interval
  uint32_t merge_threads = 8;
  ///< workers a merge uses for the disk graph update (overrides
  ///< load.update_insert_threads; 0 keeps it). Merges share cores with queries,
  ///< so this trades merge speed against foreground search latency.
  uint32_t checkpoint_every_merges = 4;
  ///< persist the disk index every N merges; WAL generations are kept until then
  uint32_t merge_batch_size = 128;  ///< DiskANNIndex::batch_insert chunk size
  uint32_t merge_interval_ms = 0;   ///< also freeze a non-empty memtable this old (0 = off)
  bool background_merge = true;     ///< false: merges run only inside merge()
};

/// Per-query configuration.
struct RealtimeSearchParams {
  DiskANNSearchParams disk{};  ///< disk beam search parameters
  uint32_t memtable_ef = 64;   ///< memtable HNSW candidate list size
  uint32_t disk_overfetch = 0;
  ///< extra disk results requested to make up for filtered (deleted / replaced)
  ///< labels; 0 = automatic (min(top_k, hidden disk labels)).
};

/// Point-in-time counters.
struct RealtimeStats {
  uint64_t live_count = 0;       ///< visible labels
  uint64_t disk_live_count = 0;  ///< live records inside the disk index (incl. hidden)
  uint64_t active_memtable_size = 0;
  uint64_t frozen_memtables = 0;
  uint64_t memtable_labels = 0;     ///< labels whose current version is in a memtable
  uint64_t hidden_disk_labels = 0;  ///< disk records awaiting removal by a merge
  uint64_t merges_completed = 0;
  uint64_t merged_vectors = 0;
  double last_merge_seconds = 0.0;
  double last_merge_remove_seconds = 0.0;  ///< batch_remove_by_labels of hidden records
  double last_merge_insert_seconds = 0.0;  ///< batch_insert (or the first disk build)
  double last_merge_flush_seconds = 0.0;   ///< disk checkpoint (0 when this merge skipped it)
  uint64_t wal_generation = 0;
  uint64_t wal_bytes = 0;
  std::string last_merge_error;
};

class RealtimeDiskANNIndex {
 public:
  static constexpr uint64_t kNoLabel = DiskANNIndex::kNoLabel;

  RealtimeDiskANNIndex() = default;
  ~RealtimeDiskANNIndex() {
    try {
      close();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // close() persisted everything it could; destructors must not throw.
    }
  }
  RealtimeDiskANNIndex(const RealtimeDiskANNIndex &) = delete;
  auto operator=(const RealtimeDiskANNIndex &) -> RealtimeDiskANNIndex & = delete;

  // ------------------------------------------------------------ lifecycle
  /// Create a realtime index directory whose disk part is built from @p vectors.
  static void build(const std::filesystem::path &dir,
                    const float *vectors,
                    const uint64_t *labels,
                    uint64_t n,
                    uint64_t dim,
                    const DiskANNBuildParams &build_params) {
    prepare_new_dir(dir);
    try {
      DiskANNIndex::build((dir / "disk").string(), vectors, labels, n, dim, build_params);
      write_manifest(dir, Manifest{static_cast<uint32_t>(dim), 0, true, build_params});
    } catch (...) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      throw;
    }
  }

  /// Create an empty realtime index; the disk graph is built by the first merge.
  static void create(const std::filesystem::path &dir,
                     uint64_t dim,
                     const DiskANNBuildParams &build_params) {
    if (dim == 0) {
      throw std::invalid_argument("RealtimeDiskANNIndex::create: dim must be > 0");
    }
    if (build_params.pq_n_chunks > 0 && dim % build_params.pq_n_chunks != 0) {
      throw std::invalid_argument("RealtimeDiskANNIndex::create: dim not divisible by pq_n_chunks");
    }
    prepare_new_dir(dir);
    write_manifest(dir, Manifest{static_cast<uint32_t>(dim), 0, false, build_params});
  }

  /// Wrap a copy of an existing DiskANNIndex directory as a realtime index.
  static void create_from_disk_index(const std::filesystem::path &dir,
                                     const std::filesystem::path &disk_index_dir,
                                     const DiskANNBuildParams &build_params) {
    DiskANNIndex probe;
    probe.load(disk_index_dir.string(), DiskANNLoadParams{});
    const auto dim = static_cast<uint32_t>(probe.dim());
    prepare_new_dir(dir);
    try {
      std::filesystem::copy(disk_index_dir, dir / "disk", std::filesystem::copy_options::recursive);
      write_manifest(dir, Manifest{dim, 0, true, build_params});
    } catch (...) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      throw;
    }
  }

  /// Open @p dir, replay its WAL, and start the background merger.
  void open(const std::filesystem::path &dir, const RealtimeParams &params = {}) {
    close();
    if (params.memtable_capacity == 0) {
      throw std::invalid_argument("RealtimeDiskANNIndex::open: memtable_capacity must be > 0");
    }
    dir_ = dir;
    params_ = params;
    params_.load.updatable = true;
    params_.max_frozen_memtables = std::max<uint32_t>(1, params_.max_frozen_memtables);
    params_.merge_batch_size = std::max<uint32_t>(1, params_.merge_batch_size);
    manifest_ = read_manifest(dir_);
    dim_ = manifest_.dim;
    if (params_.merge_threads > 0) {
      params_.load.update_insert_threads = params_.merge_threads;
    }
    params_.checkpoint_every_merges = std::max<uint32_t>(1, params_.checkpoint_every_merges);
    std::error_code ec;
    std::filesystem::remove_all(dir_ / "disk.tmp", ec);
    if (!manifest_.has_disk) {
      // A crash between building the first disk graph and recording it.
      std::filesystem::remove_all(dir_ / "disk", ec);
    }

    if (manifest_.has_disk) {
      auto disk = std::make_shared<DiskANNIndex>();
      disk->load((dir_ / "disk").string(), params_.load);
      disk_ = std::move(disk);
    }

    // Discover WAL generations; anything at or below the merged generation is
    // already in the disk checkpoint.
    const std::filesystem::path wal_dir = dir_ / "wal";
    std::filesystem::create_directories(wal_dir);
    std::map<uint64_t, std::filesystem::path> pending;
    uint64_t max_gen = manifest_.merged_generation;
    for (const auto &entry : std::filesystem::directory_iterator(wal_dir)) {
      uint64_t gen = 0;
      if (!realtime::WalWriter::parse_generation(entry.path(), gen)) {
        continue;
      }
      max_gen = std::max(max_gen, gen);
      if (gen <= manifest_.merged_generation) {
        std::filesystem::remove(entry.path(), ec);
      } else {
        pending.emplace(gen, entry.path());
      }
    }

    wal_ = std::make_unique<realtime::WalWriter>(wal_dir,
                                                 dim_,
                                                 params_.wal_sync,
                                                 params_.wal_sync_interval_ms);
    generation_ = max_gen;
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      live_count_ = disk_ ? disk_->size() : 0;
      active_ = new_memtable_locked();
      open_ = true;
    }

    // Re-log every surviving record into the new generation, then drop the
    // old files: replay is idempotent, so a crash mid-recovery is harmless.
    replaying_ = true;
    try {
      for (const auto &[gen, path] : pending) {
        realtime::WalWriter::replay(path, dim_, [this](const realtime::WalEntry &e) {
          if (e.op == realtime::WalOp::kInsert) {
            write_insert(e.vector, e.label, true);
          } else {
            write_remove(e.label, false);
          }
        });
      }
    } catch (...) {
      replaying_ = false;
      abort_open();
      throw;
    }
    replaying_ = false;
    wal_->sync();
    for (const auto &[gen, path] : pending) {
      std::filesystem::remove(path, ec);
    }

    stop_ = false;
    if (params_.background_merge) {
      merger_ = std::thread([this] {
        merge_loop();
      });
    }
  }

  /// Stop the merger and persist the WAL. Unmerged writes stay in the WAL and
  /// are replayed by the next open().
  void close() {
    if (!open_) {
      return;
    }
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (merger_.joinable()) {
      merger_.join();
    }
    {
      std::lock_guard<std::mutex> merge_lock(merge_mutex_);
      checkpoint_locked();  // so a reopen does not replay already-merged generations
    }
    if (wal_) {
      wal_->close();
      wal_.reset();
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    disk_.reset();
    active_.reset();
    frozen_.clear();
    mem_labels_.clear();
    disk_hidden_.clear();
    open_ = false;
  }

  [[nodiscard]] bool is_open() const { return open_; }
  [[nodiscard]] uint64_t dim() const { return dim_; }

  // --------------------------------------------------------------- writes
  /// Insert a new label; throws std::invalid_argument if it already exists.
  void insert(const float *vector, uint64_t label) {
    check_vector(vector);
    const uint64_t lsn = write_insert(vector, label, false);
    durable_point(lsn);
  }

  /// Insert or replace a label.
  void upsert(const float *vector, uint64_t label) {
    check_vector(vector);
    const uint64_t lsn = write_insert(vector, label, true);
    durable_point(lsn);
  }

  /// Insert (or upsert) @p n row-major vectors using up to @p num_threads writers.
  void batch_insert(const float *vectors,
                    const uint64_t *labels,
                    uint64_t n,
                    uint32_t num_threads = 1,
                    bool upsert = false) {
    if (n == 0) {
      return;
    }
    check_vector(vectors);
    if (labels == nullptr) {
      throw std::invalid_argument("RealtimeDiskANNIndex::batch_insert: null labels");
    }
    {
      std::unordered_set<uint64_t> seen;
      seen.reserve(n);
      for (uint64_t i = 0; i < n; ++i) {
        if (!seen.insert(labels[i]).second) {
          throw std::invalid_argument(
              "RealtimeDiskANNIndex::batch_insert: duplicate label in batch");
        }
      }
    }
    if (!upsert) {
      std::shared_lock<std::shared_mutex> lock(mu_);
      for (uint64_t i = 0; i < n; ++i) {
        if (locate_locked(labels[i]).kind != Where::kNone) {
          throw std::invalid_argument("RealtimeDiskANNIndex::batch_insert: label " +
                                      std::to_string(labels[i]) + " already exists");
        }
      }
    }
    std::atomic<uint64_t> next{0};
    std::atomic<uint64_t> max_lsn{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&]() {
      try {
        for (uint64_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
          const uint64_t lsn = write_insert(vectors + i * dim_, labels[i], upsert);
          uint64_t cur = max_lsn.load();
          while (cur < lsn && !max_lsn.compare_exchange_weak(cur, lsn)) {
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) {
          error = std::current_exception();
        }
        next.store(n);
      }
    };
    run_workers(num_threads, n, worker);
    if (error) {
      std::rethrow_exception(error);
    }
    durable_point(max_lsn.load());
  }

  /// Delete a label; throws std::out_of_range if it does not exist.
  void remove(uint64_t label) {
    const uint64_t lsn = write_remove(label, true);
    durable_point(lsn);
  }

  /// Delete every label in @p labels; all must exist (checked up front).
  void batch_remove(const uint64_t *labels, uint64_t n) {
    if (n == 0) {
      return;
    }
    if (labels == nullptr) {
      throw std::invalid_argument("RealtimeDiskANNIndex::batch_remove: null labels");
    }
    {
      std::unordered_set<uint64_t> seen;
      seen.reserve(n);
      std::shared_lock<std::shared_mutex> lock(mu_);
      for (uint64_t i = 0; i < n; ++i) {
        if (!seen.insert(labels[i]).second) {
          throw std::invalid_argument(
              "RealtimeDiskANNIndex::batch_remove: duplicate label in batch");
        }
        if (locate_locked(labels[i]).kind == Where::kNone) {
          throw std::out_of_range("RealtimeDiskANNIndex::batch_remove: label " +
                                  std::to_string(labels[i]) + " not found");
        }
      }
    }
    uint64_t lsn = 0;
    for (uint64_t i = 0; i < n; ++i) {
      lsn = write_remove(labels[i], false);
    }
    durable_point(lsn);
  }

  [[nodiscard]] bool contains(uint64_t label) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return locate_locked(label).kind != Where::kNone;
  }

  [[nodiscard]] uint64_t size() const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    return live_count_;
  }

  /// Make every write so far durable (fsync the WAL).
  void sync() {
    ensure_open();
    wal_->sync();
  }

  /**
   * @brief Fold all buffered writes into the disk index and checkpoint it.
   * Blocks until every memtable that existed at the call has been merged.
   */
  void merge() {
    ensure_open();
    uint64_t target = 0;
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      if (active_->graph.size() > 0 || !disk_hidden_.empty()) {
        freeze_active_locked();
      }
      target = generation_ - 1;  // every generation below the new active one
    }
    cv_.notify_all();
    if (!params_.background_merge) {
      std::lock_guard<std::mutex> merge_lock(merge_mutex_);
      while (merge_one()) {
      }
      checkpoint_locked();
      return;
    }
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      cv_.wait(lock, [&] {
        return stop_ || frozen_.empty() || frozen_.front()->generation > target ||
               !last_merge_error_.empty();
      });
      if (!last_merge_error_.empty()) {
        throw std::runtime_error("RealtimeDiskANNIndex::merge: " + last_merge_error_);
      }
    }
    std::lock_guard<std::mutex> merge_lock(merge_mutex_);
    checkpoint_locked();
  }

  // --------------------------------------------------------------- search
  /**
   * @brief k-NN search over disk + memtables.
   * @return number of results written; unused slots get kNoLabel / FLT_MAX.
   */
  uint32_t search(const float *query,
                  uint32_t top_k,
                  uint64_t *out_labels,
                  float *out_distances,
                  const RealtimeSearchParams &params = {}) const {
    if (query == nullptr || out_labels == nullptr || out_distances == nullptr) {
      throw std::invalid_argument("RealtimeDiskANNIndex::search: null buffer");
    }
    if (top_k == 0) {
      throw std::invalid_argument("RealtimeDiskANNIndex::search: top_k must be > 0");
    }
    ensure_open();
    ReaderGuard reader(*this);

    std::vector<std::shared_ptr<MemTable>> tables;
    std::shared_ptr<DiskANNIndex> disk;
    uint32_t overfetch = params.disk_overfetch;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      tables.reserve(frozen_.size() + 1);
      tables.push_back(active_);
      tables.insert(tables.end(), frozen_.begin(), frozen_.end());
      disk = disk_;
      // Hidden labels (deleted or replaced disk records) are the only disk
      // results the filter drops for good, so they bound the shortfall.
      if (overfetch == 0 && !disk_hidden_.empty()) {
        overfetch = static_cast<uint32_t>(std::min<uint64_t>(top_k, disk_hidden_.size()));
      }
    }

    std::vector<Candidate> cand;
    cand.reserve(static_cast<size_t>(top_k) * (tables.size() + 2));
    for (const auto &table : tables) {
      for (const auto &hit : table->graph.search(query, top_k, params.memtable_ef)) {
        cand.push_back({hit.distance, table->graph.label(hit.slot), table->generation, hit.slot});
      }
    }
    if (disk) {
      const uint32_t k_disk = top_k + overfetch;
      std::vector<uint64_t> labels(k_disk);
      std::vector<float> dists(k_disk);
      DiskANNSearchParams sp = params.disk;
      sp.search_list_size = std::max(sp.search_list_size, k_disk);
      // Over-fetching widens the result list only; keep the exact-rerank pool
      // the caller's top_k implies so accuracy does not drift with deletes.
      const uint32_t base_rerank = sp.rerank_count == 0 ? top_k * 3 : sp.rerank_count;
      sp.rerank_count = std::max(base_rerank, k_disk);
      const uint32_t got = disk->search(query, k_disk, labels.data(), dists.data(), sp);
      for (uint32_t i = 0; i < got; ++i) {
        if (labels[i] != kNoLabel) {
          cand.push_back({dists[i], labels[i], kDiskGeneration, 0});
        }
      }
    }

    std::sort(cand.begin(), cand.end(), [](const Candidate &a, const Candidate &b) {
      return a.distance < b.distance;
    });
    uint32_t count = 0;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      std::unordered_set<uint64_t> emitted;
      emitted.reserve(static_cast<size_t>(top_k) * 2);
      for (const Candidate &c : cand) {
        if (count >= top_k) {
          break;
        }
        if (!accept_locked(c) || !emitted.insert(c.label).second) {
          continue;
        }
        out_labels[count] = c.label;
        out_distances[count] = c.distance;
        ++count;
      }
    }
    for (uint32_t i = count; i < top_k; ++i) {
      out_labels[i] = kNoLabel;
      out_distances[i] = std::numeric_limits<float>::max();
    }
    return count;
  }

  /// Run @p n searches over @p num_threads workers; outputs are row-major n x top_k.
  void batch_search(const float *queries,
                    uint64_t n,
                    uint32_t top_k,
                    uint64_t *out_labels,
                    float *out_distances,
                    uint32_t num_threads = 1,
                    const RealtimeSearchParams &params = {}) const {
    if (n == 0) {
      return;
    }
    std::atomic<uint64_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto worker = [&]() {
      try {
        for (uint64_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
          search(queries + i * dim_,
                 top_k,
                 out_labels + i * top_k,
                 out_distances + i * top_k,
                 params);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) {
          error = std::current_exception();
        }
        next.store(n);
      }
    };
    run_workers(num_threads, n, worker);
    if (error) {
      std::rethrow_exception(error);
    }
  }

  [[nodiscard]] RealtimeStats stats() const {
    RealtimeStats s;
    std::shared_lock<std::shared_mutex> lock(mu_);
    s.live_count = live_count_;
    s.disk_live_count = disk_ ? disk_->size() : 0;
    s.active_memtable_size = active_ ? active_->graph.size() : 0;
    s.frozen_memtables = frozen_.size();
    s.memtable_labels = mem_labels_.size();
    s.hidden_disk_labels = disk_hidden_.size();
    s.merges_completed = merges_completed_;
    s.merged_vectors = merged_vectors_;
    s.last_merge_seconds = last_merge_seconds_;
    s.last_merge_remove_seconds = last_merge_phase_[0];
    s.last_merge_insert_seconds = last_merge_phase_[1];
    s.last_merge_flush_seconds = last_merge_phase_[2];
    s.wal_generation = generation_;
    s.wal_bytes = wal_ ? wal_->bytes_written() : 0;
    s.last_merge_error = last_merge_error_;
    return s;
  }

 private:
  static constexpr uint64_t kDiskGeneration = std::numeric_limits<uint64_t>::max();
  static constexpr uint32_t kManifestVersion = 1;

  struct Manifest {
    uint32_t dim = 0;
    uint64_t merged_generation = 0;
    bool has_disk = false;
    DiskANNBuildParams build{};
  };

  struct MemTable {
    MemTable(uint64_t gen, uint32_t dim, uint32_t capacity, const realtime::MemHNSWParams &p)
        : generation(gen), graph(dim, capacity, p), created(std::chrono::steady_clock::now()) {}
    uint64_t generation;
    realtime::MemHNSW graph;
    std::atomic<uint32_t> inflight{0};  ///< writers that reserved a slot but are still linking
    bool frozen = false;                ///< guarded by mu_
    std::chrono::steady_clock::time_point created;
  };

  struct MemLoc {
    uint64_t generation;
    uint32_t slot;
    MemTable *table;
  };

  enum class Where : uint8_t { kNone, kMem, kDisk };
  struct Location {
    Where kind = Where::kNone;
    MemLoc mem{};
  };

  struct Candidate {
    float distance;
    uint64_t label;
    uint64_t generation;  ///< kDiskGeneration for disk results
    uint32_t slot;
  };

  /// Two-counter epoch: synchronize_readers() returns once every search that
  /// started before the call has finished.
  class ReaderGuard {
   public:
    explicit ReaderGuard(const RealtimeDiskANNIndex &idx) : idx_(idx) {
      for (;;) {
        epoch_ = idx_.epoch_.load();
        idx_.readers_[epoch_ & 1].fetch_add(1);
        if (idx_.epoch_.load() == epoch_) {
          return;
        }
        idx_.readers_[epoch_ & 1].fetch_sub(1);
      }
    }
    ~ReaderGuard() { idx_.readers_[epoch_ & 1].fetch_sub(1); }
    ReaderGuard(const ReaderGuard &) = delete;
    auto operator=(const ReaderGuard &) -> ReaderGuard & = delete;

   private:
    const RealtimeDiskANNIndex &idx_;
    uint64_t epoch_ = 0;
  };

  void synchronize_readers() {
    const uint64_t old = epoch_.fetch_add(1);
    while (readers_[old & 1].load() != 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  // ------------------------------------------------------------ helpers
  void ensure_open() const {
    if (!open_) {
      throw std::runtime_error("RealtimeDiskANNIndex: index is not open");
    }
  }

  void check_vector(const float *vector) const {
    ensure_open();
    if (vector == nullptr) {
      throw std::invalid_argument("RealtimeDiskANNIndex: null vector");
    }
  }

  void durable_point(uint64_t lsn) {
    if (params_.wal_sync == realtime::WalSyncMode::kAlways && lsn > 0) {
      wal_->sync_upto(lsn);
    }
  }

  template <typename Fn>
  static void run_workers(uint32_t num_threads, uint64_t n, Fn &fn) {
    const uint32_t workers =
        static_cast<uint32_t>(std::min<uint64_t>(std::max<uint32_t>(1, num_threads), n));
    if (workers <= 1) {
      fn();
      return;
    }
    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    for (uint32_t t = 1; t < workers; ++t) {
      threads.emplace_back([&fn] {
        fn();
      });
    }
    fn();
    for (auto &th : threads) {
      th.join();
    }
  }

  std::shared_ptr<MemTable> new_memtable_locked() {
    ++generation_;
    auto table =
        std::make_shared<MemTable>(generation_, dim_, params_.memtable_capacity, params_.memtable);
    wal_->open_generation(generation_);
    return table;
  }

  void freeze_active_locked() {
    active_->frozen = true;
    frozen_.push_back(active_);
    active_ = new_memtable_locked();
  }

  Location locate_locked(uint64_t label) const {
    Location loc;
    const auto it = mem_labels_.find(label);
    if (it != mem_labels_.end()) {
      loc.kind = Where::kMem;
      loc.mem = it->second;
      return loc;
    }
    if (disk_ && disk_hidden_.find(label) == disk_hidden_.end() && disk_->contains_label(label)) {
      loc.kind = Where::kDisk;
    }
    return loc;
  }

  void hide_on_disk_locked(uint64_t label) { disk_hidden_[label] = ++hide_seq_; }

  bool accept_locked(const Candidate &c) const {
    const auto it = mem_labels_.find(c.label);
    if (c.generation == kDiskGeneration) {
      return it == mem_labels_.end() && disk_hidden_.find(c.label) == disk_hidden_.end();
    }
    return it != mem_labels_.end() && it->second.generation == c.generation &&
           it->second.slot == c.slot;
  }

  /// Shared insert/upsert path; returns the record's LSN.
  uint64_t write_insert(const float *vector, uint64_t label, bool upsert) {
    std::shared_ptr<MemTable> table;
    uint32_t slot = realtime::MemHNSW::kInvalidSlot;
    uint64_t lsn = 0;
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      Location loc;
      for (;;) {
        ensure_open();
        loc = locate_locked(label);
        if (loc.kind != Where::kNone && !upsert) {
          throw std::invalid_argument("RealtimeDiskANNIndex::insert: label " +
                                      std::to_string(label) + " already exists");
        }
        if (!active_->graph.full()) {
          break;
        }
        if (replaying_ || frozen_.size() < params_.max_frozen_memtables) {
          freeze_active_locked();
          cv_.notify_all();
          continue;
        }
        if (!params_.background_merge) {
          throw std::runtime_error(
              "RealtimeDiskANNIndex::insert: memtables full; call merge() "
              "(background_merge is off)");
        }
        cv_.wait(lock);  // backpressure: wait for the merger to free a memtable
        if (stop_) {
          throw std::runtime_error("RealtimeDiskANNIndex::insert: index is closing");
        }
      }
      lsn = ++lsn_;
      wal_->append(realtime::WalOp::kInsert, lsn, label, vector);
      slot = active_->graph.reserve();
      if (loc.kind == Where::kMem) {
        loc.mem.table->graph.mark_deleted(loc.mem.slot);
        if (loc.mem.table->frozen) {
          hide_on_disk_locked(label);
        }
      } else if (loc.kind == Where::kDisk) {
        hide_on_disk_locked(label);
      } else {
        ++live_count_;
      }
      table = active_;
      mem_labels_[label] = MemLoc{table->generation, slot, table.get()};
      table->inflight.fetch_add(1);
    }
    try {
      table->graph.insert(slot, vector, label);
    } catch (...) {
      table->inflight.fetch_sub(1);
      throw;
    }
    table->inflight.fetch_sub(1);
    return lsn;
  }

  /// Shared delete path; @p must_exist false makes a missing label a no-op.
  uint64_t write_remove(uint64_t label, bool must_exist) {
    std::unique_lock<std::shared_mutex> lock(mu_);
    ensure_open();
    const Location loc = locate_locked(label);
    if (loc.kind == Where::kNone) {
      if (must_exist) {
        throw std::out_of_range("RealtimeDiskANNIndex::remove: label " + std::to_string(label) +
                                " not found");
      }
      return 0;
    }
    const uint64_t lsn = ++lsn_;
    wal_->append(realtime::WalOp::kDelete, lsn, label, nullptr);
    if (loc.kind == Where::kMem) {
      loc.mem.table->graph.mark_deleted(loc.mem.slot);
      mem_labels_.erase(label);
      if (loc.mem.table->frozen) {
        hide_on_disk_locked(label);  // its merge may already have copied it to disk
      }
    } else {
      hide_on_disk_locked(label);
    }
    --live_count_;
    return lsn;
  }

  // -------------------------------------------------------------- merging
  void merge_loop() {
    for (;;) {
      {
        std::unique_lock<std::shared_mutex> lock(mu_);
        const auto interval = std::chrono::milliseconds(
            params_.merge_interval_ms == 0 ? 200 : params_.merge_interval_ms);
        cv_.wait_for(lock, interval, [&] {
          return stop_ || !frozen_.empty();
        });
        if (stop_) {
          return;
        }
        if (frozen_.empty() && params_.merge_interval_ms > 0 && active_->graph.size() > 0 &&
            std::chrono::steady_clock::now() - active_->created >=
                std::chrono::milliseconds(params_.merge_interval_ms)) {
          freeze_active_locked();
        }
        if (frozen_.empty()) {
          continue;
        }
      }
      std::lock_guard<std::mutex> merge_lock(merge_mutex_);
      try {
        merge_one();
        std::unique_lock<std::shared_mutex> lock(mu_);
        last_merge_error_.clear();
      } catch (const std::exception &e) {
        {
          std::unique_lock<std::shared_mutex> lock(mu_);
          last_merge_error_ = e.what();
        }
        cv_.notify_all();
        // Back off; the frozen memtable stays queued and is retried.
        std::unique_lock<std::shared_mutex> lock(mu_);
        cv_.wait_for(lock, std::chrono::seconds(1), [&] {
          return stop_;
        });
      }
    }
  }

  /// Merge the oldest frozen memtable; false when none is queued.
  bool merge_one() {
    std::shared_ptr<MemTable> table;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      if (frozen_.empty()) {
        return false;
      }
      table = frozen_.front();
    }
    while (table->inflight.load() != 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    const auto t0 = std::chrono::steady_clock::now();

    // Snapshot: live entries owned by this memtable, and every hidden label.
    std::vector<uint64_t> labels;
    std::vector<uint32_t> slots;
    std::vector<std::pair<uint64_t, uint64_t>> hidden;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      const uint32_t n = table->graph.size();
      for (uint32_t s = 0; s < n; ++s) {
        const uint64_t label = table->graph.label(s);
        const auto it = mem_labels_.find(label);
        if (it != mem_labels_.end() && it->second.generation == table->generation &&
            it->second.slot == s) {
          labels.push_back(label);
          slots.push_back(s);
        }
      }
      hidden.assign(disk_hidden_.begin(), disk_hidden_.end());
    }
    std::vector<float> vectors(labels.size() * dim_);
    for (size_t i = 0; i < labels.size(); ++i) {
      std::memcpy(vectors.data() + i * dim_, table->graph.vector(slots[i]), sizeof(float) * dim_);
    }

    std::shared_ptr<DiskANNIndex> disk;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      disk = disk_;
    }
    std::array<double, 3> phase{};
    auto since = [](std::chrono::steady_clock::time_point &mark) {
      const auto now = std::chrono::steady_clock::now();
      const double s = std::chrono::duration<double>(now - mark).count();
      mark = now;
      return s;
    };
    auto mark = std::chrono::steady_clock::now();
    bool force_checkpoint = false;
    if (!disk) {
      if (!labels.empty()) {
        build_initial_disk(vectors, labels);
        force_checkpoint = true;  // the manifest must point at the new disk dir
      }
      phase[1] = since(mark);
    } else {
      std::vector<uint64_t> removals;
      removals.reserve(hidden.size());
      for (const auto &[label, seq] : hidden) {
        if (disk->contains_label(label)) {
          removals.push_back(label);
        }
      }
      // Defensive: a label being inserted must not already be on disk.
      for (const uint64_t label : labels) {
        if (disk->contains_label(label) &&
            std::find(removals.begin(), removals.end(), label) == removals.end()) {
          removals.push_back(label);
        }
      }
      if (!removals.empty()) {
        disk->batch_remove_by_labels(removals.data(), static_cast<uint32_t>(removals.size()));
      }
      phase[0] = since(mark);
      if (!labels.empty()) {
        disk->batch_insert(vectors.data(),
                           labels.data(),
                           static_cast<uint32_t>(labels.size()),
                           params_.merge_batch_size);
      }
      phase[1] = since(mark);
      disk_dirty_ = disk_dirty_ || !removals.empty() || !labels.empty();
    }
    // The disk checkpoint is the expensive part of a merge (it rewrites the
    // index metadata, PQ codes and node cache), so it runs every
    // checkpoint_every_merges merges; the WAL keeps the generations in between.
    uncheckpointed_.push_back(table->generation);
    if (force_checkpoint || uncheckpointed_.size() >= params_.checkpoint_every_merges) {
      checkpoint_locked();
    }
    phase[2] = since(mark);

    // Every search that could have read the pre-merge disk state finishes
    // before the bookkeeping that filters it is relaxed.
    synchronize_readers();
    {
      std::unique_lock<std::shared_mutex> lock(mu_);
      for (size_t i = 0; i < labels.size(); ++i) {
        const auto it = mem_labels_.find(labels[i]);
        if (it != mem_labels_.end() && it->second.generation == table->generation &&
            it->second.slot == slots[i]) {
          mem_labels_.erase(it);
        }
      }
      for (const auto &[label, seq] : hidden) {
        const auto it = disk_hidden_.find(label);
        if (it != disk_hidden_.end() && it->second == seq) {
          disk_hidden_.erase(it);
        }
      }
      frozen_.pop_front();
      ++merges_completed_;
      merged_vectors_ += labels.size();
      last_merge_seconds_ =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      last_merge_phase_ = phase;
    }
    cv_.notify_all();
    return true;
  }

  /// Persist the disk index and advance the manifest past every merged
  /// generation, then drop their WAL files. Caller holds merge_mutex_ (or is
  /// the only thread left, in close()).
  void checkpoint_locked() {
    if (uncheckpointed_.empty()) {
      return;
    }
    std::shared_ptr<DiskANNIndex> disk;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      disk = disk_;
    }
    if (disk && disk_dirty_) {
      disk->flush();
      disk_dirty_ = false;
    }
    Manifest m = manifest_;
    m.merged_generation = uncheckpointed_.back();
    m.has_disk = disk != nullptr;
    write_manifest(dir_, m);
    manifest_ = m;
    wal_->sync();  // also closes switched-out files before they are unlinked
    std::error_code ec;
    for (const uint64_t gen : uncheckpointed_) {
      std::filesystem::remove(realtime::WalWriter::file_path(dir_ / "wal", gen), ec);
    }
    uncheckpointed_.clear();
  }

  void build_initial_disk(const std::vector<float> &vectors, const std::vector<uint64_t> &labels) {
    const std::filesystem::path tmp = dir_ / "disk.tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    DiskANNIndex::build(tmp.string(),
                        vectors.data(),
                        labels.data(),
                        labels.size(),
                        dim_,
                        manifest_.build);
    std::filesystem::rename(tmp, dir_ / "disk");
    platform::sync_directory(dir_);
    auto disk = std::make_shared<DiskANNIndex>();
    disk->load((dir_ / "disk").string(), params_.load);
    std::unique_lock<std::shared_mutex> lock(mu_);
    disk_ = std::move(disk);
  }

  void abort_open() {
    if (wal_) {
      wal_->close();
      wal_.reset();
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    disk_.reset();
    active_.reset();
    frozen_.clear();
    mem_labels_.clear();
    disk_hidden_.clear();
    open_ = false;
  }

  // ------------------------------------------------------------- manifest
  static void prepare_new_dir(const std::filesystem::path &dir) {
    if (std::filesystem::exists(dir)) {
      throw std::runtime_error("RealtimeDiskANNIndex: directory already exists: " + dir.string());
    }
    std::filesystem::create_directories(dir / "wal");
  }

  static void write_manifest(const std::filesystem::path &dir, const Manifest &m) {
    std::ostringstream out;
    out.precision(17);
    out << "alaya_realtime_diskann " << kManifestVersion << "\n"
        << "dim " << m.dim << "\n"
        << "merged_generation " << m.merged_generation << "\n"
        << "has_disk " << (m.has_disk ? 1 : 0) << "\n"
        << "build.R " << m.build.R << "\n"
        << "build.L " << m.build.L << "\n"
        << "build.alpha " << m.build.alpha << "\n"
        << "build.record_capacity " << m.build.record_capacity << "\n"
        << "build.pq_n_chunks " << m.build.pq_n_chunks << "\n"
        << "build.cache_ratio " << m.build.cache_ratio << "\n"
        << "build.num_threads " << m.build.num_threads << "\n"
        << "build.pq_train_iters " << m.build.pq_train_iters << "\n"
        << "build.seed " << m.build.seed << "\n";
    const std::string text = out.str();
    const std::filesystem::path tmp = dir / "realtime.manifest.tmp";
    platform::write_all_fsync(tmp, text.data(), text.size());
    platform::atomic_replace(tmp, dir / "realtime.manifest");
    platform::sync_directory(dir);
  }

  static Manifest read_manifest(const std::filesystem::path &dir) {
    std::ifstream in(dir / "realtime.manifest");
    if (!in) {
      throw std::runtime_error("RealtimeDiskANNIndex: missing manifest in " + dir.string());
    }
    std::string magic;
    uint32_t version = 0;
    in >> magic >> version;
    if (magic != "alaya_realtime_diskann" || version != kManifestVersion) {
      throw std::runtime_error("RealtimeDiskANNIndex: unsupported manifest in " + dir.string());
    }
    std::unordered_map<std::string, std::string> kv;
    std::string key;
    std::string value;
    while (in >> key >> value) {
      kv[key] = value;
    }
    auto get = [&](const char *k) -> const std::string & {
      const auto it = kv.find(k);
      if (it == kv.end()) {
        throw std::runtime_error(std::string("RealtimeDiskANNIndex: manifest lacks ") + k);
      }
      return it->second;
    };
    Manifest m;
    m.dim = static_cast<uint32_t>(std::stoul(get("dim")));
    m.merged_generation = std::stoull(get("merged_generation"));
    m.has_disk = get("has_disk") == "1";
    m.build.R = static_cast<uint32_t>(std::stoul(get("build.R")));
    m.build.L = static_cast<uint32_t>(std::stoul(get("build.L")));
    m.build.alpha = std::stof(get("build.alpha"));
    m.build.record_capacity = static_cast<uint32_t>(std::stoul(get("build.record_capacity")));
    m.build.pq_n_chunks = static_cast<uint32_t>(std::stoul(get("build.pq_n_chunks")));
    m.build.cache_ratio = std::stod(get("build.cache_ratio"));
    m.build.num_threads = static_cast<uint32_t>(std::stoul(get("build.num_threads")));
    m.build.pq_train_iters = static_cast<uint32_t>(std::stoul(get("build.pq_train_iters")));
    m.build.seed = std::stoull(get("build.seed"));
    if (m.dim == 0) {
      throw std::runtime_error("RealtimeDiskANNIndex: manifest dim is 0");
    }
    return m;
  }

  // ---------------------------------------------------------------- state
  std::filesystem::path dir_;
  RealtimeParams params_{};
  Manifest manifest_{};  ///< guarded by merge_mutex_ after open()
  uint32_t dim_ = 0;
  std::atomic<bool> open_{false};
  bool replaying_ = false;

  mutable std::shared_mutex mu_;
  std::condition_variable_any cv_;
  bool stop_ = false;
  std::shared_ptr<DiskANNIndex> disk_;
  std::shared_ptr<MemTable> active_;
  std::deque<std::shared_ptr<MemTable>> frozen_;
  std::unordered_map<uint64_t, MemLoc> mem_labels_;
  std::unordered_map<uint64_t, uint64_t> disk_hidden_;  ///< label -> hide sequence number
  uint64_t hide_seq_ = 0;
  uint64_t generation_ = 0;
  uint64_t lsn_ = 0;
  uint64_t live_count_ = 0;
  uint64_t merges_completed_ = 0;
  uint64_t merged_vectors_ = 0;
  double last_merge_seconds_ = 0.0;
  std::array<double, 3> last_merge_phase_{};
  std::string last_merge_error_;

  std::unique_ptr<realtime::WalWriter> wal_;
  std::thread merger_;
  std::mutex merge_mutex_;                ///< guards the merger-owned state below
  std::vector<uint64_t> uncheckpointed_;  ///< merged generations not yet in the manifest
  bool disk_dirty_ = false;               ///< disk index changed since the last flush

  mutable std::atomic<uint64_t> epoch_{0};
  mutable std::array<std::atomic<int64_t>, 2> readers_{};
};

}  // namespace alaya::diskann
