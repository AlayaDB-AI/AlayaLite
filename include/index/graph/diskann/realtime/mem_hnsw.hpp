// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

/**
 * @file mem_hnsw.hpp
 * @brief Fixed-capacity concurrent in-memory HNSW used as the realtime memtable.
 *
 * The realtime DiskANN layer absorbs writes into a memtable that must accept
 * concurrent inserts while serving concurrent searches, with sub-millisecond
 * insert latency. This is a compact HNSW (Malkov & Yashunin) over float L2:
 *
 *  - capacity is fixed at construction, so vectors and level-0 links live in
 *    flat preallocated arrays and slot ids never move;
 *  - writers reserve a slot with an atomic counter, then link it into the graph
 *    without any global lock (only a level-promotion lock, as in hnswlib);
 *  - writers serialize on a per-node spin lock; readers copy neighbor lists
 *    lock-free through atomic word loads, so search never writes shared
 *    memory and there are no data races between search and insert;
 *  - deletes are tombstones: deleted nodes stay traversable but never appear
 *    in results.
 *
 * Distances are squared L2, matching DiskANNIndex.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "simd/distance_l2.hpp"
#include "utils/prefetch.hpp"

namespace alaya::diskann::realtime {

/// Build/search configuration of a memtable graph.
struct MemHNSWParams {
  uint32_t M = 16;                 ///< max neighbors per node on upper levels (2*M on level 0)
  uint32_t ef_construction = 128;  ///< candidate list size during insertion
  uint64_t seed = 42;              ///< level-generator seed
};

/// One memtable search hit.
struct MemHit {
  float distance;
  uint32_t slot;
};

class MemHNSW {
 public:
  static constexpr uint32_t kInvalidSlot = std::numeric_limits<uint32_t>::max();

  MemHNSW(uint32_t dim, uint32_t capacity, const MemHNSWParams &params = {})
      : dim_(dim),
        capacity_(capacity),
        m_(std::max<uint32_t>(2, params.M)),
        m0_(2 * std::max<uint32_t>(2, params.M)),
        ef_construction_(std::max(params.ef_construction, std::max<uint32_t>(2, params.M))),
        level_mult_(1.0 / std::log(static_cast<double>(std::max<uint32_t>(2, params.M)))),
        seed_(params.seed),
        l2_(alaya::simd::get_l2_sqr_func()) {
    if (dim_ == 0 || capacity_ == 0) {
      throw std::invalid_argument("MemHNSW: dim and capacity must be > 0");
    }
    // Vectors and level-0 lists are left uninitialized (insert() writes them
    // before the slot becomes reachable): a new memtable is created while the
    // realtime index holds its state lock, and zeroing ~40 MB there stalled
    // searches for tens of milliseconds.
    vectors_.reset(new float[static_cast<size_t>(capacity_) * dim_]);
    l0_links_.reset(new uint32_t[static_cast<size_t>(capacity_) * (m0_ + 1)]);
    upper_links_.resize(capacity_);
    levels_ = std::make_unique<int32_t[]>(capacity_);
    labels_ = std::make_unique<uint64_t[]>(capacity_);
    state_ = std::make_unique<std::atomic<uint8_t>[]>(capacity_);
    locks_ = std::make_unique<std::atomic<uint8_t>[]>(capacity_);
    for (uint32_t i = 0; i < capacity_; ++i) {
      state_[i].store(0, std::memory_order_relaxed);
      locks_[i].store(0, std::memory_order_relaxed);
    }
  }

  MemHNSW(const MemHNSW &) = delete;
  auto operator=(const MemHNSW &) -> MemHNSW & = delete;

  [[nodiscard]] uint32_t dim() const { return dim_; }
  [[nodiscard]] uint32_t capacity() const { return capacity_; }
  /// Number of reserved slots (linked or still being linked).
  [[nodiscard]] uint32_t size() const {
    return std::min(reserved_.load(std::memory_order_acquire), capacity_);
  }
  [[nodiscard]] bool full() const { return reserved_.load(std::memory_order_acquire) >= capacity_; }

  /// Reserve a slot for a future insert(); kInvalidSlot when the graph is full.
  uint32_t reserve() {
    uint32_t cur = reserved_.load(std::memory_order_relaxed);
    while (cur < capacity_) {
      if (reserved_.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) {
        return cur;
      }
    }
    return kInvalidSlot;
  }

  /// Copy @p vec into a reserved slot and link it. Call exactly once per slot.
  void insert(uint32_t slot, const float *vec, uint64_t label) {
    if (slot >= capacity_) {
      throw std::out_of_range("MemHNSW::insert: slot out of range");
    }
    std::memcpy(vector_ptr(slot), vec, sizeof(float) * dim_);
    labels_[slot] = label;
    const int level = random_level(slot);
    levels_[slot] = level;
    store_link(links(slot, 0)[0], 0);
    if (level > 0) {
      upper_links_[slot] = std::make_unique<uint32_t[]>(static_cast<size_t>(level) * (m_ + 1));
      for (int l = 1; l <= level; ++l) {
        upper_list(slot, l)[0] = 0;
      }
    }

    ScratchLease scratch(*this);
    std::unique_lock<std::mutex> promote(promote_mutex_);
    uint64_t ep_packed = entry_.load(std::memory_order_acquire);
    if (ep_packed == kNoEntry) {
      // First linked node becomes the entry point.
      entry_.store(pack_entry(slot, level), std::memory_order_release);
      state_[slot].fetch_or(kLinked, std::memory_order_release);
      linked_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    int max_level = entry_level(ep_packed);
    if (level <= max_level) {
      promote.unlock();
    }
    uint32_t ep = entry_slot(ep_packed);
    const float *q = vector_ptr(slot);
    float ep_dist = distance(q, ep);

    // Greedy descent through levels above the new node's level.
    for (int l = max_level; l > level; --l) {
      greedy_step(q, l, ep, ep_dist, scratch.get());
    }

    // Phase 1: fill the new node's own lists on every level while it is still
    // unreachable. If reverse edges went in level by level, a concurrent insert
    // could enter the node through an upper level, add edges to its not-yet-
    // built lower lists, and lose them when this insert wrote those lists.
    const int top = std::min(level, max_level);
    std::vector<std::vector<std::pair<float, uint32_t>>> selected(static_cast<size_t>(top) + 1);
    for (int l = top; l >= 0; --l) {
      auto cand = search_layer(q, ep, ep_dist, ef_construction_, l, slot, false, scratch.get());
      selected[l] = select_neighbors(cand, m_);
      {
        SpinGuard guard(locks_[slot]);
        uint32_t *list = links(slot, l);
        for (size_t i = 0; i < selected[l].size(); ++i) {
          store_link(list[1 + i], selected[l][i].second);
        }
        store_link(list[0], static_cast<uint32_t>(selected[l].size()));
      }
      if (!cand.empty()) {
        ep = cand.front().second;
        ep_dist = cand.front().first;
      }
    }
    // Phase 2: publish the node through reverse edges, top level first.
    for (int l = top; l >= 0; --l) {
      const uint32_t max_links = l == 0 ? m0_ : m_;
      for (const auto &[d, nbr] : selected[l]) {
        add_reverse_edge(nbr, slot, d, l, max_links);
      }
    }

    state_[slot].fetch_or(kLinked, std::memory_order_release);
    linked_.fetch_add(1, std::memory_order_relaxed);
    if (level > max_level) {
      entry_.store(pack_entry(slot, level), std::memory_order_release);
    }
  }

  /// Tombstone @p slot; returns false if it was already deleted.
  bool mark_deleted(uint32_t slot) {
    if (slot >= capacity_) {
      return false;
    }
    const uint8_t prev = state_[slot].fetch_or(kDeleted, std::memory_order_acq_rel);
    return (prev & kDeleted) == 0;
  }

  [[nodiscard]] bool is_deleted(uint32_t slot) const {
    return (state_[slot].load(std::memory_order_acquire) & kDeleted) != 0;
  }
  [[nodiscard]] bool is_linked(uint32_t slot) const {
    return (state_[slot].load(std::memory_order_acquire) & kLinked) != 0;
  }
  [[nodiscard]] const float *vector(uint32_t slot) const { return vector_ptr(slot); }
  [[nodiscard]] uint64_t label(uint32_t slot) const { return labels_[slot]; }

  /**
   * @brief k-NN search over linked, non-deleted nodes.
   * @param ef candidate list size (raised to at least k).
   * @return up to @p k hits sorted by ascending squared L2.
   */
  std::vector<MemHit> search(const float *query, uint32_t k, uint32_t ef) const {
    std::vector<MemHit> out;
    const uint64_t ep_packed = entry_.load(std::memory_order_acquire);
    if (ep_packed == kNoEntry || k == 0) {
      return out;
    }
    ScratchLease scratch(*this);
    uint32_t ep = entry_slot(ep_packed);
    float ep_dist = distance(query, ep);
    for (int l = entry_level(ep_packed); l > 0; --l) {
      greedy_step(query, l, ep, ep_dist, scratch.get());
    }
    auto cand =
        search_layer(query, ep, ep_dist, std::max(ef, k), 0, kInvalidSlot, true, scratch.get());
    out.reserve(std::min<size_t>(k, cand.size()));
    for (const auto &[d, id] : cand) {
      if (out.size() >= k) {
        break;
      }
      if (is_deleted(id) || !is_linked(id)) {
        continue;
      }
      out.push_back({d, id});
    }
    return out;
  }

  /// Exhaustive scan, used by tests to measure graph recall.
  std::vector<MemHit> brute_force(const float *query, uint32_t k) const {
    std::vector<MemHit> all;
    const uint32_t n = size();
    for (uint32_t i = 0; i < n; ++i) {
      if (is_linked(i) && !is_deleted(i)) {
        all.push_back({distance(query, i), i});
      }
    }
    const size_t keep = std::min<size_t>(k, all.size());
    std::partial_sort(all.begin(),
                      all.begin() + static_cast<std::ptrdiff_t>(keep),
                      all.end(),
                      [](const MemHit &a, const MemHit &b) {
                        return a.distance < b.distance;
                      });
    all.resize(keep);
    return all;
  }

  /// Approximate resident bytes (vectors + links + bookkeeping).
  [[nodiscard]] uint64_t memory_bytes() const {
    const uint64_t per_slot = static_cast<uint64_t>(dim_) * sizeof(float) +
                              static_cast<uint64_t>(m0_ + 1) * sizeof(uint32_t) + sizeof(int32_t) +
                              sizeof(uint64_t) + 2 + sizeof(void *);
    return per_slot * capacity_;
  }

 private:
  static constexpr uint8_t kLinked = 1;
  static constexpr uint8_t kDeleted = 2;
  static constexpr uint64_t kNoEntry = std::numeric_limits<uint64_t>::max();

  class SpinGuard {
   public:
    explicit SpinGuard(std::atomic<uint8_t> &lock) : lock_(lock) {
      uint32_t spins = 0;
      while (lock_.exchange(1, std::memory_order_acquire) != 0) {
        if (++spins > 64) {
          std::this_thread::yield();
          spins = 0;
        }
      }
    }
    ~SpinGuard() { lock_.store(0, std::memory_order_release); }
    SpinGuard(const SpinGuard &) = delete;
    auto operator=(const SpinGuard &) -> SpinGuard & = delete;

   private:
    std::atomic<uint8_t> &lock_;
  };

  /// Min-heap ordering on distance (closest on top).
  struct Closer {
    bool operator()(const std::pair<float, uint32_t> &a,
                    const std::pair<float, uint32_t> &b) const {
      return a.first > b.first;
    }
  };
  /// Max-heap ordering on distance (farthest on top).
  struct Farther {
    bool operator()(const std::pair<float, uint32_t> &a,
                    const std::pair<float, uint32_t> &b) const {
      return a.first < b.first;
    }
  };

  /// Per-search working memory, pooled per graph: an epoch-tagged visited
  /// array sized to capacity (hnswlib's VisitedList) plus reusable heap and
  /// neighbor buffers, so a search neither allocates nor rehashes.
  struct SearchScratch {
    std::vector<uint16_t> tags;
    uint16_t epoch = 0;
    std::vector<std::pair<float, uint32_t>> frontier;
    std::vector<std::pair<float, uint32_t>> best;
    std::vector<uint32_t> nbrs;
    std::vector<uint32_t> fresh;

    void begin_pass() {
      if (++epoch == 0) {
        std::fill(tags.begin(), tags.end(), 0);
        epoch = 1;
      }
    }
    /// Returns true the first time @p id is seen in the current pass.
    bool visit(uint32_t id) {
      if (tags[id] == epoch) {
        return false;
      }
      tags[id] = epoch;
      return true;
    }
  };

  /// Borrows a SearchScratch from the pool for one insert or search.
  class ScratchLease {
   public:
    explicit ScratchLease(const MemHNSW &graph)
        : graph_(graph), scratch_(graph.acquire_scratch()) {}
    ~ScratchLease() { graph_.release_scratch(std::move(scratch_)); }
    ScratchLease(const ScratchLease &) = delete;
    auto operator=(const ScratchLease &) -> ScratchLease & = delete;
    SearchScratch &get() { return *scratch_; }

   private:
    const MemHNSW &graph_;
    std::unique_ptr<SearchScratch> scratch_;
  };

  static uint64_t pack_entry(uint32_t slot, int level) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(level)) << 32) | slot;
  }
  static uint32_t entry_slot(uint64_t packed) { return static_cast<uint32_t>(packed); }
  static int entry_level(uint64_t packed) { return static_cast<int>(packed >> 32); }

  float *vector_ptr(uint32_t slot) const {
    return vectors_.get() + static_cast<size_t>(slot) * dim_;
  }
  float distance(const float *q, uint32_t slot) const { return l2_(q, vector_ptr(slot), dim_); }

  uint32_t *upper_list(uint32_t slot, int level) const {
    return upper_links_[slot].get() + static_cast<size_t>(level - 1) * (m_ + 1);
  }
  uint32_t *links(uint32_t slot, int level) const {
    if (level == 0) {
      return l0_links_.get() + static_cast<size_t>(slot) * (m0_ + 1);
    }
    return upper_list(slot, level);
  }

  /// Link-list words are only accessed atomically. Writers serialize on the
  /// node's spin lock and store entries before the count (release); readers
  /// take no lock. A reader racing a rewrite can see a mix of old and new
  /// entries, but every word below the count it loads holds a node that was
  /// already published, so the worst case is one stale or duplicate edge.
  static uint32_t load_link(const uint32_t &word) {
    return std::atomic_ref<uint32_t>(const_cast<uint32_t &>(word)).load(std::memory_order_acquire);
  }
  static void store_link(uint32_t &word, uint32_t value) {
    std::atomic_ref<uint32_t>(word).store(value, std::memory_order_release);
  }

  /// Snapshot @p slot's list at @p level into @p out without locking.
  void copy_links(uint32_t slot, int level, std::vector<uint32_t> &out) const {
    const uint32_t *list = links(slot, level);
    const uint32_t count = std::min(load_link(list[0]), level == 0 ? m0_ : m_);
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
      out[i] = load_link(list[1 + i]);
    }
  }

  int random_level(uint32_t slot) const {
    // splitmix64 keyed by (seed, slot): deterministic per slot, lock-free.
    uint64_t z = seed_ + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(slot) + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    const double u = (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    const int level = static_cast<int>(-std::log(u) * level_mult_);
    return std::min(level, 16);
  }

  void greedy_step(const float *q,
                   int level,
                   uint32_t &ep,
                   float &ep_dist,
                   SearchScratch &scratch) const {
    bool changed = true;
    while (changed) {
      changed = false;
      if (levels_[ep] < level) {
        return;
      }
      copy_links(ep, level, scratch.nbrs);
      for (const uint32_t n : scratch.nbrs) {
        const float d = distance(q, n);
        if (d < ep_dist) {
          ep_dist = d;
          ep = n;
          changed = true;
        }
      }
    }
  }

  /// Best-first search on one level; returns candidates sorted ascending.
  std::vector<std::pair<float, uint32_t>> search_layer(const float *q,
                                                       uint32_t ep,
                                                       float ep_dist,
                                                       uint32_t ef,
                                                       int level,
                                                       uint32_t exclude,
                                                       bool live_only,
                                                       SearchScratch &scratch) const {
    // live_only (query path): tombstoned or half-linked nodes are traversed but
    // never occupy result slots, so deletes do not shrink the result set.
    auto admissible = [&](uint32_t id) {
      return id != exclude && (!live_only || (is_linked(id) && !is_deleted(id)));
    };
    scratch.begin_pass();
    auto &frontier = scratch.frontier;  // min-heap on distance
    auto &best = scratch.best;          // max-heap on distance, at most ef entries
    frontier.clear();
    best.clear();
    scratch.visit(ep);
    frontier.emplace_back(ep_dist, ep);
    if (admissible(ep)) {
      best.emplace_back(ep_dist, ep);
    }
    while (!frontier.empty()) {
      const auto [d, cur] = frontier.front();
      if (best.size() >= ef && d > best.front().first) {
        break;
      }
      std::pop_heap(frontier.begin(), frontier.end(), Closer{});
      frontier.pop_back();
      if (levels_[cur] < level) {
        continue;
      }
      copy_links(cur, level, scratch.nbrs);
      // Mark first and prefetch every unvisited vector, then score them: the
      // loads overlap instead of each distance waiting on its own miss.
      scratch.fresh.clear();
      for (const uint32_t n : scratch.nbrs) {
        if (scratch.visit(n)) {
          scratch.fresh.push_back(n);
          prefetch_l1(vector_ptr(n));
        }
      }
      for (const uint32_t n : scratch.fresh) {
        const float nd = distance(q, n);
        if (best.size() < ef || nd < best.front().first) {
          frontier.emplace_back(nd, n);
          std::push_heap(frontier.begin(), frontier.end(), Closer{});
          if (admissible(n)) {
            best.emplace_back(nd, n);
            std::push_heap(best.begin(), best.end(), Farther{});
            if (best.size() > ef) {
              std::pop_heap(best.begin(), best.end(), Farther{});
              best.pop_back();
            }
          }
        }
      }
    }
    std::vector<std::pair<float, uint32_t>> out(best.begin(), best.end());
    std::sort(out.begin(), out.end());
    return out;
  }

  /// HNSW heuristic: keep a candidate only if it is closer to the base point
  /// than to every neighbor already kept. @p cand must be sorted ascending.
  std::vector<std::pair<float, uint32_t>> select_neighbors(
      const std::vector<std::pair<float, uint32_t>> &cand,
      uint32_t max_count) const {
    std::vector<std::pair<float, uint32_t>> kept;
    kept.reserve(max_count);
    for (const auto &c : cand) {
      if (kept.size() >= max_count) {
        break;
      }
      bool good = true;
      for (const auto &k : kept) {
        if (l2_(vector_ptr(c.second), vector_ptr(k.second), dim_) < c.first) {
          good = false;
          break;
        }
      }
      if (good) {
        kept.push_back(c);
      }
    }
    return kept;
  }

  void add_reverse_edge(uint32_t nbr, uint32_t slot, float dist, int level, uint32_t max_links) {
    SpinGuard guard(locks_[nbr]);
    uint32_t *list = links(nbr, level);
    const uint32_t count = load_link(list[0]);
    for (uint32_t i = 0; i < count; ++i) {
      if (load_link(list[1 + i]) == slot) {
        return;
      }
    }
    if (count < max_links) {
      store_link(list[1 + count], slot);
      store_link(list[0], count + 1);
      return;
    }
    // Full: re-select among existing neighbors plus the new node.
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(count + 1);
    cand.emplace_back(dist, slot);
    const float *base = vector_ptr(nbr);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t id = load_link(list[1 + i]);
      cand.emplace_back(l2_(base, vector_ptr(id), dim_), id);
    }
    std::sort(cand.begin(), cand.end());
    const auto kept = select_neighbors(cand, max_links);
    for (size_t i = 0; i < kept.size(); ++i) {
      store_link(list[1 + i], kept[i].second);
    }
    store_link(list[0], static_cast<uint32_t>(kept.size()));
  }

  std::unique_ptr<SearchScratch> acquire_scratch() const {
    {
      std::lock_guard<std::mutex> lock(scratch_mutex_);
      if (!scratch_pool_.empty()) {
        auto scratch = std::move(scratch_pool_.back());
        scratch_pool_.pop_back();
        return scratch;
      }
    }
    auto scratch = std::make_unique<SearchScratch>();
    scratch->tags.assign(capacity_, 0);
    return scratch;
  }

  void release_scratch(std::unique_ptr<SearchScratch> scratch) const noexcept {
    try {
      std::lock_guard<std::mutex> lock(scratch_mutex_);
      scratch_pool_.push_back(std::move(scratch));
    } catch (...) {
      // Dropping the buffer only costs a reallocation on the next search.
    }
  }

  uint32_t dim_;
  uint32_t capacity_;
  uint32_t m_;
  uint32_t m0_;
  uint32_t ef_construction_;
  double level_mult_;
  uint64_t seed_;
  alaya::simd::L2SqrFunc l2_;

  std::unique_ptr<float[]> vectors_;
  std::unique_ptr<uint32_t[]> l0_links_;
  std::vector<std::unique_ptr<uint32_t[]>> upper_links_;
  std::unique_ptr<int32_t[]> levels_;
  std::unique_ptr<uint64_t[]> labels_;
  std::unique_ptr<std::atomic<uint8_t>[]> state_;
  mutable std::unique_ptr<std::atomic<uint8_t>[]> locks_;

  std::atomic<uint32_t> reserved_{0};
  std::atomic<uint32_t> linked_{0};
  std::atomic<uint64_t> entry_{kNoEntry};
  std::mutex promote_mutex_;
  mutable std::mutex scratch_mutex_;
  mutable std::vector<std::unique_ptr<SearchScratch>> scratch_pool_;
};

}  // namespace alaya::diskann::realtime
