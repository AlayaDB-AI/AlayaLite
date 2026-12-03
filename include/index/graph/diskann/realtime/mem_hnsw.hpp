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
 *  - every neighbor list is guarded by a per-node spin lock; readers copy a
 *    list under its lock, so there are no data races between search and insert;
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
    vectors_ = std::make_unique<float[]>(static_cast<size_t>(capacity_) * dim_);
    l0_links_ = std::make_unique<uint32_t[]>(static_cast<size_t>(capacity_) * (m0_ + 1));
    upper_links_.resize(capacity_);
    levels_ = std::make_unique<int32_t[]>(capacity_);
    labels_ = std::make_unique<uint64_t[]>(capacity_);
    state_ = std::make_unique<std::atomic<uint8_t>[]>(capacity_);
    locks_ = std::make_unique<std::atomic<uint8_t>[]>(capacity_);
    for (uint32_t i = 0; i < capacity_; ++i) {
      state_[i].store(0, std::memory_order_relaxed);
      locks_[i].store(0, std::memory_order_relaxed);
      l0_links_[static_cast<size_t>(i) * (m0_ + 1)] = 0;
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
    if (level > 0) {
      upper_links_[slot] = std::make_unique<uint32_t[]>(static_cast<size_t>(level) * (m_ + 1));
      for (int l = 1; l <= level; ++l) {
        upper_list(slot, l)[0] = 0;
      }
    }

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
      greedy_step(q, l, ep, ep_dist);
    }

    // Phase 1: fill the new node's own lists on every level while it is still
    // unreachable. If reverse edges went in level by level, a concurrent insert
    // could enter the node through an upper level, add edges to its not-yet-
    // built lower lists, and lose them when this insert wrote those lists.
    const int top = std::min(level, max_level);
    std::vector<std::vector<std::pair<float, uint32_t>>> selected(static_cast<size_t>(top) + 1);
    for (int l = top; l >= 0; --l) {
      auto cand = search_layer(q, ep, ep_dist, ef_construction_, l, slot, false);
      selected[l] = select_neighbors(cand, m_);
      {
        SpinGuard guard(locks_[slot]);
        uint32_t *list = links(slot, l);
        list[0] = static_cast<uint32_t>(selected[l].size());
        for (size_t i = 0; i < selected[l].size(); ++i) {
          list[1 + i] = selected[l][i].second;
        }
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
    uint32_t ep = entry_slot(ep_packed);
    float ep_dist = distance(query, ep);
    for (int l = entry_level(ep_packed); l > 0; --l) {
      greedy_step(query, l, ep, ep_dist);
    }
    auto cand = search_layer(query, ep, ep_dist, std::max(ef, k), 0, kInvalidSlot, true);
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

  /// Copy @p slot's list at @p level into @p out under the node lock.
  void copy_links(uint32_t slot, int level, std::vector<uint32_t> &out) const {
    SpinGuard guard(locks_[slot]);
    const uint32_t *list = links(slot, level);
    out.assign(list + 1, list + 1 + list[0]);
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

  void greedy_step(const float *q, int level, uint32_t &ep, float &ep_dist) const {
    std::vector<uint32_t> nbrs;
    bool changed = true;
    while (changed) {
      changed = false;
      if (levels_[ep] < level) {
        return;
      }
      copy_links(ep, level, nbrs);
      for (const uint32_t n : nbrs) {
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
                                                       bool live_only) const {
    // live_only (query path): tombstoned or half-linked nodes are traversed but
    // never occupy result slots, so deletes do not shrink the result set.
    auto admissible = [&](uint32_t id) {
      return id != exclude && (!live_only || (is_linked(id) && !is_deleted(id)));
    };
    std::vector<uint32_t> visited_list;
    visited_list.reserve(static_cast<size_t>(ef) * 4);
    VisitedSet visited(visited_list);
    std::priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, Closer>
        frontier;
    std::
        priority_queue<std::pair<float, uint32_t>, std::vector<std::pair<float, uint32_t>>, Farther>
            best;
    visited.insert(ep);
    frontier.emplace(ep_dist, ep);
    if (admissible(ep)) {
      best.emplace(ep_dist, ep);
    }
    std::vector<uint32_t> nbrs;
    while (!frontier.empty()) {
      const auto [d, cur] = frontier.top();
      if (!best.empty() && best.size() >= ef && d > best.top().first) {
        break;
      }
      frontier.pop();
      if (levels_[cur] < level) {
        continue;
      }
      copy_links(cur, level, nbrs);
      for (const uint32_t n : nbrs) {
        if (!visited.insert(n)) {
          continue;
        }
        const float nd = distance(q, n);
        if (best.size() < ef || nd < best.top().first) {
          frontier.emplace(nd, n);
          if (admissible(n)) {
            best.emplace(nd, n);
            if (best.size() > ef) {
              best.pop();
            }
          }
        }
      }
    }
    std::vector<std::pair<float, uint32_t>> out;
    out.reserve(best.size());
    while (!best.empty()) {
      out.push_back(best.top());
      best.pop();
    }
    std::reverse(out.begin(), out.end());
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
    const uint32_t count = list[0];
    for (uint32_t i = 0; i < count; ++i) {
      if (list[1 + i] == slot) {
        return;
      }
    }
    if (count < max_links) {
      list[1 + count] = slot;
      list[0] = count + 1;
      return;
    }
    // Full: re-select among existing neighbors plus the new node.
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(count + 1);
    cand.emplace_back(dist, slot);
    const float *base = vector_ptr(nbr);
    for (uint32_t i = 0; i < count; ++i) {
      cand.emplace_back(l2_(base, vector_ptr(list[1 + i]), dim_), list[1 + i]);
    }
    std::sort(cand.begin(), cand.end());
    const auto kept = select_neighbors(cand, max_links);
    list[0] = static_cast<uint32_t>(kept.size());
    for (size_t i = 0; i < kept.size(); ++i) {
      list[1 + i] = kept[i].second;
    }
  }

  /// Small open-addressing visited set backed by a caller-owned buffer; keeps
  /// search allocation proportional to the nodes touched, not to capacity.
  class VisitedSet {
   public:
    explicit VisitedSet(std::vector<uint32_t> &storage) : keys_(storage) {
      keys_.assign(256, kEmpty);
      mask_ = 255;
    }
    /// Returns true when @p id was not present.
    bool insert(uint32_t id) {
      if ((size_ + 1) * 2 > keys_.size()) {
        grow();
      }
      size_t pos = hash(id) & mask_;
      while (keys_[pos] != kEmpty) {
        if (keys_[pos] == id) {
          return false;
        }
        pos = (pos + 1) & mask_;
      }
      keys_[pos] = id;
      ++size_;
      return true;
    }

   private:
    static constexpr uint32_t kEmpty = std::numeric_limits<uint32_t>::max();
    static size_t hash(uint32_t id) { return static_cast<size_t>(id) * 0x9E3779B1U; }
    void grow() {
      std::vector<uint32_t> old;
      old.swap(keys_);
      keys_.assign(old.size() * 2, kEmpty);
      mask_ = keys_.size() - 1;
      for (const uint32_t id : old) {
        if (id != kEmpty) {
          size_t pos = hash(id) & mask_;
          while (keys_[pos] != kEmpty) {
            pos = (pos + 1) & mask_;
          }
          keys_[pos] = id;
        }
      }
    }
    std::vector<uint32_t> &keys_;
    size_t mask_ = 0;
    size_t size_ = 0;
  };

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
};

}  // namespace alaya::diskann::realtime
