// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

/**
 * @file buffer.hpp
 * @brief Sorted buffer implementations for graph-based k-NN search.
 *
 * Provides two buffer types:
 * - SearchBuffer: Beam search frontier (tracks visited/unvisited candidates)
 * - ResultBuffer: Final k-NN results storage
 *
 * Both use binary search insertion to maintain sorted order by distance.
 */

#pragma once

#include <cstddef>
#include <set>
#include <vector>

#include "index/graph/laser/common.hpp"
#include "index/graph/laser/utils/memory.hpp"
#include "utils/search/search_buffer.hpp"

namespace alaya::laser::buffer {

// LASER keeps its 64-byte aligned allocator for the beam buffer.
using SearchBuffer = ::alaya::SearchBuffer<float, PID, memory::AlignedAllocator<float>>;

/**
 * @brief Sorted buffer to store final k-NN search results.
 */
class ResultBuffer {
 public:
  explicit ResultBuffer(size_t capacity)
      : ids_(capacity + 1), distances_(capacity + 1), capacity_(capacity) {}

  void insert(PID data_id, float dist) {
    if (size_ == capacity_ && dist > distances_[size_ - 1]) {
      return;
    }
    size_t lo = binary_search(dist);
    std::memmove(&ids_[lo + 1], &ids_[lo], (size_ - lo) * sizeof(PID));
    ids_[lo] = data_id;
    std::memmove(&distances_[lo + 1], &distances_[lo], (size_ - lo) * sizeof(float));
    distances_[lo] = dist;
    size_ += static_cast<size_t>(size_ < capacity_);
  }

  [[nodiscard]] auto is_full() const -> bool { return size_ == capacity_; }

  const std::vector<PID, memory::AlignedAllocator<PID>> &ids() { return ids_; }

  void copy_results(PID *knn) const { std::copy(ids_.begin(), ids_.end() - 1, knn); }

 private:
  std::vector<PID, memory::AlignedAllocator<PID>> ids_;
  std::vector<float, memory::AlignedAllocator<float>> distances_;
  size_t size_ = 0, capacity_;

  [[nodiscard]] auto binary_search(float dist) const -> size_t {
    size_t lo = 0;
    size_t len = size_;
    size_t half;
    while (len > 1) {
      half = len >> 1;
      len -= half;
      lo += static_cast<size_t>(distances_[lo + half - 1] < dist) * half;
    }
    return (lo < size_ && distances_[lo] < dist) ? lo + 1 : lo;
  }
};
}  // namespace alaya::laser::buffer
