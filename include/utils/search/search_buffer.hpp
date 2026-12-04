/*
 * Copyright 2025 VectorDB.NTU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "utils/memory.hpp"
#include "utils/search/checked_id.hpp"

namespace alaya {
/**
 * @brief sorted linear buffer, used as beam set for graph-based ANN search. In symphonyqg,
 * the search buffer may contain duplicate id with different distances
 *
 * @tparam Allocator Any allocator; it is rebound to the candidate type. LASER passes its
 * 64-byte aligned allocator, the other indexes keep AlignedAlloc.
 */
template <typename T = float, typename IDType = uint32_t, typename Allocator = AlignedAlloc<T>>
class SearchBuffer {
  using PID = IDType;

  struct ANNCand {
    PID id_;
    T distance_;

    ANNCand() = default;
    ANNCand(PID id, T distance) : id_(id), distance_(distance) {}
  };

  using CandVector =
      std::vector<ANNCand,
                  typename std::allocator_traits<Allocator>::template rebind_alloc<ANNCand>>;

 private:
  CandVector data_;
  size_t size_ = 0, cur_ = 0, capacity_ = 0;

  [[nodiscard]] auto binary_search(T dist) const {
    size_t lo = 0;
    size_t len = size_;
    size_t half;
    while (len > 1) {
      half = len >> 1;
      len -= half;
      lo += static_cast<size_t>(data_[lo + half - 1].distance_ < dist) * half;
    }
    return (lo < size_ && data_[lo].distance_ < dist) ? lo + 1 : lo;
  }

 public:
  static_assert(search::CheckedId<IDType>,
                "SearchBuffer IDs must be integral and at least 32 bits wide; the top bit is "
                "reserved as the checked marker.");
  static_assert(std::is_trivially_copyable_v<ANNCand>,
                "SearchBuffer candidates must remain trivially copyable for memmove.");

  SearchBuffer() = default;

  explicit SearchBuffer(size_t capacity) : data_(capacity + 1), capacity_(capacity) {}

  // insert a data point into buffer
  auto insert(PID data_id, T dist) -> bool {
    if (capacity_ == 0) {
      return false;
    }

    if (is_full(dist)) {
      return false;
    }

    size_t lo = binary_search(dist);
    std::memmove(&data_[lo + 1], &data_[lo], (size_ - lo) * sizeof(ANNCand));
    data_[lo] = ANNCand(data_id, dist);
    size_ += static_cast<size_t>(size_ < capacity_);
    cur_ = lo < cur_ ? lo : cur_;
    return true;
  }

  // Get the unchecked candidate with minimum distance.
  auto pop() -> PID {
    PID cur_id = data_[cur_].id_;
    search::set_checked(data_[cur_].id_);
    ++cur_;
    while (cur_ < size_ && search::is_checked(data_[cur_].id_)) {
      ++cur_;
    }
    return cur_id;
  }

  auto pop(T &distance) -> PID {
    PID cur_id = data_[cur_].id_;
    distance = data_[cur_].distance_;
    search::set_checked(data_[cur_].id_);
    ++cur_;
    while (cur_ < size_ && search::is_checked(data_[cur_].id_)) {
      ++cur_;
    }
    return cur_id;
  }

  void clear() {
    size_ = 0;
    cur_ = 0;
  }

  // Return the candidate ID for the next pop().
  [[nodiscard]] auto next_id() const { return search::checked_id(data_[cur_].id_); }

  [[nodiscard]] auto top() const { return next_id(); }

  [[nodiscard]] auto has_next() const -> bool { return cur_ < size_; }

  void resize(size_t new_size) {
    this->capacity_ = new_size;
    size_ = 0;
    cur_ = 0;
    data_ = CandVector(capacity_ + 1);
  }

  void copy_results_to(PID *knn, size_t knn_size) const {
    for (size_t i = 0; i < std::min(size_, knn_size); ++i) {
      knn[i] = search::checked_id(data_[i].id_);
    }
  }

  /** @brief Copy ordered IDs and their already-computed distances into caller-owned arrays. */
  void copy_results_to(PID *knn, T *distances, size_t knn_size) const {
    for (size_t i = 0; i < std::min(size_, knn_size); ++i) {
      knn[i] = search::checked_id(data_[i].id_);
      distances[i] = data_[i].distance_;
    }
  }

  void copy_results_to(PID *knn) const {
    for (size_t i = 0; i < size_; ++i) {
      knn[i] = search::checked_id(data_[i].id_);
    }
  }

  [[nodiscard]] auto id(size_t index) const -> PID { return search::checked_id(data_[index].id_); }

  [[nodiscard]] auto dist(size_t index) const -> T { return data_[index].distance_; }

  auto top_dist() const -> T {
    if (size_ == 0 || capacity_ == 0) {
      return std::numeric_limits<T>::max();
    }
    return is_full() ? data_[size_ - 1].distance_ : std::numeric_limits<T>::max();
  }

  [[nodiscard]] auto is_full() const -> bool { return size_ == capacity_; }

  [[nodiscard]] auto capacity() const -> size_t { return capacity_; }

  // judge if dist can be inserted into buffer
  [[nodiscard]] auto is_full(T dist) const -> bool { return dist > top_dist(); }

  auto data() -> const CandVector & { return data_; }

  auto size() const -> size_t { return size_; }
};
}  // namespace alaya
