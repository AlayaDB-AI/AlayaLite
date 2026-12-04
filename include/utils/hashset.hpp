// This code is modified based on NGT from Yahoo Japan
// (https://github.com/yahoojapan/NGT) and on RaBitQ-Library from VectorDB.NTU
// (https://github.com/VectorDB-NTU/RaBitQ-Library), and consolidates the
// visited sets that LASER and the RaBitQ-based indexes used to keep separately.
//
// Copyright (C) 2015 Yahoo Japan Corporation
// Copyright 2025 VectorDB.NTU
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utils/memory.hpp"

namespace alaya {

/**
 * Hash set used to record visited vertices during graph search.
 *
 * @tparam Allocator Allocator for the open-addressing table. Callers keep the
 * allocator they used before the consolidation: the RaBitQ-based indexes use
 * AlignedAlloc, LASER uses its 64-byte aligned allocator so that each search
 * thread does not reserve a 2 MiB huge page for a table of a few KiB.
 */
template <typename Allocator = AlignedAlloc<uint32_t>>
class BasicHashBasedBooleanSet {
 private:
  using PID = uint32_t;
  using Table =
      std::vector<PID, typename std::allocator_traits<Allocator>::template rebind_alloc<PID>>;
  static constexpr PID kEmptyHashId = 0xFFFFFFFF;
  size_t table_size_ = 0;
  PID mask_ = 0;
  Table table_;
  std::unordered_set<PID> stl_hash_;

  [[nodiscard]] auto hash1(PID value) const -> PID { return value & mask_; }

 public:
  BasicHashBasedBooleanSet() = default;

  BasicHashBasedBooleanSet(const BasicHashBasedBooleanSet &other)
      : table_size_(other.table_size_),
        mask_(other.mask_),
        table_(other.table_),
        stl_hash_(other.stl_hash_) {}

  BasicHashBasedBooleanSet(BasicHashBasedBooleanSet &&other) noexcept
      : table_size_(other.table_size_),
        mask_(other.mask_),
        table_(std::move(other.table_)),
        stl_hash_(std::move(other.stl_hash_)) {}

  auto operator=(BasicHashBasedBooleanSet &&other) noexcept -> BasicHashBasedBooleanSet & {
    table_size_ = other.table_size_;
    mask_ = other.mask_;
    table_ = std::move(other.table_);
    stl_hash_ = std::move(other.stl_hash_);
    return *this;
  }

  explicit BasicHashBasedBooleanSet(size_t size) {
    size_t bit_size = 0;
    for (size_t bit = size; bit != 0; bit >>= 1) {
      ++bit_size;
    }
    initialize(0x1 << ((bit_size + 4) / 2 + 3));
  }

  void initialize(size_t table_size) {
    table_size_ = table_size;
    mask_ = static_cast<PID>(table_size_ - 1);
    if (hash1(static_cast<PID>(table_size)) != 0) {
      std::cerr << "[WARN] table size is not 2^N :  " << table_size << '\n';
    }
    table_ = Table(table_size);
    std::fill(table_.begin(), table_.end(), kEmptyHashId);
    stl_hash_.clear();
  }

  void clear() {
    std::fill(table_.begin(), table_.end(), kEmptyHashId);
    stl_hash_.clear();
  }

  [[nodiscard]] auto get(PID data_id) const -> bool {
    const PID value = table_[hash1(data_id)];
    if (value == data_id) {
      return true;
    }
    return value != kEmptyHashId && stl_hash_.find(data_id) != stl_hash_.end();
  }

  void set(PID data_id) {
    PID &value = table_[hash1(data_id)];
    if (value == data_id) {
      return;
    }
    if (value == kEmptyHashId) {
      value = data_id;
    } else {
      stl_hash_.emplace(data_id);
    }
  }
};

using HashBasedBooleanSet = BasicHashBasedBooleanSet<>;

}  // namespace alaya

namespace alaya::search {
using SparseVisitedSet = ::alaya::HashBasedBooleanSet;
}  // namespace alaya::search
