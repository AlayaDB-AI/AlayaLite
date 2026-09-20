// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <concepts>
#include <cstdint>

namespace alaya::search {

/** Compile-time contract shared by dense and sparse visited-set strategies. */
template <typename Set>
concept VisitedSet = requires(Set set, const Set const_set, uint32_t id) {
  { const_set.get(id) } -> std::same_as<bool>;
  set.set(id);
  set.clear();
};

}  // namespace alaya::search
