// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace alaya::search {

template <typename IDType>
concept CheckedId =
    std::integral<IDType> && (std::numeric_limits<std::make_unsigned_t<IDType>>::digits >= 32);

template <CheckedId IDType>
using UnsignedId = std::make_unsigned_t<IDType>;

/**
 * Candidate IDs reserve the top bit of their unsigned type as an in-buffer
 * checked marker: bit 31 for 32-bit IDs, bit 63 for 64-bit IDs. Valid IDs must
 * stay below that bit.
 */
template <CheckedId IDType>
[[nodiscard]] constexpr auto checked_mask() noexcept -> UnsignedId<IDType> {
  return UnsignedId<IDType>{1} << (std::numeric_limits<UnsignedId<IDType>>::digits - 1);
}

template <CheckedId IDType>
[[nodiscard]] constexpr auto to_checked_bits(IDType id) noexcept -> UnsignedId<IDType> {
  return static_cast<UnsignedId<IDType>>(id);
}

template <CheckedId IDType>
[[nodiscard]] constexpr auto from_checked_bits(UnsignedId<IDType> bits) noexcept -> IDType {
  return static_cast<IDType>(bits);
}

template <CheckedId IDType>
constexpr void set_checked(IDType &id) noexcept {
  id = from_checked_bits<IDType>(to_checked_bits(id) | checked_mask<IDType>());
}

template <CheckedId IDType>
[[nodiscard]] constexpr auto is_checked(IDType id) noexcept -> bool {
  return (to_checked_bits(id) & checked_mask<IDType>()) != 0;
}

template <CheckedId IDType>
constexpr void clear_checked(IDType &id) noexcept {
  id = from_checked_bits<IDType>(to_checked_bits(id) & ~checked_mask<IDType>());
}

template <CheckedId IDType>
[[nodiscard]] constexpr auto checked_id(IDType id) noexcept -> IDType {
  clear_checked(id);
  return id;
}

}  // namespace alaya::search
