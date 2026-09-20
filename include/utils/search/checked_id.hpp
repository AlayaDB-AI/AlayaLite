// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace alaya::search {

/**
 * Candidate IDs reserve bit 31 as an in-buffer checked marker.
 * Callers must ensure that the marker bit is not part of a valid ID.
 */
inline constexpr uint32_t kCheckedIdMask = uint32_t{1} << 31;

template <typename IDType>
concept CheckedId = std::integral<IDType> &&
                    (std::numeric_limits<std::make_unsigned_t<IDType>>::digits >= 32);

template <CheckedId IDType>
using UnsignedId = std::make_unsigned_t<IDType>;

template <CheckedId IDType>
[[nodiscard]] constexpr auto checked_mask() noexcept -> UnsignedId<IDType> {
  return UnsignedId<IDType>{1} << 31;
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
