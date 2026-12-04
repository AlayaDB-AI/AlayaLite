// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <cstdint>

#include "index/graph/laser/utils/memory.hpp"
#include "utils/hashset.hpp"

namespace alaya::laser {
// LASER keeps its 64-byte aligned allocator; see BasicHashBasedBooleanSet.
using HashBasedBooleanSet = ::alaya::BasicHashBasedBooleanSet<memory::AlignedAllocator<uint32_t>>;
}  // namespace alaya::laser
