// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#include "index/graph/graph.hpp"
#include "index/graph/laser/utils/buffer.hpp"
#include "third_party/ngt/hashset.hpp"
#include "utils/query_utils.hpp"
#include "utils/rabitq_utils/search_utils/hashset.hpp"
#include "utils/search/checked_id.hpp"
#include "utils/search/visited_set.hpp"
#include "utils/thread_pool.hpp"
#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

namespace alaya {

static_assert(search::VisitedSet<DenseVisitedSet>);
static_assert(search::VisitedSet<HashBasedBooleanSet>);

class SearchBufferTest : public ::testing::Test {
 protected:
  void SetUp() override { pool_ = new SearchBuffer<float, int>(5); }

  void TearDown() override { delete pool_; }

  SearchBuffer<float, int> *pool_;
};

TEST_F(SearchBufferTest, InsertBoundaryTest) {
  pool_->insert(1, 2.5);
  pool_->insert(2, 1.5);
  pool_->insert(3, 3.0);
  pool_->insert(4, 4.0);
  pool_->insert(5, 5.0);

  EXPECT_FALSE(pool_->insert(6, 6.0));
  EXPECT_EQ(pool_->size(), 5);
}

TEST_F(SearchBufferTest, PopTest) {
  pool_->insert(1, 2.5);
  pool_->insert(2, 1.5);
  pool_->insert(3, 3.0);
  EXPECT_EQ(pool_->top(), 2);

  EXPECT_EQ(pool_->pop(), 2);
  EXPECT_EQ(pool_->pop(), 1);
  EXPECT_EQ(pool_->pop(), 3);
}

TEST_F(SearchBufferTest, PopReportsDistanceAndKeepsIdsClean) {
  pool_->insert(1, 3.0F);
  pool_->insert(2, 1.0F);
  pool_->insert(3, 2.0F);

  float distance = 0.0F;
  EXPECT_EQ(pool_->pop(distance), 2);
  EXPECT_FLOAT_EQ(distance, 1.0F);

  int results[3] = {};
  pool_->copy_results_to(results, 3);
  EXPECT_EQ(results[0], 2);
  EXPECT_EQ(results[1], 3);
  EXPECT_EQ(results[2], 1);
  for (int result : results) {
    EXPECT_FALSE(search::is_checked(result));
  }
}

TEST_F(SearchBufferTest, ResizeResetsStateAndZeroCapacityRejectsInsert) {
  SearchBuffer<float, uint32_t> empty(0);
  EXPECT_FALSE(empty.insert(1, 1.0F));
  EXPECT_FALSE(empty.has_next());

  pool_->insert(1, 1.0F);
  EXPECT_EQ(pool_->size(), 1U);

  pool_->resize(2);
  EXPECT_EQ(pool_->capacity(), 2U);
  EXPECT_EQ(pool_->size(), 0U);
  EXPECT_FALSE(pool_->has_next());
  EXPECT_TRUE(pool_->insert(2, 2.0F));
}

// Test for multiple insertions and pops
TEST_F(SearchBufferTest, MultipleInsertAndPopTest) {
  pool_->insert(1, 2.5);
  pool_->insert(2, 1.5);
  pool_->insert(3, 3.0);
  pool_->insert(4, 0.5);
  pool_->insert(5, 4.0);

  EXPECT_EQ(pool_->size(), 5);  // Check the current size

  // Pop elements and check
  EXPECT_EQ(pool_->pop(), 4);  // ID with the smallest distance

  pool_->insert(6, 2.0);  // Insert a new element

  // Pop all elements and check the order
  EXPECT_EQ(pool_->pop(), 2);
  EXPECT_EQ(pool_->pop(), 6);
  EXPECT_EQ(pool_->pop(), 1);
  EXPECT_EQ(pool_->pop(), 3);
  EXPECT_EQ(pool_->pop(), 5);
  EXPECT_EQ(pool_->has_next(), false);  // Finally should be empty
}

TEST_F(SearchBufferTest, BoundaryConditionsTest) {
  // Fill the pool
  pool_->insert(1, 2.5);
  pool_->insert(2, 1.5);
  pool_->insert(3, 3.0);
  pool_->insert(4, 0.5);
  pool_->insert(5, 4.0);

  // Try to insert an element exceeding capacity
  EXPECT_FALSE(pool_->insert(6, 5.0));  // Should return false
  EXPECT_EQ(pool_->size(), 5);          // Size should still be 5

  // Try to insert a negative value
  EXPECT_TRUE(pool_->insert(7, -1.0));  // Should successfully insert
  EXPECT_EQ(pool_->size(), 5);          // Size should increase
}

// Performance test
TEST_F(SearchBufferTest, PerformanceTest) {
  const int kNumElements = 10000;
  for (int i = 0; i < kNumElements; ++i) {
    pool_->insert(i, static_cast<float>(kNumElements - i));  // Insert elements
  }
  EXPECT_EQ(pool_->size(), std::min(kNumElements, 5));  // Check size
}

// Concurrent test
TEST_F(SearchBufferTest, ConcurrentInsertTest) {
  const int kNumThreads = 10;
  const int kInsertsPerThread = 100;

  // Lambda function for inserting elements
  auto insert_function = [this](int thread_id) -> void {
    for (int i = 0; i < kInsertsPerThread; ++i) {
      pool_->insert(thread_id * kInsertsPerThread + i, static_cast<float>(i));
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back(insert_function, i);  // Create threads for insertion
  }

  for (auto &thread : threads) {
    thread.join();  // Wait for all threads to finish
  }

  // Check final size
  EXPECT_LE(pool_->size(), 5);  // Size should be less than or equal to capacity
}

TEST(EpochVisitedSetTest, ClearResetsLogicalState) {
  EpochVisitedSet<> visited(8);

  visited.set(2);
  visited.set(5);
  EXPECT_TRUE(visited.get(2));
  EXPECT_TRUE(visited.get(5));

  visited.clear();

  EXPECT_FALSE(visited.get(2));
  EXPECT_FALSE(visited.get(5));

  visited.set(3);
  EXPECT_TRUE(visited.get(3));
  EXPECT_FALSE(visited.get(2));
}

TEST(EpochVisitedSetTest, ResizeClearsExistingState) {
  EpochVisitedSet<> visited(4);

  visited.set(1);
  visited.resize(10);

  EXPECT_EQ(visited.size(), 10U);
  for (uint32_t i = 0; i < 10; ++i) {
    EXPECT_FALSE(visited.get(i));
  }
}

TEST(HashBasedBooleanSetTest, HandlesCollisionsAndClear) {
  HashBasedBooleanSet visited;
  visited.initialize(8);

  visited.set(1);
  visited.set(9);
  visited.set(17);

  EXPECT_TRUE(visited.get(1));
  EXPECT_TRUE(visited.get(9));
  EXPECT_TRUE(visited.get(17));
  EXPECT_FALSE(visited.get(2));

  visited.clear();

  EXPECT_FALSE(visited.get(1));
  EXPECT_FALSE(visited.get(9));
  EXPECT_FALSE(visited.get(17));
}

TEST(SearchBufferAccessTest, AccessorsReturnIdsWithoutTheCheckedMarker) {
  SearchBuffer<float, uint32_t> buffer(3);
  EXPECT_EQ(buffer.top_dist(), std::numeric_limits<float>::max());
  buffer.insert(7, 0.7F);
  buffer.insert(5, 0.5F);
  buffer.insert(9, 0.9F);

  EXPECT_TRUE(buffer.is_full());
  EXPECT_FLOAT_EQ(buffer.top_dist(), 0.9F);
  EXPECT_TRUE(buffer.is_full(1.0F));
  EXPECT_EQ(buffer.top(), 5U);
  EXPECT_EQ(buffer.pop(), 5U);
  EXPECT_EQ(buffer.next_id(), 7U);

  // The popped entry carries the checked marker internally; accessors hide it.
  EXPECT_TRUE(search::is_checked(buffer.data()[0].id_));
  EXPECT_EQ(buffer.id(0), 5U);
  EXPECT_FLOAT_EQ(buffer.dist(0), 0.5F);

  uint32_t ids[3] = {};
  buffer.copy_results_to(ids);
  EXPECT_EQ(ids[0], 5U);
  EXPECT_EQ(ids[1], 7U);
  EXPECT_EQ(ids[2], 9U);
}

TEST(SearchBufferAccessTest, LaserAliasPopsInDistanceOrder) {
  laser::buffer::SearchBuffer buffer(2);
  buffer.insert(4, 0.4F);
  buffer.insert(2, 0.2F);
  EXPECT_EQ(buffer.pop(), 2U);
  EXPECT_EQ(buffer.pop(), 4U);
  EXPECT_FALSE(buffer.has_next());
}

TEST(HashBasedBooleanSetTest, CopyAndMoveKeepContents) {
  HashBasedBooleanSet visited(1000);
  visited.set(3);
  visited.set(3);
  visited.set(3 + 1024);  // same slot as 3 in the 1,024-entry table, so it overflows
  ASSERT_TRUE(visited.get(3));
  ASSERT_TRUE(visited.get(3 + 1024));

  HashBasedBooleanSet copy(visited);
  EXPECT_TRUE(copy.get(3));
  EXPECT_TRUE(copy.get(3 + 1024));
  EXPECT_FALSE(copy.get(4));

  HashBasedBooleanSet moved(std::move(copy));
  EXPECT_TRUE(moved.get(3));
  EXPECT_TRUE(moved.get(3 + 1024));

  HashBasedBooleanSet assigned;
  assigned = std::move(moved);
  EXPECT_TRUE(assigned.get(3));
  EXPECT_TRUE(assigned.get(3 + 1024));
  EXPECT_FALSE(assigned.get(5));
}

TEST(HashBasedBooleanSetTest, NonPowerOfTwoTableStillRecordsIds) {
  HashBasedBooleanSet visited;
  visited.initialize(6);  // warns: the mask assumes a power-of-two table
  visited.set(1);
  EXPECT_TRUE(visited.get(1));
  EXPECT_FALSE(visited.get(2));
}

TEST(HashBasedBooleanSetTest, LaserAliasRecordsIds) {
  laser::HashBasedBooleanSet visited(10000);
  visited.set(42);
  EXPECT_TRUE(visited.get(42));
  EXPECT_FALSE(visited.get(43));
  visited.clear();
  EXPECT_FALSE(visited.get(42));
}

TEST(InitializeSearchTest, EntryPointsSeedBufferOnce) {
  Graph<float, uint32_t> graph(4, 2);
  graph.eps_ = {1, 3, 1};
  SearchBuffer<float, uint32_t> pool(4);
  DenseVisitedSet visited(4);

  graph.initialize_search(pool, visited, [](uint32_t id) { return static_cast<float>(id); });

  EXPECT_EQ(pool.size(), 2U);
  EXPECT_EQ(pool.id(0), 1U);
  EXPECT_EQ(pool.id(1), 3U);
  EXPECT_TRUE(visited.get(1));
  EXPECT_TRUE(visited.get(3));
  EXPECT_FALSE(visited.get(0));
}

TEST(InitializeSearchTest, OverlayGraphDescendsToClosestNode) {
  Graph<float, uint32_t> graph(4, 2);
  graph.overlay_graph_ = std::make_unique<Graph<float, uint32_t>::OverlayGraphType>(4, 2);
  auto &overlay = *graph.overlay_graph_;
  overlay.ep_ = 0;
  overlay.set_level(0, 1);
  overlay.lists_[0] = {2, static_cast<uint32_t>(-1)};
  overlay.lists_[2] = {static_cast<uint32_t>(-1), static_cast<uint32_t>(-1)};
  SearchBuffer<float, uint32_t> pool(4);
  DenseVisitedSet visited(4);

  // Distance to node 3: the upper level moves from the entry 0 to node 2.
  auto dist = [](uint32_t id) { return static_cast<float>(id > 3 ? id - 3 : 3 - id); };
  graph.initialize_search(pool, visited, dist);

  ASSERT_EQ(pool.size(), 1U);
  EXPECT_EQ(pool.id(0), 2U);
  EXPECT_FLOAT_EQ(pool.dist(0), 1.0F);
  EXPECT_TRUE(visited.get(2));
  EXPECT_FALSE(visited.get(0));

  // A second call finds the node already visited and adds nothing.
  graph.initialize_search(pool, visited, dist);
  EXPECT_EQ(pool.size(), 1U);
}

TEST(CheckedIdTest, Supports32BitAnd64BitIds) {
  uint32_t id32 = 42;
  search::set_checked(id32);
  EXPECT_TRUE(search::is_checked(id32));
  EXPECT_EQ(search::checked_id(id32), 42U);

  uint64_t id64 = (uint64_t{1} << 40) | 42U;
  search::set_checked(id64);
  EXPECT_TRUE(search::is_checked(id64));
  EXPECT_EQ(search::checked_id(id64), (uint64_t{1} << 40) | 42U);

  // A 64-bit ID may use bit 31; the marker must not collide with it.
  uint64_t high_id64 = (uint64_t{1} << 31) | 42U;
  EXPECT_FALSE(search::is_checked(high_id64));
  search::set_checked(high_id64);
  EXPECT_TRUE(search::is_checked(high_id64));
  EXPECT_EQ(search::checked_id(high_id64), (uint64_t{1} << 31) | 42U);

  int32_t signed_id = 42;
  search::set_checked(signed_id);
  EXPECT_TRUE(search::is_checked(signed_id));
  EXPECT_EQ(search::checked_id(signed_id), 42);
}

}  // namespace alaya
