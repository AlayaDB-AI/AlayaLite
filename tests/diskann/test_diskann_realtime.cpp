// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#include "index/graph/diskann/realtime/realtime_index.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#include <vector>

namespace {

using alaya::diskann::DiskANNBuildParams;
using alaya::diskann::DiskANNUpdateIO;
using alaya::diskann::RealtimeDiskANNIndex;
using alaya::diskann::RealtimeParams;
using alaya::diskann::RealtimeSearchParams;
using alaya::diskann::realtime::MemHNSW;
using alaya::diskann::realtime::MemHNSWParams;
using alaya::diskann::realtime::WalEntry;
using alaya::diskann::realtime::WalOp;
using alaya::diskann::realtime::WalSyncMode;
using alaya::diskann::realtime::WalWriter;
namespace fs = std::filesystem;

constexpr uint32_t kDim = 32;

std::vector<float> random_vectors(uint64_t n, uint32_t dim, uint32_t seed) {
  std::vector<float> v(n * dim);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float &x : v) {
    x = dist(rng);
  }
  return v;
}

uint64_t process_nonce() {
  static const uint64_t nonce = std::random_device{}();
  return nonce;
}

fs::path fresh_dir(const char *tag) {
  static std::atomic<uint64_t> counter{0};
  fs::path dir = fs::temp_directory_path() /
                 (std::string("diskann_rt_") + tag + "_" + std::to_string(process_nonce()) +
                  "_" + std::to_string(counter.fetch_add(1)));
  fs::remove_all(dir);
  return dir;
}

DiskANNBuildParams small_build_params() {
  DiskANNBuildParams p;
  p.R = 16;
  p.L = 32;
  p.pq_n_chunks = 8;
  p.cache_ratio = 0.1;
  p.num_threads = 4;
  return p;
}

RealtimeParams small_realtime_params(uint32_t memtable_capacity) {
  RealtimeParams p;
  p.load.update_io = DiskANNUpdateIO::kBlocking;
  p.load.num_threads = 8;
  p.load.update_insert_threads = 4;
  p.load.update_reconnect_threads = 2;
  p.memtable_capacity = memtable_capacity;
  p.wal_sync = WalSyncMode::kNone;
  return p;
}

/// Top-1 label of searching @p vec (its own vector) — the exact-match probe.
uint64_t self_top1(const RealtimeDiskANNIndex &index, const float *vec) {
  uint64_t label = 0;
  float dist = 0;
  index.search(vec, 1, &label, &dist, RealtimeSearchParams{});
  return label;
}

class ScopedDir {
 public:
  explicit ScopedDir(fs::path p) : path_(std::move(p)) {}
  ~ScopedDir() {
    std::error_code ec;
    fs::remove_all(path_, ec);
  }
  const fs::path &path() const { return path_; }

 private:
  fs::path path_;
};

// ------------------------------------------------------------------ MemHNSW

TEST(RealtimeMemHNSW, RecallAgainstBruteForce) {
  const uint32_t n = 4000;
  auto data = random_vectors(n, kDim, 1);
  MemHNSW g(kDim, n, MemHNSWParams{});
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t slot = g.reserve();
    ASSERT_EQ(slot, i);
    g.insert(slot, data.data() + static_cast<size_t>(i) * kDim, 1000 + i);
  }
  EXPECT_EQ(g.reserve(), MemHNSW::kInvalidSlot);
  auto queries = random_vectors(100, kDim, 2);
  uint32_t hits = 0;
  for (uint32_t q = 0; q < 100; ++q) {
    const float *qv = queries.data() + static_cast<size_t>(q) * kDim;
    const auto approx = g.search(qv, 10, 64);
    const auto exact = g.brute_force(qv, 10);
    std::set<uint32_t> truth;
    for (const auto &h : exact) {
      truth.insert(h.slot);
    }
    for (const auto &h : approx) {
      hits += truth.count(h.slot);
    }
  }
  EXPECT_GE(static_cast<double>(hits) / 1000.0, 0.95);
}

TEST(RealtimeMemHNSW, DeletedNodesNeverReturned) {
  const uint32_t n = 1000;
  auto data = random_vectors(n, kDim, 3);
  MemHNSW g(kDim, n);
  for (uint32_t i = 0; i < n; ++i) {
    g.insert(g.reserve(), data.data() + static_cast<size_t>(i) * kDim, i);
  }
  for (uint32_t i = 0; i < n; i += 2) {
    EXPECT_TRUE(g.mark_deleted(i));
  }
  EXPECT_FALSE(g.mark_deleted(0));
  for (uint32_t q = 0; q < n; q += 7) {
    const auto res = g.search(data.data() + static_cast<size_t>(q) * kDim, 10, 64);
    EXPECT_EQ(res.size(), 10U);
    for (const auto &h : res) {
      EXPECT_EQ(h.slot % 2, 1U);
    }
  }
}

TEST(RealtimeMemHNSW, ConcurrentInsertAndSearch) {
  const uint32_t n = 8000;
  auto data = random_vectors(n, kDim, 4);
  MemHNSW g(kDim, n);
  std::atomic<bool> done{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      for (;;) {
        const uint32_t slot = g.reserve();
        if (slot == MemHNSW::kInvalidSlot) {
          return;
        }
        g.insert(slot, data.data() + static_cast<size_t>(slot) * kDim, slot);
      }
    });
  }
  std::atomic<uint64_t> searches{0};
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&] {
      std::mt19937 rng(7);
      while (!done.load()) {
        const uint32_t q = rng() % n;
        (void)g.search(data.data() + static_cast<size_t>(q) * kDim, 10, 32);
        searches.fetch_add(1);
      }
    });
  }
  for (int t = 0; t < 4; ++t) {
    threads[t].join();
  }
  done.store(true);
  for (size_t t = 4; t < threads.size(); ++t) {
    threads[t].join();
  }
  // Every node must stay reachable: a concurrent insert must not erase edges
  // that another insert added to a node's lists.
  uint32_t found = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const auto res = g.search(data.data() + static_cast<size_t>(i) * kDim, 1, 32);
    found += (!res.empty() && res[0].slot == i) ? 1U : 0U;
  }
  EXPECT_GE(found, n * 999 / 1000);
  EXPECT_GT(searches.load(), 0U);
}

// ---------------------------------------------------------------------- WAL

TEST(RealtimeWal, RoundTripAndTornTail) {
  ScopedDir dir(fresh_dir("wal"));
  auto data = random_vectors(20, kDim, 5);
  {
    WalWriter w(dir.path(), kDim, WalSyncMode::kAlways, 10);
    w.open_generation(7);
    for (uint64_t i = 0; i < 20; ++i) {
      w.append(WalOp::kInsert, i + 1, 100 + i, data.data() + i * kDim);
      w.sync_upto(i + 1);
    }
    w.append(WalOp::kDelete, 21, 105, nullptr);
  }
  const fs::path file = WalWriter::file_path(dir.path(), 7);
  uint64_t gen = 0;
  ASSERT_TRUE(WalWriter::parse_generation(file, gen));
  EXPECT_EQ(gen, 7U);

  std::vector<WalEntry> seen;
  std::vector<std::vector<float>> vecs;
  const uint64_t valid = WalWriter::replay(file, kDim, [&](const WalEntry &e) {
    seen.push_back(e);
    vecs.emplace_back(e.vector != nullptr ? std::vector<float>(e.vector, e.vector + kDim)
                                          : std::vector<float>{});
  });
  ASSERT_EQ(seen.size(), 21U);
  EXPECT_EQ(valid, fs::file_size(file));
  EXPECT_EQ(seen[3].label, 103U);
  EXPECT_EQ(vecs[3], std::vector<float>(data.begin() + 3 * kDim, data.begin() + 4 * kDim));
  EXPECT_EQ(seen[20].op, WalOp::kDelete);

  // Chop the last record in half: replay must keep the intact prefix only.
  fs::resize_file(file, fs::file_size(file) - 10);
  size_t count = 0;
  WalWriter::replay(file, kDim, [&](const WalEntry &) { ++count; });
  EXPECT_EQ(count, 20U);

  // Corrupt a byte inside record 5's vector: replay stops before it.
  {
    std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
    const uint64_t record = WalWriter::kRecordPrefixBytes + WalWriter::kBodyFixedBytes +
                            sizeof(float) * kDim;
    f.seekp(static_cast<std::streamoff>(WalWriter::kHeaderBytes + 5 * record + 40));
    const char junk = 0x5A;
    f.write(&junk, 1);
  }
  count = 0;
  WalWriter::replay(file, kDim, [&](const WalEntry &) { ++count; });
  EXPECT_EQ(count, 5U);
}

// --------------------------------------------------------- realtime index

class RealtimeIndexTest : public ::testing::Test {
 protected:
  static constexpr uint64_t kBase = 2000;

  void SetUp() override {
    dir_ = fresh_dir("idx");
    base_ = random_vectors(kBase, kDim, 11);
    labels_.resize(kBase);
    std::iota(labels_.begin(), labels_.end(), uint64_t{0});
    RealtimeDiskANNIndex::build(dir_, base_.data(), labels_.data(), kBase, kDim,
                                small_build_params());
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(dir_, ec);
    for (const auto &d : extra_dirs_) {
      fs::remove_all(d, ec);
    }
  }

  fs::path dir_;
  std::vector<fs::path> extra_dirs_;
  std::vector<float> base_;
  std::vector<uint64_t> labels_;
};

TEST_F(RealtimeIndexTest, InsertsAreImmediatelySearchable) {
  RealtimeDiskANNIndex index;
  index.open(dir_, small_realtime_params(256));
  EXPECT_EQ(index.size(), kBase);
  auto fresh = random_vectors(1000, kDim, 12);
  uint32_t found = 0;
  for (uint64_t i = 0; i < 1000; ++i) {
    const float *v = fresh.data() + i * kDim;
    index.insert(v, 10000 + i);
    EXPECT_TRUE(index.contains(10000 + i));
    found += self_top1(index, v) == 10000 + i ? 1U : 0U;
  }
  EXPECT_GE(found, 990U);
  EXPECT_EQ(index.size(), kBase + 1000);
  EXPECT_THROW(index.insert(fresh.data(), 10000), std::invalid_argument);
  EXPECT_THROW(index.insert(base_.data(), 0), std::invalid_argument);
}

TEST_F(RealtimeIndexTest, DeletesAndUpsertsAreFiltered) {
  RealtimeDiskANNIndex index;
  index.open(dir_, small_realtime_params(256));
  auto fresh = random_vectors(10, kDim, 13);
  index.insert(fresh.data(), 50000);

  // Delete a disk label and a memtable label.
  index.remove(5);
  index.remove(50000);
  EXPECT_FALSE(index.contains(5));
  EXPECT_FALSE(index.contains(50000));
  EXPECT_THROW(index.remove(5), std::out_of_range);
  EXPECT_THROW(index.remove(424242), std::out_of_range);
  EXPECT_NE(self_top1(index, base_.data() + 5 * kDim), 5U);
  EXPECT_NE(self_top1(index, fresh.data()), 50000U);
  EXPECT_EQ(index.size(), kBase - 1);

  // Upsert a disk label to a new vector: the new vector finds it, the old does not.
  index.upsert(fresh.data() + kDim, 7);
  EXPECT_EQ(self_top1(index, fresh.data() + kDim), 7U);
  EXPECT_NE(self_top1(index, base_.data() + 7 * kDim), 7U);
  // Upsert a memtable label twice.
  index.upsert(fresh.data() + 2 * kDim, 60000);
  index.upsert(fresh.data() + 3 * kDim, 60000);
  EXPECT_EQ(self_top1(index, fresh.data() + 3 * kDim), 60000U);
  EXPECT_NE(self_top1(index, fresh.data() + 2 * kDim), 60000U);
  EXPECT_EQ(index.size(), kBase);

  // Results never repeat a label.
  std::vector<uint64_t> out(20);
  std::vector<float> dist(20);
  index.search(fresh.data() + 3 * kDim, 20, out.data(), dist.data());
  std::set<uint64_t> unique(out.begin(), out.end());
  EXPECT_EQ(unique.size(), out.size());

  // Merging folds everything into the disk index without changing answers.
  index.merge();
  const auto stats = index.stats();
  EXPECT_EQ(stats.memtable_labels, 0U);
  EXPECT_EQ(stats.hidden_disk_labels, 0U);
  EXPECT_EQ(stats.frozen_memtables, 0U);
  EXPECT_EQ(stats.disk_live_count, index.size());
  EXPECT_EQ(self_top1(index, fresh.data() + 3 * kDim), 60000U);
  EXPECT_EQ(self_top1(index, fresh.data() + kDim), 7U);
  EXPECT_FALSE(index.contains(5));
  EXPECT_NE(self_top1(index, base_.data() + 5 * kDim), 5U);
}

TEST_F(RealtimeIndexTest, BackgroundMergesKeepEverythingVisible) {
  RealtimeDiskANNIndex index;
  index.open(dir_, small_realtime_params(200));
  auto fresh = random_vectors(3000, kDim, 14);
  std::vector<uint64_t> labels(3000);
  std::iota(labels.begin(), labels.end(), uint64_t{100000});
  std::atomic<bool> writing{true};
  std::atomic<uint64_t> searches{0};
  std::thread reader([&] {
    std::vector<uint64_t> out(10);
    std::vector<float> dist(10);
    std::mt19937 rng(9);
    while (writing.load()) {
      index.search(base_.data() + (rng() % kBase) * kDim, 10, out.data(), dist.data());
      searches.fetch_add(1);
    }
  });
  index.batch_insert(fresh.data(), labels.data(), 3000, 4);
  writing.store(false);
  reader.join();
  index.merge();
  EXPECT_GT(index.stats().merges_completed, 1U);
  EXPECT_EQ(index.size(), kBase + 3000);
  uint32_t found = 0;
  for (uint64_t i = 0; i < 3000; ++i) {
    found += self_top1(index, fresh.data() + i * kDim) == labels[i] ? 1U : 0U;
  }
  EXPECT_GE(found, 2950U);
  EXPECT_GT(searches.load(), 0U);
}

TEST_F(RealtimeIndexTest, RecoversUnmergedWritesFromWal) {
  auto fresh = random_vectors(300, kDim, 15);
  // A vector of its own, so the self-search below cannot tie with another label.
  auto replacement = random_vectors(1, kDim, 16);
  fs::path snapshot = fresh_dir("snap");
  extra_dirs_.push_back(snapshot);
  {
    RealtimeDiskANNIndex index;
    RealtimeParams p = small_realtime_params(1000);
    p.background_merge = false;
    index.open(dir_, p);
    for (uint64_t i = 0; i < 300; ++i) {
      index.insert(fresh.data() + i * kDim, 20000 + i);
    }
    index.remove(3);
    index.remove(20001);
    index.upsert(replacement.data(), 9);
    index.sync();
    // Copy the directory while the index is still open: this is what a crash
    // right now would leave behind.
    fs::copy(dir_, snapshot, fs::copy_options::recursive);
  }
  // Append a torn record to the snapshot's newest WAL file.
  {
    fs::path newest;
    for (const auto &e : fs::directory_iterator(snapshot / "wal")) {
      if (newest.empty() || e.path().filename() > newest.filename()) {
        newest = e.path();
      }
    }
    std::ofstream f(newest, std::ios::app | std::ios::binary);
    const char junk[13] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
    f.write(junk, sizeof(junk));
  }
  for (const fs::path &d : {dir_, snapshot}) {
    RealtimeDiskANNIndex index;
    index.open(d, small_realtime_params(1000));
    EXPECT_EQ(index.size(), kBase + 300 - 2);
    EXPECT_FALSE(index.contains(3));
    EXPECT_FALSE(index.contains(20001));
    EXPECT_TRUE(index.contains(20000));
    EXPECT_TRUE(index.contains(20299));
    EXPECT_EQ(self_top1(index, replacement.data()), 9U);
    EXPECT_EQ(self_top1(index, fresh.data() + 10 * kDim), 20010U);
    index.merge();
    EXPECT_EQ(index.size(), kBase + 300 - 2);
  }
  // After a merge the WAL is drained; a reopen sees the same state.
  RealtimeDiskANNIndex again;
  again.open(snapshot, small_realtime_params(1000));
  EXPECT_EQ(again.size(), kBase + 300 - 2);
  EXPECT_EQ(again.stats().memtable_labels, 0U);
  EXPECT_EQ(self_top1(again, fresh.data() + 10 * kDim), 20010U);
}

TEST_F(RealtimeIndexTest, RecoversMergedButUncheckpointedGenerations) {
  auto fresh = random_vectors(600, kDim, 18);
  fs::path snapshot = fresh_dir("ckpt");
  extra_dirs_.push_back(snapshot);
  {
    RealtimeDiskANNIndex index;
    RealtimeParams p = small_realtime_params(100);
    p.checkpoint_every_merges = 1000;  // merges run, checkpoints never do
    index.open(dir_, p);
    for (uint64_t i = 0; i < 600; ++i) {
      index.insert(fresh.data() + i * kDim, 70000 + i);
      if (i % 3 == 0) {
        index.remove(i);  // disk labels 0, 3, 6, ...
      }
    }
    // Let background merges drain the frozen memtables (no checkpoint).
    for (int spin = 0; spin < 2000 && index.stats().frozen_memtables > 0; ++spin) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_GE(index.stats().merges_completed, 4U);
    index.sync();
    fs::copy(dir_, snapshot, fs::copy_options::recursive);  // crash image
  }
  RealtimeDiskANNIndex recovered;
  recovered.open(snapshot, small_realtime_params(100));
  EXPECT_EQ(recovered.size(), kBase + 600 - 200);
  EXPECT_FALSE(recovered.contains(0));
  EXPECT_FALSE(recovered.contains(597));
  EXPECT_TRUE(recovered.contains(598));
  uint32_t found = 0;
  for (uint64_t i = 0; i < 600; ++i) {
    found += self_top1(recovered, fresh.data() + i * kDim) == 70000 + i ? 1U : 0U;
  }
  EXPECT_GE(found, 590U);
  EXPECT_NE(self_top1(recovered, base_.data() + 300 * kDim), 300U);
  recovered.merge();
  recovered.close();

  // merge() checkpointed everything, so the next open has nothing to replay.
  RealtimeDiskANNIndex reopened;
  reopened.open(snapshot, small_realtime_params(100));
  EXPECT_EQ(reopened.stats().memtable_labels, 0U);
  EXPECT_EQ(reopened.stats().hidden_disk_labels, 0U);
  EXPECT_EQ(reopened.size(), kBase + 600 - 200);
  EXPECT_EQ(self_top1(reopened, fresh.data() + 123 * kDim), 70123U);
}

TEST(RealtimeIndexEmpty, FirstMergeBuildsDiskIndex) {
  ScopedDir dir(fresh_dir("empty"));
  RealtimeDiskANNIndex::create(dir.path(), kDim, small_build_params());
  auto data = random_vectors(600, kDim, 16);
  {
    RealtimeDiskANNIndex index;
    index.open(dir.path(), small_realtime_params(4096));
    EXPECT_EQ(index.size(), 0U);
    uint64_t label = 0;
    float dist = 0;
    EXPECT_EQ(index.search(data.data(), 1, &label, &dist), 0U);
    for (uint64_t i = 0; i < 600; ++i) {
      index.insert(data.data() + i * kDim, i);
    }
    EXPECT_EQ(self_top1(index, data.data() + 42 * kDim), 42U);
    index.merge();
    EXPECT_EQ(index.stats().disk_live_count, 600U);
    EXPECT_EQ(self_top1(index, data.data() + 42 * kDim), 42U);
    index.remove(42);
    EXPECT_NE(self_top1(index, data.data() + 42 * kDim), 42U);
  }
  RealtimeDiskANNIndex reopened;
  reopened.open(dir.path(), small_realtime_params(4096));
  EXPECT_EQ(reopened.size(), 599U);
  EXPECT_FALSE(reopened.contains(42));
  EXPECT_EQ(self_top1(reopened, data.data() + 43 * kDim), 43U);
}

TEST_F(RealtimeIndexTest, ConcurrentWritersDeletersAndReaders) {
  RealtimeDiskANNIndex index;
  RealtimeParams p = small_realtime_params(300);
  p.wal_sync = WalSyncMode::kAlways;
  index.open(dir_, p);
  auto fresh = random_vectors(2000, kDim, 17);
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (uint64_t i = t; i < 2000; i += 4) {
        index.insert(fresh.data() + i * kDim, 300000 + i);
      }
    });
  }
  threads.emplace_back([&] {
    for (uint64_t label = 1000; label < 1500; ++label) {
      index.remove(label);
    }
  });
  for (int t = 0; t < 2; ++t) {
    threads.emplace_back([&] {
      std::vector<uint64_t> out(10);
      std::vector<float> dist(10);
      std::mt19937 rng(21);
      while (!stop.load()) {
        const uint32_t got =
            index.search(fresh.data() + (rng() % 2000) * kDim, 10, out.data(), dist.data());
        std::set<uint64_t> unique(out.begin(), out.begin() + got);
        EXPECT_EQ(unique.size(), got);
      }
    });
  }
  for (int t = 0; t < 5; ++t) {
    threads[t].join();
  }
  stop.store(true);
  for (size_t t = 5; t < threads.size(); ++t) {
    threads[t].join();
  }
  index.merge();
  EXPECT_EQ(index.size(), kBase + 2000 - 500);
  for (uint64_t label = 1000; label < 1500; label += 25) {
    EXPECT_FALSE(index.contains(label));
    EXPECT_NE(self_top1(index, base_.data() + label * kDim), label);
  }
  uint32_t found = 0;
  for (uint64_t i = 0; i < 2000; ++i) {
    found += self_top1(index, fresh.data() + i * kDim) == 300000 + i ? 1U : 0U;
  }
  EXPECT_GE(found, 1960U);
}

}  // namespace
