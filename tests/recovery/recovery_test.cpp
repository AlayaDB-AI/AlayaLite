// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "recovery/recovery_manager.hpp"
#include "recovery/snapshot_manifest.hpp"
#include "recovery/write_ahead_log.hpp"

namespace alaya::recovery {
// NOLINTBEGIN
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static auto make_payload(const std::string &content) -> std::vector<char> {
  return {content.begin(), content.end()};
}

static auto payload_string(const WalRecord &record) -> std::string {
  return {record.payload_.begin(), record.payload_.end()};
}

template <typename T>
static auto write_pod(std::ofstream &output, const T &value) -> void {
  output.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

static auto write_raw_wal_frame(std::ofstream &output,
                                uint8_t frame_type,
                                uint8_t mutation_type,
                                uint64_t op_id,
                                const std::vector<char> &payload = {}) -> void {
  write_pod(output, kWalFrameMagic);
  write_pod(output, kWalFormatVersion);
  write_pod(output, frame_type);
  write_pod(output, mutation_type);
  write_pod(output, static_cast<uint8_t>(0));
  write_pod(output, op_id);
  write_pod(output, static_cast<uint64_t>(payload.size()));
  if (!payload.empty()) {
    output.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  write_pod(output, kWalTrailerMagic);
}

static auto write_text_file(const fs::path &path, const std::string &content) -> void {
  fs::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output << content;
}

static auto read_first_line(const fs::path &path) -> std::string {
  std::ifstream input(path);
  std::string line;
  std::getline(input, line);
  return line;
}

// ---------------------------------------------------------------------------
// WalTest
// ---------------------------------------------------------------------------

class WalTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string name = std::string(info->test_suite_name()) + "_" + info->name();
    std::replace(name.begin(), name.end(), '/', '_');
    std::replace(name.begin(), name.end(), ' ', '_');

    temp_dir_ = fs::temp_directory_path() / ("wal_test_" + name);
    fs::remove_all(temp_dir_);
    fs::create_directories(temp_dir_);
    wal_path_ = temp_dir_ / "wal.bin";
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);
  }

  fs::path temp_dir_;
  fs::path wal_path_;
};

TEST_F(WalTest, PrepareAndCommitRoundtrip) {
  WriteAheadLog wal(wal_path_);
  WalRecord record{1, MutationType::kInsert, make_payload("hello")};
  wal.append_prepare(record);
  wal.append_commit(1, MutationType::kInsert);

  auto records = wal.replayable_records(0);
  ASSERT_EQ(records.size(), 1U);
  EXPECT_EQ(records[0].op_id_, 1U);
  EXPECT_EQ(records[0].mutation_type_, MutationType::kInsert);
  EXPECT_EQ(payload_string(records[0]), "hello");
}

TEST_F(WalTest, PrepareWithoutCommitNotReplayable) {
  WriteAheadLog wal(wal_path_);
  wal.append_prepare({1, MutationType::kInsert, make_payload("orphan")});

  auto records = wal.replayable_records(0);
  EXPECT_TRUE(records.empty());
}

TEST_F(WalTest, MixedCommittedAndUncommitted) {
  WriteAheadLog wal(wal_path_);

  // Commit ops 1 and 3, leave op 2 uncommitted
  wal.append_prepare({1, MutationType::kInsert, make_payload("op1")});
  wal.append_commit(1, MutationType::kInsert);

  wal.append_prepare({2, MutationType::kUpsert, make_payload("op2")});
  // no commit for op 2

  wal.append_prepare({3, MutationType::kRemoveByItemId, make_payload("op3")});
  wal.append_commit(3, MutationType::kRemoveByItemId);

  auto records = wal.replayable_records(0);
  ASSERT_EQ(records.size(), 2U);
  EXPECT_EQ(records[0].op_id_, 1U);
  EXPECT_EQ(records[1].op_id_, 3U);
}

TEST_F(WalTest, AppliedThroughFiltersOlderRecords) {
  WriteAheadLog wal(wal_path_);

  for (uint64_t i = 1; i <= 3; ++i) {
    wal.append_prepare({i, MutationType::kInsert, make_payload("op" + std::to_string(i))});
    wal.append_commit(i, MutationType::kInsert);
  }

  auto records = wal.replayable_records(2);
  ASSERT_EQ(records.size(), 1U);
  EXPECT_EQ(records[0].op_id_, 3U);
}

TEST_F(WalTest, TruncatedWalHandledGracefully) {
  WriteAheadLog wal(wal_path_);
  wal.append_prepare({1, MutationType::kInsert, make_payload("data")});
  wal.append_commit(1, MutationType::kInsert);

  // Corrupt the file by removing the last 4 bytes (trailer)
  {
    auto file_size = fs::file_size(wal_path_);
    ASSERT_GT(file_size, 4U);
    fs::resize_file(wal_path_, file_size - 4);
  }

  // Create a new WAL instance to read the corrupted file
  WriteAheadLog wal2(wal_path_);
  auto records = wal2.replayable_records(0);
  // The truncated commit frame should be skipped; op 1 has a valid prepare
  // but its commit is corrupted, so it should not be replayable.
  EXPECT_TRUE(records.empty());
}

TEST_F(WalTest, ConcurrentWritesDoNotCorrupt) {
  constexpr int kThreads = 8;
  constexpr int kOpsPerThread = 50;

  {
    WriteAheadLog wal(wal_path_);

    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&wal, t]() {
        for (int i = 0; i < kOpsPerThread; ++i) {
          uint64_t op_id = static_cast<uint64_t>(t * 1000 + i + 1);
          auto payload = make_payload("t" + std::to_string(t) + "_" + std::to_string(i));
          wal.append_prepare({op_id, MutationType::kInsert, payload});
          wal.append_commit(op_id, MutationType::kInsert);
        }
      });
    }

    for (auto &th : threads) {
      th.join();
    }
  }  // WAL destructor closes the write stream

  // Read with a fresh instance (simulates process restart)
  WriteAheadLog reader(wal_path_);
  auto records = reader.replayable_records(0);
  // All kThreads * kOpsPerThread operations should be committed
  EXPECT_EQ(records.size(), static_cast<size_t>(kThreads * kOpsPerThread));

  // Verify all unique op_ids are present
  std::set<uint64_t> op_ids;
  for (const auto &rec : records) {
    op_ids.insert(rec.op_id_);
  }
  EXPECT_EQ(op_ids.size(), static_cast<size_t>(kThreads * kOpsPerThread));
}

TEST_F(WalTest, TruncateRemovesWalFile) {
  WriteAheadLog wal(wal_path_);
  wal.append_prepare({1, MutationType::kInsert, make_payload("data")});
  wal.append_commit(1, MutationType::kInsert);
  ASSERT_TRUE(fs::exists(wal_path_));

  wal.truncate();
  EXPECT_FALSE(fs::exists(wal_path_));

  auto records = wal.replayable_records(0);
  EXPECT_TRUE(records.empty());

  // Can write new records after truncation
  wal.append_prepare({2, MutationType::kUpsert, make_payload("new")});
  wal.append_commit(2, MutationType::kUpsert);

  records = wal.replayable_records(0);
  ASSERT_EQ(records.size(), 1U);
  EXPECT_EQ(records[0].op_id_, 2U);
}

TEST_F(WalTest, MaxSeenOpIdTracksHighest) {
  WriteAheadLog wal(wal_path_);

  // Committed op 3
  wal.append_prepare({3, MutationType::kInsert, make_payload("op3")});
  wal.append_commit(3, MutationType::kInsert);

  // Uncommitted op 5 (prepare only)
  wal.append_prepare({5, MutationType::kUpsert, make_payload("op5")});

  uint64_t max_seen = 0;
  auto records = wal.replayable_records(0, &max_seen);
  ASSERT_EQ(records.size(), 1U);
  EXPECT_EQ(records[0].op_id_, 3U);
  EXPECT_EQ(max_seen, 5U);
}

TEST_F(WalTest, RejectsAbsurdPayloadSizeBeforeAllocating) {
  {
    std::ofstream output(wal_path_, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(output.is_open());
    write_pod(output, kWalFrameMagic);
    write_pod(output, kWalFormatVersion);
    write_pod(output, static_cast<uint8_t>(WalFrameType::kPrepare));
    write_pod(output, static_cast<uint8_t>(MutationType::kInsert));
    write_pod(output, static_cast<uint8_t>(0));
    write_pod(output, uint64_t{99});
    write_pod(output, std::numeric_limits<uint64_t>::max());
  }

  WriteAheadLog wal(wal_path_);
  std::vector<WalRecord> records;
  EXPECT_NO_THROW(records = wal.replayable_records(0));
  EXPECT_TRUE(records.empty());
}

TEST_F(WalTest, RejectsInvalidFrameTypeBeforeReplay) {
  {
    WriteAheadLog wal(wal_path_);
    wal.append_prepare({7, MutationType::kInsert, make_payload("prepared")});
  }
  {
    std::ofstream output(wal_path_, std::ios::binary | std::ios::app);
    ASSERT_TRUE(output.is_open());
    write_raw_wal_frame(output, 99, static_cast<uint8_t>(MutationType::kInsert), 7, {});
  }

  WriteAheadLog wal(wal_path_);
  std::vector<WalRecord> records;
  EXPECT_NO_THROW(records = wal.replayable_records(0));
  EXPECT_TRUE(records.empty());
}

TEST_F(WalTest, RejectsInvalidMutationTypeBeforeReplay) {
  {
    std::ofstream output(wal_path_, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(output.is_open());
    write_raw_wal_frame(output,
                        static_cast<uint8_t>(WalFrameType::kPrepare),
                        99,
                        8,
                        make_payload("invalid-mutation"));
    write_raw_wal_frame(output, static_cast<uint8_t>(WalFrameType::kCommit), 99, 8, {});
  }

  WriteAheadLog wal(wal_path_);
  std::vector<WalRecord> records;
  EXPECT_NO_THROW(records = wal.replayable_records(0));
  EXPECT_TRUE(records.empty());
}

// ---------------------------------------------------------------------------
// SnapshotManifestTest
// ---------------------------------------------------------------------------

TEST(SnapshotManifestTest, SerializeDeserializeRoundtrip) {
  SnapshotManifest original;
  original.format_version_ = 1;
  original.snapshot_id_ = "snapshot-123456";
  original.reason_ = "test_reason";
  original.applied_through_op_id_ = 42;
  original.created_unix_ms_ = 1700000000000ULL;
  original.graph_file_ = "graph.bin";
  original.data_file_ = "data.bin";
  original.quant_file_ = "quant.bin";
  original.rocksdb_dir_ = "rocksdb";

  auto serialized = original.serialize();
  auto deserialized = SnapshotManifest::deserialize(serialized);

  ASSERT_TRUE(deserialized.has_value());
  EXPECT_EQ(deserialized->format_version_, original.format_version_);
  EXPECT_EQ(deserialized->snapshot_id_, original.snapshot_id_);
  EXPECT_EQ(deserialized->reason_, original.reason_);
  EXPECT_EQ(deserialized->applied_through_op_id_, original.applied_through_op_id_);
  EXPECT_EQ(deserialized->created_unix_ms_, original.created_unix_ms_);
  EXPECT_EQ(deserialized->graph_file_, original.graph_file_);
  EXPECT_EQ(deserialized->data_file_, original.data_file_);
  EXPECT_EQ(deserialized->quant_file_, original.quant_file_);
  EXPECT_EQ(deserialized->rocksdb_dir_, original.rocksdb_dir_);
}

TEST(SnapshotManifestTest, DeserializeRejectsEmptySnapshotId) {
  std::string raw = "format_version=1\nsnapshot_id=\nreason=test\n";
  auto result = SnapshotManifest::deserialize(raw);
  EXPECT_FALSE(result.has_value());
}

TEST(SnapshotManifestTest, DeserializeRejectsMalformedNumericFields) {
  const std::string base =
      "snapshot_id=snapshot-123\nreason=test\napplied_through_op_id=1\ncreated_unix_ms=2\n";

  EXPECT_FALSE(SnapshotManifest::deserialize("format_version=abc\n" + base).has_value());
  EXPECT_FALSE(SnapshotManifest::deserialize("format_version=1\nsnapshot_id=snapshot-123\n"
                                             "applied_through_op_id=-1\ncreated_unix_ms=2\n")
                   .has_value());
  EXPECT_FALSE(SnapshotManifest::deserialize("format_version=1\nsnapshot_id=snapshot-123\n"
                                             "applied_through_op_id=1x\ncreated_unix_ms=2\n")
                   .has_value());
  EXPECT_FALSE(SnapshotManifest::deserialize("format_version=4294967296\nsnapshot_id=snapshot-123\n"
                                             "applied_through_op_id=1\ncreated_unix_ms=2\n")
                   .has_value());
}

// ---------------------------------------------------------------------------
// RecoveryManagerTest
// ---------------------------------------------------------------------------

class RecoveryManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::string name = std::string(info->test_suite_name()) + "_" + info->name();
    std::replace(name.begin(), name.end(), '/', '_');
    std::replace(name.begin(), name.end(), ' ', '_');

    temp_dir_ = fs::temp_directory_path() / ("recovery_mgr_test_" + name);
    fs::remove_all(temp_dir_);
    fs::create_directories(temp_dir_);

    root_dir_ = temp_dir_ / "recovery";
    active_rocksdb_ = temp_dir_ / "active_rocksdb";
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);
  }

  auto make_manager() -> RecoveryManager { return RecoveryManager(root_dir_, active_rocksdb_); }

  auto make_manifest(const std::string &snapshot_id, uint64_t applied_through) -> SnapshotManifest {
    SnapshotManifest manifest;
    manifest.snapshot_id_ = snapshot_id;
    manifest.reason_ = "test";
    manifest.applied_through_op_id_ = applied_through;
    manifest.created_unix_ms_ = SnapshotManifest::current_unix_ms();
    return manifest;
  }

  fs::path temp_dir_;
  fs::path root_dir_;
  fs::path active_rocksdb_;
};

TEST_F(RecoveryManagerTest, PublishAndReadBackSnapshot) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  auto snapshot_dir = mgr.create_snapshot_dir();
  auto manifest = make_manifest(snapshot_dir.filename().string(), 10);
  mgr.publish_snapshot(manifest, snapshot_dir);

  auto current = mgr.current_snapshot();
  ASSERT_TRUE(current.has_value());
  EXPECT_EQ(current->snapshot_id_, manifest.snapshot_id_);
  EXPECT_EQ(current->applied_through_op_id_, 10U);

  auto current_dir = mgr.current_snapshot_dir();
  ASSERT_TRUE(current_dir.has_value());
  EXPECT_EQ(*current_dir, snapshot_dir);
}

TEST_F(RecoveryManagerTest, CurrentSnapshotTreatsMalformedManifestAsNoSnapshot) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  auto snapshot_dir = root_dir_ / "snapshots" / "snapshot-bad";
  fs::create_directories(snapshot_dir);
  {
    std::ofstream current(root_dir_ / "CURRENT", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(current.is_open());
    current << "snapshot-bad\n";
  }
  {
    std::ofstream manifest(snapshot_dir / "manifest.txt", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(manifest.is_open());
    manifest << "format_version=abc\nsnapshot_id=snapshot-bad\n";
  }

  EXPECT_FALSE(mgr.current_snapshot().has_value());
}

TEST_F(RecoveryManagerTest, RestoreRocksDBSnapshotPublishesViaBackupAndCleansIt) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  fs::create_directories(active_rocksdb_);
  {
    std::ofstream current(active_rocksdb_ / "CURRENT", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(current.is_open());
    current << "OLD-MANIFEST\n";
  }
  {
    std::ofstream stale(active_rocksdb_ / "STALE", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(stale.is_open());
    stale << "old data\n";
  }

  auto snapshot_dir = root_dir_ / "snapshots" / "snapshot-restore-backup";
  auto snapshot_rocksdb = snapshot_dir / "rocksdb";
  fs::create_directories(snapshot_rocksdb);
  {
    std::ofstream current(snapshot_rocksdb / "CURRENT", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(current.is_open());
    current << "NEW-MANIFEST\n";
  }
  {
    std::ofstream fresh(snapshot_rocksdb / "FRESH", std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(fresh.is_open());
    fresh << "new data\n";
  }

  auto manifest = make_manifest("snapshot-restore-backup", 1);
  manifest.rocksdb_dir_ = "rocksdb";

  mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir);

  fs::path backup_path = active_rocksdb_;
  backup_path += ".restore.bak";
  EXPECT_FALSE(fs::exists(backup_path));
  EXPECT_FALSE(fs::exists(active_rocksdb_ / "STALE"));
  EXPECT_TRUE(fs::exists(active_rocksdb_ / "FRESH"));

  std::ifstream current(active_rocksdb_ / "CURRENT");
  ASSERT_TRUE(current.is_open());
  std::string current_value;
  std::getline(current, current_value);
  EXPECT_EQ(current_value, "NEW-MANIFEST");
}

TEST_F(RecoveryManagerTest, RestoreRocksDBSnapshotReplacesLocalWritesEveryLoad) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  auto snapshot_dir = root_dir_ / "snapshots" / "snapshot-restore";
  auto snapshot_rocksdb = snapshot_dir / "rocksdb";
  write_text_file(snapshot_rocksdb / "CURRENT", "MANIFEST-000001\n");
  write_text_file(snapshot_rocksdb / "MANIFEST-000001", "manifest contents\n");

  auto manifest = make_manifest("snapshot-restore", 1);
  manifest.rocksdb_dir_ = "rocksdb";

  mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir);
  ASSERT_TRUE(fs::exists(active_rocksdb_ / "CURRENT"));

  // Simulate a post-restore local write that diverges from the snapshot.
  write_text_file(active_rocksdb_ / "LOCK", "reader lock\n");

  // Every load restores from the snapshot, so the divergent local write must not survive.
  mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir);

  EXPECT_FALSE(fs::exists(active_rocksdb_ / "LOCK"));
  EXPECT_TRUE(fs::exists(active_rocksdb_ / "CURRENT"));

  // No idempotency marker is kept and no staging/backup residue remains.
  EXPECT_FALSE(fs::exists(root_dir_ / "ACTIVE_ROCKSDB_SNAPSHOT"));
  auto staging_path = active_rocksdb_;
  staging_path += ".restore.tmp";
  auto backup_path = active_rocksdb_;
  backup_path += ".restore.bak";
  EXPECT_FALSE(fs::exists(staging_path));
  EXPECT_FALSE(fs::exists(backup_path));
}

TEST_F(RecoveryManagerTest, RestoreRocksDBSnapshotCleansLeftoverStagingAndBackup) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  // A valid active directory left by a previous run.
  write_text_file(active_rocksdb_ / "CURRENT", "OLD-MANIFEST\n");
  write_text_file(active_rocksdb_ / "STALE", "old data\n");

  // Residue left behind by a crash during an earlier restore publish.
  auto staging_path = active_rocksdb_;
  staging_path += ".restore.tmp";
  auto backup_path = active_rocksdb_;
  backup_path += ".restore.bak";
  write_text_file(staging_path / "CURRENT", "HALF-COPIED\n");
  write_text_file(backup_path / "CURRENT", "PREVIOUS-BACKUP\n");

  auto snapshot_dir = root_dir_ / "snapshots" / "snapshot-leftover";
  auto snapshot_rocksdb = snapshot_dir / "rocksdb";
  write_text_file(snapshot_rocksdb / "CURRENT", "NEW-MANIFEST\n");
  write_text_file(snapshot_rocksdb / "FRESH", "new data\n");

  auto manifest = make_manifest("snapshot-leftover", 1);
  manifest.rocksdb_dir_ = "rocksdb";

  mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir);

  // The leftover directories are cleared and the active directory matches the snapshot.
  EXPECT_FALSE(fs::exists(staging_path));
  EXPECT_FALSE(fs::exists(backup_path));
  EXPECT_TRUE(fs::exists(active_rocksdb_ / "FRESH"));
  EXPECT_FALSE(fs::exists(active_rocksdb_ / "STALE"));
  EXPECT_EQ(read_first_line(active_rocksdb_ / "CURRENT"), "NEW-MANIFEST");
}

TEST_F(RecoveryManagerTest, RestoreRocksDBSnapshotIncompleteAbortsAndKeepsActive) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  // A valid active directory that must survive a failed restore untouched.
  write_text_file(active_rocksdb_ / "CURRENT", "OLD-MANIFEST\n");
  write_text_file(active_rocksdb_ / "KEEP", "live data\n");

  auto snapshot_dir = root_dir_ / "snapshots" / "snapshot-incomplete";
  auto snapshot_rocksdb = snapshot_dir / "rocksdb";
  write_text_file(snapshot_rocksdb / "CURRENT", "NEW-MANIFEST\n");

  auto manifest = make_manifest("snapshot-incomplete", 1);
  manifest.rocksdb_dir_ = "rocksdb";
  manifest.graph_file_ = "graph.bin";  // Declared by the manifest but missing from the snapshot.

  EXPECT_THROW(mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir),
               std::runtime_error);

  // The failed restore must not touch the existing active directory or leave residue.
  EXPECT_TRUE(fs::exists(active_rocksdb_ / "KEEP"));
  EXPECT_EQ(read_first_line(active_rocksdb_ / "CURRENT"), "OLD-MANIFEST");
  auto staging_path = active_rocksdb_;
  staging_path += ".restore.tmp";
  auto backup_path = active_rocksdb_;
  backup_path += ".restore.bak";
  EXPECT_FALSE(fs::exists(staging_path));
  EXPECT_FALSE(fs::exists(backup_path));

  // Once the snapshot is complete, the next load publishes it cleanly.
  write_text_file(snapshot_dir / "graph.bin", "graph\n");
  write_text_file(snapshot_rocksdb / "FRESH", "new data\n");
  mgr.restore_active_rocksdb_from_snapshot(manifest, snapshot_dir);
  EXPECT_TRUE(fs::exists(active_rocksdb_ / "FRESH"));
  EXPECT_FALSE(fs::exists(active_rocksdb_ / "KEEP"));
  EXPECT_EQ(read_first_line(active_rocksdb_ / "CURRENT"), "NEW-MANIFEST");
}

TEST_F(RecoveryManagerTest, OldSnapshotsRemovedAfterPublish) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  // Create snapshot dirs with deterministic unique names to avoid
  // same-millisecond collisions from create_snapshot_dir().
  auto snapshots_base = root_dir_ / "snapshots";
  auto dir_a = snapshots_base / "snapshot-aaa";
  auto dir_b = snapshots_base / "snapshot-bbb";
  fs::create_directories(dir_a);
  fs::create_directories(dir_b);

  // Publish snapshot A
  auto manifest_a = make_manifest("snapshot-aaa", 5);
  mgr.publish_snapshot(manifest_a, dir_a);
  ASSERT_TRUE(fs::exists(dir_a));

  // Publish snapshot B
  auto manifest_b = make_manifest("snapshot-bbb", 10);
  mgr.publish_snapshot(manifest_b, dir_b);

  // Snapshot A should be removed, B should exist
  EXPECT_FALSE(fs::exists(dir_a));
  EXPECT_TRUE(fs::exists(dir_b));

  auto current = mgr.current_snapshot();
  ASSERT_TRUE(current.has_value());
  EXPECT_EQ(current->snapshot_id_, manifest_b.snapshot_id_);
}

TEST_F(RecoveryManagerTest, WalTruncatedAfterPublish) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  // Write some WAL records
  WalRecord record{1, MutationType::kInsert, make_payload("test")};
  mgr.append_prepare(record);
  mgr.append_commit(1, MutationType::kInsert);

  auto before = mgr.replayable_records(0);
  ASSERT_EQ(before.size(), 1U);

  // Publish snapshot
  auto snapshot_dir = mgr.create_snapshot_dir();
  auto manifest = make_manifest(snapshot_dir.filename().string(), 1);
  mgr.publish_snapshot(manifest, snapshot_dir);

  // WAL should be truncated
  auto after = mgr.replayable_records(0);
  EXPECT_TRUE(after.empty());
}

TEST_F(RecoveryManagerTest, NextOperationIdReflectsState) {
  auto mgr = make_manager();
  mgr.ensure_layout();

  // Initially, no WAL and no snapshot -> next_operation_id = 1
  EXPECT_EQ(mgr.next_operation_id(), 1U);

  // Write a WAL record
  mgr.append_prepare({5, MutationType::kInsert, make_payload("data")});
  mgr.append_commit(5, MutationType::kInsert);

  // next_operation_id should be 6
  EXPECT_EQ(mgr.next_operation_id(), 6U);
}

// NOLINTEND
}  // namespace alaya::recovery
