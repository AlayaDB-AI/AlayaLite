// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

/**
 * @file wal.hpp
 * @brief Generation-segmented write-ahead log for the realtime DiskANN layer.
 *
 * Every acknowledged insert/upsert/delete is appended here before it touches
 * the memtable. One file per memtable generation (`wal_<gen>.log`), so a
 * generation's file can be deleted as soon as that memtable has been merged
 * into the disk index and checkpointed.
 *
 * File layout:
 *   header : u64 magic | u32 version | u32 dim | u64 generation | u64 reserved
 *   record : u32 body_len | u32 crc32c(body) | body
 *   body   : u8 op | u8[7] pad | u64 lsn | u64 label | f32[dim] (insert only)
 *
 * Durability modes:
 *   kNone      records reach the OS page cache before the call returns
 *              (survives a process crash, not a power loss);
 *   kPeriodic  plus a background fdatasync every `sync_interval_ms`;
 *   kAlways    plus a group-committed fdatasync before the call returns.
 * Replay stops at the first short or corrupt record (a torn tail).
 */

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17)
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "utils/platform_fs.hpp"

namespace alaya::diskann::realtime {

enum class WalSyncMode : uint8_t {
  kNone = 0,      ///< flush to the OS on every append, never fsync on the write path
  kPeriodic = 1,  ///< background fdatasync every sync interval
  kAlways = 2,    ///< group-committed fdatasync before each write returns
};

enum class WalOp : uint8_t {
  kInsert = 1,  ///< insert-or-replace a vector under a label (replayed as upsert)
  kDelete = 2,  ///< delete a label (replayed as delete-if-present)
};

/// One decoded WAL record. `vector` points into the reader's buffer and is
/// only valid during the replay callback.
struct WalEntry {
  WalOp op;
  uint64_t lsn;
  uint64_t label;
  const float *vector;
};

namespace detail {

/// CRC-32C (Castagnoli), slicing-by-8 software implementation.
class Crc32c {
 public:
  static uint32_t compute(const void *data, size_t len, uint32_t crc = 0) {
    const auto &t = tables();
    const auto *p = static_cast<const uint8_t *>(data);
    crc = ~crc;
    while (len >= 8) {
      uint32_t lo = 0;
      uint32_t hi = 0;
      std::memcpy(&lo, p, 4);
      std::memcpy(&hi, p + 4, 4);
      lo ^= crc;
      crc = t[7][lo & 0xFF] ^ t[6][(lo >> 8) & 0xFF] ^ t[5][(lo >> 16) & 0xFF] ^ t[4][lo >> 24] ^
            t[3][hi & 0xFF] ^ t[2][(hi >> 8) & 0xFF] ^ t[1][(hi >> 16) & 0xFF] ^ t[0][hi >> 24];
      p += 8;
      len -= 8;
    }
    while (len-- > 0) {
      crc = t[0][(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
  }

 private:
  using Tables = std::array<std::array<uint32_t, 256>, 8>;
  static const Tables &tables() {
    static const Tables kTables = [] {
      Tables t{};
      for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
          c = (c & 1U) != 0 ? (c >> 1) ^ 0x82F63B78U : c >> 1;
        }
        t[0][i] = c;
      }
      for (uint32_t i = 0; i < 256; ++i) {
        for (size_t s = 1; s < 8; ++s) {
          t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFF];
        }
      }
      return t;
    }();
    return kTables;
  }
};

inline std::FILE *open_file(const std::filesystem::path &path, const char *mode) {
#ifdef _WIN32
  std::wstring wmode(mode, mode + std::strlen(mode));
  return ::_wfopen(path.c_str(), wmode.c_str());
#else
  return std::fopen(path.c_str(), mode);
#endif
}

inline int sync_stream(std::FILE *f) {
#ifdef _WIN32
  return ::_commit(::_fileno(f));
#elif defined(__APPLE__)
  return ::fsync(::fileno(f));
#else
  return ::fdatasync(::fileno(f));
#endif
}

}  // namespace detail

class WalWriter {
 public:
  static constexpr uint64_t kMagic = 0x4C41575452594C41ULL;  // "ALYRTWAL"
  static constexpr uint32_t kVersion = 1;
  static constexpr size_t kHeaderBytes = 32;
  static constexpr size_t kRecordPrefixBytes = 8;
  static constexpr size_t kBodyFixedBytes = 24;

  WalWriter(std::filesystem::path dir, uint32_t dim, WalSyncMode mode, uint32_t sync_interval_ms)
      : dir_(std::move(dir)),
        dim_(dim),
        mode_(mode),
        sync_interval_ms_(std::max<uint32_t>(1, sync_interval_ms)) {
    std::filesystem::create_directories(dir_);
    if (mode_ == WalSyncMode::kPeriodic) {
      syncer_ = std::thread([this] {
        sync_loop();
      });
    }
  }

  ~WalWriter() {
    try {
      close();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
      // Destructors must not throw; close() already synced what it could.
    }
  }

  WalWriter(const WalWriter &) = delete;
  auto operator=(const WalWriter &) -> WalWriter & = delete;

  static std::filesystem::path file_path(const std::filesystem::path &dir, uint64_t generation) {
    char name[64];
    std::snprintf(name,
                  sizeof(name),
                  "wal_%016llx.log",
                  static_cast<unsigned long long>(generation));  // NOLINT(runtime/int)
    return dir / name;
  }

  /// Parse the generation out of a `wal_<gen>.log` file name; false if foreign.
  static bool parse_generation(const std::filesystem::path &file, uint64_t &generation) {
    const std::string name = file.filename().string();
    if (name.size() != 24 || name.rfind("wal_", 0) != 0 || name.substr(20) != ".log") {
      return false;
    }
    try {
      generation = std::stoull(name.substr(4, 16), nullptr, 16);
    } catch (...) {
      return false;
    }
    return true;
  }

  /// Make @p generation the append target. This is cheap (no fsync): the
  /// previous file is retired and fsynced + closed by the next sync, and the
  /// new file's directory entry is made durable by that same sync.
  void open_generation(uint64_t generation) {
    const std::filesystem::path path = file_path(dir_, generation);
    std::FILE *f = detail::open_file(path, "wb");
    if (f == nullptr) {
      throw std::runtime_error("WalWriter: cannot create " + path.string());
    }
    std::array<uint8_t, kHeaderBytes> header{};
    const uint64_t magic = kMagic;
    const uint32_t version = kVersion;
    std::memcpy(header.data(), &magic, 8);
    std::memcpy(header.data() + 8, &version, 4);
    std::memcpy(header.data() + 12, &dim_, 4);
    std::memcpy(header.data() + 16, &generation, 8);
    if (std::fwrite(header.data(), 1, header.size(), f) != header.size() || std::fflush(f) != 0) {
      std::fclose(f);
      throw std::runtime_error("WalWriter: cannot write header of " + path.string());
    }
    std::lock_guard<std::mutex> write_lock(write_mutex_);
    if (file_ != nullptr) {
      retired_.push_back(file_);
    }
    file_ = f;
    generation_ = generation;
    dir_dirty_ = true;
  }

  [[nodiscard]] uint64_t generation() const { return generation_; }

  /// Append one record. Callers serialize appends that must be ordered.
  void append(WalOp op, uint64_t lsn, uint64_t label, const float *vec) {
    const uint32_t body_len =
        static_cast<uint32_t>(kBodyFixedBytes + (op == WalOp::kInsert ? sizeof(float) * dim_ : 0));
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (file_ == nullptr) {
      throw std::runtime_error("WalWriter::append: no open generation");
    }
    buffer_.resize(kRecordPrefixBytes + body_len);
    uint8_t *body = buffer_.data() + kRecordPrefixBytes;
    std::memset(body, 0, 8);
    body[0] = static_cast<uint8_t>(op);
    std::memcpy(body + 8, &lsn, 8);
    std::memcpy(body + 16, &label, 8);
    if (op == WalOp::kInsert) {
      std::memcpy(body + kBodyFixedBytes, vec, sizeof(float) * dim_);
    }
    const uint32_t crc = detail::Crc32c::compute(body, body_len);
    std::memcpy(buffer_.data(), &body_len, 4);
    std::memcpy(buffer_.data() + 4, &crc, 4);
    if (std::fwrite(buffer_.data(), 1, buffer_.size(), file_) != buffer_.size() ||
        std::fflush(file_) != 0) {
      throw std::runtime_error("WalWriter::append: write failed");
    }
    bytes_written_ += buffer_.size();
    written_lsn_.store(std::max(written_lsn_.load(std::memory_order_relaxed), lsn),
                       std::memory_order_release);
  }

  /// Group commit: return once every record with lsn <= @p lsn is fsynced.
  void sync_upto(uint64_t lsn) {
    if (synced_lsn_.load(std::memory_order_acquire) >= lsn && !pending_files()) {
      return;
    }
    std::lock_guard<std::mutex> sync_lock(sync_mutex_);
    sync_locked();
  }

  /// Fsync everything appended so far.
  void sync() {
    std::lock_guard<std::mutex> sync_lock(sync_mutex_);
    sync_locked();
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(stop_mutex_);
      stop_ = true;
    }
    stop_cv_.notify_all();
    if (syncer_.joinable()) {
      syncer_.join();
    }
    std::lock_guard<std::mutex> sync_lock(sync_mutex_);
    std::lock_guard<std::mutex> write_lock(write_mutex_);
    close_current_locked();
  }

  /// True while a switched-out file or a new directory entry awaits fsync.
  [[nodiscard]] bool pending_files() const {
    std::lock_guard<std::mutex> lock(write_mutex_);
    return !retired_.empty() || dir_dirty_;
  }

  [[nodiscard]] uint64_t bytes_written() const {
    std::lock_guard<std::mutex> lock(write_mutex_);
    return bytes_written_;
  }

  /**
   * @brief Replay @p path, calling @p fn for every intact record in order.
   * @return byte offset just past the last intact record (the valid prefix).
   * @throws std::runtime_error on a bad header or a dimension mismatch.
   */
  static uint64_t replay(const std::filesystem::path &path,
                         uint32_t dim,
                         const std::function<void(const WalEntry &)> &fn) {
    std::FILE *f = detail::open_file(path, "rb");
    if (f == nullptr) {
      throw std::runtime_error("WalWriter::replay: cannot open " + path.string());
    }
    struct Closer {
      std::FILE *f;
      ~Closer() { std::fclose(f); }
    } closer{f};
    std::array<uint8_t, kHeaderBytes> header{};
    if (std::fread(header.data(), 1, header.size(), f) != header.size()) {
      return 0;  // torn header: the file never held an acknowledged record
    }
    uint64_t magic = 0;
    uint32_t file_dim = 0;
    std::memcpy(&magic, header.data(), 8);
    std::memcpy(&file_dim, header.data() + 12, 4);
    if (magic != kMagic) {
      throw std::runtime_error("WalWriter::replay: bad magic in " + path.string());
    }
    if (file_dim != dim) {
      throw std::runtime_error("WalWriter::replay: dimension mismatch in " + path.string());
    }
    uint64_t valid = kHeaderBytes;
    const uint32_t max_body = static_cast<uint32_t>(kBodyFixedBytes + sizeof(float) * dim);
    std::vector<uint8_t> body(max_body);
    std::vector<float> vec(dim);
    for (;;) {
      std::array<uint8_t, kRecordPrefixBytes> prefix{};
      if (std::fread(prefix.data(), 1, prefix.size(), f) != prefix.size()) {
        break;
      }
      uint32_t body_len = 0;
      uint32_t crc = 0;
      std::memcpy(&body_len, prefix.data(), 4);
      std::memcpy(&crc, prefix.data() + 4, 4);
      if (body_len < kBodyFixedBytes || body_len > max_body) {
        break;
      }
      if (std::fread(body.data(), 1, body_len, f) != body_len) {
        break;
      }
      if (detail::Crc32c::compute(body.data(), body_len) != crc) {
        break;
      }
      WalEntry e{};
      e.op = static_cast<WalOp>(body[0]);
      std::memcpy(&e.lsn, body.data() + 8, 8);
      std::memcpy(&e.label, body.data() + 16, 8);
      e.vector = nullptr;
      if (e.op == WalOp::kInsert) {
        if (body_len != max_body) {
          break;
        }
        std::memcpy(vec.data(), body.data() + kBodyFixedBytes, sizeof(float) * dim);
        e.vector = vec.data();
      } else if (e.op != WalOp::kDelete || body_len != kBodyFixedBytes) {
        break;
      }
      fn(e);
      valid += kRecordPrefixBytes + body_len;
    }
    return valid;
  }

 private:
  /// Caller holds sync_mutex_. Files are only ever closed under sync_mutex_,
  /// so the pointers captured here stay valid during the fsyncs.
  void sync_locked() {
    std::FILE *f = nullptr;
    std::vector<std::FILE *> retired;
    uint64_t target = 0;
    bool dir_dirty = false;
    {
      std::lock_guard<std::mutex> write_lock(write_mutex_);
      f = file_;
      retired.swap(retired_);
      dir_dirty = dir_dirty_;
      dir_dirty_ = false;
      target = written_lsn_.load(std::memory_order_acquire);
    }
    bool ok = true;
    for (std::FILE *old : retired) {
      ok = detail::sync_stream(old) == 0 && ok;
      std::fclose(old);
    }
    if (f != nullptr && (dir_dirty || synced_lsn_.load(std::memory_order_acquire) < target)) {
      ok = detail::sync_stream(f) == 0 && ok;
    }
    if (dir_dirty) {
      platform::sync_directory(dir_);
    }
    if (!ok) {
      throw std::runtime_error("WalWriter: fdatasync failed");
    }
    synced_lsn_.store(std::max(synced_lsn_.load(std::memory_order_acquire), target),
                      std::memory_order_release);
  }

  void close_current_locked() {
    for (std::FILE *old : retired_) {
      detail::sync_stream(old);
      std::fclose(old);
    }
    retired_.clear();
    if (file_ != nullptr) {
      detail::sync_stream(file_);
      std::fclose(file_);
      file_ = nullptr;
    }
    if (dir_dirty_) {
      platform::sync_directory(dir_);
      dir_dirty_ = false;
    }
    synced_lsn_.store(written_lsn_.load(std::memory_order_acquire), std::memory_order_release);
  }

  void sync_loop() {
    std::unique_lock<std::mutex> lock(stop_mutex_);
    while (!stop_) {
      stop_cv_.wait_for(lock, std::chrono::milliseconds(sync_interval_ms_));
      if (stop_) {
        break;
      }
      lock.unlock();
      try {
        sync();
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // A failed background fsync is retried on the next tick; explicit
        // sync() calls surface the error to the caller.
      }
      lock.lock();
    }
  }

  std::filesystem::path dir_;
  uint32_t dim_;
  WalSyncMode mode_;
  uint32_t sync_interval_ms_;

  mutable std::mutex write_mutex_;  ///< guards file_ writes and buffer_
  std::mutex sync_mutex_;           ///< serializes fsyncs and file closes
  std::FILE *file_ = nullptr;
  std::vector<std::FILE *> retired_;  ///< switched-out files awaiting fsync + close
  bool dir_dirty_ = false;            ///< a file was created since the last directory sync
  uint64_t generation_ = 0;
  uint64_t bytes_written_ = 0;
  std::vector<uint8_t> buffer_;
  std::atomic<uint64_t> written_lsn_{0};
  std::atomic<uint64_t> synced_lsn_{0};

  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
  bool stop_ = false;
  std::thread syncer_;
};

}  // namespace alaya::diskann::realtime
