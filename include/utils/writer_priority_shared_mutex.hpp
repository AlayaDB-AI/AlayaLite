// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <thread>

namespace alaya {

/**
 * @brief Shared mutex whose writers cannot be starved by overlapping readers.
 *
 * std::shared_mutex leaves the policy to the platform, and glibc's default
 * rwlock prefers readers: when readers hold the lock for most of their run
 * and several of them overlap, the read side is almost never empty and a
 * writer can wait indefinitely. Here a pending writer closes the door to new
 * readers, so it waits at most for the readers already inside. Readers that
 * arrive meanwhile yield until the writer holds the lock, then queue on it.
 * Meant for locks whose exclusive side is rare and short.
 *
 * Satisfies SharedMutex, so std::unique_lock and std::shared_lock work as usual.
 */
class WriterPrioritySharedMutex {
 public:
  WriterPrioritySharedMutex() = default;
  WriterPrioritySharedMutex(const WriterPrioritySharedMutex &) = delete;
  auto operator=(const WriterPrioritySharedMutex &) -> WriterPrioritySharedMutex & = delete;

  void lock() {
    pending_writers_.fetch_add(1, std::memory_order_acq_rel);
    mutex_.lock();
    // Readers held at the door now queue on mutex_ until this writer unlocks.
    pending_writers_.fetch_sub(1, std::memory_order_acq_rel);
  }

  auto try_lock() -> bool { return mutex_.try_lock(); }

  void unlock() { mutex_.unlock(); }

  void lock_shared() {
    while (pending_writers_.load(std::memory_order_acquire) != 0) {
      std::this_thread::yield();
    }
    mutex_.lock_shared();
  }

  auto try_lock_shared() -> bool {
    if (pending_writers_.load(std::memory_order_acquire) != 0) {
      return false;
    }
    return mutex_.try_lock_shared();
  }

  void unlock_shared() { mutex_.unlock_shared(); }

 private:
  std::shared_mutex mutex_;
  std::atomic<uint32_t> pending_writers_{0};
};

}  // namespace alaya
