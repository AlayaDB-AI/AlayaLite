// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only
//
// Realtime ingestion benchmark on SIFT1M-style fbin data with a Yi-format update
// trace (see make_diskann_sift_update_trace). It replays the trace's deletes and
// inserts one operation at a time and reports per-operation latency, immediate
// visibility, masked recall@10 and search throughput, for either
//   --mode realtime : RealtimeDiskANNIndex (WAL + memtable + background merge)
//   --mode legacy   : DiskANNIndex::insert / remove_by_label (synchronous in-place)
//
// Usage:
//   bench_diskann_realtime <data_dir> <trace_dir> <pristine_index_dir> <work_dir> [flags]

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "index/graph/diskann/diskann_index.hpp"
#include "index/graph/diskann/realtime/realtime_index.hpp"

namespace {

using alaya::diskann::DiskANNIndex;
using alaya::diskann::DiskANNLoadParams;
using alaya::diskann::DiskANNSearchParams;
using alaya::diskann::DiskANNUpdateIO;
using alaya::diskann::RealtimeDiskANNIndex;
using alaya::diskann::RealtimeParams;
using alaya::diskann::RealtimeSearchParams;
using alaya::diskann::realtime::WalSyncMode;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Options {
  std::string data_dir;
  std::string trace_dir;
  std::string pristine_dir;
  std::string work_dir;
  std::string mode = "realtime";
  uint32_t rounds = 1;
  uint32_t ops_per_round = 0;  // 0 = whole round
  uint32_t writers = 1;
  uint32_t searchers = 0;  // background search threads during ingest
  uint32_t eval_threads = 8;
  uint32_t nq = 10000;
  uint32_t L = 100;
  uint32_t memtable = 65536;
  uint32_t memtable_ef = 64;
  uint32_t load_threads = 16;
  uint32_t update_insert_threads = 32;
  uint32_t merge_threads = 8;
  uint32_t merge_batch = 128;
  uint32_t visibility_every = 10;
  WalSyncMode sync = WalSyncMode::kPeriodic;
  DiskANNUpdateIO update_io = DiskANNUpdateIO::kAuto;
  bool keep_work = false;
  bool eval_during_merge = false;  // also measure search while merge() runs
};

struct FloatMatrix {
  std::vector<float> data;
  uint32_t n = 0;
  uint32_t dim = 0;
  const float *row(uint64_t i) const { return data.data() + i * dim; }
};

FloatMatrix read_fbin(const fs::path &p, uint32_t max_rows = 0) {
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + p.string());
  }
  FloatMatrix m;
  in.read(reinterpret_cast<char *>(&m.n), 4);
  in.read(reinterpret_cast<char *>(&m.dim), 4);
  if (max_rows > 0) {
    m.n = std::min(m.n, max_rows);
  }
  m.data.resize(static_cast<size_t>(m.n) * m.dim);
  in.read(reinterpret_cast<char *>(m.data.data()),
          static_cast<std::streamsize>(m.data.size() * sizeof(float)));
  return m;
}

std::vector<uint32_t> read_ibin(const fs::path &p, uint32_t &n, uint32_t &k) {
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + p.string());
  }
  in.read(reinterpret_cast<char *>(&n), 4);
  in.read(reinterpret_cast<char *>(&k), 4);
  std::vector<uint32_t> v(static_cast<size_t>(n) * k);
  in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}

struct Round {
  std::vector<uint32_t> deletes;
  std::vector<uint32_t> inserts;
};

Round read_round(const fs::path &p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    throw std::runtime_error("cannot open " + p.string());
  }
  uint32_t size = 0;
  in.read(reinterpret_cast<char *>(&size), 4);
  Round r;
  r.deletes.resize(size);
  r.inserts.resize(size);
  in.read(reinterpret_cast<char *>(r.deletes.data()), static_cast<std::streamsize>(size) * 4);
  in.read(reinterpret_cast<char *>(r.inserts.data()), static_cast<std::streamsize>(size) * 4);
  return r;
}

std::map<std::string, std::string> read_manifest(const fs::path &p) {
  std::ifstream in(p);
  std::map<std::string, std::string> kv;
  std::string line;
  while (std::getline(in, line)) {
    const auto eq = line.find('=');
    if (eq != std::string::npos) {
      kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
  }
  return kv;
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  const size_t idx = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())));
  return v[idx];
}

double mean(const std::vector<double> &v) {
  if (v.empty()) {
    return 0.0;
  }
  double s = 0;
  for (double x : v) {
    s += x;
  }
  return s / static_cast<double>(v.size());
}

void print_latency(const char *name, const std::vector<double> &us) {
  std::printf("[lat] %-8s n=%zu mean_us=%.1f p50_us=%.1f p90_us=%.1f p99_us=%.1f p999_us=%.1f "
              "max_us=%.1f\n",
              name, us.size(), mean(us), pct(us, 0.5), pct(us, 0.9), pct(us, 0.99), pct(us, 0.999),
              us.empty() ? 0.0 : *std::max_element(us.begin(), us.end()));
}

/// Common search facade over both modes.
struct Engine {
  RealtimeDiskANNIndex *rt = nullptr;
  DiskANNIndex *legacy = nullptr;
  RealtimeSearchParams rsp;
  DiskANNSearchParams dsp;

  uint32_t search(const float *q, uint32_t k, uint64_t *labels, float *dists) const {
    if (rt != nullptr) {
      return rt->search(q, k, labels, dists, rsp);
    }
    return legacy->search(q, k, labels, dists, dsp);
  }
  void insert(const float *v, uint64_t label) const {
    if (rt != nullptr) {
      rt->insert(v, label);
    } else {
      legacy->insert(v, label);
    }
  }
  void remove(uint64_t label) const {
    if (rt != nullptr) {
      rt->remove(label);
    } else {
      legacy->remove_by_label(label);
    }
  }
};

struct EvalResult {
  double recall = 0;
  double qps = 0;
  double mean_us = 0;
  double p99_us = 0;
  double max_us = 0;
};

EvalResult evaluate(const Engine &eng,
                    const FloatMatrix &queries,
                    const std::vector<uint32_t> &gt,
                    uint32_t gt_k,
                    const std::vector<uint8_t> &live,
                    uint32_t threads) {
  const uint32_t nq = queries.n;
  std::vector<uint64_t> labels(static_cast<size_t>(nq) * 10);
  std::vector<float> dists(static_cast<size_t>(nq) * 10);
  std::vector<double> lat(nq);
  std::atomic<uint32_t> next{0};
  const auto t0 = Clock::now();
  std::vector<std::thread> pool;
  for (uint32_t t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (uint32_t q = next.fetch_add(1); q < nq; q = next.fetch_add(1)) {
        const auto s = Clock::now();
        eng.search(queries.row(q), 10, labels.data() + q * 10, dists.data() + q * 10);
        lat[q] = std::chrono::duration<double, std::micro>(Clock::now() - s).count();
      }
    });
  }
  for (auto &th : pool) {
    th.join();
  }
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  uint64_t hits = 0;
  uint64_t total = 0;
  for (uint32_t q = 0; q < nq; ++q) {
    std::unordered_set<uint64_t> truth;
    for (uint32_t j = 0; j < gt_k && truth.size() < 10; ++j) {
      const uint32_t id = gt[static_cast<size_t>(q) * gt_k + j];
      if (id < live.size() && live[id] != 0) {
        truth.insert(id);
      }
    }
    total += truth.size();
    for (uint32_t j = 0; j < 10; ++j) {
      hits += truth.count(labels[static_cast<size_t>(q) * 10 + j]);
    }
  }
  EvalResult r;
  r.recall = total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
  r.qps = nq / secs;
  r.mean_us = mean(lat);
  r.p99_us = pct(lat, 0.99);
  r.max_us = *std::max_element(lat.begin(), lat.end());
  return r;
}

Options parse(int argc, char **argv) {
  Options o;
  std::vector<std::string> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument("missing value for " + a);
      }
      return argv[++i];
    };
    auto u32 = [&]() { return static_cast<uint32_t>(std::stoul(next())); };
    if (a == "--mode") {
      o.mode = next();
    } else if (a == "--rounds") {
      o.rounds = u32();
    } else if (a == "--ops_per_round") {
      o.ops_per_round = u32();
    } else if (a == "--writers") {
      o.writers = std::max<uint32_t>(1, u32());
    } else if (a == "--searchers") {
      o.searchers = u32();
    } else if (a == "--eval_threads") {
      o.eval_threads = std::max<uint32_t>(1, u32());
    } else if (a == "--nq") {
      o.nq = u32();
    } else if (a == "--L") {
      o.L = u32();
    } else if (a == "--memtable") {
      o.memtable = u32();
    } else if (a == "--memtable_ef") {
      o.memtable_ef = u32();
    } else if (a == "--load_threads") {
      o.load_threads = u32();
    } else if (a == "--update_insert_threads") {
      o.update_insert_threads = u32();
    } else if (a == "--merge_threads") {
      o.merge_threads = u32();
    } else if (a == "--merge_batch") {
      o.merge_batch = u32();
    } else if (a == "--visibility_every") {
      o.visibility_every = u32();
    } else if (a == "--sync") {
      const std::string s = next();
      o.sync = s == "none"     ? WalSyncMode::kNone
               : s == "always" ? WalSyncMode::kAlways
                               : WalSyncMode::kPeriodic;
    } else if (a == "--update_io") {
      const std::string s = next();
      o.update_io = s == "blocking" ? DiskANNUpdateIO::kBlocking
                    : s == "uring"  ? DiskANNUpdateIO::kUring
                                    : DiskANNUpdateIO::kAuto;
    } else if (a == "--keep_work") {
      o.keep_work = true;
    } else if (a == "--eval_during_merge") {
      o.eval_during_merge = true;
    } else {
      pos.push_back(a);
    }
  }
  if (pos.size() != 4) {
    throw std::invalid_argument(
        "usage: bench_diskann_realtime <data_dir> <trace_dir> <pristine_index_dir> <work_dir> "
        "[--mode realtime|legacy] [flags]");
  }
  o.data_dir = pos[0];
  o.trace_dir = pos[1];
  o.pristine_dir = pos[2];
  o.work_dir = pos[3];
  return o;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const Options opt = parse(argc, argv);
    const auto manifest = read_manifest(fs::path(opt.trace_dir) / "manifest.txt");
    const uint32_t initial = static_cast<uint32_t>(std::stoul(manifest.at("initial_count")));
    const uint32_t total = static_cast<uint32_t>(std::stoul(manifest.at("total_count")));
    const std::string prefix = manifest.count("file_prefix") ? manifest.at("file_prefix") : "round_";

    const FloatMatrix base = read_fbin(fs::path(opt.data_dir) / "sift_base.fbin", total);
    const FloatMatrix queries = read_fbin(fs::path(opt.data_dir) / "sift_query.fbin", opt.nq);
    uint32_t gt_n = 0;
    uint32_t gt_k = 0;
    const std::vector<uint32_t> gt = read_ibin(fs::path(opt.data_dir) / "sift_gt.ibin", gt_n, gt_k);
    std::vector<uint8_t> live(total, 0);
    std::fill(live.begin(), live.begin() + initial, 1);

    const fs::path work = opt.work_dir;
    fs::remove_all(work);
    fs::create_directories(work);

    DiskANNLoadParams lp;
    lp.num_threads = opt.load_threads;
    lp.updatable = true;
    lp.update_io = opt.update_io;
    lp.update_insert_threads = opt.update_insert_threads;
    lp.page_cache_capacity = 262144;

    RealtimeDiskANNIndex rt;
    DiskANNIndex legacy;
    Engine eng;
    eng.dsp.search_list_size = opt.L;
    eng.rsp.disk.search_list_size = opt.L;
    eng.rsp.memtable_ef = opt.memtable_ef;
    const auto t_open0 = Clock::now();
    if (opt.mode == "realtime") {
      RealtimeDiskANNIndex::create_from_disk_index(work / "rt", opt.pristine_dir, {});
      RealtimeParams rp;
      rp.load = lp;
      rp.memtable_capacity = opt.memtable;
      rp.wal_sync = opt.sync;
      rp.merge_batch_size = opt.merge_batch;
      rp.merge_threads = opt.merge_threads;
      rt.open(work / "rt", rp);
      eng.rt = &rt;
    } else if (opt.mode == "legacy") {
      fs::copy(opt.pristine_dir, work / "legacy", fs::copy_options::recursive);
      legacy.load((work / "legacy").string(), lp);
      eng.legacy = &legacy;
    } else {
      throw std::invalid_argument("unknown --mode " + opt.mode);
    }
    std::printf("[setup] mode=%s open_s=%.2f initial=%u writers=%u searchers=%u memtable=%u "
                "sync=%d L=%u\n",
                opt.mode.c_str(),
                std::chrono::duration<double>(Clock::now() - t_open0).count(), initial,
                opt.writers, opt.searchers, opt.memtable, static_cast<int>(opt.sync), opt.L);

    auto report_eval = [&](const char *tag) {
      const EvalResult r = evaluate(eng, queries, gt, gt_k, live, opt.eval_threads);
      std::printf("[eval] %-12s recall@10=%.4f qps=%.0f mean_us=%.1f\n", tag, r.recall, r.qps,
                  r.mean_us);
      std::fflush(stdout);
    };
    report_eval("pristine");

    for (uint32_t round = 0; round < opt.rounds; ++round) {
      Round r = read_round(fs::path(opt.trace_dir) / (prefix + std::to_string(round)));
      if (opt.ops_per_round > 0 && opt.ops_per_round < r.inserts.size()) {
        r.inserts.resize(opt.ops_per_round);
        r.deletes.resize(opt.ops_per_round);
      }
      // Interleave: delete i, insert i, ... across writers (round-robin split).
      const uint64_t n_ops = r.inserts.size() + r.deletes.size();
      std::vector<double> ins_us;
      std::vector<double> del_us;
      std::vector<double> search_us;
      std::mutex lat_mutex;
      std::atomic<uint64_t> visible{0};
      std::atomic<uint64_t> probed{0};
      std::atomic<bool> ingesting{true};
      std::vector<std::thread> searchers;
      for (uint32_t s = 0; s < opt.searchers; ++s) {
        searchers.emplace_back([&, s] {
          std::vector<double> local;
          std::vector<uint64_t> l(10);
          std::vector<float> d(10);
          uint32_t q = s;
          while (ingesting.load()) {
            const auto t0 = Clock::now();
            eng.search(queries.row(q % queries.n), 10, l.data(), d.data());
            local.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
            q += opt.searchers;
          }
          std::lock_guard<std::mutex> lock(lat_mutex);
          search_us.insert(search_us.end(), local.begin(), local.end());
        });
      }
      const auto t0 = Clock::now();
      std::vector<std::thread> writers;
      for (uint32_t w = 0; w < opt.writers; ++w) {
        writers.emplace_back([&, w] {
          std::vector<double> li;
          std::vector<double> ld;
          uint64_t l = 0;
          float d = 0;
          for (uint64_t i = w; i < r.inserts.size(); i += opt.writers) {
            auto s = Clock::now();
            eng.remove(r.deletes[i]);
            ld.push_back(std::chrono::duration<double, std::micro>(Clock::now() - s).count());
            const uint32_t id = r.inserts[i];
            s = Clock::now();
            eng.insert(base.row(id), id);
            li.push_back(std::chrono::duration<double, std::micro>(Clock::now() - s).count());
            if (opt.visibility_every > 0 && i % opt.visibility_every == 0) {
              eng.search(base.row(id), 1, &l, &d);
              probed.fetch_add(1);
              visible.fetch_add(l == id ? 1 : 0);
            }
          }
          std::lock_guard<std::mutex> lock(lat_mutex);
          ins_us.insert(ins_us.end(), li.begin(), li.end());
          del_us.insert(del_us.end(), ld.begin(), ld.end());
        });
      }
      for (auto &th : writers) {
        th.join();
      }
      const double ingest_s = std::chrono::duration<double>(Clock::now() - t0).count();
      ingesting.store(false);
      for (auto &th : searchers) {
        th.join();
      }
      for (const uint32_t id : r.deletes) {
        live[id] = 0;
      }
      for (const uint32_t id : r.inserts) {
        live[id] = 1;
      }
      std::printf("[round %u] ops=%lu ingest_s=%.3f ops_per_s=%.0f visible_after_return=%lu/%lu\n",
                  round, static_cast<unsigned long>(n_ops), ingest_s, n_ops / ingest_s,
                  static_cast<unsigned long>(visible.load()),
                  static_cast<unsigned long>(probed.load()));
      print_latency("insert", ins_us);
      print_latency("delete", del_us);
      if (!search_us.empty()) {
        print_latency("search", search_us);
      }
      if (eng.rt != nullptr) {
        const auto st = rt.stats();
        std::printf("[stats] memtable_labels=%lu hidden=%lu frozen=%lu merges=%lu "
                    "merged_vectors=%lu wal_bytes=%lu\n",
                    static_cast<unsigned long>(st.memtable_labels),
                    static_cast<unsigned long>(st.hidden_disk_labels),
                    static_cast<unsigned long>(st.frozen_memtables),
                    static_cast<unsigned long>(st.merges_completed),
                    static_cast<unsigned long>(st.merged_vectors),
                    static_cast<unsigned long>(st.wal_bytes));
      }
      report_eval("after_ingest");
      const auto m0 = Clock::now();
      std::atomic<bool> merging{true};
      std::vector<EvalResult> during;
      std::vector<double> during_start_s;
      std::thread during_eval;
      if (opt.eval_during_merge) {
        during_eval = std::thread([&] {
          while (merging.load()) {
            during_start_s.push_back(std::chrono::duration<double>(Clock::now() - m0).count());
            during.push_back(evaluate(eng, queries, gt, gt_k, live, opt.eval_threads));
          }
        });
      }
      if (eng.rt != nullptr) {
        rt.merge();
      } else {
        legacy.flush();
      }
      merging.store(false);
      if (during_eval.joinable()) {
        during_eval.join();
        // The last pass overlaps the end of the merge only partly; report all
        // passes so the reader sees the profile over the merge.
        std::printf("[eval] during_merge passes=%zu (start_s qps p99_us max_us)\n", during.size());
        for (size_t i = 0; i < during.size(); ++i) {
          std::printf("[during] %.2f %.0f %.0f %.0f\n", during_start_s[i], during[i].qps,
                      during[i].p99_us, during[i].max_us);
        }
      }
      std::printf("[merge] round=%u %s_s=%.3f\n", round,
                  eng.rt != nullptr ? "merge" : "flush",
                  std::chrono::duration<double>(Clock::now() - m0).count());
      if (eng.rt != nullptr) {
        const auto st = rt.stats();
        std::printf("[merge] merges=%lu last_total_s=%.3f remove_s=%.3f insert_s=%.3f "
                    "flush_s=%.3f\n",
                    static_cast<unsigned long>(st.merges_completed), st.last_merge_seconds,
                    st.last_merge_remove_seconds, st.last_merge_insert_seconds,
                    st.last_merge_flush_seconds);
      }
      report_eval("after_merge");
    }
    if (eng.rt != nullptr) {
      rt.close();
    }
    if (!opt.keep_work) {
      fs::remove_all(work);
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "bench_diskann_realtime: " << e.what() << "\n";
    return 1;
  }
}
