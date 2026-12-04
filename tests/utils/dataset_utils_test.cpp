// SPDX-FileCopyrightText: 2025 AlayaDB.AI
//
// SPDX-License-Identifier: AGPL-3.0-only

#include <gtest/gtest.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "utils/dataset_utils.hpp"

namespace alaya {
namespace fs = std::filesystem;

namespace {

// Create a fresh, process-unique temporary directory. A fixed name under
// temp_directory_path() would collide when several CI runners share /tmp on
// the same host, so each call derives a unique name and creates it atomically.
auto make_unique_temp_dir(std::string_view prefix) -> fs::path {
  static std::atomic<uint64_t> counter{0};
  std::random_device rng;
  for (int attempt = 0; attempt < 64; ++attempt) {
    auto name = std::string(prefix) + "_" + std::to_string(rng()) + "_" +
                std::to_string(counter.fetch_add(1));
    auto candidate = fs::temp_directory_path() / name;
    std::error_code ec;
    if (fs::create_directory(candidate, ec)) {
      return candidate;
    }
  }
  throw std::runtime_error("failed to create a unique temporary directory");
}

template <typename T>
void write_raw(std::ofstream &out, const T &value) {
  out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

void write_fvecs(const fs::path &path, const std::vector<std::vector<float>> &vectors) {
  std::ofstream out(path, std::ios::binary);
  for (const auto &vec : vectors) {
    auto dim = static_cast<uint32_t>(vec.size());
    write_raw(out, dim);
    out.write(reinterpret_cast<const char *>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(float)));
  }
}

void write_ivecs(const fs::path &path, const std::vector<std::vector<uint32_t>> &vectors) {
  std::ofstream out(path, std::ios::binary);
  for (const auto &vec : vectors) {
    auto dim = static_cast<uint32_t>(vec.size());
    write_raw(out, dim);
    out.write(reinterpret_cast<const char *>(vec.data()),
              static_cast<std::streamsize>(vec.size() * sizeof(uint32_t)));
  }
}

auto make_local_dataset_config(const fs::path &dir) -> DatasetConfig {
  return DatasetConfig{
      .name_ = "local",
      .dir_ = dir,
      .data_file_ = dir / "base.fvecs",
      .query_file_ = dir / "query.fvecs",
      .gt_file_ = dir / "groundtruth.ivecs",
  };
}

void write_local_dataset_files(const DatasetConfig &config) {
  fs::create_directories(config.dir_);
  write_fvecs(config.data_file_, {{0.0F, 0.0F}, {1.0F, 1.0F}, {2.0F, 2.0F}});
  write_fvecs(config.query_file_, {{0.1F, 0.1F}, {0.9F, 0.9F}});
  write_ivecs(config.gt_file_, {{2U}, {2U}});
}

}  // namespace

class DatasetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    data_dir_ = resolve_data_dir();
    temp_dir_ = make_unique_temp_dir("alayalite_dataset_utils_test");
  }

  void TearDown() override {
    std::error_code ec;
    fs::remove_all(temp_dir_, ec);
  }

  fs::path data_dir_;
  fs::path temp_dir_;
};

TEST_F(DatasetTest, DISABLED_LoadSiftSmall) {
  auto config = sift_small(data_dir_);

  auto ds = load_dataset(config);

  EXPECT_EQ(ds.name_, "siftsmall");
  EXPECT_GT(ds.data_num_, 0);
  EXPECT_GT(ds.query_num_, 0);
  EXPECT_GT(ds.dim_, 0);
  EXPECT_EQ(ds.data_.size(), ds.data_num_ * ds.dim_);
  EXPECT_EQ(ds.queries_.size(), ds.query_num_ * ds.dim_);

  EXPECT_TRUE(std::filesystem::exists(config.data_file_));
  EXPECT_TRUE(std::filesystem::exists(config.query_file_));
  EXPECT_TRUE(std::filesystem::exists(config.gt_file_));
}

TEST_F(DatasetTest, DISABLED_LoadDeep1M) {
  // Disabled: too slow due to large dataset download

  auto config = deep1m(data_dir_);

  auto ds = load_dataset(config);

  EXPECT_EQ(ds.name_, "deep1M");
  EXPECT_GT(ds.data_num_, 0);
  EXPECT_GT(ds.query_num_, 0);
  EXPECT_GT(ds.dim_, 0);
  EXPECT_EQ(ds.data_.size(), ds.data_num_ * ds.dim_);
  EXPECT_EQ(ds.queries_.size(), ds.query_num_ * ds.dim_);

  EXPECT_TRUE(std::filesystem::exists(config.data_file_));
  EXPECT_TRUE(std::filesystem::exists(config.query_file_));
  EXPECT_TRUE(std::filesystem::exists(config.gt_file_));
}

TEST_F(DatasetTest, SiftMicroConfig) {
  auto config = sift_micro(data_dir_);

  EXPECT_EQ(config.name_, "siftmicro");
  EXPECT_EQ(config.max_data_num_, 1000);
  EXPECT_EQ(config.max_query_num_, 50);
  // sift_micro uses siftsmall files
  EXPECT_TRUE(config.data_file_.string().find("siftsmall") != std::string::npos);
}

TEST_F(DatasetTest, DatasetConfigsUseExpectedFilesAndArchives) {
  auto sift_config = sift_small(data_dir_);
  EXPECT_EQ(sift_config.name_, "siftsmall");
  EXPECT_EQ(sift_config.archive_name_, "data.tar.gz");
  EXPECT_EQ(sift_config.strip_components_, 1);
  EXPECT_TRUE(sift_config.data_file_.string().find("siftsmall_base.fvecs") != std::string::npos);

  auto deep_config = deep1m(data_dir_);
  EXPECT_EQ(deep_config.name_, "deep1M");
  EXPECT_EQ(deep_config.archive_name_, "deep1M.tar.gz");
  EXPECT_TRUE(deep_config.gt_file_.string().find("deep1M_groundtruth.ivecs") !=
              std::string::npos);

  auto t2i_config = t2i1m(data_dir_);
  EXPECT_EQ(t2i_config.name_, "t2i-1m");
  EXPECT_TRUE(t2i_config.download_url_.empty());
  EXPECT_TRUE(t2i_config.query_file_.string().find("query.fvecs") != std::string::npos);
}

TEST_F(DatasetTest, LoadDatasetReadsLocalFilesWithoutDownload) {
  auto config = make_local_dataset_config(temp_dir_ / "normal");
  write_local_dataset_files(config);

  auto ds = load_dataset(config);

  EXPECT_EQ(ds.name_, "local");
  EXPECT_EQ(ds.data_num_, 3U);
  EXPECT_EQ(ds.query_num_, 2U);
  EXPECT_EQ(ds.dim_, 2U);
  EXPECT_EQ(ds.gt_dim_, 1U);
  EXPECT_EQ(ds.data_, (std::vector<float>{0.0F, 0.0F, 1.0F, 1.0F, 2.0F, 2.0F}));
  EXPECT_EQ(ds.queries_, (std::vector<float>{0.1F, 0.1F, 0.9F, 0.9F}));
  EXPECT_EQ(ds.ground_truth_, (std::vector<uint32_t>{2U, 2U}));
}

TEST_F(DatasetTest, LoadDatasetTruncatesDataAndRecomputesGroundTruth) {
  auto config = make_local_dataset_config(temp_dir_ / "data_truncated");
  write_local_dataset_files(config);
  config.max_data_num_ = 2;

  auto ds = load_dataset(config);

  EXPECT_EQ(ds.data_num_, 2U);
  EXPECT_EQ(ds.query_num_, 2U);
  EXPECT_EQ(ds.data_, (std::vector<float>{0.0F, 0.0F, 1.0F, 1.0F}));
  EXPECT_EQ(ds.ground_truth_, (std::vector<uint32_t>{0U, 1U}));
}

TEST_F(DatasetTest, LoadDatasetTruncatesQueriesAndGroundTruth) {
  auto config = make_local_dataset_config(temp_dir_ / "query_truncated");
  write_local_dataset_files(config);
  config.max_query_num_ = 1;

  auto ds = load_dataset(config);

  EXPECT_EQ(ds.data_num_, 3U);
  EXPECT_EQ(ds.query_num_, 1U);
  EXPECT_EQ(ds.queries_, (std::vector<float>{0.1F, 0.1F}));
  EXPECT_EQ(ds.ground_truth_, (std::vector<uint32_t>{2U}));
}

TEST_F(DatasetTest, LoadDatasetThrowsWhenFilesMissingAndNoDownloadUrl) {
  auto config = make_local_dataset_config(temp_dir_ / "missing");

  EXPECT_THROW(load_dataset(config), std::runtime_error);
  EXPECT_TRUE(fs::exists(config.dir_.parent_path()));
}

TEST_F(DatasetTest, DISABLED_LoadSiftMicro) {
  auto config = sift_micro(data_dir_);
  auto ds = load_dataset(config);

  EXPECT_EQ(ds.name_, "siftmicro");
  // Verify data is truncated to max limits
  EXPECT_EQ(ds.data_num_, config.max_data_num_);
  EXPECT_EQ(ds.query_num_, config.max_query_num_);
  EXPECT_EQ(ds.dim_, 128);  // SIFT dimension
  EXPECT_EQ(ds.data_.size(), ds.data_num_ * ds.dim_);
  EXPECT_EQ(ds.queries_.size(), ds.query_num_ * ds.dim_);
  // Ground truth should be recomputed for truncated data
  EXPECT_EQ(ds.ground_truth_.size(), ds.query_num_ * ds.gt_dim_);
}

TEST_F(DatasetTest, DISABLED_DataTruncation) {
  // First load full siftsmall
  auto full_config = sift_small(data_dir_);
  auto full_ds = load_dataset(full_config);

  // Then load truncated version
  auto micro_config = sift_micro(data_dir_);
  auto micro_ds = load_dataset(micro_config);

  // Verify truncation
  EXPECT_LT(micro_ds.data_num_, full_ds.data_num_);
  EXPECT_LT(micro_ds.query_num_, full_ds.query_num_);

  // Verify ground truth IDs are valid (within truncated data range)
  for (uint32_t i = 0; i < micro_ds.query_num_; ++i) {
    for (uint32_t j = 0; j < micro_ds.gt_dim_; ++j) {
      uint32_t gt_id = micro_ds.ground_truth_[i * micro_ds.gt_dim_ + j];
      EXPECT_LT(gt_id, micro_ds.data_num_)
          << "GT ID " << gt_id << " exceeds data_num " << micro_ds.data_num_;
    }
  }
}

}  // namespace alaya
