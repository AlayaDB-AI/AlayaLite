#!/bin/bash
# alayalite/scripts/ci/codecov/gnu_codecoverage.sh
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
ROOT_DIR="$(realpath "$SCRIPT_DIR/../../..")"
BUILD_DIR="${ROOT_DIR}/build"
BUILD_JOBS="${BUILD_JOBS:-4}"
CTEST_JOBS="${CTEST_JOBS:-4}"
# Every label that tags a test built from COVERAGE_TARGETS below; python/tests/ci checks that they match.
CTEST_LABELS="${CTEST_LABELS:-executor|index|storage|recovery|simd|space|utils}"
# Optional directory that survives between runs. The executor and index tests download siftsmall into
# <build>/tests/data on first use; pointing that directory here lets CI cache the download.
TEST_DATA_DIR="${TEST_DATA_DIR:-}"
CTEST_EXCLUDE_REGEX="${CTEST_EXCLUDE_REGEX:-}"
GCOV_TOOL="${GCOV_TOOL:-/usr/bin/gcov-13}"
CMAKE_LAUNCHER_ARGS=()
if [[ -n "${CMAKE_CXX_COMPILER_LAUNCHER:-}" ]]; then
  CMAKE_LAUNCHER_ARGS+=("-DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}")
fi

# The configure step resolves C++ dependencies through the Conan dependency provider, which needs
# the `conan` CLI on PATH. Self-provision on CI runners (uv is always present there).
if ! command -v conan >/dev/null 2>&1; then
  uv tool install conan
  export PATH="$(uv tool dir)/conan/bin:$HOME/.local/bin:$PATH"
fi

COVERAGE_TARGETS=(
  coro_test
  search_test
  update_test
  mutex_test
  scheduler_test
  task_queue_test
  worker_test
  fusion_graph_test
  graph_test
  hnsw_test
  nndescent_test
  nsg_test
  rabitq_test
  recovery_test
  l2_sqr_test
  ip_test
  fht_test
  cpu_features_test
  laser_simd_dispatch_test
  quant_test
  quant_sq8_test
  raw_space_test
  sq4_space_test
  sq8_space_test
  rabitq_space_test
  storage_test
  static_storage_test
  rocksdb_storage_test
  uring_reactor_test
  query_utils_test
  log_test
  evaluate_test
  metric_type_test
  data_utils_test
  dataset_utils_test
  index_encoding_test
  metadata_filter_test
  rotator_utils_test
  lut_utils_test
  math_test
)


# rebuild the project
rm -rf "${BUILD_DIR}" && mkdir -p "${BUILD_DIR}" && cd "${BUILD_DIR}"
if [[ -n "${TEST_DATA_DIR}" ]]; then
  mkdir -p "${TEST_DATA_DIR}" "${BUILD_DIR}/tests"
  ln -s "${TEST_DATA_DIR}" "${BUILD_DIR}/tests/data"
fi
cmake .. \
  -DBUILD_TESTING=ON \
  -DBUILD_PYTHON=OFF \
  -DENABLE_COVERAGE=ON \
  -DALAYA_NATIVE_ARCH=OFF \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_COMPILER=g++-13 \
  "${CMAKE_LAUNCHER_ARGS[@]}"
cmake --build "${BUILD_DIR}" --parallel "${BUILD_JOBS}" --target "${COVERAGE_TARGETS[@]}"

# run the tests in parallel
ctest_cmd=(
  ctest
  --test-dir "${BUILD_DIR}"
  --output-on-failure
  -L "${CTEST_LABELS}"
  -j"${CTEST_JOBS}"
)

if [[ -n "${CTEST_EXCLUDE_REGEX}" ]]; then
  ctest_cmd+=(-E "${CTEST_EXCLUDE_REGEX}")
fi

"${ctest_cmd[@]}"
lcov --capture \
     --quiet \
     --ignore-errors mismatch,mismatch,gcov,gcov \
     --directory "${BUILD_DIR}" \
     --base-directory "${ROOT_DIR}" \
     --include "${ROOT_DIR}/include/*" \
     --output-file "${ROOT_DIR}/coverage_c++.info" \
     --gcov-tool "${GCOV_TOOL}"

lcov --summary "${ROOT_DIR}/coverage_c++.info"
