# SPDX-FileCopyrightText: 2025 AlayaDB.AI
#
# SPDX-License-Identifier: AGPL-3.0-only

alaya_cc_target(
  coro_test
  GTEST
  SRCS coro_test.cpp
)
alaya_cc_target(
  search_test
  GTEST
  SRCS search_test.cpp
)
alaya_cc_target(
  update_test
  GTEST
  SRCS update_test.cpp
)
alaya_cc_target(
  mutex_test
  GTEST
  SRCS mutex_test.cpp
)
alaya_cc_target(
  scheduler_test
  GTEST
  SRCS scheduler_test.cpp
)
alaya_cc_target(
  task_queue_test
  GTEST
  SRCS task_queue_test.cpp
)
alaya_cc_target(
  worker_test
  GTEST
  SRCS worker_test.cpp
)

alaya_add_test(NAME executor_test_coro TARGET coro_test)
# search_test bundles several suites; register them separately so ctest can schedule and report them independently. They
# read data files relative to the build dir, hence the explicit working directory.
alaya_add_test(
  NAME executor_test_search_graph
  TARGET search_test
  FILTER SearchTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
alaya_add_test(
  NAME executor_test_search_hybrid
  TARGET search_test
  FILTER HybridSearchTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
alaya_add_test(
  NAME executor_test_search_rabitq_graph_job
  TARGET search_test
  FILTER RaBitQGraphSearchJobTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
alaya_add_test(
  NAME executor_test_search_rabitq_hybrid
  TARGET search_test
  FILTER RaBitQHybridSearchTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
# Pure unit suites bundled in search_test: no external data files, fast enough for the coverage job. Register each
# separately and tag it "unit" so ctest and the C++ coverage script (which selects
# unit|storage|recovery|simd|space|utils) schedule and report them.
alaya_add_test(
  NAME executor_test_search_blocked_bitset_id_mask
  TARGET search_test
  FILTER BlockedBitsetIdMaskTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  LABELS unit
)
alaya_add_test(
  NAME executor_test_search_hybrid_planner
  TARGET search_test
  FILTER HybridSearchPlannerTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  LABELS unit
)
alaya_add_test(
  NAME executor_test_search_legacy_graph_backend
  TARGET search_test
  FILTER LegacyGraphSearchBackendTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  LABELS unit
)
alaya_add_test(
  NAME executor_test_search_graph_job_unit
  TARGET search_test
  FILTER GraphSearchJobUnitTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  LABELS unit
)
alaya_add_test(
  NAME executor_test_search_hybrid_job_unit
  TARGET search_test
  FILTER GraphHybridSearchJobUnitTest.*
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  LABELS unit
)
alaya_add_test(NAME executor_test_update TARGET update_test)
alaya_add_test(NAME executor_test_mutex TARGET mutex_test)
alaya_add_test(NAME executor_test_scheduler TARGET scheduler_test)
alaya_add_test(NAME executor_test_task_queue TARGET task_queue_test)
alaya_add_test(NAME executor_test_worker TARGET worker_test)
