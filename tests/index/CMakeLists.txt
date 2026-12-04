# SPDX-FileCopyrightText: 2025 AlayaDB.AI
#
# SPDX-License-Identifier: AGPL-3.0-only

alaya_cc_target(
  fusion_graph_test
  GTEST
  SRCS fusion_graph_test.cpp
)
alaya_cc_target(
  graph_test
  GTEST
  SRCS graph_test.cpp
)
alaya_cc_target(
  hnsw_test
  GTEST
  SRCS hnsw_test.cpp
)
alaya_cc_target(
  nndescent_test
  GTEST
  SRCS nndescent_test.cpp
)
alaya_cc_target(
  nsg_test
  GTEST
  SRCS nsg_test.cpp
)
alaya_cc_target(
  rabitq_test
  GTEST
  SRCS rabitq_test.cpp
)
alaya_cc_target(
  rabitq_performance_test
  GTEST
  SRCS rabitq_performance_test.cpp
)
alaya_cc_target(rabitq_benchmark SRCS rabitq_benchmark.cpp)
# Built for CI coverage but not registered with ctest; run manually when profiling quantization hybrids.
alaya_cc_target(
  hybrid_quantization_performance_test
  GTEST
  SRCS hybrid_quantization_performance_test.cpp
)

alaya_add_test(
  NAME index_test_fusion_graph
  TARGET fusion_graph_test
  LABELS index
)
alaya_add_test(
  NAME index_test_graph
  TARGET graph_test
  LABELS index
)
alaya_add_test(
  NAME index_test_hnsw
  TARGET hnsw_test
  LABELS index
)
alaya_add_test(
  NAME index_test_nndescent
  TARGET nndescent_test
  LABELS index
)
alaya_add_test(
  NAME index_test_nsg
  TARGET nsg_test
  LABELS index
)
alaya_add_test(
  NAME index_test_rabitq
  TARGET rabitq_test
  LABELS index
)
alaya_add_test(
  NAME index_test_rabitq_performance
  TARGET rabitq_performance_test
  LABELS performance
)
