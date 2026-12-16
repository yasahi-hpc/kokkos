// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <sstream>
#include <string>
#include <type_traits>

namespace {

TEST(tpu, compile_time_traits) {
  using Exec = Kokkos::Experimental::TPU;
  using Mem  = Kokkos::Experimental::TPUSpace;

  static_assert(Kokkos::is_execution_space_v<Exec>);
  static_assert(Kokkos::is_memory_space_v<Mem>);
  static_assert(std::is_same_v<Kokkos::DefaultExecutionSpace, Exec>);
  static_assert(std::is_same_v<Kokkos::DefaultMemorySpace, Mem>);
  static_assert(std::is_same_v<Exec::memory_space, Mem>);
  static_assert(std::is_same_v<Mem::execution_space, Exec>);
  static_assert(sizeof(Exec) <= 2 * sizeof(void*));
  static_assert(!Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible);
  static_assert(!Kokkos::SpaceAccessibility<Mem, Kokkos::HostSpace>::accessible);
  static_assert(Kokkos::SpaceAccessibility<Mem, Mem>::accessible);
  static_assert(Kokkos::SpaceAccessibility<Mem, Mem>::assignable);
  static_assert(!Kokkos::has_shared_space);
  static_assert(!Kokkos::has_shared_host_pinned_space);

  EXPECT_STREQ(Exec::name(), "TPU");
  EXPECT_STREQ(Mem::name(), "TPUSpace");
}

TEST(tpu, initialize_query_fence_finalize) {
  Kokkos::ScopeGuard guard;

  ASSERT_TRUE(Kokkos::is_initialized());

  Kokkos::Experimental::TPU tpu;
  Kokkos::Experimental::TPU tpu_copy(tpu);
  EXPECT_EQ(tpu, tpu_copy);
  EXPECT_FALSE(tpu != tpu_copy);

  EXPECT_GE(Kokkos::num_devices(), 1);
  EXPECT_EQ(Kokkos::device_id(), 0);
  EXPECT_EQ(tpu.tpu_device(), 0);
  EXPECT_GT(tpu.concurrency(), 0);

  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  EXPECT_NE(internal->pjrt_api(), nullptr);
  EXPECT_NE(internal->pjrt_client(), nullptr);
  EXPECT_NE(internal->pjrt_device(), nullptr);
  EXPECT_EQ(internal->platform_name(), "tpu");
  EXPECT_FALSE(internal->device_kind().empty());

  std::ostringstream oss;
  tpu.print_configuration(oss, /*verbose=*/true);
  const std::string cfg = oss.str();
  std::cout << cfg << std::flush;
  EXPECT_NE(cfg.find("KOKKOS_ENABLE_TPU"), std::string::npos);
  EXPECT_NE(cfg.find("PJRT platform"), std::string::npos);
  EXPECT_NE(cfg.find("tpu"), std::string::npos);

  tpu.fence("TestTPU_Init::instance_fence");
  Kokkos::fence("TestTPU_Init::global_fence");
}

}  // namespace
