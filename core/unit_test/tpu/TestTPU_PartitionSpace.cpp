// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string make_axpy_mlir(int64_t n) {
  std::ostringstream oss;
  oss << "module @kokkos_tpu_partition_axpy {\n"
      << "  func.func public @main(%arg0: tensor<f32>, %arg1: tensor<" << n
      << "xf32>, %arg2: tensor<" << n << "xf32>) -> tensor<" << n << "xf32> {\n"
      << "    %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) "
         "-> tensor<"
      << n << "xf32>\n"
      << "    %1 = stablehlo.multiply %0, %arg1 : tensor<" << n << "xf32>\n"
      << "    %2 = stablehlo.add %1, %arg2 : tensor<" << n << "xf32>\n"
      << "    return %2 : tensor<" << n << "xf32>\n"
      << "  }\n"
      << "}\n";
  return oss.str();
}

TEST(tpu_partition, distinct_instances_share_pjrt_runtime) {
  Kokkos::Experimental::TPU default_tpu;

  auto [tpu1, tpu2] = Kokkos::Experimental::partition_space(default_tpu, 1, 1);

  EXPECT_NE(tpu1, tpu2);
  EXPECT_NE(tpu1, default_tpu);
  EXPECT_NE(tpu2, default_tpu);
  EXPECT_NE(tpu1.impl_instance_id(), tpu2.impl_instance_id());
  EXPECT_NE(tpu1.impl_instance_id(), default_tpu.impl_instance_id());

  // Copy semantics preserve instance identity.
  Kokkos::Experimental::TPU tpu1_copy(tpu1);
  EXPECT_EQ(tpu1, tpu1_copy);
  EXPECT_EQ(tpu1.impl_instance_id(), tpu1_copy.impl_instance_id());

  // Partitioned instances share the underlying PJRT client and device.
  auto* def_int = default_tpu.impl_internal_space_instance();
  auto* int1    = tpu1.impl_internal_space_instance();
  auto* int2    = tpu2.impl_internal_space_instance();
  ASSERT_NE(def_int, nullptr);
  ASSERT_NE(int1, nullptr);
  ASSERT_NE(int2, nullptr);
  EXPECT_EQ(int1->pjrt_client(), def_int->pjrt_client());
  EXPECT_EQ(int2->pjrt_client(), def_int->pjrt_client());
  EXPECT_EQ(int1->pjrt_device(), def_int->pjrt_device());
  EXPECT_EQ(int2->pjrt_device(), def_int->pjrt_device());
  EXPECT_EQ(tpu1.tpu_device(), default_tpu.tpu_device());
  EXPECT_EQ(tpu2.tpu_device(), default_tpu.tpu_device());

  // Vector weights overload.
  auto vec_instances = Kokkos::Experimental::partition_space(
      default_tpu, std::vector<int>{1, 2, 3});
  ASSERT_EQ(vec_instances.size(), 3u);
  EXPECT_NE(vec_instances[0], vec_instances[1]);
  EXPECT_NE(vec_instances[1], vec_instances[2]);
  EXPECT_NE(vec_instances[0], vec_instances[2]);
}

TEST(tpu_partition, independent_per_instance_fence_and_global_fence) {
  Kokkos::Experimental::TPU default_tpu;
  auto [tpu1, tpu2] = Kokkos::Experimental::partition_space(default_tpu, 1, 1);

  auto* def_int = default_tpu.impl_internal_space_instance();
  auto* int1    = tpu1.impl_internal_space_instance();
  auto* int2    = tpu2.impl_internal_space_instance();
  ASSERT_NE(def_int, nullptr);
  ASSERT_NE(int1, nullptr);
  ASSERT_NE(int2, nullptr);

  Kokkos::fence("partition_baseline");
  int1->reset_event_stats();
  int2->reset_event_stats();

  constexpr int64_t n    = 1024;
  const std::string mlir = make_axpy_mlir(n);

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  for (int64_t i = 0; i < n; ++i) h_x(i) = 1.0f;

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y1("d_y1", n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y2("d_y2", n);
  Kokkos::deep_copy(d_x, h_x);

  // Queue 3 async ops on tpu1 and 2 async ops on tpu2.
  float a1 = 2.0f;
  for (int k = 0; k < 3; ++k) {
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu1, mlir,
        {
            {&a1, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y1.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y1.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }

  float a2 = 5.0f;
  for (int k = 0; k < 2; ++k) {
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu2, mlir,
        {
            {&a2, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y2.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y2.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }

  EXPECT_EQ(def_int->pending_event_count(), 0u);
  EXPECT_EQ(int1->pending_event_count(), 3u);
  EXPECT_EQ(int2->pending_event_count(), 2u);

  // Fencing tpu1 must drain ONLY tpu1, leaving tpu2's queue untouched.
  tpu1.fence("fence_tpu1_only");
  EXPECT_EQ(int1->pending_event_count(), 0u);
  EXPECT_EQ(int1->drained_event_count(), 3u);
  EXPECT_EQ(int2->pending_event_count(), 2u);
  EXPECT_EQ(int2->drained_event_count(), 0u);

  // Global Kokkos::fence() must drain remaining pending events on tpu2.
  Kokkos::fence("global_fence_all_tpu_instances");
  EXPECT_EQ(int2->pending_event_count(), 0u);
  EXPECT_EQ(int2->drained_event_count(), 2u);

  auto h_y1 = Kokkos::create_mirror_view(d_y1);
  auto h_y2 = Kokkos::create_mirror_view(d_y2);
  Kokkos::deep_copy(h_y1, d_y1);
  Kokkos::deep_copy(h_y2, d_y2);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(h_y1(i), 6.0f) << "i=" << i;
    ASSERT_FLOAT_EQ(h_y2(i), 10.0f) << "i=" << i;
  }
}

TEST(tpu_partition, scoped_instance_destruction_preserves_runtime) {
  Kokkos::Experimental::TPU default_tpu;
  auto* def_int = default_tpu.impl_internal_space_instance();
  ASSERT_NE(def_int, nullptr);

  Kokkos::fence("scoped_baseline");
  const size_t baseline_allocs  = def_int->live_allocation_count();
  const size_t baseline_buffers = def_int->live_pjrt_buffer_count();

  constexpr int64_t n    = 512;
  const std::string mlir = make_axpy_mlir(n);

  {
    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    for (int64_t i = 0; i < n; ++i) h_x(i) = 3.0f;

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", n);
    Kokkos::deep_copy(d_x, h_x);

    {
      auto [temp_tpu] = Kokkos::Experimental::partition_space(default_tpu, 1);
      float alpha     = 2.0f;
      Kokkos::Experimental::tpu_execute_stablehlo(
          temp_tpu, mlir,
          {
              {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
              {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
              {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
          },
          {
              {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
          });
      EXPECT_EQ(temp_tpu.impl_internal_space_instance()->pending_event_count(),
                1u);
      // temp_tpu leaves scope without explicit fence(): destructor drains its
      // own pending event without destroying the shared PJRT_Client*.
    }

    // default_tpu must remain fully operational.
    float beta = 1.0f;
    Kokkos::Experimental::tpu_execute_stablehlo(
        default_tpu, mlir,
        {
            {&beta, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
    default_tpu.fence("post_scoped_partition");

    auto h_y = Kokkos::create_mirror_view(d_y);
    Kokkos::deep_copy(h_y, d_y);
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_FLOAT_EQ(h_y(i), 9.0f) << "i=" << i;
    }
  }

  EXPECT_EQ(def_int->pending_event_count(), 0u);
  EXPECT_EQ(def_int->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(def_int->live_pjrt_buffer_count(), baseline_buffers);
}

}  // namespace
