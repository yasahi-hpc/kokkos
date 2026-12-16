// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <sstream>
#include <string>

namespace {

std::string make_axpy_mlir(int64_t n) {
  std::ostringstream oss;
  oss << "module @kokkos_tpu_fence_axpy {\n"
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

TEST(tpu_fence, async_launch_and_instance_fence) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  tpu.fence("baseline_fence");
  EXPECT_EQ(internal->pending_event_count(), 0u);
  internal->reset_event_stats();

  constexpr int64_t n = 1024;
  const std::string mlir = make_axpy_mlir(n);

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = 1.0f;
    h_y(i) = static_cast<float>(i);
  }

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
  Kokkos::deep_copy(d_x, h_x);
  Kokkos::deep_copy(d_y, h_y);

  // Queue 5 asynchronous chained in-place ops without fencing.
  float alpha = 3.0f;
  for (int k = 0; k < 5; ++k) {
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }
  EXPECT_EQ(internal->pending_event_count(), 5u);

  tpu.fence("TestTPU_Fence::instance_fence");
  EXPECT_EQ(internal->pending_event_count(), 0u);
  EXPECT_EQ(internal->drained_event_count(), 5u);

  auto h_out = Kokkos::create_mirror_view(d_y);
  Kokkos::deep_copy(h_out, d_y);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(h_out(i), static_cast<float>(i) + 15.0f) << "i=" << i;
  }
}

TEST(tpu_fence, global_static_fence_drains_pending_events) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  Kokkos::fence("baseline_global_fence");
  internal->reset_event_stats();

  constexpr int64_t n = 512;
  const std::string mlir = make_axpy_mlir(n);

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  for (int64_t i = 0; i < n; ++i) h_x(i) = 2.0f;
  Kokkos::deep_copy(d_x, h_x);

  float alpha = 4.0f;
  for (int k = 0; k < 3; ++k) {
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }
  EXPECT_EQ(internal->pending_event_count(), 3u);

  // Kokkos::fence() invokes TPU::impl_static_fence().
  Kokkos::fence("TestTPU_Fence::global_fence");
  EXPECT_EQ(internal->pending_event_count(), 0u);
  EXPECT_EQ(internal->drained_event_count(), 3u);

  auto h_out = Kokkos::create_mirror_view(d_y);
  Kokkos::deep_copy(h_out, d_y);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(h_out(i), 24.0f) << "i=" << i;
  }
}

TEST(tpu_fence, deep_copy_drains_pending_events_before_readback) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  constexpr int64_t n = 256;
  const std::string mlir = make_axpy_mlir(n);

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  for (int64_t i = 0; i < n; ++i) h_x(i) = static_cast<float>(i + 1);

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", n);
  Kokkos::deep_copy(d_x, h_x);

  float alpha = 0.5f;
  for (int k = 0; k < 4; ++k) {
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }
  EXPECT_EQ(internal->pending_event_count(), 4u);

  // No explicit fence(): deep_copy must drain pending events before readback.
  auto h_out = Kokkos::create_mirror_view(d_y);
  Kokkos::deep_copy(h_out, d_y);
  EXPECT_EQ(internal->pending_event_count(), 0u);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_FLOAT_EQ(h_out(i), 2.0f * static_cast<float>(i + 1)) << "i=" << i;
  }
}

TEST(tpu_fence, async_burst_no_event_or_buffer_leak) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  tpu.fence("burst_baseline");
  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t baseline_buffers = internal->live_pjrt_buffer_count();

  constexpr int64_t n    = 4096;
  constexpr int kBursts  = 50;
  const std::string mlir = make_axpy_mlir(n);

  {
    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    for (int64_t i = 0; i < n; ++i) h_x(i) = 1.0f;

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", n);
    Kokkos::deep_copy(d_x, h_x);

    float alpha = 1.0f;
    for (int k = 0; k < kBursts; ++k) {
      Kokkos::Experimental::tpu_execute_stablehlo(
          tpu, mlir,
          {
              {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
              {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
              {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
          },
          {
              {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
          });
    }
    EXPECT_EQ(internal->pending_event_count(), static_cast<size_t>(kBursts));

    tpu.fence("burst_complete");
    EXPECT_EQ(internal->pending_event_count(), 0u);

    auto h_out = Kokkos::create_mirror_view(d_y);
    Kokkos::deep_copy(h_out, d_y);
    EXPECT_FLOAT_EQ(h_out(0), static_cast<float>(kBursts));
    EXPECT_FLOAT_EQ(h_out(n - 1), static_cast<float>(kBursts));
  }

  EXPECT_EQ(internal->pending_event_count(), 0u);
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(internal->live_pjrt_buffer_count(), baseline_buffers);
}

}  // namespace
