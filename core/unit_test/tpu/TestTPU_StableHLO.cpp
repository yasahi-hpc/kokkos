// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>

namespace {

std::string make_axpy_mlir(int64_t n) {
  std::ostringstream oss;
  oss << "module @kokkos_tpu_axpy {\n"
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

std::string make_reduce_sum_mlir(int64_t n) {
  std::ostringstream oss;
  oss << "module @kokkos_tpu_reduce_sum {\n"
      << "  func.func public @main(%arg0: tensor<" << n
      << "xf32>) -> tensor<f32> {\n"
      << "    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>\n"
      << "    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add "
         "across dimensions = [0] : (tensor<"
      << n << "xf32>, tensor<f32>) -> tensor<f32>\n"
      << "    return %0 : tensor<f32>\n"
      << "  }\n"
      << "}\n";
  return oss.str();
}

TEST(tpu_stablehlo, axpy_matches_serial_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;

  for (int64_t n : {int64_t{1}, int64_t{137}, int64_t{65536}}) {
    float alpha = 2.5f;

    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
    Kokkos::View<float*, Kokkos::HostSpace> h_ref("h_ref", n);
    for (int64_t i = 0; i < n; ++i) {
      h_x(i) = static_cast<float>((i % 97) - 48) * 0.125f;
      h_y(i) = static_cast<float>((i % 53) - 26) * 0.5f;
    }

    // Reference computation on Kokkos::Serial
    Kokkos::parallel_for(
        "serial_axpy", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
        [=](int64_t i) { h_ref(i) = alpha * h_x(i) + h_y(i); });

    // TPU views + StableHLO execution
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);

    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, make_axpy_mlir(n),
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, /*is_host=*/true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_out.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });

    auto h_out = Kokkos::create_mirror_view(d_out);
    Kokkos::deep_copy(h_out, d_out);

    for (int64_t i = 0; i < n; ++i) {
      ASSERT_NEAR(h_out(i), h_ref(i), 1e-5f) << "n=" << n << " i=" << i;
    }
  }
}

TEST(tpu_stablehlo, reduce_sum_matches_serial_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;

  for (int64_t n : {int64_t{1}, int64_t{137}, int64_t{65536}}) {
    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    for (int64_t i = 0; i < n; ++i) {
      h_x(i) = static_cast<float>((i % 31) - 15) * 0.25f;
    }

    float ref_sum = 0.0f;
    Kokkos::parallel_reduce(
        "serial_reduce_sum", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
        [=](int64_t i, float& lsum) { lsum += h_x(i); }, ref_sum);

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::deep_copy(d_x, h_x);

    float tpu_sum = 0.0f;
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, make_reduce_sum_mlir(n),
        {
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {&tpu_sum, Kokkos::Experimental::TPUDtype::F32, {}, true},
        });

    const float tol = std::max(1e-4f, std::fabs(ref_sum) * 1e-4f);
    EXPECT_NEAR(tpu_sum, ref_sum, tol) << "n=" << n;
  }
}

TEST(tpu_stablehlo, chained_ops_zero_host_roundtrips) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t baseline_buffers = internal->live_pjrt_buffer_count();

  constexpr int64_t n = 4096;
  float alpha         = 2.0f;
  float beta          = -0.5f;

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = static_cast<float>((i % 41) - 20) * 0.25f;
    h_y(i) = static_cast<float>((i % 29) - 14) * 0.5f;
  }

  float ref_sum = 0.0f;
  Kokkos::View<float*, Kokkos::HostSpace> h_ref_out("h_ref_out", n);
  Kokkos::parallel_reduce(
      "serial_chain", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
      [=](int64_t i, float& lsum) {
        const float tmp = alpha * h_x(i) + h_y(i);
        const float out = beta * tmp + h_y(i);
        h_ref_out(i)    = out;
        lsum += out;
      },
      ref_sum);

  {
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_tmp(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_tmp"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);

    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    const std::string axpy_mlir = make_axpy_mlir(n);
    const std::string sum_mlir  = make_reduce_sum_mlir(n);

    // op1: d_tmp = alpha * d_x + d_y (promotes d_x, d_y; attaches d_tmp directly)
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, axpy_mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_tmp.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });

    // op2: d_out = beta * d_tmp + d_y — must have ZERO D2H transfers and
    // ONLY 1 H2D transfer (the host scalar `beta`), with 2 resident hits!
    internal->reset_transfer_stats();
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, axpy_mlir,
        {
            {&beta, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_tmp.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_out.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_EQ(internal->host_to_device_transfer_count(), 1u);
    EXPECT_EQ(internal->typed_resident_hit_count(), 2u);

    // op3: sum = reduce_sum(d_out) — ZERO H2D transfers, 1 D2H (scalar sum),
    // 1 resident hit!
    internal->reset_transfer_stats();
    float tpu_sum = 0.0f;
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, sum_mlir,
        {
            {d_out.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {&tpu_sum, Kokkos::Experimental::TPUDtype::F32, {}, true},
        });
    EXPECT_EQ(internal->host_to_device_transfer_count(), 0u);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 1u);
    EXPECT_EQ(internal->typed_resident_hit_count(), 1u);

    const float tol = std::max(1e-4f, std::fabs(ref_sum) * 1e-4f);
    EXPECT_NEAR(tpu_sum, ref_sum, tol);

    // Direct full-View D2H readback should read from resident typed buffer in
    // 1 D2H transfer and 0 H2D transfers.
    internal->reset_transfer_stats();
    auto h_out = Kokkos::create_mirror_view(d_out);
    Kokkos::deep_copy(h_out, d_out);
    EXPECT_EQ(internal->host_to_device_transfer_count(), 0u);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 1u);
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_NEAR(h_out(i), h_ref_out(i), 1e-5f) << "i=" << i;
    }

    // Subview D2H readback from a typed-resident dirty View must lazily sync
    // and return exact interior elements.
    auto d_sub = Kokkos::subview(d_out, Kokkos::make_pair(int64_t{17}, int64_t{81}));
    Kokkos::View<float*, Kokkos::HostSpace> h_sub("h_sub", 64);
    Kokkos::deep_copy(h_sub, d_sub);
    for (int64_t i = 0; i < 64; ++i) {
      ASSERT_NEAR(h_sub(i), h_ref_out(i + 17), 1e-5f) << "sub i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(internal->live_pjrt_buffer_count(), baseline_buffers);
}

TEST(tpu_stablehlo, in_place_update_and_h2d_coherence) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  constexpr int64_t n = 256;
  const std::string axpy_mlir = make_axpy_mlir(n);

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = 1.5f;
    h_y(i) = static_cast<float>(i);
  }

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
  Kokkos::deep_copy(d_x, h_x);
  Kokkos::deep_copy(d_y, h_y);

  // Warm up (promotes d_x and d_y) and run 10 in-place steps: d_y = 2*d_x + d_y.
  float alpha = 2.0f;
  for (int step = 0; step < 10; ++step) {
    if (step == 1) {
      internal->reset_transfer_stats();
    }
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, axpy_mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
  }
  EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
  EXPECT_EQ(internal->typed_resident_hit_count(), 18u);

  auto h_out = Kokkos::create_mirror_view(d_y);
  Kokkos::deep_copy(h_out, d_y);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_NEAR(h_out(i), static_cast<float>(i) + 30.0f, 1e-4f) << "i=" << i;
  }

  // Overwrite resident d_y via Kokkos::deep_copy and verify coherence.
  for (int64_t i = 0; i < n; ++i) {
    h_y(i) = -static_cast<float>(i);
  }
  Kokkos::deep_copy(d_y, h_y);
  Kokkos::Experimental::tpu_execute_stablehlo(
      tpu, axpy_mlir,
      {
          {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
          {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
          {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
      },
      {
          {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
      });
  Kokkos::deep_copy(h_out, d_y);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_NEAR(h_out(i), -static_cast<float>(i) + 3.0f, 1e-4f) << "i=" << i;
  }
}

TEST(tpu_stablehlo, hundred_iteration_cached_exec_no_hbm_leak) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  constexpr int64_t n = 4096;
  const std::string mlir = make_axpy_mlir(n);
  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t baseline_buffers = internal->live_pjrt_buffer_count();

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_out("h_out", n);
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = 1.0f;
    h_y(i) = static_cast<float>(i);
  }

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);
  Kokkos::deep_copy(d_x, h_x);
  Kokkos::deep_copy(d_y, h_y);

  size_t cache_after_first = 0;
  for (int iter = 0; iter < 100; ++iter) {
    if (iter == 1) {
      internal->reset_transfer_stats();
    }
    float alpha = static_cast<float>(iter + 1);
    Kokkos::Experimental::tpu_execute_stablehlo(
        tpu, mlir,
        {
            {&alpha, Kokkos::Experimental::TPUDtype::F32, {}, true},
            {d_x.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
            {d_y.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        },
        {
            {d_out.data(), Kokkos::Experimental::TPUDtype::F32, {n}, false},
        });
    if (iter == 0) {
      cache_after_first = internal->cached_executable_count();
    }
  }

  EXPECT_EQ(internal->cached_executable_count(), cache_after_first);
  // Across iterations 1..99: 0 D2H transfers, only 99 scalar H2D transfers,
  // and 198 resident hits (99 * {d_x, d_y}).
  EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
  EXPECT_EQ(internal->host_to_device_transfer_count(), 99u);
  EXPECT_EQ(internal->typed_resident_hit_count(), 198u);

  Kokkos::deep_copy(h_out, d_out);
  EXPECT_FLOAT_EQ(h_out(0), 100.0f);
  EXPECT_FLOAT_EQ(h_out(n - 1), 100.0f + static_cast<float>(n - 1));

  d_x   = {};
  d_y   = {};
  d_out = {};
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(internal->live_pjrt_buffer_count(), baseline_buffers);
}

}  // namespace
