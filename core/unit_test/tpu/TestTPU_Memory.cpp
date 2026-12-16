// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <numeric>
#include <vector>

namespace {

TEST(tpu_memory, untracked_alloc_copy_zero_dealloc) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Experimental::TPUSpace space;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  // Zero-byte allocation should return nullptr and not leak.
  EXPECT_EQ(space.allocate(0), nullptr);
  space.deallocate(nullptr, 0);
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);

  constexpr size_t N     = 257;
  constexpr size_t bytes = N * sizeof(uint32_t);
  std::vector<uint32_t> h_src(N);
  std::iota(h_src.begin(), h_src.end(), 1000u);
  std::vector<uint32_t> h_dst(N, 0u);

  void* d_a = space.allocate("tpu_raw_a", bytes);
  void* d_b = space.allocate("tpu_raw_b", bytes);
  ASSERT_NE(d_a, nullptr);
  ASSERT_NE(d_b, nullptr);
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs + 2);

  Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                         Kokkos::Experimental::TPU>(tpu, d_a, h_src.data(),
                                                    bytes);
  Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPU>(tpu, d_b, d_a, bytes);
  Kokkos::Impl::DeepCopy<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPU>(tpu, h_dst.data(), d_b,
                                                    bytes);
  EXPECT_EQ(h_dst, h_src);

  // Partial ZeroMemset on interior slice [10, 50).
  constexpr size_t off_elems = 10;
  constexpr size_t cnt_elems = 40;
  Kokkos::Impl::ZeroMemset<Kokkos::Experimental::TPU>(
      tpu, static_cast<uint8_t*>(d_b) + off_elems * sizeof(uint32_t),
      cnt_elems * sizeof(uint32_t));
  Kokkos::Impl::DeepCopy<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPU>(tpu, h_dst.data(), d_b,
                                                    bytes);
  for (size_t i = 0; i < N; ++i) {
    const uint32_t expected =
        (i >= off_elems && i < off_elems + cnt_elems) ? 0u : h_src[i];
    EXPECT_EQ(h_dst[i], expected) << "at index " << i;
  }

  space.deallocate("tpu_raw_b", d_b, bytes);
  space.deallocate("tpu_raw_a", d_a, bytes);
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_memory, view_zero_init_and_roundtrip_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  for (size_t n : {size_t{0}, size_t{1}, size_t{137}, size_t{65536}}) {
    {
      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_v("d_v", n);
      auto h_v = Kokkos::create_mirror_view(d_v);

      // Default View construction uses ZeroMemset<TPU>.
      Kokkos::deep_copy(h_v, d_v);
      for (size_t i = 0; i < n; ++i) {
        ASSERT_FLOAT_EQ(h_v(i), 0.0f) << "n=" << n << " i=" << i;
      }

      // Fill on host, copy Host -> TPU -> TPU_2 -> Host.
      for (size_t i = 0; i < n; ++i) {
        h_v(i) = static_cast<float>(i) * 0.25f - 3.5f;
      }
      Kokkos::deep_copy(d_v, h_v);

      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_v2(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_v2"), n);
      Kokkos::deep_copy(d_v2, d_v);

      auto h_out = Kokkos::create_mirror_view(d_v2);
      Kokkos::deep_copy(h_out, d_v2);
      for (size_t i = 0; i < n; ++i) {
        ASSERT_FLOAT_EQ(h_out(i), h_v(i)) << "n=" << n << " i=" << i;
      }
    }
    EXPECT_EQ(internal->live_allocation_count(), baseline_allocs)
        << "leak detected for n=" << n;
  }
}

TEST(tpu_memory, view_subview_partial_deep_copy) {
  constexpr size_t N = 200;
  Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_v("d_sub_test", N);
  auto h_v = Kokkos::create_mirror_view(d_v);
  for (size_t i = 0; i < N; ++i) {
    h_v(i) = static_cast<int32_t>(i * 7 + 3);
  }
  Kokkos::deep_copy(d_v, h_v);

  auto d_sub = Kokkos::subview(d_v, Kokkos::make_pair(size_t{31}, size_t{95}));
  Kokkos::View<int32_t*, Kokkos::HostSpace> h_patch("h_patch", 64);
  for (size_t i = 0; i < 64; ++i) {
    h_patch(i) = -static_cast<int32_t>(i + 1);
  }
  Kokkos::deep_copy(d_sub, h_patch);

  auto h_check = Kokkos::create_mirror_view(d_v);
  Kokkos::deep_copy(h_check, d_v);
  for (size_t i = 0; i < N; ++i) {
    const int32_t expected = (i >= 31 && i < 95)
                                 ? -static_cast<int32_t>(i - 31 + 1)
                                 : static_cast<int32_t>(i * 7 + 3);
    EXPECT_EQ(h_check(i), expected) << "at index " << i;
  }
}

TEST(tpu_memory, hundred_iteration_no_hbm_leak) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  constexpr size_t N = 16384;
  Kokkos::View<float*, Kokkos::HostSpace> h_in("h_in", N);
  Kokkos::View<float*, Kokkos::HostSpace> h_out("h_out", N);

  for (int iter = 0; iter < 100; ++iter) {
    h_in(0)     = static_cast<float>(iter);
    h_in(N - 1) = static_cast<float>(iter * 2 + 1);

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_tmp(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_tmp"), N);
    Kokkos::deep_copy(d_tmp, h_in);
    Kokkos::deep_copy(h_out, d_tmp);

    ASSERT_FLOAT_EQ(h_out(0), h_in(0)) << "iter=" << iter;
    ASSERT_FLOAT_EQ(h_out(N - 1), h_in(N - 1)) << "iter=" << iter;
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_memory, view_fill_scalar_types_and_ranks) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    // 0D View fill: non-zero, zero (ZeroMemset), and non-zero again.
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_0d("d_0d");
    float h_0d = 0.0f;
    Kokkos::deep_copy(d_0d, 42.5f);
    Kokkos::deep_copy(h_0d, d_0d);
    EXPECT_FLOAT_EQ(h_0d, 42.5f);

    Kokkos::deep_copy(d_0d, 0.0f);
    Kokkos::deep_copy(h_0d, d_0d);
    EXPECT_FLOAT_EQ(h_0d, 0.0f);

    Kokkos::deep_copy(d_0d, -13.25f);
    Kokkos::deep_copy(h_0d, d_0d);
    EXPECT_FLOAT_EQ(h_0d, -13.25f);

    // 1D edge sizes (float -> StableHLO broadcast_in_dim).
    for (size_t n : {size_t{0}, size_t{1}, size_t{137}, size_t{65536}}) {
      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_f(
          Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_f"), n);
      Kokkos::deep_copy(d_f, 3.75f);
      auto h_f = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_f);
      for (size_t i = 0; i < n; ++i) {
        ASSERT_FLOAT_EQ(h_f(i), 3.75f) << "n=" << n << " i=" << i;
      }
      Kokkos::deep_copy(d_f, 0.0f);
      Kokkos::deep_copy(h_f, d_f);
      for (size_t i = 0; i < n; ++i) {
        ASSERT_FLOAT_EQ(h_f(i), 0.0f) << "n=" << n << " i=" << i;
      }
    }

    // 1D double, int32_t, int64_t (StableHLO path) and uint16_t (POD fallback).
    constexpr size_t M = 128;
    {
      Kokkos::View<double*, Kokkos::Experimental::TPUSpace> d_d("d_d", M);
      Kokkos::deep_copy(d_d, -1234.56789);
      auto h_d = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_d);
      for (size_t i = 0; i < M; ++i) {
        ASSERT_DOUBLE_EQ(h_d(i), -1234.56789) << "i=" << i;
      }
    }
    {
      Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_i32("d_i32", M);
      Kokkos::deep_copy(d_i32, int32_t{-987654});
      auto h_i32 =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_i32);
      for (size_t i = 0; i < M; ++i) {
        ASSERT_EQ(h_i32(i), -987654) << "i=" << i;
      }
    }
    {
      Kokkos::View<int64_t*, Kokkos::Experimental::TPUSpace> d_i64("d_i64", M);
      const int64_t big_val = int64_t{1234567890123LL};
      Kokkos::deep_copy(d_i64, big_val);
      auto h_i64 =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_i64);
      for (size_t i = 0; i < M; ++i) {
        ASSERT_EQ(h_i64(i), big_val) << "i=" << i;
      }
    }
    {
      Kokkos::View<uint16_t*, Kokkos::Experimental::TPUSpace> d_u16("d_u16", M);
      Kokkos::deep_copy(d_u16, uint16_t{0xBEEF});
      auto h_u16 =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_u16);
      for (size_t i = 0; i < M; ++i) {
        ASSERT_EQ(h_u16(i), uint16_t{0xBEEF}) << "i=" << i;
      }
    }

    // 2D and 3D contiguous Views.
    {
      Kokkos::View<float**, Kokkos::Experimental::TPUSpace> d_2d("d_2d", 17,
                                                                 23);
      Kokkos::deep_copy(d_2d, 6.25f);
      auto h_2d =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_2d);
      for (size_t i = 0; i < 17; ++i) {
        for (size_t j = 0; j < 23; ++j) {
          ASSERT_FLOAT_EQ(h_2d(i, j), 6.25f) << "(" << i << "," << j << ")";
        }
      }
    }
    {
      Kokkos::View<int32_t***, Kokkos::Experimental::TPUSpace> d_3d("d_3d", 5,
                                                                    7, 11);
      Kokkos::deep_copy(d_3d, int32_t{77});
      auto h_3d =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_3d);
      for (size_t i = 0; i < 5; ++i) {
        for (size_t j = 0; j < 7; ++j) {
          for (size_t k = 0; k < 11; ++k) {
            ASSERT_EQ(h_3d(i, j, k), 77)
                << "(" << i << "," << j << "," << k << ")";
          }
        }
      }
    }

    // Contiguous subview fill preserves surrounding elements.
    {
      constexpr size_t N = 160;
      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_full("d_full", N);
      Kokkos::deep_copy(d_full, 1.5f);
      auto d_sub =
          Kokkos::subview(d_full, Kokkos::make_pair(size_t{20}, size_t{84}));
      Kokkos::deep_copy(d_sub, -9.25f);

      auto h_full =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_full);
      for (size_t i = 0; i < N; ++i) {
        const float expected = (i >= 20 && i < 84) ? -9.25f : 1.5f;
        ASSERT_FLOAT_EQ(h_full(i), expected) << "at index " << i;
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_memory, view_fill_chained_with_parallel_for_and_reduce) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 1024;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), N);
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_sum(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_sum"));

    auto tx = Kokkos::Experimental::tpu_view(d_x);
    auto ty = Kokkos::Experimental::tpu_view(d_y);

    internal->reset_transfer_stats();

    // Async scalar fill -> parallel_for -> parallel_reduce into device scalar.
    Kokkos::deep_copy(tpu, d_x, 3.5f);
    Kokkos::parallel_for(
        "tpu_scale_shift", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) { ty(i) = 2.0f * tx(i) + 1.0f; });
    Kokkos::parallel_reduce(
        "tpu_sum_y", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) { acc += ty(i); }, d_sum);

    // Zero D2H transfers occurred during the chained device pipeline, and
    // both d_x (produced by ViewFill) and d_y (produced by parallel_for)
    // remained resident on-device as typed PJRT_Buffer*s.
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 2u);

    const size_t execs_after_first = internal->cached_executable_count();

    float h_sum = 0.0f;
    Kokkos::deep_copy(tpu, h_sum, d_sum);
    tpu.fence();
    EXPECT_NEAR(h_sum, static_cast<float>(N) * 8.0f, 1e-2f);

    // Re-running with a different scalar value hits the cached executable.
    Kokkos::deep_copy(tpu, d_x, -2.25f);
    Kokkos::parallel_for(
        "tpu_scale_shift_2",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) { ty(i) = 2.0f * tx(i) + 1.0f; });
    Kokkos::parallel_reduce(
        "tpu_sum_y_2",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) { acc += ty(i); }, d_sum);

    EXPECT_EQ(internal->cached_executable_count(), execs_after_first);

    Kokkos::deep_copy(tpu, h_sum, d_sum);
    tpu.fence();
    EXPECT_NEAR(h_sum, static_cast<float>(N) * (-3.5f), 1e-2f);
    EXPECT_EQ(internal->pending_event_count(), 0u);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_memory, view_copy_layout_transpose_and_convert_zero_d2h) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    // 2D LayoutRight <-> LayoutLeft on-device StableHLO transpose (0 D2H).
    constexpr size_t M = 13;
    constexpr size_t N = 19;
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_right("d_right", M, N);
    Kokkos::View<float**, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d_left("d_left", M, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_back("d_back", M, N);

    auto h_right = Kokkos::create_mirror_view(d_right);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        h_right(i, j) = static_cast<float>(i * 100 + j) + 0.5f;
      }
    }
    Kokkos::deep_copy(d_right, h_right);

    // First transpose promotes host-uploaded U8 d_right to typed F32[13, 19]
    // once; subsequent chained transposes stay 100% resident with 0 D2H.
    Kokkos::deep_copy(tpu, d_left, d_right);
    internal->reset_transfer_stats();
    Kokkos::deep_copy(tpu, d_back, d_left);
    Kokkos::deep_copy(tpu, d_left, d_back);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 2u);

    auto h_left =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_left);
    auto h_back =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_back);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        ASSERT_FLOAT_EQ(h_left(i, j), h_right(i, j))
            << "(" << i << "," << j << ")";
        ASSERT_FLOAT_EQ(h_back(i, j), h_right(i, j))
            << "(" << i << "," << j << ")";
      }
    }

    // 3D LayoutRight -> LayoutLeft on-device transpose (double).
    constexpr size_t D0 = 5, D1 = 7, D2 = 11;
    Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d3_r("d3_r", D0, D1, D2);
    Kokkos::View<double***, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d3_l("d3_l", D0, D1, D2);
    auto h3_r = Kokkos::create_mirror_view(d3_r);
    for (size_t i = 0; i < D0; ++i) {
      for (size_t j = 0; j < D1; ++j) {
        for (size_t k = 0; k < D2; ++k) {
          h3_r(i, j, k) = static_cast<double>(i * 1000 + j * 100 + k) * 0.25;
        }
      }
    }
    Kokkos::deep_copy(d3_r, h3_r);

    Kokkos::deep_copy(tpu, d3_l, d3_r);
    internal->reset_transfer_stats();
    Kokkos::deep_copy(tpu, d3_r, d3_l);
    Kokkos::deep_copy(tpu, d3_l, d3_r);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 2u);

    auto h3_l = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d3_l);
    for (size_t i = 0; i < D0; ++i) {
      for (size_t j = 0; j < D1; ++j) {
        for (size_t k = 0; k < D2; ++k) {
          ASSERT_DOUBLE_EQ(h3_l(i, j, k), h3_r(i, j, k))
              << "(" << i << "," << j << "," << k << ")";
        }
      }
    }

    // Mixed-dtype LayoutRight -> LayoutLeft (int32_t -> float) via convert +
    // transpose on TPU HBM (0 D2H).
    Kokkos::View<int32_t**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_i32("d_i32", M, N);
    Kokkos::View<float**, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d_f32("d_f32", M, N);
    auto h_i32 = Kokkos::create_mirror_view(d_i32);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        h_i32(i, j) = static_cast<int32_t>(i * 17 - j * 3);
      }
    }
    Kokkos::deep_copy(d_i32, h_i32);

    Kokkos::deep_copy(tpu, d_f32, d_i32);
    internal->reset_transfer_stats();
    Kokkos::deep_copy(tpu, d_f32, d_i32);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 1u);

    auto h_f32 =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_f32);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        ASSERT_FLOAT_EQ(h_f32(i, j), static_cast<float>(h_i32(i, j)))
            << "(" << i << "," << j << ")";
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_memory, view_copy_and_fill_strided_subviews) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr size_t R = 10;
    constexpr size_t C = 12;
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_mat("d_mat", R, C);
    auto h_mat = Kokkos::create_mirror_view(d_mat);
    for (size_t i = 0; i < R; ++i) {
      for (size_t j = 0; j < C; ++j) {
        h_mat(i, j) = static_cast<float>(i * 100 + j);
      }
    }
    Kokkos::deep_copy(d_mat, h_mat);

    // 1) Strided 1D column fill: deep_copy(col3, -7.5f).
    auto d_col3 = Kokkos::subview(d_mat, Kokkos::ALL, size_t{3});
    Kokkos::deep_copy(d_col3, -7.5f);

    // 2) Strided 1D -> contiguous 1D ViewCopy.
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_extracted("d_ext",
                                                                     R);
    Kokkos::deep_copy(d_extracted, d_col3);
    auto h_extracted =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_extracted);
    for (size_t i = 0; i < R; ++i) {
      ASSERT_FLOAT_EQ(h_extracted(i), -7.5f) << "i=" << i;
    }

    // 3) Strided 1D -> strided 1D ViewCopy (col 1 -> col 7).
    auto d_col1 = Kokkos::subview(d_mat, Kokkos::ALL, size_t{1});
    auto d_col7 = Kokkos::subview(d_mat, Kokkos::ALL, size_t{7});
    Kokkos::deep_copy(d_col7, d_col1);

    // 4) Strided 2D interior tile fill & copy into contiguous 2D View.
    auto d_tile = Kokkos::subview(d_mat, Kokkos::make_pair(size_t{2}, size_t{6}),
                                  Kokkos::make_pair(size_t{4}, size_t{7}));
    Kokkos::deep_copy(d_tile, 99.25f);

    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_tile_copy("d_tile_copy", 4, 3);
    Kokkos::deep_copy(d_tile_copy, d_tile);
    auto h_tile_copy =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_tile_copy);
    for (size_t i = 0; i < 4; ++i) {
      for (size_t j = 0; j < 3; ++j) {
        ASSERT_FLOAT_EQ(h_tile_copy(i, j), 99.25f);
      }
    }

    // Verify full matrix preserves every untouched element.
    auto h_check =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_mat);
    for (size_t i = 0; i < R; ++i) {
      for (size_t j = 0; j < C; ++j) {
        float expected = static_cast<float>(i * 100 + j);
        if (j == 3) {
          expected = -7.5f;
        } else if (j == 7) {
          expected = static_cast<float>(i * 100 + 1);
        } else if (i >= 2 && i < 6 && j >= 4 && j < 7) {
          expected = 99.25f;
        }
        ASSERT_FLOAT_EQ(h_check(i, j), expected)
            << "(" << i << "," << j << ")";
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
