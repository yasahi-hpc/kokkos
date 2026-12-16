// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cstdint>

namespace {

struct MDTag3D {};

struct Tagged3DFunctor {
  Kokkos::Experimental::TPUViewRef<int32_t, 3> in;
  Kokkos::Experimental::TPUViewRef<int32_t, 3> out;

  template <class I, class J, class K>
  void operator()(MDTag3D const&, I i, J j, K k) const {
    out(i, j, k) = 2 * in(i, j, k) + Kokkos::Experimental::tpu_cast<int32_t>(i) +
                   10 * Kokkos::Experimental::tpu_cast<int32_t>(j) +
                   100 * Kokkos::Experimental::tpu_cast<int32_t>(k);
  }
};

TEST(tpu_mdrange, stencil_2d_five_point_preserves_halo_boundary) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t M = 18;
    constexpr int64_t N = 24;
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_a("d_a", M, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_b("d_b", M, N);

    auto h_a = Kokkos::create_mirror_view(d_a);
    auto h_b = Kokkos::create_mirror_view(d_b);
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        h_a(i, j) = static_cast<float>(i * 3 + j * 5) * 0.25f;
        h_b(i, j) = -77.5f;
      }
    }
    Kokkos::deep_copy(d_a, h_a);
    Kokkos::deep_copy(d_b, h_b);

    auto ta = Kokkos::Experimental::tpu_view(d_a);
    auto tb = Kokkos::Experimental::tpu_view(d_b);
    Kokkos::parallel_for(
        "tpu_2d_5pt_stencil",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {1, 1}, {M - 1, N - 1}),
        [=](auto i, auto j) {
          tb(i, j) = 0.25f * (ta(i - 1, j) + ta(i + 1, j) + ta(i, j - 1) +
                              ta(i, j + 1));
        });

    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_b);
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        if (i == 0 || i == M - 1 || j == 0 || j == N - 1) {
          ASSERT_FLOAT_EQ(h_out(i, j), -77.5f)
              << "halo disturbed at (" << i << "," << j << ")";
        } else {
          const float expected =
              0.25f * (h_a(i - 1, j) + h_a(i + 1, j) + h_a(i, j - 1) +
                       h_a(i, j + 1));
          ASSERT_NEAR(h_out(i, j), expected, 1e-4f)
              << "interior mismatch at (" << i << "," << j << ")";
        }
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_mdrange, outer_product_broadcast_transpose_and_layout_left) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t M = 14;
    constexpr int64_t N = 19;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", M);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", N);
    Kokkos::View<float**, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d_c("d_c", M, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_ct("d_ct", N, M);

    auto h_x = Kokkos::create_mirror_view(d_x);
    auto h_y = Kokkos::create_mirror_view(d_y);
    for (int64_t i = 0; i < M; ++i) h_x(i) = static_cast<float>(i + 1) * 0.5f;
    for (int64_t j = 0; j < N; ++j) h_y(j) = static_cast<float>(j - 5) * 0.25f;
    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    auto tx  = Kokkos::Experimental::tpu_view(d_x);
    auto ty  = Kokkos::Experimental::tpu_view(d_y);
    auto tc  = Kokkos::Experimental::tpu_view(d_c);
    auto tct = Kokkos::Experimental::tpu_view(d_ct);

    // 1D-into-2D broadcast + multi-axis iota into LayoutLeft 2D View.
    Kokkos::parallel_for(
        "tpu_2d_outer",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j) {
          tc(i, j) = tx(i) * ty(j) +
                     0.5f * Kokkos::Experimental::tpu_cast<float>(i) -
                     0.25f * Kokkos::Experimental::tpu_cast<float>(j);
        });

    // Transposed read from LayoutLeft d_c into LayoutRight d_ct (N x M).
    Kokkos::parallel_for(
        "tpu_2d_transpose_kernel",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {N, M}),
        [=](auto r, auto c) { tct(r, c) = tc(c, r); });

    auto h_c = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_c);
    auto h_ct =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ct);
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        const float expected = h_x(i) * h_y(j) + 0.5f * static_cast<float>(i) -
                               0.25f * static_cast<float>(j);
        ASSERT_NEAR(h_c(i, j), expected, 1e-4f)
            << "c(" << i << "," << j << ")";
        ASSERT_NEAR(h_ct(j, i), expected, 1e-4f)
            << "ct(" << j << "," << i << ")";
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_mdrange, parallel_for_3d_with_worktag) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t D0 = 6, D1 = 8, D2 = 10;
    Kokkos::View<int32_t***, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_in("d_in", D0, D1, D2);
    Kokkos::View<int32_t***, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_out("d_out", D0, D1, D2);

    auto h_in = Kokkos::create_mirror_view(d_in);
    for (int64_t i = 0; i < D0; ++i) {
      for (int64_t j = 0; j < D1; ++j) {
        for (int64_t k = 0; k < D2; ++k) {
          h_in(i, j, k) = static_cast<int32_t>(i * 7 - j * 3 + k);
        }
      }
    }
    Kokkos::deep_copy(d_in, h_in);

    Tagged3DFunctor functor{Kokkos::Experimental::tpu_view(d_in),
                            Kokkos::Experimental::tpu_view(d_out)};
    Kokkos::parallel_for(
        "tpu_3d_tagged",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<3>,
                              MDTag3D>(tpu, {0, 0, 0}, {D0, D1, D2}),
        functor);

    auto h_out =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);
    for (int64_t i = 0; i < D0; ++i) {
      for (int64_t j = 0; j < D1; ++j) {
        for (int64_t k = 0; k < D2; ++k) {
          const int32_t expected =
              static_cast<int32_t>(2 * h_in(i, j, k) + i + 10 * j + 100 * k);
          ASSERT_EQ(h_out(i, j, k), expected)
              << "(" << i << "," << j << "," << k << ")";
        }
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_mdrange, parallel_reduce_2d_reducers_and_chained_async_zero_d2h) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t M = 16;
    constexpr int64_t N = 32;
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_a(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_a"), M, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_b(Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_b"), M, N);
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_sum(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_sum"));

    auto ta = Kokkos::Experimental::tpu_view(d_a);
    auto tb = Kokkos::Experimental::tpu_view(d_b);

    internal->reset_transfer_stats();

    // 3-stage async 2D pipeline: ViewFill -> MDRange parallel_for ->
    // MDRange parallel_reduce into rank-0 TPUSpace View.
    Kokkos::deep_copy(tpu, d_a, 2.0f);
    Kokkos::parallel_for(
        "tpu_2d_affine",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j) {
          tb(i, j) = 3.0f * ta(i, j) +
                     0.5f * Kokkos::Experimental::tpu_cast<float>(i) +
                     0.25f * Kokkos::Experimental::tpu_cast<float>(j);
        });
    Kokkos::parallel_reduce(
        "tpu_2d_sum",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j, auto& acc) { acc += tb(i, j); }, d_sum);

    // Note: ViewFill attaches typed tensor<M*N x f32> while 2D MDRange reads
    // tensor<M x N x f32>, so d_b -> parallel_reduce hits typed residency.
    EXPECT_GE(internal->typed_resident_hit_count(), 1u);

    float h_sum = 0.0f;
    Kokkos::deep_copy(tpu, h_sum, d_sum);
    tpu.fence();

    // Now test 0 D2H on resident 2D pipeline (d_b already typed [M, N]).
    internal->reset_transfer_stats();
    Kokkos::parallel_for(
        "tpu_2d_scale",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j) { ta(i, j) = tb(i, j) * 2.0f; });
    Kokkos::parallel_reduce(
        "tpu_2d_sum_2",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j, auto& acc) { acc += ta(i, j); }, d_sum);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 2u);

    float h_sum2 = 0.0f;
    Kokkos::deep_copy(tpu, h_sum2, d_sum);
    tpu.fence();

    float expected_sum = 0.0f;
    float expected_max = -1e30f;
    float expected_min = 1e30f;
    for (int64_t i = 0; i < M; ++i) {
      for (int64_t j = 0; j < N; ++j) {
        const float v = 6.0f + 0.5f * static_cast<float>(i) +
                        0.25f * static_cast<float>(j);
        expected_sum += v;
        if (v > expected_max) expected_max = v;
        if (v < expected_min) expected_min = v;
      }
    }
    EXPECT_NEAR(h_sum, expected_sum, 1e-2f);
    EXPECT_NEAR(h_sum2, 2.0f * expected_sum, 1e-1f);

    // Max and Min reducers on 2D MDRangePolicy (host scalar).
    float max_val = 0.0f;
    float min_val = 0.0f;
    Kokkos::parallel_reduce(
        "tpu_2d_max",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j, auto& acc) {
          acc = Kokkos::Experimental::tpu_max(acc, tb(i, j));
        },
        Kokkos::Max<float>(max_val));
    Kokkos::parallel_reduce(
        "tpu_2d_min",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j, auto& acc) {
          acc = Kokkos::Experimental::tpu_min(acc, tb(i, j));
        },
        Kokkos::Min<float>(min_val));
    EXPECT_NEAR(max_val, expected_max, 1e-4f);
    EXPECT_NEAR(min_val, expected_min, 1e-4f);

    // Empty 2D range returns identity.
    float empty_sum = 123.0f;
    Kokkos::parallel_reduce(
        "tpu_2d_empty",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {5, 0}, {5, N}),
        [=](auto i, auto j, auto& acc) { acc += tb(i, j); }, empty_sum);
    EXPECT_FLOAT_EQ(empty_sum, 0.0f);
    EXPECT_EQ(internal->pending_event_count(), 0u);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
