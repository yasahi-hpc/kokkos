// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

struct SumTag {};

struct TaggedIntSumFunctor {
  Kokkos::Experimental::TPUViewRef<int32_t> x;

  template <class Index, class Accum>
  void operator()(SumTag, Index i, Accum& lsum) const {
    lsum += x(i);
  }
};

TEST(tpu_parallel_reduce, dot_product_matches_serial_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;

  for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{137}, int64_t{65536}}) {
    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
    for (int64_t i = 0; i < n; ++i) {
      h_x(i) = static_cast<float>((i % 29) - 14) * 0.125f;
      h_y(i) = static_cast<float>((i % 37) - 18) * 0.25f;
    }

    float ref_dot = 0.0f;
    Kokkos::parallel_reduce(
        "serial_dot", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
        [=](int64_t i, float& lsum) { lsum += h_x(i) * h_y(i); }, ref_dot);

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    auto x = Kokkos::Experimental::tpu_view(d_x);
    auto y = Kokkos::Experimental::tpu_view(d_y);

    float tpu_dot = -1234.0f;
    Kokkos::parallel_reduce(
        "tpu_dot", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i, auto& lsum) { lsum += x(i) * y(i); }, tpu_dot);

    const float tol = std::max(1e-4f, std::fabs(ref_dot) * 1e-4f);
    EXPECT_NEAR(tpu_dot, ref_dot, tol) << "n=" << n;
  }
}

TEST(tpu_parallel_reduce, builtin_reducers_sum_prod_max_min) {
  Kokkos::Experimental::TPU tpu;
  constexpr int64_t n = 16;

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  float ref_sum  = 0.0f;
  float ref_prod = 1.0f;
  float ref_max  = -std::numeric_limits<float>::infinity();
  float ref_min  = std::numeric_limits<float>::infinity();
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = 0.5f + static_cast<float>((i * 7) % 11) * 0.1f;
    if (i == 5) h_x(i) = -2.25f;
    ref_sum += h_x(i);
    ref_prod *= h_x(i);
    ref_max = std::max(ref_max, h_x(i));
    ref_min = std::min(ref_min, h_x(i));
  }

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::deep_copy(d_x, h_x);
  auto x = Kokkos::Experimental::tpu_view(d_x);

  float tpu_sum  = 0.0f;
  float tpu_prod = 0.0f;
  float tpu_max  = 0.0f;
  float tpu_min  = 0.0f;

  Kokkos::parallel_reduce(
      "tpu_sum", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
      [=](auto i, auto& acc) { acc += x(i); }, Kokkos::Sum<float>(tpu_sum));

  Kokkos::parallel_reduce(
      "tpu_prod", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
      [=](auto i, auto& acc) { acc *= x(i); }, Kokkos::Prod<float>(tpu_prod));

  Kokkos::parallel_reduce(
      "tpu_max", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
      [=](auto i, auto& acc) {
        acc = Kokkos::Experimental::tpu_max(acc, x(i));
      },
      Kokkos::Max<float>(tpu_max));

  Kokkos::parallel_reduce(
      "tpu_min", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
      [=](auto i, auto& acc) {
        acc = Kokkos::Experimental::tpu_min(acc, x(i));
      },
      Kokkos::Min<float>(tpu_min));

  EXPECT_NEAR(tpu_sum, ref_sum, 1e-4f);
  EXPECT_NEAR(tpu_prod, ref_prod, std::max(1e-4f, std::fabs(ref_prod) * 1e-4f));
  EXPECT_FLOAT_EQ(tpu_max, ref_max);
  EXPECT_FLOAT_EQ(tpu_min, ref_min);

  // Empty range N=0 returns reducer identity.
  float empty_prod = 0.0f;
  Kokkos::parallel_reduce(
      "tpu_empty_prod",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, 0),
      [=](auto i, auto& acc) { acc *= x(i); },
      Kokkos::Prod<float>(empty_prod));
  EXPECT_FLOAT_EQ(empty_prod, 1.0f);
}

TEST(tpu_parallel_reduce, device_view_result_async_and_chained_for_reduce) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  tpu.fence("baseline");
  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t baseline_buffers = internal->live_pjrt_buffer_count();

  constexpr int64_t n = 4096;
  float alpha         = 1.5f;

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = static_cast<float>((i % 23) - 11) * 0.25f;
    h_y(i) = static_cast<float>((i % 19) - 9) * 0.5f;
  }

  float ref_sum = 0.0f;
  Kokkos::parallel_reduce(
      "serial_for_reduce", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
      [=](int64_t i, float& lsum) { lsum += alpha * h_x(i) + h_y(i); },
      ref_sum);

  {
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_sum("d_sum");

    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    auto x   = Kokkos::Experimental::tpu_view(d_x);
    auto y   = Kokkos::Experimental::tpu_view(d_y);
    auto out = Kokkos::Experimental::tpu_view(d_out);

    // Warm up d_x and d_y residency once.
    Kokkos::parallel_for(
        "tpu_warmup", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i) { out(i) = alpha * x(i) + y(i); });
    tpu.fence("post_warmup");

    // Chain parallel_for -> async device-View parallel_reduce:
    // 0 D2H transfers, 2 queued async events!
    internal->reset_transfer_stats();
    Kokkos::parallel_for(
        "tpu_chain_for",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i) { out(i) = alpha * x(i) + y(i); });

    Kokkos::parallel_reduce(
        "tpu_chain_reduce",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i, auto& acc) { acc += out(i); }, d_sum);

    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_EQ(internal->pending_event_count(), 2u);

    auto h_sum = Kokkos::create_mirror_view(d_sum);
    Kokkos::deep_copy(h_sum, d_sum);
    EXPECT_EQ(internal->pending_event_count(), 0u);

    const float tol = std::max(1e-4f, std::fabs(ref_sum) * 1e-4f);
    EXPECT_NEAR(h_sum(), ref_sum, tol);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(internal->live_pjrt_buffer_count(), baseline_buffers);
}

TEST(tpu_parallel_reduce, subrange_and_work_tag_int32) {
  Kokkos::Experimental::TPU tpu;
  constexpr int64_t n = 256;

  Kokkos::View<int32_t*, Kokkos::HostSpace> h_x("h_x", n);
  int32_t ref_sum = 0;
  for (int64_t i = 0; i < n; ++i) {
    h_x(i) = static_cast<int32_t>(i * 3 - 100);
    if (i >= 17 && i < 193) {
      ref_sum += h_x(i);
    }
  }

  Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::deep_copy(d_x, h_x);

  auto x = Kokkos::Experimental::tpu_view(d_x);
  TaggedIntSumFunctor functor{x};

  int32_t tpu_sum = 0;
  Kokkos::parallel_reduce(
      "tpu_tagged_subrange_sum",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU, SumTag>(tpu, 17, 193),
      functor, tpu_sum);

  EXPECT_EQ(tpu_sum, ref_sum);
}

TEST(tpu_parallel_reduce, minmax_minloc_maxloc_reducers) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 128;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_f("d_f", N);
    auto h_f = Kokkos::create_mirror_view(d_f);
    for (int64_t i = 0; i < N; ++i) {
      h_f(i) = static_cast<float>((i * 13) % 29) - 10.0f;
    }
    // Create explicit ties for min (-25.5f at 19 and 73) and max (42.25f at 31
    // and 99) to verify deterministic lowest-index tie breaking.
    h_f(19) = -25.5f;
    h_f(73) = -25.5f;
    h_f(31) = 42.25f;
    h_f(99) = 42.25f;
    Kokkos::deep_copy(d_f, h_f);

    auto tf = Kokkos::Experimental::tpu_view(d_f);

    // 1) Kokkos::MinMax<float>
    Kokkos::MinMaxScalar<float> mm{};
    Kokkos::parallel_reduce(
        "tpu_minmax_f32",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) {
          auto v      = tf(i);
          acc.min_val = Kokkos::Experimental::tpu_min(acc.min_val, v);
          acc.max_val = Kokkos::Experimental::tpu_max(acc.max_val, v);
        },
        Kokkos::MinMax<float>(mm));
    EXPECT_FLOAT_EQ(mm.min_val, -25.5f);
    EXPECT_FLOAT_EQ(mm.max_val, 42.25f);

    // 2) Kokkos::MinLoc<float, int64_t> (lowest index wins tie -> 19)
    Kokkos::ValLocScalar<float, int64_t> minloc{};
    Kokkos::parallel_reduce(
        "tpu_minloc_f32",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) {
          acc.val = tf(i);
          acc.loc = i;
        },
        Kokkos::MinLoc<float, int64_t>(minloc));
    EXPECT_FLOAT_EQ(minloc.val, -25.5f);
    EXPECT_EQ(minloc.loc, 19);

    // 3) Kokkos::MaxLoc<float, int32_t> on sub-range [40, 120) -> 99
    Kokkos::ValLocScalar<float, int32_t> maxloc{};
    Kokkos::parallel_reduce(
        "tpu_maxloc_subrange",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 40, 120),
        [=](auto i, auto& acc) {
          acc.val = tf(i);
          acc.loc = i;
        },
        Kokkos::MaxLoc<float, int32_t>(maxloc));
    EXPECT_FLOAT_EQ(maxloc.val, 42.25f);
    EXPECT_EQ(maxloc.loc, 99);

    // 4) Empty range returns reducer identity.
    Kokkos::MinMaxScalar<float> empty_mm{};
    Kokkos::parallel_reduce(
        "tpu_minmax_empty",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 5, 5),
        [=](auto i, auto& acc) {
          acc.min_val = tf(i);
          acc.max_val = tf(i);
        },
        Kokkos::MinMax<float>(empty_mm));
    EXPECT_EQ(empty_mm.min_val, Kokkos::reduction_identity<float>::min());
    EXPECT_EQ(empty_mm.max_val, Kokkos::reduction_identity<float>::max());
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
