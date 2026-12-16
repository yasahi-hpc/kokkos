// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>

namespace {

struct ScaleTag {};

struct TaggedScaleFunctor {
  Kokkos::Experimental::TPUViewRef<float> x;
  Kokkos::Experimental::TPUViewRef<float> out;
  float factor;

  template <class Index>
  void operator()(ScaleTag, Index i) const {
    out(i) = factor * x(i);
  }
};

TEST(tpu_parallel_for, axpy_matches_serial_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;

  for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{137}, int64_t{65536}}) {
    float alpha = 2.25f;

    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    Kokkos::View<float*, Kokkos::HostSpace> h_y("h_y", n);
    Kokkos::View<float*, Kokkos::HostSpace> h_ref("h_ref", n);
    for (int64_t i = 0; i < n; ++i) {
      h_x(i) = static_cast<float>((i % 83) - 41) * 0.125f;
      h_y(i) = static_cast<float>((i % 47) - 23) * 0.5f;
    }

    Kokkos::parallel_for(
        "serial_axpy", Kokkos::RangePolicy<Kokkos::Serial>(serial, 0, n),
        [=](int64_t i) { h_ref(i) = alpha * h_x(i) + h_y(i); });

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);

    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    auto x   = Kokkos::Experimental::tpu_view(d_x);
    auto y   = Kokkos::Experimental::tpu_view(d_y);
    auto out = Kokkos::Experimental::tpu_view(d_out);

    Kokkos::parallel_for(
        "tpu_axpy", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i) { out(i) = alpha * x(i) + y(i); });

    auto h_out = Kokkos::create_mirror_view(d_out);
    Kokkos::deep_copy(h_out, d_out);

    for (int64_t i = 0; i < n; ++i) {
      ASSERT_NEAR(h_out(i), h_ref(i), 1e-5f) << "n=" << n << " i=" << i;
    }
  }
}

TEST(tpu_parallel_for, index_iota_and_math_ops) {
  Kokkos::Experimental::TPU tpu;
  constexpr int64_t n = 257;

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_a(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_a"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_b(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_b"), n);

  auto a = Kokkos::Experimental::tpu_view(d_a);
  auto b = Kokkos::Experimental::tpu_view(d_b);

  Kokkos::parallel_for(
      "tpu_iota_math",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n), [=](auto i) {
        auto val = 2.0f * Kokkos::Experimental::tpu_cast<float>(i) - 10.0f;
        a(i)     = val;
        b(i)     = Kokkos::Experimental::tpu_sqrt(
            Kokkos::Experimental::tpu_abs(val) + 1.0f);
      });

  auto h_a = Kokkos::create_mirror_view(d_a);
  auto h_b = Kokkos::create_mirror_view(d_b);
  Kokkos::deep_copy(h_a, d_a);
  Kokkos::deep_copy(h_b, d_b);

  for (int64_t i = 0; i < n; ++i) {
    const float expected_a = 2.0f * static_cast<float>(i) - 10.0f;
    const float expected_b = std::sqrt(std::fabs(expected_a) + 1.0f);
    ASSERT_NEAR(h_a(i), expected_a, 1e-5f) << "i=" << i;
    ASSERT_NEAR(h_b(i), expected_b, 1e-4f) << "i=" << i;
  }
}

TEST(tpu_parallel_for, stencil_1d_subrange_preserves_boundaries) {
  Kokkos::Experimental::TPU tpu;
  Kokkos::Serial serial;
  constexpr int64_t n = 513;

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_init("h_init", n);
  Kokkos::View<float*, Kokkos::HostSpace> h_ref("h_ref", n);

  for (int64_t i = 0; i < n; ++i) {
    h_x(i)    = static_cast<float>(i * i % 97) * 0.25f;
    h_init(i) = -777.0f;
    h_ref(i)  = -777.0f;
  }
  Kokkos::parallel_for(
      "serial_stencil",
      Kokkos::RangePolicy<Kokkos::Serial>(serial, 1, n - 1), [=](int64_t i) {
        h_ref(i) = 0.25f * h_x(i - 1) + 0.5f * h_x(i) + 0.25f * h_x(i + 1);
      });

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_out"), n);
  Kokkos::deep_copy(d_x, h_x);
  Kokkos::deep_copy(d_out, h_init);

  auto x   = Kokkos::Experimental::tpu_view(d_x);
  auto out = Kokkos::Experimental::tpu_view(d_out);

  Kokkos::parallel_for(
      "tpu_stencil",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 1, n - 1),
      [=](auto i) {
        out(i) = 0.25f * x(i - 1) + 0.5f * x(i) + 0.25f * x(i + 1);
      });

  auto h_out = Kokkos::create_mirror_view(d_out);
  Kokkos::deep_copy(h_out, d_out);

  EXPECT_FLOAT_EQ(h_out(0), -777.0f);
  EXPECT_FLOAT_EQ(h_out(n - 1), -777.0f);
  for (int64_t i = 1; i < n - 1; ++i) {
    ASSERT_NEAR(h_out(i), h_ref(i), 1e-5f) << "i=" << i;
  }
}

TEST(tpu_parallel_for, in_place_compound_and_work_tag) {
  Kokkos::Experimental::TPU tpu;
  constexpr int64_t n = 256;

  Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
  for (int64_t i = 0; i < n; ++i) h_x(i) = static_cast<float>(i + 1);

  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
      Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
  Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_out("d_out", n);
  Kokkos::deep_copy(d_x, h_x);

  auto x   = Kokkos::Experimental::tpu_view(d_x);
  auto out = Kokkos::Experimental::tpu_view(d_out);

  TaggedScaleFunctor functor{x, out, 3.0f};
  Kokkos::parallel_for(
      "tpu_tagged_scale",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU, ScaleTag>(tpu, 0, n),
      functor);

  Kokkos::parallel_for(
      "tpu_compound_add",
      Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
      [=](auto i) { out(i) += 2.0f * x(i); });

  auto h_out = Kokkos::create_mirror_view(d_out);
  Kokkos::deep_copy(h_out, d_out);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_NEAR(h_out(i), 5.0f * static_cast<float>(i + 1), 1e-4f) << "i=" << i;
  }
}

TEST(tpu_parallel_for, hundred_iter_varying_scalar_cached_and_async) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);

  tpu.fence("baseline");
  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t baseline_buffers = internal->live_pjrt_buffer_count();

  constexpr int64_t n = 4096;
  {
    Kokkos::View<float*, Kokkos::HostSpace> h_x("h_x", n);
    for (int64_t i = 0; i < n; ++i) h_x(i) = 1.0f;

    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", n);
    Kokkos::deep_copy(d_x, h_x);

    auto x = Kokkos::Experimental::tpu_view(d_x);
    auto y = Kokkos::Experimental::tpu_view(d_y);

    size_t cache_after_first = 0;
    for (int iter = 0; iter < 100; ++iter) {
      if (iter == 1) {
        internal->reset_transfer_stats();
      }
      float alpha = static_cast<float>(iter + 1);
      Kokkos::parallel_for(
          "tpu_loop_axpy",
          Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
          [=](auto i) { y(i) += alpha * x(i); });
      if (iter == 0) {
        cache_after_first = internal->cached_executable_count();
      }
    }

    // All 100 varying-alpha iterations compiled ONCE and queued asynchronously.
    EXPECT_EQ(internal->cached_executable_count(), cache_after_first);
    EXPECT_EQ(internal->pending_event_count(), 100u);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);

    tpu.fence("loop_done");
    EXPECT_EQ(internal->pending_event_count(), 0u);

    auto h_y = Kokkos::create_mirror_view(d_y);
    Kokkos::deep_copy(h_y, d_y);
    // Sum of 1..100 = 5050
    EXPECT_FLOAT_EQ(h_y(0), 5050.0f);
    EXPECT_FLOAT_EQ(h_y(n - 1), 5050.0f);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
  EXPECT_EQ(internal->live_pjrt_buffer_count(), baseline_buffers);
}

}  // namespace
