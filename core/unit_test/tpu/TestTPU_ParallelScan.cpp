// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>

namespace {

struct SubRangeScanTag {};

struct TaggedInclusiveScanFunctor {
  using value_type = int32_t;
  Kokkos::Experimental::TPUViewRef<int32_t> x;
  Kokkos::Experimental::TPUViewRef<int32_t> y;

  template <class Idx, class Accum>
  void operator()(SubRangeScanTag const&, Idx i, Accum& update,
                  bool final_pass) const {
    update += x(i);
    if (final_pass) {
      y(i) = update;
    }
  }
};

TEST(tpu_parallel_scan, inclusive_and_exclusive_scan_edge_sizes) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{137}, int64_t{65536}}) {
    {
      // 1) 2-arg inclusive scan on float via bare generic lambda.
      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", n);
      Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_incl("d_incl", n);
      auto h_x = Kokkos::create_mirror_view(d_x);
      for (int64_t i = 0; i < n; ++i) {
        h_x(i) = static_cast<float>((i % 7) - 3) * 0.25f;
      }
      Kokkos::deep_copy(d_x, h_x);

      auto tx    = Kokkos::Experimental::tpu_view(d_x);
      auto tincl = Kokkos::Experimental::tpu_view(d_incl);
      Kokkos::parallel_scan(
          "tpu_incl_f32",
          Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
          [=](auto i, auto& update, bool final_pass) {
            update += tx(i);
            if (final_pass) {
              tincl(i) = update;
            }
          });

      auto h_incl =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_incl);
      Kokkos::View<float*, Kokkos::HostSpace> h_ref("h_ref", n);
      Kokkos::parallel_scan(
          Kokkos::RangePolicy<Kokkos::Serial>(0, n),
          [=](int64_t i, float& update, bool final_pass) {
            update += h_x(i);
            if (final_pass) {
              h_ref(i) = update;
            }
          });

      for (int64_t i = 0; i < n; ++i) {
        ASSERT_NEAR(h_incl(i), h_ref(i), 1e-2f) << "n=" << n << " i=" << i;
      }

      // 2) 3-arg exclusive scan with host total on int32_t.
      Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_ix("d_ix", n);
      Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_excl("d_excl",
                                                                    n);
      auto h_ix = Kokkos::create_mirror_view(d_ix);
      for (int64_t i = 0; i < n; ++i) {
        h_ix(i) = static_cast<int32_t>((i % 11) - 4);
      }
      Kokkos::deep_copy(d_ix, h_ix);

      auto tix   = Kokkos::Experimental::tpu_view(d_ix);
      auto texcl = Kokkos::Experimental::tpu_view(d_excl);
      int32_t tpu_total = -999;
      Kokkos::parallel_scan(
          "tpu_excl_i32",
          Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
          [=](auto i, auto& update, bool final_pass) {
            auto v = tix(i);
            if (final_pass) {
              texcl(i) = update;
            }
            update += v;
          },
          tpu_total);

      auto h_excl =
          Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_excl);
      Kokkos::View<int32_t*, Kokkos::HostSpace> h_iref("h_iref", n);
      int32_t serial_total = -777;
      Kokkos::parallel_scan(
          Kokkos::RangePolicy<Kokkos::Serial>(0, n),
          [=](int64_t i, int32_t& update, bool final_pass) {
            const int32_t v = h_ix(i);
            if (final_pass) {
              h_iref(i) = update;
            }
            update += v;
          },
          serial_total);

      EXPECT_EQ(tpu_total, serial_total) << "n=" << n;
      for (int64_t i = 0; i < n; ++i) {
        ASSERT_EQ(h_excl(i), h_iref(i)) << "n=" << n << " i=" << i;
      }
    }
    EXPECT_EQ(internal->live_allocation_count(), baseline_allocs)
        << "leak detected for n=" << n;
  }
}

TEST(tpu_parallel_scan, in_place_exclusive_and_dual_outputs_i64_f64) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 257;
    // In-place exclusive scan on int64_t.
    Kokkos::View<int64_t*, Kokkos::Experimental::TPUSpace> d_a("d_a", N);
    auto h_a = Kokkos::create_mirror_view(d_a);
    for (int64_t i = 0; i < N; ++i) {
      h_a(i) = i + 1;
    }
    Kokkos::deep_copy(d_a, h_a);

    auto ta         = Kokkos::Experimental::tpu_view(d_a);
    int64_t total64 = 0;
    Kokkos::parallel_scan(
        "tpu_inplace_excl_i64",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          auto v = ta(i);
          if (final_pass) {
            ta(i) = update;
          }
          update += v;
        },
        total64);

    EXPECT_EQ(total64, N * (N + 1) / 2);
    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_a);
    for (int64_t i = 0; i < N; ++i) {
      ASSERT_EQ(h_out(i), i * (i + 1) / 2) << "i=" << i;
    }

    // Single kernel writing BOTH exclusive and inclusive outputs on double.
    Kokkos::View<double*, Kokkos::Experimental::TPUSpace> d_in("d_in", N);
    Kokkos::View<double*, Kokkos::Experimental::TPUSpace> d_ex("d_ex", N);
    Kokkos::View<double*, Kokkos::Experimental::TPUSpace> d_inc("d_inc", N);
    auto h_in = Kokkos::create_mirror_view(d_in);
    for (int64_t i = 0; i < N; ++i) {
      h_in(i) = 1.5 + static_cast<double>(i % 5) * 0.5;
    }
    Kokkos::deep_copy(d_in, h_in);

    auto tin  = Kokkos::Experimental::tpu_view(d_in);
    auto tex  = Kokkos::Experimental::tpu_view(d_ex);
    auto tinc = Kokkos::Experimental::tpu_view(d_inc);
    double total_f64 = 0.0;
    Kokkos::parallel_scan(
        "tpu_dual_f64",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          auto v = tin(i);
          if (final_pass) {
            tex(i) = update;
          }
          update += v;
          if (final_pass) {
            tinc(i) = update;
          }
        },
        total_f64);

    auto h_ex  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_ex);
    auto h_inc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_inc);
    double running = 0.0;
    for (int64_t i = 0; i < N; ++i) {
      ASSERT_NEAR(h_ex(i), running, 1e-9) << "i=" << i;
      running += h_in(i);
      ASSERT_NEAR(h_inc(i), running, 1e-9) << "i=" << i;
    }
    EXPECT_NEAR(total_f64, running, 1e-9);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_parallel_scan, subrange_worktag_and_struct_functor) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 100;
    Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_x("d_x", N);
    Kokkos::View<int32_t*, Kokkos::Experimental::TPUSpace> d_y("d_y", N);
    auto h_x = Kokkos::create_mirror_view(d_x);
    auto h_y = Kokkos::create_mirror_view(d_y);
    for (int64_t i = 0; i < N; ++i) {
      h_x(i) = static_cast<int32_t>(i + 1);
      h_y(i) = -42;
    }
    Kokkos::deep_copy(d_x, h_x);
    Kokkos::deep_copy(d_y, h_y);

    TaggedInclusiveScanFunctor functor{Kokkos::Experimental::tpu_view(d_x),
                                       Kokkos::Experimental::tpu_view(d_y)};
    Kokkos::parallel_scan(
        "tpu_subrange_tag",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU, SubRangeScanTag>(tpu, 15,
                                                                        85),
        functor);

    Kokkos::deep_copy(h_y, d_y);
    int32_t running = 0;
    for (int64_t i = 0; i < N; ++i) {
      if (i < 15 || i >= 85) {
        ASSERT_EQ(h_y(i), -42) << "boundary disturbed at i=" << i;
      } else {
        running += static_cast<int32_t>(i + 1);
        ASSERT_EQ(h_y(i), running) << "scan mismatch at i=" << i;
      }
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_parallel_scan, chained_async_device_view_scan_zero_d2h) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 512;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), N);
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_total(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_total"));
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_sum(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_sum"));

    auto tx = Kokkos::Experimental::tpu_view(d_x);
    auto ty = Kokkos::Experimental::tpu_view(d_y);

    internal->reset_transfer_stats();

    // 4-stage async device chain: ViewFill -> parallel_for -> parallel_scan ->
    // parallel_reduce, keeping all tensors & rank-0 outputs on TPU HBM.
    Kokkos::deep_copy(tpu, d_x, 2.0f);
    Kokkos::parallel_for(
        "tpu_shift", Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) { tx(i) = tx(i) + 1.0f; });
    Kokkos::parallel_scan(
        "tpu_async_scan",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          auto v = tx(i);
          if (final_pass) {
            ty(i) = update;
          }
          update += v;
        },
        d_total);
    Kokkos::parallel_reduce(
        "tpu_sum_scanned",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) { acc += ty(i); }, d_sum);

    // Zero D2H transfers occurred across the entire 4-op device pipeline.
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 3u);

    const size_t execs_after_first = internal->cached_executable_count();

    float h_total = 0.0f;
    float h_sum   = 0.0f;
    Kokkos::deep_copy(tpu, h_total, d_total);
    Kokkos::deep_copy(tpu, h_sum, d_sum);
    tpu.fence();

    const float expected_total = 3.0f * static_cast<float>(N);
    const float expected_sum =
        3.0f * static_cast<float>(N * (N - 1) / 2);
    EXPECT_NEAR(h_total, expected_total, 1e-2f);
    EXPECT_NEAR(h_sum, expected_sum, 1e-1f);

    // Repeat scan to verify PJRT executable cache hit (no recompilation).
    Kokkos::parallel_scan(
        "tpu_async_scan_2",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          auto v = tx(i);
          if (final_pass) {
            ty(i) = update;
          }
          update += v;
        },
        d_total);
    EXPECT_EQ(internal->cached_executable_count(), execs_after_first);
    tpu.fence();
    EXPECT_EQ(internal->pending_event_count(), 0u);
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
