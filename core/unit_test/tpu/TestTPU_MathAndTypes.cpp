// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

TEST(tpu_math_types, bfloat16_fill_for_cast_and_mixed_precision_reduce) {
  using BF16 = Kokkos::Experimental::tpu_bfloat16_t;
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 256;
    Kokkos::View<BF16*, Kokkos::Experimental::TPUSpace> d_x("d_bf16_x", N);
    Kokkos::View<BF16*, Kokkos::Experimental::TPUSpace> d_y("d_bf16_y", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_f32("d_f32", N);

    Kokkos::deep_copy(tpu, d_x, BF16(1.5f));
    auto tx   = Kokkos::Experimental::tpu_view(d_x);
    auto ty   = Kokkos::Experimental::tpu_view(d_y);
    auto tf32 = Kokkos::Experimental::tpu_view(d_f32);

    // Native BF16 arithmetic + BF16 -> F32 cast in parallel_for.
    Kokkos::parallel_for(
        "tpu_bf16_axpy",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) {
          ty(i)   = BF16(2.0f) * tx(i) + BF16(0.5f);
          tf32(i) = Kokkos::Experimental::tpu_cast<float>(ty(i));
        });

    // Mixed-precision reduction accumulating BF16 inputs in F32.
    float sum_f32 = 0.0f;
    Kokkos::parallel_reduce(
        "tpu_bf16_to_f32_sum",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) {
          acc += Kokkos::Experimental::tpu_cast<float>(ty(i));
        },
        sum_f32);

    EXPECT_NEAR(sum_f32, static_cast<float>(N) * 3.5f, 1e-2f);

    auto h_y   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_y);
    auto h_f32 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_f32);
    for (int64_t i = 0; i < N; ++i) {
      ASSERT_NEAR(static_cast<float>(h_y(i)), 3.5f, 1e-2f) << "i=" << i;
      ASSERT_NEAR(h_f32(i), 3.5f, 1e-2f) << "i=" << i;
    }

    // Native ViewCopy BF16 -> F32 on TPU HBM.
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_conv("d_conv", N);
    Kokkos::deep_copy(tpu, d_conv, d_y);
    auto h_conv =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_conv);
    for (int64_t i = 0; i < N; ++i) {
      ASSERT_NEAR(h_conv(i), 3.5f, 1e-2f) << "i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_math_types, unsigned_u32_and_u64_ops_reduce_and_scan) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 128;
    Kokkos::View<uint32_t*, Kokkos::Experimental::TPUSpace> d_u32("d_u32", N);
    Kokkos::View<uint32_t*, Kokkos::Experimental::TPUSpace> d_out32("d_out32",
                                                                    N);
    auto h_u32 = Kokkos::create_mirror_view(d_u32);
    for (int64_t i = 0; i < N; ++i) {
      // Include values above 2^31 to verify UNSIGNED comparison semantics.
      h_u32(i) = (i == 42) ? 0x90000000u : static_cast<uint32_t>(i + 1);
    }
    Kokkos::deep_copy(d_u32, h_u32);

    auto tu32   = Kokkos::Experimental::tpu_view(d_u32);
    auto tout32 = Kokkos::Experimental::tpu_view(d_out32);

    Kokkos::parallel_for(
        "tpu_u32_select",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) {
          tout32(i) = Kokkos::Experimental::tpu_select(
              tu32(i) > 0x80000000u, uint32_t{777u}, tu32(i) * uint32_t{2u});
        });

    auto h_out32 =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out32);
    for (int64_t i = 0; i < N; ++i) {
      const uint32_t expected =
          (i == 42) ? 777u : static_cast<uint32_t>((i + 1) * 2);
      ASSERT_EQ(h_out32(i), expected) << "i=" << i;
    }

    uint32_t max_u32 = 0;
    Kokkos::parallel_reduce(
        "tpu_u32_max",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) {
          acc = Kokkos::Experimental::tpu_max(acc, tu32(i));
        },
        Kokkos::Max<uint32_t>(max_u32));
    EXPECT_EQ(max_u32, 0x90000000u);

    // uint64_t inclusive prefix scan with total.
    Kokkos::View<uint64_t*, Kokkos::Experimental::TPUSpace> d_u64("d_u64", N);
    Kokkos::View<uint64_t*, Kokkos::Experimental::TPUSpace> d_scan64("d_scan64",
                                                                     N);
    Kokkos::deep_copy(tpu, d_u64, uint64_t{3ull});
    auto tu64    = Kokkos::Experimental::tpu_view(d_u64);
    auto tscan64 = Kokkos::Experimental::tpu_view(d_scan64);
    uint64_t total64 = 0;
    Kokkos::parallel_scan(
        "tpu_u64_scan",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          update += tu64(i);
          if (final_pass) {
            tscan64(i) = update;
          }
        },
        total64);
    EXPECT_EQ(total64, static_cast<uint64_t>(N) * 3ull);
    auto h_scan64 =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_scan64);
    for (int64_t i = 0; i < N; ++i) {
      ASSERT_EQ(h_scan64(i), static_cast<uint64_t>(i + 1) * 3ull) << "i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_math_types, compare_logical_and_branchless_select) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 200;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_relu("d_relu", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_piece("d_piece", N);
    auto h_x = Kokkos::create_mirror_view(d_x);
    for (int64_t i = 0; i < N; ++i) {
      h_x(i) = static_cast<float>(i - 100) * 0.1f;
    }
    Kokkos::deep_copy(d_x, h_x);

    auto tx     = Kokkos::Experimental::tpu_view(d_x);
    auto trelu  = Kokkos::Experimental::tpu_view(d_relu);
    auto tpiece = Kokkos::Experimental::tpu_view(d_piece);

    Kokkos::parallel_for(
        "tpu_select_kernel",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) {
          trelu(i) = Kokkos::Experimental::tpu_select(tx(i) > 0.0f, tx(i), 0.0f);
          auto in_band = ((tx(i) >= -2.0f) && (tx(i) <= 3.0f));
          auto special = (tx(i) == 5.0f);
          auto cond    = !(in_band || special);
          tpiece(i)    = Kokkos::Experimental::tpu_select(cond, -1.0f, tx(i));
        });

    auto h_relu =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_relu);
    auto h_piece =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_piece);
    for (int64_t i = 0; i < N; ++i) {
      const float x = h_x(i);
      ASSERT_FLOAT_EQ(h_relu(i), x > 0.0f ? x : 0.0f) << "i=" << i;
      const bool cond = !(((x >= -2.0f) && (x <= 3.0f)) || (x == 5.0f));
      ASSERT_FLOAT_EQ(h_piece(i), cond ? -1.0f : x) << "i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_math_types, math_ops_match_std) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr int64_t N = 257;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_trig("d_trig", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_pow("d_pow", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_round("d_round", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_clamp("d_clamp", N);

    auto h_x = Kokkos::create_mirror_view(d_x);
    for (int64_t i = 0; i < N; ++i) {
      h_x(i) = 0.25f + static_cast<float>(i) * 0.03f;
    }
    Kokkos::deep_copy(d_x, h_x);

    auto tx     = Kokkos::Experimental::tpu_view(d_x);
    auto ttrig  = Kokkos::Experimental::tpu_view(d_trig);
    auto tpow   = Kokkos::Experimental::tpu_view(d_pow);
    auto tround = Kokkos::Experimental::tpu_view(d_round);
    auto tclamp = Kokkos::Experimental::tpu_view(d_clamp);

    Kokkos::parallel_for(
        "tpu_math_suite",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) {
          ttrig(i) = Kokkos::Experimental::tpu_sin(tx(i)) +
                     Kokkos::Experimental::tpu_cos(tx(i)) +
                     Kokkos::Experimental::tpu_tanh(tx(i));
          tpow(i) = Kokkos::Experimental::tpu_pow(tx(i), 1.5f) +
                    Kokkos::Experimental::tpu_rsqrt(tx(i));
          tround(i) = Kokkos::Experimental::tpu_floor(tx(i)) +
                      Kokkos::Experimental::tpu_ceil(tx(i));
          tclamp(i) = Kokkos::Experimental::tpu_clamp(tx(i), 1.0f, 4.0f);
        });

    auto h_trig =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_trig);
    auto h_pow =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_pow);
    auto h_round =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_round);
    auto h_clamp =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_clamp);

    for (int64_t i = 0; i < N; ++i) {
      const float x = h_x(i);
      ASSERT_NEAR(h_trig(i), std::sin(x) + std::cos(x) + std::tanh(x), 1e-4f)
          << "i=" << i;
      ASSERT_NEAR(h_pow(i), std::pow(x, 1.5f) + 1.0f / std::sqrt(x), 1e-3f)
          << "i=" << i;
      ASSERT_FLOAT_EQ(h_round(i), std::floor(x) + std::ceil(x)) << "i=" << i;
      ASSERT_FLOAT_EQ(h_clamp(i), std::clamp(x, 1.0f, 4.0f)) << "i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
