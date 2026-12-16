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

TEST(tpu_math_types, matmul_and_matvec_f32_bf16_mxu_and_layouts) {
  using BF16 = Kokkos::Experimental::tpu_bfloat16_t;
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs = internal->live_allocation_count();

  {
    constexpr size_t M = 16;
    constexpr size_t K = 24;
    constexpr size_t N = 12;

    // 1) F32 GEMM (LayoutRight x LayoutRight -> LayoutRight) and
    //    (LayoutLeft x LayoutRight -> LayoutLeft).
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_A("d_A", M, K);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_B("d_B", K, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_C("d_C", M, N);
    Kokkos::View<float**, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d_Al("d_Al", M, K);
    Kokkos::View<float**, Kokkos::LayoutLeft, Kokkos::Experimental::TPUSpace>
        d_Cl("d_Cl", M, N);

    auto h_A = Kokkos::create_mirror_view(d_A);
    auto h_B = Kokkos::create_mirror_view(d_B);
    for (size_t i = 0; i < M; ++i) {
      for (size_t k = 0; k < K; ++k) {
        h_A(i, k) =
            static_cast<float>(static_cast<int>((i * 3 + k) % 7) - 3) * 0.5f;
      }
    }
    for (size_t k = 0; k < K; ++k) {
      for (size_t j = 0; j < N; ++j) {
        h_B(k, j) =
            static_cast<float>(static_cast<int>((k * 5 + j) % 9) - 4) * 0.25f;
      }
    }
    Kokkos::deep_copy(d_A, h_A);
    Kokkos::deep_copy(d_B, h_B);
    Kokkos::deep_copy(tpu, d_Al, d_A);

    Kokkos::Experimental::tpu_matmul(tpu, d_C, d_A, d_B);
    Kokkos::Experimental::tpu_matmul(tpu, d_Cl, d_Al, d_B);

    // Chained resident matmul -> 2D parallel_reduce with 0 D2H transfers.
    Kokkos::View<float, Kokkos::Experimental::TPUSpace> d_csum("d_csum");
    auto tc = Kokkos::Experimental::tpu_view(d_C);
    internal->reset_transfer_stats();
    Kokkos::Experimental::tpu_matmul(tpu, d_C, d_A, d_B);
    Kokkos::parallel_reduce(
        "tpu_matmul_sum",
        Kokkos::MDRangePolicy<Kokkos::Experimental::TPU, Kokkos::Rank<2>>(
            tpu, {0, 0}, {M, N}),
        [=](auto i, auto j, auto& acc) { acc += tc(i, j); }, d_csum);
    EXPECT_EQ(internal->device_to_host_transfer_count(), 0u);
    EXPECT_GE(internal->typed_resident_hit_count(), 3u);

    auto h_C  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_C);
    auto h_Cl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_Cl);
    float h_csum = 0.0f;
    Kokkos::deep_copy(h_csum, d_csum);

    float ref_csum = 0.0f;
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
          acc += h_A(i, k) * h_B(k, j);
        }
        ref_csum += acc;
        ASSERT_NEAR(h_C(i, j), acc, 1e-2f) << "(" << i << "," << j << ")";
        ASSERT_NEAR(h_Cl(i, j), acc, 1e-2f) << "(" << i << "," << j << ")";
      }
    }
    EXPECT_NEAR(h_csum, ref_csum, 1e-1f);

    // 2) Mixed-precision BF16 x BF16 -> F32 MXU GEMM.
    Kokkos::View<BF16**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_Abf("d_Abf", M, K);
    Kokkos::View<BF16**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_Bbf("d_Bbf", K, N);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_Cbf("d_Cbf", M, N);
    Kokkos::deep_copy(tpu, d_Abf, d_A);
    Kokkos::deep_copy(tpu, d_Bbf, d_B);
    Kokkos::Experimental::tpu_matmul(tpu, d_Cbf, d_Abf, d_Bbf);

    auto h_Cbf =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_Cbf);
    for (size_t i = 0; i < M; ++i) {
      for (size_t j = 0; j < N; ++j) {
        float acc = 0.0f;
        for (size_t k = 0; k < K; ++k) {
          acc += static_cast<float>(BF16(h_A(i, k))) *
                 static_cast<float>(BF16(h_B(k, j)));
        }
        ASSERT_NEAR(h_Cbf(i, j), acc, 5e-2f) << "(" << i << "," << j << ")";
      }
    }

    // 3) Matrix-vector product y = A @ x (both LayoutRight and LayoutLeft).
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("d_x", K);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("d_y", M);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_yl("d_yl", M);
    auto h_x = Kokkos::create_mirror_view(d_x);
    for (size_t k = 0; k < K; ++k) {
      h_x(k) = static_cast<float>(k + 1) * 0.25f;
    }
    Kokkos::deep_copy(d_x, h_x);

    Kokkos::Experimental::tpu_matvec(tpu, d_y, d_A, d_x);
    Kokkos::Experimental::tpu_matvec(tpu, d_yl, d_Al, d_x);
    auto h_y  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_y);
    auto h_yl = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_yl);
    for (size_t i = 0; i < M; ++i) {
      float acc = 0.0f;
      for (size_t k = 0; k < K; ++k) {
        acc += h_A(i, k) * h_x(k);
      }
      ASSERT_NEAR(h_y(i), acc, 1e-2f) << "i=" << i;
      ASSERT_NEAR(h_yl(i), acc, 1e-2f) << "i=" << i;
    }
  }

  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

}  // namespace
