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

}  // namespace
