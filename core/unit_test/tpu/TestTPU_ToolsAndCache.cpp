// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <atomic>
#include <cstdint>
#include <sstream>
#include <string>

namespace {

struct ToolCallbackCounters {
  std::atomic<int> alloc_count{0};
  std::atomic<int> dealloc_count{0};
  std::atomic<int> begin_deep_copy{0};
  std::atomic<int> end_deep_copy{0};
  std::atomic<int> begin_fence{0};
  std::atomic<int> end_fence{0};
  std::atomic<int> begin_pfor{0};
  std::atomic<int> end_pfor{0};
  std::atomic<int> begin_preduce{0};
  std::atomic<int> end_preduce{0};
  std::atomic<int> begin_pscan{0};
  std::atomic<int> end_pscan{0};
  std::atomic<int> push_region{0};
  std::atomic<int> pop_region{0};
  std::atomic<int> matmul_regions{0};
  std::atomic<int> compile_regions{0};
};

ToolCallbackCounters* g_counters = nullptr;

void on_alloc(const Kokkos::Tools::SpaceHandle, const char*, const void*,
              const uint64_t) {
  if (g_counters != nullptr) ++g_counters->alloc_count;
}
void on_dealloc(const Kokkos::Tools::SpaceHandle, const char*, const void*,
                const uint64_t) {
  if (g_counters != nullptr) ++g_counters->dealloc_count;
}
void on_begin_dc(Kokkos::Tools::SpaceHandle, const char*, const void*,
                 Kokkos::Tools::SpaceHandle, const char*, const void*,
                 uint64_t) {
  if (g_counters != nullptr) ++g_counters->begin_deep_copy;
}
void on_end_dc() {
  if (g_counters != nullptr) ++g_counters->end_deep_copy;
}
void on_begin_fence(const char*, const uint32_t, uint64_t* kpid) {
  if (kpid != nullptr) *kpid = 1;
  if (g_counters != nullptr) ++g_counters->begin_fence;
}
void on_end_fence(uint64_t) {
  if (g_counters != nullptr) ++g_counters->end_fence;
}
void on_begin_pfor(const char*, const uint32_t, uint64_t* kpid) {
  if (kpid != nullptr) *kpid = 2;
  if (g_counters != nullptr) ++g_counters->begin_pfor;
}
void on_end_pfor(uint64_t) {
  if (g_counters != nullptr) ++g_counters->end_pfor;
}
void on_begin_preduce(const char*, const uint32_t, uint64_t* kpid) {
  if (kpid != nullptr) *kpid = 3;
  if (g_counters != nullptr) ++g_counters->begin_preduce;
}
void on_end_preduce(uint64_t) {
  if (g_counters != nullptr) ++g_counters->end_preduce;
}
void on_begin_pscan(const char*, const uint32_t, uint64_t* kpid) {
  if (kpid != nullptr) *kpid = 4;
  if (g_counters != nullptr) ++g_counters->begin_pscan;
}
void on_end_pscan(uint64_t) {
  if (g_counters != nullptr) ++g_counters->end_pscan;
}
void on_push_region(const char* name) {
  if (g_counters != nullptr) {
    ++g_counters->push_region;
    if (name != nullptr) {
      const std::string s(name);
      if (s == "Kokkos::Experimental::tpu_matmul") {
        ++g_counters->matmul_regions;
      } else if (s == "Kokkos::Experimental::TPU::PJRT_Client_Compile") {
        ++g_counters->compile_regions;
      }
    }
  }
}
void on_pop_region() {
  if (g_counters != nullptr) ++g_counters->pop_region;
}

TEST(tpu_tools_cache, lru_executable_cache_eviction_and_clear) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  const size_t baseline_allocs  = internal->live_allocation_count();
  const size_t default_capacity = internal->executable_cache_capacity();
  EXPECT_GE(default_capacity, 64u);

  // Restore cache capacity even on early test failure.
  struct CapacityGuard {
    Kokkos::Experimental::Impl::TPUInternal* inst;
    size_t cap;
    ~CapacityGuard() { inst->set_executable_cache_capacity(cap); }
  } cap_guard{internal, default_capacity};

  internal->clear_executable_cache();
  EXPECT_EQ(internal->cached_executable_count(), 0u);
  internal->set_executable_cache_capacity(2);
  EXPECT_EQ(internal->executable_cache_capacity(), 2u);
  const size_t evictions_start = internal->executable_eviction_count();

  auto run_scale = [&](int64_t n, float val) -> float {
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_x"), n);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "d_y"), n);
    Kokkos::deep_copy(tpu, d_x, val);
    auto tx = Kokkos::Experimental::tpu_view(d_x);
    auto ty = Kokkos::Experimental::tpu_view(d_y);
    Kokkos::parallel_for(
        "tpu_lru_scale",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, n),
        [=](auto i) { ty(i) = 2.0f * tx(i) + 1.0f; });
    auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_y);
    return h_y(0);
  };

  // Three distinct shapes compile 6 executables (fill + for per shape),
  // exercising LRU eviction under capacity = 2 while async events are in flight.
  EXPECT_FLOAT_EQ(run_scale(32, 1.0f), 3.0f);
  EXPECT_LE(internal->cached_executable_count(), 2u);
  EXPECT_FLOAT_EQ(run_scale(64, 2.0f), 5.0f);
  EXPECT_LE(internal->cached_executable_count(), 2u);
  EXPECT_FLOAT_EQ(run_scale(128, 3.0f), 7.0f);
  EXPECT_EQ(internal->cached_executable_count(), 2u);
  EXPECT_GT(internal->executable_eviction_count(), evictions_start);

  // Re-running the most recent shape (128: fill + for, 2 executables) should
  // hit the cache with zero additional evictions!
  const size_t evictions_before_hit = internal->executable_eviction_count();
  EXPECT_FLOAT_EQ(run_scale(128, 4.0f), 9.0f);
  EXPECT_EQ(internal->executable_eviction_count(), evictions_before_hit);
  EXPECT_EQ(internal->cached_executable_count(), 2u);

  // Clearing the cache drains pending work and drops count to 0; subsequent
  // execution recompiles cleanly.
  internal->clear_executable_cache();
  EXPECT_EQ(internal->cached_executable_count(), 0u);
  EXPECT_FLOAT_EQ(run_scale(64, 5.0f), 11.0f);
  EXPECT_EQ(internal->cached_executable_count(), 2u);
  EXPECT_EQ(internal->pending_event_count(), 0u);
  EXPECT_EQ(internal->live_allocation_count(), baseline_allocs);
}

TEST(tpu_tools_cache, kokkos_tools_callbacks_fire_across_tpu_ops) {
  Kokkos::Experimental::TPU tpu;
  auto* internal = tpu.impl_internal_space_instance();
  ASSERT_NE(internal, nullptr);
  internal->clear_executable_cache();

  ToolCallbackCounters counters;
  auto prev_callbacks = Kokkos::Tools::Experimental::get_callbacks();
  struct CallbackGuard {
    Kokkos::Tools::Experimental::EventSet prev;
    ~CallbackGuard() {
      g_counters = nullptr;
      Kokkos::Tools::Experimental::set_callbacks(prev);
    }
  } cb_guard{prev_callbacks};

  g_counters = &counters;
  Kokkos::Tools::Experimental::set_allocate_data_callback(on_alloc);
  Kokkos::Tools::Experimental::set_deallocate_data_callback(on_dealloc);
  Kokkos::Tools::Experimental::set_begin_deep_copy_callback(on_begin_dc);
  Kokkos::Tools::Experimental::set_end_deep_copy_callback(on_end_dc);
  Kokkos::Tools::Experimental::set_begin_fence_callback(on_begin_fence);
  Kokkos::Tools::Experimental::set_end_fence_callback(on_end_fence);
  Kokkos::Tools::Experimental::set_begin_parallel_for_callback(on_begin_pfor);
  Kokkos::Tools::Experimental::set_end_parallel_for_callback(on_end_pfor);
  Kokkos::Tools::Experimental::set_begin_parallel_reduce_callback(
      on_begin_preduce);
  Kokkos::Tools::Experimental::set_end_parallel_reduce_callback(on_end_preduce);
  Kokkos::Tools::Experimental::set_begin_parallel_scan_callback(on_begin_pscan);
  Kokkos::Tools::Experimental::set_end_parallel_scan_callback(on_end_pscan);
  Kokkos::Tools::Experimental::set_push_region_callback(on_push_region);
  Kokkos::Tools::Experimental::set_pop_region_callback(on_pop_region);

  {
    constexpr int64_t N = 64;
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_x("tools_x", N);
    Kokkos::View<float*, Kokkos::Experimental::TPUSpace> d_y("tools_y", N);
    Kokkos::deep_copy(tpu, d_x, 1.5f);

    auto tx = Kokkos::Experimental::tpu_view(d_x);
    auto ty = Kokkos::Experimental::tpu_view(d_y);
    Kokkos::parallel_for(
        "tools_pfor",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i) { ty(i) = tx(i) + 0.5f; });

    float sum = 0.0f;
    Kokkos::parallel_reduce(
        "tools_preduce",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& acc) { acc += ty(i); }, sum);
    EXPECT_NEAR(sum, static_cast<float>(N) * 2.0f, 1e-2f);

    float scan_total = 0.0f;
    Kokkos::parallel_scan(
        "tools_pscan",
        Kokkos::RangePolicy<Kokkos::Experimental::TPU>(tpu, 0, N),
        [=](auto i, auto& update, bool final_pass) {
          update += ty(i);
          if (final_pass) {
            tx(i) = update;
          }
        },
        scan_total);
    EXPECT_NEAR(scan_total, static_cast<float>(N) * 2.0f, 1e-2f);

    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_A("tools_A", 8, 8);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_B("tools_B", 8, 8);
    Kokkos::View<float**, Kokkos::LayoutRight, Kokkos::Experimental::TPUSpace>
        d_C("tools_C", 8, 8);
    Kokkos::Experimental::tpu_matmul(tpu, d_C, d_A, d_B);

    tpu.fence("tools_instance_fence");
    Kokkos::fence("tools_global_fence");
  }

  EXPECT_GE(counters.alloc_count.load(), 5);
  EXPECT_EQ(counters.alloc_count.load(), counters.dealloc_count.load());
  EXPECT_GE(counters.begin_deep_copy.load(), 1);
  EXPECT_EQ(counters.begin_deep_copy.load(), counters.end_deep_copy.load());
  EXPECT_GE(counters.begin_fence.load(), 2);
  EXPECT_EQ(counters.begin_fence.load(), counters.end_fence.load());
  EXPECT_GE(counters.begin_pfor.load(), 1);
  EXPECT_EQ(counters.begin_pfor.load(), counters.end_pfor.load());
  EXPECT_GE(counters.begin_preduce.load(), 1);
  EXPECT_EQ(counters.begin_preduce.load(), counters.end_preduce.load());
  EXPECT_GE(counters.begin_pscan.load(), 1);
  EXPECT_EQ(counters.begin_pscan.load(), counters.end_pscan.load());
  EXPECT_EQ(counters.push_region.load(), counters.pop_region.load());
  EXPECT_EQ(counters.matmul_regions.load(), 1);
  EXPECT_GE(counters.compile_regions.load(), 4);
}

TEST(tpu_tools_cache, device_queries_and_configuration_output) {
  Kokkos::Experimental::TPU tpu;
  EXPECT_EQ(Kokkos::num_devices(),
            Kokkos::Experimental::TPU::impl_num_devices());
  EXPECT_GE(Kokkos::num_devices(), 1);
  EXPECT_EQ(Kokkos::device_id(), tpu.tpu_device());
  EXPECT_EQ(tpu.tpu_device(), 0);
  EXPECT_GT(tpu.concurrency(), 0);

  std::ostringstream oss;
  tpu.print_configuration(oss, /*verbose=*/true);
  const std::string cfg = oss.str();
  EXPECT_NE(cfg.find("KOKKOS_ENABLE_TPU: yes"), std::string::npos);
  EXPECT_NE(cfg.find("PJRT platform"), std::string::npos);
  EXPECT_NE(cfg.find("TPU device kind"), std::string::npos);
}

}  // namespace
