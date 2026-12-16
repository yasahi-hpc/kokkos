// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_DEEP_COPY_HPP
#define KOKKOS_TPU_DEEP_COPY_HPP

#include <Kokkos_Concepts.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Space.hpp>

#include <cstddef>

namespace Kokkos::Experimental::Impl {

void tpu_deep_copy_d2d(void* dst, const void* src, size_t n);
void tpu_deep_copy_h2d(void* dst, const void* src, size_t n);
void tpu_deep_copy_d2h(void* dst, const void* src, size_t n);

}  // namespace Kokkos::Experimental::Impl

template <>
struct Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                              Kokkos::Experimental::TPUSpace,
                              Kokkos::Experimental::TPU> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2d(dst, src, n);
  }
  DeepCopy(const Kokkos::Experimental::TPU& /*exec*/, void* dst,
           const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2d(dst, src, n);
  }
};

template <class ExecutionSpace>
struct Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                              Kokkos::Experimental::TPUSpace, ExecutionSpace> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2d(dst, src, n);
  }
  DeepCopy(const ExecutionSpace& exec, void* dst, const void* src, size_t n) {
    exec.fence(
        "Kokkos::Impl::DeepCopy<TPUSpace, TPUSpace, ExecutionSpace>::DeepCopy: "
        "fence before copy");
    Kokkos::Experimental::Impl::tpu_deep_copy_d2d(dst, src, n);
  }
};

template <>
struct Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                              Kokkos::HostSpace, Kokkos::Experimental::TPU> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_h2d(dst, src, n);
  }
  DeepCopy(const Kokkos::Experimental::TPU& /*exec*/, void* dst,
           const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_h2d(dst, src, n);
  }
};

template <class ExecutionSpace>
struct Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                              Kokkos::HostSpace, ExecutionSpace> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_h2d(dst, src, n);
  }
  DeepCopy(const ExecutionSpace& exec, void* dst, const void* src, size_t n) {
    exec.fence(
        "Kokkos::Impl::DeepCopy<TPUSpace, HostSpace, "
        "ExecutionSpace>::DeepCopy: fence before copy");
    Kokkos::Experimental::Impl::tpu_deep_copy_h2d(dst, src, n);
  }
};

template <>
struct Kokkos::Impl::DeepCopy<Kokkos::HostSpace,
                              Kokkos::Experimental::TPUSpace,
                              Kokkos::Experimental::TPU> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2h(dst, src, n);
  }
  DeepCopy(const Kokkos::Experimental::TPU& /*exec*/, void* dst,
           const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2h(dst, src, n);
  }
};

template <class ExecutionSpace>
struct Kokkos::Impl::DeepCopy<Kokkos::HostSpace,
                              Kokkos::Experimental::TPUSpace, ExecutionSpace> {
  DeepCopy(void* dst, const void* src, size_t n) {
    Kokkos::Experimental::Impl::tpu_deep_copy_d2h(dst, src, n);
  }
  DeepCopy(const ExecutionSpace& exec, void* dst, const void* src, size_t n) {
    exec.fence(
        "Kokkos::Impl::DeepCopy<HostSpace, TPUSpace, "
        "ExecutionSpace>::DeepCopy: fence before copy");
    Kokkos::Experimental::Impl::tpu_deep_copy_d2h(dst, src, n);
  }
};

#endif  // KOKKOS_TPU_DEEP_COPY_HPP
