// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_ZEROMEMSET_HPP
#define KOKKOS_TPU_ZEROMEMSET_HPP

#include <Kokkos_Macros.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <impl/Kokkos_ZeroMemset_fwd.hpp>

#include <cstddef>

namespace Kokkos::Impl {

template <>
struct ZeroMemset<Kokkos::Experimental::TPU> {
  ZeroMemset(const Kokkos::Experimental::TPU& exec_space, void* dst,
             size_t cnt) {
    if (cnt == 0) {
      return;
    }
    auto* internal = exec_space.impl_internal_space_instance();
    if (internal != nullptr) {
      internal->zero_device_bytes(dst, cnt);
    }
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_ZEROMEMSET_HPP
