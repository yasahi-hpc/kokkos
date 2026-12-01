// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_HIP_HALF_IMPL_TYPE_HPP_
#define KOKKOS_HIP_HALF_IMPL_TYPE_HPP_

#include <Kokkos_Macros.hpp>

#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

namespace Kokkos {
namespace Impl {
struct half_impl_t {
  using type = __half;
};

// The bits of a __half in constant expressions (B4b-HIP). ROCm's __half keeps
// its value in a protected anonymous union {_Float16 data; unsigned short
// __x;} and has no constexpr constructor (ROCm 6.4.3); clang rejects
// __builtin_bit_cast of a union during constant evaluation. So: write through
// this class's constexpr constructor (the defaulted base constructor, then an
// assignment that makes __x the active member) and a copy to __half; read
// through a pointer to the protected member, formed here. The read is a
// constant expression while __x is the active member, i.e. for values built
// this way and copies of them; at run time it reads the same bits as a
// memcpy. (__hip_bfloat16 has no union, so __builtin_bit_cast works for it.)
struct hip_half_bits_access : __half {
  KOKKOS_INLINE_FUNCTION constexpr explicit hip_half_bits_access(
      unsigned short u)
      : __half() {
    __x = u;
  }
  static constexpr unsigned short __half::*bits = &hip_half_bits_access::__x;
};
}  // namespace Impl
}  // namespace Kokkos

namespace Kokkos::Impl {
struct bhalf_impl_t {
  using type = __hip_bfloat16;
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_ENABLE_HIP
