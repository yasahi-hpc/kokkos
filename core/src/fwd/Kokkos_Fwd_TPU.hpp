// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_FWD_HPP_
#define KOKKOS_TPU_FWD_HPP_

#if defined(KOKKOS_ENABLE_TPU)
namespace Kokkos::Experimental {
class TPU;       ///< TPU execution space (OpenXLA PJRT).
class TPUSpace;  ///< TPU device memory space (HBM via PJRT).
}  // namespace Kokkos::Experimental
#endif

#endif  // KOKKOS_TPU_FWD_HPP_
