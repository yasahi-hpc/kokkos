// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_STABLEHLO_HPP
#define KOKKOS_TPU_STABLEHLO_HPP

#include <TPU/Kokkos_TPU.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace Kokkos::Experimental {

enum class TPUDtype {
  U8,
  S32,
  S64,
  F32,
  F64,
};

struct TPUTensorArg {
  void* ptr       = nullptr;
  TPUDtype dtype  = TPUDtype::F32;
  std::vector<int64_t> dims;
  bool is_host    = false;
};

/**
 * \brief Compile (with per-instance caching) and execute a StableHLO MLIR
 * module on the given TPU execution space.
 *
 * Each input/output TPUTensorArg may point either to a TPUSpace device buffer
 * (`is_host == false`, e.g., `view.data()`) or to a host buffer/scalar
 * (`is_host == true`).
 */
void tpu_execute_stablehlo(TPU const& exec, std::string const& mlir_module,
                           std::vector<TPUTensorArg> const& inputs,
                           std::vector<TPUTensorArg> const& outputs);

}  // namespace Kokkos::Experimental

#endif  // KOKKOS_TPU_STABLEHLO_HPP
