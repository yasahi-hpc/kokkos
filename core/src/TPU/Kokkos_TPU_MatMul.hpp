// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_MATMUL_HPP
#define KOKKOS_TPU_MATMUL_HPP

#include <Kokkos_Layout.hpp>
#include <Kokkos_View.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <impl/Kokkos_Error.hpp>
#include <impl/Kokkos_Profiling.hpp>

#include <cstdint>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace Kokkos::Experimental {

namespace Impl {

inline std::string tpu_matmul_tensor_type(std::vector<int64_t> const& dims,
                                          const char* mlir_type) {
  std::ostringstream oss;
  oss << "tensor<";
  for (int64_t d : dims) {
    oss << d << "x";
  }
  oss << mlir_type << ">";
  return oss.str();
}

struct TPUScopedProfileRegion {
  explicit TPUScopedProfileRegion(const char* name) {
    Kokkos::Tools::pushRegion(name);
  }
  ~TPUScopedProfileRegion() { Kokkos::Tools::popRegion(); }
};

}  // namespace Impl

/**
 * \brief Native TPU MXU matrix multiplication C = A @ B via
 * `stablehlo.dot_general`.
 *
 * Supports contiguous rank-2 `TPUSpace` Views with `LayoutRight` or
 * `LayoutLeft` and StableHLO numeric types (`float`, `double`,
 * `tpu_bfloat16_t`, including mixed-precision `BF16 x BF16 -> F32`).
 */
template <class ViewC, class ViewA, class ViewB>
void tpu_matmul(TPU const& exec, ViewC const& C, ViewA const& A,
                ViewB const& B) {
  static_assert(ViewA::rank == 2 && ViewB::rank == 2 && ViewC::rank == 2,
                "tpu_matmul requires rank-2 Kokkos::Views");
  static_assert(std::is_same_v<typename ViewA::memory_space, TPUSpace> &&
                    std::is_same_v<typename ViewB::memory_space, TPUSpace> &&
                    std::is_same_v<typename ViewC::memory_space, TPUSpace>,
                "tpu_matmul requires Kokkos::Experimental::TPUSpace Views");

  if (!A.span_is_contiguous() || !B.span_is_contiguous() ||
      !C.span_is_contiguous()) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::tpu_matmul requires contiguous rank-2 Views");
  }

  const int64_t M = static_cast<int64_t>(A.extent(0));
  const int64_t K = static_cast<int64_t>(A.extent(1));
  const int64_t N = static_cast<int64_t>(B.extent(1));
  if (static_cast<int64_t>(B.extent(0)) != K ||
      static_cast<int64_t>(C.extent(0)) != M ||
      static_cast<int64_t>(C.extent(1)) != N) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::tpu_matmul: incompatible matrix dimensions");
  }
  if (M == 0 || N == 0 || K == 0) {
    return;
  }

  using TA = Impl::TPUDtypeTraits<typename ViewA::non_const_value_type>;
  using TB = Impl::TPUDtypeTraits<typename ViewB::non_const_value_type>;
  using TC = Impl::TPUDtypeTraits<typename ViewC::non_const_value_type>;

  constexpr bool a_left =
      std::is_same_v<typename ViewA::array_layout, Kokkos::LayoutLeft>;
  constexpr bool b_left =
      std::is_same_v<typename ViewB::array_layout, Kokkos::LayoutLeft>;
  constexpr bool c_left =
      std::is_same_v<typename ViewC::array_layout, Kokkos::LayoutLeft>;

  const std::vector<int64_t> a_dims = a_left ? std::vector<int64_t>{K, M}
                                             : std::vector<int64_t>{M, K};
  const std::vector<int64_t> b_dims = b_left ? std::vector<int64_t>{N, K}
                                             : std::vector<int64_t>{K, N};
  const std::vector<int64_t> c_dims = c_left ? std::vector<int64_t>{N, M}
                                             : std::vector<int64_t>{M, N};

  const int a_k_dim = a_left ? 0 : 1;
  const int b_k_dim = b_left ? 1 : 0;

  const std::string a_ty   = Impl::tpu_matmul_tensor_type(a_dims, TA::mlir_type);
  const std::string b_ty   = Impl::tpu_matmul_tensor_type(b_dims, TB::mlir_type);
  const std::string dot_ty = Impl::tpu_matmul_tensor_type({M, N}, TC::mlir_type);
  const std::string c_ty   = Impl::tpu_matmul_tensor_type(c_dims, TC::mlir_type);

  std::ostringstream mlir;
  mlir << "module @kokkos_tpu_matmul {\n";
  mlir << "  func.func public @main(%arg0: " << a_ty << ", %arg1: " << b_ty
       << ") -> (" << c_ty << ") {\n";
  mlir << "    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = ["
       << a_k_dim << "] x [" << b_k_dim << "] : (" << a_ty << ", " << b_ty
       << ") -> " << dot_ty << "\n";
  if constexpr (c_left) {
    mlir << "    %1 = stablehlo.transpose %0, dims = [1, 0] : (" << dot_ty
         << ") -> " << c_ty << "\n";
    mlir << "    return %1 : " << c_ty << "\n";
  } else {
    mlir << "    return %0 : " << c_ty << "\n";
  }
  mlir << "  }\n}\n";

  std::vector<TPUTensorArg> inputs{
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(A.data())),
                   TA::dtype, a_dims, /*is_host=*/false},
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(B.data())),
                   TB::dtype, b_dims, /*is_host=*/false}};
  std::vector<TPUTensorArg> outputs{
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(C.data())),
                   TC::dtype, c_dims, /*is_host=*/false}};

  Impl::TPUScopedProfileRegion region("Kokkos::Experimental::tpu_matmul");
  tpu_execute_stablehlo(exec, mlir.str(), inputs, outputs);
}

/**
 * \brief Native TPU matrix-vector product y = A @ x via `stablehlo.dot_general`.
 */
template <class ViewY, class ViewA, class ViewX>
void tpu_matvec(TPU const& exec, ViewY const& y, ViewA const& A,
                ViewX const& x) {
  static_assert(ViewA::rank == 2 && ViewX::rank == 1 && ViewY::rank == 1,
                "tpu_matvec requires rank-2 A and rank-1 x, y Kokkos::Views");
  static_assert(std::is_same_v<typename ViewA::memory_space, TPUSpace> &&
                    std::is_same_v<typename ViewX::memory_space, TPUSpace> &&
                    std::is_same_v<typename ViewY::memory_space, TPUSpace>,
                "tpu_matvec requires Kokkos::Experimental::TPUSpace Views");

  if (!A.span_is_contiguous() || !x.span_is_contiguous() ||
      !y.span_is_contiguous()) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::tpu_matvec requires contiguous Views");
  }

  const int64_t M = static_cast<int64_t>(A.extent(0));
  const int64_t K = static_cast<int64_t>(A.extent(1));
  if (static_cast<int64_t>(x.extent(0)) != K ||
      static_cast<int64_t>(y.extent(0)) != M) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::tpu_matvec: incompatible dimensions");
  }
  if (M == 0 || K == 0) {
    return;
  }

  using TA = Impl::TPUDtypeTraits<typename ViewA::non_const_value_type>;
  using TX = Impl::TPUDtypeTraits<typename ViewX::non_const_value_type>;
  using TY = Impl::TPUDtypeTraits<typename ViewY::non_const_value_type>;

  constexpr bool a_left =
      std::is_same_v<typename ViewA::array_layout, Kokkos::LayoutLeft>;
  const std::vector<int64_t> a_dims = a_left ? std::vector<int64_t>{K, M}
                                             : std::vector<int64_t>{M, K};
  const int a_k_dim = a_left ? 0 : 1;

  const std::string a_ty = Impl::tpu_matmul_tensor_type(a_dims, TA::mlir_type);
  const std::string x_ty = Impl::tpu_matmul_tensor_type({K}, TX::mlir_type);
  const std::string y_ty = Impl::tpu_matmul_tensor_type({M}, TY::mlir_type);

  std::ostringstream mlir;
  mlir << "module @kokkos_tpu_matvec {\n";
  mlir << "  func.func public @main(%arg0: " << a_ty << ", %arg1: " << x_ty
       << ") -> (" << y_ty << ") {\n";
  mlir << "    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = ["
       << a_k_dim << "] x [0] : (" << a_ty << ", " << x_ty << ") -> " << y_ty
       << "\n";
  mlir << "    return %0 : " << y_ty << "\n";
  mlir << "  }\n}\n";

  std::vector<TPUTensorArg> inputs{
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(A.data())),
                   TA::dtype, a_dims, /*is_host=*/false},
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(x.data())),
                   TX::dtype, {K}, /*is_host=*/false}};
  std::vector<TPUTensorArg> outputs{
      TPUTensorArg{const_cast<void*>(static_cast<const void*>(y.data())),
                   TY::dtype, {M}, /*is_host=*/false}};

  Impl::TPUScopedProfileRegion region("Kokkos::Experimental::tpu_matvec");
  tpu_execute_stablehlo(exec, mlir.str(), inputs, outputs);
}

}  // namespace Kokkos::Experimental

#endif  // KOKKOS_TPU_MATMUL_HPP
