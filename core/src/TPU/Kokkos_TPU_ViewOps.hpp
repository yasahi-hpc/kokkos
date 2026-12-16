// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_VIEWOPS_HPP
#define KOKKOS_TPU_VIEWOPS_HPP

#include <Kokkos_Layout.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <impl/Kokkos_Error.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace Kokkos::Impl {

template <class ViewType, class Layout, class ExecSpace, int Rank,
          typename iType>
struct ViewFill;

template <class ViewTypeA, class ViewTypeB, class Layout, class ExecSpace,
          int Rank, typename iType>
struct ViewCopy;

template <class T>
struct IsTPUViewFill : std::false_type {};

template <class ViewType, class Layout, class ExecSpace, int Rank,
          typename iType>
struct IsTPUViewFill<ViewFill<ViewType, Layout, ExecSpace, Rank, iType>>
    : std::true_type {};

template <class T>
struct IsTPUViewCopy : std::false_type {};

template <class ViewTypeA, class ViewTypeB, class Layout, class ExecSpace,
          int Rank, typename iType>
struct IsTPUViewCopy<
    ViewCopy<ViewTypeA, ViewTypeB, Layout, ExecSpace, Rank, iType>>
    : std::true_type {};

namespace TPUViewOpsDetail {

template <class T>
constexpr bool is_stablehlo_dtype_v =
    std::is_same_v<std::remove_cv_t<T>, float> ||
    std::is_same_v<std::remove_cv_t<T>, double> ||
    std::is_same_v<std::remove_cv_t<T>, Kokkos::Experimental::tpu_bfloat16_t> ||
    std::is_same_v<std::remove_cv_t<T>, int32_t> ||
    std::is_same_v<std::remove_cv_t<T>, uint32_t> ||
    std::is_same_v<std::remove_cv_t<T>, int64_t> ||
    std::is_same_v<std::remove_cv_t<T>, uint64_t>;

template <class ViewType>
bool compute_contiguous_memory_order(ViewType const& view,
                                     std::vector<int>& mem_order,
                                     std::vector<int64_t>& mem_dims) {
  constexpr int R = static_cast<int>(ViewType::rank);
  if (!view.span_is_contiguous()) {
    return false;
  }
  mem_order.resize(R);
  mem_dims.resize(R);
  if constexpr (R == 0) {
    return true;
  }

  using Layout = typename ViewType::array_layout;
  if constexpr (std::is_same_v<Layout, Kokkos::LayoutRight>) {
    for (int i = 0; i < R; ++i) {
      mem_order[i] = i;
      mem_dims[i]  = static_cast<int64_t>(view.extent(i));
    }
    return true;
  } else if constexpr (std::is_same_v<Layout, Kokkos::LayoutLeft>) {
    for (int i = 0; i < R; ++i) {
      mem_order[i] = R - 1 - i;
      mem_dims[i]  = static_cast<int64_t>(view.extent(R - 1 - i));
    }
    return true;
  } else {
    std::vector<size_t> strides(R);
    std::vector<size_t> extents(R);
    for (int i = 0; i < R; ++i) {
      strides[i]   = view.stride(i);
      extents[i]   = view.extent(i);
      mem_order[i] = i;
    }
    std::stable_sort(mem_order.begin(), mem_order.end(), [&](int a, int b) {
      if (strides[a] != strides[b]) {
        return strides[a] > strides[b];
      }
      return a < b;
    });
    size_t expected_stride = 1;
    for (int m = R - 1; m >= 0; --m) {
      const int axis = mem_order[m];
      if (extents[axis] > 1 && strides[axis] != expected_stride) {
        return false;
      }
      expected_stride *= extents[axis];
      mem_dims[m] = static_cast<int64_t>(extents[axis]);
    }
    return true;
  }
}

inline std::string format_tensor_type(std::vector<int64_t> const& dims,
                                      const char* elem_type) {
  std::ostringstream oss;
  oss << "tensor<";
  for (int64_t d : dims) {
    oss << d << "x";
  }
  oss << elem_type << ">";
  return oss.str();
}

}  // namespace TPUViewOpsDetail

template <class ViewType, class ValueType>
void tpu_execute_view_fill(Kokkos::Experimental::TPU const& space,
                           ViewType const& view, ValueType const& val) {
  const size_t total_elems = view.size();
  if (total_elems == 0) {
    return;
  }

  using ScalarT = std::remove_cv_t<ValueType>;
  if (view.span_is_contiguous()) {
    if constexpr (TPUViewOpsDetail::is_stablehlo_dtype_v<ScalarT>) {
      using DtypeTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<ScalarT>;
      const int64_t n   = static_cast<int64_t>(total_elems);
      ScalarT scalar    = val;

      Kokkos::Experimental::Impl::TPUTraceBuilder builder(0, n);
      const std::string fill_ssa = builder.add_scalar_broadcast(scalar);
      builder.record_view_output(
          const_cast<void*>(static_cast<const void*>(view.data())),
          DtypeTraits::dtype, DtypeTraits::mlir_type, n, fill_ssa);

      const std::string mlir = builder.build_mlir("kokkos_tpu_view_fill");
      Kokkos::Experimental::tpu_execute_stablehlo(
          space, mlir, builder.inputs(), builder.outputs());
      return;
    } else {
      std::vector<ScalarT> host_buf(total_elems, val);
      Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                             Kokkos::Experimental::TPU>(
          space, const_cast<void*>(static_cast<const void*>(view.data())),
          host_buf.data(), total_elems * sizeof(ScalarT));
      return;
    }
  }

  // Non-contiguous (strided) ViewFill fallback: download minimal bounding span,
  // fill exact strided coordinates preserving surrounding elements, upload.
  constexpr int R     = static_cast<int>(ViewType::rank);
  const size_t span   = view.span();
  const size_t nbytes = span * sizeof(ScalarT);
  void* dst_ptr       = const_cast<void*>(static_cast<const void*>(view.data()));

  std::vector<ScalarT> host_buf(span);
  Kokkos::Impl::DeepCopy<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPU>(space, host_buf.data(),
                                                    dst_ptr, nbytes);

  std::array<size_t, (R > 0 ? R : 1)> extents{};
  std::array<size_t, (R > 0 ? R : 1)> strides{};
  std::array<size_t, (R > 0 ? R : 1)> idx{};
  for (int k = 0; k < R; ++k) {
    extents[k] = view.extent(k);
    strides[k] = view.stride(k);
    idx[k]     = 0;
  }

  for (size_t linear = 0; linear < total_elems; ++linear) {
    size_t off = 0;
    for (int k = 0; k < R; ++k) {
      off += idx[k] * strides[k];
    }
    host_buf[off] = val;
    for (int k = R - 1; k >= 0; --k) {
      if (++idx[k] < extents[k]) {
        break;
      }
      idx[k] = 0;
    }
  }

  Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                         Kokkos::Experimental::TPU>(space, dst_ptr,
                                                    host_buf.data(), nbytes);
}

template <class DstView, class SrcView>
void tpu_execute_view_copy(Kokkos::Experimental::TPU const& space,
                           DstView const& dst, SrcView const& src) {
  static_assert(static_cast<int>(DstView::rank) ==
                    static_cast<int>(SrcView::rank),
                "Kokkos::Experimental::TPU: ViewCopy rank mismatch");
  constexpr int R          = static_cast<int>(DstView::rank);
  const size_t total_elems = dst.size();
  if (total_elems == 0) {
    return;
  }

  using DstScalar = std::remove_cv_t<typename DstView::value_type>;
  using SrcScalar = std::remove_cv_t<typename SrcView::value_type>;

  void* dst_ptr = const_cast<void*>(static_cast<const void*>(dst.data()));
  void* src_ptr = const_cast<void*>(static_cast<const void*>(src.data()));

  // Fast path: both views are contiguous with StableHLO dtypes -> execute
  // directly on TPU HBM via cached StableHLO transpose / convert (0 D2H).
  if constexpr (TPUViewOpsDetail::is_stablehlo_dtype_v<DstScalar> &&
                TPUViewOpsDetail::is_stablehlo_dtype_v<SrcScalar>) {
    std::vector<int> src_order;
    std::vector<int64_t> src_dims;
    std::vector<int> dst_order;
    std::vector<int64_t> dst_dims;
    if (TPUViewOpsDetail::compute_contiguous_memory_order(src, src_order,
                                                          src_dims) &&
        TPUViewOpsDetail::compute_contiguous_memory_order(dst, dst_order,
                                                          dst_dims)) {
      std::vector<int> src_pos(R, 0);
      for (int m = 0; m < R; ++m) {
        src_pos[src_order[m]] = m;
      }
      std::vector<int> perm(R, 0);
      bool is_identity_perm = true;
      for (int m = 0; m < R; ++m) {
        perm[m] = src_pos[dst_order[m]];
        if (perm[m] != m) {
          is_identity_perm = false;
        }
      }

      if (is_identity_perm && std::is_same_v<DstScalar, SrcScalar>) {
        if (dst_ptr != src_ptr) {
          Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace,
                                 Kokkos::Experimental::TPUSpace,
                                 Kokkos::Experimental::TPU>(
              space, dst_ptr, src_ptr, total_elems * sizeof(DstScalar));
        }
        return;
      }

      using SrcTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<SrcScalar>;
      using DstTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<DstScalar>;

      const std::string src_ty = TPUViewOpsDetail::format_tensor_type(
          src_dims, SrcTraits::mlir_type);
      const std::string src_dst_ty = TPUViewOpsDetail::format_tensor_type(
          src_dims, DstTraits::mlir_type);
      const std::string dst_ty = TPUViewOpsDetail::format_tensor_type(
          dst_dims, DstTraits::mlir_type);

      std::ostringstream mlir;
      mlir << "module @kokkos_tpu_view_copy {\n";
      mlir << "  func.func public @main(%arg0: " << src_ty << ") -> (" << dst_ty
           << ") {\n";

      std::string cur = "%arg0";
      int next_ssa    = 0;
      if constexpr (!std::is_same_v<DstScalar, SrcScalar>) {
        const std::string conv = "%" + std::to_string(next_ssa++);
        mlir << "    " << conv << " = stablehlo.convert " << cur << " : ("
             << src_ty << ") -> " << src_dst_ty << "\n";
        cur = conv;
      }
      if (!is_identity_perm) {
        const std::string tr = "%" + std::to_string(next_ssa++);
        mlir << "    " << tr << " = stablehlo.transpose " << cur
             << ", dims = [";
        for (int m = 0; m < R; ++m) {
          if (m > 0) mlir << ", ";
          mlir << perm[m];
        }
        mlir << "] : (" << src_dst_ty << ") -> " << dst_ty << "\n";
        cur = tr;
      }
      mlir << "    return " << cur << " : " << dst_ty << "\n";
      mlir << "  }\n}\n";

      std::vector<Kokkos::Experimental::TPUTensorArg> inputs{
          Kokkos::Experimental::TPUTensorArg{src_ptr, SrcTraits::dtype,
                                             src_dims, /*is_host=*/false}};
      std::vector<Kokkos::Experimental::TPUTensorArg> outputs{
          Kokkos::Experimental::TPUTensorArg{dst_ptr, DstTraits::dtype,
                                             dst_dims, /*is_host=*/false}};
      Kokkos::Experimental::tpu_execute_stablehlo(space, mlir.str(), inputs,
                                                  outputs);
      return;
    }
  }

  // General fallback for non-contiguous strided views or non-StableHLO POD
  // types: download minimal bounding spans, copy exact ND coordinates, upload.
  const size_t src_span = src.span();
  const size_t dst_span = dst.span();
  std::vector<SrcScalar> h_src(src_span);
  Kokkos::Impl::DeepCopy<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPU>(
      space, h_src.data(), src_ptr, src_span * sizeof(SrcScalar));

  std::vector<DstScalar> h_dst(dst_span);
  if (!dst.span_is_contiguous()) {
    Kokkos::Impl::DeepCopy<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace,
                           Kokkos::Experimental::TPU>(
        space, h_dst.data(), dst_ptr, dst_span * sizeof(DstScalar));
  }

  std::array<size_t, (R > 0 ? R : 1)> extents{};
  std::array<size_t, (R > 0 ? R : 1)> src_strides{};
  std::array<size_t, (R > 0 ? R : 1)> dst_strides{};
  std::array<size_t, (R > 0 ? R : 1)> idx{};
  for (int k = 0; k < R; ++k) {
    extents[k]     = dst.extent(k);
    src_strides[k] = src.stride(k);
    dst_strides[k] = dst.stride(k);
    idx[k]         = 0;
  }

  for (size_t linear = 0; linear < total_elems; ++linear) {
    size_t s_off = 0;
    size_t d_off = 0;
    for (int k = 0; k < R; ++k) {
      s_off += idx[k] * src_strides[k];
      d_off += idx[k] * dst_strides[k];
    }
    h_dst[d_off] = static_cast<DstScalar>(h_src[s_off]);
    for (int k = R - 1; k >= 0; --k) {
      if (++idx[k] < extents[k]) {
        break;
      }
      idx[k] = 0;
    }
  }

  Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                         Kokkos::Experimental::TPU>(
      space, dst_ptr, h_dst.data(), dst_span * sizeof(DstScalar));
}

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_VIEWOPS_HPP
