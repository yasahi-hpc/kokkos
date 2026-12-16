// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_PARALLELFOR_RANGE_HPP
#define KOKKOS_TPU_PARALLELFOR_RANGE_HPP

#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <type_traits>
#include <vector>

namespace Kokkos::Impl {

template <class ViewType, class Layout, class ExecSpace, int Rank,
          typename iType>
struct ViewFill;

template <class T>
struct IsTPUViewFill : std::false_type {};

template <class ViewType, class Layout, class ExecSpace, int Rank,
          typename iType>
struct IsTPUViewFill<ViewFill<ViewType, Layout, ExecSpace, Rank, iType>>
    : std::true_type {};

template <class ViewType, class ValueType>
void tpu_execute_contiguous_view_fill(Kokkos::Experimental::TPU const& space,
                                      ViewType const& view,
                                      ValueType const& val) {
  const size_t total_elems = view.size();
  if (total_elems == 0) {
    return;
  }
  if (!view.span_is_contiguous()) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: ViewFill currently requires a contiguous "
        "View");
  }

  using ScalarT = std::remove_cv_t<ValueType>;
  if constexpr (std::is_same_v<ScalarT, float> ||
                std::is_same_v<ScalarT, double> ||
                std::is_same_v<ScalarT, int32_t> ||
                std::is_same_v<ScalarT, int64_t>) {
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
  } else {
    std::vector<ScalarT> host_buf(total_elems, val);
    Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                           Kokkos::Experimental::TPU>(
        space, const_cast<void*>(static_cast<const void*>(view.data())),
        host_buf.data(), total_elems * sizeof(ScalarT));
  }
}

template <class Functor, class... Traits>
class ParallelFor<Functor, Kokkos::RangePolicy<Traits...>,
                  Kokkos::Experimental::TPU> {
  using Policy  = Kokkos::RangePolicy<Traits...>;
  using WorkTag = typename Policy::work_tag;

  Functor m_functor;
  Policy m_policy;

  template <class TagType>
  static constexpr bool is_traceable() {
    if constexpr (std::is_void_v<TagType>) {
      return std::is_invocable_v<Functor const&,
                                 Kokkos::Experimental::Impl::TPUTraceIndex>;
    } else {
      return std::is_invocable_v<Functor const&, TagType const&,
                                 Kokkos::Experimental::Impl::TPUTraceIndex>;
    }
  }

 public:
  ParallelFor(Functor const& functor, Policy const& policy)
      : m_functor(functor), m_policy(policy) {}

  void execute() const {
    const int64_t begin = static_cast<int64_t>(m_policy.begin());
    const int64_t end   = static_cast<int64_t>(m_policy.end());
    if (end <= begin) {
      return;
    }

    if constexpr (IsTPUViewFill<Functor>::value) {
      tpu_execute_contiguous_view_fill(m_policy.space(), m_functor.a,
                                       m_functor.val);
    } else if constexpr (is_traceable<WorkTag>()) {
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
      Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};

      if constexpr (std::is_void_v<WorkTag>) {
        m_functor(idx);
      } else {
        const WorkTag tag{};
        m_functor(tag, idx);
      }

      if (!builder.has_outputs()) {
        return;
      }

      const std::string mlir = builder.build_mlir("kokkos_tpu_parallel_for");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelFor<RangePolicy> requires a "
          "StableHLO-traceable functor (e.g., generic lambda `[=](auto i)` "
          "using Kokkos::Experimental::tpu_view)");
    }
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_PARALLELFOR_RANGE_HPP
