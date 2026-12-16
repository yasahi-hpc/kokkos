// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_PARALLELFOR_RANGE_HPP
#define KOKKOS_TPU_PARALLELFOR_RANGE_HPP

#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <TPU/Kokkos_TPU_ViewOps.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <type_traits>

namespace Kokkos::Impl {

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
      tpu_execute_view_fill(m_policy.space(), m_functor.a, m_functor.val);
    } else if constexpr (IsTPUViewCopy<Functor>::value) {
      tpu_execute_view_copy(m_policy.space(), m_functor.a, m_functor.b);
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
