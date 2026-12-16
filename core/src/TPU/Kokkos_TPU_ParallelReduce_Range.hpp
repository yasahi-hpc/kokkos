// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_PARALLELREDUCE_RANGE_HPP
#define KOKKOS_TPU_PARALLELREDUCE_RANGE_HPP

#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <type_traits>

namespace Kokkos::Impl {

template <class CombinedFunctorReducerType, class... Traits>
class ParallelReduce<CombinedFunctorReducerType,
                     Kokkos::RangePolicy<Traits...>,
                     Kokkos::Experimental::TPU> {
  using Policy      = Kokkos::RangePolicy<Traits...>;
  using WorkTag     = typename Policy::work_tag;
  using FunctorType = typename CombinedFunctorReducerType::functor_type;
  using ReducerType = typename CombinedFunctorReducerType::reducer_type;
  using Pointer     = typename ReducerType::pointer_type;
  using ValueType   = typename ReducerType::value_type;

  CombinedFunctorReducerType m_functor_reducer;
  Policy m_policy;
  Pointer m_result_ptr;
  bool m_result_is_host;

  template <class T>
  static constexpr bool is_supported_scalar() {
    return std::is_same_v<T, float> || std::is_same_v<T, double> ||
           std::is_same_v<T, Kokkos::Experimental::tpu_bfloat16_t> ||
           std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
           std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;
  }

  template <class TagType, class T>
  static constexpr bool is_traceable() {
    if constexpr (!is_supported_scalar<T>()) {
      return false;
    } else if constexpr (std::is_void_v<TagType>) {
      return std::is_invocable_v<
          FunctorType const&, Kokkos::Experimental::Impl::TPUTraceIndex,
          Kokkos::Experimental::Impl::TPUTraceAccum<T>&>;
    } else {
      return std::is_invocable_v<
          FunctorType const&, TagType const&,
          Kokkos::Experimental::Impl::TPUTraceIndex,
          Kokkos::Experimental::Impl::TPUTraceAccum<T>&>;
    }
  }

  Kokkos::Experimental::Impl::TPUReduceOp detect_reduce_op() const {
    using Kokkos::Experimental::Impl::TPUReduceOp;
    auto const& reducer = m_functor_reducer.get_reducer();

    ValueType a = static_cast<ValueType>(2);
    ValueType b = static_cast<ValueType>(3);
    reducer.join(&a, &b);
    if (a == static_cast<ValueType>(5)) {
      return TPUReduceOp::Add;
    }
    if (a == static_cast<ValueType>(6)) {
      return TPUReduceOp::Multiply;
    }

    ValueType c = static_cast<ValueType>(5);
    ValueType d = static_cast<ValueType>(3);
    reducer.join(&c, &d);
    if (a == static_cast<ValueType>(3) && c == static_cast<ValueType>(5)) {
      return TPUReduceOp::Maximum;
    }
    if (a == static_cast<ValueType>(2) && c == static_cast<ValueType>(3)) {
      return TPUReduceOp::Minimum;
    }

    return TPUReduceOp::Add;
  }

  void write_identity_result() const {
    auto const& reducer = m_functor_reducer.get_reducer();
    ValueType init_val{};
    reducer.init(&init_val);
    reducer.final(&init_val);

    if (m_result_ptr == nullptr) {
      return;
    }
    if (m_result_is_host) {
      *m_result_ptr = init_val;
    } else {
      Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                             Kokkos::Experimental::TPU>(
          m_policy.space(), m_result_ptr, &init_val, sizeof(ValueType));
    }
  }

 public:
  template <class ViewType>
  ParallelReduce(CombinedFunctorReducerType const& functor_reducer,
                 Policy const& policy, ViewType const& result)
      : m_functor_reducer(functor_reducer),
        m_policy(policy),
        m_result_ptr(result.data()),
        m_result_is_host(
            Kokkos::SpaceAccessibility<
                Kokkos::HostSpace,
                typename ViewType::memory_space>::accessible) {}

  void execute() const {
    const int64_t begin = static_cast<int64_t>(m_policy.begin());
    const int64_t end   = static_cast<int64_t>(m_policy.end());
    if (end <= begin) {
      write_identity_result();
      return;
    }

    if constexpr (is_traceable<WorkTag, ValueType>()) {
      using DtypeTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<ValueType>;
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
      Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};
      Kokkos::Experimental::Impl::TPUTraceAccum<ValueType> accum(
          &builder, detect_reduce_op());

      if constexpr (std::is_void_v<WorkTag>) {
        m_functor_reducer.get_functor()(idx, accum);
      } else {
        const WorkTag tag{};
        m_functor_reducer.get_functor()(tag, idx, accum);
      }

      if (!accum.has_value()) {
        write_identity_result();
        return;
      }

      const std::string reduced_ssa =
          builder.emit_reduce(accum.ssa(), DtypeTraits::dtype,
                              DtypeTraits::mlir_type, accum.reduce_op());
      builder.record_scalar_output(m_result_ptr, DtypeTraits::dtype,
                                   DtypeTraits::mlir_type, m_result_is_host,
                                   reduced_ssa);

      const std::string mlir = builder.build_mlir("kokkos_tpu_parallel_reduce");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());

      if (m_result_is_host && m_result_ptr != nullptr) {
        m_functor_reducer.get_reducer().final(m_result_ptr);
      }
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelReduce<RangePolicy> requires a "
          "StableHLO-traceable functor (e.g., `[=](auto i, auto& acc)` using "
          "Kokkos::Experimental::tpu_view) with float/double/int32_t/int64_t "
          "scalar result");
    }
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_PARALLELREDUCE_RANGE_HPP
