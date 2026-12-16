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

namespace TPUReduceDetail {

template <class T>
struct IsMinMaxScalar : std::false_type {};

template <class Scalar>
struct IsMinMaxScalar<Kokkos::MinMaxScalar<Scalar>> : std::true_type {
  using scalar_type = Scalar;
};

template <class T>
struct IsValLocScalar : std::false_type {};

template <class Scalar, class Index>
struct IsValLocScalar<Kokkos::ValLocScalar<Scalar, Index>> : std::true_type {
  using scalar_type = Scalar;
  using index_type  = Index;
};

template <class T>
constexpr bool is_supported_reduce_scalar_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, Kokkos::Experimental::tpu_bfloat16_t> ||
    std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
    std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;

template <class I>
constexpr bool is_supported_loc_index_v =
    std::is_same_v<I, int32_t> || std::is_same_v<I, uint32_t> ||
    std::is_same_v<I, int64_t> || std::is_same_v<I, uint64_t>;

template <class FunctorType, class TagType, class AccumType>
constexpr bool is_reduce_invocable_v = [] {
  if constexpr (std::is_void_v<TagType>) {
    return std::is_invocable_v<FunctorType const&,
                               Kokkos::Experimental::Impl::TPUTraceIndex,
                               AccumType&>;
  } else {
    return std::is_invocable_v<FunctorType const&, TagType const&,
                               Kokkos::Experimental::Impl::TPUTraceIndex,
                               AccumType&>;
  }
}();

template <class FunctorType, class TagType, class AccumType>
void invoke_reduce_functor(FunctorType const& functor,
                           Kokkos::Experimental::Impl::TPUTraceIndex idx,
                           AccumType& accum) {
  if constexpr (std::is_void_v<TagType>) {
    functor(idx, accum);
  } else {
    const TagType tag{};
    functor(tag, idx, accum);
  }
}

}  // namespace TPUReduceDetail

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

  template <class Scalar, class Index>
  bool detect_is_max_loc() const {
    auto const& reducer = m_functor_reducer.get_reducer();
    Kokkos::ValLocScalar<Scalar, Index> a{static_cast<Scalar>(2),
                                          static_cast<Index>(0)};
    Kokkos::ValLocScalar<Scalar, Index> b{static_cast<Scalar>(3),
                                          static_cast<Index>(1)};
    reducer.join(&a, &b);
    return a.val == static_cast<Scalar>(3);
  }

  void write_result_value(ValueType const& val) const {
    if (m_result_ptr == nullptr) {
      return;
    }
    if (m_result_is_host) {
      *m_result_ptr = val;
    } else {
      Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                             Kokkos::Experimental::TPU>(
          m_policy.space(), m_result_ptr, &val, sizeof(ValueType));
    }
  }

  void write_identity_result() const {
    auto const& reducer = m_functor_reducer.get_reducer();
    ValueType init_val{};
    reducer.init(&init_val);
    reducer.final(&init_val);
    write_result_value(init_val);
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

    if constexpr (TPUReduceDetail::IsMinMaxScalar<ValueType>::value) {
      using Scalar =
          typename TPUReduceDetail::IsMinMaxScalar<ValueType>::scalar_type;
      if constexpr (TPUReduceDetail::is_supported_reduce_scalar_v<Scalar> &&
                    TPUReduceDetail::is_reduce_invocable_v<
                        FunctorType, WorkTag,
                        Kokkos::Experimental::Impl::TPUTraceMinMaxAccum<
                            Scalar>>) {
        using DtypeTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<Scalar>;
        Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
        Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};
        Kokkos::Experimental::Impl::TPUTraceMinMaxAccum<Scalar> accum(&builder);

        TPUReduceDetail::invoke_reduce_functor<FunctorType, WorkTag>(
            m_functor_reducer.get_functor(), idx, accum);

        if (!accum.min_val.has_value() || !accum.max_val.has_value()) {
          write_identity_result();
          return;
        }

        const std::string min_ssa = builder.emit_reduce(
            accum.min_val.ssa(), DtypeTraits::dtype, DtypeTraits::mlir_type,
            Kokkos::Experimental::Impl::TPUReduceOp::Minimum);
        const std::string max_ssa = builder.emit_reduce(
            accum.max_val.ssa(), DtypeTraits::dtype, DtypeTraits::mlir_type,
            Kokkos::Experimental::Impl::TPUReduceOp::Maximum);

        ValueType host_out{};
        Scalar* min_ptr =
            (m_result_is_host && m_result_ptr != nullptr)
                ? &m_result_ptr->min_val
                : &host_out.min_val;
        Scalar* max_ptr =
            (m_result_is_host && m_result_ptr != nullptr)
                ? &m_result_ptr->max_val
                : &host_out.max_val;

        builder.record_scalar_output(min_ptr, DtypeTraits::dtype,
                                     DtypeTraits::mlir_type, /*is_host=*/true,
                                     min_ssa);
        builder.record_scalar_output(max_ptr, DtypeTraits::dtype,
                                     DtypeTraits::mlir_type, /*is_host=*/true,
                                     max_ssa);

        const std::string mlir =
            builder.build_mlir("kokkos_tpu_parallel_reduce_minmax");
        Kokkos::Experimental::tpu_execute_stablehlo(
            m_policy.space(), mlir, builder.inputs(), builder.outputs());

        if (!m_result_is_host) {
          write_result_value(host_out);
        } else if (m_result_ptr != nullptr) {
          m_functor_reducer.get_reducer().final(m_result_ptr);
        }
        return;
      }
    } else if constexpr (TPUReduceDetail::IsValLocScalar<ValueType>::value) {
      using Scalar =
          typename TPUReduceDetail::IsValLocScalar<ValueType>::scalar_type;
      using Index =
          typename TPUReduceDetail::IsValLocScalar<ValueType>::index_type;
      if constexpr (TPUReduceDetail::is_supported_reduce_scalar_v<Scalar> &&
                    TPUReduceDetail::is_supported_loc_index_v<Index> &&
                    TPUReduceDetail::is_reduce_invocable_v<
                        FunctorType, WorkTag,
                        Kokkos::Experimental::Impl::TPUTraceValLocAccum<
                            Scalar, Index>>) {
        using ValTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<Scalar>;
        using LocTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<Index>;
        const bool is_max = detect_is_max_loc<Scalar, Index>();

        Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
        Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};
        Kokkos::Experimental::Impl::TPUTraceValLocAccum<Scalar, Index> accum(
            &builder, is_max ? Kokkos::Experimental::Impl::TPUReduceOp::Maximum
                             : Kokkos::Experimental::Impl::TPUReduceOp::Minimum);

        TPUReduceDetail::invoke_reduce_functor<FunctorType, WorkTag>(
            m_functor_reducer.get_functor(), idx, accum);

        if (!accum.val.has_value()) {
          write_identity_result();
          return;
        }
        if (!accum.loc.has_value()) {
          accum.loc = idx;
        }

        const auto [val_out_ssa, loc_out_ssa] = builder.emit_reduce_val_loc(
            accum.val.ssa(), accum.loc.ssa(), ValTraits::dtype,
            ValTraits::mlir_type, ValTraits::compare_kind, LocTraits::dtype,
            LocTraits::mlir_type, LocTraits::compare_kind, is_max);

        ValueType host_out{};
        Scalar* val_ptr =
            (m_result_is_host && m_result_ptr != nullptr) ? &m_result_ptr->val
                                                          : &host_out.val;
        Index* loc_ptr =
            (m_result_is_host && m_result_ptr != nullptr) ? &m_result_ptr->loc
                                                          : &host_out.loc;

        builder.record_scalar_output(val_ptr, ValTraits::dtype,
                                     ValTraits::mlir_type, /*is_host=*/true,
                                     val_out_ssa);
        builder.record_scalar_output(loc_ptr, LocTraits::dtype,
                                     LocTraits::mlir_type, /*is_host=*/true,
                                     loc_out_ssa);

        const std::string mlir =
            builder.build_mlir(is_max ? "kokkos_tpu_parallel_reduce_maxloc"
                                      : "kokkos_tpu_parallel_reduce_minloc");
        Kokkos::Experimental::tpu_execute_stablehlo(
            m_policy.space(), mlir, builder.inputs(), builder.outputs());

        if (!m_result_is_host) {
          write_result_value(host_out);
        } else if (m_result_ptr != nullptr) {
          m_functor_reducer.get_reducer().final(m_result_ptr);
        }
        return;
      }
    } else if constexpr (TPUReduceDetail::is_supported_reduce_scalar_v<
                             ValueType> &&
                         TPUReduceDetail::is_reduce_invocable_v<
                             FunctorType, WorkTag,
                             Kokkos::Experimental::Impl::TPUTraceAccum<
                                 ValueType>>) {
      using DtypeTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<ValueType>;
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
      Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};
      Kokkos::Experimental::Impl::TPUTraceAccum<ValueType> accum(
          &builder, detect_reduce_op());

      TPUReduceDetail::invoke_reduce_functor<FunctorType, WorkTag>(
          m_functor_reducer.get_functor(), idx, accum);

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
      return;
    }

    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: ParallelReduce<RangePolicy> requires a "
        "StableHLO-traceable functor (e.g., `[=](auto i, auto& acc)` using "
        "Kokkos::Experimental::tpu_view) with supported scalar or "
        "MinMax/MinLoc/MaxLoc reducer");
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_PARALLELREDUCE_RANGE_HPP
