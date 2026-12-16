// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_MDRANGE_POLICY_HPP
#define KOKKOS_TPU_MDRANGE_POLICY_HPP

#include <KokkosExp_MDRangePolicy.hpp>
#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <TPU/Kokkos_TPU_ViewOps.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace Kokkos {

template <>
struct default_outer_direction<Experimental::TPU> {
  using type                     = Iterate;
  static constexpr Iterate value = Iterate::Right;
};

template <>
struct default_inner_direction<Experimental::TPU> {
  using type                     = Iterate;
  static constexpr Iterate value = Iterate::Right;
};

namespace Impl {

namespace TPUMDRangeDetail {

template <size_t>
using IndexArg = Kokkos::Experimental::Impl::TPUTraceIndex;

template <class Functor, class TagType, class Seq>
struct IsMDRangeForTraceable : std::false_type {};

template <class Functor, size_t... Is>
struct IsMDRangeForTraceable<Functor, void, std::index_sequence<Is...>>
    : std::bool_constant<std::is_invocable_v<Functor const&, IndexArg<Is>...>> {
};

template <class Functor, class TagType, size_t... Is>
struct IsMDRangeForTraceable<Functor, TagType, std::index_sequence<Is...>>
    : std::bool_constant<
          std::is_invocable_v<Functor const&, TagType const&, IndexArg<Is>...>> {
};

template <class Functor, class TagType, class ValueType, class Seq>
struct IsMDRangeReduceTraceable : std::false_type {};

template <class Functor, class ValueType, size_t... Is>
struct IsMDRangeReduceTraceable<Functor, void, ValueType,
                                std::index_sequence<Is...>>
    : std::bool_constant<std::is_invocable_v<
          Functor const&, IndexArg<Is>...,
          Kokkos::Experimental::Impl::TPUTraceAccum<ValueType>&>> {};

template <class Functor, class TagType, class ValueType, size_t... Is>
struct IsMDRangeReduceTraceable<Functor, TagType, ValueType,
                                std::index_sequence<Is...>>
    : std::bool_constant<std::is_invocable_v<
          Functor const&, TagType const&, IndexArg<Is>...,
          Kokkos::Experimental::Impl::TPUTraceAccum<ValueType>&>> {};

template <class Functor, class TagType, size_t... Is>
void invoke_md_for(Functor const& functor,
                   Kokkos::Experimental::Impl::TPUTraceBuilder* builder,
                   std::index_sequence<Is...>) {
  if constexpr (std::is_void_v<TagType>) {
    functor(Kokkos::Experimental::Impl::TPUTraceIndex{
        builder, 0, static_cast<int>(Is)}...);
  } else {
    const TagType tag{};
    functor(tag, Kokkos::Experimental::Impl::TPUTraceIndex{
                     builder, 0, static_cast<int>(Is)}...);
  }
}

template <class Functor, class TagType, class ValueType, size_t... Is>
void invoke_md_reduce(
    Functor const& functor,
    Kokkos::Experimental::Impl::TPUTraceBuilder* builder,
    Kokkos::Experimental::Impl::TPUTraceAccum<ValueType>& accum,
    std::index_sequence<Is...>) {
  if constexpr (std::is_void_v<TagType>) {
    functor(Kokkos::Experimental::Impl::TPUTraceIndex{
                builder, 0, static_cast<int>(Is)}...,
            accum);
  } else {
    const TagType tag{};
    functor(tag,
            Kokkos::Experimental::Impl::TPUTraceIndex{
                builder, 0, static_cast<int>(Is)}...,
            accum);
  }
}

template <class Policy>
bool extract_bounds(Policy const& policy, std::vector<int64_t>& lower,
                    std::vector<int64_t>& upper) {
  constexpr int R = static_cast<int>(Policy::rank);
  lower.resize(R);
  upper.resize(R);
  for (int d = 0; d < R; ++d) {
    lower[d] = static_cast<int64_t>(policy.m_lower[d]);
    upper[d] = static_cast<int64_t>(policy.m_upper[d]);
    if (upper[d] <= lower[d]) {
      return false;
    }
  }
  return true;
}

template <class T>
constexpr bool is_supported_reduce_scalar_v =
    std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, Kokkos::Experimental::tpu_bfloat16_t> ||
    std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
    std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;

}  // namespace TPUMDRangeDetail

template <class Functor, class... Traits>
class ParallelFor<Functor, Kokkos::MDRangePolicy<Traits...>,
                  Kokkos::Experimental::TPU> {
  using Policy  = Kokkos::MDRangePolicy<Traits...>;
  using WorkTag = typename Policy::work_tag;
  static constexpr int Rank = static_cast<int>(Policy::rank);

  Functor m_functor;
  Policy m_policy;

 public:
  ParallelFor(Functor const& functor, Policy const& policy)
      : m_functor(functor), m_policy(policy) {}

  void execute() const {
    if (m_policy.m_num_tiles == 0) {
      return;
    }
    if constexpr (IsTPUViewFill<Functor>::value) {
      tpu_execute_view_fill(m_policy.space(), m_functor.a, m_functor.val);
    } else if constexpr (IsTPUViewCopy<Functor>::value) {
      tpu_execute_view_copy(m_policy.space(), m_functor.a, m_functor.b);
    } else if constexpr (Rank >= 2 && Rank <= 4 &&
                         TPUMDRangeDetail::IsMDRangeForTraceable<
                             Functor, WorkTag,
                             std::make_index_sequence<Rank>>::value) {
      std::vector<int64_t> lower;
      std::vector<int64_t> upper;
      if (!TPUMDRangeDetail::extract_bounds(m_policy, lower, upper)) {
        return;
      }

      Kokkos::Experimental::Impl::TPUTraceBuilder builder(std::move(lower),
                                                          std::move(upper));
      TPUMDRangeDetail::invoke_md_for<Functor, WorkTag>(
          m_functor, &builder, std::make_index_sequence<Rank>{});

      if (!builder.has_outputs()) {
        return;
      }

      const std::string mlir =
          builder.build_mlir("kokkos_tpu_parallel_for_mdrange");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelFor<MDRangePolicy> requires a "
          "StableHLO-traceable rank 2..4 functor (e.g., `[=](auto i, auto j)` "
          "using Kokkos::Experimental::tpu_view)");
    }
  }
};

template <class CombinedFunctorReducerType, class... Traits>
class ParallelReduce<CombinedFunctorReducerType,
                     Kokkos::MDRangePolicy<Traits...>,
                     Kokkos::Experimental::TPU> {
  using Policy      = Kokkos::MDRangePolicy<Traits...>;
  using WorkTag     = typename Policy::work_tag;
  using FunctorType = typename CombinedFunctorReducerType::functor_type;
  using ReducerType = typename CombinedFunctorReducerType::reducer_type;
  using Pointer     = typename ReducerType::pointer_type;
  using ValueType   = typename ReducerType::value_type;
  static constexpr int Rank = static_cast<int>(Policy::rank);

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
    std::vector<int64_t> lower;
    std::vector<int64_t> upper;
    if (m_policy.m_num_tiles == 0 ||
        !TPUMDRangeDetail::extract_bounds(m_policy, lower, upper)) {
      write_identity_result();
      return;
    }

    if constexpr (Rank >= 2 && Rank <= 4 &&
                  TPUMDRangeDetail::is_supported_reduce_scalar_v<ValueType> &&
                  TPUMDRangeDetail::IsMDRangeReduceTraceable<
                      FunctorType, WorkTag, ValueType,
                      std::make_index_sequence<Rank>>::value) {
      using DtypeTraits = Kokkos::Experimental::Impl::TPUDtypeTraits<ValueType>;
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(std::move(lower),
                                                          std::move(upper));
      Kokkos::Experimental::Impl::TPUTraceAccum<ValueType> accum(
          &builder, detect_reduce_op());

      TPUMDRangeDetail::invoke_md_reduce<FunctorType, WorkTag, ValueType>(
          m_functor_reducer.get_functor(), &builder, accum,
          std::make_index_sequence<Rank>{});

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

      const std::string mlir =
          builder.build_mlir("kokkos_tpu_parallel_reduce_mdrange");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());

      if (m_result_is_host && m_result_ptr != nullptr) {
        m_functor_reducer.get_reducer().final(m_result_ptr);
      }
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelReduce<MDRangePolicy> requires a "
          "StableHLO-traceable rank 2..4 functor (e.g., `[=](auto i, auto j, "
          "auto& acc)` using Kokkos::Experimental::tpu_view) with "
          "float/double/int32_t/int64_t scalar result");
    }
  }
};

}  // namespace Impl

}  // namespace Kokkos

#endif  // KOKKOS_TPU_MDRANGE_POLICY_HPP
