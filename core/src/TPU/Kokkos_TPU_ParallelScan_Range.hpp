// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_PARALLELSCAN_RANGE_HPP
#define KOKKOS_TPU_PARALLELSCAN_RANGE_HPP

#include <Kokkos_Parallel_Scan.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <type_traits>

namespace Kokkos::Impl {

namespace TPUDetail {

template <class T>
constexpr bool is_tpu_scan_scalar_v =
    std::is_same_v<std::remove_cv_t<T>, float> ||
    std::is_same_v<std::remove_cv_t<T>, double> ||
    std::is_same_v<std::remove_cv_t<T>, Kokkos::Experimental::tpu_bfloat16_t> ||
    std::is_same_v<std::remove_cv_t<T>, int32_t> ||
    std::is_same_v<std::remove_cv_t<T>, uint32_t> ||
    std::is_same_v<std::remove_cv_t<T>, int64_t> ||
    std::is_same_v<std::remove_cv_t<T>, uint64_t>;

template <class Functor, class = void>
struct HasFunctorValueType : std::false_type {};

template <class Functor>
struct HasFunctorValueType<Functor, std::void_t<typename Functor::value_type>>
    : std::true_type {};

template <class Functor, class T, class = void>
struct HasFunctorInit : std::false_type {};

template <class Functor, class T>
struct HasFunctorInit<
    Functor, T,
    std::void_t<decltype(std::declval<Functor const&>().init(
        std::declval<T&>()))>> : std::true_type {};

template <class Functor, class WorkTag, class AccumType>
constexpr bool is_scan_functor_invocable_v = [] {
  if constexpr (std::is_void_v<WorkTag>) {
    return std::is_invocable_v<Functor const&,
                               Kokkos::Experimental::Impl::TPUTraceIndex,
                               AccumType&, bool>;
  } else {
    return std::is_invocable_v<Functor const&, WorkTag const&,
                               Kokkos::Experimental::Impl::TPUTraceIndex,
                               AccumType&, bool>;
  }
}();

template <class Functor, class WorkTag, class AccumType>
void invoke_scan_functor(Functor const& functor,
                         Kokkos::Experimental::Impl::TPUTraceIndex idx,
                         AccumType& acc, bool final_pass) {
  if constexpr (std::is_void_v<WorkTag>) {
    functor(idx, acc, final_pass);
  } else {
    const WorkTag tag{};
    functor(tag, idx, acc, final_pass);
  }
}

template <class ValueType, class FunctorType>
void write_scan_empty_total(Kokkos::Experimental::TPU const& space,
                            FunctorType const& functor, ValueType* result_ptr,
                            bool result_is_host) {
  if (result_ptr == nullptr) {
    return;
  }
  ValueType init_val{};
  if constexpr (HasFunctorInit<FunctorType, ValueType>::value) {
    functor.init(init_val);
  }
  if (result_is_host) {
    *result_ptr = init_val;
  } else {
    Kokkos::Impl::DeepCopy<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace,
                           Kokkos::Experimental::TPU>(
        space, result_ptr, &init_val, sizeof(ValueType));
  }
}

}  // namespace TPUDetail

template <class FunctorType, class... Traits>
class ParallelScan<FunctorType, Kokkos::RangePolicy<Traits...>,
                   Kokkos::Experimental::TPU> {
  using Policy  = Kokkos::RangePolicy<Traits...>;
  using WorkTag = typename Policy::work_tag;

  FunctorType m_functor;
  Policy m_policy;

 public:
  ParallelScan(FunctorType const& functor, Policy const& policy)
      : m_functor(functor), m_policy(policy) {}

  void execute() const {
    const int64_t begin = static_cast<int64_t>(m_policy.begin());
    const int64_t end   = static_cast<int64_t>(m_policy.end());
    if (end <= begin) {
      return;
    }

    if constexpr (TPUDetail::HasFunctorValueType<FunctorType>::value) {
      using ValueType = std::remove_cv_t<typename FunctorType::value_type>;
      if constexpr (TPUDetail::is_tpu_scan_scalar_v<ValueType> &&
                    TPUDetail::is_scan_functor_invocable_v<
                        FunctorType, WorkTag,
                        Kokkos::Experimental::Impl::TPUTraceScanAccum<
                            ValueType>>) {
        using DtypeTraits =
            Kokkos::Experimental::Impl::TPUDtypeTraits<ValueType>;
        Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
        Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};

        // Pass 1 (final_pass = false): collect per-element contributions.
        Kokkos::Experimental::Impl::TPUTraceScanAccum<ValueType> pass1_acc(
            &builder, /*is_final=*/false);
        TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
            m_functor, idx, pass1_acc, /*final_pass=*/false);
        if (!pass1_acc.has_value()) {
          return;
        }

        const auto scan = builder.emit_prefix_scan(
            pass1_acc.ssa(), DtypeTraits::dtype, DtypeTraits::mlir_type,
            pass1_acc.reduce_op());

        // Pass 2 (final_pass = true): emit output writes using prefix values.
        Kokkos::Experimental::Impl::TPUTraceScanAccum<ValueType> pass2_acc(
            &builder, /*is_final=*/true, scan.exclusive_ssa,
            pass1_acc.reduce_op());
        TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
            m_functor, idx, pass2_acc, /*final_pass=*/true);

        if (!builder.has_outputs()) {
          return;
        }

        const std::string mlir = builder.build_mlir("kokkos_tpu_parallel_scan");
        Kokkos::Experimental::tpu_execute_stablehlo(
            m_policy.space(), mlir, builder.inputs(), builder.outputs());
        return;
      }
    }

    if constexpr (TPUDetail::is_scan_functor_invocable_v<
                      FunctorType, WorkTag,
                      Kokkos::Experimental::Impl::TPUTraceScanAccumAny>) {
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
      Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};

      // Pass 1 (final_pass = false): collect contributions and deduce dtype.
      Kokkos::Experimental::Impl::TPUTraceScanAccumAny pass1_acc(
          &builder, /*is_final=*/false);
      TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
          m_functor, idx, pass1_acc, /*final_pass=*/false);
      if (!pass1_acc.has_value() || !pass1_acc.has_dtype()) {
        return;
      }

      const auto scan = builder.emit_prefix_scan(
          pass1_acc.ssa(), pass1_acc.dtype(), pass1_acc.mlir_type(),
          pass1_acc.reduce_op());

      // Pass 2 (final_pass = true): emit output writes using prefix values.
      Kokkos::Experimental::Impl::TPUTraceScanAccumAny pass2_acc(
          &builder, /*is_final=*/true, pass1_acc.dtype(), pass1_acc.mlir_type(),
          scan.exclusive_ssa, pass1_acc.reduce_op());
      TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
          m_functor, idx, pass2_acc, /*final_pass=*/true);

      if (!builder.has_outputs()) {
        return;
      }

      const std::string mlir = builder.build_mlir("kokkos_tpu_parallel_scan");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelScan<RangePolicy> requires a "
          "StableHLO-traceable functor (e.g., `[=](auto i, auto& update, bool "
          "final_pass)` using Kokkos::Experimental::tpu_view) with "
          "float/double/int32_t/int64_t values");
    }
  }
};

template <class FunctorType, class ReturnType, class... Traits>
class ParallelScanWithTotal<FunctorType, Kokkos::RangePolicy<Traits...>,
                            ReturnType, Kokkos::Experimental::TPU> {
  using Policy    = Kokkos::RangePolicy<Traits...>;
  using WorkTag   = typename Policy::work_tag;
  using ValueType = std::remove_cv_t<ReturnType>;

  FunctorType m_functor;
  Policy m_policy;
  ValueType* m_result_ptr;
  bool m_result_is_host;

 public:
  template <class ViewType,
            class Enable = std::enable_if_t<Kokkos::is_view<ViewType>::value>>
  ParallelScanWithTotal(FunctorType const& functor, Policy const& policy,
                        ViewType const& result_view)
      : m_functor(functor),
        m_policy(policy),
        m_result_ptr(const_cast<ValueType*>(result_view.data())),
        m_result_is_host(
            Kokkos::SpaceAccessibility<
                Kokkos::HostSpace,
                typename ViewType::memory_space>::accessible) {}

  void execute() const {
    const int64_t begin = static_cast<int64_t>(m_policy.begin());
    const int64_t end   = static_cast<int64_t>(m_policy.end());
    if (end <= begin) {
      TPUDetail::write_scan_empty_total(m_policy.space(), m_functor,
                                        m_result_ptr, m_result_is_host);
      return;
    }

    if constexpr (TPUDetail::is_tpu_scan_scalar_v<ValueType> &&
                  TPUDetail::is_scan_functor_invocable_v<
                      FunctorType, WorkTag,
                      Kokkos::Experimental::Impl::TPUTraceScanAccum<
                          ValueType>>) {
      using DtypeTraits =
          Kokkos::Experimental::Impl::TPUDtypeTraits<ValueType>;
      Kokkos::Experimental::Impl::TPUTraceBuilder builder(begin, end);
      Kokkos::Experimental::Impl::TPUTraceIndex idx{&builder, 0};

      // Pass 1 (final_pass = false): collect per-element contributions.
      Kokkos::Experimental::Impl::TPUTraceScanAccum<ValueType> pass1_acc(
          &builder, /*is_final=*/false);
      TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
          m_functor, idx, pass1_acc, /*final_pass=*/false);
      if (!pass1_acc.has_value()) {
        TPUDetail::write_scan_empty_total(m_policy.space(), m_functor,
                                          m_result_ptr, m_result_is_host);
        return;
      }

      const auto scan = builder.emit_prefix_scan(
          pass1_acc.ssa(), DtypeTraits::dtype, DtypeTraits::mlir_type,
          pass1_acc.reduce_op());

      // Pass 2 (final_pass = true): emit output writes using prefix values.
      Kokkos::Experimental::Impl::TPUTraceScanAccum<ValueType> pass2_acc(
          &builder, /*is_final=*/true, scan.exclusive_ssa,
          pass1_acc.reduce_op());
      TPUDetail::invoke_scan_functor<FunctorType, WorkTag>(
          m_functor, idx, pass2_acc, /*final_pass=*/true);

      const std::string total_ssa = builder.emit_extract_last_scalar(
          scan.inclusive_ssa, DtypeTraits::mlir_type);
      builder.record_scalar_output(m_result_ptr, DtypeTraits::dtype,
                                   DtypeTraits::mlir_type, m_result_is_host,
                                   total_ssa);

      const std::string mlir =
          builder.build_mlir("kokkos_tpu_parallel_scan_total");
      Kokkos::Experimental::tpu_execute_stablehlo(
          m_policy.space(), mlir, builder.inputs(), builder.outputs());
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelScanWithTotal<RangePolicy> "
          "requires a StableHLO-traceable functor (e.g., `[=](auto i, auto& "
          "update, bool final_pass)` using Kokkos::Experimental::tpu_view) "
          "with float/double/int32_t/int64_t return type");
    }
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_PARALLELSCAN_RANGE_HPP
