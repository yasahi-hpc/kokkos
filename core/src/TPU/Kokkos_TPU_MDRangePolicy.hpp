// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_MDRANGE_POLICY_HPP
#define KOKKOS_TPU_MDRANGE_POLICY_HPP

#include <KokkosExp_MDRangePolicy.hpp>
#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_ViewOps.hpp>
#include <impl/Kokkos_Error.hpp>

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

template <class Functor, class... Traits>
class ParallelFor<Functor, Kokkos::MDRangePolicy<Traits...>,
                  Kokkos::Experimental::TPU> {
  using Policy = Kokkos::MDRangePolicy<Traits...>;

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
    } else {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: ParallelFor<MDRangePolicy> for arbitrary "
          "C++ functors is not implemented yet");
    }
  }
};

}  // namespace Impl

}  // namespace Kokkos

#endif  // KOKKOS_TPU_MDRANGE_POLICY_HPP
