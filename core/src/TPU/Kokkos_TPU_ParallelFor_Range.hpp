// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_PARALLELFOR_RANGE_HPP
#define KOKKOS_TPU_PARALLELFOR_RANGE_HPP

#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <impl/Kokkos_Error.hpp>

namespace Kokkos::Impl {

template <class Functor, class... Traits>
class ParallelFor<Functor, Kokkos::RangePolicy<Traits...>,
                  Kokkos::Experimental::TPU> {
  using Policy = Kokkos::RangePolicy<Traits...>;

  Functor m_functor;
  Policy m_policy;

 public:
  ParallelFor(Functor const& functor, Policy const& policy)
      : m_functor(functor), m_policy(policy) {}

  void execute() const {
    if (m_policy.end() <= m_policy.begin()) {
      return;
    }
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: ParallelFor<RangePolicy> for arbitrary C++ "
        "functors is not implemented yet; use PJRT/StableHLO execution APIs");
  }
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_PARALLELFOR_RANGE_HPP
