// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_TEAM_HPP
#define KOKKOS_TPU_TEAM_HPP

#include <Kokkos_Concepts.hpp>
#include <Kokkos_ExecPolicy.hpp>
#include <Kokkos_Parallel.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace Kokkos {

namespace Experimental::Impl {

// Minimal TeamHandle satisfying Kokkos's compile-time TeamHandle concept for
// Kokkos::Experimental::TPU. Team-level parallel execution on TPU is not yet
// lowered to StableHLO; attempting to execute a TeamPolicy kernel throws a
// clear runtime exception.
class TPUTeamMember {
 public:
  using execution_space      = Kokkos::Experimental::TPU;
  using scratch_memory_space = execution_space::scratch_memory_space;
  using team_handle          = TPUTeamMember;

  TPUTeamMember() = default;

  KOKKOS_INLINE_FUNCTION
  int team_rank() const noexcept { return m_team_rank; }

  KOKKOS_INLINE_FUNCTION
  int team_size() const noexcept { return m_team_size; }

  KOKKOS_INLINE_FUNCTION
  int league_rank() const noexcept { return m_league_rank; }

  KOKKOS_INLINE_FUNCTION
  int league_size() const noexcept { return m_league_size; }

  KOKKOS_INLINE_FUNCTION
  scratch_memory_space const& team_shmem() const noexcept {
    return m_team_scratch;
  }

  KOKKOS_INLINE_FUNCTION
  scratch_memory_space const& team_scratch(int /*level*/) const noexcept {
    return m_team_scratch;
  }

  KOKKOS_INLINE_FUNCTION
  scratch_memory_space const& thread_scratch(int /*level*/) const noexcept {
    return m_thread_scratch;
  }

  KOKKOS_INLINE_FUNCTION
  void team_barrier() const noexcept {}

  template <class ValueType>
  KOKKOS_INLINE_FUNCTION void team_broadcast(ValueType& /*value*/,
                                             int /*thread_id*/) const noexcept {
  }

  template <class Closure, class ValueType>
  KOKKOS_INLINE_FUNCTION void team_broadcast(Closure const& f, ValueType& value,
                                             int /*thread_id*/) const {
    f(value);
  }

  template <class ReducerType>
  KOKKOS_INLINE_FUNCTION
      std::enable_if_t<Kokkos::is_reducer<ReducerType>::value>
      team_reduce(ReducerType const& /*reducer*/) const noexcept {}

  template <class ValueType>
  KOKKOS_INLINE_FUNCTION ValueType
  team_scan(ValueType const& value,
            ValueType* const global_accum = nullptr) const noexcept {
    if (global_accum != nullptr) {
      *global_accum = value;
    }
    return ValueType{};
  }

 private:
  int m_league_rank = 0;
  int m_league_size = 1;
  int m_team_rank   = 0;
  int m_team_size   = 1;
  scratch_memory_space m_team_scratch{};
  scratch_memory_space m_thread_scratch{};
};

}  // namespace Experimental::Impl

namespace Impl {

template <class... Properties>
class TeamPolicyInternal<Kokkos::Experimental::TPU, Properties...>
    : public PolicyTraits<Properties...> {
 private:
  size_t m_team_scratch_size[2]   = {0, 0};
  size_t m_thread_scratch_size[2] = {0, 0};
  int m_league_size               = 0;
  int m_team_size                 = 1;
  int m_vector_length             = 1;
  int m_chunk_size                = 32;
  bool m_auto_team_size           = false;
  bool m_auto_vector_length       = false;
  Kokkos::Experimental::TPU m_space;

  template <class ExecSpace, class... OtherProperties>
  friend class TeamPolicyInternal;

 public:
  using execution_policy = TeamPolicyInternal;
  using traits           = PolicyTraits<Properties...>;
  using execution_space  = Kokkos::Experimental::TPU;
  using member_type      = Kokkos::Experimental::Impl::TPUTeamMember;

  TeamPolicyInternal()                                     = default;
  TeamPolicyInternal(TeamPolicyInternal const&)            = default;
  TeamPolicyInternal(TeamPolicyInternal&&)                 = default;
  TeamPolicyInternal& operator=(TeamPolicyInternal const&) = default;
  TeamPolicyInternal& operator=(TeamPolicyInternal&&)      = default;

  template <class... OtherProperties>
  TeamPolicyInternal(
      TeamPolicyInternal<Kokkos::Experimental::TPU, OtherProperties...> const&
          p)
      : traits(p),
        m_team_scratch_size{p.m_team_scratch_size[0], p.m_team_scratch_size[1]},
        m_thread_scratch_size{p.m_thread_scratch_size[0],
                              p.m_thread_scratch_size[1]},
        m_league_size(p.m_league_size),
        m_team_size(p.m_team_size),
        m_vector_length(p.m_vector_length),
        m_chunk_size(p.m_chunk_size),
        m_auto_team_size(p.m_auto_team_size),
        m_auto_vector_length(p.m_auto_vector_length),
        m_space(p.m_space) {}

  TeamPolicyInternal(const execution_space& space, int league_size_request,
                     int team_size_request, int vector_length_request = 1)
      : m_league_size(league_size_request),
        m_team_size(team_size_request > 0 ? team_size_request : 1),
        m_vector_length(vector_length_request > 0 ? vector_length_request : 1),
        m_auto_team_size(team_size_request < 0),
        m_auto_vector_length(vector_length_request < 0),
        m_space(space) {}

  TeamPolicyInternal(const execution_space& space, int league_size_request,
                     const Kokkos::AUTO_t&, int vector_length_request = 1)
      : TeamPolicyInternal(space, league_size_request, -1,
                           vector_length_request) {}

  TeamPolicyInternal(const execution_space& space, int league_size_request,
                     const Kokkos::AUTO_t&, const Kokkos::AUTO_t&)
      : TeamPolicyInternal(space, league_size_request, -1, -1) {}

  TeamPolicyInternal(const execution_space& space, int league_size_request,
                     int team_size_request, const Kokkos::AUTO_t&)
      : TeamPolicyInternal(space, league_size_request, team_size_request, -1) {}

  TeamPolicyInternal(int league_size_request,
                     const Kokkos::AUTO_t& team_size_request,
                     int vector_length_request = 1)
      : TeamPolicyInternal(execution_space(), league_size_request,
                           team_size_request, vector_length_request) {}

  TeamPolicyInternal(int league_size_request,
                     const Kokkos::AUTO_t& team_size_request,
                     const Kokkos::AUTO_t& vector_length_request)
      : TeamPolicyInternal(execution_space(), league_size_request,
                           team_size_request, vector_length_request) {}

  TeamPolicyInternal(int league_size_request, int team_size_request,
                     const Kokkos::AUTO_t& vector_length_request)
      : TeamPolicyInternal(execution_space(), league_size_request,
                           team_size_request, vector_length_request) {}

  TeamPolicyInternal(int league_size_request, int team_size_request,
                     int vector_length_request = 1)
      : TeamPolicyInternal(execution_space(), league_size_request,
                           team_size_request, vector_length_request) {}

  TeamPolicyInternal(const PolicyUpdate, const TeamPolicyInternal& other,
                     execution_space space)
      : TeamPolicyInternal(other) {
    this->m_space = std::move(space);
  }

  const execution_space& space() const { return m_space; }

  template <class FunctorType>
  int team_size_max(const FunctorType&, const ParallelForTag&) const {
    return 1;
  }
  template <class FunctorType>
  int team_size_max(const FunctorType&, const ParallelReduceTag&) const {
    return 1;
  }
  template <class FunctorType, class ReducerType>
  int team_size_max(const FunctorType&, const ReducerType&,
                    const ParallelReduceTag&) const {
    return 1;
  }
  template <class FunctorType>
  int team_size_recommended(const FunctorType&, const ParallelForTag&) const {
    return 1;
  }
  template <class FunctorType>
  int team_size_recommended(const FunctorType&,
                            const ParallelReduceTag&) const {
    return 1;
  }
  template <class FunctorType, class ReducerType>
  int team_size_recommended(const FunctorType&, const ReducerType&,
                            const ParallelReduceTag&) const {
    return 1;
  }

  int team_size() const { return m_team_size; }
  bool impl_auto_team_size() const { return m_auto_team_size; }
  bool impl_auto_vector_length() const { return m_auto_vector_length; }
  void impl_set_team_size(size_t s) { m_team_size = static_cast<int>(s); }
  void impl_set_vector_length(size_t l) {
    m_vector_length = static_cast<int>(l);
  }
  int league_size() const { return m_league_size; }
  size_t scratch_size(const int& level, int = 0) const {
    return m_team_scratch_size[level] + m_thread_scratch_size[level];
  }
  size_t team_scratch_size(int level) const {
    return m_team_scratch_size[level];
  }
  size_t thread_scratch_size(int level) const {
    return m_thread_scratch_size[level];
  }

  int impl_vector_length() const { return m_vector_length; }
  static int vector_length_max() { return 1024; }
  static int scratch_size_max(int level) {
    return level == 0 ? 1024 * 32 : 80 * 1024 * 1024;
  }

  int chunk_size() const { return m_chunk_size; }
  TeamPolicyInternal& set_chunk_size(typename traits::index_type chunk_size_) {
    m_chunk_size = static_cast<int>(chunk_size_);
    return *this;
  }

  TeamPolicyInternal& set_scratch_size(const int& level,
                                       const PerTeamValue& per_team) {
    m_team_scratch_size[level] = per_team.value;
    return *this;
  }

  TeamPolicyInternal& set_scratch_size(const int& level,
                                       const PerThreadValue& per_thread) {
    m_thread_scratch_size[level] = per_thread.value;
    return *this;
  }

  TeamPolicyInternal& set_scratch_size(const int& level,
                                       const PerTeamValue& per_team,
                                       const PerThreadValue& per_thread) {
    m_team_scratch_size[level]   = per_team.value;
    m_thread_scratch_size[level] = per_thread.value;
    return *this;
  }
};

template <class FunctorType, class... Properties>
class ParallelFor<FunctorType, Kokkos::TeamPolicy<Properties...>,
                  Kokkos::Experimental::TPU> {
  using Policy = TeamPolicyInternal<Kokkos::Experimental::TPU, Properties...>;

 public:
  ParallelFor(FunctorType const&, Policy const&) {}

  void execute() const {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: ParallelFor<TeamPolicy> is not implemented "
        "yet");
  }
};

template <class CombinedFunctorReducerType, class... Properties>
class ParallelReduce<CombinedFunctorReducerType,
                     Kokkos::TeamPolicy<Properties...>,
                     Kokkos::Experimental::TPU> {
  using Policy = TeamPolicyInternal<Kokkos::Experimental::TPU, Properties...>;

 public:
  template <class ViewType>
  ParallelReduce(CombinedFunctorReducerType const&, Policy const&,
                 ViewType const&) {}

  void execute() const {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: ParallelReduce<TeamPolicy> is not "
        "implemented yet");
  }
};

}  // namespace Impl

}  // namespace Kokkos

#endif  // KOKKOS_TPU_TEAM_HPP
