// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_SPACE_HPP
#define KOKKOS_TPU_SPACE_HPP

#include <Kokkos_Concepts.hpp>
#include <Kokkos_HostSpace.hpp>
#include <impl/Kokkos_Tools.hpp>

#include <cstddef>
#include <type_traits>

namespace Kokkos::Experimental {

class TPU;

class TPUSpace {
 public:
  using memory_space    = TPUSpace;
  using execution_space = TPU;
  using device_type     = Kokkos::Device<execution_space, memory_space>;

  using size_type  = size_t;
  using index_type = std::make_signed_t<size_type>;

  TPUSpace() = default;

  /**\brief Allocate untracked memory in the TPU space */
  void* allocate(const TPU& exec_space, const size_t arg_alloc_size) const;
  void* allocate(const TPU& exec_space, const char* arg_label,
                 const size_t arg_alloc_size) const;
  void* allocate(const TPU& exec_space, const char* arg_label,
                 const size_t arg_alloc_size,
                 const size_t arg_logical_size) const;
  void* allocate(const size_t arg_alloc_size) const;
  void* allocate(const char* arg_label, const size_t arg_alloc_size) const;
  void* allocate(const char* arg_label, const size_t arg_alloc_size,
                 const size_t arg_logical_size) const;

  /**\brief Deallocate untracked memory in the TPU space */
  void deallocate(void* const arg_alloc_ptr, const size_t arg_alloc_size) const;
  void deallocate(const char* arg_label, void* const arg_alloc_ptr,
                  const size_t arg_alloc_size) const;
  void deallocate(const char* arg_label, void* const arg_alloc_ptr,
                  const size_t arg_alloc_size,
                  const size_t arg_logical_size) const;

  static constexpr char const* name() { return "TPUSpace"; }

 private:
  void* impl_allocate(const char* arg_label, const size_t arg_alloc_size,
                      const size_t arg_reported_size,
                      const Kokkos::Tools::SpaceHandle =
                          Kokkos::Tools::make_space_handle(name())) const;
  void impl_deallocate(const char* arg_label, void* const arg_alloc_ptr,
                       const size_t arg_alloc_size,
                       const size_t arg_reported_size,
                       const Kokkos::Tools::SpaceHandle =
                           Kokkos::Tools::make_space_handle(name())) const;
};

}  // namespace Kokkos::Experimental

namespace Kokkos::Impl {

template <>
struct MemorySpaceAccess<Kokkos::HostSpace, Kokkos::Experimental::TPUSpace> {
  enum : bool { assignable = false };
  enum : bool { accessible = false };
};

template <>
struct MemorySpaceAccess<Kokkos::Experimental::TPUSpace, Kokkos::HostSpace> {
  enum : bool { assignable = false };
  enum : bool { accessible = false };
};

template <>
struct MemorySpaceAccess<Kokkos::Experimental::TPUSpace,
                         Kokkos::Experimental::TPUSpace> {
  enum : bool { assignable = true };
  enum : bool { accessible = true };
};

}  // namespace Kokkos::Impl

#endif  // KOKKOS_TPU_SPACE_HPP
