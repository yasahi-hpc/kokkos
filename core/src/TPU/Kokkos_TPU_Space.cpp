// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Space.hpp>
#include <impl/Kokkos_Error.hpp>

namespace Kokkos::Experimental {

void* TPUSpace::allocate(const TPU& /*exec_space*/,
                         const size_t arg_alloc_size) const {
  return allocate("[unlabeled]", arg_alloc_size);
}

void* TPUSpace::allocate(const TPU& /*exec_space*/, const char* arg_label,
                         const size_t arg_alloc_size) const {
  return impl_allocate(arg_label, arg_alloc_size, arg_alloc_size);
}

void* TPUSpace::allocate(const TPU& /*exec_space*/, const char* arg_label,
                         const size_t arg_alloc_size,
                         const size_t arg_logical_size) const {
  return impl_allocate(arg_label, arg_alloc_size, arg_logical_size);
}

void* TPUSpace::allocate(const size_t arg_alloc_size) const {
  return allocate("[unlabeled]", arg_alloc_size);
}

void* TPUSpace::allocate(const char* arg_label,
                         const size_t arg_alloc_size) const {
  return impl_allocate(arg_label, arg_alloc_size, arg_alloc_size);
}

void* TPUSpace::allocate(const char* arg_label, const size_t arg_alloc_size,
                         const size_t arg_logical_size) const {
  return impl_allocate(arg_label, arg_alloc_size, arg_logical_size);
}

void* TPUSpace::impl_allocate(
    const char* /*arg_label*/, const size_t /*arg_alloc_size*/,
    const size_t /*arg_reported_size*/,
    const Kokkos::Tools::SpaceHandle /*arg_handle*/) const {
  Kokkos::Impl::throw_runtime_exception(
      "Kokkos::Experimental::TPUSpace::allocate is not implemented yet");
  return nullptr;
}

void TPUSpace::deallocate(void* const arg_alloc_ptr,
                          const size_t arg_alloc_size) const {
  deallocate("[unlabeled]", arg_alloc_ptr, arg_alloc_size);
}

void TPUSpace::deallocate(const char* arg_label, void* const arg_alloc_ptr,
                          const size_t arg_alloc_size) const {
  impl_deallocate(arg_label, arg_alloc_ptr, arg_alloc_size, arg_alloc_size);
}

void TPUSpace::deallocate(const char* arg_label, void* const arg_alloc_ptr,
                          const size_t arg_alloc_size,
                          const size_t arg_logical_size) const {
  impl_deallocate(arg_label, arg_alloc_ptr, arg_alloc_size, arg_logical_size);
}

void TPUSpace::impl_deallocate(
    const char* /*arg_label*/, void* const arg_alloc_ptr,
    const size_t /*arg_alloc_size*/, const size_t /*arg_reported_size*/,
    const Kokkos::Tools::SpaceHandle /*arg_handle*/) const {
  if (arg_alloc_ptr != nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace::deallocate is not implemented yet");
  }
}

}  // namespace Kokkos::Experimental
