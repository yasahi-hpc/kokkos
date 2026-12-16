// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <TPU/Kokkos_TPU_Space.hpp>
#include <impl/Kokkos_Error.hpp>
#include <impl/Kokkos_Profiling_Interface.hpp>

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
    const char* arg_label, const size_t arg_alloc_size,
    const size_t arg_reported_size,
    const Kokkos::Tools::SpaceHandle arg_handle) const {
  auto* internal = Impl::TPUInternal::default_instance.get();
  if (internal == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace::allocate called while TPU backend is "
        "not initialized");
  }

  void* ptr = internal->allocate_device_bytes(arg_alloc_size);
  if (arg_alloc_size > 0 && ptr == nullptr) {
    Kokkos::Impl::throw_bad_alloc(name(), arg_alloc_size, arg_label);
  }

  if (Kokkos::Profiling::profileLibraryLoaded()) {
    Kokkos::Profiling::allocateData(arg_handle, arg_label, ptr,
                                    arg_reported_size);
  }

  return ptr;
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
    const char* arg_label, void* const arg_alloc_ptr,
    const size_t arg_alloc_size, const size_t arg_reported_size,
    const Kokkos::Tools::SpaceHandle arg_handle) const {
  if (Kokkos::Profiling::profileLibraryLoaded()) {
    Kokkos::Profiling::deallocateData(arg_handle, arg_label, arg_alloc_ptr,
                                      arg_reported_size);
  }

  if (arg_alloc_ptr == nullptr) {
    return;
  }

  auto* internal = Impl::TPUInternal::default_instance.get();
  if (internal != nullptr) {
    internal->deallocate_device_bytes(arg_alloc_ptr, arg_alloc_size);
  }
}

}  // namespace Kokkos::Experimental
