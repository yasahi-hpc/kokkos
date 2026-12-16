// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <impl/Kokkos_Error.hpp>

namespace Kokkos::Experimental::Impl {

namespace {

TPUInternal& require_tpu_internal(const char* op_name) {
  auto* internal = TPUInternal::default_instance.get();
  if (internal == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        std::string("Kokkos::Experimental::TPU: ") + op_name +
        " called while TPU backend is not initialized");
  }
  return *internal;
}

}  // namespace

void tpu_deep_copy_d2d(void* dst, const void* src, size_t n) {
  if (n == 0) return;
  require_tpu_internal("DeepCopy(D2D)").copy_device_to_device(dst, src, n);
}

void tpu_deep_copy_h2d(void* dst, const void* src, size_t n) {
  if (n == 0) return;
  require_tpu_internal("DeepCopy(H2D)").copy_host_to_device(dst, src, n);
}

void tpu_deep_copy_d2h(void* dst, const void* src, size_t n) {
  if (n == 0) return;
  require_tpu_internal("DeepCopy(D2H)").copy_device_to_host(dst, src, n);
}

}  // namespace Kokkos::Experimental::Impl
