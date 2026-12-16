// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <impl/Kokkos_CheckUsage.hpp>
#include <impl/Kokkos_ExecSpaceManager.hpp>
#include <impl/Kokkos_Profiling.hpp>

#include <ostream>

namespace Kokkos::Experimental {

TPU::TPU()
    : m_space_instance(
          (Kokkos::Impl::check_execution_space_constructor_precondition(name()),
           Impl::TPUInternal::default_instance)) {}

TPU::~TPU() {
  Kokkos::Impl::check_execution_space_destructor_precondition(name());
}

void TPU::impl_initialize(InitializationSettings const& settings) {
  Impl::TPUInternal::default_instance =
      Kokkos::Impl::HostSharedPtr(new Impl::TPUInternal(settings));
}

void TPU::impl_finalize() { Impl::TPUInternal::default_instance = nullptr; }

void TPU::print_configuration(std::ostream& os, bool verbose) const {
  os << "Device Execution Space:\n";
  os << "  KOKKOS_ENABLE_TPU: yes\n";

  os << "\nTPU Runtime Configuration:\n";
  if (m_space_instance.get() != nullptr) {
    m_space_instance->print_configuration(os, verbose);
  }
}

void TPU::fence(std::string const& name) const {
  if (m_space_instance.get() != nullptr) {
    m_space_instance->fence(name);
  }
}

void TPU::impl_static_fence(std::string const& name) {
  Kokkos::Tools::Experimental::Impl::profile_fence_event<
      Kokkos::Experimental::TPU>(
      name,
      Kokkos::Tools::Experimental::SpecialSynchronizationCases::
          GlobalDeviceSynchronization,
      [&]() {
        if (Impl::TPUInternal::default_instance.get() != nullptr) {
          Impl::TPUInternal::default_instance->drain_all_instances();
        }
      });
}

int TPU::concurrency() const {
  // TPU v5e exposes a 128x128 MXU / 8x128 VPU vector unit; report a nominal
  // hardware parallelism baseline until queried from PJRT topology metadata.
  return 1024;
}

int TPU::tpu_device() const noexcept {
  return m_space_instance.get() != nullptr ? m_space_instance->device_id() : -1;
}

int TPU::impl_num_devices() {
  if (Impl::TPUInternal::default_instance.get() != nullptr) {
    return Impl::TPUInternal::default_instance->num_devices();
  }
  return 1;
}

TPU TPU::impl_create_instance(TPU const& base) {
  Kokkos::Impl::check_execution_space_constructor_precondition(name());
  auto* base_internal = base.impl_internal_space_instance();
  if (base_internal == nullptr) {
    base_internal = Impl::TPUInternal::default_instance.get();
  }
  if (base_internal == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU::impl_create_instance called while TPU "
        "backend is not initialized");
  }
  return TPU(Impl::TPUInternal::create_partition_instance(*base_internal));
}

uint32_t TPU::impl_instance_id() const noexcept {
  return m_space_instance.get() != nullptr ? m_space_instance->instance_id()
                                           : 0;
}

}  // namespace Kokkos::Experimental

namespace Kokkos::Impl {

// 190 is after NextSilicon (180)
int g_tpu_space_factory_initialized =
    initialize_space_factory<Experimental::TPU>("190_TPU");

}  // namespace Kokkos::Impl
