// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_INSTANCE_HPP
#define KOKKOS_TPU_INSTANCE_HPP

#include <impl/Kokkos_HostSharedPtr.hpp>

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

struct PJRT_Api;
struct PJRT_Client;
struct PJRT_Device;

namespace Kokkos {
class InitializationSettings;
}

namespace Kokkos::Experimental::Impl {

class TPUInternal {
 public:
  static Kokkos::Impl::HostSharedPtr<TPUInternal> default_instance;

  explicit TPUInternal(InitializationSettings const& settings);
  ~TPUInternal();

  TPUInternal(const TPUInternal&)            = delete;
  TPUInternal& operator=(const TPUInternal&) = delete;

  void print_configuration(std::ostream& os, bool verbose = false) const;
  void fence(std::string const& name) const;

  uint32_t instance_id() const noexcept;
  int device_id() const noexcept { return m_device_id; }
  int num_devices() const noexcept {
    return static_cast<int>(m_addressable_devices.size());
  }

  const PJRT_Api* pjrt_api() const noexcept { return m_api; }
  PJRT_Client* pjrt_client() const noexcept { return m_client; }
  PJRT_Device* pjrt_device() const noexcept { return m_device; }

  std::string const& platform_name() const noexcept { return m_platform_name; }
  std::string const& platform_version() const noexcept {
    return m_platform_version;
  }
  std::string const& device_kind() const noexcept { return m_device_kind; }
  std::string const& library_path() const noexcept { return m_library_path; }

 private:
  const PJRT_Api* m_api = nullptr;
  PJRT_Client* m_client = nullptr;
  PJRT_Device* m_device = nullptr;
  std::vector<PJRT_Device*> m_addressable_devices;

  int m_device_id        = 0;
  int m_pjrt_major       = 0;
  int m_pjrt_minor       = 0;
  std::string m_library_path;
  std::string m_platform_name;
  std::string m_platform_version;
  std::string m_device_kind;
  std::string m_device_debug_string;
};

}  // namespace Kokkos::Experimental::Impl

#endif  // KOKKOS_TPU_INSTANCE_HPP
