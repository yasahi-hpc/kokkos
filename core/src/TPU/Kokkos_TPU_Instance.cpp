// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Error.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <impl/Kokkos_Error.hpp>
#include <impl/Kokkos_InitializationSettings.hpp>
#include <impl/Kokkos_Profiling.hpp>

#include "xla/pjrt/c/pjrt_c_api.h"

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <ostream>
#include <string>
#include <vector>

namespace Kokkos::Experimental::Impl {

namespace {

struct PjrtPluginState {
  void* dl_handle       = nullptr;
  const PJRT_Api* api   = nullptr;
  std::string lib_path;
};

std::string find_libtpu_path() {
  if (const char* p = std::getenv("TPU_LIBRARY_PATH"); p != nullptr && *p) {
    return std::string(p);
  }
  if (const char* p = std::getenv("LIBTPU_PATH"); p != nullptr && *p) {
    return std::string(p);
  }

  namespace fs = std::filesystem;
  const std::vector<fs::path> search_roots = {"/usr/local/lib", "/usr/lib"};
  for (const auto& root : search_roots) {
    std::error_code ec;
    if (!fs::exists(root, ec)) {
      continue;
    }
    for (const auto& entry : fs::directory_iterator(root, ec)) {
      if (ec) {
        break;
      }
      const std::string dir_name = entry.path().filename().string();
      if (dir_name.rfind("python", 0) != 0) {
        continue;
      }
      for (const char* pkg_dir : {"dist-packages", "site-packages"}) {
        fs::path candidate = entry.path() / pkg_dir / "libtpu" / "libtpu.so";
        if (fs::exists(candidate, ec)) {
          return candidate.string();
        }
      }
    }
  }

  return "libtpu.so";
}

PjrtPluginState& get_pjrt_plugin_state() {
  static PjrtPluginState state;
  static std::once_flag init_flag;

  std::call_once(init_flag, []() {
    state.lib_path = find_libtpu_path();

    // Intentionally keep libtpu.so loaded for process lifetime because libtpu
    // registers background threads / atexit handlers that may crash on dlclose.
    state.dl_handle = dlopen(state.lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (state.dl_handle == nullptr) {
      const char* err = dlerror();
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: dlopen('" + state.lib_path +
          "') failed: " + (err != nullptr ? err : "unknown error"));
    }

    using GetPjrtApiFn = const PJRT_Api* (*)();
    auto get_pjrt_api  = reinterpret_cast<GetPjrtApiFn>(
        dlsym(state.dl_handle, "GetPjrtApi"));
    if (get_pjrt_api == nullptr) {
      const char* err = dlerror();
      Kokkos::Impl::throw_runtime_exception(
          std::string("Kokkos::Experimental::TPU: dlsym(GetPjrtApi) failed: ") +
          (err != nullptr ? err : "unknown error"));
    }

    state.api = get_pjrt_api();
    if (state.api == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: GetPjrtApi() returned null");
    }

    if (state.api->pjrt_api_version.major_version != PJRT_API_MAJOR) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: incompatible PJRT C API major version "
          "(runtime=" +
          std::to_string(state.api->pjrt_api_version.major_version) + "." +
          std::to_string(state.api->pjrt_api_version.minor_version) +
          ", header=" + std::to_string(PJRT_API_MAJOR) + "." +
          std::to_string(PJRT_API_MINOR) + ")");
    }

    if (state.api->PJRT_Plugin_Initialize != nullptr) {
      PJRT_Plugin_Initialize_Args init_args{};
      init_args.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE;
      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
          state.api, state.api->PJRT_Plugin_Initialize(&init_args));
    }
  });

  return state;
}

}  // namespace

Kokkos::Impl::HostSharedPtr<TPUInternal> TPUInternal::default_instance;

TPUInternal::TPUInternal(InitializationSettings const& settings) {
  auto& plugin   = get_pjrt_plugin_state();
  m_api          = plugin.api;
  m_library_path = plugin.lib_path;
  m_pjrt_major   = m_api->pjrt_api_version.major_version;
  m_pjrt_minor   = m_api->pjrt_api_version.minor_version;

  PJRT_Client_Create_Args create_args{};
  create_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api, m_api->PJRT_Client_Create(&create_args));
  m_client = create_args.client;

  if (m_client == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: PJRT_Client_Create returned null client");
  }

  try {
    if (m_api->PJRT_Client_PlatformName != nullptr) {
      PJRT_Client_PlatformName_Args name_args{};
      name_args.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE;
      name_args.client      = m_client;
      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
          m_api, m_api->PJRT_Client_PlatformName(&name_args));
      if (name_args.platform_name != nullptr &&
          name_args.platform_name_size > 0) {
        m_platform_name.assign(name_args.platform_name,
                               name_args.platform_name_size);
      }
    }

    if (m_api->PJRT_Client_PlatformVersion != nullptr) {
      PJRT_Client_PlatformVersion_Args ver_args{};
      ver_args.struct_size = PJRT_Client_PlatformVersion_Args_STRUCT_SIZE;
      ver_args.client      = m_client;
      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
          m_api, m_api->PJRT_Client_PlatformVersion(&ver_args));
      if (ver_args.platform_version != nullptr &&
          ver_args.platform_version_size > 0) {
        m_platform_version.assign(ver_args.platform_version,
                                  ver_args.platform_version_size);
      }
    }

    PJRT_Client_AddressableDevices_Args dev_args{};
    dev_args.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    dev_args.client      = m_client;
    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        m_api, m_api->PJRT_Client_AddressableDevices(&dev_args));

    m_addressable_devices.assign(
        dev_args.addressable_devices,
        dev_args.addressable_devices + dev_args.num_addressable_devices);

    if (m_addressable_devices.empty()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: PJRT client reported zero addressable "
          "devices");
    }

    int requested_device = settings.has_device_id() ? settings.get_device_id() : 0;
    if (requested_device < 0 ||
        static_cast<size_t>(requested_device) >= m_addressable_devices.size()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: requested device_id " +
          std::to_string(requested_device) + " out of range [0, " +
          std::to_string(m_addressable_devices.size()) + ")");
    }

    m_device_id = requested_device;
    m_device    = m_addressable_devices[static_cast<size_t>(m_device_id)];

    if (m_api->PJRT_Device_GetDescription != nullptr) {
      PJRT_Device_GetDescription_Args desc_args{};
      desc_args.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE;
      desc_args.device      = m_device;
      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
          m_api, m_api->PJRT_Device_GetDescription(&desc_args));

      if (desc_args.device_description != nullptr) {
        if (m_api->PJRT_DeviceDescription_Kind != nullptr) {
          PJRT_DeviceDescription_Kind_Args kind_args{};
          kind_args.struct_size = PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
          kind_args.device_description = desc_args.device_description;
          KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
              m_api, m_api->PJRT_DeviceDescription_Kind(&kind_args));
          if (kind_args.device_kind != nullptr &&
              kind_args.device_kind_size > 0) {
            m_device_kind.assign(kind_args.device_kind,
                                 kind_args.device_kind_size);
          }
        }
        if (m_api->PJRT_DeviceDescription_DebugString != nullptr) {
          PJRT_DeviceDescription_DebugString_Args dbg_args{};
          dbg_args.struct_size =
              PJRT_DeviceDescription_DebugString_Args_STRUCT_SIZE;
          dbg_args.device_description = desc_args.device_description;
          KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
              m_api, m_api->PJRT_DeviceDescription_DebugString(&dbg_args));
          if (dbg_args.debug_string != nullptr &&
              dbg_args.debug_string_size > 0) {
            m_device_debug_string.assign(dbg_args.debug_string,
                                         dbg_args.debug_string_size);
          }
        }
      }
    }
  } catch (...) {
    if (m_client != nullptr && m_api != nullptr &&
        m_api->PJRT_Client_Destroy != nullptr) {
      PJRT_Client_Destroy_Args destroy_args{};
      destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
      destroy_args.client      = m_client;
      PJRT_Error* err          = m_api->PJRT_Client_Destroy(&destroy_args);
      if (err != nullptr) {
        (void)pjrt_error_message_and_destroy(m_api, err);
      }
      m_client = nullptr;
    }
    throw;
  }
}

TPUInternal::~TPUInternal() {
  fence("Kokkos::Experimental::Impl::TPUInternal: fence on destruction");
  if (m_client != nullptr && m_api != nullptr &&
      m_api->PJRT_Client_Destroy != nullptr) {
    PJRT_Client_Destroy_Args destroy_args{};
    destroy_args.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE;
    destroy_args.client      = m_client;
    PJRT_Error* err          = m_api->PJRT_Client_Destroy(&destroy_args);
    if (err != nullptr) {
      (void)pjrt_error_message_and_destroy(m_api, err);
    }
    m_client = nullptr;
  }
  m_device = nullptr;
  m_addressable_devices.clear();
}

void TPUInternal::print_configuration(std::ostream& os, bool verbose) const {
  os << "  macro  KOKKOS_ENABLE_TPU        : defined\n";
  os << "  PJRT library                    : " << m_library_path << "\n";
  os << "  PJRT C API version              : " << m_pjrt_major << "."
     << m_pjrt_minor << " (header " << PJRT_API_MAJOR << "." << PJRT_API_MINOR
     << ")\n";
  os << "  PJRT platform                   : " << m_platform_name << "\n";
  os << "  TPU device kind                 : " << m_device_kind << "\n";
  os << "  Addressable TPU devices         : " << m_addressable_devices.size()
     << " (selected=" << m_device_id << ")\n";
  if (verbose) {
    os << "  PJRT platform version           : " << m_platform_version << "\n";
    os << "  Device debug string             : " << m_device_debug_string
       << "\n";
  }
}

void TPUInternal::fence(std::string const& name) const {
  Kokkos::Tools::Experimental::Impl::profile_fence_event<
      Kokkos::Experimental::TPU>(
      name,
      Kokkos::Tools::Experimental::Impl::DirectFenceIDHandle{instance_id()},
      [&]() {
        // Pending PJRT async event tracking will drain here once async
        // dispatch is added.
      });
}

uint32_t TPUInternal::instance_id() const noexcept {
  return Kokkos::Tools::Experimental::Impl::idForInstance<
      Kokkos::Experimental::TPU>(reinterpret_cast<uintptr_t>(this));
}

}  // namespace Kokkos::Experimental::Impl
