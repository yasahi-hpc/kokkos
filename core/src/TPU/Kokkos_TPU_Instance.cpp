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

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Kokkos::Experimental::Impl {

namespace {

constexpr uintptr_t kDeviceAddrAlignment = 256;

uintptr_t align_up(uintptr_t value, uintptr_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

bool ranges_overlap(size_t off1, size_t len1, size_t off2, size_t len2) {
  return len1 > 0 && len2 > 0 && off1 < off2 + len2 && off2 < off1 + len1;
}

size_t pjrt_type_byte_size(int pjrt_type) {
  switch (static_cast<PJRT_Buffer_Type>(pjrt_type)) {
    case PJRT_Buffer_Type_U8:
    case PJRT_Buffer_Type_S8:
    case PJRT_Buffer_Type_PRED: return 1;
    case PJRT_Buffer_Type_U16:
    case PJRT_Buffer_Type_S16:
    case PJRT_Buffer_Type_F16:
    case PJRT_Buffer_Type_BF16: return 2;
    case PJRT_Buffer_Type_U32:
    case PJRT_Buffer_Type_S32:
    case PJRT_Buffer_Type_F32: return 4;
    case PJRT_Buffer_Type_U64:
    case PJRT_Buffer_Type_S64:
    case PJRT_Buffer_Type_F64:
    case PJRT_Buffer_Type_C64: return 8;
    case PJRT_Buffer_Type_C128: return 16;
    default:
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: unsupported PJRT_Buffer_Type");
      return 0;
  }
}

size_t compute_tensor_bytes(int pjrt_type, std::vector<int64_t> const& dims) {
  size_t elems = 1;
  for (int64_t d : dims) {
    if (d < 0) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: negative tensor dimension");
    }
    elems *= static_cast<size_t>(d);
  }
  return elems * pjrt_type_byte_size(pjrt_type);
}

struct PjrtPluginState {
  void* dl_handle     = nullptr;
  const PJRT_Api* api = nullptr;
  std::string lib_path;
};

std::string find_libtpu_path() {
  if (const char* p = std::getenv("TPU_LIBRARY_PATH"); p != nullptr && *p) {
    return std::string(p);
  }
  if (const char* p = std::getenv("LIBTPU_PATH"); p != nullptr && *p) {
    return std::string(p);
  }

  namespace fs                             = std::filesystem;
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

// Process-shared PJRT runtime state shared across all Kokkos::Experimental::TPU
// instances (default + partitioned instances).
class TPURuntime {
 public:
  explicit TPURuntime(InitializationSettings const& settings) {
    auto& plugin   = get_pjrt_plugin_state();
    m_api          = plugin.api;
    m_library_path = plugin.lib_path;
    m_pjrt_major   = m_api->pjrt_api_version.major_version;
    m_pjrt_minor   = m_api->pjrt_api_version.minor_version;

    PJRT_Client_Create_Args create_args{};
    create_args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api,
                                   m_api->PJRT_Client_Create(&create_args));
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

      int requested_device =
          settings.has_device_id() ? settings.get_device_id() : 0;
      if (requested_device < 0 ||
          static_cast<size_t>(requested_device) >=
              m_addressable_devices.size()) {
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
            kind_args.struct_size =
                PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE;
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

  ~TPURuntime() {
    // Destroy all remaining PJRT_Buffers and PJRT_LoadedExecutables before
    // PJRT_Client_Destroy.
    {
      std::lock_guard<std::mutex> lock(m_alloc_mutex);
      for (auto& [addr, entry] : m_allocations) {
        (void)addr;
        invalidate_typed_locked(entry);
        pjrt_delete_and_destroy_buffer(m_api, entry.buffer);
        entry.buffer = nullptr;
      }
      m_allocations.clear();
    }
    {
      std::lock_guard<std::mutex> lock(m_exec_mutex);
      for (auto& [key, exec] : m_exec_lru) {
        (void)key;
        destroy_executable(exec);
      }
      m_executable_cache.clear();
      m_exec_lru.clear();
    }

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

  void register_instance(TPUInternal* instance) {
    std::lock_guard<std::mutex> lock(m_instances_mutex);
    m_active_instances.push_back(instance);
  }

  void unregister_instance(TPUInternal* instance) noexcept {
    std::lock_guard<std::mutex> lock(m_instances_mutex);
    auto it = std::find(m_active_instances.begin(), m_active_instances.end(),
                        instance);
    if (it != m_active_instances.end()) {
      m_active_instances.erase(it);
    }
  }

  void drain_all_instances() const {
    std::vector<TPUInternal*> snapshot;
    {
      std::lock_guard<std::mutex> lock(m_instances_mutex);
      snapshot = m_active_instances;
    }
    std::string first_error;
    for (TPUInternal* inst : snapshot) {
      try {
        inst->drain_pending_events();
      } catch (std::exception const& ex) {
        if (first_error.empty()) {
          first_error = ex.what();
        }
      }
    }
    if (!first_error.empty()) {
      Kokkos::Impl::throw_runtime_exception(first_error);
    }
  }

  void print_configuration(std::ostream& os, bool verbose) const {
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
      os << "  PJRT platform version           : " << m_platform_version
         << "\n";
      os << "  Device debug string             : " << m_device_debug_string
         << "\n";
    }
  }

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

  void* allocate_device_bytes(size_t size) {
    if (size == 0) {
      return nullptr;
    }

    std::vector<uint8_t> zeros;
    try {
      zeros.assign(size, 0);
    } catch (std::bad_alloc const&) {
      return nullptr;
    } catch (std::length_error const&) {
      return nullptr;
    }

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    PJRT_Buffer* buf = nullptr;
    try {
      buf = upload_u8_buffer_locked(zeros.data(), size);
    } catch (std::runtime_error const&) {
      return nullptr;
    }

    const uintptr_t base = align_up(m_next_device_addr, kDeviceAddrAlignment);
    m_next_device_addr   = align_up(base + size, kDeviceAddrAlignment);
    if (m_next_device_addr == base) {
      m_next_device_addr += kDeviceAddrAlignment;
    }

    m_allocations.emplace(base, AllocationEntry{size, buf});
    return reinterpret_cast<void*>(base);
  }

  void deallocate_device_bytes(void* ptr, size_t /*size*/) {
    if (ptr == nullptr) {
      return;
    }

    drain_all_instances();

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    auto it              = m_allocations.find(base);
    if (it == m_allocations.end()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUSpace::deallocate: unknown device pointer");
    }

    invalidate_typed_locked(it->second);
    pjrt_delete_and_destroy_buffer(m_api, it->second.buffer);
    m_allocations.erase(it);
  }

  void copy_host_to_device(void* dst, const void* src, size_t n) {
    if (n == 0) {
      return;
    }
    if (dst == nullptr || src == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUSpace: null pointer in "
          "copy_host_to_device");
    }

    drain_all_instances();

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    auto it              = find_allocation_locked(addr, n, "copy_host_to_device");
    auto& entry          = it->second;
    const size_t offset  = static_cast<size_t>(addr - it->first);
    const size_t total   = entry.size;

    if (entry.typed.buffer != nullptr && offset == entry.typed.offset &&
        n == entry.typed.byte_size) {
      PJRT_Buffer* new_typed = upload_typed_buffer_locked(
          src, entry.typed.pjrt_type, entry.typed.dims);
      pjrt_delete_and_destroy_buffer(m_api, entry.typed.buffer);
      entry.typed.buffer = new_typed;
      entry.raw_dirty    = true;
      return;
    }

    if (entry.typed.buffer != nullptr &&
        ranges_overlap(offset, n, entry.typed.offset, entry.typed.byte_size)) {
      if (entry.raw_dirty && !(offset == 0 && n == total)) {
        sync_typed_to_raw_locked(entry);
      }
      invalidate_typed_locked(entry);
    }

    PJRT_Buffer* new_buf = nullptr;
    if (offset == 0 && n == total) {
      new_buf = upload_u8_buffer_locked(src, total);
    } else {
      std::vector<uint8_t> staging(total);
      download_buffer_locked(entry.buffer, staging.data(), total);
      std::memcpy(staging.data() + offset, src, n);
      new_buf = upload_u8_buffer_locked(staging.data(), total);
    }

    pjrt_delete_and_destroy_buffer(m_api, entry.buffer);
    entry.buffer = new_buf;
  }

  void copy_device_to_host(void* dst, const void* src, size_t n) {
    if (n == 0) {
      return;
    }
    if (dst == nullptr || src == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUSpace: null pointer in "
          "copy_device_to_host");
    }

    drain_all_instances();

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    auto it              = find_allocation_locked(addr, n, "copy_device_to_host");
    auto& entry          = it->second;
    const size_t offset  = static_cast<size_t>(addr - it->first);
    const size_t total   = entry.size;

    if (entry.typed.buffer != nullptr && offset == entry.typed.offset &&
        n == entry.typed.byte_size) {
      download_buffer_locked(entry.typed.buffer, dst, n);
      return;
    }

    if (entry.raw_dirty && entry.typed.buffer != nullptr &&
        ranges_overlap(offset, n, entry.typed.offset, entry.typed.byte_size)) {
      sync_typed_to_raw_locked(entry);
    }

    if (offset == 0 && n == total) {
      download_buffer_locked(entry.buffer, dst, total);
    } else {
      std::vector<uint8_t> staging(total);
      download_buffer_locked(entry.buffer, staging.data(), total);
      std::memcpy(dst, staging.data() + offset, n);
    }
  }

  void copy_device_to_device(void* dst, const void* src, size_t n) {
    if (n == 0 || dst == src) {
      return;
    }
    if (dst == nullptr || src == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUSpace: null pointer in "
          "copy_device_to_device");
    }

    drain_all_instances();

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
    auto src_it =
        find_allocation_locked(src_addr, n, "copy_device_to_device(src)");
    auto dst_it =
        find_allocation_locked(dst_addr, n, "copy_device_to_device(dst)");

    auto& src_entry         = src_it->second;
    auto& dst_entry         = dst_it->second;
    const size_t src_offset = static_cast<size_t>(src_addr - src_it->first);
    const size_t dst_offset = static_cast<size_t>(dst_addr - dst_it->first);
    const size_t dst_total  = dst_entry.size;

    std::vector<uint8_t> copied_bytes(n);
    if (src_entry.typed.buffer != nullptr &&
        src_offset == src_entry.typed.offset && n == src_entry.typed.byte_size) {
      download_buffer_locked(src_entry.typed.buffer, copied_bytes.data(), n);
    } else {
      if (src_entry.raw_dirty && src_entry.typed.buffer != nullptr &&
          ranges_overlap(src_offset, n, src_entry.typed.offset,
                         src_entry.typed.byte_size)) {
        sync_typed_to_raw_locked(src_entry);
      }
      if (src_offset == 0 && n == src_entry.size) {
        download_buffer_locked(src_entry.buffer, copied_bytes.data(), n);
      } else {
        std::vector<uint8_t> src_staging(src_entry.size);
        download_buffer_locked(src_entry.buffer, src_staging.data(),
                               src_entry.size);
        std::memcpy(copied_bytes.data(), src_staging.data() + src_offset, n);
      }
    }

    if (dst_entry.typed.buffer != nullptr &&
        dst_offset == dst_entry.typed.offset && n == dst_entry.typed.byte_size) {
      PJRT_Buffer* new_typed = upload_typed_buffer_locked(
          copied_bytes.data(), dst_entry.typed.pjrt_type, dst_entry.typed.dims);
      pjrt_delete_and_destroy_buffer(m_api, dst_entry.typed.buffer);
      dst_entry.typed.buffer = new_typed;
      dst_entry.raw_dirty    = true;
      return;
    }

    if (dst_entry.typed.buffer != nullptr &&
        ranges_overlap(dst_offset, n, dst_entry.typed.offset,
                       dst_entry.typed.byte_size)) {
      if (dst_entry.raw_dirty && !(dst_offset == 0 && n == dst_total)) {
        sync_typed_to_raw_locked(dst_entry);
      }
      invalidate_typed_locked(dst_entry);
    }

    PJRT_Buffer* new_buf = nullptr;
    if (dst_offset == 0 && n == dst_total) {
      new_buf = upload_u8_buffer_locked(copied_bytes.data(), dst_total);
    } else {
      std::vector<uint8_t> dst_staging(dst_total);
      download_buffer_locked(dst_entry.buffer, dst_staging.data(), dst_total);
      std::memcpy(dst_staging.data() + dst_offset, copied_bytes.data(), n);
      new_buf = upload_u8_buffer_locked(dst_staging.data(), dst_total);
    }

    pjrt_delete_and_destroy_buffer(m_api, dst_entry.buffer);
    dst_entry.buffer = new_buf;
  }

  void zero_device_bytes(void* dst, size_t n) {
    if (n == 0) {
      return;
    }
    if (dst == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUSpace: null pointer in zero_device_bytes");
    }

    drain_all_instances();

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    auto it              = find_allocation_locked(addr, n, "zero_device_bytes");
    auto& entry          = it->second;
    const size_t offset  = static_cast<size_t>(addr - it->first);
    const size_t total   = entry.size;

    if (entry.typed.buffer != nullptr && offset == entry.typed.offset &&
        n == entry.typed.byte_size) {
      std::vector<uint8_t> zeros(n, 0);
      PJRT_Buffer* new_typed = upload_typed_buffer_locked(
          zeros.data(), entry.typed.pjrt_type, entry.typed.dims);
      pjrt_delete_and_destroy_buffer(m_api, entry.typed.buffer);
      entry.typed.buffer = new_typed;
      entry.raw_dirty    = true;
      return;
    }

    if (entry.typed.buffer != nullptr &&
        ranges_overlap(offset, n, entry.typed.offset, entry.typed.byte_size)) {
      if (entry.raw_dirty && !(offset == 0 && n == total)) {
        sync_typed_to_raw_locked(entry);
      }
      invalidate_typed_locked(entry);
    }

    PJRT_Buffer* new_buf = nullptr;
    if (offset == 0 && n == total) {
      std::vector<uint8_t> zeros(total, 0);
      new_buf = upload_u8_buffer_locked(zeros.data(), total);
    } else {
      std::vector<uint8_t> staging(total);
      download_buffer_locked(entry.buffer, staging.data(), total);
      std::memset(staging.data() + offset, 0, n);
      new_buf = upload_u8_buffer_locked(staging.data(), total);
    }

    pjrt_delete_and_destroy_buffer(m_api, entry.buffer);
    entry.buffer = new_buf;
  }

  size_t live_allocation_count() const {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    return m_allocations.size();
  }

  size_t live_pjrt_buffer_count() const {
    size_t count = 0;
    {
      std::lock_guard<std::mutex> lock(m_alloc_mutex);
      for (auto const& [addr, entry] : m_allocations) {
        (void)addr;
        if (entry.buffer != nullptr) ++count;
        if (entry.typed.buffer != nullptr) ++count;
      }
    }
    std::vector<TPUInternal*> snapshot;
    {
      std::lock_guard<std::mutex> lock(m_instances_mutex);
      snapshot = m_active_instances;
    }
    for (TPUInternal* inst : snapshot) {
      count += inst->deferred_buffer_count();
    }
    return count;
  }

  PJRT_Buffer* acquire_typed_input_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      bool& out_caller_owns, std::vector<PJRT_Buffer*> const& pinned_inputs) {
    const size_t nbytes = compute_tensor_bytes(pjrt_type, dims);
    if (nbytes > 0 && ptr == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: null device input pointer");
    }

    std::lock_guard<std::mutex> lock(m_alloc_mutex);

    if (nbytes == 0) {
      out_caller_owns = true;
      return upload_typed_buffer_locked(nullptr, pjrt_type, dims);
    }

    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto it =
        find_allocation_locked(addr, nbytes, "acquire_typed_input_buffer");
    auto& entry         = it->second;
    const size_t offset = static_cast<size_t>(addr - it->first);

    if (entry.typed.buffer != nullptr && entry.typed.offset == offset &&
        entry.typed.byte_size == nbytes && entry.typed.pjrt_type == pjrt_type &&
        entry.typed.dims == dims) {
      ++m_typed_resident_hit_cnt;
      out_caller_owns = false;
      return entry.typed.buffer;
    }

    if (entry.raw_dirty && entry.typed.buffer != nullptr &&
        ranges_overlap(offset, nbytes, entry.typed.offset,
                       entry.typed.byte_size)) {
      sync_typed_to_raw_locked(entry);
    }

    std::vector<uint8_t> staging(nbytes);
    if (offset == 0 && nbytes == entry.size) {
      download_buffer_locked(entry.buffer, staging.data(), nbytes);
    } else {
      std::vector<uint8_t> raw(entry.size);
      download_buffer_locked(entry.buffer, raw.data(), entry.size);
      std::memcpy(staging.data(), raw.data() + offset, nbytes);
    }

    PJRT_Buffer* typed_buf =
        upload_typed_buffer_locked(staging.data(), pjrt_type, dims);

    const bool existing_is_pinned =
        entry.typed.buffer != nullptr &&
        std::find(pinned_inputs.begin(), pinned_inputs.end(),
                  entry.typed.buffer) != pinned_inputs.end();
    if (existing_is_pinned) {
      out_caller_owns = true;
      return typed_buf;
    }

    if (entry.typed.buffer != nullptr) {
      pjrt_delete_and_destroy_buffer(m_api, entry.typed.buffer);
    }
    entry.typed.offset    = offset;
    entry.typed.byte_size = nbytes;
    entry.typed.pjrt_type = pjrt_type;
    entry.typed.dims      = dims;
    entry.typed.buffer    = typed_buf;
    out_caller_owns       = false;
    return typed_buf;
  }

  void attach_typed_output_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      PJRT_Buffer* buffer, std::vector<PJRT_Buffer*>* retired_buffers) {
    const size_t nbytes = compute_tensor_bytes(pjrt_type, dims);
    if (nbytes == 0 || buffer == nullptr) {
      pjrt_delete_and_destroy_buffer(m_api, buffer);
      return;
    }
    if (ptr == nullptr) {
      pjrt_delete_and_destroy_buffer(m_api, buffer);
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: null device output pointer");
    }

    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto it =
        find_allocation_locked(addr, nbytes, "attach_typed_output_buffer");
    auto& entry         = it->second;
    const size_t offset = static_cast<size_t>(addr - it->first);

    const bool exact_overwrite = entry.typed.buffer != nullptr &&
                                 entry.typed.offset == offset &&
                                 entry.typed.byte_size == nbytes;
    if (entry.raw_dirty && entry.typed.buffer != nullptr && !exact_overwrite) {
      sync_typed_to_raw_locked(entry);
    }

    if (entry.typed.buffer != nullptr && entry.typed.buffer != buffer) {
      if (retired_buffers != nullptr) {
        retired_buffers->push_back(entry.typed.buffer);
      } else {
        pjrt_delete_and_destroy_buffer(m_api, entry.typed.buffer);
      }
    }
    entry.typed.offset    = offset;
    entry.typed.byte_size = nbytes;
    entry.typed.pjrt_type = pjrt_type;
    entry.typed.dims      = dims;
    entry.typed.buffer    = buffer;
    entry.raw_dirty       = true;
  }

  size_t host_to_device_transfer_count() const {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    return m_h2d_transfer_count;
  }

  size_t device_to_host_transfer_count() const {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    return m_d2h_transfer_count;
  }

  size_t typed_resident_hit_count() const {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    return m_typed_resident_hit_cnt;
  }

  void reset_transfer_stats() {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    m_h2d_transfer_count     = 0;
    m_d2h_transfer_count     = 0;
    m_typed_resident_hit_cnt = 0;
  }

  void record_external_h2d_transfer() {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    ++m_h2d_transfer_count;
  }

  void record_external_d2h_transfer() {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    ++m_d2h_transfer_count;
  }

  PJRT_LoadedExecutable* get_or_compile_executable(
      std::string const& mlir_module) {
    {
      std::lock_guard<std::mutex> lock(m_exec_mutex);
      if (auto it = m_executable_cache.find(mlir_module);
          it != m_executable_cache.end()) {
        m_exec_lru.splice(m_exec_lru.begin(), m_exec_lru, it->second);
        return it->second->second;
      }
    }

    constexpr const char kFormat[] = "mlir";
    PJRT_Program program{};
    program.struct_size = PJRT_Program_STRUCT_SIZE;
    program.code        = const_cast<char*>(mlir_module.data());
    program.code_size   = mlir_module.size();
    program.format      = kFormat;
    program.format_size = sizeof(kFormat) - 1;

    // Minimal serialized xla::CompileOptionsProto (xla/pjrt/proto/compile_options.proto):
    //   CompileOptionsProto.executable_build_options (field 3, wire type 2 = 0x1a, len 4):
    //     ExecutableBuildOptionsProto.num_replicas   (field 4, varint = 0x20, value 1 = 0x01)
    //     ExecutableBuildOptionsProto.num_partitions (field 5, varint = 0x28, value 1 = 0x01)
    static constexpr unsigned char kSingleDeviceCompileOptions[] = {
        0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};

    PJRT_Client_Compile_Args compile_args{};
    compile_args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
    compile_args.client      = m_client;
    compile_args.program     = &program;
    compile_args.compile_options =
        reinterpret_cast<const char*>(kSingleDeviceCompileOptions);
    compile_args.compile_options_size = sizeof(kSingleDeviceCompileOptions);

    {
      struct ScopedCompileRegion {
        ScopedCompileRegion() {
          Kokkos::Tools::pushRegion(
              "Kokkos::Experimental::TPU::PJRT_Client_Compile");
        }
        ~ScopedCompileRegion() { Kokkos::Tools::popRegion(); }
      } compile_region;

      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api,
                                     m_api->PJRT_Client_Compile(&compile_args));
    }

    if (compile_args.executable == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: PJRT_Client_Compile returned null "
          "executable");
    }

    PJRT_LoadedExecutable* result = compile_args.executable;
    std::vector<PJRT_LoadedExecutable*> evicted;
    {
      std::lock_guard<std::mutex> lock(m_exec_mutex);
      if (auto it = m_executable_cache.find(mlir_module);
          it != m_executable_cache.end()) {
        // Another thread compiled the same module concurrently.
        evicted.push_back(result);
        m_exec_lru.splice(m_exec_lru.begin(), m_exec_lru, it->second);
        result = it->second->second;
      } else {
        m_exec_lru.emplace_front(mlir_module, result);
        m_executable_cache.emplace(m_exec_lru.front().first,
                                   m_exec_lru.begin());
        while (m_exec_cache_capacity > 0 &&
               m_exec_lru.size() > m_exec_cache_capacity) {
          auto& lru_entry = m_exec_lru.back();
          m_executable_cache.erase(lru_entry.first);
          evicted.push_back(lru_entry.second);
          m_exec_lru.pop_back();
          ++m_exec_eviction_count;
        }
      }
    }

    if (!evicted.empty()) {
      // Drain all in-flight executions before destroying evicted executables.
      drain_all_instances();
      for (PJRT_LoadedExecutable* exec : evicted) {
        destroy_executable(exec);
      }
    }

    return result;
  }

  size_t cached_executable_count() const {
    std::lock_guard<std::mutex> lock(m_exec_mutex);
    return m_executable_cache.size();
  }

  size_t executable_cache_capacity() const {
    std::lock_guard<std::mutex> lock(m_exec_mutex);
    return m_exec_cache_capacity;
  }

  void set_executable_cache_capacity(size_t capacity) {
    if (capacity == 0) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: executable cache capacity must be >= 1");
    }
    std::vector<PJRT_LoadedExecutable*> evicted;
    {
      std::lock_guard<std::mutex> lock(m_exec_mutex);
      m_exec_cache_capacity = capacity;
      while (m_exec_lru.size() > m_exec_cache_capacity) {
        auto& lru_entry = m_exec_lru.back();
        m_executable_cache.erase(lru_entry.first);
        evicted.push_back(lru_entry.second);
        m_exec_lru.pop_back();
        ++m_exec_eviction_count;
      }
    }
    if (!evicted.empty()) {
      drain_all_instances();
      for (PJRT_LoadedExecutable* exec : evicted) {
        destroy_executable(exec);
      }
    }
  }

  size_t executable_eviction_count() const {
    std::lock_guard<std::mutex> lock(m_exec_mutex);
    return m_exec_eviction_count;
  }

  void clear_executable_cache() {
    std::vector<PJRT_LoadedExecutable*> cleared;
    {
      std::lock_guard<std::mutex> lock(m_exec_mutex);
      cleared.reserve(m_exec_lru.size());
      for (auto& [key, exec] : m_exec_lru) {
        (void)key;
        cleared.push_back(exec);
      }
      m_executable_cache.clear();
      m_exec_lru.clear();
    }
    if (!cleared.empty()) {
      drain_all_instances();
      for (PJRT_LoadedExecutable* exec : cleared) {
        destroy_executable(exec);
      }
    }
  }

 private:
  struct TypedResidentBuffer {
    size_t offset       = 0;
    size_t byte_size    = 0;
    int pjrt_type       = 0;
    std::vector<int64_t> dims;
    PJRT_Buffer* buffer = nullptr;
  };

  struct AllocationEntry {
    size_t size         = 0;
    PJRT_Buffer* buffer = nullptr;
    bool raw_dirty      = false;
    TypedResidentBuffer typed;
  };

  PJRT_Buffer* upload_typed_buffer_locked(const void* host_data, int pjrt_type,
                                          std::vector<int64_t> const& dims) {
    PJRT_Client_BufferFromHostBuffer_Args args{};
    args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    args.client      = m_client;
    args.data        = host_data;
    args.type        = static_cast<PJRT_Buffer_Type>(pjrt_type);
    args.dims        = dims.empty() ? nullptr : dims.data();
    args.num_dims    = dims.size();
    args.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    args.device = m_device;

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        m_api, m_api->PJRT_Client_BufferFromHostBuffer(&args));
    ++m_h2d_transfer_count;

    try {
      KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(m_api, args.done_with_host_buffer,
                                       "PJRT_Client_BufferFromHostBuffer");
    } catch (...) {
      pjrt_delete_and_destroy_buffer(m_api, args.buffer);
      throw;
    }

    return args.buffer;
  }

  PJRT_Buffer* upload_u8_buffer_locked(const void* host_data, size_t size) {
    return upload_typed_buffer_locked(
        host_data, static_cast<int>(PJRT_Buffer_Type_U8),
        {static_cast<int64_t>(size)});
  }

  void download_buffer_locked(PJRT_Buffer* buffer, void* host_dst,
                              size_t size) {
    if (size == 0) {
      return;
    }

    // Always request standard C-order row-major layout (minor_to_major =
    // {rank - 1, ..., 0}) for ND buffers so zero-copy XLA device layouts
    // (e.g., from stablehlo.transpose) are materialized in logical C order.
    size_t num_dims = 0;
    if (m_api->PJRT_Buffer_Dimensions != nullptr) {
      PJRT_Buffer_Dimensions_Args dim_args{};
      dim_args.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE;
      dim_args.buffer      = buffer;
      KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api,
                                     m_api->PJRT_Buffer_Dimensions(&dim_args));
      num_dims = dim_args.num_dims;
    }

    std::vector<int64_t> minor_to_major;
    PJRT_Buffer_MemoryLayout host_layout{};
    PJRT_Buffer_ToHostBuffer_Args args{};
    args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    args.src         = buffer;
    args.dst         = host_dst;
    args.dst_size    = size;
    if (num_dims >= 2) {
      minor_to_major.resize(num_dims);
      for (size_t i = 0; i < num_dims; ++i) {
        minor_to_major[i] = static_cast<int64_t>(num_dims - 1 - i);
      }
      host_layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
      host_layout.type        = PJRT_Buffer_MemoryLayout_Type_Tiled;
      host_layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      host_layout.tiled.minor_to_major      = minor_to_major.data();
      host_layout.tiled.minor_to_major_size = minor_to_major.size();
      host_layout.tiled.num_tiles           = 0;
      args.host_layout                      = &host_layout;
    }

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api,
                                   m_api->PJRT_Buffer_ToHostBuffer(&args));
    ++m_d2h_transfer_count;
    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(m_api, args.event,
                                     "PJRT_Buffer_ToHostBuffer");
  }

  void invalidate_typed_locked(AllocationEntry& entry) noexcept {
    if (entry.typed.buffer != nullptr) {
      pjrt_delete_and_destroy_buffer(m_api, entry.typed.buffer);
      entry.typed.buffer = nullptr;
    }
    entry.typed.offset    = 0;
    entry.typed.byte_size = 0;
    entry.typed.pjrt_type = 0;
    entry.typed.dims.clear();
    entry.raw_dirty = false;
  }

  void sync_typed_to_raw_locked(AllocationEntry& entry) {
    if (!entry.raw_dirty || entry.typed.buffer == nullptr) {
      entry.raw_dirty = false;
      return;
    }

    const size_t typed_off  = entry.typed.offset;
    const size_t typed_size = entry.typed.byte_size;
    std::vector<uint8_t> typed_bytes(typed_size);
    download_buffer_locked(entry.typed.buffer, typed_bytes.data(), typed_size);

    PJRT_Buffer* new_raw = nullptr;
    if (typed_off == 0 && typed_size == entry.size) {
      new_raw = upload_u8_buffer_locked(typed_bytes.data(), entry.size);
    } else {
      std::vector<uint8_t> raw_staging(entry.size);
      download_buffer_locked(entry.buffer, raw_staging.data(), entry.size);
      std::memcpy(raw_staging.data() + typed_off, typed_bytes.data(),
                  typed_size);
      new_raw = upload_u8_buffer_locked(raw_staging.data(), entry.size);
    }

    pjrt_delete_and_destroy_buffer(m_api, entry.buffer);
    entry.buffer    = new_raw;
    entry.raw_dirty = false;
  }

  std::map<uintptr_t, AllocationEntry>::iterator find_allocation_locked(
      uintptr_t addr, size_t n, const char* op_name) {
    auto it = m_allocations.upper_bound(addr);
    if (it == m_allocations.begin()) {
      Kokkos::Impl::throw_runtime_exception(
          std::string("Kokkos::Experimental::TPUSpace: invalid device pointer "
                      "in ") +
          op_name);
    }
    --it;
    const uintptr_t base = it->first;
    const size_t size    = it->second.size;
    const size_t offset  = static_cast<size_t>(addr - base);
    if (offset > size || n > size - offset) {
      Kokkos::Impl::throw_runtime_exception(
          std::string(
              "Kokkos::Experimental::TPUSpace: out-of-bounds access in ") +
          op_name + " (offset=" + std::to_string(offset) +
          ", n=" + std::to_string(n) + ", alloc_size=" + std::to_string(size) +
          ")");
    }
    return it;
  }

  const PJRT_Api* m_api = nullptr;
  PJRT_Client* m_client = nullptr;
  PJRT_Device* m_device = nullptr;
  std::vector<PJRT_Device*> m_addressable_devices;

  int m_device_id  = 0;
  int m_pjrt_major = 0;
  int m_pjrt_minor = 0;
  std::string m_library_path;
  std::string m_platform_name;
  std::string m_platform_version;
  std::string m_device_kind;
  std::string m_device_debug_string;

  mutable std::mutex m_alloc_mutex;
  uintptr_t m_next_device_addr = 0x100000000000ULL;
  std::map<uintptr_t, AllocationEntry> m_allocations;
  size_t m_h2d_transfer_count     = 0;
  size_t m_d2h_transfer_count     = 0;
  size_t m_typed_resident_hit_cnt = 0;

  void destroy_executable(PJRT_LoadedExecutable* exec) noexcept {
    if (exec != nullptr && m_api != nullptr &&
        m_api->PJRT_LoadedExecutable_Destroy != nullptr) {
      PJRT_LoadedExecutable_Destroy_Args del_args{};
      del_args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
      del_args.executable  = exec;
      PJRT_Error* err      = m_api->PJRT_LoadedExecutable_Destroy(&del_args);
      if (err != nullptr) {
        (void)pjrt_error_message_and_destroy(m_api, err);
      }
    }
  }

  using ExecLruList =
      std::list<std::pair<std::string, PJRT_LoadedExecutable*>>;

  mutable std::mutex m_exec_mutex;
  size_t m_exec_cache_capacity = 256;
  size_t m_exec_eviction_count = 0;
  ExecLruList m_exec_lru;
  std::unordered_map<std::string, ExecLruList::iterator> m_executable_cache;

  mutable std::mutex m_instances_mutex;
  std::vector<TPUInternal*> m_active_instances;
};

Kokkos::Impl::HostSharedPtr<TPUInternal> TPUInternal::default_instance;

TPUInternal::TPUInternal(InitializationSettings const& settings)
    : m_runtime(std::make_shared<TPURuntime>(settings)) {
  m_runtime->register_instance(this);
}

TPUInternal::TPUInternal(std::shared_ptr<TPURuntime> runtime)
    : m_runtime(std::move(runtime)) {
  if (m_runtime == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: cannot create instance without active "
        "TPURuntime");
  }
  m_runtime->register_instance(this);
}

TPUInternal::~TPUInternal() {
  try {
    fence("Kokkos::Experimental::Impl::TPUInternal: fence on destruction");
  } catch (...) {
    // Destructors must not throw; drain_pending_events already destroyed all
    // pending events and deferred buffers before throwing.
  }
  if (m_runtime != nullptr) {
    m_runtime->unregister_instance(this);
  }
}

Kokkos::Impl::HostSharedPtr<TPUInternal>
TPUInternal::create_partition_instance(TPUInternal const& base) {
  return Kokkos::Impl::HostSharedPtr<TPUInternal>(
      new TPUInternal(base.m_runtime));
}

void TPUInternal::print_configuration(std::ostream& os, bool verbose) const {
  m_runtime->print_configuration(os, verbose);
}

void TPUInternal::fence(std::string const& name) const {
  Kokkos::Tools::Experimental::Impl::profile_fence_event<
      Kokkos::Experimental::TPU>(
      name,
      Kokkos::Tools::Experimental::Impl::DirectFenceIDHandle{instance_id()},
      [&]() { drain_pending_events(); });
}

uint32_t TPUInternal::instance_id() const noexcept {
  return Kokkos::Tools::Experimental::Impl::idForInstance<
      Kokkos::Experimental::TPU>(reinterpret_cast<uintptr_t>(this));
}

int TPUInternal::device_id() const noexcept { return m_runtime->device_id(); }
int TPUInternal::num_devices() const noexcept {
  return m_runtime->num_devices();
}
const PJRT_Api* TPUInternal::pjrt_api() const noexcept {
  return m_runtime->pjrt_api();
}
PJRT_Client* TPUInternal::pjrt_client() const noexcept {
  return m_runtime->pjrt_client();
}
PJRT_Device* TPUInternal::pjrt_device() const noexcept {
  return m_runtime->pjrt_device();
}
std::string const& TPUInternal::platform_name() const noexcept {
  return m_runtime->platform_name();
}
std::string const& TPUInternal::platform_version() const noexcept {
  return m_runtime->platform_version();
}
std::string const& TPUInternal::device_kind() const noexcept {
  return m_runtime->device_kind();
}
std::string const& TPUInternal::library_path() const noexcept {
  return m_runtime->library_path();
}

void* TPUInternal::allocate_device_bytes(size_t size) {
  return m_runtime->allocate_device_bytes(size);
}
void TPUInternal::deallocate_device_bytes(void* ptr, size_t size) {
  m_runtime->deallocate_device_bytes(ptr, size);
}
void TPUInternal::copy_host_to_device(void* dst, const void* src, size_t n) {
  m_runtime->copy_host_to_device(dst, src, n);
}
void TPUInternal::copy_device_to_host(void* dst, const void* src, size_t n) {
  m_runtime->copy_device_to_host(dst, src, n);
}
void TPUInternal::copy_device_to_device(void* dst, const void* src, size_t n) {
  m_runtime->copy_device_to_device(dst, src, n);
}
void TPUInternal::zero_device_bytes(void* dst, size_t n) {
  m_runtime->zero_device_bytes(dst, n);
}
size_t TPUInternal::live_allocation_count() const {
  return m_runtime->live_allocation_count();
}
size_t TPUInternal::live_pjrt_buffer_count() const {
  return m_runtime->live_pjrt_buffer_count();
}

PJRT_Buffer* TPUInternal::acquire_typed_input_buffer(
    void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
    bool& out_caller_owns, std::vector<PJRT_Buffer*> const& pinned_inputs) {
  return m_runtime->acquire_typed_input_buffer(ptr, pjrt_type, dims,
                                               out_caller_owns, pinned_inputs);
}

void TPUInternal::attach_typed_output_buffer(
    void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
    PJRT_Buffer* buffer, std::vector<PJRT_Buffer*>* retired_buffers) {
  m_runtime->attach_typed_output_buffer(ptr, pjrt_type, dims, buffer,
                                        retired_buffers);
}

void TPUInternal::enqueue_pending_event(
    PJRT_Event* event, std::string context,
    std::vector<PJRT_Buffer*> deferred_buffers) {
  const PJRT_Api* api = m_runtime->pjrt_api();
  if (event == nullptr) {
    for (PJRT_Buffer* buf : deferred_buffers) {
      pjrt_delete_and_destroy_buffer(api, buf);
    }
    return;
  }
  std::lock_guard<std::mutex> lock(m_event_mutex);
  m_pending_events.push_back(PendingEventEntry{event, std::move(context),
                                               std::move(deferred_buffers)});
}

void TPUInternal::drain_pending_events() const {
  std::vector<PendingEventEntry> to_drain;
  {
    std::lock_guard<std::mutex> lock(m_event_mutex);
    if (m_pending_events.empty()) {
      return;
    }
    to_drain.swap(m_pending_events);
  }

  const PJRT_Api* api = m_runtime->pjrt_api();
  std::string first_error;
  size_t drained = 0;

  for (auto& pending : to_drain) {
    PJRT_Error* await_err = nullptr;
    if (pending.event != nullptr && api != nullptr) {
      if (api->PJRT_Event_Await != nullptr) {
        PJRT_Event_Await_Args await_args{};
        await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
        await_args.event       = pending.event;
        await_err              = api->PJRT_Event_Await(&await_args);
      }
      if (api->PJRT_Event_Destroy != nullptr) {
        PJRT_Event_Destroy_Args destroy_args{};
        destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
        destroy_args.event       = pending.event;
        PJRT_Error* destroy_err  = api->PJRT_Event_Destroy(&destroy_args);
        if (destroy_err != nullptr) {
          if (await_err == nullptr) {
            await_err = destroy_err;
          } else {
            (void)pjrt_error_message_and_destroy(api, destroy_err);
          }
        }
      }
    }

    for (PJRT_Buffer* buf : pending.deferred_buffers) {
      pjrt_delete_and_destroy_buffer(api, buf);
    }
    ++drained;

    if (await_err != nullptr) {
      std::string detail = pjrt_error_message_and_destroy(api, await_err);
      if (first_error.empty()) {
        first_error = "Kokkos::Experimental::TPU async PJRT error in " +
                      pending.context + ": " + detail;
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(m_event_mutex);
    m_drained_event_count += drained;
  }

  if (!first_error.empty()) {
    Kokkos::Impl::throw_runtime_exception(first_error);
  }
}

void TPUInternal::drain_all_instances() const {
  m_runtime->drain_all_instances();
}

size_t TPUInternal::pending_event_count() const {
  std::lock_guard<std::mutex> lock(m_event_mutex);
  return m_pending_events.size();
}

size_t TPUInternal::drained_event_count() const {
  std::lock_guard<std::mutex> lock(m_event_mutex);
  return m_drained_event_count;
}

size_t TPUInternal::deferred_buffer_count() const {
  std::lock_guard<std::mutex> lock(m_event_mutex);
  size_t count = 0;
  for (auto const& pending : m_pending_events) {
    for (PJRT_Buffer* buf : pending.deferred_buffers) {
      if (buf != nullptr) ++count;
    }
  }
  return count;
}

void TPUInternal::reset_event_stats() {
  std::lock_guard<std::mutex> lock(m_event_mutex);
  m_drained_event_count = 0;
}

size_t TPUInternal::host_to_device_transfer_count() const {
  return m_runtime->host_to_device_transfer_count();
}
size_t TPUInternal::device_to_host_transfer_count() const {
  return m_runtime->device_to_host_transfer_count();
}
size_t TPUInternal::typed_resident_hit_count() const {
  return m_runtime->typed_resident_hit_count();
}
void TPUInternal::reset_transfer_stats() { m_runtime->reset_transfer_stats(); }
void TPUInternal::record_external_h2d_transfer() {
  m_runtime->record_external_h2d_transfer();
}
void TPUInternal::record_external_d2h_transfer() {
  m_runtime->record_external_d2h_transfer();
}

PJRT_LoadedExecutable* TPUInternal::get_or_compile_executable(
    std::string const& mlir_module) {
  return m_runtime->get_or_compile_executable(mlir_module);
}
size_t TPUInternal::cached_executable_count() const {
  return m_runtime->cached_executable_count();
}
size_t TPUInternal::executable_cache_capacity() const {
  return m_runtime->executable_cache_capacity();
}
void TPUInternal::set_executable_cache_capacity(size_t capacity) {
  m_runtime->set_executable_cache_capacity(capacity);
}
size_t TPUInternal::executable_eviction_count() const {
  return m_runtime->executable_eviction_count();
}
void TPUInternal::clear_executable_cache() {
  m_runtime->clear_executable_cache();
}

}  // namespace Kokkos::Experimental::Impl
