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
#include <cstring>
#include <filesystem>
#include <mutex>
#include <ostream>
#include <string>
#include <vector>

namespace Kokkos::Experimental::Impl {

namespace {

constexpr uintptr_t kDeviceAddrAlignment = 256;

uintptr_t align_up(uintptr_t value, uintptr_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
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

    int requested_device =
        settings.has_device_id() ? settings.get_device_id() : 0;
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

  // Destroy all remaining PJRT_Buffers and PJRT_LoadedExecutables before
  // PJRT_Client_Destroy.
  {
    std::lock_guard<std::mutex> lock(m_alloc_mutex);
    for (auto& [addr, entry] : m_allocations) {
      (void)addr;
      pjrt_delete_and_destroy_buffer(m_api, entry.buffer);
      entry.buffer = nullptr;
    }
    m_allocations.clear();
  }
  {
    std::lock_guard<std::mutex> lock(m_exec_mutex);
    if (m_api != nullptr && m_api->PJRT_LoadedExecutable_Destroy != nullptr) {
      for (auto& [key, exec] : m_executable_cache) {
        (void)key;
        if (exec != nullptr) {
          PJRT_LoadedExecutable_Destroy_Args del_args{};
          del_args.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE;
          del_args.executable  = exec;
          PJRT_Error* err      = m_api->PJRT_LoadedExecutable_Destroy(&del_args);
          if (err != nullptr) {
            (void)pjrt_error_message_and_destroy(m_api, err);
          }
        }
      }
    }
    m_executable_cache.clear();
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
        // Transfers and executions currently await their PJRT_Event before
        // returning; future async event queues will drain here.
      });
}

uint32_t TPUInternal::instance_id() const noexcept {
  return Kokkos::Tools::Experimental::Impl::idForInstance<
      Kokkos::Experimental::TPU>(reinterpret_cast<uintptr_t>(this));
}

PJRT_Buffer* TPUInternal::upload_u8_buffer_locked(const void* host_data,
                                                  size_t size) {
  int64_t dims[1] = {static_cast<int64_t>(size)};
  PJRT_Client_BufferFromHostBuffer_Args args{};
  args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
  args.client      = m_client;
  args.data        = host_data;
  args.type        = PJRT_Buffer_Type_U8;
  args.dims        = dims;
  args.num_dims    = 1;
  args.host_buffer_semantics =
      PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  args.device = m_device;

  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
      m_api, m_api->PJRT_Client_BufferFromHostBuffer(&args));

  try {
    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(m_api, args.done_with_host_buffer,
                                     "PJRT_Client_BufferFromHostBuffer");
  } catch (...) {
    pjrt_delete_and_destroy_buffer(m_api, args.buffer);
    throw;
  }

  return args.buffer;
}

void TPUInternal::download_u8_buffer_locked(PJRT_Buffer* buffer, void* host_dst,
                                            size_t size) {
  if (size == 0) {
    return;
  }
  PJRT_Buffer_ToHostBuffer_Args args{};
  args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
  args.src         = buffer;
  args.dst         = host_dst;
  args.dst_size    = size;

  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api, m_api->PJRT_Buffer_ToHostBuffer(&args));
  KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(m_api, args.event,
                                   "PJRT_Buffer_ToHostBuffer");
}

std::map<uintptr_t, TPUInternal::AllocationEntry>::iterator
TPUInternal::find_allocation_locked(uintptr_t addr, size_t n,
                                    const char* op_name) {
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
        std::string("Kokkos::Experimental::TPUSpace: out-of-bounds access in ") +
        op_name + " (offset=" + std::to_string(offset) +
        ", n=" + std::to_string(n) + ", alloc_size=" + std::to_string(size) +
        ")");
  }
  return it;
}

void* TPUInternal::allocate_device_bytes(size_t size) {
  if (size == 0) {
    return nullptr;
  }

  std::vector<uint8_t> zeros(size, 0);

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  PJRT_Buffer* buf = upload_u8_buffer_locked(zeros.data(), size);

  const uintptr_t base = align_up(m_next_device_addr, kDeviceAddrAlignment);
  m_next_device_addr   = align_up(base + size, kDeviceAddrAlignment);
  if (m_next_device_addr == base) {
    m_next_device_addr += kDeviceAddrAlignment;
  }

  m_allocations.emplace(base, AllocationEntry{size, buf});
  return reinterpret_cast<void*>(base);
}

void TPUInternal::deallocate_device_bytes(void* ptr, size_t /*size*/) {
  if (ptr == nullptr) {
    return;
  }

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  auto it              = m_allocations.find(base);
  if (it == m_allocations.end()) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace::deallocate: unknown device pointer");
  }

  pjrt_delete_and_destroy_buffer(m_api, it->second.buffer);
  m_allocations.erase(it);
}

void TPUInternal::copy_host_to_device(void* dst, const void* src, size_t n) {
  if (n == 0) {
    return;
  }
  if (dst == nullptr || src == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace: null pointer in copy_host_to_device");
  }

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  auto it = find_allocation_locked(addr, n, "copy_host_to_device");
  const size_t offset = static_cast<size_t>(addr - it->first);
  const size_t total  = it->second.size;

  PJRT_Buffer* new_buf = nullptr;
  if (offset == 0 && n == total) {
    new_buf = upload_u8_buffer_locked(src, total);
  } else {
    std::vector<uint8_t> staging(total);
    download_u8_buffer_locked(it->second.buffer, staging.data(), total);
    std::memcpy(staging.data() + offset, src, n);
    new_buf = upload_u8_buffer_locked(staging.data(), total);
  }

  pjrt_delete_and_destroy_buffer(m_api, it->second.buffer);
  it->second.buffer = new_buf;
}

void TPUInternal::copy_device_to_host(void* dst, const void* src, size_t n) {
  if (n == 0) {
    return;
  }
  if (dst == nullptr || src == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace: null pointer in copy_device_to_host");
  }

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  auto it = find_allocation_locked(addr, n, "copy_device_to_host");
  const size_t offset = static_cast<size_t>(addr - it->first);
  const size_t total  = it->second.size;

  if (offset == 0 && n == total) {
    download_u8_buffer_locked(it->second.buffer, dst, total);
  } else {
    std::vector<uint8_t> staging(total);
    download_u8_buffer_locked(it->second.buffer, staging.data(), total);
    std::memcpy(dst, staging.data() + offset, n);
  }
}

void TPUInternal::copy_device_to_device(void* dst, const void* src, size_t n) {
  if (n == 0 || dst == src) {
    return;
  }
  if (dst == nullptr || src == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace: null pointer in "
        "copy_device_to_device");
  }

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src);
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst);
  auto src_it = find_allocation_locked(src_addr, n, "copy_device_to_device(src)");
  auto dst_it = find_allocation_locked(dst_addr, n, "copy_device_to_device(dst)");

  const size_t src_offset = static_cast<size_t>(src_addr - src_it->first);
  const size_t src_total  = src_it->second.size;
  const size_t dst_offset = static_cast<size_t>(dst_addr - dst_it->first);
  const size_t dst_total  = dst_it->second.size;

  std::vector<uint8_t> src_staging(src_total);
  download_u8_buffer_locked(src_it->second.buffer, src_staging.data(),
                            src_total);

  PJRT_Buffer* new_buf = nullptr;
  if (dst_offset == 0 && n == dst_total) {
    new_buf = upload_u8_buffer_locked(src_staging.data() + src_offset, dst_total);
  } else {
    std::vector<uint8_t> dst_staging(dst_total);
    if (dst_it == src_it) {
      dst_staging = src_staging;
      std::memmove(dst_staging.data() + dst_offset,
                   src_staging.data() + src_offset, n);
    } else {
      download_u8_buffer_locked(dst_it->second.buffer, dst_staging.data(),
                                dst_total);
      std::memcpy(dst_staging.data() + dst_offset,
                  src_staging.data() + src_offset, n);
    }
    new_buf = upload_u8_buffer_locked(dst_staging.data(), dst_total);
  }

  pjrt_delete_and_destroy_buffer(m_api, dst_it->second.buffer);
  dst_it->second.buffer = new_buf;
}

void TPUInternal::zero_device_bytes(void* dst, size_t n) {
  if (n == 0) {
    return;
  }
  if (dst == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPUSpace: null pointer in zero_device_bytes");
  }

  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
  auto it              = find_allocation_locked(addr, n, "zero_device_bytes");
  const size_t offset  = static_cast<size_t>(addr - it->first);
  const size_t total   = it->second.size;

  PJRT_Buffer* new_buf = nullptr;
  if (offset == 0 && n == total) {
    std::vector<uint8_t> zeros(total, 0);
    new_buf = upload_u8_buffer_locked(zeros.data(), total);
  } else {
    std::vector<uint8_t> staging(total);
    download_u8_buffer_locked(it->second.buffer, staging.data(), total);
    std::memset(staging.data() + offset, 0, n);
    new_buf = upload_u8_buffer_locked(staging.data(), total);
  }

  pjrt_delete_and_destroy_buffer(m_api, it->second.buffer);
  it->second.buffer = new_buf;
}

size_t TPUInternal::live_allocation_count() const {
  std::lock_guard<std::mutex> lock(m_alloc_mutex);
  return m_allocations.size();
}

PJRT_LoadedExecutable* TPUInternal::get_or_compile_executable(
    std::string const& mlir_module) {
  std::lock_guard<std::mutex> lock(m_exec_mutex);
  if (auto it = m_executable_cache.find(mlir_module);
      it != m_executable_cache.end()) {
    return it->second;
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
  // Empty compile_options leaves num_replicas=0, num_partitions=0 on libtpu.so,
  // which fails with "Requested total cores: 0".
  static constexpr unsigned char kSingleDeviceCompileOptions[] = {
      0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};

  PJRT_Client_Compile_Args compile_args{};
  compile_args.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE;
  compile_args.client      = m_client;
  compile_args.program     = &program;
  compile_args.compile_options =
      reinterpret_cast<const char*>(kSingleDeviceCompileOptions);
  compile_args.compile_options_size = sizeof(kSingleDeviceCompileOptions);

  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(m_api,
                                 m_api->PJRT_Client_Compile(&compile_args));

  if (compile_args.executable == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU: PJRT_Client_Compile returned null "
        "executable");
  }

  m_executable_cache.emplace(mlir_module, compile_args.executable);
  return compile_args.executable;
}

size_t TPUInternal::cached_executable_count() const {
  std::lock_guard<std::mutex> lock(m_exec_mutex);
  return m_executable_cache.size();
}

}  // namespace Kokkos::Experimental::Impl
