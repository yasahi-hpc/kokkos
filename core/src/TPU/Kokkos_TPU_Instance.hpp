// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_INSTANCE_HPP
#define KOKKOS_TPU_INSTANCE_HPP

#include <impl/Kokkos_HostSharedPtr.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct PJRT_Api;
struct PJRT_Buffer;
struct PJRT_Client;
struct PJRT_Device;
struct PJRT_Event;
struct PJRT_LoadedExecutable;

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

  // PJRT HBM-backed allocation registry (keyed by synthetic 256B-aligned
  // device address ranges so SharedAllocationHeader and subview pointer
  // arithmetic work without exposing raw host pointers).
  void* allocate_device_bytes(size_t size);
  void deallocate_device_bytes(void* ptr, size_t size);
  void copy_host_to_device(void* dst, const void* src, size_t n);
  void copy_device_to_host(void* dst, const void* src, size_t n);
  void copy_device_to_device(void* dst, const void* src, size_t n);
  void zero_device_bytes(void* dst, size_t n);
  size_t live_allocation_count() const;
  size_t live_pjrt_buffer_count() const;

  // On-device typed PJRT_Buffer residency for StableHLO execution (avoids
  // host round-trips across chained/repeated executions and D2H readbacks).
  PJRT_Buffer* acquire_typed_input_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      bool& out_caller_owns,
      std::vector<PJRT_Buffer*> const& pinned_inputs);
  void attach_typed_output_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      PJRT_Buffer* buffer,
      std::vector<PJRT_Buffer*>* retired_buffers = nullptr);

  // Asynchronous PJRT_Event queue management (drained by TPU::fence(),
  // TPU::impl_static_fence(), synchronous host transfers, and teardown).
  void enqueue_pending_event(PJRT_Event* event, std::string context,
                             std::vector<PJRT_Buffer*> deferred_buffers = {});
  void drain_pending_events() const;
  size_t pending_event_count() const;
  size_t drained_event_count() const;
  void reset_event_stats();

  // Transfer instrumentation for tests and diagnostics.
  size_t host_to_device_transfer_count() const;
  size_t device_to_host_transfer_count() const;
  size_t typed_resident_hit_count() const;
  void reset_transfer_stats();
  void record_external_h2d_transfer();
  void record_external_d2h_transfer();

  PJRT_LoadedExecutable* get_or_compile_executable(
      std::string const& mlir_module);
  size_t cached_executable_count() const;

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

  struct PendingEventEntry {
    PJRT_Event* event = nullptr;
    std::string context;
    std::vector<PJRT_Buffer*> deferred_buffers;
  };

  PJRT_Buffer* upload_typed_buffer_locked(const void* host_data, int pjrt_type,
                                          std::vector<int64_t> const& dims);
  PJRT_Buffer* upload_u8_buffer_locked(const void* host_data, size_t size);
  void download_buffer_locked(PJRT_Buffer* buffer, void* host_dst, size_t size);
  void invalidate_typed_locked(AllocationEntry& entry) noexcept;
  void sync_typed_to_raw_locked(AllocationEntry& entry);
  std::map<uintptr_t, AllocationEntry>::iterator find_allocation_locked(
      uintptr_t addr, size_t n, const char* op_name);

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
  size_t m_h2d_transfer_count      = 0;
  size_t m_d2h_transfer_count      = 0;
  size_t m_typed_resident_hit_cnt  = 0;

  mutable std::mutex m_exec_mutex;
  std::unordered_map<std::string, PJRT_LoadedExecutable*> m_executable_cache;

  mutable std::mutex m_event_mutex;
  mutable std::vector<PendingEventEntry> m_pending_events;
  mutable size_t m_drained_event_count = 0;
};

}  // namespace Kokkos::Experimental::Impl

#endif  // KOKKOS_TPU_INSTANCE_HPP
