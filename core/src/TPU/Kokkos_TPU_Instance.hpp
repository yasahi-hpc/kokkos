// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_INSTANCE_HPP
#define KOKKOS_TPU_INSTANCE_HPP

#include <impl/Kokkos_HostSharedPtr.hpp>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <mutex>
#include <string>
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

class TPURuntime;

class TPUInternal {
 public:
  static Kokkos::Impl::HostSharedPtr<TPUInternal> default_instance;

  explicit TPUInternal(InitializationSettings const& settings);
  explicit TPUInternal(std::shared_ptr<TPURuntime> runtime);
  ~TPUInternal();

  TPUInternal(const TPUInternal&)            = delete;
  TPUInternal& operator=(const TPUInternal&) = delete;

  static Kokkos::Impl::HostSharedPtr<TPUInternal> create_partition_instance(
      TPUInternal const& base);

  void print_configuration(std::ostream& os, bool verbose = false) const;
  void fence(std::string const& name) const;

  uint32_t instance_id() const noexcept;
  int device_id() const noexcept;
  int num_devices() const noexcept;

  const PJRT_Api* pjrt_api() const noexcept;
  PJRT_Client* pjrt_client() const noexcept;
  PJRT_Device* pjrt_device() const noexcept;

  std::string const& platform_name() const noexcept;
  std::string const& platform_version() const noexcept;
  std::string const& device_kind() const noexcept;
  std::string const& library_path() const noexcept;

  // Shared PJRT HBM-backed allocation registry (delegated to TPURuntime).
  void* allocate_device_bytes(size_t size);
  void deallocate_device_bytes(void* ptr, size_t size);
  void copy_host_to_device(void* dst, const void* src, size_t n);
  void copy_device_to_host(void* dst, const void* src, size_t n);
  void copy_device_to_device(void* dst, const void* src, size_t n);
  void zero_device_bytes(void* dst, size_t n);
  size_t live_allocation_count() const;
  size_t live_pjrt_buffer_count() const;

  // On-device typed PJRT_Buffer residency (delegated to TPURuntime).
  PJRT_Buffer* acquire_typed_input_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      bool& out_caller_owns,
      std::vector<PJRT_Buffer*> const& pinned_inputs);
  void attach_typed_output_buffer(
      void* ptr, int pjrt_type, std::vector<int64_t> const& dims,
      PJRT_Buffer* buffer,
      std::vector<PJRT_Buffer*>* retired_buffers = nullptr);

  // Per-instance asynchronous PJRT_Event queue management.
  void enqueue_pending_event(PJRT_Event* event, std::string context,
                             std::vector<PJRT_Buffer*> deferred_buffers = {});
  void drain_pending_events() const;
  void drain_all_instances() const;
  size_t pending_event_count() const;
  size_t drained_event_count() const;
  size_t deferred_buffer_count() const;
  void reset_event_stats();

  // Shared transfer instrumentation and executable cache (delegated to
  // TPURuntime).
  size_t host_to_device_transfer_count() const;
  size_t device_to_host_transfer_count() const;
  size_t typed_resident_hit_count() const;
  void reset_transfer_stats();
  void record_external_h2d_transfer();
  void record_external_d2h_transfer();

  PJRT_LoadedExecutable* get_or_compile_executable(
      std::string const& mlir_module);
  size_t cached_executable_count() const;
  size_t executable_cache_capacity() const;
  void set_executable_cache_capacity(size_t capacity);
  size_t executable_eviction_count() const;
  void clear_executable_cache();

 private:
  struct PendingEventEntry {
    PJRT_Event* event = nullptr;
    std::string context;
    std::vector<PJRT_Buffer*> deferred_buffers;
  };

  std::shared_ptr<TPURuntime> m_runtime;

  mutable std::mutex m_event_mutex;
  mutable std::vector<PendingEventEntry> m_pending_events;
  mutable size_t m_drained_event_count = 0;
};

}  // namespace Kokkos::Experimental::Impl

#endif  // KOKKOS_TPU_INSTANCE_HPP
