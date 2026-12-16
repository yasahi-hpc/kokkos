// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_HPP
#define KOKKOS_TPU_HPP

#include <Kokkos_Concepts.hpp>
#include <Kokkos_Layout.hpp>
#include <Kokkos_ScratchSpace.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <TPU/Kokkos_TPU_Space.hpp>
#include <impl/Kokkos_HostSharedPtr.hpp>
#include <impl/Kokkos_InitializationSettings.hpp>
#include <impl/Kokkos_Profiling_Interface.hpp>

#include <cstdint>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

namespace Kokkos {

namespace Experimental {

class TPU {
  Kokkos::Impl::HostSharedPtr<Impl::TPUInternal> m_space_instance;

  explicit TPU(Kokkos::Impl::HostSharedPtr<Impl::TPUInternal> instance)
      : m_space_instance(std::move(instance)) {}

  friend bool operator==(TPU const& lhs, TPU const& rhs) {
    return lhs.impl_internal_space_instance() ==
           rhs.impl_internal_space_instance();
  }
  friend bool operator!=(TPU const& lhs, TPU const& rhs) {
    return !(lhs == rhs);
  }

 public:
  using execution_space = TPU;
  using memory_space    = TPUSpace;
  using device_type     = Kokkos::Device<execution_space, memory_space>;

  using array_layout = LayoutRight;
  using size_type    = memory_space::size_type;
  using index_type   = memory_space::index_type;

  using scratch_memory_space = ScratchMemorySpace<TPU>;

  TPU(const TPU&) = default;
  TPU(TPU&& other) noexcept : TPU(static_cast<const TPU&>(other)) {}
  TPU& operator=(const TPU&) = default;
  TPU& operator=(TPU&& other) noexcept {
    return *this = static_cast<const TPU&>(other);
  }
  TPU();
  ~TPU();

  static void impl_initialize(InitializationSettings const& settings);
  static void impl_finalize();

  void print_configuration(std::ostream& os, bool verbose = false) const;

  void fence(std::string const& name =
                 "Kokkos::Experimental::TPU::fence(): Unnamed Instance Fence")
      const;
  static void impl_static_fence(std::string const& name);

  static char const* name() { return "TPU"; }
  int concurrency() const;
  int tpu_device() const noexcept;
  static int impl_num_devices();

  static TPU impl_create_instance(TPU const& base);

  uint32_t impl_instance_id() const noexcept;
  Impl::TPUInternal* impl_internal_space_instance() const noexcept {
    return m_space_instance.get();
  }
};

namespace Impl {
template <class T>
std::vector<TPU> impl_partition_space(const TPU& base_instance,
                                      const std::vector<T>& weights) {
  std::vector<TPU> instances;
  instances.reserve(weights.size());
  for (size_t i = 0; i < weights.size(); ++i) {
    instances.push_back(TPU::impl_create_instance(base_instance));
  }
  return instances;
}
}  // namespace Impl

}  // namespace Experimental

namespace Impl {
template <>
struct MemorySpaceAccess<Experimental::TPUSpace,
                         Experimental::TPU::scratch_memory_space> {
  enum : bool { assignable = false };
  enum : bool { accessible = true };
};
}  // namespace Impl

}  // namespace Kokkos

template <>
struct Kokkos::Tools::Experimental::DeviceTypeTraits<
    ::Kokkos::Experimental::TPU> {
  static constexpr DeviceType id =
      ::Kokkos::Profiling::Experimental::DeviceType::TPU;

  static int device_id(const Kokkos::Experimental::TPU& exec) {
    return exec.tpu_device();
  }
};

#endif  // KOKKOS_TPU_HPP
