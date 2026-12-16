---
name: kokkos-tpu-backend-scaffold
description: >-
  Scaffolds and registers Kokkos TPU backend files (Kokkos::Experimental::TPU
  and Kokkos::Experimental::TPUSpace) under core/src/TPU/ and wires
  -DKokkos_ENABLE_TPU=ON into Kokkos CMake, generated Fwd/Declare headers,
  ExecSpaceManager, profiling DeviceType, and unit tests. Use when adding new
  files in core/src/TPU/, wiring CMake options, implementing ExecutionSpace,
  MemorySpace, DeepCopy, ZeroMemset, or ParallelFor/ParallelReduce, or
  registering TPU unit tests.
---

# Kokkos TPU Backend Scaffolding & Registration

Use this procedure to keep `Kokkos::Experimental::TPU` and `Kokkos::Experimental::TPUSpace` cleanly isolated under `core/src/TPU/` behind `-DKokkos_ENABLE_TPU=ON`, matching Kokkos 5.3.99 conventions (`core/src/Serial/`, `core/src/HIP/`, and `core/src/NextSilicon/`).

## Kokkos Backend Wiring Map (Exact Repo Touchpoints)

When introducing or extending `-DKokkos_ENABLE_TPU=ON`, update these exact files in `/content/kokkos`:

### 1. CMake Option & Config Header Generation
1. `cmake/kokkos_enable_devices.cmake` — Add after `NEXTSILICON` (device backends must come **after** host backends for header include order):
   ```cmake
   kokkos_device_option(TPU OFF DEVICE "Whether to build TPU backend (experimental)")
   ```
   This appends `TPU` to `KOKKOS_ENABLED_DEVICES`, which causes `cmake/kokkos_tribits.cmake` to auto-generate:
   - `#include <fwd/Kokkos_Fwd_TPU.hpp>` in `KokkosCore_Config_FwdBackend.hpp`
   - `#include <decl/Kokkos_Declare_TPU.hpp>` in `KokkosCore_Config_DeclareBackend.hpp`
2. `cmake/KokkosCore_config.h.in` — Add `#cmakedefine KOKKOS_ENABLE_TPU` under `/* Execution Spaces */`.
3. `cmake/kokkos_configure_trilinos.cmake` — Add `Kokkos_ENABLE_TPU` alongside `Kokkos_ENABLE_NEXTSILICON` so `ATOMICS_BYPASS` is not wrongly enabled when TPU is active.
4. `cmake/kokkos_arch.cmake` — Add `TPU` to the `foreach(_BACKEND Cuda HIP SYCL OpenACC NextSilicon TPU)` list so CMake reports `Device Parallel: Kokkos::Experimental::TPU` and enforces mutual exclusion with other device backends.
5. `core/src/CMakeLists.txt` — Add:
   ```cmake
   if(KOKKOS_ENABLE_TPU)
     append_glob(KOKKOS_CORE_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/TPU/*.cpp)
     append_glob(KOKKOS_CORE_HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/TPU/*.hpp)
   endif()
   ```
   And add `tpls/pjrt` as a `SYSTEM PRIVATE` include directory on `kokkoscore` (keeping `pjrt_c_api.h` private to `core/src/TPU/*.cpp`) and link `${CMAKE_DL_LIBS}` when `KOKKOS_ENABLE_TPU` is enabled.
6. `algorithms/CMakeLists.txt`, `containers/CMakeLists.txt`, `simd/CMakeLists.txt` — Guard subpackage tests with `KOKKOS_ENABLE_TPU` alongside `KOKKOS_ENABLE_NEXTSILICON` until TPU supports full functor compilation.

### 2. Core Forward, Macro, and Declaration Headers
1. `core/src/fwd/Kokkos_Fwd_TPU.hpp` — Guard with `#if defined(KOKKOS_ENABLE_TPU)` and forward-declare:
   ```cpp
   namespace Kokkos::Experimental {
   class TPU;
   class TPUSpace;
   }  // namespace Kokkos::Experimental
   ```
2. `core/src/decl/Kokkos_Declare_TPU.hpp` — Guard with `#if defined(KOKKOS_ENABLE_TPU)` and include `<TPU/Kokkos_TPU.hpp>`, `<TPU/Kokkos_TPU_Space.hpp>`, `<TPU/Kokkos_TPU_DeepCopy.hpp>`, `<TPU/Kokkos_TPU_ZeroMemset.hpp>`, `<TPU/Kokkos_TPU_ParallelFor_Range.hpp>`, etc.
3. `core/src/Kokkos_Macros.hpp`:
   - Add `|| defined(KOKKOS_ENABLE_TPU)` to the `KOKKOS_ENABLE_ATOMICS_BYPASS` preprocessor error guard.
   - Add `(defined(KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_TPU) ? 1 : 0)` to the exclusivity check.
   - Add `KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_TPU` to the default execution space selection priority (alongside `NEXTSILICON`).
   - Exclude `KOKKOS_ENABLE_TPU` from `KOKKOS_HAS_SHARED_SPACE` and `KOKKOS_HAS_SHARED_HOST_PINNED_SPACE` (same pattern as `KOKKOS_ENABLE_OPENACC`) unless/until TPU provides those spaces.
4. `core/src/Kokkos_Core_fwd.hpp`:
   - Add `#elif defined(KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_TPU)` defining `DefaultExecutionSpace = Experimental::TPU;` and `DefaultMemorySpace = Experimental::TPUSpace;`.
   - Mirror the `SharedSpace` / `SharedHostPinnedSpace` exclusion guards from `Kokkos_Macros.hpp`.
5. `core/src/impl/Kokkos_Profiling_Interface.hpp`:
   - Add `TPU` before `Unknown` in `enum struct DeviceType` and map its integer value in `devicetype_from_uint32t`.
6. `core/src/impl/Kokkos_Core.cpp`:
   - Add `#elif defined(KOKKOS_ENABLE_TPU)` branches in `num_devices()` / `device_id()` as PJRT device enumeration is implemented.

### 3. `core/src/TPU/` File Layout & Compile-Time Contracts
Mirror `core/src/HIP/` and `core/src/NextSilicon/`:
- `Kokkos_TPU.hpp` / `Kokkos_TPU.cpp` — `Kokkos::Experimental::TPU` ExecutionSpace + `Tools::Experimental::DeviceTypeTraits<Experimental::TPU>` + factory registration:
  ```cpp
  namespace Kokkos::Impl {
  int g_tpu_space_factory_initialized =
      initialize_space_factory<Experimental::TPU>("190_TPU");
  }
  ```
- `Kokkos_TPU_Instance.hpp` / `Kokkos_TPU_Instance.cpp` — `Impl::TPUInternal` holding `dlopen` handle, `const PJRT_Api*`, `PJRT_Client*`, addressable `PJRT_Device*`, and synchronization state.
- `Kokkos_TPU_Space.hpp` / `Kokkos_TPU_Space.cpp` — `Kokkos::Experimental::TPUSpace`, `SharedAllocationRecord<Experimental::TPUSpace, void>`, and `MemorySpaceAccess` specializations (`HostSpace` <-> `TPUSpace`: `accessible = false`, `assignable = false`; `TPUSpace` <-> `TPUSpace`: `accessible = true`, `assignable = true`).
- `Kokkos_TPU_DeepCopy.hpp` / `Kokkos_TPU_DeepCopy.cpp` — `Impl::DeepCopy` specializations (`HostSpace` <-> `TPUSpace`, `TPUSpace` <-> `TPUSpace`).
- `Kokkos_TPU_Error.hpp` — `PJRT_Error*` checking macro that extracts message/code, destroys `PJRT_Error*`, and calls `Kokkos::Impl::throw_runtime_exception(...)`.
- `Kokkos_TPU_ZeroMemset.hpp`, `Kokkos_TPU_ParallelFor_Range.hpp`, etc.

**Mandatory `ExecSpaceManager` static_assert contract** (`core/src/impl/Kokkos_ExecSpaceManager.hpp`):
- `TPU` must be regular (default-constructible, copy/move constructible & assignable, `==` and `!=`).
- `sizeof(Kokkos::Experimental::TPU) <= 2 * sizeof(void*)` — store state via `Kokkos::Impl::HostSharedPtr<Impl::TPUInternal>` (just like `HIP` and `Serial`).
- Member typedefs: `execution_space`, `memory_space`, `device_type`, `array_layout`, `size_type` (unsigned), `index_type` (`std::make_signed_t<size_type>`), `scratch_memory_space`.
- Methods: `impl_initialize(InitializationSettings const&)`, `impl_finalize()`, `fence(std::string const& = ...) const`, `impl_static_fence(std::string const&)`, `print_configuration(std::ostream&, bool = false) const`, `concurrency() const -> int`, `static const char* name()`.

### 4. SPDX & Style Conventions
Every new `.hpp`, `.cpp`, and `.cmake` file must begin with the Kokkos SPDX header (required by `REUSE.toml`):
```cpp
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
```
Keep `#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE` guards consistent with `core/src/Serial/Kokkos_Serial.hpp`.

### 5. Unit Test Registration
When adding unit tests under `core/unit_test/`:
- Create `core/unit_test/category_files/TestTPU_Category.hpp` with `#define TEST_CATEGORY_NUMBER 10` (next free ID after `NextSilicon` = 9) and `#define TEST_EXECSPACE Kokkos::Experimental::TPU`.
- Add `KOKKOS_TPU_FEATURE_LEVEL` and `KOKKOS_TPU_NAME Experimental::TPU` in `core/unit_test/CMakeLists.txt`, or add dedicated `core/unit_test/tpu/TestTPU_*.cpp` targets using `kokkos_add_executable_and_test`.

## Verification Commands
1. Verify all new files have SPDX headers and clean formatting:
   ```bash
   head -n 2 /content/kokkos/core/src/TPU/* /content/kokkos/core/src/fwd/Kokkos_Fwd_TPU.hpp /content/kokkos/core/src/decl/Kokkos_Declare_TPU.hpp
   git -C /content/kokkos diff --check
   ```
2. Reconfigure CMake (mandatory after adding files because of `append_glob`) and build `kokkoscore` with TPU **ON**:
   ```bash
   CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache cmake -S /content/kokkos -B /content/kokkos/build -G Ninja \
     -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
     -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_TPU=ON -DKokkos_ENABLE_TESTS=OFF
   CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache cmake --build /content/kokkos/build --target kokkoscore -j"$(nproc)"
   ```
3. Regression-check that `-DKokkos_ENABLE_TPU=OFF` still configures and builds cleanly so Serial is unaffected:
   ```bash
   CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache cmake -S /content/kokkos -B /content/kokkos/build-serial -G Ninja \
     -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
     -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_TPU=OFF -DKokkos_ENABLE_TESTS=OFF
   CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache cmake --build /content/kokkos/build-serial --target kokkoscore -j"$(nproc)"
   rm -rf /content/kokkos/build-serial
   ```

## Failure Recovery
- **`KokkosCore_Config_FwdBackend.hpp: fatal error: fwd/Kokkos_Fwd_TPU.hpp: No such file or directory`**: The filename suffix must match the exact case in `kokkos_device_option(TPU ...)` (all-caps `TPU` -> `Kokkos_Fwd_TPU.hpp` and `Kokkos_Declare_TPU.hpp`).
- **`static_assert` failure in `ExecSpaceManager.hpp`**: Check `sizeof(TPU) <= 2 * sizeof(void*)` (wrap internals in `HostSharedPtr<Impl::TPUInternal>`), verify `index_type` is `std::make_signed_t<size_type>`, and check `const` qualifiers on `fence()`, `print_configuration()`, and `concurrency()`.
- **Linker error: undefined reference to `Kokkos::Experimental::TPU::...`**: New `.cpp` file in `core/src/TPU/` was added without re-running CMake (`append_glob` caches the file list at configure time). Re-run `cmake /content/kokkos/build`.
- **Compile error about `Kokkos::SharedSpace` or `Kokkos::SharedHostPinnedSpace`**: Ensure `KOKKOS_ENABLE_TPU` is excluded in **both** `core/src/Kokkos_Macros.hpp` and `core/src/Kokkos_Core_fwd.hpp`.
