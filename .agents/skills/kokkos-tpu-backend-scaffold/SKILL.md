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
2. `core/src/decl/Kokkos_Declare_TPU.hpp` — Guard with `#if defined(KOKKOS_ENABLE_TPU)` and include `<TPU/Kokkos_TPU.hpp>`, `<TPU/Kokkos_TPU_Space.hpp>`, `<TPU/Kokkos_TPU_DeepCopy.hpp>`, `<TPU/Kokkos_TPU_ZeroMemset.hpp>`, `<TPU/Kokkos_TPU_ParallelFor_Range.hpp>`, `<TPU/Kokkos_TPU_StableHLO.hpp>`, etc.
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
   - In `get_device_count()`, add `#elif defined(KOKKOS_ENABLE_TPU)` returning `Kokkos::Experimental::TPU::impl_num_devices()`.
   - In `Kokkos::device_id()`, add `#elif defined(KOKKOS_ENABLE_TPU)` setting `int device = Experimental::TPU().tpu_device();`.

### 3. `core/src/TPU/` File Layout & Compile-Time Contracts
Implemented layout under `core/src/TPU/` (mirroring `core/src/HIP/`, `core/src/OpenACC/`, and `core/src/NextSilicon/`):
- `Kokkos_TPU.hpp` / `Kokkos_TPU.cpp` — `Kokkos::Experimental::TPU` ExecutionSpace + `Tools::Experimental::DeviceTypeTraits<Experimental::TPU>` + factory registration:
  ```cpp
  namespace Kokkos::Impl {
  int g_tpu_space_factory_initialized =
      initialize_space_factory<Experimental::TPU>("190_TPU");
  }
  ```
- `Kokkos_TPU_Instance.hpp` / `Kokkos_TPU_Instance.cpp` — Splits process-shared `TPURuntime` (`std::shared_ptr<TPURuntime>`, managing process-wide `dlopen` of `libtpu.so` via `std::call_once` + `PJRT_Plugin_Initialize`, `const PJRT_Api*`, `PJRT_Client*`, addressable `PJRT_Device*`, synthetic 256B-aligned HBM allocation registry with typed `PJRT_Buffer*` residency, transfer stats, bounded LRU `PJRT_LoadedExecutable*` compile cache with safe async drain on eviction/clear and Kokkos Tools compile region guards, and active instance registry) from per-instance `Impl::TPUInternal` (owning `instance_id()` and per-instance `m_pending_events`, drained per-instance by `fence()` / `~TPUInternal()` and across all instances by `impl_static_fence()` / host-sync transfers). Destroys all pending events, buffers, and cached executables **before** `PJRT_Client_Destroy`.
- `Kokkos_TPU_Space.hpp` / `Kokkos_TPU_Space.cpp` — `Kokkos::Experimental::TPUSpace` and `MemorySpaceAccess` specializations (`HostSpace` <-> `TPUSpace`: `accessible = false`, `assignable = false`; `TPUSpace` <-> `TPUSpace`: `accessible = true`, `assignable = true`).
- `Kokkos_TPU_SharedAllocationRecord.cpp` — Explicit instantiation via `KOKKOS_IMPL_HOST_INACCESSIBLE_SHARED_ALLOCATION_RECORD_EXPLICIT_INSTANTIATION(Kokkos::Experimental::TPUSpace)` (required because `TPUSpace` is host-inaccessible).
- `Kokkos_TPU_DeepCopy.hpp` / `Kokkos_TPU_DeepCopy.cpp` — All 6 `Impl::DeepCopy` specializations (`HostSpace` <-> `TPUSpace`, `TPUSpace` <-> `TPUSpace`, for `TPU` and generic `ExecutionSpace`).
- `Kokkos_TPU_ZeroMemset.hpp` — `Impl::ZeroMemset<Experimental::TPU>` used by default-initialized `Kokkos::View<T*, TPUSpace>`.
- `Kokkos_TPU_Trace.hpp` — Pure-C++20 StableHLO tracing engine (`TPUTraceBuilder`, `TPUViewRef<T, 1..4>`/`tpu_view`, `TPUTraceIndex`, `TPUExpr`, `TPUTraceAccum`, `TPUTraceScanAccum`/`TPUTraceScanAccumAny`, `tpu_cast`, math ops) emitting cached StableHLO MLIR with `%argK` runtime scalars, multi-axis `iota`/`broadcast_in_dim`/`transpose`, `dynamic_update_slice` ND halo preservation, and Hillis-Steele `O(N log N)` prefix-scan lowering.
- `Kokkos_TPU_ViewOps.hpp` — Native `Impl::ViewFill` and `Impl::ViewCopy` dispatch (cached StableHLO `broadcast_in_dim` fills, zero-D2H StableHLO `transpose`/`convert` contiguous copies, and strided bounding-span fallbacks for rank 1..8).
- `Kokkos_TPU_ParallelFor_Range.hpp` — `Impl::ParallelFor<Functor, RangePolicy<Traits...>, Experimental::TPU>` lowering traceable functors (`WorkTag`, sub-ranges, compound ops) to StableHLO via `tpu_execute_stablehlo`, plus native `ViewFill` and `ViewCopy` dispatch.
- `Kokkos_TPU_MDRangePolicy.hpp` — `default_outer_direction<TPU>`, `default_inner_direction<TPU>`, `Impl::ParallelFor<Functor, MDRangePolicy<Traits...>, Experimental::TPU>` (`ViewFill`, `ViewCopy`, and StableHLO-traced rank 2..4 functors), and `Impl::ParallelReduce<..., MDRangePolicy<Traits...>, Experimental::TPU>`.
- `Kokkos_TPU_Team.hpp` — `Experimental::Impl::TPUTeamMember` (full `TeamHandle` concept) and `Impl::TeamPolicyInternal<Experimental::TPU, Properties...>` (semiregular, occupancy/hint-preserving, with explicit runtime-exception guards on `TeamPolicy` `ParallelFor`/`ParallelReduce`).
- `Kokkos_TPU_ParallelReduce_Range.hpp` — `Impl::ParallelReduce<CombinedFunctorReducerType, RangePolicy<Traits...>, Experimental::TPU>` supporting `Sum`/`Prod`/`Max`/`Min`/`MinMax`/`MinLoc`/`MaxLoc`, `WorkTag`, sub-ranges, empty-range identity init, host scalars, and async rank-0 `TPUSpace` View outputs.
- `Kokkos_TPU_ParallelScan_Range.hpp` — `Impl::ParallelScan` and `Impl::ParallelScanWithTotal` for `RangePolicy<Traits..., Experimental::TPU>` supporting inclusive, exclusive, and in-place scans, `WorkTag`, sub-ranges, host scalars, and async rank-0 `TPUSpace` View totals.
- `Kokkos_TPU_MatMul.hpp` — Native MXU `tpu_matmul` (2D GEMM) and `tpu_matvec` via `stablehlo.dot_general` (`LayoutRight`/`LayoutLeft`, `f32`/`f64`/`bf16`, mixed-precision `BF16 x BF16 -> F32`).
- `Kokkos_TPU_StableHLO.hpp` / `Kokkos_TPU_StableHLO.cpp` — `TPUDtype`, `TPUTensorArg`, and `tpu_execute_stablehlo(...)` (keeping `xla/pjrt/c/pjrt_c_api.h` private to `.cpp` files).
- `Kokkos_TPU_Error.hpp` — Internal `.cpp`-only helpers for `PJRT_Error*` checking/destruction (`KOKKOS_IMPL_TPU_PJRT_SAFE_CALL`), `PJRT_Event*` await+destroy (`KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT`), and `PJRT_Buffer_Delete` + `PJRT_Buffer_Destroy`.

**Mandatory `ExecSpaceManager` static_assert contract** (`core/src/impl/Kokkos_ExecSpaceManager.hpp`):
- `TPU` must be regular (default-constructible, copy/move constructible & assignable, `==` and `!=`).
- `sizeof(Kokkos::Experimental::TPU) <= 2 * sizeof(void*)` — store state via `Kokkos::Impl::HostSharedPtr<Impl::TPUInternal>` (note: `HostSharedPtr` does not define `operator!=(nullptr_t)`; check `.get() != nullptr`).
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
Active TPU unit tests under `core/unit_test/`:
- `core/unit_test/category_files/TestTPU_Category.hpp` (`TEST_CATEGORY_NUMBER 10`, `TEST_EXECSPACE Kokkos::Experimental::TPU`).
- `core/unit_test/CMakeLists.txt` defines `KOKKOS_TPU_FEATURE_LEVEL 1`, `KOKKOS_TPU_NAME Experimental::TPU`, and dedicated `if(Kokkos_ENABLE_TPU)` targets:
  - `CoreUnitTest_TPU_Init` (`UnitTestMain.cpp` + `tpu/TestTPU_Init.cpp`)
  - `CoreUnitTest_TPU_Memory` (`UnitTestMainInit.cpp` + `tpu/TestTPU_Memory.cpp`)
  - `CoreUnitTest_TPU_StableHLO` (`UnitTestMainInit.cpp` + `tpu/TestTPU_StableHLO.cpp`)
  - `CoreUnitTest_TPU_Fence` (`UnitTestMainInit.cpp` + `tpu/TestTPU_Fence.cpp`)
  - `CoreUnitTest_TPU_PartitionSpace` (`UnitTestMainInit.cpp` + `tpu/TestTPU_PartitionSpace.cpp`)
  - `CoreUnitTest_TPU_ParallelFor` (`UnitTestMainInit.cpp` + `tpu/TestTPU_ParallelFor.cpp`)
  - `CoreUnitTest_TPU_ParallelReduce` (`UnitTestMainInit.cpp` + `tpu/TestTPU_ParallelReduce.cpp`)
  - `CoreUnitTest_TPU_ParallelScan` (`UnitTestMainInit.cpp` + `tpu/TestTPU_ParallelScan.cpp`)
  - `CoreUnitTest_TPU_MDRange` (`UnitTestMainInit.cpp` + `tpu/TestTPU_MDRange.cpp`)
  - `CoreUnitTest_TPU_MathAndTypes` (`UnitTestMainInit.cpp` + `tpu/TestTPU_MathAndTypes.cpp`)
  - `CoreUnitTest_TPU_ToolsAndCache` (`UnitTestMainInit.cpp` + `tpu/TestTPU_ToolsAndCache.cpp`)
  - `CoreUnitTest_TPU_Core` (`UnitTestMainInit.cpp` + 13 whitelisted upstream suites: `CommonPolicyConstructors`, `Concepts`, `DeepCopy_SameArgument`, `FunctorAnalysis`, `HostSharedPtr`, `MDSpanConversion`, `ReducerCTADs`, `SharedAlloc`, `Timer`, `ViewBadAlloc`, `ViewCtorDimMatch`, `ViewCtorProp`, `ViewHooks`)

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
