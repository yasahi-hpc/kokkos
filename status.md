# Kokkos TPU Backend Status

**Branch:** `tpu-dev` (`origin/tpu-dev`)  
**Last updated:** 2026-12-16  
**Verified hardware/runtime:** Google Colab TPU `v5e-1` (`TPU v5 lite`, `/dev/vfio/0`, `TPU_0(process=0,(0,0,0,0))`), `libtpu 0.0.50` (PJRT C API `0.116`, `struct_size=1144`), `g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`, `ccache 4.9.1`, C++20.

---

## 1. What Has Been Implemented

### 1.1 Vendored OpenXLA PJRT C API Header
- Pinned `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` to OpenXLA commit `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce` (`PJRT_API_MAJOR=0`, `PJRT_API_MINOR=116`, `PJRT_Api_STRUCT_SIZE=1144`), matching `libtpu.so` `0.0.50`.
- Added `tpls/pjrt-hash.txt`, `tpls/pjrt/LICENSE`, and `REUSE.toml` annotations for `tpls/pjrt/**` and `.agents/logs/**`.
- Kept `tpls/pjrt` as a `SYSTEM PRIVATE` include directory on `kokkoscore` so `pjrt_c_api.h` is isolated to `core/src/TPU/*.cpp` and never leaks into public Kokkos headers.

### 1.2 CMake & Kokkos Core Wiring (`-DKokkos_ENABLE_TPU=ON`)
- Registered `TPU` device backend option and generated config/include hooks:
  - `cmake/kokkos_enable_devices.cmake` (`kokkos_device_option(TPU OFF DEVICE ...)`)
  - `cmake/KokkosCore_config.h.in` (`#cmakedefine KOKKOS_ENABLE_TPU`)
  - `cmake/kokkos_configure_trilinos.cmake` (atomic-bypass exclusion)
  - `cmake/kokkos_arch.cmake` (`Device Parallel: Kokkos::Experimental::TPU` reporting & device backend mutual exclusion)
  - `core/src/CMakeLists.txt` (`TPU/*.cpp` & `TPU/*.hpp` globbing, private `tpls/pjrt` include, `${CMAKE_DL_LIBS}` linking)
  - `algorithms/CMakeLists.txt`, `containers/CMakeLists.txt`, `simd/CMakeLists.txt` (subpackage test guards while TPU is experimental)
- Wired core forward, declaration, macro, profiling, and runtime query hooks:
  - `core/src/fwd/Kokkos_Fwd_TPU.hpp` (`Kokkos::Experimental::TPU`, `Kokkos::Experimental::TPUSpace`)
  - `core/src/decl/Kokkos_Declare_TPU.hpp`
  - `core/src/Kokkos_Macros.hpp` (`KOKKOS_ENABLE_ATOMICS_BYPASS` guard, `KOKKOS_ENABLE_DEFAULT_DEVICE_TYPE_TPU` priority, exclusion from `KOKKOS_HAS_SHARED_SPACE` and `KOKKOS_HAS_SHARED_HOST_PINNED_SPACE`)
  - `core/src/Kokkos_Core_fwd.hpp` (`DefaultExecutionSpace = Experimental::TPU`, `DefaultMemorySpace = Experimental::TPUSpace`, shared-space exclusions)
  - `core/src/impl/Kokkos_Profiling_Interface.hpp` (`DeviceType::TPU = 10`)
  - `core/src/impl/Kokkos_Core.cpp` (`get_device_count()` -> `TPU::impl_num_devices()`, `Kokkos::device_id()` -> `TPU().tpu_device()`)

### 1.3 TPU Backend Implementation (`core/src/TPU/`)
- `Kokkos_TPU.hpp` / `Kokkos_TPU.cpp`: `Kokkos::Experimental::TPU` execution space satisfying all `ExecSpaceManager` compile-time contracts (`sizeof(TPU) <= 2 * sizeof(void*)` via `HostSharedPtr<Impl::TPUInternal>`, regular type, `impl_initialize`/`impl_finalize`, `fence`, `impl_static_fence`, `print_configuration`, `concurrency`, `tpu_device`, `impl_num_devices`, `impl_create_instance`, `Impl::impl_partition_space` for `Kokkos::Experimental::partition_space`, `DeviceTypeTraits<TPU>`, factory `"190_TPU"`).
- `Kokkos_TPU_Instance.hpp` / `Kokkos_TPU_Instance.cpp`: Splits process-shared `TPURuntime` (`std::shared_ptr<TPURuntime>`) from per-instance `Impl::TPUInternal`, handling:
  - Dynamic loading of `libtpu.so` (`TPU_LIBRARY_PATH` -> `LIBTPU_PATH` -> `/usr/local/lib/python*/{dist,site}-packages/libtpu/libtpu.so` -> `libtpu.so`) with process-wide handle retention and one-time `PJRT_Plugin_Initialize`.
  - `PJRT_Client` lifecycle (`PJRT_Client_Create` / `PJRT_Client_Destroy`), platform/device metadata queries, and addressable device selection.
  - Mutex-protected HBM allocation registry mapping synthetic 256B-aligned device addresses (`0x100000000000+`) to `U8[size]` `PJRT_Buffer*` handles on TPU HBM plus an optional on-device resident typed `PJRT_Buffer*` slice (`TypedResidentBuffer` with lazy `raw_dirty` sync), supporting `SharedAllocationHeader` offset arithmetic, subviews, `BadAlloc`-compatible `nullptr` returns on oversized/failed allocations, direct typed `H2D`/`D2H` fast paths, zero-roundtrip chained/in-place StableHLO execution, and transfer/residency counters (`host_to_device_transfer_count`, `device_to_host_transfer_count`, `typed_resident_hit_count`, `live_pjrt_buffer_count`).
  - Bounded LRU `PJRT_LoadedExecutable*` compilation cache (default capacity `256`, configurable via `executable_cache_capacity()` / `set_executable_cache_capacity()` / `executable_eviction_count()` / `clear_executable_cache()`, draining all active instances before calling `PJRT_LoadedExecutable_Destroy` on evicted/cleared handles, using minimal 6-byte serialized `xla::CompileOptionsProto` `{0x1a, 0x04, 0x20, 0x01, 0x28, 0x01}` for `num_replicas=1, num_partitions=1`, with Kokkos Tools `pushRegion`/`popRegion` profiling guards around `PJRT_Client_Compile`), and deterministic destruction of all buffers and executables before `PJRT_Client_Destroy`.
  - Per-instance pending async `PJRT_Event*` queue (`m_pending_events`) with deferred reclamation of temporary input and retired output `PJRT_Buffer*` handles, drained per-instance by `TPU::fence()` / `~TPUInternal()`, and across all active instances by `TPU::impl_static_fence()` and host-sync transfers (`DeepCopy`/`ZeroMemset`/`deallocate`).
- `Kokkos_TPU_Error.hpp`: Internal helpers for `PJRT_Error*` formatting/destruction (`KOKKOS_IMPL_TPU_PJRT_SAFE_CALL`), `PJRT_Event*` await+destroy (`KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT`), and `PJRT_Buffer_Delete` + `PJRT_Buffer_Destroy`.
- `Kokkos_TPU_Space.hpp` / `Kokkos_TPU_Space.cpp` & `Kokkos_TPU_SharedAllocationRecord.cpp`: `Kokkos::Experimental::TPUSpace` (`HostInaccessibleSharedAllocationRecordCommon<TPUSpace>`, `MemorySpaceAccess` traits, Kokkos Tools allocation profiling hooks).
- `Kokkos_TPU_DeepCopy.hpp` / `Kokkos_TPU_DeepCopy.cpp`: All 6 `Kokkos::Impl::DeepCopy` specializations (`H2D`, `D2H`, `D2D` for `TPU` and generic `ExecutionSpace`).
- `Kokkos_TPU_ZeroMemset.hpp`: `Kokkos::Impl::ZeroMemset<Experimental::TPU>` (enables default zero-initialized `Kokkos::View<T*, TPUSpace>`).
- `Kokkos_TPU_Trace.hpp`: Pure-C++20 StableHLO tracing engine (`TPUTraceBuilder`, `TPUViewRef<T, Rank=1..4>`/`tpu_view`, `TPUTraceIndex`, `TPUExpr`, `TPUTraceAccum`, `TPUTraceMinMaxAccum`, `TPUTraceValLocAccum`, `TPUTraceScanAccum`/`TPUTraceScanAccumAny`, `tpu_cast`, `tpu_select`, comparison/logical ops `<`/`<=`/`>`/`>=`/`==`/`!=`/`&&`/`||`/`!`, and math ops `abs`/`sqrt`/`rsqrt`/`exp`/`log`/`sin`/`cos`/`tanh`/`floor`/`ceil`/`pow`/`clamp`/`max`/`min`) supporting `f32`/`f64`/`bf16` (`tpu_bfloat16_t`)/`i32`/`ui32`/`i64`/`ui64`/`i1`, intra-kernel read-after-write SSA forwarding, multi-axis `iota`/`broadcast_in_dim`/`transpose`, on-device `dynamic_update_slice` halo preservation, 2-operand `stablehlo.reduce` for `MinLoc`/`MaxLoc`, and Hillis-Steele `O(N log N)` prefix-scan lowering.
- `Kokkos_TPU_ViewOps.hpp`: Native `Kokkos::Impl::ViewFill` and `Kokkos::Impl::ViewCopy` dispatch supporting cached StableHLO `broadcast_in_dim` fills, zero-D2H StableHLO `transpose`/`convert` contiguous copies (`LayoutLeft` <-> `LayoutRight`, mixed StableHLO dtypes including `BF16`), and minimal bounding-span strided fallbacks for arbitrary rank 1–8 views and POD types.
- `Kokkos_TPU_ParallelFor_Range.hpp`: `Kokkos::Impl::ParallelFor<Functor, RangePolicy<...>, TPU>` lowering traceable Kokkos functors (including `WorkTag` and sub-ranges) to StableHLO via `tpu_execute_stablehlo`, plus native `ViewFill` and `ViewCopy` dispatch.
- `Kokkos_TPU_MDRangePolicy.hpp`: `Kokkos::default_outer_direction<TPU>`, `Kokkos::default_inner_direction<TPU>`, `Kokkos::Impl::ParallelFor<Functor, MDRangePolicy<...>, TPU>` (supporting `ViewFill`, `ViewCopy`, and StableHLO-traced rank 2..4 functors including halo stencils, transposes, and 1D-into-ND broadcasts), and `Kokkos::Impl::ParallelReduce<..., MDRangePolicy<...>, TPU>` (`Sum`/`Prod`/`Max`/`Min`, `WorkTag`, empty-range identity, host scalar and async rank-0 `TPUSpace` View outputs).
- `Kokkos_TPU_Team.hpp`: `Kokkos::Experimental::Impl::TPUTeamMember` (satisfying the full `Kokkos::TeamHandle` concept) and `Kokkos::Impl::TeamPolicyInternal<Experimental::TPU, Properties...>` (semiregular, occupancy/hint-preserving, with explicit runtime-exception guards on `ParallelFor`/`ParallelReduce` over `TeamPolicy`).
- `Kokkos_TPU_ParallelReduce_Range.hpp`: `Kokkos::Impl::ParallelReduce<CombinedFunctorReducerType, RangePolicy<...>, TPU>` supporting `Sum`/`Prod`/`Max`/`Min`/`MinMax`/`MinLoc`/`MaxLoc` (with deterministic lowest-index tie-breaking), `WorkTag`, sub-ranges, empty-range identity initialization, host scalars, and async rank-0 `TPUSpace` View outputs.
- `Kokkos_TPU_ParallelScan_Range.hpp`: `Kokkos::Impl::ParallelScan` and `Kokkos::Impl::ParallelScanWithTotal` for `RangePolicy<..., TPU>`, tracing Kokkos's 2-pass (`final_pass=false`/`true`) inclusive, exclusive, and in-place scan idioms to Hillis-Steele StableHLO prefix scans (`f32`/`f64`/`bf16`/`i32`/`ui32`/`i64`/`ui64`, `WorkTag`, sub-ranges, host scalars, and async rank-0 `TPUSpace` View totals).
- `Kokkos_TPU_MatMul.hpp`: Native TPU MXU `Kokkos::Experimental::tpu_matmul` (2D GEMM `C = A @ B`) and `Kokkos::Experimental::tpu_matvec` (`y = A @ x`) via `stablehlo.dot_general` supporting `LayoutRight`/`LayoutLeft` and mixed-precision `BF16 x BF16 -> F32` with 0 D2H transfers and Kokkos Tools `pushRegion`/`popRegion` instrumentation.
- `Kokkos_TPU_StableHLO.hpp` / `Kokkos_TPU_StableHLO.cpp`: `TPUDtype` (`PRED`, `U8`, `BF16`, `S32`, `U32`, `S64`, `U64`, `F32`, `F64`), trivially copyable 2-byte `tpu_bfloat16_t`, `TPUTensorArg`, and `Kokkos::Experimental::tpu_execute_stablehlo(...)`.

### 1.4 Unit Tests, Skills, and Logs
- Unit tests under `core/unit_test/tpu/` and `core/unit_test/category_files/TestTPU_Category.hpp`, registered in `core/unit_test/CMakeLists.txt`:
  - `Kokkos_CoreUnitTest_TPU_Init` (`core/unit_test/tpu/TestTPU_Init.cpp`)
  - `Kokkos_CoreUnitTest_TPU_Memory` (`core/unit_test/tpu/TestTPU_Memory.cpp`)
  - `Kokkos_CoreUnitTest_TPU_StableHLO` (`core/unit_test/tpu/TestTPU_StableHLO.cpp`)
  - `Kokkos_CoreUnitTest_TPU_Fence` (`core/unit_test/tpu/TestTPU_Fence.cpp`)
  - `Kokkos_CoreUnitTest_TPU_PartitionSpace` (`core/unit_test/tpu/TestTPU_PartitionSpace.cpp`)
  - `Kokkos_CoreUnitTest_TPU_ParallelFor` (`core/unit_test/tpu/TestTPU_ParallelFor.cpp`)
  - `Kokkos_CoreUnitTest_TPU_ParallelReduce` (`core/unit_test/tpu/TestTPU_ParallelReduce.cpp`)
  - `Kokkos_CoreUnitTest_TPU_ParallelScan` (`core/unit_test/tpu/TestTPU_ParallelScan.cpp`)
  - `Kokkos_CoreUnitTest_TPU_MDRange` (`core/unit_test/tpu/TestTPU_MDRange.cpp`)
  - `Kokkos_CoreUnitTest_TPU_MathAndTypes` (`core/unit_test/tpu/TestTPU_MathAndTypes.cpp`)
  - `Kokkos_CoreUnitTest_TPU_ToolsAndCache` (`core/unit_test/tpu/TestTPU_ToolsAndCache.cpp`)
  - `Kokkos_CoreUnitTest_TPU_Core` (13 whitelisted upstream Kokkos core suites: `CommonPolicyConstructors`, `Concepts`, `DeepCopy_SameArgument`, `FunctorAnalysis`, `HostSharedPtr`, `MDSpanConversion`, `ReducerCTADs`, `SharedAlloc`, `Timer`, `ViewBadAlloc`, `ViewCtorDimMatch`, `ViewCtorProp`, `ViewHooks`)
- Updated all 5 skills under `.agents/skills/` and memory log `.agents/memory/ARCHITECTURE_LOG.md` (mirrored to Google Drive).

---

## 2. What Has Been Tested & Verified

| Stage | Target / Check | Result | Verification Log |
| --- | --- | --- | --- |
| 1. PJRT ABI Smoke | C++20 `-Wall -Wextra -Werror` `dlopen("libtpu.so")` + `GetPjrtApi()` | Passed (`runtime=0.116`, `header=0.116`, `struct_size=1144`) | `.agents/logs/01_pjrt_discovery_smoke.log` |
| 2. Build & Regression | `kokkoscore` with `-DKokkos_ENABLE_TPU=ON` and `-DKokkos_ENABLE_TPU=OFF` (Serial-only) | Both built cleanly (`libkokkoscore.a`) | `.agents/logs/02_tpu_scaffold_build.log` |
| 3. TPU Lifecycle | `Kokkos_CoreUnitTest_TPU_Init` (2 tests: compile-time traits, init/query/config/fence/finalize) — run twice consecutively | 2/2 Passed; clean `/dev/vfio/0` teardown (~2.5s/run) | `.agents/logs/03_tpu_init_test.log` |
| 4. Memory & Views | `Kokkos_CoreUnitTest_TPU_Memory` (4 tests: raw alloc/copy/zero, `View` zero-init & round-trip for `N=0,1,137,65536`, subview partial `deep_copy`, 100-iter HBM zero-leak loop) — run twice consecutively | 4/4 Passed (~47–62ms test body, 0 leaked buffers) | `.agents/logs/04_tpu_memory_test.log` |
| 5. StableHLO Execution | `Kokkos_CoreUnitTest_TPU_StableHLO` (3 initial tests: AXPY and sum reduction vs `Kokkos::Serial` for `N=1,137,65536`, 100-iter cached executable loop) | 3/3 suites (9/9 GTest cases) Passed | `.agents/logs/05_tpu_stablehlo_test.log` |
| 6. Typed HBM Residency | `Kokkos_CoreUnitTest_TPU_StableHLO` (5 tests: + `chained_ops_zero_host_roundtrips`, `in_place_update_and_h2d_coherence`, 100-iter loop transfer assertions) + full `CoreUnitTest_TPU_*` suite & repeat run | 3/3 suites (11/11 GTest cases) Passed; 0 D2H on chained/in-place/100-iter loops (~16–23ms vs ~63–75ms), 0 leaked `PJRT_Buffer*` | `.agents/logs/06_tpu_typed_residency_test.log` |
| 7. Async Events & `fence()` | `Kokkos_CoreUnitTest_TPU_Fence` (4 tests: instance `fence()`, global `Kokkos::fence()`, implicit `deep_copy` drain, 50-op async burst zero-leak) + full 4-suite `CoreUnitTest_TPU_*` run & repeat teardown | 4/4 suites (15/15 GTest cases) Passed; 100-iter async AXPY dropped to 6 ms, 0 leaked events/buffers | `.agents/logs/07_tpu_async_fence_test.log` |
| 8. Multi-Instance `partition_space` | `Kokkos_CoreUnitTest_TPU_PartitionSpace` (3 tests: distinct instances sharing `TPURuntime`, independent per-instance `fence()` vs global `Kokkos::fence()`, scoped instance teardown) + full 5-suite run & repeat teardown | 5/5 suites (18/18 GTest cases) Passed; independent queues verified, 0 leaked events/buffers | `.agents/logs/08_tpu_partition_space_test.log` |
| 9. `ParallelFor` Tracing | `Kokkos_CoreUnitTest_TPU_ParallelFor` (5 tests: AXPY `N=0,1,137,65536`, `iota`/math, 1D stencil boundary preservation, `+=` + `WorkTag`, 100-iter varying scalar cached async loop) — run twice consecutively | 5/5 Passed (23–24ms for 100 async iters, 1 compile, 0 D2H, 0 leaks) | `.agents/logs/09_tpu_parallel_for_test.log` |
| 10. `ParallelReduce` + Reducers | `Kokkos_CoreUnitTest_TPU_ParallelReduce` (4 tests: dot product `N=0,1,137,65536`, `Sum`/`Prod`/`Max`/`Min` + empty identity, chained `parallel_for -> async device-View parallel_reduce`, sub-range `WorkTag` `int32_t`) + full 7-suite run & repeat teardown | 7/7 suites (27/27 GTest cases) Passed; 0 D2H on chained device reduction, 0 leaks | `.agents/logs/10_tpu_parallel_reduce_test.log` |
| 11. Upstream Core Tests (5a) | `Kokkos_CoreUnitTest_TPU_Core` (7 upstream suites: `DeepCopy_SameArgument`, `HostSharedPtr`, `ReducerCTADs`, `Timer`, `ViewBadAlloc`, `ViewCtorDimMatch`, `ViewCtorProp`) + `TPURuntime::allocate_device_bytes` `BadAlloc` fix + `Kokkos_TPU_MDRangePolicy.hpp` | 8/8 suites (40 active GTests Passed, 4 debug-only skips); repeat teardown Passed | `.agents/logs/11_tpu_upstream_core_test.log` |
| 12. Native `ViewFill` (5b) | `Kokkos_CoreUnitTest_TPU_Memory` (+2 tests: `view_fill_scalar_types_and_ranks` for 0D–3D, `float`/`double`/`int32_t`/`int64_t` StableHLO + `uint16_t` POD fallback + contiguous subview; `view_fill_chained_with_parallel_for_and_reduce`) + full 8-suite run & repeat teardown | 8/8 suites (42 active GTests Passed, 4 debug-only skips); 0 D2H on async fill->for->reduce chain, cached executable hit across scalars, 0 leaks | `.agents/logs/12_tpu_view_fill_test.log` |
| 13. `TeamPolicy` Contract & Core Expansion (Step 6) | `Kokkos_TPU_Team.hpp` (`TPUTeamMember` + `TeamPolicyInternal<TPU>`) + 6 new upstream suites in `Kokkos_CoreUnitTest_TPU_Core` (`CommonPolicyConstructors`, `Concepts`, `FunctorAnalysis`, `MDSpanConversion`, `SharedAlloc`, `ViewHooks`) + full 8-suite run & repeat teardown | 8/8 suites (48 active GTests Passed, 4 debug-only skips); 1,200-alloc `SharedAlloc` & full `TeamHandle` concept checks Passed; clean `/dev/vfio/0` teardown | `.agents/logs/13_tpu_team_policy_and_upstream_core_test.log` |
| 14. `ParallelScan` (Step 7) | `Kokkos_CoreUnitTest_TPU_ParallelScan` (4 tests: inclusive/exclusive `N=0,1,137,65536` `f32`/`i32` vs `Serial`, in-place `i64` + dual exclusive/inclusive `f64`, sub-range `WorkTag` struct functor, 4-stage async `ViewFill->for->scan->reduce` zero-D2H chain) + full 9-suite run & repeat teardown | 9/9 suites (52 active GTests Passed, 4 debug-only skips); 0 D2H on 4-stage async chain, cached executable hit, 0 leaks | `.agents/logs/14_tpu_parallel_scan_test.log` |
| 15. Native `ViewCopy` & Strided `ViewFill` (Step 8a) | `Kokkos_CoreUnitTest_TPU_Memory` (+2 tests: 2D/3D `LayoutRight <-> LayoutLeft` transpose + mixed-dtype `i32->f32` convert with 0 D2H when resident; strided 1D column & 2D interior tile `ViewFill`/`ViewCopy`) + C-order `host_layout` fix for ND `PJRT_Buffer_ToHostBuffer` | 9/9 suites (54 active GTests Passed, 4 debug-only skips); 0 D2H on resident transposes/converts, repeat teardown Passed | `.agents/logs/15_tpu_view_copy_and_strided_fill_test.log` |
| 16. ND `MDRangePolicy` For & Reduce (Step 8b) | `Kokkos_CoreUnitTest_TPU_MDRange` (4 tests: 2D 5-point halo stencil via `dynamic_update_slice`, 1D-into-2D outer product + `LayoutLeft` + transpose kernel, 3D `WorkTag` `i32` `parallel_for`, 2D `Sum`/`Max`/`Min` + empty identity + async 0-D2H chain) + full 10-suite run & repeat teardown | 10/10 suites (58 active GTests Passed, 4 debug-only skips); 0 D2H on resident 2D chain, 0 leaks, clean `/dev/vfio/0` teardown | `.agents/logs/16_tpu_mdrange_test.log` |
| 17. `BF16`/`U32`/`U64`/Predicates/Math (Step 9a) | `Kokkos_CoreUnitTest_TPU_MathAndTypes` (4 tests: `tpu_bfloat16_t` fill/for/cast/mixed-precision reduce/copy, `uint32_t`/`uint64_t` unsigned compare/max/scan, `compare`/`&&`/`||`/`!`/`tpu_select`, `sin`/`cos`/`tanh`/`pow`/`rsqrt`/`floor`/`ceil`/`clamp`) + intra-kernel read-after-write SSA forwarding | 11/11 suites (62 active GTests Passed, 4 debug-only skips); repeat teardown Passed | `.agents/logs/17_tpu_math_and_types_test.log` |
| 18. `MinMax`/`MinLoc`/`MaxLoc` & MXU `dot_general` (Step 9b) | `Kokkos_CoreUnitTest_TPU_ParallelReduce` (+`minmax_minloc_maxloc_reducers` with tie-breaking & sub-range) + `Kokkos_CoreUnitTest_TPU_MathAndTypes` (+`matmul_and_matvec_f32_bf16_mxu_and_layouts` including `BF16 x BF16 -> F32` MXU GEMM & 0-D2H `matmul -> reduce`) + full 11-suite run & repeat teardown | 11/11 suites (64 active GTests Passed, 4 debug-only skips); 0 D2H on resident `matmul -> reduce`, 0 leaks, clean `/dev/vfio/0` teardown | `.agents/logs/18_tpu_reducers_and_matmul_test.log` |
| 19. Bounded LRU Cache & Kokkos Tools (Step 10a) | `Kokkos_CoreUnitTest_TPU_ToolsAndCache` (3 tests: LRU executable eviction/hit/clear with safe async drain, balanced Kokkos Tools callbacks across alloc/dealloc/deep_copy/fence/parallel_for/reduce/scan/matmul/compile, device/config queries) + full 12-suite run & repeat teardown | 12/12 suites (67 active GTests Passed, 4 debug-only skips); LRU eviction/hit/clear & all Kokkos Tools callbacks verified, 0 leaks, clean `/dev/vfio/0` teardown | `.agents/logs/19_tpu_tools_and_cache_test.log` |
| 20. Regression Sweep & Audits (Step 10b) | SPDX header audit + `pjrt_c_api.h` private isolation audit + `-DKokkos_ENABLE_TPU=OFF -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_TESTS=ON` build & CTest (`Kokkos_CoreUnitTest_Serial1`, `Kokkos_CoreUnitTest_Serial2`, `Kokkos_CoreUnitTest_Default`) | 0 missing SPDX headers; `pjrt_c_api.h` strictly private to `core/src/TPU/*.cpp`; 3/3 Serial core suites Passed (13.08s wall) | `.agents/logs/20_tpu_regression_and_audit.log` |

### Planned Next Steps (Roadmap)
1. **Completed (`10938fd8a`):** On-device typed `PJRT_Buffer*` residency eliminating host round-trips across chained, repeated, and in-place StableHLO executions.
2. **Completed (`90a5898e0`):** Async `PJRT_Event*` tracking and deferred buffer reclamation drained by `TPU::fence()`, `TPU::impl_static_fence()`, host-sync transfers, and teardown (`CoreUnitTest_TPU_Fence`).
3. **Completed (`bbee25806`):** Multi-instance execution spaces (`TPURuntime` vs per-instance `TPUInternal`, `Kokkos::Experimental::partition_space`, independent `fence()` queues, `CoreUnitTest_TPU_PartitionSpace`).
4. **Completed (`f0096a5e2`, `9c5742c7f`):** Pure-C++20 StableHLO tracing engine (`Kokkos_TPU_Trace.hpp`), `ParallelFor<RangePolicy, TPU>`, and `ParallelReduce<RangePolicy, TPU>` (`Sum`/`Prod`/`Max`/`Min`, `WorkTag`, sub-ranges, async device-View reductions).
5. **Completed (`1b397c4dd`, `b7c1adf06`):** Enabled whitelisted upstream `CoreUnitTest_TPU_Core`, added `Kokkos_TPU_MDRangePolicy.hpp`, fixed `TPUSpace` `BadAlloc` error handling, and implemented native TPU `ViewFill` for `Kokkos::deep_copy(view, scalar)`.
6. **Completed (`81510238a`):** Implemented `Kokkos_TPU_Team.hpp` (`TPUTeamMember` + `TeamPolicyInternal<TPU>`) and expanded `CoreUnitTest_TPU_Core` to 13 upstream suites (`CommonPolicyConstructors`, `Concepts`, `FunctorAnalysis`, `MDSpanConversion`, `SharedAlloc`, `ViewHooks`).
7. **Completed (`05800be58`):** Implemented native `ParallelScan` and `ParallelScanWithTotal` (`Kokkos_TPU_ParallelScan_Range.hpp`, Hillis-Steele StableHLO prefix scan, 2-arg generic lambda + 3-arg host/async-device-View totals, `CoreUnitTest_TPU_ParallelScan`).
8. **Completed (`b13d7ac0e`, `cb60a4c39`):** Implemented native `ViewCopy` (zero-D2H StableHLO `transpose`/`convert` + strided fallback), fixed ND `PJRT_Buffer_ToHostBuffer` C-order `host_layout`, and generalized `Kokkos_TPU_Trace.hpp` + `Kokkos_TPU_MDRangePolicy.hpp` for rank 2..4 `MDRangePolicy` `ParallelFor` and `ParallelReduce` (`CoreUnitTest_TPU_MDRange`).
9. **Completed (`51c7e1da1`, `1f760a12d`):** Added `BF16` (`tpu_bfloat16_t`), `U32`, `U64`, `PRED` dtypes, branchless `compare`/`select`, math ops (`sin`/`cos`/`tanh`/`rsqrt`/`floor`/`ceil`/`pow`/`clamp`), intra-kernel read-after-write SSA forwarding, `MinMax`/`MinLoc`/`MaxLoc` reducers, and MXU `tpu_matmul`/`tpu_matvec` (`stablehlo.dot_general`).
10. **Completed (`132c3fec7` + Step 10b):** Implemented bounded LRU executable cache eviction with safe async drain (`executable_cache_capacity`, `set_executable_cache_capacity`, `executable_eviction_count`, `clear_executable_cache`), added Kokkos Tools `pushRegion`/`popRegion` profiling hooks around `PJRT_Client_Compile` and `tpu_matmul`/`tpu_matvec`, added `CoreUnitTest_TPU_ToolsAndCache` (12/12 TPU suites, 67 active GTests passed), audited SPDX headers and `pjrt_c_api.h` private isolation, and passed full `-DKokkos_ENABLE_TPU=OFF` Serial-only regression (`Serial1`, `Serial2`, `Default` 3/3 passed).

### Key Commits on `tpu-dev`
- `1c173a2e8`: Vendor OpenXLA `pjrt_c_api.h` (ABI `0.116`) and verify C++20 `dlopen`
- `9fe5b106f`: Wire `Kokkos_ENABLE_TPU` and scaffold `Experimental::TPU` backend
- `34520bbab`: Add `CoreUnitTest_TPU_Init` and verify TPU `v5e-1` PJRT lifecycle
- `4240d4b61`: Implement PJRT HBM `TPUSpace`, `DeepCopy`, `ZeroMemset`, and memory tests
- `9634452d9`: Implement PJRT StableHLO execution and verify AXPY/reduce on TPU `v5e-1`
- `0d91d8bd7`..`4c09e298a`: Sync all 5 `.agents/skills/*/SKILL.md` guides with implemented code
- `10938fd8a`: Keep typed `PJRT_Buffer*` resident on TPU HBM across StableHLO executions
- `90a5898e0`: Add async `PJRT_Event*` tracking, real `TPU::fence()`, and `CoreUnitTest_TPU_Fence`
- `bbee25806`: Support multi-instance TPU execution spaces and `partition_space`
- `f0096a5e2`: Implement StableHLO tracing engine and `ParallelFor<RangePolicy, TPU>`
- `9c5742c7f`: Implement `ParallelReduce<RangePolicy, TPU>` and reducers
- `1b397c4dd`: Enable whitelisted upstream `CoreUnitTest_TPU_Core` and fix `TPUSpace` `BadAlloc`
- `b7c1adf06`: Implement native TPU `ViewFill` for scalar `Kokkos::deep_copy(view, scalar)` and verify on TPU `v5e-1`
- `81510238a`: Add `TeamPolicyInternal<TPU>` contract and expand `CoreUnitTest_TPU_Core` to 13 upstream suites
- `05800be58`: Implement native `ParallelScan` via StableHLO Hillis-Steele prefix scan (`CoreUnitTest_TPU_ParallelScan`)
- `b13d7ac0e`: Implement native `ViewCopy` (transpose/convert), strided `ViewFill`, and C-order PJRT D2H layout
- `cb60a4c39`: Implement ND `MDRangePolicy` StableHLO tracing for `ParallelFor` and `ParallelReduce` (`CoreUnitTest_TPU_MDRange`)
- `51c7e1da1`: Add `BF16`/`U32`/`U64`/`PRED` dtypes, `compare`/`select`, math ops, and read-after-write SSA forwarding (`CoreUnitTest_TPU_MathAndTypes`)
- `1f760a12d`: Add `MinMax`/`MinLoc`/`MaxLoc` reducers and MXU `tpu_matmul`/`tpu_matvec` (`stablehlo.dot_general`)
- `132c3fec7`: Add bounded LRU executable cache, Kokkos Tools profiling hooks, and `CoreUnitTest_TPU_ToolsAndCache`

---

## 3. Environment Variables

### Pre-set on Colab TPU `v5e-1`
```bash
PJRT_DEVICE=TPU
XRT_TPU_CONFIG=localservice;0;localhost:51011
```

### Required for Persistent Build Cache (Set in Every New Shell or `~/.config/ccache/ccache.conf`)
```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
mkdir -p ~/.config/ccache
printf "cache_dir = %s\nmax_size = 5.0G\n" "$CCACHE_DIR" > ~/.config/ccache/ccache.conf
```

### Optional Runtime / Debug Overrides
```bash
# Override auto-discovered libtpu.so path (checked in order: TPU_LIBRARY_PATH -> LIBTPU_PATH -> python dist/site-packages):
export LIBTPU_PATH="$(python3 -c 'import libtpu; print(libtpu.get_library_path())')"
# export TPU_LIBRARY_PATH="$LIBTPU_PATH"

# Optional XLA/PJRT compiler dump & verbose logging when debugging StableHLO:
# export XLA_FLAGS="--xla_dump_to=/tmp/xla_dump --xla_dump_hlo_as_text"
# export TF_CPP_MIN_LOG_LEVEL=0
```

---

## 4. Build and Test Commands

### Configure (Out-of-Source on Local SSD, C++20, Ninja + Drive `ccache`)
```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
cmake -S /content/kokkos -B /content/kokkos/build -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_TPU=ON \
  -DKokkos_ENABLE_TESTS=ON
```

> Note: After adding, renaming, or removing `.cpp`/`.hpp` files under `core/src/TPU/`, re-run `cmake /content/kokkos/build` because `core/src/CMakeLists.txt` uses `append_glob`.

### Build `kokkoscore` and TPU Unit Tests
```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
cmake --build /content/kokkos/build --target \
  kokkoscore \
  Kokkos_CoreUnitTest_TPU_Init \
  Kokkos_CoreUnitTest_TPU_Memory \
  Kokkos_CoreUnitTest_TPU_StableHLO \
  Kokkos_CoreUnitTest_TPU_Fence \
  Kokkos_CoreUnitTest_TPU_PartitionSpace \
  Kokkos_CoreUnitTest_TPU_ParallelFor \
  Kokkos_CoreUnitTest_TPU_ParallelReduce \
  Kokkos_CoreUnitTest_TPU_ParallelScan \
  Kokkos_CoreUnitTest_TPU_MDRange \
  Kokkos_CoreUnitTest_TPU_MathAndTypes \
  Kokkos_CoreUnitTest_TPU_ToolsAndCache \
  Kokkos_CoreUnitTest_TPU_Core \
  -j"$(nproc)"
```

### Run TPU Unit Tests (Serially with `-j1` for Exclusive `/dev/vfio/0` Access)
```bash
fuser /dev/vfio/0 && echo "WARNING: TPU busy" || echo "TPU free"
ctest --test-dir /content/kokkos/build -R "CoreUnitTest_TPU_" -j1 --output-on-failure -V
```

### Serial-Only Regression Check (`-DKokkos_ENABLE_TPU=OFF`)
```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
cmake -S /content/kokkos -B /content/kokkos/build-serial -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_TPU=OFF \
  -DKokkos_ENABLE_TESTS=ON
cmake --build /content/kokkos/build-serial --target \
  kokkoscore \
  Kokkos_CoreUnitTest_Serial1 \
  Kokkos_CoreUnitTest_Serial2 \
  Kokkos_CoreUnitTest_Default \
  -j"$(nproc)"
ctest --test-dir /content/kokkos/build-serial \
  -R "^Kokkos_CoreUnitTest_(Serial1|Serial2|Default)$" \
  -j"$(nproc)" --output-on-failure
rm -rf /content/kokkos/build-serial
```
