# Kokkos TPU Architecture & Session Log

## Decisions
- Target branch: `tpu-dev`
- Runtime interface: OpenXLA PJRT C API via dynamic loading (`dlopen`/`dlsym`) of `libtpu.so` (`GetPjrtApi@@VERS_1.0`, verified PJRT C API `0.116`, `struct_size=1144`)
- Vendored header: `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` pinned to OpenXLA commit `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce` (`PJRT_API_MAJOR=0`, `PJRT_API_MINOR=116`, `PJRT_Api_STRUCT_SIZE=1144`)
- Verified Colab runtime: TPU `v5e-1` via `/dev/vfio/0`, `libtpu 0.0.50` (`/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`), `jax 0.11.2`, `g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`, `ccache 4.9.1`
- Note: `CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache` persisted in `~/.config/ccache/ccache.conf` for this session
- Note: In non-notebook shells, `TPU_SKIP_MDS_QUERY`, `TPU_WORKER_ID`, `TPU_WORKER_HOSTNAMES` may not be pre-set (only `PJRT_DEVICE=TPU` and `XRT_TPU_CONFIG=localservice;0;localhost:51011` were present); verify whether `PJRT_Client_Create` needs them.

- Reconciled plan vs source code (Task 2): `cmake/kokkos_arch.cmake` (`foreach(_BACKEND ...)`) and `core/src/Kokkos_Macros.hpp` (`KOKKOS_ENABLE_ATOMICS_BYPASS` guard) also required `TPU` entries; updated `.agents/skills/kokkos-tpu-backend-scaffold/SKILL.md` accordingly and kept `tpls/pjrt` as a `SYSTEM PRIVATE` include dir on `kokkoscore`.
- Reconciled plan vs source code (Task 3): `Kokkos_ENABLE_CORE_UNIT_TESTS` is not a valid CMake variable in Kokkos (`Kokkos_ENABLE_TESTS=ON` enables `core/unit_test`); removed it from `.agents/skills/kokkos-tpu-build/SKILL.md`. Confirmed `PJRT_Client_Create` succeeds on Colab TPU v5e-1 without explicitly setting `TPU_SKIP_MDS_QUERY`, `TPU_WORKER_ID`, or `LIBTPU_PATH`.

## Completed
- [x] Verified `libtpu.so` discovery (`libtpu.get_library_path()`) and `GetPjrtApi` ABI (`0.116`) on Colab TPU `v5e-1`
- [x] Created modular Antigravity skills under `.agents/skills/` (`tpu-pjrt-discovery`, `kokkos-tpu-build`, `kokkos-tpu-backend-scaffold`, `tpu-pjrt-stablehlo-debug`, `kokkos-tpu-session-sync`)
- [x] Vendored and pinned `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` (`0.116`, SHA `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce`) + `tpls/pjrt/LICENSE` + `tpls/pjrt-hash.txt` and passed C++20 `-Wall -Wextra -Werror` `dlopen` smoke test (`.agents/logs/01_pjrt_discovery_smoke.log`)
- [x] Wired `-DKokkos_ENABLE_TPU=ON` into CMake (`kokkos_enable_devices.cmake`, `KokkosCore_config.h.in`, `kokkos_configure_trilinos.cmake`, `kokkos_arch.cmake`, `core/src/CMakeLists.txt`, subpackage guards) and Kokkos core headers (`Kokkos_Macros.hpp`, `Kokkos_Core_fwd.hpp`, `Kokkos_Profiling_Interface.hpp`, `Kokkos_Core.cpp`, `Kokkos_Fwd_TPU.hpp`, `Kokkos_Declare_TPU.hpp`) and scaffolded `core/src/TPU/` (`TPU`, `TPUSpace`, `TPUInternal`, `Kokkos_TPU_Error.hpp`); verified both `TPU=ON` and `TPU=OFF` builds (`.agents/logs/02_tpu_scaffold_build.log`)
- [x] Added `TestTPU_Category.hpp` and `Kokkos_CoreUnitTest_TPU_Init` (`core/unit_test/tpu/TestTPU_Init.cpp`) and verified two consecutive runs on TPU `v5e-1` (`TPU v5 lite`, `TPU_0(process=0,(0,0,0,0))`) with clean `/dev/vfio/0` teardown (`.agents/logs/03_tpu_init_test.log`)

## Next Steps
- [ ] Implement `TPUSpace` allocation/deallocation, `DeepCopy`, and `ZeroMemset` backed by PJRT buffers
- [ ] Implement PJRT StableHLO execution support (`ParallelFor` / `ParallelReduce`) and verify against `Kokkos::Serial`
