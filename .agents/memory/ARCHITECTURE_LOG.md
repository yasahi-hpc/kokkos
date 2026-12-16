# Kokkos TPU Architecture & Session Log

## Decisions
- Target branch: `tpu-dev`
- Runtime interface: OpenXLA PJRT C API via dynamic loading (`dlopen`/`dlsym`) of `libtpu.so` (`GetPjrtApi@@VERS_1.0`, verified PJRT C API `0.116`, `struct_size=1144`)
- Vendored header: `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` pinned to OpenXLA commit `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce` (`PJRT_API_MAJOR=0`, `PJRT_API_MINOR=116`, `PJRT_Api_STRUCT_SIZE=1144`)
- Verified Colab runtime: TPU `v5e-1` via `/dev/vfio/0`, `libtpu 0.0.50` (`/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`), `jax 0.11.2`, `g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`, `ccache 4.9.1`
- Note: `CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache` persisted in `~/.config/ccache/ccache.conf` for this session
- Note: In non-notebook shells, `TPU_SKIP_MDS_QUERY`, `TPU_WORKER_ID`, `TPU_WORKER_HOSTNAMES` may not be pre-set (only `PJRT_DEVICE=TPU` and `XRT_TPU_CONFIG=localservice;0;localhost:51011` were present); verify whether `PJRT_Client_Create` needs them.

## Completed
- [x] Verified `libtpu.so` discovery (`libtpu.get_library_path()`) and `GetPjrtApi` ABI (`0.116`) on Colab TPU `v5e-1`
- [x] Created modular Antigravity skills under `.agents/skills/` (`tpu-pjrt-discovery`, `kokkos-tpu-build`, `kokkos-tpu-backend-scaffold`, `tpu-pjrt-stablehlo-debug`, `kokkos-tpu-session-sync`)
- [x] Vendored and pinned `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` (`0.116`, SHA `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce`) + `tpls/pjrt/LICENSE` + `tpls/pjrt-hash.txt` and passed C++20 `-Wall -Wextra -Werror` `dlopen` smoke test (`.agents/logs/01_pjrt_discovery_smoke.log`)

## Next Steps
- [ ] Wire `-DKokkos_ENABLE_TPU=ON` into CMake/core headers and scaffold `core/src/TPU/` ExecutionSpace (`Kokkos::Experimental::TPU`) and MemorySpace (`Kokkos::Experimental::TPUSpace`)
- [ ] Add focused TPU lifecycle unit test (`TestTPU_Init`) and verify double-run teardown on TPU `v5e-1`
- [ ] Implement `TPUSpace` allocation/deallocation, `DeepCopy`, and `ZeroMemset` backed by PJRT buffers
- [ ] Implement PJRT StableHLO execution support (`ParallelFor` / `ParallelReduce`) and verify against `Kokkos::Serial`
