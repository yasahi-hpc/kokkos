# Kokkos TPU Architecture & Session Log

## Decisions
- Target branch: `tpu-dev`
- Runtime interface: OpenXLA PJRT C API via dynamic loading (`dlopen`/`dlsym`) of `libtpu.so` (`GetPjrtApi@@VERS_1.0`, verified PJRT C API `0.116`, `struct_size=1144`)
- Verified Colab runtime: TPU `v5e-1` via `/dev/vfio/0`, `libtpu 0.0.50` (`/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`), `jax 0.11.2`, `g++ 13.3.0`, `cmake 3.28.3`, `ninja 1.11.1`, `ccache 4.9.1`
- Note: `pjrt_c_api.h` is not preinstalled on Colab and must be fetched/pinned (with `PJRT_API_MINOR <= 116`)
- Note: `CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache` must be exported or configured in `~/.config/ccache/ccache.conf` in new shells

## Completed
- [x] Verified `libtpu.so` discovery (`libtpu.get_library_path()`) and `GetPjrtApi` ABI (`0.116`) on Colab TPU `v5e-1`
- [x] Created modular Antigravity skills under `.agents/skills/` (`tpu-pjrt-discovery`, `kokkos-tpu-build`, `kokkos-tpu-backend-scaffold`, `tpu-pjrt-stablehlo-debug`, `kokkos-tpu-session-sync`)

## Next Steps
- [ ] Fetch and pin `pjrt_c_api.h` (matching `PJRT_API_MINOR <= 116`) and verify C++20 `dlopen` smoke test
- [ ] Scaffold `core/src/TPU/` ExecutionSpace (`Kokkos::Experimental::TPU`) and MemorySpace (`Kokkos::Experimental::TPUSpace`) behind `-DKokkos_ENABLE_TPU=ON`
