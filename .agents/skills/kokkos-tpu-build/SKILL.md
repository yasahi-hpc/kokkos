---
name: kokkos-tpu-build
description: >-
  Configures, builds, and tests Kokkos in C++20 out-of-source inside
  /content/kokkos/build using CMake, Ninja, and ccache backed by Google Drive
  (/content/drive/MyDrive/kokkos-dev/ccache). Use when running CMake configure,
  compiling kokkoscore or unit tests with -DKokkos_ENABLE_TPU=ON or
  -DKokkos_ENABLE_SERIAL=ON, checking ccache hit rates, running ctest, or
  fixing CMake/Ninja/ccache build errors.
---

# Kokkos Out-of-Source C++20 Build (Ninja + Drive ccache)

Use this workflow for all CMake configure, incremental compile, and CTest runs on the Colab TPU VM.

## Ground Rules (from `AGENTS.md`)
- Source tree: `/content/kokkos` (branch `tpu-dev`).
- Build tree: `/content/kokkos/build` on local VM SSD. **Never** build inside `/content/drive`.
- Compiler standard: C++20 (`-DCMAKE_CXX_STANDARD=20`), toolchain: `g++` 13.3.0, `cmake` 3.28.3, `ninja` 1.11.1, `ccache` 4.9.1 (24 vCPUs, 47 GiB RAM).
- Persistent cache: `/content/drive/MyDrive/kokkos-dev/ccache`.

## Critical Gotcha: `CCACHE_DIR` Is Not Persisted Across Shells
`colab_bootstrap.sh` only exports `CCACHE_DIR` in its own subshell. Fresh shells default to `/root/.cache/ccache` (local ephemeral SSD), losing cross-session cache hits. Always export `CCACHE_DIR` (or persist it in `~/.config/ccache/ccache.conf`) before running CMake or Ninja:

```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
mkdir -p ~/.config/ccache
printf "cache_dir = %s\nmax_size = 5.0G\n" "$CCACHE_DIR" > ~/.config/ccache/ccache.conf
ccache -p | grep -E 'cache_dir|max_size'
```

## Workflow

### 1. Configure Out-of-Source with Ninja and ccache
Iterative TPU backend configure (includes `core/unit_test` TPU targets; `algorithms/`, `containers/`, and `simd/` tests are guarded off while TPU is experimental):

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

Baseline Serial-only regression configure (`-DKokkos_ENABLE_TPU=OFF` in a temporary directory):

```bash
export CCACHE_DIR="/content/drive/MyDrive/kokkos-dev/ccache"
cmake -S /content/kokkos -B /content/kokkos/build-serial -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_STANDARD=20 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ENABLE_TPU=OFF \
  -DKokkos_ENABLE_TESTS=OFF
```

### 2. Build Targeted Artifacts Incrementally
Prefer building only the target under test (`kokkoscore` or specific TPU test binaries) to keep edit-compile loops fast:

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

To list available test targets before building one:

```bash
cmake --build /content/kokkos/build --target help | grep -iE 'tpu|coreunittest|kokkos'
```

### 3. Run CTest Selectively
Check that `/dev/vfio/0` is free and always run TPU tests serially (`-j1`) so two test processes do not contend for `/dev/vfio/0`:

```bash
fuser /dev/vfio/0 && echo "WARNING: TPU busy" || echo "TPU free"
ctest --test-dir /content/kokkos/build -R "CoreUnitTest_TPU_" -j1 --output-on-failure -V
```

## Verification Commands
Confirm generated backend headers, `kokkoscore` archive, and Drive `ccache` usage:

```bash
grep -E 'KOKKOS_ENABLE_(CXX20|SERIAL|TPU|LIBDL)' /content/kokkos/build/KokkosCore_config.h
cat /content/kokkos/build/KokkosCore_Config_FwdBackend.hpp
cat /content/kokkos/build/KokkosCore_Config_DeclareBackend.hpp
ls -lh /content/kokkos/build/core/src/libkokkoscore.a
CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache ccache -s
```

## Failure Recovery
- **New `.cpp` or `.hpp` files under `core/src/TPU/` are not compiled**: `core/src/CMakeLists.txt` uses `append_glob` (`file(GLOB)`), which does **not** automatically trigger Ninja to reconfigure when files are added or removed. Re-run `cmake /content/kokkos/build` (or `cmake -S /content/kokkos -B /content/kokkos/build`) after creating/renaming/deleting files.
- **In-source build error (`FATAL: In-source builds are not allowed`)**: Delete any stray `/content/kokkos/CMakeCache.txt` and `/content/kokkos/CMakeFiles/` immediately and re-run with `-S /content/kokkos -B /content/kokkos/build`.
- **Stale cache after toggling backends or C++ standard**: Wipe only the local build directory (preserving Drive `ccache`):
  ```bash
  rm -rf /content/kokkos/build
  ```
  Then re-run CMake configure; `ccache` on Drive will warm-hit unchanged translation units.
- **`ccache -s` shows `/root/.cache/ccache` or 0% hits across sessions**: Check `ccache -p | grep cache_dir` and ensure `CCACHE_DIR=/content/drive/MyDrive/kokkos-dev/ccache` is set and `/content/drive` is mounted.
- **`Kokkos_ENABLE_TESTS=ON` fails in `algorithms/`, `containers/`, or `simd/`**: Early-stage experimental backends disable those subpackage tests (mirroring `KOKKOS_ENABLE_OPENACC` / `KOKKOS_ENABLE_NEXTSILICON` in `algorithms/CMakeLists.txt`, `containers/CMakeLists.txt`, and `simd/CMakeLists.txt`) or configure with `-DKokkos_ENABLE_TESTS=OFF` and build standalone/core TPU targets first.
- **Parallel link OOM or slow Drive I/O**: Limit Ninja jobs (`-j8`) if linking many unit tests simultaneously, and never place `build/` under `/content/drive`.
