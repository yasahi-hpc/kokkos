---
name: tpu-pjrt-discovery
description: >-
  Discovers and verifies the Google Colab TPU runtime (v5e-1), libtpu.so shared
  library path, exported OpenXLA PJRT C API symbol (GetPjrtApi) and ABI version,
  VFIO device availability (/dev/vfio/0), and acquisition of pjrt_c_api.h headers
  for C++20 compilation. Use when starting a fresh Colab TPU VM session,
  checking TPU hardware/driver readiness, locating libtpu.so or pjrt_c_api.h,
  or troubleshooting dlopen/dlsym, PJRT ABI, or VFIO lock errors.
---

# TPU Runtime & OpenXLA PJRT Discovery

Use this procedure to verify the Colab TPU runtime and prepare `libtpu.so` + `pjrt_c_api.h` for C++20 Kokkos TPU development in `/content/kokkos`.

## Verified Colab Environment Facts
- Accelerator: `TPU_ACCELERATOR_TYPE=v5e-1` exposed via VFIO (`/dev/vfio/0`, `/dev/vfio/vfio`; there is no `/dev/accel*` on v5e).
- Runtime library: Python `libtpu` package (`0.0.50`) bundles `libtpu.so` at `/usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so`, exporting `GetPjrtApi@@VERS_1.0` (PJRT C API `0.116`, `struct_size=1144`).
- Headers: `pjrt_c_api.h` is **not** preinstalled on the Colab VM; it is vendored and pinned in-repo at `tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` (OpenXLA SHA `0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce`, `PJRT_API_MAJOR=0`, `PJRT_API_MINOR=116`, `PJRT_Api_STRUCT_SIZE=1144`), with `tpls/pjrt-hash.txt`, `tpls/pjrt/LICENSE`, and a `REUSE.toml` entry.
- Env vars: In non-notebook bash shells on Colab, `PJRT_DEVICE=TPU` and `XRT_TPU_CONFIG=localservice;0;localhost:51011` are pre-set (`TPU_SKIP_MDS_QUERY`, `TPU_WORKER_ID`, and `TPU_WORKER_HOSTNAMES` are not pre-set in raw shells and are not required for `PJRT_Client_Create` on single-host `v5e-1`).
- Runtime discovery in C++: `core/src/TPU/Kokkos_TPU_Instance.cpp` resolves `libtpu.so` automatically in order: `TPU_LIBRARY_PATH` -> `LIBTPU_PATH` -> `/usr/local/lib/python*/{dist,site}-packages/libtpu/libtpu.so` -> `libtpu.so`.

## Workflow

### 1. Discover `libtpu.so` and Verify Hardware / Env
Run a single non-locking check first (do **not** keep a Python JAX process open while running C++ PJRT tests, as only one process may hold `/dev/vfio/0`):

```bash
export LIBTPU_PATH="$(python3 -c 'import libtpu; print(libtpu.get_library_path())')"
echo "LIBTPU_PATH=$LIBTPU_PATH"
ls -la "$LIBTPU_PATH" /dev/vfio
env | grep -E '^(PJRT_DEVICE|TPU_|XRT_TPU_CONFIG)=' | sort
```

### 2. Verify Exported `GetPjrtApi` Symbol and ABI Version
Inspect the exported symbol and probe the `PJRT_Api` header struct without creating a TPU client:

```bash
nm -D "$LIBTPU_PATH" | grep -E 'GetPjrtApi'

python3 - <<'PY'
import ctypes, libtpu

lib = ctypes.CDLL(libtpu.get_library_path())
fn = lib.GetPjrtApi
fn.restype = ctypes.c_void_p
api_ptr = fn()
assert api_ptr, "GetPjrtApi() returned NULL"

class PjrtApiHeader(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("extension_start", ctypes.c_void_p),
        ("ver_struct_size", ctypes.c_size_t),
        ("ver_ext", ctypes.c_void_p),
        ("major_version", ctypes.c_int),
        ("minor_version", ctypes.c_int),
    ]

hdr = PjrtApiHeader.from_address(api_ptr)
print(f"GetPjrtApi={hex(api_ptr)} struct_size={hdr.struct_size} version={hdr.major_version}.{hdr.minor_version}")
PY
```

### 3. Verify or Re-fetch Pinned `pjrt_c_api.h`
Check the vendored header in `/content/kokkos/tpls/pjrt` first (`tpls/pjrt/xla/pjrt/c/pjrt_c_api.h` and `tpls/pjrt-hash.txt`). If missing or updating to a new runtime ABI, fetch from an explicit pinned OpenXLA commit SHA whose `PJRT_API_MINOR <= runtime minor_version` (note: OpenXLA `main` is already ahead of `0.116`, so never fetch `main` blindly):

```bash
SHA="$(cat /content/kokkos/tpls/pjrt-hash.txt 2>/dev/null || echo 0bfeeb476952fc0ae13dd38e27a9053cb1baa3ce)"
PJRT_INC_DIR="/content/kokkos/tpls/pjrt"
mkdir -p "$PJRT_INC_DIR/xla/pjrt/c"
curl -fsSL \
  "https://raw.githubusercontent.com/openxla/xla/${SHA}/xla/pjrt/c/pjrt_c_api.h" \
  -o "$PJRT_INC_DIR/xla/pjrt/c/pjrt_c_api.h"
grep -E '#define PJRT_API_(MAJOR|MINOR)' "$PJRT_INC_DIR/xla/pjrt/c/pjrt_c_api.h"
```

> Keep the pinned OpenXLA commit SHA synced across `tpls/pjrt-hash.txt`, `tpls/pjrt/LICENSE`, `REUSE.toml`, and `.agents/memory/ARCHITECTURE_LOG.md` so builds remain reproducible across Colab VM resets.

### 4. End-to-End C++20 `dlopen` Smoke Verification
Compile and run a minimal C++20 probe in `/tmp` (never inside `/content/drive`) to confirm `pjrt_c_api.h`, `dlopen`, and `GetPjrtApi()` work cleanly:

```bash
cat <<'CPP' > /tmp/pjrt_probe.cpp
#include <cstdlib>
#include <dlfcn.h>
#include <iostream>
#include "xla/pjrt/c/pjrt_c_api.h"

int main() {
  const char* path = std::getenv("LIBTPU_PATH");
  if (!path) { std::cerr << "LIBTPU_PATH unset\n"; return 1; }
  void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!handle) { std::cerr << "dlopen failed: " << dlerror() << "\n"; return 2; }
  auto get_api = reinterpret_cast<const PJRT_Api* (*)()>(dlsym(handle, "GetPjrtApi"));
  if (!get_api) { std::cerr << "dlsym(GetPjrtApi) failed: " << dlerror() << "\n"; return 3; }
  const PJRT_Api* api = get_api();
  if (!api) { std::cerr << "GetPjrtApi() returned null\n"; return 4; }
  std::cout << "PJRT C API loaded: runtime=" << api->pjrt_api_version.major_version
            << "." << api->pjrt_api_version.minor_version
            << " (header=" << PJRT_API_MAJOR << "." << PJRT_API_MINOR << ")"
            << " runtime_struct_size=" << api->struct_size
            << " header_struct_size=" << PJRT_Api_STRUCT_SIZE << "\n";
  dlclose(handle);
  return 0;
}
CPP
g++ -std=c++20 -Wall -Wextra -Werror -I/content/kokkos/tpls/pjrt /tmp/pjrt_probe.cpp -ldl -o /tmp/pjrt_probe
LIBTPU_PATH="$(python3 -c 'import libtpu; print(libtpu.get_library_path())')" /tmp/pjrt_probe
```

Expected output: `PJRT C API loaded: runtime=0.116 (header=0.116) runtime_struct_size=1144 header_struct_size=1144` with exit code `0`.

## Failure Recovery
- **`/dev/vfio/0` missing**: The Colab runtime is not attached to a TPU VM (check `echo "$COLAB_IMAGE_TYPE"`). Switch the Colab runtime to TPU v5e-1 and re-run `/content/drive/MyDrive/kokkos-dev/colab_bootstrap.sh`.
- **TPU busy / `UNAVAILABLE` / VFIO device already open**: Single-host TPU v5e-1 allows only one process to open `/dev/vfio/0`. Find and stop the competing process (commonly a Colab Jupyter kernel that imported `jax` or `torch` TPU):
  ```bash
  fuser -v /dev/vfio/0 || lsof /dev/vfio/0
  ```
  Terminate the stale Python process (or restart the notebook kernel) before running C++ PJRT binaries.
- **`dlopen` fails with missing symbol or path**: Re-query `python3 -c 'import libtpu; print(libtpu.get_library_path())'` (Python minor version or site-packages path can change across Colab image updates). Never hardcode `/usr/local/lib/python3.13/...` in C++ source; read `TPU_LIBRARY_PATH` / `LIBTPU_PATH` with a fallback discovery path.
- **Header `PJRT_API_MINOR` > runtime `minor_version`**: Check out an older `openxla/xla` revision of `pjrt_c_api.h` matching `minor_version <= 116`, and guard any newer optional PJRT function pointer access with `offsetof(PJRT_Api, <field>) + sizeof(api-><field>) <= api->struct_size`.
- **Slow TPU init warning about Transparent Hugepages**: Enable THP if root permits:
  ```bash
  echo always > /sys/kernel/mm/transparent_hugepage/enabled
  ```
