---
name: tpu-pjrt-stablehlo-debug
description: >-
  Compiles, executes, and debugs OpenXLA PJRT C API calls and StableHLO MLIR
  modules on the Colab TPU v5e-1 runtime, including generating reference
  StableHLO via JAX, transferring host/TPU buffers, dumping XLA HLO/LLO IR,
  and diagnosing PJRT runtime or VFIO errors. Use when implementing or
  debugging PJRT client/buffer/executable calls, writing StableHLO programs
  for Kokkos TPU operations, or troubleshooting TPU execution failures.
---

# PJRT C API & StableHLO Execution and Debugging

Use this workflow when implementing, testing, or debugging OpenXLA PJRT C API calls and StableHLO modules on the Colab TPU v5e-1.

## Mandatory PJRT C API Invariants
Every call into `const PJRT_Api* api` MUST obey these rules to avoid UB or silent `INVALID_ARGUMENT` failures:
1. **Call `PJRT_Plugin_Initialize` once per process** before calling `PJRT_Client_Create` or any other PJRT function (done via `std::call_once` in `core/src/TPU/Kokkos_TPU_Instance.cpp`).
2. **Zero-initialize and set `struct_size` on every Args struct**:
   ```cpp
   PJRT_Client_Create_Args args{};
   args.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE;
   ```
3. **Always inspect and destroy `PJRT_Error*`** (use `KOKKOS_IMPL_TPU_PJRT_SAFE_CALL` from `core/src/TPU/Kokkos_TPU_Error.hpp`):
   ```cpp
   if (PJRT_Error* err = api->PJRT_Client_Create(&args); err != nullptr) {
     PJRT_Error_Message_Args msg_args{};
     msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
     msg_args.error = err;
     api->PJRT_Error_Message(&msg_args);
     std::string msg(msg_args.message, msg_args.message_size);

     PJRT_Error_Destroy_Args del_args{};
     del_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
     del_args.error = err;
     api->PJRT_Error_Destroy(&del_args);
     throw std::runtime_error(msg);
   }
   ```
4. **Always await and destroy every `PJRT_Event*`** returned by `PJRT_Client_BufferFromHostBuffer`, `PJRT_Buffer_ToHostBuffer`, or `PJRT_LoadedExecutable_Execute` (use `KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT`) before reading output host buffers or freeing input host buffers (unless `host_buffer_semantics == PJRT_HostBufferSemantics_kImmutableOnlyDuringCall`).
5. **Destroy PJRT objects in reverse ownership order** during `Kokkos::Experimental::TPU::impl_finalize()`: `PJRT_Buffer` (`PJRT_Buffer_Delete` + `PJRT_Buffer_Destroy`) and `PJRT_LoadedExecutable` (`PJRT_LoadedExecutable_Destroy`) -> `PJRT_Client` (`PJRT_Client_Destroy`). Keep the `dlopen` handle to `libtpu.so` open for process lifetime (do not `dlclose` in `impl_finalize()`).
6. **Do not use `PJRT_Buffer_CopyToDevice` for same-device copies**: `PJRT_Buffer_CopyToDevice` returns an error when `dst_device` equals the buffer's current device.

## Workflow

### 1. Generate Reference StableHLO IR Using Colab's JAX Oracle
Colab ships `jax 0.11.2` + `jaxlib 0.11.2`, which emits valid StableHLO accepted by `libtpu.so` (`0.0.50`). Run JAX in a **short-lived** subshell (so it exits and releases `/dev/vfio/0` before any C++ binary runs):

```bash
python3 - <<'PY'
import jax, jax.numpy as jnp
from jax.export import export

def axpy(a, x, y):
    return a * x + y

exp = export(jax.jit(axpy))(
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((1024,), jnp.float32),
    jax.ShapeDtypeStruct((1024,), jnp.float32),
)
print(exp.mlir_module())
PY
```

When passing StableHLO text to `PJRT_Client_Compile`, set:
- `program.format = "mlir"` and `program.format_size = 4`
- `program.code = mlir_str.data()` and `program.code_size = mlir_str.size()`
- `compile_options` to a serialized `xla::CompileOptionsProto` setting `executable_build_options { num_replicas: 1, num_partitions: 1 }` (wire bytes `{0x1a, 0x04, 0x20, 0x01, 0x28, 0x01}`). Empty `{}` fails on `libtpu.so 0.0.50` with `INVALID_ARGUMENT: Not enough cores available for device assignment. Requested total cores: 0 (replica_count=0, computation_count=0)`.

### 2. Run C++ PJRT Binaries with Exclusive TPU Access and Diagnostics
Ensure no Python process holds `/dev/vfio/0`, then run the compiled test binary or CTest serially (`-j1`). `Kokkos_TPU_Instance.cpp` auto-discovers `libtpu.so` on Colab without requiring `LIBTPU_PATH` or `TPU_SKIP_MDS_QUERY` to be manually exported:

```bash
fuser /dev/vfio/0 && echo "WARNING: TPU busy" || echo "TPU free"
ctest --test-dir /content/kokkos/build -R "CoreUnitTest_TPU_StableHLO" -j1 --output-on-failure -V
```

Or run a binary directly with an explicit library override:

```bash
LIBTPU_PATH="$(python3 -c 'import libtpu; print(libtpu.get_library_path())')" \
/content/kokkos/build/core/unit_test/Kokkos_CoreUnitTest_TPU_StableHLO
```

### 3. Dump XLA HLO / Compilation Artifacts When Debugging
To inspect how `libtpu.so` parses, optimizes, and lowers a StableHLO module on TPU v5e-1:

```bash
mkdir -p /tmp/xla_dump
rm -rf /tmp/xla_dump/*

LIBTPU_PATH="$(python3 -c 'import libtpu; print(libtpu.get_library_path())')" \
XLA_FLAGS="--xla_dump_to=/tmp/xla_dump --xla_dump_hlo_as_text" \
TF_CPP_MIN_LOG_LEVEL=0 \
/content/kokkos/build/<path-to-tpu-test-binary> 2>&1 | tee /tmp/pjrt_run.log

ls -lh /tmp/xla_dump
```

## Verification Checklist
For any new PJRT/StableHLO operation (`DeepCopy`, `ZeroMemset`, `ParallelFor`, `ParallelReduce`):
1. Run the binary twice in a row to confirm clean teardown (`PJRT_Client_Destroy` releases `/dev/vfio/0` cleanly with no hang on exit or second run).
2. Compare numerical results against `Kokkos::Serial` on the host for edge sizes (`N = 0`, `N = 1`, non-multiple-of-128 like `N = 137`, and large `N >= 65536` to test TPU v5e 8x128 MXU/VPU padding).
3. Verify `PJRT_Buffer_Delete` is called for every temporary buffer (run a 100-iteration loop test and check it does not hit HBM `RESOURCE_EXHAUSTED`).

## Failure Recovery
- **`PJRT_Error_Code_INVALID_ARGUMENT` / `Requested total cores: 0 (replica_count=0, computation_count=0)` in `PJRT_Client_Compile`**: Pass a serialized `xla::CompileOptionsProto` setting `executable_build_options { num_replicas: 1, num_partitions: 1 }` (`{0x1a, 0x04, 0x20, 0x01, 0x28, 0x01}`) rather than empty bytes `{}`.
- **`PJRT_Error_Code_INVALID_ARGUMENT` on other PJRT calls**: Check `args.struct_size` initialization and verify `header PJRT_API_MINOR <= runtime minor_version` (see `tpu-pjrt-discovery`). For `PJRT_Client_Compile`, verify `program.format == "mlir"` and diff your emitted StableHLO text against `jax.export.export(...).mlir_module()`.
- **`PJRT_Error_Code_UNAVAILABLE` / `Failed to open /dev/vfio/0`**: Another process (usually a Colab notebook kernel or crashed test) holds the TPU. Run `fuser -v /dev/vfio/0` and kill the PID, or restart the Colab kernel.
- **Process hangs in `PJRT_Event_Await` or `PJRT_Client_Destroy`**: Ensure every `PJRT_Buffer` and `PJRT_LoadedExecutable` is destroyed **before** `PJRT_Client_Destroy`, and ensure host source buffers stay alive until `done_with_host_buffer` fires.
- **`PJRT_Error_Code_RESOURCE_EXHAUSTED` (TPU HBM OOM)**: Audit `TPUSpace::deallocate` and temporary `PJRT_Buffer*` handles inside `ParallelFor`/`DeepCopy` for leaks; call `PJRT_Buffer_Delete` + `PJRT_Buffer_Destroy` (not just `PJRT_Buffer_Delete`).
- **Silent wrong values after `ToHostBuffer` (or untransposed ND buffers)**:
  1. Always call `PJRT_Event_Await` on the event returned by `PJRT_Buffer_ToHostBuffer` before reading the host destination pointer; `ToHostBuffer` is asynchronous.
  2. When downloading ND (`rank >= 2`) buffers, always set `args.host_layout` to `PJRT_Buffer_MemoryLayout_Type_Tiled` with standard C-order `minor_to_major = {rank - 1, ..., 0}` (`num_tiles = 0`). Passing `host_layout = nullptr` downloads in XLA's internal device layout, which leaves zero-copy transposed outputs (e.g., from `stablehlo.transpose`) untransposed on the host.
- **Segfault during `atexit` / static destruction**: Do not `dlclose(libtpu.so)` if `libtpu.so` registered internal background threads/atexit handlers; destroy `PJRT_Client` in `impl_finalize()` and keep the `dlopen` handle open until process exit if `dlclose` crashes.
