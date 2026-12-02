# HIP backend: remaining tasks

Status on 2026-12-02 of the tasks on the HIP backend, where `half_t` and `bhalf_t` wrap
ROCm's `__half` and `__hip_bfloat16` (`HIP/Kokkos_HIP_Half_Impl_Type.hpp`). The plan's HIP
notes are in `complex_half.md` §8.3 and in
the B4 per-backend table. For the other backends see `cuda-tests.md`, `sycl-tests.md` and
`c++23-tests.md`.

**Where to test:** an MI250X machine (Slurm, `--account=gen2224`, `--constraint=MI250`;
Cray PE: `craype-x86-trento craype-accel-amd-gfx90a PrgEnv-amd cmake/3.27.9`, `hipcc`),
`Kokkos_ARCH_AMD_GFX90A`. The setup follows the distributed-FFT job scripts there
(`mi250x_common.sh`). Submit from a checkout on a file system the compute nodes see, e.g.
`/lus/scratch/...`.

**Job script for task 1:** `run_hip_mi250x.sh` (`sbatch run_hip_mi250x.sh`; 3 hours,
Debug by default, `--export=ALL,BUILD_TYPE=Release` for an optimized build). It prints the
ROCm version and the half macros of the host and device pass. It builds `Serial_SmokeTest`,
`Serial1`, `HIP_SmokeTest`, `HIP` (all HIP tests, the large one) and `Default`, runs the
filters of task 1, and adds `*mathematical_functions*` on Serial and HIP for the SYCL
signed-zero lesson. It keeps the SYCL script's safeguards: line-buffered output, a timeout
per run, `steps.txt` written as steps finish, and the free space. Logs:
`hip_logs.<job id>/`.

**The ROCm version matters.** `KOKKOS_HALF_IS_FULL_TYPE_ON_ARCH` is defined in the device
pass always, but on the host only for HIP ≥ 6.4 (`setup/Kokkos_Setup_HIP.hpp:55-59`). So
the host takes the float path below 6.4 and `__half`'s own operators from 6.4 on. Both
paths are worth a run if both ROCm versions are installed.

## Remaining tasks (summary, 2026-12-02)

**Done and verified on the MI250X** (ROCm 6.4.3, gfx90a): tasks 1-4 and R1.
- The complex, half, numeric-trait and math tests pass on Serial and HIP: job 6121905,
  then 6131582.
- HIP's conversions round once: job 6122313.
- The full core suite passes in Release, as on the base: jobs 6129090, 6129093.
- `constexpr` half (B4b-HIP), with CH5 and B4c: job 6131582.
- After B4b-HIP, the full core suite again passes in Release, with the same per-executable
  counts as before it: job 6140528 (R1).

On the way, three fixes: the complex tests' `std::complex` references under clang's HIP
`<complex>`; the AMDGPU `v_fma_mixlo_f16` sign bug, worked around with `FIXME_HIP`; and
the double rounding of ROCm's conversions.

| # | Task | Kind | Notes |
|---|---|---|---|
| R1 | ~~**Full core suite again, after B4b-HIP**~~ | done 2026-12-02 (job 6140528) | `sbatch run_hip_full_after_b4b.sh` at `fb484ea95` (Release, `PROBES=OFF`): ctest 100% (58/58); `compare_with_ref.txt`: 48 executables, 0 differ from job 6129090. Probe `HALF_IS_CONSTEXPR=1` (6129090: 0) and `HALF_FULL_TYPE=1` in both passes; warnings as in 6129090 (6 occupancy notes in `HIP`, 1 in `build all`); filtered runs as job 6131582 |
| R2 | **File the AMDGPU bug report** | external | The draft is under "Bug report" below (`v_fma_mixlo_f16 a, b, 0` loses −0; ROCm 6.4.3 and 7.1.1). Submit to ROCm/llvm-project; then link the issue from the `FIXME_HIP` comment in `Kokkos_HIP_Half_Conversion.hpp` |
| R3 | Remove the `FIXME_HIP` workaround once fixed | future, depends on R2 | The `asm` barrier in `cast_to_half(float)` and the HIP branch of `operator*=(float)`. Check with `fma_mix_repro.hip` (in the job) on the fixed ROCm first |
| 5 | Benchmarks: the float path (CH3) and paired `__half2` (CH6) on AMD | optional | Port `ch3bench.cpp` (Kokkos only) and `ch6bench.cpp` (`__half2`; HIP has the same names). Expected: the float path costs nothing, as on the A100. Now also worth measuring: the cost of the `FIXME_HIP` barrier (one lost fusion per float-to-half conversion) |
| 6 | Both ROCm sides of 6.4 (the host full-type switch) | optional | Below 6.4 the host takes the float path, from 6.4 `__half`'s operators. Only 6.4.3 (module) and 7.1.1 (`/opt/rocm`) are installed, both ≥ 6.4, so the < 6.4 side can't be run here. A 7.1.1 run of task 1 is possible (`ROCM_PATH=/opt/rocm`, with its own `hipcc`) |
| — | Not testable here | future | Other AMD GPUs (gfx942 / MI300: the `v_fma_mix` bug may differ per target), a ROCm below 6.4, the HIP Debug full suite (not needed: Release passed, and Debug only adds `-g` to the device code, which stays at `-O3`) |

## Summary (all tasks)

| # | Task | Kind | Expected |
|---|---|---|---|
| 1 | ~~Validate the committed work: the complex, half and numeric-trait tests on Serial and HIP~~ | done 2026-12-01 (job 6121905) | all pass. On the way: wrong `std::complex` references under clang's HIP `<complex>` (tests fixed), and an AMDGPU code-generation bug that loses −0 in `half(a * b)` (worked around, `FIXME_HIP`; bug report below) |
| 2 | ~~Run the software/hardware rounding comparison on HIP too, then fix HIP's double rounding~~ | done 2026-12-01 (job 6122313) | confirmed: ROCm's conversions (and Kokkos's detours) round twice for `half_t(double)` and `bhalf_t` from `double`, `int`, 64-bit integers; Kokkos now rounds once |
| 3 | ~~The complete core test suite on HIP, Release; compare a failure with the base `a360acf37`~~ | done 2026-12-01 (jobs 6129090, 6129093): ctest 100% (58/58) on the branch and the base; only the branch's new tests differ | passes as on the base |
| 4 | ~~B4b-HIP: `constexpr` `half_t`/`bhalf_t` on HIP (with it CH5 and B4c on HIP)~~ | done 2026-12-02 (job 6131582) | premises probed with ROCm's headers (two rounds: the raw constructors aren't `constexpr`; a derived-class writer and a member-pointer reader work); implemented in `ecefa06aa`; B4a, CH5, B4c `static_assert`s hold on HIP; run-time results unchanged |
| 5 | Benchmarks: the float path (CH3) and paired `__half2` (CH6) on AMD | optional | the float path costs nothing, as on the A100 |
| 6 | Both ROCm sides of 6.4 (the host full-type switch) | optional | the same results |

## 1. Validate the committed work

### Twelfth run: job 6122313 (2026-12-01, `a50b1ebe2`): task 2 done

| Step | Serial | HIP |
|---|---|---|
| `*complex*:*atomic*` | 28 pass | 28 pass |
| `*numeric_traits*` | 14 pass, 1 skip | 14 pass, 1 skip |
| `*half*` (`Default`) | — | **16 pass, 2 skip** (only the std-only `*_io_vs_std`) |
| `*mathematical_functions*` | 27 pass | 26 pass, 1 skip |

`half_constexpr_path_matches_runtime` and `bhalf_...` now run on HIP and pass on the host
and the MI250X. Kokkos's conversions agree with round to nearest even, once, for every
bit pattern, every midpoint and its neighbours, and the integers, including those just
above a tie.

ROCm's own conversions, the ones Kokkos used before (no Kokkos, ROCm 6.4.3), **all
round twice**, on the host and the device, as predicted from the SYCL findings:

| Conversion | input | ROCm (host, device) | once |
|---|---|---|---|
| `__float2half(float(d))` (Kokkos's old `half_t(double)`) | 2^-25 (1 + 2^-52) | `0000`, `0000` | `0001` |
| `__hip_bfloat16(double)` | 2^-134 (1 + 2^-52) | `0000`, `0000` | `0001` |
| `__hip_bfloat16(int)` | 2^30 + 2^22 + 1 | `4e80`, `4e80` | `4e81` |
| `__hip_bfloat16(double(long long))` | 2^62 + 2^54 + 1 | `5e80`, `5e80` | `5e81` |

The first and last were Kokkos's own detours (through `float`, through `double`). The
middle two are ROCm's `__hip_bfloat16` constructors themselves, which evidently convert
through `float`. The standalone `sinh` probe still passes (`ok (all -0)`), and the
`v_fma_mixlo_f16` reproducer still fails with ROCm 6.4.3 and 7.1.1 (the compiler bug, not
Kokkos; worked around).

### Task 2 applied (2026-12-01)

As on SYCL, in `HIP/Kokkos_HIP_Half_Conversion.hpp`:
- `cast_to_half(double)`: was `__float2half(static_cast<float>(val))`, rounding twice;
  now `Impl::half_constexpr_from<half_t>(val)`, once, on the host and the device.
- `cast_to_bhalf` from `double`, `int`, `unsigned int`, `long long` and
  `unsigned long long`: were `bhalf_t::impl_type(val)`, or through `double` for the 64-bit
  integers (`// FIXME_HIP`, now removed); now the software conversion, rounding once.
- Unchanged: `half_t` from the integers (the device uses the `_rn` intrinsics; on the
  host every integer within half's range is exact in float), `half_t`/`bhalf_t` from
  `float` (one rounding), `short`/`unsigned short` (exact in float).
- The wrapper's `double` compound assignments go through these casts (since
  `e667e7fbd`), so they round once too.

**Test:** `half_`/`bhalf_constexpr_path_matches_runtime` now run wherever the half type is
not `float`, not only where it is `constexpr`. The run-time comparison needs no
`constexpr`, and the software conversions are run-time templates on every backend. On
HIP they compare the conversions with round to nearest even, once: every bit pattern,
the midpoints and their neighbours, and the integers, including those just above a tie.
On CUDA, SYCL and the std backend nothing changes (they were already enabled there).

**ROCm's own conversions** (new job step, `native_conv.hip`, no Kokkos): the four
conversions Kokkos used, on the host and the device, at inputs just above a midpoint.
`half(float(2^-25 (1 + 2^-52)))`, `__hip_bfloat16(2^-134 (1 + 2^-52))`,
`__hip_bfloat16(int 2^30 + 2^22 + 1)` and `__hip_bfloat16(double(2^62 + 2^54 + 1))`
should give `0001`, `0001`, `4e81` and `5e81`. A step reporting "round twice" here
documents what the fix avoids, so the job's exit status is non-zero by design.

**Checked here:** the shim run of `half_constexpr_path_matches_runtime` and
`half_float_product_signed_zero` passes; nvcc compiles the test object with 0
`warning #`. HIP itself can't be compiled here.

Verified in job 6122313 (above).

### Eleventh run: job 6121905 (2026-12-01, `cda0eb9a9`): the workaround works; task 1 done

| Step | Serial | HIP |
|---|---|---|
| `*complex*:*atomic*` | 28 pass | **28 pass** |
| `*numeric_traits*` | 14 pass, 1 skip | 14 pass, 1 skip |
| `*half*` (`Default`) | — | **14 pass, 4 skip** (incl. the new `half_`/`bhalf_float_product_signed_zero`) |
| `*mathematical_functions*` | 27 pass | 26 pass, 1 skip |
| standalone `sinh(0.75 − 0i)` probe | — | `ok (all -0)`: inlined and `noinline` now `8000` |
| minimal reproducer, no Kokkos | — | still wrong with ROCm 6.4.3 **and 7.1.1** (AMD clang 20, roc-7.1.1, now really used): `v_fma_mixlo_f16 …, 0` in both |

All builds succeed; the only warnings are the 4 occupancy notes. So with the `FIXME_HIP`
workaround every complex, half, numeric-trait and math test passes on the MI250X (Debug,
device code at `-O3`). The compiler bug itself remains in both ROCm versions (bug report
below). **Task 1 is done.**

### Workaround (2026-11-30)

As decided: a workaround for HIP builds only, marked `FIXME_HIP`:
- `HIP/Kokkos_HIP_Half_Conversion.hpp`, `cast_to_half(float)`: in the device pass an empty
  `asm volatile("" : "+v"(val))` before `__float2half`, so the conversion can't be folded
  into a preceding multiplication.
- `impl/Kokkos_Half_FloatingPointWrapper.hpp`, `operator*=(float)`: under
  `KOKKOS_ENABLE_HIP` it ends through the cast function instead of
  `static_cast<impl_type>(float)`, which bypassed it. Only `*=` is affected: the wrong
  +0 addend only arises for a pure multiplication.
- New tests `half_float_product_signed_zero` and `bhalf_...` (`TestHalfConversion.hpp`,
  in `*half*`): `H(a * b)` and `h *= b` with a −0 product from a View, on the device and
  the host, and the +0 cases unchanged. They pass on the shim; nvcc compiles them with 0
  `warning #`. Expected `*half*` counts: HIP 18 = 14 + 4 skipped, SYCL 18 = 16 + 2.
- The reproducer loop now really uses each ROCm's own clang (see the tenth run).

Verified in job 6121905 (above).

### Tenth run: job 6121523 (2026-11-30, `d3ce0127e`): the minimal reproducer confirms it

`fma_mix_repro.hip`, no Kokkos: `static_cast<_Float16>(x[0] * x[1])` with
`x = {1, −0}` from memory, `hipcc -O3 --offload-arch=gfx90a`:

| ROCm | packed with a second half | alone | device code |
|---|---|---|---|
| 6.4.3 (the `amd` module) | `00003a00` (expected `80003a00`) | `0000` (expected `8000`) | `v_fma_mixlo_f16 v2, s4, v2, 0` |
| "7.1.1" (`/opt/rocm`) | `00003a00` | `0000` | the same; **but compiled by the 6.4.3 clang** (`.ident`: `roc-6.4.3`): hipcc finds its clang through the exported `ROCM_PATH`, so 7.1.1 was not tested. The job now sets `ROCM_PATH`, `HIP_PATH` and `HIP_CLANG_PATH` per ROCm and prints the compiler |

So **every** `half(a * b)` whose product is −0 comes out as +0 in optimized device code
on gfx90a with ROCm 6.4.3 (7.1.1 not yet tested, see the table), whenever the back end folds the multiplication and the
conversion into `v_fma_mixlo_f16 a, b, 0`. The +0 addend is wrong; −0 would be exact. It
is not tied to Kokkos, to complex numbers, or to the store layout. In Kokkos it shows
wherever a float product is converted to `half_t` on the device. That is the case in the
float path of the half complex functions (CH3), where `cosh(r) * sin(i)` turns into the
imaginary part of `sinh`. Only the sign of a zero result is affected; every non-zero
product is exact as before.

**Decisions open:**
1. Report it to AMD (ROCm/llvm-project, AMDGPU back end): the reproducer, the two
   ROCm versions, gfx90a, and the instruction.
2. Kokkos: either document it as a known compiler issue (`complex_half_sinh_signed_zero`
   and `complex_half_compute_in_float` fail on HIP with these ROCm versions), or work
   around it in HIP's `cast_to_half(float)` on the device. For example, an empty inline
   `asm` that keeps the float in a register (an optimization barrier), so the conversion
   cannot be folded into the multiplication. The cost would be at most one lost fusion
   per conversion.

### Ninth run: job 6121287 (2026-11-30, `7ca355aee`): the cause, an AMDGPU code-generation bug

The standalone probe (Kokkos headers, no Kokkos runtime) reproduces the failure outside
the tests:

| Kernel on (0.75, −0) | result | |
|---|---|---|
| `Kokkos::sinh`, inlined | `3a94`, imag `0000` | sign lost |
| `Kokkos::sinh` through a `noinline` function | `3a94`, imag `0000` | sign lost |
| packed return of `complex<half_t>` alone | imag `8000` | fine |
| `Kokkos::cosh` through a `noinline` function | imag `8000` | fine |

So the packed return is not the cause (the earlier hypothesis was wrong). In the test file
`sinh<half_t>` is inlined too (no separate definition in `TestHIP_Complex.cpp`'s IR).

**The device assembly of the inlined kernel** (`sinh_probe.s`) ends with

```
v_fma_mixlo_f16 v0, v2, v0, 0      ; imag = half(cosh(r) * sin(i) + 0)
v_cvt_f16_f32_e32 v1, v2           ; real
v_lshlrev_b32_e32 v0, 16, v0
v_or_b32_e32 v0, v0, v1
global_store_dword v2, v0, s[6:7]
```

The back end turned the IR's `fptrunc(fmul float cosh, sin)` (the imaginary part
`cosh(r) * sin(i)`, then the conversion to half) into one mixed-precision FMA with addend
**+0**. For `sin(−0) = −0` the product is −0, and −0 + +0 = +0 in IEEE arithmetic, so the
sign is lost. A multiplication may only be turned into an FMA with a **−0** addend (or
with no-signed-zeros); +0 is wrong for exactly this case. So this is a **bug in the AMDGPU
back end** (ROCm 6.4.3, gfx90a), below the LLVM IR, which is why the optimized IR looked
correct. It explains every observation:
- `-O0` works: no instruction selection of mixed FMAs;
- `-ffp-contract=off` doesn't help: the source has no contraction, the back end makes it;
- the written-out expression and `cosh` escape it: their inlined code and stores differ,
  so the pattern doesn't form there.

**Kokkos is correct.** The C++ semantics require −0, and both the std and CUDA backends
give it.

**Next:** a minimal reproducer without Kokkos (`fma_mix_repro.hip`, in the job). One
float multiplication with result −0, converted to `_Float16`, stored packed with a second
half (as `complex<half_t>`) and alone. It is compiled with plain `hipcc -O3` for the
module's ROCm 6.4.3 and for `/opt/rocm` (7.1.1), to see whether a newer ROCm fixes it, and
it prints any `v_fma_mix` in each one's device code. Rerun: `sbatch run_hip_mi250x.sh`.
Then:
- report it to AMD (ROCm/llvm-project) with the reproducer and the assembly;
- decide about Kokkos: document it as a known compiler issue (the two tests fail on
  affected ROCm versions), or work around it, e.g. an optimization barrier before the
  conversion to half in HIP's `cast_to_half(float)` on the device, if the reproducer
  confirms the pattern.

### Eighth run: job 6120850 (2026-11-30, `05ec530e1`)

Test results as before. The standalone probe did not build: the tests' flags end with
`-x hip`, which applies to every later input, so `libkokkoscore.a` was compiled as a HIP
source. Fixed with `-x none` before the library. The job now also emits the optimized
device IR of the real test file, `TestHIP_Complex.cpp`, with `HIP_SmokeTest`'s flags. It
reports whether `Kokkos::sinh<half_t>` is a function of its own there (definitions,
calls) and saves its definition to `sinh_tu_func.ll`. Rerun: `sbatch run_hip_mi250x.sh`.

### Seventh run: jobs 6118389 (-O3) and 6118390 (-O0) (2026-11-30, `a619615c8`)

- **Device code at `-O0` (6118390, `CXX_FLAGS=-O0`): everything passes.** Complex 28 on
  Serial and HIP; every `sinh` variant keeps −0. So the sign loss comes from optimizing
  the device code (the tests' default `-O3`, 6118389: the same two failures as before).
- **The optimized IR of the probe kernels (6118389):** the library call and the verbatim
  expression inline to the same computation. Only the store differs: the library kernel
  packs the two halves into one `i32` (imaginary part in bits 16-31). Both compute −0 here;
  the inlined OCML `sin` takes the sign from the input's bits. So the probe file does not
  reproduce the test.
- **Hypothesis:** in the test files `Kokkos::sinh<half_t>` is called in many places and is
  not inlined. A non-inlined function returns `complex<half_t>` packed in an `i32`, and the
  sign of a negative-zero imaginary part is then bit 31. Negative real parts (bit 15)
  survive in the tests. A code-generation problem with that bit would hit exactly this case.

**Next:** a standalone run in `run_hip_mi250x.sh` (`sinh_probe.cpp`). Kokkos headers with
`hipMalloc` and `hipLaunchKernelGGL`, no Kokkos runtime, linked with `libkokkoscore.a`.
Four kernels on (0.75, −0): `Kokkos::sinh` inlined; the same through a `noinline` device
function; a `noinline` function that only returns `complex<half_t>(re, im)` (the packed
return alone); `cosh` through a `noinline` function. It prints the result bits and saves
the device assembly (`sinh_probe.s`). Rerun: `sbatch run_hip_mi250x.sh`. If the
`noinline` or packed-return case loses the sign, that is a minimal reproducer for AMD.

### Sixth run: job 6117902 (2026-11-30, `22819be8f`)

Test results as before. The device compiler's options with the tests' flags (`-###`):
`-O3 -fno-rounding-math -gheterogeneous-dwarf=diexpression`; the tests' `CXX_FLAGS` are
`-g -std=gnu++20 -fno-rtti -fno-gpu-rdc -xhip --offload-arch=gfx90a`. So **the Debug
build optimizes device code at -O3**, as hipcc does when no `-O` is given; this explains
Debug = Release. No fast-math or signed-zero flags are involved.

The optimized IR held only one function: without relocatable device code, `-O3` drops
device functions that no kernel uses, and the three probe functions were plain
`KOKKOS_FUNCTION`s. They are now `__global__` kernels (`ir_library`, `ir_expression`,
`ir_cosh`, each `*y = f(*x)`), so their optimized code stays in `sinh_ir_opt.ll`.

**Next**, two jobs:
- `sbatch run_hip_mi250x.sh`: the optimized IR of the three kernels, to find the
  transformation that turns −0 into +0 in the call but not in the expression.
- The tests with device code at `-O0`, to confirm at run time that the optimization causes
  it: `sbatch --export=ALL,CXX_FLAGS=-O0,BUILD_DIR=$PWD/build_hip_gfx90a_O0
  run_hip_mi250x.sh`. Expected: `complex_half_sinh_signed_zero` and
  `complex_half_compute_in_float` pass.

### Fifth run: job 6117730 (2026-11-30, `59060e448`): the device IR at -O0

Test results as before (Serial complex 28; on HIP the two `sinh` failures). The device
IR of the three probe functions, compiled at `-O0` with the tests' flags:
- `Kokkos::sinh<half_t>` calls exactly what the half branch says: the
  `complex<float>(complex<half_t>)` constructor, `Kokkos::sinh<float>`, the
  `complex<half_t>(complex<float>)` constructor. In turn `Kokkos::sinh<float>` calls
  `Kokkos::sinh(float)`, `cosh`, `sin`, `cos`, i.e. `__ocml_sinh_f32` and friends.
- The bodies of `ir_library` (the call, after its trivial wrapper) and `ir_expression`
  (the verbatim branch) are **identical** instruction for instruction.
- Device code is not relocatable (`HIP_RELOCATABLE_DEVICE_CODE` defaults to OFF,
  `-fno-gpu-rdc`), so each test file has its own `sinh<half_t>`; no other definition can
  be linked in.

So the source and the front end are right; at `-O0` the call and the expression are the
same code. But the tests' device code is not compiled at `-O0`. Debug adds only `-g`, and
hipcc optimizes device code when no `-O` is given, which would explain Debug = Release.
The likely cause is therefore an optimization of the inlined code that loses the sign of
zero, depending on the inlining context: the call loses it, the written-out expression
doesn't.

**Next:** the IR step now also prints the device compiler's real options with the tests'
flags (`-###`: `-O`, `-g`, math and contraction flags) and emits the IR at that level
(`sinh_ir_opt.ll`), to compare the optimized `ir_library` and `ir_expression`. Rerun:
`sbatch run_hip_mi250x.sh`.

### Fourth run: jobs 6117368 (Debug) and 6117370 (Release) (2026-11-30, `8c830164b`)

Identical in Debug and Release: complex 28 on Serial; on HIP the same 2 failures. The
variants of the diagnostic (`half_t`; `bhalf_t` is `8000` everywhere):

| Form on the device | imaginary part |
|---|---|
| the library's half branch verbatim, `H(Kokkos::sinh(complex<float>(x)))` | `8000` (−0) |
| `Kokkos::sinh(x)`, `Kokkos::sinh(copy)`, `Kokkos::sinh(in(0))` | **`0000`** (+0) |
| `Kokkos::cosh(x)` (control) | `8000` |

- The optimization level doesn't matter, so this isn't an optimization.
- Every *call* of `Kokkos::sinh(complex<half_t>)` gives +0, while the code of its half
  branch, written out, gives −0. So on the device the call does not run that code.
- The wrong result, (0.822266, +0), is exactly the real `sinh(0.75)` with a +0 imaginary
  part, as if the call reached a real `sinh` after a conversion, or another function.
- Neither half math header declares a complex `sinh`, and `cosh`, declared the same way,
  works. The source doesn't show which function runs.

**Next:** `run_hip_mi250x.sh` now compiles three functions for the device only, at `-O0`,
with the tests' flags: `Kokkos::sinh(x)`, the verbatim expression, and `Kokkos::cosh(x)`.
It prints the call graph from the LLVM IR, demangled: caller → callee, for these and for
every `::sinh`/`::cosh`. The output is in `job.out` under "Device IR of
sinh(complex<half_t>)"; the files are `sinh_ir.ll` and `sinh_ir_calls.txt`. The extraction
was checked here with clang 13 IR. Rerun: `sbatch run_hip_mi250x.sh` (the build is
incremental).

### Third run: job 6117179 (2026-11-30, `65aa4c095`, Debug)

ROCm is now the module's (`/lus/home/softs/rocm/6.4.3`). The C-library references fix
the rest: complex **28 pass on Serial**. Numeric traits, half and math are as before.

On HIP 26 pass, 2 fail: `complex_half_compute_in_float` (the same 8 cases) and the new
`complex_half_sinh_signed_zero`. The device's steps:

| Step | `half_t` | `bhalf_t` |
|---|---|---|
| `x.imag` | `8000` | `8000` |
| `float(x.imag)`, `xf.imag` | `80000000` | `80000000` |
| `sin`, `cosh·sin` | `80000000` | `80000000` |
| `sinh(complex<float>(x)).imag` | `80000000` | `80000000` |
| back to half | `8000` | `8000` |
| **`Kokkos::sinh(complex<H>(x)).imag`** | **`0000`** | `8000` |

So every step of the library's half branch (convert, float `sinh`, convert back) keeps
the `−0` when written out, but the library call itself returns `+0`, for `half_t` only
and on the device only. `cosh(0.75 − 0i)` has the same structure and also gives `−0`,
and it passes. This is a Debug build. That points to device code generation that depends
on the form or context of the call, not to the source. A compiler (AMDGPU) problem is
likely, but not yet shown.

**Next diagnostic** (in `complex_half_sinh_signed_zero`): variants of the call. The
library's expression verbatim, `H(sinh(complex<float>(x)))` with temporaries; the call on a
copy; the call on the View element; `cosh` as a control. Then Debug and Release:
`sbatch run_hip_mi250x.sh` and `sbatch --export=ALL,BUILD_TYPE=Release run_hip_mi250x.sh`.
If only some forms or only one optimization level fail, reduce it to a standalone HIP
reproducer for AMD; the Kokkos side then needs at most a workaround.

### Second run: jobs 6116790 and 6116791 (2026-11-30, `46fc6afad`; 6116791 with `-ffp-contract=off`)

The same results in both:

| Filter | Serial | HIP |
|---|---|---|
| `*complex*:*atomic*` | 26 pass, **1 fail**: `inverse_special_values` | 25 pass, **2 fail**: `inverse_special_values`, `half_compute_in_float` |
| others | as in the first run | as in the first run |

- **4 of the 5 reference failures are fixed** by the C-library references.
- **`inverse_special_values`: the branch-cut references were still `std::`**
  (`cut_ref`: `std::asin`, `acos`, `atanh`, `acosh`, `asinh`, missed by the first fix).
  Kokkos is right again: e.g. `asinh(-1e8 + 0.5i)` = (−19.11, 5e-9), where the fallback
  gives (−inf, 0). The test's own checks of the cut sides passed. They now use
  `complex_ref::` too. (The other `std::` calls in `TestComplex.hpp` are Kokkos's
  original tolerance test, which passes.)
- **`half_compute_in_float`: a lost sign of zero, not contraction.** All 8 device
  mismatches are `sinh(0.75 − 0i)` for `half_t` (`3a94`): the imaginary part is `+0` on the
  device, `−0` (correct, cosh(0.75)·sin(−0)) through `complex<float>`. The same happens with
  `-ffp-contract=off`, so FMA contraction is ruled out. Both sides use the same conversions
  and the same float `Kokkos::sinh`, so the code doesn't explain it.
  - New test `complex_half_sinh_signed_zero` (`TestComplex.hpp`, in the `*complex*`
    filter). It prints every step from the device with its bits: the half `-0`, its
    conversion to float, `sin`, `cosh·sin`, `sinh(complex<float>)`, the conversion back,
    and `sinh(complex<half_t>)`. Then it checks the last three for `-0`, for `half_t` and
    `bhalf_t`. On the shim (std backend) every step is `-0`.
  - (The device `printf` garbled `%s`; the type is now printed as a number.)
- **Script:** ROCm is now the `amd` module's, as in `mi250x_common.sh`. The first runs
  printed `/opt/rocm` (7.1.1), while hipcc and its headers are 6.4.3. `ROCM_PATH` is
  exported, so CMake and hipcc agree. Expected complex count: 28 (the new test).

**Next:** `sbatch run_hip_mi250x.sh`. Expected: complex 28 on Serial. On HIP, 28, or
`complex_half_sinh_signed_zero` and `half_compute_in_float` failing, with the step where
the `-0` becomes `+0` printed in the `HIP_SmokeTest` log (`grep 'sinh signed zero'`).

### First run: job 6092394 (2026-11-27, `8fbc32e14`, Debug, ROCm 6.4.3 hipcc, MI250X)

The configure succeeds and every executable builds; the only warnings are 4 occupancy
notes (`-Wpass-failed`) in `HIP`. The half macros are as expected in both passes. With
HIP 6.4, `HALF_FULL_TYPE=1` on the host too.

| Filter | Serial | HIP |
|---|---|---|
| `*complex*:*atomic*` | **5 fail** (22 pass) | **6 fail** (21 pass) |
| `*numeric_traits*` | 14 pass, 1 skip | 14 pass, 1 skip |
| `*half*` (`Default`) | — | 12 pass, 4 skip (as expected) |
| `*mathematical_functions*` | 27 pass | 26 pass, 1 skip |

**The complex failures are wrong references, not wrong Kokkos results.** The failing
tests are `exp_sqrt_log_special_values`, `hyperbolic_special_values`,
`inverse_special_values`, `inverse_accuracy` and `tanh_large_argument`. They compare with
`std::complex`, which with hipcc is not glibc:
- clang's CUDA/HIP wrapper of `<complex>` (`cuda_wrappers/complex`) defines
  `_GLIBCXX_USE_C99_COMPLEX` and `_GLIBCXX_USE_C99_COMPLEX_TR1` to 0 before including
  libstdc++'s `<complex>`. That way `std::complex` compiles for the device, but libstdc++
  then uses its generic formulas instead of the C library's `cexp`, `csqrt`, `ctan`,
  `catanh`, ...
- Those formulas lose the sign of zero: `sqrt(-1 - 0i)` gives `+i`, glibc gives `-i`. They
  are also inaccurate: `tan(1 + 2.5i)` in float is 60 ulps off, `tanh(8 + i)` loses 20%
  of its imaginary part, and `atanh` in long double is off by up to 2.5e-6 relative.
- Kokkos's results are correct in every checked case. All 94 special-value mismatches
  match glibc's fixed table in kind and sign; only the comparison of finite parts with
  `std`'s values failed. The exact values (rational arithmetic, Python) agree with
  Kokkos: tan(1 + 2.5i) = 0.012322138, tanh(8 + i) imaginary 2.0466e-7, the `atanh`
  cases exactly.
- Reproduced on the A100 machine with clang (icpx 2024.0) by mimicking the wrapper: the
  same wrong `std` values, digit for digit (`claude_builds/complex/c99/p.cpp`).

**Fix (tests):** `TestComplex.hpp` takes the references from `complex_ref::`. With
clang's CUDA/HIP wrapper and libstdc++ these call the C99 functions directly
(`__builtin_cexp`, `__builtin_csqrtf`, `__builtin_catanhl`, ...); elsewhere they are
`std::` as before. Checked with clang (wrapper mimicked, `-D__HIP__`): the correct values
where `std` fails, both branches compile without warnings. The GCC host and shim builds
pass as before (25), and nvcc compiles with 0 `warning #`.

**`complex_half_compute_in_float` (HIP device only, 8 mismatches).** On the device, half
complex operations differ in 8 cases from the same operations done explicitly in
`complex<float>` and rounded; the host agrees. Both sides call the same float functions, so
the likely cause is different contraction into FMA in the two inlined contexts (HIP clang
contracts on the device by default, `-ffp-contract=fast`). The device loop now prints each
mismatch: type, operation, inputs, both results and their bits.

**Next:** rerun `sbatch run_hip_mi250x.sh` (the build is incremental). Expected: complex 27
on Serial; on HIP 27, or only `complex_half_compute_in_float` with its printed cases. To
test the contraction hypothesis, also run a build without contraction:
`sbatch --export=ALL,CXX_FLAGS=-ffp-contract=off,BUILD_DIR=$PWD/build_hip_gfx90a_nocontract run_hip_mi250x.sh`.


Configure `-DKokkos_ENABLE_HIP=ON -DKokkos_ENABLE_SERIAL=ON -DKokkos_ARCH_<GPU>=ON
-DKokkos_ENABLE_TESTS=ON` with `hipcc` or `amdclang++`, Debug first. Then print the half
macros as the tests see them: `KOKKOS_HAS_NATIVE_HALF_TYPE`, `..._BHALF_...`,
`KOKKOS_HALF_IS_FULL_TYPE_ON_ARCH` (host and device pass), `KOKKOS_IMPL_HALF_IS_CONSTEXPR`
(expected 0) and `*_T_IS_FLOAT` (expected `false`). Use the same probe as
`run_sycl_aurora.sh`, with `--cuda-device-only`/`--offload-device-only` for the device pass.

| Filter | Executables | Expected |
|---|---|---|
| `*complex*:*atomic*` | `Serial_SmokeTest`, `HIP_SmokeTest` | 27 pass, as on CUDA and SYCL. It includes A8's interop tests: `complex_std_interop_deprecated` with the native `half_t`/`bhalf_t` |
| `*numeric_traits*` | `Serial1`, `HIP` | 14 pass, 1 skip (the `std::numeric_limits` comparison is std-backend only) |
| `*half*` | `Default` (default execution space = HIP) | 16 tests: 12 pass, 4 skip (the two `*_io_vs_std`, std only; the two `*_constexpr_path_*`, not `constexpr` on HIP). With task 2: 14 pass, 2 skip |

Points specific to HIP:
- **CH1 constants:** `T(infinity_v<T>)` goes through `Kokkos::bit_cast` into HIP's
  union-based `__half` in device code.
- **CH3 on the device:** the float path. `half_same` in `complex_half_compute_in_float`
  (same bits, or both NaN) must hold on AMD hardware, whose NaN payloads may differ.
- **CH2:** `half_t` → `float` is `explicit` on every backend, so the explicit/implicit
  table should match: `tmp/claude_builds/complex_a6/ch2probe.cpp`.
- **Declared casts** (`*_cast_overloads`, the H18 pattern): HIP's casts come from
  `Kokkos_HIP_Half_Conversion.hpp`, which no test run has compiled yet. H17 doesn't apply:
  HIP defines the `bool` casts (`:19`, `:188`).
- **B4c:** the numeric traits stay bit patterns (`BitComparisonWrapper`) on HIP;
  `half_assign_trait_constants` covers assigning them.
- **Lessons from SYCL, to check deliberately:**
  - **Special values:** the three `*_special_values` tests compare with glibc's fixed
    table. A device math library (ROCm's OCML) may differ in the sign of zero or infinity.
    On SYCL, `sin(-0)` and `atan2(-1, inf)` returned `+0` on the device and needed wrappers
    (`Kokkos_MathematicalFunctions.hpp`, `Impl::sycl_math`). The tests report the failing
    function and input.
  - **Floating-point flags:** HIP clang contracts `a*b+c` into FMA on the device by default
    (`-ffp-contract=fast`), as nvcc does. CUDA passes this way, so keep the defaults first.
    Kokkos's `-ffinite-math-only` CI job is covered by the `__FINITE_MATH_ONLY__` guards.
  - **Host conversions:** DPC++'s host `sycl::half(float)` rounded wrongly. HIP's host
    `__float2half` is ROCm's software code; the half tests cover it (`half_conversion`, and
    task 2 exhaustively).

## 2. Double rounding on HIP (predicted, from the SYCL findings)

On SYCL the comparison of the software conversions (`Impl::half_constexpr_from`/`_to`,
round to nearest even, once) with the device found `half_t(double)` rounding twice,
through float (Aurora job 9127596; fixed in `e667e7fbd`). HIP's conversions
(`HIP/Kokkos_HIP_Half_Conversion.hpp`) look the same:
- `cast_to_half(double)`: `__float2half(static_cast<float>(val))`, on the host and the
  device. 2^-25 (1 + 2^-52) gives 0 instead of 2^-24.
- `cast_to_bhalf(double)`: `__hip_bfloat16(val)`. It depends on whether ROCm's bf16 has a
  `double` constructor or converts through float.
- `cast_to_bhalf(long long)`, `(unsigned long long)`: through `double` (`// FIXME_HIP`,
  `:207`, `:213`). That rounds twice above 2^53 near a tie, e.g. 2^62 + 2^54 + 1.
- `cast_to_half` from the integers on the host: through float. That is exact for every
  integer within half's range, so it's fine.
- Since `e667e7fbd` the wrapper's `double` compound assignments go through these casts,
  so they inherit the result.

The test that finds this, `half_constexpr_path_matches_runtime` / `bhalf_...`
(`TestHalfConversion.hpp`), is gated on `KOKKOS_IMPL_HALF_IS_CONSTEXPR` and skips on HIP.
But its run-time comparison needs no `constexpr`:
1. Make the run-time part run wherever `half_t`/`bhalf_t` are not `float`. The
   `half_constexpr_from`/`_to` templates are usable at run time on every backend: they
   read and write the bits with `__builtin_bit_cast`, which is fine at run time even for
   HIP's union. It reports per kind (decode, encode, midpoints, integers) and the first
   failing pattern's bits.
2. Run it on HIP. Expected: midpoint failures for `half_t` (one per non-NaN pattern but
   four, as on SYCL), and integer failures for `bhalf_t` if the `long long` path
   double-rounds.
3. Fix as on SYCL. Use ROCm's correctly rounded conversions if it has them
   (`__double2half`; bf16 from `double`, `long long`); otherwise use the software
   conversion. Then rerun task 1.

## 3. The complete core test suite on HIP

Every core test executable without a filter, on Serial and HIP, in **Release** (the SYCL
Debug run was too large to link and hit unrelated backend bugs; see `sycl-tests.md`,
"Unrelated bugs"). Expected: as the base `a360acf37` with the same settings, plus the
branch's new tests. A failure in both is not the branch's.

**Job (applied 2026-12-01):** `run_hip_mi250x.sh` with `FULL=ON` first runs the task-1
filters, then builds every target (`cmake --build`, all test executables) and runs every
test with `ctest`. Each test executable has the timeout `RUN_TIMEOUT` (default 1800 s),
and a crash fails only that executable. The log directory keeps `build_all.log`,
`ctest.log` (with `--output-on-failure`), `ctest.xml` (JUnit) and `ctest_LastTest.log`.
`job.out` lists the failing executables and gtest cases, and the summary records ctest's
"N% tests passed" line. `PROBES=OFF` skips the diagnostic probes of tasks 1-2, which the
base doesn't need. The summary now counts a result starting with `FAILED` as a failure
even if it mentions "tests" (it didn't before).

Two jobs, which can run at the same time (separate build directories). On the MI250X
machine, from the branch's checkout:

```bash
# the branch
sbatch --time=6:00:00 --export=ALL,FULL=ON,BUILD_TYPE=Release,PROBES=OFF run_hip_mi250x.sh
# the base, in a worktree next to it
git worktree add ../kokkos-base a360acf37
sbatch --time=6:00:00 --export=ALL,FULL=ON,BUILD_TYPE=Release,PROBES=OFF,KOKKOS_SRC=$PWD/../kokkos-base run_hip_mi250x.sh
```

The base's logs go to `../kokkos-base/hip_logs.<job id>/`, its build to
`../kokkos-base/build_hip_gfx90a_release`. The base has none of the branch's tests, so its
filtered runs report fewer tests, and its complex tests use the base's references. Only
the ctest results are compared. The walltime is a guess (the Release build of every test
executable takes longest); `RUN_TIMEOUT` bounds each test.

**Result: jobs 6129090 (branch, `7b6a7ca39`) and 6129093 (base `a360acf37`), 2026-12-01,
Release, MI250X, ROCm 6.4.3. Task 3 done.**

| | Branch | Base |
|---|---|---|
| build all | ok, 1 warning | ok, 1 warning (the same) |
| ctest | **100%, 58 of 58** (320 s) | 100%, 58 of 58 (317 s) |
| filtered: complex (Serial, HIP) | 28, 28 | 9, 9 |
| filtered: numeric traits (Serial1, HIP) | 14 + 1 skip, 14 + 1 skip | 14, 14 |
| filtered: half (`Default`) | 16 + 2 skip | 4 |
| filtered: math (Serial1, HIP) | 27, 26 + 1 skip | 27, 26 + 1 skip |

- The passing gtest counts per executable (48 executables with a gtest summary) are equal
  on both, except where the branch adds tests: `Serial_SmokeTest` 128 vs 109 and
  `HIP_SmokeTest` 130 vs 111 (the 19 new complex tests), and `Default` 78 vs 66 (the 12
  new half tests that pass; 2 more skip). So nothing else changed. In particular, the
  `FIXME_HIP` barrier in every device half conversion breaks no other test.
- The one warning, on both: `failed to meet occupancy target given by
  'amdgpu-waves-per-eu'` for a SIMD math kernel (`simd_device_math_ops_functor`), an AMD
  compiler note unrelated to the branch.
- Unlike the SYCL Debug run, no backend failures. Nothing goes under "Unrelated bugs".

What to look at (as planned):
- **Branch:** ctest 100%. Every executable, including `HIP`, `HIP_SmokeTest`, `Default`,
  `Serial*`, the `HIPInterOp*` and `HIPGraphAtomicLocks` tests.
- **Base:** the same executables. A failure in both is pre-existing (record it under
  "Unrelated bugs", as for SYCL); a failure only on the branch is ours.
- The workaround (`FIXME_HIP`, an `asm` barrier in `cast_to_half(float)`) is in every
  half conversion on the device. The full suite also checks that nothing else changed
  through it.

## 4. B4b-HIP (optional)

`constexpr` half on HIP needs a way to read and write `__half`'s bits during constant
evaluation. ROCm keeps the value in a `protected` anonymous union (`_Float16 data;
unsigned short __x;`, `amd_hip_fp16.h`; bf16 likewise). Clang rejects `__builtin_bit_cast`
of a union in a constant expression, and `operator __half_raw()` is not `constexpr`. So the
CUDA/SYCL technique (`__builtin_bit_cast` both ways) does not carry over.

**Candidate technique (2026-12-01):**
- **write:** the raw constructors `__half(__half_raw)` and
  `__hip_bfloat16(__hip_bfloat16_raw)`, if they are `constexpr` and initialize `__x`;
- **read:** a pointer to the protected member, formed in a derived class:
  `struct half_access : __half { static constexpr unsigned short __half::*bits =
  &half_access::__x; };` then `h.*half_access::bits` for any `__half h`. Standard C++,
  no cast of the object. It is a constant expression only while `__x` is the active
  member, i.e. for values built by the raw constructor (and copies of them); at run time
  it reads the same bits as a `memcpy`.

Checked here on a mock with ROCm's layout (clang 13): read after the raw constructor,
after a copy and after an assignment are constant expressions. Reading after default
construction is rejected ("read of member '__x' of union with active member 'data'"), as
intended.

**Step 1, premises with the real ROCm headers:** `hip_b4b_probe.sh`, compile-only, no GPU.
Run it on the login node (`bash hip_b4b_probe.sh`, seconds), or with `sbatch`. It copies
`amd_hip_fp16.h` and `amd_hip_bf16.h` into `hip_b4b_logs.<date>/` and compiles 18 small
cases (host and device pass), each with the expected outcome:
- expected ok: the raw constructors in `constexpr`; reading after them, after copy and
  assignment, and inside a struct, for `__half` and `__hip_bfloat16`; the accessor at
  run time;
- expected error: reading after default construction; `__builtin_bit_cast` either way;
  `constexpr __half(1.5f)`.

**Round 1: `hip_b4b_logs.20261201-124008` (login node, ROCm 6.4.3, AMD clang 19).**
The premise fails. The probe's own helpers were rejected ("constexpr function never
produces a constant expression"), so every case failed on them; the copied headers show
why:
- **No `constexpr` anywhere** in `amd_hip_fp16.h` or `amd_hip_bf16.h`. No ROCm constructor,
  the raw ones included, can run in a constant expression. (The B4 table's "only
  `__half(const __half_raw&)` … constexpr" was wrong.)
- `__half(const __half_raw& x) : data{x.data} {}` initializes `data` (`_Float16`), not
  `__x`. `__half_raw` is itself a union of `_Float16 data` and `unsigned short x`.
- `__hip_bfloat16` has **no union**: its value is a `protected: unsigned short __x;`
  (`amd_hip_bf16.h:269`). Its constructors aren't `constexpr` either (ROCm's own TODO,
  SWDEV-452411, notes the double rounding of its `long long` path).

**Revised technique, without ROCm's constructors:**
- `__half`, write: a derived class whose `constexpr` constructor default-constructs the
  base (`__half() = default`, allowed in a constant expression) and assigns `__x`. In C++20,
  assigning a union member through a member access makes it the active member. The derived
  object is then copied (sliced) to a `__half` by the implicit trivial copy constructor.
- `__half`, read: the pointer to the protected member, as before (valid: `__x` is active).
- `__hip_bfloat16`: no union, so `__builtin_bit_cast` both ways, as on CUDA.

Checked here on a mock with exactly ROCm's definitions (no `constexpr`, raw constructor
setting `data`, bf16 without a union; clang 13). Every read of a written `__half` (direct,
copied, assigned, in a struct) is a constant expression, and bf16's bit casts are too;
`__builtin_bit_cast` of a `__half` is still rejected ("bit_cast from a union type").

**Round 2:** `hip_b4b_probe.sh` now tests this technique against the real headers: 18
cases, including a wrapper-like class (built and copied at compile time) and the
accessors at run time. Run it on the login node again: `bash hip_b4b_probe.sh`.

**Round 2: `hip_b4b_logs.20261201-124625`: all 18 cases as expected.** With ROCm 6.4.3's
real headers (AMD clang 19, host and device pass):
- ok: building a `__half` from bits with the derived-class writer at compile time;
  reading it back directly, after a copy, after an assignment, inside a struct, and in a
  wrapper-like class built and copied at compile time; bf16's `__builtin_bit_cast` both
  ways; both accessors at run time.
- error, for the intended reasons: reading a default-constructed `__half` ("read of
  member '__x' of union with active member 'data'"); ROCm's constructors ("non-constexpr
  constructor"); `__builtin_bit_cast` of `__half` either way ("bit_cast from/to a union
  type").

**Implemented 2026-12-01 (B4b-HIP), to verify on the MI250X:**
- `HIP/Kokkos_HIP_Half_Impl_Type.hpp`: `Kokkos::Impl::hip_half_bits_access`, the writer
  (`constexpr` constructor) and reader (member pointer) of `__half`'s bits.
- `impl/Kokkos_Half_FloatingPointWrapper.hpp`:
  - `KOKKOS_IMPL_HALF_CONSTEXPR` and `KOKKOS_IMPL_HALF_IS_CONSTEXPR` on HIP;
    `KOKKOS_IMPL_HALF_SOFTWARE_PATH()` is `__builtin_is_constant_evaluated()`, as on CUDA.
  - `Impl::half_impl_from_bits<T>(bits)` and `Impl::half_impl_bits(v)`:
    `__builtin_bit_cast`, specialized for HIP's `__half` to the accessor. The software
    conversions (`half_constexpr_from`/`_to`) and the wrapper's bit-pattern constructor
    (B4c's traits) use them on every backend; elsewhere they are the same bit casts as
    before.
  - On HIP the default constructor builds +0 through the writer: value-initializing
    `__half` would activate the union's `_Float16` member, whose bits can't be read at
    compile time (e.g. `RealType()` in the complex code).
- `HIP/Kokkos_HIP_Half_Conversion.hpp`: every cast is `constexpr`. Each non-identity cast
  starts with the software branch (`if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return
  Impl::half_constexpr_from/_to…`); at run time they are unchanged. The `FIXME_HIP` `asm`
  barrier in `cast_to_half(float)` comes after the branch, so it is never evaluated at
  compile time (allowed in C++20).
- Then by themselves: the B4a checks (`half_constexpr_checks`), CH5
  (`test_half_complex_in_constant_expression`, `test_half_division_in_constant_expression`)
  and B4c (`half_value_traits_are_constexpr_halves`; the traits become half values) are
  compiled on HIP, as `static_assert`s. Comments that said HIP isn't `constexpr` are
  updated.
- Checked here: the shim (std backend) passes complex 26 and the half conversion tests;
  nvcc compiles the half and complex test objects with 0 `warning #`. (The shim's
  `numeric_traits_half_vs_std_numeric_limits` fails without these changes too: its fake
  `<stdfloat>`.) HIP can't be compiled here.

**Verified: job 6131582 (2026-12-02, `ecefa06aa`, Debug, MI250X, ROCm 6.4.3). Task 4 done.**
- The probe shows `HALF_IS_CONSTEXPR=1` and `HALF_FULL_TYPE=1` in the host and the device
  pass.
- Every test executable builds (only the 4 usual occupancy notes in `HIP`). `cmake
  --build` tracks the header changes, so the test files were recompiled: the `static_assert`s
  of B4a (`half_constexpr_checks`), CH5 (`constexpr complex<half_t>`, including the
  division) and B4c (`half_value_traits_are_constexpr_halves`) hold on HIP, in both passes.
- The same results as job 6122313: complex 28 on Serial and HIP, numeric traits 14 + 1
  skip, half 16 + 2 skip (`half_constexpr_path_matches_runtime` compares the software path
  with HIP's conversions on the host and the device), math 27 and 26 + 1. The `sinh` probe
  passes; the Kokkos-free reproducers still show ROCm's own problems (as expected).

So `constexpr` `half_t` and `bhalf_t` now work on every backend with a native half type:
the std backend (B4a), CUDA, SYCL and HIP (B4b).

**Full suite after B4b-HIP (R1): job 6140528 (2026-12-02, `fb484ea95`, Release, MI250X,
ROCm 6.4.3).** `run_hip_full_after_b4b.sh`.
- ctest: 100% tests passed, 0 failed out of 58.
- Per executable, the passing gtest cases equal job 6129090's (the full run before
  B4b-HIP): 48 executables, 0 differ (`compare_with_ref.txt`).
- The probe: `HALF_IS_CONSTEXPR=1` (job 6129090: 0) and `HALF_FULL_TYPE=1`, host and device.
- Warnings as in job 6129090: 6 occupancy notes (`-Wpass-failed`) in `HIP`, 1 in `build all`
  (`simd_device_math_ops_functor`). The filtered runs as job 6131582.

Before this run, the expectations were:
- the probe shows `HALF_IS_CONSTEXPR=1` in both passes;
- every test file compiles, so the `static_assert`s of B4a, CH5 and B4c hold on HIP;
- the same results as job 6122313: complex 28, numeric traits 14 + 1, half 16 + 2, math;
- `half_constexpr_path_matches_runtime` compares the software path with HIP's conversions,
  as before.

If the build fails, the error shows which constant evaluation breaks.

Then (as planned):
- **If the premises hold:** as B4b-CUDA/SYCL. `KOKKOS_IMPL_HALF_CONSTEXPR` and
  `KOKKOS_IMPL_HALF_IS_CONSTEXPR` on HIP; `KOKKOS_IMPL_HALF_SOFTWARE_PATH()` =
  `__builtin_is_constant_evaluated()`. The software conversions and the wrapper's
  bit-pattern constructor use the derived-class writer and the member-pointer reader
  for `__half` on HIP (bf16 keeps `__builtin_bit_cast`). The HIP casts become `constexpr` with the software branch. Then
  CH5 and B4c follow, and the B4a checks run on HIP.
- **If not:** stays future work; the header copies show what blocks it (a raw constructor
  that is not `constexpr`, or that initializes `data`).

## 5. Benchmarks (optional)

- **CH3:** the float path for half complex arithmetic. Port
  `tmp/claude_builds/complex_a6/ch3bench.cpp` (Kokkos only) and compare with the A100
  result: no cost.
- **CH6:** paired `__half2` arithmetic. `ch6bench.cpp` uses CUDA's `__half2` intrinsics;
  HIP has the same names (`hip_fp16.h`). CH6 is future work unless instruction-bound code
  gains (`cuda-tests.md`).

## 6. Both sides of ROCm 6.4 (optional)

If both versions are installed: task 1 with ROCm < 6.4 (host: float path) and ≥ 6.4 (host:
`__half`'s operators). The results should be identical; a difference points to ROCm's host
half arithmetic.

## Bug report: AMDGPU folds `fptrunc(fmul)` into `v_fma_mix*` with a +0 addend

Draft for an issue at ROCm/llvm-project (AMDGPU back end). Written for AMD's compiler
developers; it stands on its own.

**Summary.** On gfx90a, `-O3` turns the conversion to half of a single-precision
product, `(_Float16)(a * b)`, into `v_fma_mixlo_f16 a, b, 0`. The addend is +0, so a
product of −0 becomes +0 (−0 + +0 = +0 in round-to-nearest). A plain multiplication
can only be rewritten as an FMA with a −0 addend (or under no-signed-zeros), so the
result differs from the source semantics: `(_Float16)(1.0f * -0.0f)` must be −0
(`0x8000`), the device returns +0 (`0x0000`). No fast-math or contraction flag is
involved (the same with `-ffp-contract=off`), and `-O0` is correct.

**Environment.**
- GPU: AMD Instinct MI250X (gfx90a).
- Compilers (both affected, the same output and code):
  - ROCm 6.4.3: AMD clang version 19.0.0git (roc-6.4.3 25224
    d366fa84f3fdcbd4b10847ebd5db572ae12a34fb), HIP 6.4.43484;
  - ROCm 7.1.1: AMD clang version 20.0.0git (roc-7.1.1 25444
    27682a16360e33e37c4f3cc6adf9a620733f8fe1).
- Flags: `hipcc -O3 --offload-arch=gfx90a`.

**Reproducer** (`fma_mix_repro.hip`):

```cpp
#include <hip/hip_runtime.h>
#include <cstdio>

__global__ void alone(const float* x, unsigned short* y) {
  const _Float16 p = static_cast<_Float16>(x[0] * x[1]);
  __builtin_memcpy(y, &p, 2);
}

int main() {
  const float h_x[2] = {1.0f, -0.0f};
  float* d_x;
  unsigned short* d_y;
  hipMalloc(&d_x, sizeof h_x);
  hipMalloc(&d_y, 2);
  hipMemcpy(d_x, h_x, sizeof h_x, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(alone, dim3(1), dim3(1), 0, 0, d_x, d_y);
  unsigned short y;
  hipMemcpy(&y, d_y, 2, hipMemcpyDeviceToHost);
  std::printf("%04x (expected 8000)\n", y);
  return y != 0x8000;
}
```

```bash
hipcc -O3 --offload-arch=gfx90a fma_mix_repro.hip -o fma_mix_repro && ./fma_mix_repro
# prints: 0000 (expected 8000)
hipcc -O3 --offload-arch=gfx90a --offload-device-only -S fma_mix_repro.hip -o -
```

**Generated code** (ROCm 6.4.3; 7.1.1 emits the same `v_fma_mixlo_f16 v1, s4, v1, 0`):

```
_Z5alonePKfPt:
	s_load_dwordx4 s[0:3], s[4:5], 0x0
	v_mov_b32_e32 v0, 0
	s_waitcnt lgkmcnt(0)
	s_load_dwordx2 s[0:1], s[0:1], 0x0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v1, s1
	v_fma_mixlo_f16 v1, s0, v1, 0        ; (half)(x0 * x1 + 0): -0 becomes +0
	global_store_short v0, v1, s[2:3]
	s_endpgm
```

The optimized LLVM IR is correct (`fmul float` followed by `fptrunc float to half`); the
fold happens in instruction selection. The same happens when the half is stored packed
with a second half into a dword (`v_fma_mixlo_f16 …, 0`, then `v_lshlrev_b32` and
`v_or_b32`).

**Expected.** `0x8000`. Either keep `v_mul_f32` + `v_cvt_f16_f32`, or use the mixed FMA
with a −0 addend (`v_fma_mixlo_f16 v1, s0, v1, -0`; whether the encoding allows that
literal, or a neg modifier on a 0 operand, is for the back end to decide), which is exact
for every input.

**Impact.** Every half conversion of a float product that is −0 loses the sign. In Kokkos
this shows in the half-precision complex functions, which compute in float and convert
back: the imaginary part of `sinh(0.75 − 0i)` is +0 instead of −0.

**Workaround** (used in Kokkos for HIP, `FIXME_HIP` in `Kokkos_HIP_Half_Conversion.hpp`):
an empty inline `asm volatile("" : "+v"(val))` on the float before the conversion
prevents the fold.

**How it was found.** The Kokkos test `complex_half_compute_in_float` failed on the
MI250X device only, in 8 cases, all `sinh(0.75 − 0i)` (jobs 6092394 to 6121523 above).

## Future work

- Report the double rounding to ROCm if their conversion functions are the cause (task 2).

## Files

| File | Purpose |
|---|---|
| `core/src/HIP/Kokkos_HIP_Half_Impl_Type.hpp`, `..._Conversion.hpp`, `..._MathematicalFunctions.hpp` | HIP's half types, casts and math |
| `core/src/setup/Kokkos_Setup_HIP.hpp:52-59` | native half/bf16, the host full-type switch at HIP 6.4 |
| `run_hip_mi250x.sh` | task 1 on the MI250X (Slurm) |
| `run_hip_full_after_b4b.sh` | R1: the full suite after B4b-HIP, compared per executable with job 6129090 |
| `run_sycl_aurora.sh` | the SYCL job script it follows |
| `tmp/claude_builds/complex_a6/ch2probe.cpp`, `ch3bench.cpp`, `ch6bench.cpp` | CH2 probe, CH3/CH6 benchmarks |
