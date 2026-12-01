#!/bin/bash
#SBATCH --account=gen2224
#SBATCH --job-name=hip-half
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=3:00:00
#SBATCH --output=run_hip_mi250x.%j.out

# Tasks 1-3 of hip-tests.md: validate the committed complex/half work on the HIP
# backend, where half_t / bhalf_t wrap ROCm's __half / __hip_bfloat16, on an
# MI250X (Kokkos_ARCH_AMD_GFX90A, one GCD).
#
# It configures Kokkos with hipcc (Cray PE, PrgEnv-amd), HIP + Serial, builds
# the test executables that hold the complex, half, numeric-trait and
# mathematical-function tests, prints the ROCm version and the half macros of
# both compilation passes, runs the tests and prints a summary.
#
# Submit from a checkout of refactor-complex (on a file system the compute
# nodes see, e.g. /lus/scratch/...):   sbatch run_hip_mi250x.sh
#
# Settings (sbatch --export=ALL,NAME=value ...):
#   KOKKOS_SRC   Kokkos source tree   (default: the submit directory)
#   BUILD_TYPE   CMake build type     (default: Debug; other types get a suffix)
#   BUILD_DIR    build directory      (default: $KOKKOS_SRC/build_hip_gfx90a[_<type>])
#   ARCH         Kokkos_ARCH_<ARCH>   (default: AMD_GFX90A)
#   CXX_FLAGS    CMAKE_CXX_FLAGS      (default: none, HIP clang's defaults)
#   JOBS         build parallelism    (default: number of CPUs)
#   RUN_TIMEOUT  seconds per test run (default: 1800; per test executable with FULL)
#   FULL         ON: also build every target and run every test with ctest
#                (task 3; Release recommended, and more time:
#                sbatch --time=6:00:00 --export=ALL,FULL=ON,BUILD_TYPE=Release,PROBES=OFF ...)
#   PROBES       OFF: skip the diagnostic probes of tasks 1-2 (device IR, the
#                sinh probe, the v_fma_mix reproducer, ROCm's conversions);
#                each can also be set alone (SINH_IR, SINH_PROBE, FMA_MIX_REPRO,
#                NATIVE_PROBE)
# Output: also saved as hip_logs.<job id>/job.out, with the build and test logs.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 2
set -uo pipefail

KOKKOS_SRC=${KOKKOS_SRC:-$PWD}
BUILD_TYPE=${BUILD_TYPE:-Debug}
BUILD_DIR=${BUILD_DIR:-$KOKKOS_SRC/build_hip_gfx90a$([ "$BUILD_TYPE" != Debug ] && echo "_${BUILD_TYPE,,}")}
ARCH=${ARCH:-AMD_GFX90A}
CXX_FLAGS=${CXX_FLAGS:-}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 16)}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
FULL=${FULL:-OFF}
PROBES=${PROBES:-ON}
JOBID=${SLURM_JOB_ID:-local.$(date +%Y%m%d-%H%M%S)}
LOG_DIR=$KOKKOS_SRC/hip_logs.$JOBID

die() { echo "ERROR: $*" >&2; exit 2; }
mkdir -p "$LOG_DIR" || die "cannot create $LOG_DIR"
exec > >(tee "$LOG_DIR/job.out") 2>&1

set +u  # the module scripts may read unset variables
module purge
module load craype-x86-trento craype-accel-amd-gfx90a
module load PrgEnv-amd
module load cmake/3.27.9
set -u
CXX=$(command -v hipcc) || die "hipcc not found"
[ -f "$KOKKOS_SRC/core/src/Kokkos_Complex.hpp" ] || die "KOKKOS_SRC=$KOKKOS_SRC is not a Kokkos source tree"
# ROCm: the one of the amd module (its hipcc), not /opt/rocm, which moved to
# 7.1.1 while amd/6.4.3 stayed (as in the distributed-FFT mi250x_common.sh).
# ROCM_PATH, if set before, wins. Exported, so CMake and hipcc agree.
if [ -z "${ROCM_PATH:-}" ]; then
  ROCM_PATH=$(hipconfig --rocmpath 2>/dev/null)
fi
if [ -z "${ROCM_PATH:-}" ]; then
  ROCM_PATH=$(dirname "$(dirname "$(readlink -f "$CXX")")")
fi
[ -d "$ROCM_PATH" ] || die "ROCm not found (ROCM_PATH=$ROCM_PATH)"
export ROCM_PATH
ROCM=$ROCM_PATH

# Each result also goes to steps.txt at once, so a job that is killed keeps them.
declare -a STEP_NAMES STEP_RESULTS
record() {
  STEP_NAMES+=("$1"); STEP_RESULTS+=("$2")
  printf '  %-58s %s\n' "$1" "$2" >> "$LOG_DIR/steps.txt"
}
space() { df -h "$LOG_DIR" 2>/dev/null | tail -1 | sed 's/^/  /'; }

echo "===== Environment"
echo "date:     $(date -Is)"
echo "job:      $JOBID on $(hostname)"
echo "source:   $KOKKOS_SRC ($(git -C "$KOKKOS_SRC" rev-parse --short HEAD 2>/dev/null) on $(git -C "$KOKKOS_SRC" branch --show-current 2>/dev/null))"
echo "rocm:     $ROCM, $(cat "$ROCM/.info/version" 2>/dev/null || echo 'version file not found')"
echo "compiler: $CXX: $("$CXX" --version 2>&1 | grep -m1 -i 'version')"
echo "cmake:    $(cmake --version | head -1)"
echo "build:    $BUILD_DIR ($BUILD_TYPE, Kokkos_ARCH_$ARCH, CMAKE_CXX_FLAGS=${CXX_FLAGS:-<none>})"
echo "logs:     $LOG_DIR"
echo "space:"; space
echo "===== GPUs"
(rocm-smi --showproductname 2>&1 || rocminfo 2>&1 | grep -m4 -E 'Marketing|gfx') | grep -v '^$' | head -12
module list 2>&1 | sed 's/^/  /'

echo "===== Configure"
cmake -S "$KOKKOS_SRC" -B "$BUILD_DIR" \
  -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DKokkos_ENABLE_HIP=ON \
  -DKokkos_ENABLE_SERIAL=ON \
  -DKokkos_ARCH_"$ARCH"=ON \
  -DKokkos_ENABLE_TESTS=ON \
  ${CXX_FLAGS:+-DCMAKE_CXX_FLAGS="$CXX_FLAGS"} \
  > "$LOG_DIR/configure.log" 2>&1
rc=$?
if [ $rc != 0 ]; then
  tail -30 "$LOG_DIR/configure.log"
  record configure "FAILED (see $LOG_DIR/configure.log)"
else
  record configure ok
fi

if [ $rc = 0 ]; then
  # The half macros as the tests see them, in the host and the device pass.
  echo "===== Kokkos half configuration (as seen by the tests)"
  F=$BUILD_DIR/core/unit_test/CMakeFiles/Kokkos_CoreUnitTest_Default.dir/flags.make
  FLAGS="$(grep '^CXX_DEFINES' "$F" | cut -d= -f2-) $(grep '^CXX_INCLUDES' "$F" | cut -d= -f2-) $(grep '^CXX_FLAGS' "$F" | cut -d= -f2-)"
  cat > "$LOG_DIR/half_probe.cpp" <<'EOF'
#include <Kokkos_Core.hpp>
PROBE_HIP_VERSION=HIP_VERSION_MAJOR.HIP_VERSION_MINOR.HIP_VERSION_PATCH
#ifdef KOKKOS_HAS_NATIVE_HALF_TYPE
PROBE_NATIVE_HALF=1
#else
PROBE_NATIVE_HALF=0
#endif
#ifdef KOKKOS_HAS_NATIVE_BHALF_TYPE
PROBE_NATIVE_BHALF=1
#else
PROBE_NATIVE_BHALF=0
#endif
#ifdef KOKKOS_IMPL_HALF_IS_CONSTEXPR
PROBE_HALF_IS_CONSTEXPR=1
#else
PROBE_HALF_IS_CONSTEXPR=0
#endif
#ifdef KOKKOS_HALF_IS_FULL_TYPE_ON_ARCH
PROBE_HALF_FULL_TYPE=1
#else
PROBE_HALF_FULL_TYPE=0
#endif
PROBE_HALF_T_IS_FLOAT=KOKKOS_HALF_T_IS_FLOAT
PROBE_BHALF_T_IS_FLOAT=KOKKOS_BHALF_T_IS_FLOAT
EOF
  # Preprocess each pass on its own (-E with both passes at once fails). The
  # flags are written for a shell (make passes them to /bin/sh), so use eval.
  for pass in host device; do
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS --offload-$pass-only -E -P \"\$LOG_DIR/half_probe.cpp\"" \
      > "$LOG_DIR/half_probe_$pass.out" 2>&1)
    echo "  $pass pass:"
    grep '^PROBE_' "$LOG_DIR/half_probe_$pass.out" | sed 's/^PROBE_/    /'
    grep -q '^PROBE_' "$LOG_DIR/half_probe_$pass.out" ||
      { echo "    probe failed:"; grep -m5 error "$LOG_DIR/half_probe_$pass.out"; }
  done
  echo "  (expected: NATIVE_HALF=1, NATIVE_BHALF=1, HALF_IS_CONSTEXPR=1 (B4b-HIP), HALF_T_IS_FLOAT=false,"
  echo "   BHALF_T_IS_FLOAT=false; HALF_FULL_TYPE=1 in the device pass, and in the host pass"
  echo "   only for HIP >= 6.4)"

  # The device code of sinh(complex<half_t>) (hip-tests.md: on the device the
  # library call returns (sinh 0.75, +0) for 0.75 - 0i, while its half branch
  # written out keeps -0). Compile three functions for the device only, at
  # -O0, and print whom each calls. SINH_IR=OFF skips it.
  if [ "${SINH_IR:-$PROBES}" = ON ]; then
    echo "===== Device IR of sinh(complex<half_t>)"
    cat > "$LOG_DIR/sinh_ir.cpp" <<'EOF'
#include <Kokkos_Core.hpp>
using CH = Kokkos::complex<Kokkos::Experimental::half_t>;
// Kernels, so that the optimized device code keeps them (device functions no
// kernel uses are dropped at -O3 without relocatable device code).
__global__ void ir_library(const CH* x, CH* y) { *y = Kokkos::sinh(*x); }
__global__ void ir_expression(const CH* x, CH* y) {
  *y = CH(Kokkos::sinh(Kokkos::complex<float>(*x)));
}
__global__ void ir_cosh(const CH* x, CH* y) { *y = Kokkos::cosh(*x); }
EOF
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS -O0 --offload-device-only -S -emit-llvm \"\$LOG_DIR/sinh_ir.cpp\" -o \"\$LOG_DIR/sinh_ir.ll\"" \
      > "$LOG_DIR/sinh_ir.log" 2>&1)
    FILT=$(command -v llvm-cxxfilt || echo "$ROCM_PATH/llvm/bin/llvm-cxxfilt")
    if [ -s "$LOG_DIR/sinh_ir.ll" ]; then
      # Each defined function and the functions it calls (demangled).
      awk '/^define/ { f = $0; sub(/^[^@]*@/, "", f); sub(/\(.*/, "", f); print "DEFINE " f }
           /call / && match($0, /@[A-Za-z0-9_.$]+/) { print "  CALL " substr($0, RSTART + 1, RLENGTH - 1) }' \
        "$LOG_DIR/sinh_ir.ll" | "$FILT" > "$LOG_DIR/sinh_ir_calls.txt"
      echo "  functions defined: $(grep -c '^DEFINE' "$LOG_DIR/sinh_ir_calls.txt")"
      # Caller -> callee, for the three entry points and the complex sinh/cosh.
      awk '/^DEFINE/ { f = substr($0, 8) } /^  CALL/ { print f " -> " substr($0, 8) }' \
        "$LOG_DIR/sinh_ir_calls.txt" | grep -E 'ir_(library|expression|cosh)|::sinh|::cosh' |
        grep -v 'llvm\.' | sort -u | cut -c1-260 | head -60
      echo "  (all: $LOG_DIR/sinh_ir_calls.txt, IR: $LOG_DIR/sinh_ir.ll)"
    else
      echo "  device IR not produced:"; grep -m5 -E 'error|warning' "$LOG_DIR/sinh_ir.log"
    fi
    # The optimization the tests' device code really gets: the -O options of
    # the device compilation (cc1) with the tests' flags, no -O added. Then
    # the IR at that level, sinh_ir_opt.ll (the -O0 IR above is identical for
    # the call and the expression; job 6117730).
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS --offload-device-only -### -c \"\$LOG_DIR/sinh_ir.cpp\" -o /dev/null" \
      > "$LOG_DIR/sinh_ir_driver.log" 2>&1)
    echo "  device cc1 options: $(grep -m1 -- '-cc1' "$LOG_DIR/sinh_ir_driver.log" | grep -o -E ' "-O[0-9sz]*"| "-g[^ ]*"| "-f[a-z-]*math[a-z-]*"| "-ffp-contract=[a-z]*"| "-fno-signed-zeros"' | tr -d '"' | tr '\n' ' ')"
    echo "  tests' CXX_FLAGS: $(grep '^CXX_FLAGS' "$F" | cut -d= -f2-)"
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS --offload-device-only -S -emit-llvm \"\$LOG_DIR/sinh_ir.cpp\" -o \"\$LOG_DIR/sinh_ir_opt.ll\"" \
      > "$LOG_DIR/sinh_ir_opt.log" 2>&1)
    if [ -s "$LOG_DIR/sinh_ir_opt.ll" ]; then
      echo "  optimized IR: $LOG_DIR/sinh_ir_opt.ll ($(grep -c '^define' "$LOG_DIR/sinh_ir_opt.ll") functions)"
    else
      echo "  optimized IR not produced:"; grep -m5 -E 'error|warning' "$LOG_DIR/sinh_ir_opt.log"
    fi
  fi
fi

# The executables: complex in <B>_SmokeTest, numeric traits and mathematical
# functions in Serial1 and HIP (every HIP test), half in Default (default
# execution space HIP).
TESTS="Serial_SmokeTest Serial1 HIP_SmokeTest HIP Default"
if [ $rc = 0 ]; then
  for t in kokkoscore $(for t in $TESTS; do echo Kokkos_CoreUnitTest_$t; done); do
    echo "===== Build $t"
    cmake --build "$BUILD_DIR" -j "$JOBS" --target "$t" > "$LOG_DIR/build_$t.log" 2>&1
    brc=$?
    nwarn=$(grep -c 'warning:' "$LOG_DIR/build_$t.log")
    if [ $brc = 0 ]; then
      record "build $t" "ok ($nwarn warnings)"
    else
      record "build $t" "FAILED (see $LOG_DIR/build_$t.log)"
      grep -m10 -E 'error' "$LOG_DIR/build_$t.log"
    fi
    [ "$nwarn" -gt 0 ] && grep 'warning:' "$LOG_DIR/build_$t.log" | sed 's/.*warning: //' | sort | uniq -c | sort -rn | head -10
  done
fi

# A standalone run of sinh(complex<half_t>(0.75, -0)) on the device (hip-tests.md):
# inlined, through a noinline function, the packed return of complex<half_t>
# alone, and cosh. Kokkos headers only (no Kokkos runtime), linked with
# kokkoscore. SINH_PROBE=OFF skips it.
if [ $rc = 0 ] && [ "${SINH_PROBE:-$PROBES}" = ON ] && [ -f "$BUILD_DIR/core/src/libkokkoscore.a" ]; then
  echo "===== Standalone run: sinh(complex<half_t>(0.75, -0)) on the device"
  cat > "$LOG_DIR/sinh_probe.cpp" <<'EOF'
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cstdint>
using H  = Kokkos::Experimental::half_t;
using CH = Kokkos::complex<H>;
__device__ __attribute__((noinline)) CH call_sinh(const CH& x) { return Kokkos::sinh(x); }
__device__ __attribute__((noinline)) CH call_cosh(const CH& x) { return Kokkos::cosh(x); }
__device__ __attribute__((noinline)) CH make(H re, H im) { return CH(re, im); }
__global__ void k_inline(const CH* x, CH* y) { *y = Kokkos::sinh(*x); }
__global__ void k_noinline(const CH* x, CH* y) { *y = call_sinh(*x); }
__global__ void k_return(const CH* x, CH* y) { *y = make(x->real(), x->imag()); }
__global__ void k_cosh(const CH* x, CH* y) { *y = call_cosh(*x); }
int main() {
  CH h_x(H(0.75f), Kokkos::bit_cast<H>(std::uint16_t(0x8000)));
  CH *d_x, *d_y;
  if (hipMalloc(&d_x, sizeof(CH)) != hipSuccess || hipMalloc(&d_y, sizeof(CH)) != hipSuccess) return 2;
  hipMemcpy(d_x, &h_x, sizeof(CH), hipMemcpyHostToDevice);
  void (*kernels[4])(const CH*, CH*) = {k_inline, k_noinline, k_return, k_cosh};
  const char* names[4] = {"sinh inlined", "sinh noinline", "packed return only", "cosh noinline"};
  const unsigned expect[4] = {0x8000u, 0x8000u, 0x8000u, 0x8000u};
  int bad = 0;
  for (int k = 0; k < 4; ++k) {
    hipLaunchKernelGGL(kernels[k], dim3(1), dim3(1), 0, 0, d_x, d_y);
    CH h_y;
    hipMemcpy(&h_y, d_y, sizeof(CH), hipMemcpyDeviceToHost);
    const unsigned re = Kokkos::bit_cast<std::uint16_t>(h_y.real());
    const unsigned im = Kokkos::bit_cast<std::uint16_t>(h_y.imag());
    std::printf("  %-20s real %04x imag %04x%s\n", names[k], re, im, im == expect[k] ? "" : "  <- sign of zero lost");
    bad += im != expect[k];
  }
  return bad;
}
EOF
  (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS \"\$LOG_DIR/sinh_probe.cpp\" -o \"\$LOG_DIR/sinh_probe\" -x none core/src/libkokkoscore.a -ldl" \
    > "$LOG_DIR/sinh_probe_build.log" 2>&1)
  if [ -x "$LOG_DIR/sinh_probe" ]; then
    "$LOG_DIR/sinh_probe"; prc=$?
    record "standalone sinh(-0) probe" "$([ $prc = 0 ] && echo 'ok (all -0)' || echo "sign lost in $prc of 4 (see job.out)")"
    # The device assembly of the noinline functions, to see the packed return.
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS --offload-device-only -S \"\$LOG_DIR/sinh_probe.cpp\" -o \"\$LOG_DIR/sinh_probe.s\"" \
      > /dev/null 2>&1)
  else
    record "standalone sinh(-0) probe" "NOT BUILT (see $LOG_DIR/sinh_probe_build.log)"
    grep -m5 -E 'error' "$LOG_DIR/sinh_probe_build.log"
  fi
  # The optimized device IR of the real test file (TestHIP_Complex.cpp, with
  # HIP_SmokeTest's flags): is Kokkos::sinh<half_t> a function of its own
  # there, and how does it return? Its definition goes to sinh_tu_func.ll.
  echo "===== Device IR of TestHIP_Complex.cpp: Kokkos::sinh<half_t>"
  TU=$(find "$BUILD_DIR/core/unit_test" "$KOKKOS_SRC/core/unit_test" -name TestHIP_Complex.cpp 2>/dev/null | head -1)
  FS=$BUILD_DIR/core/unit_test/CMakeFiles/Kokkos_CoreUnitTest_HIP_SmokeTest.dir/flags.make
  if [ -n "$TU" ] && [ -f "$FS" ]; then
    FLAGS_S="$(grep '^CXX_DEFINES' "$FS" | cut -d= -f2-) $(grep '^CXX_INCLUDES' "$FS" | cut -d= -f2-) $(grep '^CXX_FLAGS' "$FS" | cut -d= -f2-)"
    (cd "$BUILD_DIR" && eval "\"\$CXX\" $FLAGS_S --offload-device-only -S -emit-llvm \"\$TU\" -o \"\$LOG_DIR/sinh_tu.ll\"" \
      > "$LOG_DIR/sinh_tu.log" 2>&1)
    if [ -s "$LOG_DIR/sinh_tu.ll" ]; then
      SINH_H='_ZN6Kokkos4sinhINS_12Experimental4Impl22floating_point_wrapperI6__halfEEEENS_7complexIT_EERKS8_'
      echo "  file: $TU"
      echo "  definitions of sinh<half_t>: $(grep -c "^define.*@$SINH_H(" "$LOG_DIR/sinh_tu.ll"), calls to it: $(grep -c "call .*@$SINH_H(" "$LOG_DIR/sinh_tu.ll")"
      awk -v f="@$SINH_H(" 'index($0, "define") == 1 && index($0, f) { on = 1 } on { print } on && /^}/ { exit }' \
        "$LOG_DIR/sinh_tu.ll" > "$LOG_DIR/sinh_tu_func.ll"
      echo "  its definition: $(grep -m1 '^define' "$LOG_DIR/sinh_tu_func.ll" | cut -c1-160)"
      echo "  ($(wc -l < "$LOG_DIR/sinh_tu_func.ll") lines in $LOG_DIR/sinh_tu_func.ll; the whole IR in sinh_tu.ll)"
    else
      echo "  not produced:"; grep -m5 -E 'error' "$LOG_DIR/sinh_tu.log"
    fi
  else
    echo "  TestHIP_Complex.cpp or HIP_SmokeTest flags not found"
  fi
fi

# A minimal reproducer without Kokkos (hip-tests.md): the AMDGPU back end turns
# fptrunc(fmul(a, b)) into v_fma_mixlo_f16 a, b, 0, whose +0 addend turns a -0
# product into +0. Compiled with plain hipcc -O3 for each ROCm given in
# REPRO_ROCMS (default: this job's, and /opt/rocm if it differs).
if [ "${FMA_MIX_REPRO:-$PROBES}" = ON ]; then
  echo "===== Minimal reproducer: fptrunc(a * b) to half with a * b = -0"
  cat > "$LOG_DIR/fma_mix_repro.hip" <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
// y[0]: the half of x[0] * x[1] (high 16 bits) packed with the half of x[2]
// (low 16 bits), as Kokkos stores a complex<half_t>; y[1]: the half of
// x[0] * x[1] alone. With x = {1, -0, 0.75} both must have the sign bit set.
__global__ void packed(const float* x, unsigned* y) {
  const _Float16 p = static_cast<_Float16>(x[0] * x[1]);
  const _Float16 r = static_cast<_Float16>(x[2]);
  unsigned short pb, rb;
  __builtin_memcpy(&pb, &p, 2);
  __builtin_memcpy(&rb, &r, 2);
  y[0] = (unsigned(pb) << 16) | rb;
}
__global__ void alone(const float* x, unsigned short* y) {
  const _Float16 p = static_cast<_Float16>(x[0] * x[1]);
  __builtin_memcpy(y, &p, 2);
}
int main() {
  const float h_x[3] = {1.0f, -0.0f, 0.75f};
  float* d_x; unsigned* d_y; unsigned short* d_z;
  if (hipMalloc(&d_x, sizeof h_x) || hipMalloc(&d_y, 4) || hipMalloc(&d_z, 2)) return 2;
  hipMemcpy(d_x, h_x, sizeof h_x, hipMemcpyHostToDevice);
  hipLaunchKernelGGL(packed, dim3(1), dim3(1), 0, 0, d_x, d_y);
  hipLaunchKernelGGL(alone, dim3(1), dim3(1), 0, 0, d_x, d_z);
  unsigned y; unsigned short z;
  hipMemcpy(&y, d_y, 4, hipMemcpyDeviceToHost);
  hipMemcpy(&z, d_z, 2, hipMemcpyDeviceToHost);
  std::printf("    packed: %08x (expect 80003a00)%s\n", y, y == 0x80003a00u ? "" : "  <- WRONG");
  std::printf("    alone:  %04x (expect 8000)%s\n", z, z == 0x8000u ? "" : "  <- WRONG");
  return (y != 0x80003a00u) + (z != 0x8000u);
}
EOF
  REPRO_ROCMS=${REPRO_ROCMS:-$ROCM_PATH $( [ "$(readlink -f /opt/rocm)" != "$(readlink -f "$ROCM_PATH")" ] && echo /opt/rocm)}
  for R in $REPRO_ROCMS; do
    tag=$(basename "$(readlink -f "$R")")
    echo "  ROCm $R ($(cat "$R/.info/version" 2>/dev/null)):"
    # hipcc finds its clang and runtime through ROCM_PATH (exported above for
    # the module's ROCm), so point it at this ROCm; otherwise every hipcc
    # uses the module's clang (job 6121523: the "7.1.1" build was roc-6.4.3).
    RENV="ROCM_PATH=$R HIP_PATH=$R HIP_CLANG_PATH=$R/llvm/bin LD_LIBRARY_PATH=$R/lib:${LD_LIBRARY_PATH:-}"
    if env $RENV "$R/bin/hipcc" -O3 --offload-arch=gfx90a "$LOG_DIR/fma_mix_repro.hip" -o "$LOG_DIR/fma_mix_repro_$tag" \
         > "$LOG_DIR/fma_mix_repro_$tag.log" 2>&1; then
      env $RENV "$LOG_DIR/fma_mix_repro_$tag"; rrc=$?
      env $RENV "$R/bin/hipcc" -O3 --offload-arch=gfx90a --offload-device-only -S "$LOG_DIR/fma_mix_repro.hip" \
        -o "$LOG_DIR/fma_mix_repro_$tag.s" > /dev/null 2>&1
      echo "    compiler: $(grep -m1 '\.ident' "$LOG_DIR/fma_mix_repro_$tag.s" | sed 's/.*"\(.*\)"/\1/')"
      echo "    v_fma_mix* / v_mad_mix* in the device code: $(grep -c -E 'v_(fma|mad)_mix' "$LOG_DIR/fma_mix_repro_$tag.s" 2>/dev/null)"
      grep -E 'v_(fma|mad)_mix' "$LOG_DIR/fma_mix_repro_$tag.s" 2>/dev/null | sed 's/^\s*/      /' | head -4
      record "minimal reproducer ($tag)" "$([ $rrc = 0 ] && echo 'ok (-0 kept)' || echo "sign lost in $rrc of 2")"
    else
      record "minimal reproducer ($tag)" "NOT BUILT (see $LOG_DIR/fma_mix_repro_$tag.log)"
      grep -m3 error "$LOG_DIR/fma_mix_repro_$tag.log"
    fi
  done
fi

# ROCm's own conversions that Kokkos used for half_t(double) and bhalf_t from
# double and wide integers (hip-tests.md, task 2), on the host and the device,
# without Kokkos: does each round once, to nearest even? NATIVE_PROBE=OFF skips.
if [ "${NATIVE_PROBE:-$PROBES}" = ON ]; then
  echo "===== ROCm conversions (no Kokkos): rounding once?"
  cat > "$LOG_DIR/native_conv.hip" <<'EOF'
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstring>
// Each case is just above a midpoint (or a tie after rounding through float or
// double), so one rounding goes up and two go down.
__host__ __device__ void convert(unsigned short* r) {
  const double d16 = 0x1.0000000000001p-25;   // half: 2^-24 = 0x0001
  const double d8  = 0x1.0000000000001p-134;  // bf16: 2^-133 = 0x0001
  const int i      = (1 << 30) + (1 << 22) + 1;                  // bf16 0x4e81
  const long long l = (1ll << 62) + (1ll << 54) + 1;             // bf16 0x5e81
  __half h = __float2half(static_cast<float>(d16));   // Kokkos's half_t(double)
  __hip_bfloat16 b1(d8);                               // Kokkos's bhalf_t(double)
  __hip_bfloat16 b2(i);                                // Kokkos's bhalf_t(int)
  __hip_bfloat16 b3(static_cast<double>(l));           // Kokkos's bhalf_t(long long)
  std::memcpy(&r[0], &h, 2);
  std::memcpy(&r[1], &b1, 2);
  std::memcpy(&r[2], &b2, 2);
  std::memcpy(&r[3], &b3, 2);
}
__global__ void k(unsigned short* r) { convert(r); }
int main() {
  const char* names[4] = {"half(float(2^-25 (1+2^-52)))", "bf16(double 2^-134 (1+2^-52))",
                          "bf16(int 2^30+2^22+1)", "bf16(double(2^62+2^54+1))"};
  const unsigned short expect[4] = {0x0001, 0x0001, 0x4e81, 0x5e81};
  unsigned short host[4], dev[4], *d;
  convert(host);
  if (hipMalloc(&d, sizeof dev)) return 2;
  hipLaunchKernelGGL(k, dim3(1), dim3(1), 0, 0, d);
  hipMemcpy(dev, d, sizeof dev, hipMemcpyDeviceToHost);
  int bad = 0;
  for (int c = 0; c < 4; ++c) {
    std::printf("    %-32s host %04x device %04x (once: %04x)%s\n", names[c], host[c], dev[c],
                expect[c], host[c] == expect[c] && dev[c] == expect[c] ? "" : "  <- rounds twice");
    bad += (host[c] != expect[c]) + (dev[c] != expect[c]);
  }
  return bad;
}
EOF
  if "$CXX" -O3 --offload-arch=gfx90a "$LOG_DIR/native_conv.hip" -o "$LOG_DIR/native_conv" \
       > "$LOG_DIR/native_conv.log" 2>&1; then
    "$LOG_DIR/native_conv"; nrc=$?
    record "ROCm conversions (no Kokkos)" "$([ $nrc = 0 ] && echo 'all round once' || echo "$nrc of 8 round twice (expected before task 2's fix)")"
  else
    record "ROCm conversions (no Kokkos)" "NOT BUILT (see $LOG_DIR/native_conv.log)"
    grep -m5 error "$LOG_DIR/native_conv.log"
  fi
fi

run_test() {  # run_test <executable suffix> <filter>
  local exe=$BUILD_DIR/core/unit_test/Kokkos_CoreUnitTest_$1 name="run $1 $2"
  if [ ! -x "$exe" ]; then
    record "$name" "NOT RUN (not built)"
    return
  fi
  echo "===== Run $1 $2"
  local log="$LOG_DIR/run_$1_$(echo "$2" | tr -c 'A-Za-z0-9' _).log"
  # Line-buffered, so a crash keeps the output; killed after RUN_TIMEOUT.
  echo "  start $(date +%T)"
  timeout -k 60 "$RUN_TIMEOUT" stdbuf -oL -eL "$exe" ${2:+--gtest_filter="$2"} > "$log" 2>&1
  local trc=$?
  echo "  end   $(date +%T), exit $trc$([ $trc = 124 ] && echo ' (timeout)')"
  [ -s "$log" ] || { echo "  empty log: no output was written (file system full?)"; space; }
  grep -E '^\[ *(FAILED|PASSED) *\]|Failure|Expected|Which is|actual|first failing' "$log" | sort -u | head -30
  local nskip
  nskip=$(grep -cE '^\[ *SKIPPED *\] [^ ]+ \(' "$log")
  record "$name" "$( [ $trc = 0 ] && grep -m1 'PASSED' "$log" | sed 's/.*PASSED *\] *//' || echo "FAILED (exit $trc, last started: $(grep '^\[ RUN' "$log" | tail -1 | sed 's/.*\] *//'), see $log)")$([ "$nskip" -gt 0 ] && echo " ($nskip skipped)")"
}
run_test Serial_SmokeTest '*complex*:*atomic*'
run_test HIP_SmokeTest '*complex*:*atomic*'
run_test Serial1 '*numeric_traits*'
run_test HIP '*numeric_traits*'
run_test Default '*half*'
# The SYCL lesson (signed zeros of the device math library): the mathematical
# functions, on Serial and HIP.
run_test Serial1 '*mathematical_functions*'
run_test HIP '*mathematical_functions*'

# Task 3: every target, every test (ctest: one timeout per test executable, a
# crash fails only that test). The ctest log and the failing tests' output are
# kept in the log directory.
if [ $rc = 0 ] && [ "$FULL" = ON ]; then
  echo "===== Build all targets"
  cmake --build "$BUILD_DIR" -j "$JOBS" > "$LOG_DIR/build_all.log" 2>&1
  brc=$?
  nwarn=$(grep -c 'warning:' "$LOG_DIR/build_all.log")
  if [ $brc = 0 ]; then
    record "build all" "ok ($nwarn warnings)"
  else
    record "build all" "FAILED (see $LOG_DIR/build_all.log)"
    grep -m10 -E 'error' "$LOG_DIR/build_all.log"
  fi
  [ "$nwarn" -gt 0 ] && grep 'warning:' "$LOG_DIR/build_all.log" | sed 's/.*warning: //' | sort | uniq -c | sort -rn | head -10
  echo "===== ctest (all tests, timeout $RUN_TIMEOUT s each)"
  echo "  start $(date +%T)"
  (cd "$BUILD_DIR" && ctest --timeout "$RUN_TIMEOUT" --output-on-failure \
     --output-junit "$LOG_DIR/ctest.xml" > "$LOG_DIR/ctest.log" 2>&1)
  crc=$?
  echo "  end   $(date +%T), exit $crc"
  grep -E 'tests passed|tests failed out of|Total Test time' "$LOG_DIR/ctest.log" | sed 's/^/  /'
  sed -n '/The following tests FAILED/,$p' "$LOG_DIR/ctest.log" | sed 's/^/  /' | head -40
  cp "$BUILD_DIR/Testing/Temporary/LastTest.log" "$LOG_DIR/ctest_LastTest.log" 2>/dev/null
  # The failing gtest cases, per executable.
  grep -E '^\[  FAILED  \] [A-Za-z_0-9]+\.[A-Za-z_0-9/]+ \(' "$LOG_DIR/ctest.log" | sed 's/ (.*//' | sort -u | sed 's/^/  /' | head -60
  summary_line=$(grep -m1 -E 'tests passed' "$LOG_DIR/ctest.log")
  record "ctest (all tests)" "$([ $crc = 0 ] && echo "ok: ${summary_line:-?}" || echo "FAILED: ${summary_line:-exit $crc} (see $LOG_DIR/ctest.log)")"
fi

echo "===== Space at the end"
space
echo "===== Summary"
status=0
for i in "${!STEP_NAMES[@]}"; do
  printf '  %-58s %s\n' "${STEP_NAMES[$i]}" "${STEP_RESULTS[$i]}"
  case "${STEP_RESULTS[$i]}" in FAILED*|NOT*) status=1 ;; ok*|*tests*) ;; *) status=1 ;; esac
done
echo "expected: complex/atomic 28 (Serial and HIP); numeric_traits 14 + 1 skipped;"
echo "          half 18: 16 + 2 skipped (the std-only *_io_vs_std; *_constexpr_path_*"
echo "          now run on HIP too); mathematical_functions: all pass;"
echo "          ROCm conversions (no Kokkos): some round twice (what task 2 avoids)"
[ "$FULL" = ON ] && echo "          FULL: ctest 100% (compare a failure with the base a360acf37, hip-tests.md task 3)"
echo "logs: $LOG_DIR (job output: $LOG_DIR/job.out)"
exit $status
