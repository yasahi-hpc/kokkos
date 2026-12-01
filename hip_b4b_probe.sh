#!/bin/bash
#SBATCH --account=gen2224
#SBATCH --job-name=hip-b4b
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --time=0:20:00
#SBATCH --output=hip_b4b_probe.%j.out

# Task 4 of hip-tests.md (B4b-HIP), step 1: can half_t / bhalf_t be constexpr
# on HIP? A compile-only check of the premises with the real ROCm headers.
# Needs no GPU: run it on the login node (bash hip_b4b_probe.sh) or submit it.
#
# ROCm's __half and __hip_bfloat16 keep their value in a protected anonymous
# union, and clang rejects __builtin_bit_cast of a union in constant
# evaluation. The candidate way to read and write the bits at compile time:
#   write: the raw constructors __half(__half_raw), __hip_bfloat16(__hip_bfloat16_raw);
#   read:  a pointer to the protected union member, formed in a derived class
#          (&access::__x has type unsigned short __half::*), applied to any
#          __half: h.*ptr. Valid in a constant expression only if that member
#          is the active one, i.e. if the raw constructor initializes it.
# Each case below is a small file compiled with -fsyntax-only for the host and
# the device; "expect ok" or "expect error" says what the plan assumes.
#
# Output: hip_b4b_logs.<date or job>/ with summary.txt, each case's file and
# compiler output, and copies of amd_hip_fp16.h and amd_hip_bf16.h.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 2
set -u
set +u
module purge > /dev/null 2>&1
module load craype-x86-trento craype-accel-amd-gfx90a > /dev/null 2>&1
module load PrgEnv-amd > /dev/null 2>&1
set -u
CXX=$(command -v hipcc) || { echo "hipcc not found"; exit 2; }
if [ -z "${ROCM_PATH:-}" ]; then ROCM_PATH=$(hipconfig --rocmpath 2>/dev/null); fi
[ -n "${ROCM_PATH:-}" ] || ROCM_PATH=$(dirname "$(dirname "$(readlink -f "$CXX")")")
export ROCM_PATH
OUT=$PWD/hip_b4b_logs.${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT/cases"
exec > >(tee "$OUT/summary.txt") 2>&1

echo "ROCm: $ROCM_PATH ($(cat "$ROCM_PATH/.info/version" 2>/dev/null))"
echo "hipcc: $("$CXX" --version 2>&1 | grep -m1 -i 'clang version')"
for h in amd_hip_fp16.h amd_hip_bf16.h; do
  f=$(find "$ROCM_PATH/include" -name "$h" 2>/dev/null | head -1)
  [ -n "$f" ] && cp "$f" "$OUT/$h" && echo "copied $f"
done
echo "union members (fp16):"; grep -n -E 'union|_Float16 data|__x;|data;|struct __half|__half_raw' "$OUT/amd_hip_fp16.h" 2>/dev/null | head -30 | sed 's/^/  /'
echo "union members (bf16):"; grep -n -E 'union|__x;|data;|struct __hip_bfloat16|__hip_bfloat16_raw' "$OUT/amd_hip_bf16.h" 2>/dev/null | head -30 | sed 's/^/  /'

PRE='#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
struct half_access : __half {
  static constexpr unsigned short __half::*bits = &half_access::__x;
};
constexpr unsigned short half_bits(const __half& h) { return h.*half_access::bits; }
constexpr __half half_from_bits(unsigned short u) {
  __half_raw r{};
  r.x = u;
  return __half(r);
}
struct bhalf_access : __hip_bfloat16 {
  static constexpr unsigned short __hip_bfloat16::*bits = &bhalf_access::__x;
};
constexpr unsigned short bhalf_bits(const __hip_bfloat16& h) { return h.*bhalf_access::bits; }
constexpr __hip_bfloat16 bhalf_from_bits(unsigned short u) {
  __hip_bfloat16_raw r{};
  r.x = u;
  return __hip_bfloat16(r);
}'

pass=0; fail=0
case_() {  # case_ <name> <expect ok|error> <body>
  local name=$1 expect=$2 f=$OUT/cases/$1.cpp
  { echo "$PRE"; echo "$3"; } > "$f"
  local res=ok
  for pass_ in host device; do
    if ! "$CXX" -std=c++20 --offload-arch=gfx90a --offload-$pass_-only -fsyntax-only "$f" \
         > "$OUT/cases/$name.$pass_.log" 2>&1; then
      res=error
    fi
  done
  local mark="as expected"
  [ "$res" != "$expect" ] && mark="UNEXPECTED"
  printf '  %-34s %-6s (expect %-5s) %s\n' "$name" "$res" "$expect" "$mark"
  if [ "$res" = error ]; then
    grep -h -m2 -E 'error' "$OUT/cases/$name.host.log" "$OUT/cases/$name.device.log" | sort -u | head -2 | cut -c1-200 | sed 's/^/      /'
  fi
  [ "$mark" = "as expected" ] && pass=$((pass + 1)) || fail=$((fail + 1))
}

echo "===== Cases (hipcc -std=c++20 -fsyntax-only, host and device pass)"
case_ prelude_compiles ok ''
case_ half_raw_ctor_constexpr ok 'constexpr __half h = half_from_bits(0x3c00);'
case_ half_read_after_raw ok 'static_assert(half_bits(half_from_bits(0x3c00)) == 0x3c00);'
case_ half_copy_then_read ok 'constexpr __half h = half_from_bits(0xbc00); constexpr __half g = h; static_assert(half_bits(g) == 0xbc00);'
case_ half_in_struct ok 'struct W { __half v; }; constexpr W w{half_from_bits(0x7c00)}; static_assert(half_bits(w.v) == 0x7c00);'
case_ half_assign_in_constexpr ok 'constexpr unsigned short f() { __half a = half_from_bits(1); __half b = half_from_bits(2); a = b; return half_bits(a); } static_assert(f() == 2);'
case_ half_default_then_read error 'constexpr unsigned short f() { __half a{}; return half_bits(a); } static_assert(f() == 0);'
case_ half_bit_cast_read error 'static_assert(__builtin_bit_cast(unsigned short, half_from_bits(0x3c00)) == 0x3c00);'
case_ half_bit_cast_write error 'constexpr __half h = __builtin_bit_cast(__half, (unsigned short)0x3c00);'
case_ half_float_ctor_constexpr error 'constexpr __half h(1.5f);'
case_ bhalf_raw_ctor_constexpr ok 'constexpr __hip_bfloat16 h = bhalf_from_bits(0x3f80);'
case_ bhalf_read_after_raw ok 'static_assert(bhalf_bits(bhalf_from_bits(0x3f80)) == 0x3f80);'
case_ bhalf_copy_then_read ok 'constexpr __hip_bfloat16 h = bhalf_from_bits(0xbf80); constexpr __hip_bfloat16 g = h; static_assert(bhalf_bits(g) == 0xbf80);'
case_ bhalf_assign_in_constexpr ok 'constexpr unsigned short f() { __hip_bfloat16 a = bhalf_from_bits(1); __hip_bfloat16 b = bhalf_from_bits(2); a = b; return bhalf_bits(a); } static_assert(f() == 2);'
case_ bhalf_default_then_read error 'constexpr unsigned short f() { __hip_bfloat16 a{}; return bhalf_bits(a); } static_assert(f() == 0);'
case_ bhalf_bit_cast_read error 'static_assert(__builtin_bit_cast(unsigned short, bhalf_from_bits(0x3f80)) == 0x3f80);'
case_ bhalf_float_ctor_constexpr error 'constexpr __hip_bfloat16 h(1.5f);'
# At run time the accessor must read the same bits as a memcpy, also after a
# non-raw construction (only constant evaluation cares about the active member).
case_ runtime_read_after_float ok '__device__ __host__ unsigned short g(float x) { __half h(x); return half_bits(h); }'

echo "===== $pass as expected, $fail unexpected"
echo "files: $OUT"
