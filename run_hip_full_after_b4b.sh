#!/bin/bash
#SBATCH --account=gen2224
#SBATCH --job-name=hip-full-b4b
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=6:00:00
#SBATCH --output=run_hip_full_after_b4b.%j.out

# R1 of hip-tests.md: the complete core test suite on HIP again, after
# B4b-HIP (ecefa06aa), which changed every HIP cast and, on HIP, the half
# wrapper's default constructor. Task 3's full run (job 6129090, 7b6a7ca39)
# predates it.
#
# Runs run_hip_mi250x.sh with FULL=ON, BUILD_TYPE=Release, PROBES=OFF (each can
# be overridden with sbatch --export=ALL,NAME=value), then compares the number
# of passing gtest cases per test executable with that run:
#   REF_LOGS  the reference log directory (default: hip_logs.6129090 in the
#             submit directory; its ctest_LastTest.log is used)
# Expected: ctest 100% (58/58) and the same counts as job 6129090 for every
# executable (B4b-HIP adds no tests). Submit from the branch's checkout:
#   sbatch run_hip_full_after_b4b.sh
# Output: hip_logs.<job id>/ (as run_hip_mi250x.sh) and compare_with_ref.txt there.

cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 2
export FULL=${FULL:-ON}
export BUILD_TYPE=${BUILD_TYPE:-Release}
export PROBES=${PROBES:-OFF}
REF_LOGS=${REF_LOGS:-$PWD/hip_logs.6129090}

bash ./run_hip_mi250x.sh
status=$?

LOG_DIR=${KOKKOS_SRC:-$PWD}/hip_logs.${SLURM_JOB_ID:-local}
NEW=$LOG_DIR/ctest_LastTest.log
REF=$REF_LOGS/ctest_LastTest.log
echo "===== Comparison with the run before B4b-HIP ($REF_LOGS)"
if [ ! -f "$NEW" ]; then
  echo "  no $NEW (the full run did not finish); nothing to compare"
  exit 1
fi
if [ ! -f "$REF" ]; then
  echo "  no $REF; set REF_LOGS to the log directory of job 6129090"
  exit 1
fi
# Passing gtest cases per test executable: "<executable> <count>".
counts() {
  awk '/^[0-9]+\/[0-9]+ Testing:/ { t = $3 } /^\[  PASSED  \]/ { print t, $4 }' "$1" | sort
}
counts "$REF" > "$LOG_DIR/counts_ref.txt"
counts "$NEW" > "$LOG_DIR/counts_new.txt"
{
  echo "executable  before-B4b  after-B4b"
  join -a1 -a2 -e missing -o 0,1.2,2.2 "$LOG_DIR/counts_ref.txt" "$LOG_DIR/counts_new.txt" |
    awk '$2 != $3 { print "  DIFFERS: " $0; d++ } END { print "  " NR " executables, " d + 0 " differ" }'
} | tee "$LOG_DIR/compare_with_ref.txt"
grep -q ' 0 differ' "$LOG_DIR/compare_with_ref.txt" || status=1
exit $status
