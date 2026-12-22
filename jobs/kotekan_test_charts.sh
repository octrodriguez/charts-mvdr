#!/bin/bash
#SBATCH --job-name=kotekan_test_charts
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=kotekan_test_charts_%j.out

# Build and run Kotekan's test_charts suites on a Trillium GPU node and, optionally, the
# calibration-solver workflow test (test_charts/test_cal_solver_workflow.py).
# Usage (from trig-login01, in $SCRATCH/charts-mvdr):
#   sbatch --export=ALL,KOTEKAN_SRC=$SCRATCH/kotekan-wt/<worktree> jobs/kotekan_test_charts.sh
#   SUITES="test_phase1_gains_loader" sbatch --export=ALL,KOTEKAN_SRC=... jobs/kotekan_test_charts.sh
#   sbatch --dependency=afterok:<build job> --export=ALL,KOTEKAN_SRC=...,CAL_SOLVER=true \
#       jobs/kotekan_test_charts.sh
# SUITES: space-separated test_charts targets (default below, which needs kotekan#83 for
# test_tracker_sign_convention); "none" skips the suites. They are
# built in $KOTEKAN_SRC/build-tests with BUILD_TYPE (default Debug: -O2 with assert() active;
# Release defines NDEBUG), so the kotekan binary in build/ is not touched, and they run from the
# repository root (test_phase1_gains_loader reads charts/config/gains).
# CAL_SOLVER=true also runs the workflow test, which needs build/kotekan/kotekan
# (jobs/build_kotekan.sh) and REST port 12055 on the node.
# SUITE_TIMEOUT: seconds per suite or test (1800). Every suite runs even if an earlier one
# fails; the job exits non-zero if the build, any suite or the workflow test fails.
set -euo pipefail
SRC="${KOTEKAN_SRC:?set KOTEKAN_SRC to the Kotekan worktree to test}"
BUILD_TYPE="${BUILD_TYPE:-Debug}"
SUITES="${SUITES:-test_fast_slow_klt_suite test_phase1_gains_loader test_chained_mask_tracker_mvdr_suite test_beam_tracker_suite test_tracker_sign_convention test_stage7_traceability_suite}"
CAL_SOLVER="${CAL_SOLVER:-false}"
SUITE_TIMEOUT="${SUITE_TIMEOUT:-1800}"
case "$CAL_SOLVER" in
    true | false) ;;
    *) echo "CAL_SOLVER must be true or false, got '$CAL_SOLVER'" >&2; exit 2 ;;
esac

module load StdEnv/2023 gcc/12.3 cuda/12.6 cmake boost hdf5   # fail loudly if missing
source "$SCRATCH/charts-utils/.venv/bin/activate"              # python for cmake and the workflow test

echo "Testing $(git -C "$SRC" rev-parse --short HEAD) ($BUILD_TYPE) in $SRC on $(hostname)"
status=0

if [ "$SUITES" != "none" ]; then
    mkdir -p "$SRC/build-tests" && cd "$SRC/build-tests"
    cmake .. -DCMAKE_BUILD_TYPE="$BUILD_TYPE" -DUSE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="90" \
             -DUSE_NUMA=ON -DWERROR=OFF
    # shellcheck disable=SC2086  # SUITES is a list of make targets
    make -j"$SLURM_CPUS_PER_TASK" $SUITES

    # Same RPATH fix as jobs/build_kotekan.sh: drop /usr/lib64 so the CVMFS glibc is loaded.
    find "$SRC/build-tests/test_charts" -type f -perm -u+x | while read -r f; do
        rp=$(patchelf --print-rpath "$f" 2>/dev/null) || continue
        [ -z "$rp" ] && continue
        new=$(echo "$rp" | tr ':' '\n' | { grep -v -E '^(/usr/lib64|/lib64|)$' || true; } | paste -sd:)
        if [ "$new" != "$rp" ]; then
            patchelf --set-rpath "$new" "$f" && echo "RPATH fixed: $f"
        fi
    done

    cd "$SRC"
    for t in $SUITES; do
        echo "=== $t"
        rc=0
        timeout "$SUITE_TIMEOUT" "$SRC/build-tests/test_charts/$t" || rc=$?
        if [ "$rc" -eq 0 ]; then
            echo "RESULT $t PASS"
        else
            echo "RESULT $t FAIL (exit $rc)"
            status=1
        fi
    done
fi

if [ "$CAL_SOLVER" = "true" ]; then
    echo "=== test_cal_solver_workflow.py"
    if [ ! -x "$SRC/build/kotekan/kotekan" ]; then
        echo "RESULT test_cal_solver_workflow FAIL (no $SRC/build/kotekan/kotekan: run jobs/build_kotekan.sh first)"
        status=1
    else
        export LD_LIBRARY_PATH="$SRC/build/external/n2k:$SRC/build/lib:$SRC/build/kotekan:${LD_LIBRARY_PATH:-}"
        cd "$SRC"
        rc=0
        timeout "$SUITE_TIMEOUT" python test_charts/test_cal_solver_workflow.py || rc=$?
        if [ "$rc" -eq 0 ]; then
            echo "RESULT test_cal_solver_workflow PASS"
        else
            echo "RESULT test_cal_solver_workflow FAIL (exit $rc)"
            status=1
        fi
    fi
fi

exit "$status"
