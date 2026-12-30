#!/bin/bash
#SBATCH --job-name=tracker_numpy
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=tracker_numpy_%j.out

# Kotekan's Direct Beam Tracker against an independent NumPy beamformer (tools/tracker_against_numpy.py):
# the three gain_weight_mode values, with and without SEFD weights, both beamforming kernels,
# and the hot reload over REST. Synthetic window with a known source; writes only in
# $SCRATCH/data/tracker_numpy. Needs a built Kotekan (jobs/build_kotekan.sh).
# Usage (from trig-login01, in $SCRATCH/charts-mvdr):
#   sbatch --export=ALL,KOTEKAN_SRC=$SCRATCH/kotekan-wt/<worktree>,LABEL=<label> jobs/tracker_against_numpy.sh
# Exit code 1 if a case is not as expected; the table is in summary.txt of the output folder.
set -euo pipefail
SRC="${KOTEKAN_SRC:?set KOTEKAN_SRC to the Kotekan worktree with a built binary}"
LABEL="${LABEL:-next}"
PY="$SCRATCH/charts-mvdr/tools/tracker_against_numpy.py"
OUT="$SCRATCH/data/tracker_numpy/${LABEL}_${SLURM_JOB_ID}"
BIN="$SRC/build/kotekan/kotekan"

module load StdEnv/2023 gcc/12.3 cuda/12.6 boost hdf5
source "$SCRATCH/charts-utils/.venv/bin/activate"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export LD_LIBRARY_PATH="$SRC/build/external/n2k:$SRC/build/lib:$SRC/build/kotekan:${LD_LIBRARY_PATH:-}"
test -x "$BIN" && test -f "$PY"
mkdir -p "$(dirname "$OUT")"
ulimit -c 0   # one case must fail at start-up: no core file

python "$PY" prepare --src "$SRC" --out "$OUT"
git -C "$SRC" rev-parse --short=9 HEAD > "$OUT/kotekan_commit.txt"

cd "$SRC"   # kernel_path is relative to the repository root
while read -r c; do
    rc=0
    timeout 120 "$BIN" -c "$OUT/$c/config.yaml" -b 127.0.0.1:0 > "$OUT/$c/kotekan.log" 2>&1 < /dev/null || rc=$?
    n=$(find "$OUT/$c/beams" -name 'beams_*.bin' | wc -l)
    echo "$c: exit $rc, $n beam files"
    if [ "$n" -eq 0 ]; then grep -v "^ *$" "$OUT/$c/kotekan.log" | tail -n 6 | cut -c1-300; fi
done < "$OUT/cases.txt"

python "$PY" rest --src "$SRC" --out "$OUT" --bin "$BIN" || echo "REST run failed"
echo
rc=0
python "$PY" compare --out "$OUT" || rc=$?
echo "output in $OUT ($(du -sh "$OUT" | cut -f1))"
exit "$rc"
