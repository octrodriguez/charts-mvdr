#!/bin/bash
# Run one analysis beside a live Kotekan, and stop the analysis if the live Kotekan loses packets.
# Usage: bash jobs/run_watched.sh LOG COMMAND [ARGUMENTS]
# It watches the packet counters of every live Kotekan of other users, also of one that sends its beams to the network
# and writes no files. The analysis runs on idle CPU threads (at most THREADS, 4) with the lowest priority. It ends with
# the exit code of the command, with 2 if it did not start it, or with 3 if it had to stop it
# (packets lost, or counters that do not answer 3 times). It never touches the live
# Kotekan. The idle threads are chosen once, at the start. An idle thread can still disturb the capture (same PCIe or
# memory path as the network card): list those in AVOID_CPUS="16-18,30" or, once for each machine, in
# ~/.config/charts/avoid_cpus. It does not limit the memory: look at free -h first, or give a limit in the command, for example
#   bash jobs/run_watched.sh out.log systemd-run --user --scope -p MemoryMax=12G -- python scripts/...
set -u
trap '' HUP                                   # goes on if the SSH connection falls
[ $# -ge 2 ] || { echo "usage: run_watched.sh LOG COMMAND [ARGUMENTS]"; exit 2; }
# shellcheck source=jobs/watch_functions.sh
. "$(dirname "$0")/watch_functions.sh"
LOG=$1; shift
CHECK=${CHECK_SECONDS:-15}
if [ -e "$LOG" ]; then echo "STOP: $LOG exists, nothing was started"; exit 2; fi

describe_live
if ! FIRST=$(packet_counts); then echo "STOP: the counters cannot be read, nothing was started"; exit 2; fi
CPUS=$(idle_threads "${THREADS:-4}")
if [ "$(lost_since "$FIRST")" != 0 ]; then echo "STOP: the live Kotekan is losing packets now, nothing was started"; exit 2; fi
if [ -z "$CPUS" ]; then echo "STOP: no idle CPU threads, nothing was started"; exit 2; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

SECONDS=0
set -m                                        # the command gets its own process group
nice -n 19 ionice -c3 taskset -c "$CPUS" "$@" > "$LOG" 2>&1 < /dev/null &
JOB=$!
set +m
trap 'stop_job "$JOB"; echo "stopped by the user"; exit 130' INT TERM
echo "started $(date -u '+%F %H:%M:%S') UTC on CPU threads $CPUS, log $LOG"
watch_job "$JOB" "$FIRST" "$CHECK" || exit 3
wait "$JOB"; CODE=$?
echo "exit code $CODE after $((SECONDS / 60)) min $((SECONDS % 60)) s; packets lost by the live Kotekan: $(lost_since "$FIRST")"
exit $CODE
