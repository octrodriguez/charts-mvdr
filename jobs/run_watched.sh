#!/bin/bash
# Run one analysis beside a live Kotekan, and stop the analysis if the live Kotekan loses packets.
# Usage: bash jobs/run_watched.sh LOG COMMAND [ARGUMENTS]
# It watches the packet counters of every live Kotekan of other users, also of one that sends its beams to the network
# and writes no files. The analysis runs on idle CPU threads (at most THREADS, 4) with the lowest priority. It ends with
# the exit code of the command, with 2 if it did not start it, or with 3 if it had to stop it. It never touches the live
# Kotekan. It does not limit the memory: look at free -h first, or give a limit in the command, for example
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
FIRST=$(lost_packets)
CPUS=$(idle_threads "${THREADS:-4}")
if [ -z "$FIRST" ]; then echo "STOP: the counters cannot be read, nothing was started"; exit 2; fi
if [ "$(lost_packets)" != "$FIRST" ]; then echo "STOP: the live Kotekan is losing packets now, nothing was started"; exit 2; fi
if [ -z "$CPUS" ]; then echo "STOP: no idle CPU threads, nothing was started"; exit 2; fi

SECONDS=0
set -m                                        # the command gets its own process group
nice -n 19 ionice -c3 taskset -c "$CPUS" "$@" > "$LOG" 2>&1 < /dev/null &
JOB=$!
set +m
trap 'kill -- -$JOB 2> /dev/null; echo "stopped by the user"; exit 130' INT TERM
echo "started $(date -u '+%F %H:%M:%S') UTC on CPU threads $CPUS, log $LOG (one dot per check)"
while kill -0 "$JOB" 2> /dev/null; do
  for ((i = 0; i < CHECK; i++)); do sleep 1; kill -0 "$JOB" 2> /dev/null || break; done
  printf .
  if ! N=$(lost_packets) || [ -z "$N" ]; then continue; fi
  if [ "$N" -lt "$FIRST" ]; then echo; echo "the live Kotekan started again: its counters are now at $N"; FIRST=$N; fi
  if [ "$N" -gt "$FIRST" ]; then
    kill -- -"$JOB" 2> /dev/null
    echo; echo "STOPPED after $SECONDS s: the live Kotekan lost $((N - FIRST)) packets"
    exit 3
  fi
done
wait "$JOB"; CODE=$?
N=$(lost_packets)
echo; echo "exit code $CODE after $((SECONDS / 60)) min $((SECONDS % 60)) s; packets lost by the live Kotekan: $([ -n "$N" ] && echo $((N - FIRST)) || echo unknown)"
exit $CODE
