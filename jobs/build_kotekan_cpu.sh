#!/bin/bash
# Build a CPU-only Kotekan in its own worktree beside a live Kotekan, and stop the build if the live one loses packets.
# Usage: nohup bash jobs/build_kotekan_cpu.sh CLONE COMMIT > LOG 2>&1 &
# CLONE is a clone that has the commit already. The build goes to the folder CLONE-COMMIT; the files and the binary of
# CLONE stay as they are. It uses idle CPU threads (at most THREADS, 6; at least 2) with the lowest priority, and never
# touches the live Kotekan. Exit code: 0 built, 1 failed, 2 not started, 3 stopped.
set -u
trap '' HUP
[ $# -eq 2 ] || { echo "usage: build_kotekan_cpu.sh CLONE COMMIT"; exit 2; }
# shellcheck source=jobs/watch_functions.sh
. "$(dirname "$0")/watch_functions.sh"
CLONE=$(cd "$1" && pwd) || exit 2
COMMIT=$2
TREE=$CLONE-$COMMIT
CHECK=${CHECK_SECONDS:-20}

if [ -e "$TREE" ]; then echo "STOP: $TREE exists, nothing was started"; exit 2; fi
describe_live
FIRST=$(lost_packets)
if [ -z "$FIRST" ]; then echo "STOP: the counters of a live Kotekan cannot be read, nothing was started"; exit 2; fi
CPUS=$(idle_threads "${THREADS:-6}")
COUNT=$(tr ',' '\n' <<< "$CPUS" | grep -c .)
echo "$(date -u '+%F %H:%M:%S') UTC, lost packets until now: $FIRST, idle CPU threads to use: ${CPUS:-none}"
if [ "$COUNT" -lt 2 ]; then echo "STOP: fewer than 2 idle CPU threads, nothing was started"; exit 2; fi

GIT_LFS_SKIP_SMUDGE=1 git -C "$CLONE" worktree add -q --detach "$TREE" "$COMMIT" || exit 2
git -C "$TREE" --no-pager log -1 --format='source: %h %s'
cd "$TREE" || exit 2
SECONDS=0
set -m                                        # the build gets its own process group
nice -n 19 ionice -c3 taskset -c "$CPUS" bash -c "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWERROR=OFF -DUSE_CUDA=OFF -DUSE_DPDK=OFF -DUSE_HDF5=OFF > cmake.log 2>&1 && cmake --build build -j $COUNT --target kotekan > build.log 2>&1" < /dev/null &
JOB=$!
set +m
trap 'kill -- -$JOB 2> /dev/null; echo "stopped by the user"; exit 130' INT TERM
while kill -0 "$JOB" 2> /dev/null; do
  for ((i = 0; i < CHECK; i++)); do sleep 1; kill -0 "$JOB" 2> /dev/null || break; done
  if ! NOW=$(lost_packets) || [ -z "$NOW" ]; then continue; fi
  if [ "$NOW" -lt "$FIRST" ]; then echo "the live Kotekan started again: its counters are now at $NOW"; FIRST=$NOW; fi
  if [ "$NOW" -gt "$FIRST" ]; then
    kill -- -"$JOB" 2> /dev/null
    echo "STOPPED after $SECONDS s: the live Kotekan lost $((NOW - FIRST)) packets"
    exit 3
  fi
done
wait "$JOB"; CODE=$?
NOW=$(lost_packets)
echo "build exit code $CODE after $((SECONDS / 60)) min $((SECONDS % 60)) s; packets lost by the live Kotekan: $([ -n "$NOW" ] && echo $((NOW - FIRST)) || echo unknown)"
BIN=$TREE/build/kotekan/kotekan
if [ "$CODE" != 0 ] || [ ! -x "$BIN" ]; then grep -n -i 'error' cmake.log build.log 2> /dev/null | head -n 12; exit 1; fi
if ldd "$BIN" 2>&1 | grep 'not found'; then echo "FAILED: a library is missing"; exit 1; fi
echo "BUILD OK: $BIN"
