#!/bin/bash
# Functions to work beside a live Kotekan of another user on the same machine. They only read: the list of processes,
# the REST server of Kotekan on this machine (/config and /metrics) and /proc/stat.
# Source this file: . jobs/watch_functions.sh

live_kotekan() {                              # processes of other users
  pgrep -x kotekan | while read -r p; do
    owner=$(ps -o uid= -p "$p" | tr -d ' ')
    if [ -n "$owner" ] && [ "$owner" != "$(id -u)" ]; then echo "$p"; fi
  done
}
config_file() {                               # configuration file of process $1, from its arguments
  ps -ww -o args= -p "$1" | sed 's/$/ /' | sed -n 's/.* \(-c\|--config\)[ =]\([^ ]*\) .*/\2/p'
}
metrics_port() {                              # port of the REST server of process $1, from its arguments or its file
  local port file
  port=$(ps -ww -o args= -p "$1" | sed 's/$/ /' | sed -n 's/.* \(-b\|--bind-address\)[ =][^ ]*:\([0-9][0-9]*\) .*/\2/p')
  file=$(config_file "$1")
  [ -z "$port" ] && [ -r "$file" ] && port=$(sed -n 's/^ *rest_server_port: *\([0-9][0-9]*\).*/\1/p' "$file" | head -n 1)
  echo "${port:-12048}"
}
captures() {                                  # does process $1 receive packets with DPDK? yes, no, or empty if it does not answer
  local config file
  config=$(curl -s -m 10 "http://127.0.0.1:$(metrics_port "$1")/config")
  if [ -z "$config" ]; then                   # no answer: read the file it was started with, if we may
file=$(config_file "$1")
    [ -r "$file" ] && config=$(sed 's/^\( *\)kotekan_stage: *["'"'"']\{0,1\}/"kotekan_stage":"/' "$file")
  fi
  case $config in
    *'"kotekan_stage":"dpdk'* | *'"kotekan_stage": "dpdk'*) echo yes ;;
    *'"kotekan_stage"'*) echo no ;;
  esac
}
packet_counts() {                             # "process:lost:missed:dropped" of every live Kotekan that captures; empty output and code 1 if one does not answer
  local p n out=
  for p in $(live_kotekan); do
    case $(captures "$p") in
      no) continue ;;
      '') return 1 ;;
    esac
    n=$(curl -s -m 5 "http://127.0.0.1:$(metrics_port "$p")/metrics" | awk '
      /^kotekan_dpdk_rx_lost_packets_total/ {a += $2; n++}
      /^kotekan_dpdk_nic_rx_missed_total/ {b += $2; n++}
      /^kotekan_dpdk_nic_rx_ring_full_dropped_packets_total/ {c += $2; n++}
      END {if (n) printf "%.0f:%.0f:%.0f", a, b, c}')
    [ -z "$n" ] && return 1
    out="$out $p:$n"
  done
  echo "${out:- none}"
}
new_losses() {                                # packets lost from the counts $1 to the counts $2, for each process apart
  awk -v a="$1" -v b="$2" 'BEGIN {           # a new process, or a counter that went back, starts from 0
    n = split(a, x, " "); for (i = 1; i <= n; i++) {m = split(x[i], y, ":"); for (j = 2; j <= m; j++) old[y[1], j] = y[j]}
    n = split(b, x, " "); for (i = 1; i <= n; i++) {
      m = split(x[i], y, ":"); most = 0      # the three counters can see the same packet: the largest one, not the sum
      for (j = 2; j <= m; j++) {d = y[j] >= old[y[1], j] ? y[j] - old[y[1], j] : y[j]; if (d > most) most = d}
      s += most}
    printf "%.0f\n", s}'
}
stop_job() {                                  # end the process group $1, by force if it does not end in 10 s
  kill -- -"$1" 2> /dev/null
  for _ in $(seq 20); do kill -0 -- -"$1" 2> /dev/null || return 0; sleep 0.5; done
  kill -9 -- -"$1" 2> /dev/null
}
watch_job() {                                 # wait for the process group $1; code 3 if it had to stop it. $2: counts at the start, $3: seconds between checks
  local now blind=0 lost
  while kill -0 "$1" 2> /dev/null; do
    for ((i = 0; i < $3; i++)); do sleep 1; kill -0 "$1" 2> /dev/null || break; done
    if ! now=$(packet_counts); then
      blind=$((blind + 1))
      if [ "$blind" -ge 3 ]; then stop_job "$1"; echo "STOPPED after $SECONDS s: the counters did not answer 3 times"; return 3; fi
      continue
    fi
    blind=0
    lost=$(new_losses "$2" "$now")
    if [ "$lost" -gt 0 ]; then stop_job "$1"; echo "STOPPED after $SECONDS s: the live Kotekan lost $lost packets"; return 3; fi
  done
}
lost_since() {                                # for the last message: packets lost since the counts $1, or unknown
  local now
  if now=$(packet_counts); then new_losses "$1" "$now"; else echo unknown; fi
}
describe_live() {                             # one line for each live Kotekan
  local p
  [ -z "$(live_kotekan)" ] && echo "$(hostname): no live Kotekan"
  for p in $(live_kotekan); do
    case $(captures "$p") in
      yes) echo "$(hostname): process $p captures packets, counters watched on port $(metrics_port "$p")" ;;
      no) echo "$(hostname): process $p does not capture packets, nothing to lose ($(ps -ww -o args= -p "$p" | sed 's/.* -c \([^ ]*\).*/\1/'))" ;;
      *) echo "$(hostname): process $p does not answer on port $(metrics_port "$p")" ;;
    esac
  done
}
avoid_cpus() {                                # CPU threads that a job must not use: AVOID_CPUS, or else the file of this machine
  local file=${AVOID_CPUS_FILE:-$HOME/.config/charts/avoid_cpus}
  if [ -n "${AVOID_CPUS+set}" ]; then echo "$AVOID_CPUS"; elif [ -r "$file" ]; then sed 's/#.*//' "$file" | tr '\n' ' '; fi
}
idle_threads() {                              # CPU threads under 15 % busy in 10 s whose core is idle too, at most $1, without avoid_cpus
  { grep '^cpu[0-9]' /proc/stat; sleep "${SAMPLE_SECONDS:-10}"; echo NEXT; grep '^cpu[0-9]' /proc/stat; echo CORES; lscpu -p=CPU,CORE | grep -v '^#'; } | awk -v avoid="$(avoid_cpus)" '
    BEGIN {n = split(avoid, x, /[ ,]+/); for (i = 1; i <= n; i++) if (x[i] != "") {m = split(x[i], y, "-"); for (c = y[1] + 0; c <= y[m] + 0; c++) no[c] = 1}}
    /^NEXT/ {second = 1; next}
    /^CORES/ {cores = 1; next}
    cores {split($0, a, ","); core[a[1]] = a[2]; next}
    {id = substr($1, 4); t = 0; for (i = 2; i <= 9; i++) t += $i; free = $5 + $6
     if (!second) {t0[id] = t; f0[id] = free} else busy[id] = 100 * (1 - (free - f0[id]) / (t - t0[id] + 1e-9))}
    END {for (c in busy) if (busy[c] >= 15) used[core[c]] = 1
         for (c in busy) if (!(core[c] in used) && !(c in no)) print c}' | sort -nr | head -n "$1" | paste -sd,
}
