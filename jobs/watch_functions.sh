#!/bin/bash
# Functions to work beside a live Kotekan of another user on the same machine. They only read: the list of processes,
# the REST server of Kotekan on this machine (/config and /metrics) and /proc/stat.
# Source this file: . jobs/watch_functions.sh

live_kotekan() {                              # processes of other users
  pgrep -x kotekan | while read -r p; do [ "$(ps -o uid= -p "$p" | tr -d ' ')" != "$(id -u)" ] && echo "$p"; done
}
metrics_port() {                              # port of the REST server of process $1, from its arguments
  local port
  port=$(ps -ww -o args= -p "$1" | sed 's/$/ /' | sed -n 's/.* \(-b\|--bind-address\)[ =][^ ]*:\([0-9][0-9]*\) .*/\2/p')
  echo "${port:-12048}"
}
captures() {                                  # does process $1 receive packets with DPDK? yes, no, or empty if it does not answer
  local config file
  config=$(curl -s -m 10 "http://127.0.0.1:$(metrics_port "$1")/config")
  if [ -z "$config" ]; then                   # no answer: read the file it was started with, if we may
    file=$(ps -ww -o args= -p "$1" | sed -n 's/.* -c \([^ ]*\).*/\1/p')
    [ -r "$file" ] && config=$(sed 's/^\( *\)kotekan_stage: *"\{0,1\}/"kotekan_stage":"/' "$file")
  fi
  case $config in
    *'"kotekan_stage":"dpdk'* | *'"kotekan_stage": "dpdk'*) echo yes ;;
    *'"kotekan_stage"'*) echo no ;;
  esac
}
lost_packets() {                              # lost packets of every live Kotekan that captures (0 if none does); empty if one does not answer
  local p n sum=0
  for p in $(live_kotekan); do
    case $(captures "$p") in
      no) continue ;;
      '') return 1 ;;
    esac
    n=$(curl -s -m 5 "http://127.0.0.1:$(metrics_port "$p")/metrics" | awk '/^kotekan_dpdk_(rx_lost_packets|nic_rx_missed|nic_rx_ring_full_dropped_packets)_total/ {s += $2; n++} END {if (n) printf "%.0f", s}')
    [ -z "$n" ] && return 1
    sum=$((sum + n))
  done
  echo "$sum"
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
idle_threads() {                              # CPU threads under 15 % busy in 10 s whose core is idle too, at most $1
  { grep '^cpu[0-9]' /proc/stat; sleep "${SAMPLE_SECONDS:-10}"; echo NEXT; grep '^cpu[0-9]' /proc/stat; echo CORES; lscpu -p=CPU,CORE | grep -v '^#'; } | awk '
    /^NEXT/ {second = 1; next}
    /^CORES/ {cores = 1; next}
    cores {split($0, a, ","); core[a[1]] = a[2]; next}
    {id = substr($1, 4); t = 0; for (i = 2; i <= 9; i++) t += $i; free = $5 + $6
     if (!second) {t0[id] = t; f0[id] = free} else busy[id] = 100 * (1 - (free - f0[id]) / (t - t0[id] + 1e-9))}
    END {for (c in busy) if (busy[c] >= 15) used[core[c]] = 1
         for (c in busy) if (!(core[c] in used)) print c}' | sort -nr | head -n "$1" | paste -sd,
}
