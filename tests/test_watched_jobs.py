"""jobs/run_watched.sh and jobs/build_kotekan_cpu.sh with stub tools: what they watch, and when they stop."""
import os
import subprocess
import time
from pathlib import Path

import pytest

JOBS = Path(__file__).resolve().parents[1] / "jobs"
CPU = min(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 0
pytestmark = pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="needs Linux")

# $SITE/pids: one process for each line. $SITE/<pid>.uid and .args: what ps says. $SITE/<port>.config and .metrics: what
# the REST server says (no file: no answer).
STUBS = {
    "pgrep": 'cat "$SITE/pids"',
    "ps": 'case "$*" in *uid=*) k=uid ;; *) k=args ;; esac\nfor p; do :; done\ncat "$SITE/$p.$k"',
    "curl": 'for u; do :; done\nu=${u#http://127.0.0.1:}\nf="$SITE/${u%%/*}.${u#*/}"\n[ -f "$f" ] && cat "$f"',
    "git": 'for d; do :; done\ncase "$*" in *"worktree add"*) echo "$*" >> "$SITE/git.log"; eval "t=\\${$(($# - 1))}"; mkdir -p "$t" ;; esac',
    "cmake": 'case "$*" in *--build*) [ -f "$SITE/slow" ] && sleep 60; mkdir -p build/kotekan; cp /bin/true build/kotekan/kotekan\n'
             '[ -f "$SITE/fail" ] && { echo "error: no"; exit 1; }; exit 0 ;; esac',
}
DPDK = '{"net":{"kotekan_stage":"dpdkCore"}}'


def metrics(lost, missed=0):
    return (f'kotekan_dpdk_rx_packets_total{{port="0"}} 999999\nkotekan_dpdk_rx_lost_packets_total{{port="0"}} {lost}\n'
            f'kotekan_dpdk_nic_rx_missed_total{{port="0"}} {missed}\n')


class Site:
    def __init__(self, folder):
        self.site, self.bin, self.jobs = folder / "site", folder / "bin", folder / "jobs"
        for d in (self.site, self.bin, self.jobs):
            d.mkdir()
        for name, text in STUBS.items():
            (self.bin / name).write_text(f"#!/bin/bash\n{text}\n")
            (self.bin / name).chmod(0o755)
        for f in ("run_watched.sh", "build_kotekan_cpu.sh", "watch_functions.sh"):
            (self.jobs / f).write_text((JOBS / f).read_text())
        with (self.jobs / "watch_functions.sh").open("a") as f:                      # the load of the test machine is not under test
            f.write(f"\nidle_threads() {{ echo {CPU},{CPU}; }}\n")
        self.env = dict(os.environ, SITE=str(self.site), PATH=f"{self.bin}:{os.environ['PATH']}", CHECK_SECONDS="1", SAMPLE_SECONDS="1")
        self.write("pids", "")

    def write(self, name, text):
        tmp = self.site / f".{name}"                                                 # never a file half written
        tmp.write_text(text)
        tmp.rename(self.site / name)

    def process(self, pid, args, uid, config=None, counters=None, port=12048):
        self.write("pids", (self.site / "pids").read_text() + f"{pid}\n")
        self.write(f"{pid}.uid", f"  {uid}\n")
        self.write(f"{pid}.args", args + "\n")
        if config is not None:
            self.write(f"{port}.config", config)
        if counters is not None:
            self.write(f"{port}.metrics", counters)

    def run(self, *args, **kw):
        return subprocess.run(["bash", *map(str, args)], env=self.env, capture_output=True, text=True, timeout=60, **kw)

    def function(self, text):
        return self.run("-c", f". {JOBS / 'watch_functions.sh'}; {text}")


OTHER = os.getuid() + 1 if hasattr(os, "getuid") else 1


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)


@pytest.fixture
def live(site):
    site.process(11, "kotekan -c /etc/live.yaml", OTHER, DPDK, metrics(100, 5))
    return site


def test_lost_packets_of_the_other_users_that_capture(live):
    live.process(12, "kotekan --bind-address 0.0.0.0:12055 -c a.yaml", OTHER, DPDK, metrics(7), port=12055)
    live.process(13, "kotekan -c b.yaml -b 127.0.0.1:12060", OTHER, '{"r":{"kotekan_stage":"rawFileRead"}}', metrics(1000), port=12060)
    live.process(14, "kotekan -c mine.yaml -b 127.0.0.1:12061", os.getuid(), DPDK, metrics(5000), port=12061)
    r = live.function("packet_counts")
    assert (r.stdout.split(), r.returncode) == (["11:100:5:0", "12:7:0:0"], 0)


def test_no_live_kotekan_and_one_that_does_not_answer(site, tmp_path):
    assert site.function("packet_counts").stdout.strip() == "none"
    config = tmp_path / "live.yaml"
    config.write_text("net:\n  kotekan_stage: dpdkCore\n")                          # no REST: the file says that it captures
    site.process(21, f"kotekan -c {config}", OTHER)
    r = site.function("packet_counts")
    assert r.stdout.strip() == "" and r.returncode == 1
    config.unlink()                                                                 # nothing says if it captures
    r = site.function("packet_counts")
    assert r.stdout.strip() == "" and r.returncode == 1


def test_the_file_gives_the_port_and_the_stage(site, tmp_path):
    config = tmp_path / "live.yaml"
    config.write_text("rest_server_port: 12077\nnet:\n  kotekan_stage: 'dpdkCore'\n")
    site.process(31, f"kotekan --config {config}", OTHER, counters=metrics(9), port=12077)
    assert site.function("packet_counts").stdout.split() == ["31:9:0:0"]


@pytest.mark.parametrize("before,now,lost", [("none", "none", 0), ("1:100", "1:103", 3), ("1:100", "1:50", 50), ("1:100", "2:4", 4),
                                             ("1:100 2:10", "1:0 2:90", 80), ("1:100 2:10", "2:10", 0), ("none", "1:0", 0),
                                             ("1:303:303:0", "1:307:307:0", 4), ("1:5:0:0", "1:5:2:0", 2), ("1:5:9:0", "1:8:1:0", 3)])
def test_losses_are_counted_for_each_process(before, now, lost, site):
    assert site.function(f"new_losses '{before}' '{now}'").stdout.strip() == str(lost)


def test_the_command_stops_if_the_counters_go_away(live, tmp_path):
    p = subprocess.Popen(["bash", str(live.jobs / "run_watched.sh"), str(tmp_path / "out.log"), "sleep", "50"],
                         env=live.env, stdout=subprocess.PIPE, text=True)
    until = time.monotonic() + 30
    while not (tmp_path / "out.log").exists() and time.monotonic() < until:
        time.sleep(0.1)
    (live.site / "12048.metrics").unlink()
    out, _ = p.communicate(timeout=40)
    assert p.returncode == 3 and "did not answer" in out


def test_idle_threads_are_threads_of_this_machine(site):
    r = site.function("idle_threads 2")
    chosen = [int(x) for x in r.stdout.strip().split(",") if x]
    assert r.returncode == 0 and len(chosen) <= 2 and all(0 <= c < os.cpu_count() for c in chosen)


def test_no_thread_of_the_list_to_avoid(site, tmp_path):
    every, last = f"0-{os.cpu_count() - 1}", os.cpu_count() - 1
    assert site.function(f"AVOID_CPUS={every} idle_threads 99").stdout.strip() == ""
    (tmp_path / "avoid").write_text(f"{every}   # all\n")
    site.env["AVOID_CPUS_FILE"] = str(tmp_path / "avoid")
    assert site.function("idle_threads 99").stdout.strip() == ""
    (tmp_path / "avoid").write_text(f"{last}\n")
    assert str(last) not in site.function("idle_threads 99").stdout.strip().split(",")
    assert site.function("AVOID_CPUS= avoid_cpus").stdout.strip() == ""              # set and empty: no list


def test_the_exit_code_and_the_output_of_the_command_are_kept(live, tmp_path):
    r = live.run(live.jobs / "run_watched.sh", tmp_path / "out.log", "bash", "-c", "echo 'a b'; exit 7")
    assert r.returncode == 7 and "packets lost by the live Kotekan: 0" in r.stdout
    assert (tmp_path / "out.log").read_text() == "a b\n"


@pytest.mark.parametrize("restarted", [False, True])
def test_the_command_and_its_children_stop_when_packets_are_lost(restarted, live, tmp_path):
    log = tmp_path / "out.log"
    p = subprocess.Popen(["bash", str(live.jobs / "run_watched.sh"), str(log), "bash", "-c", "sleep 50 & echo $!; wait"],
                         env=live.env, stdout=subprocess.PIPE, text=True)
    until = time.monotonic() + 30
    while not (log.exists() and log.read_text().strip()) and time.monotonic() < until:
        time.sleep(0.1)
    child = int(log.read_text())
    if restarted:                                                                   # its counters go back to a small number
        live.write("12048.metrics", metrics(0))
        time.sleep(2.5)
        assert p.poll() is None
    live.write("12048.metrics", metrics(3) if restarted else metrics(103, 5))
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 3 and "lost 3 packets" in out
    time.sleep(0.5)
    stat = Path(f"/proc/{child}/stat")
    assert not stat.exists() or stat.read_text().split(")")[-1].split()[0] == "Z"


@pytest.mark.parametrize("case", ["log exists", "no answer", "no arguments"])
def test_nothing_starts_without_a_safe_state(case, live, tmp_path):
    log, mark = tmp_path / "out.log", tmp_path / "started"
    if case == "log exists":
        log.write_text("old")
    if case == "no answer":
        (live.site / "12048.metrics").unlink()
    r = live.run(live.jobs / "run_watched.sh", *([] if case == "no arguments" else [log, "touch", mark]))
    assert r.returncode == 2 and not mark.exists()
    assert not log.exists() or log.read_text() == "old"


def build(site, tmp_path, commit="abc1234"):
    (tmp_path / "kotekan").mkdir(exist_ok=True)
    return site.run(site.jobs / "build_kotekan_cpu.sh", tmp_path / "kotekan", commit)


def test_build_goes_to_its_own_worktree(live, tmp_path):
    r = build(live, tmp_path)
    binary = tmp_path / "kotekan-abc1234" / "build" / "kotekan" / "kotekan"
    assert r.returncode == 0 and f"BUILD OK: {binary}" in r.stdout and binary.exists()
    assert not list((tmp_path / "kotekan").iterdir())
    assert build(live, tmp_path).returncode == 2                                     # never over an older build


def test_build_reports_a_failure_and_stops_for_the_live_kotekan(live, tmp_path):
    live.write("fail", "")
    r = build(live, tmp_path)
    assert r.returncode == 1 and "error: no" in r.stdout and "BUILD OK" not in r.stdout
    (live.site / "fail").unlink()
    live.write("slow", "")
    (tmp_path / "kotekan").mkdir(exist_ok=True)
    p = subprocess.Popen(["bash", str(live.jobs / "build_kotekan_cpu.sh"), str(tmp_path / "kotekan"), "def5678"],
                         env=live.env, stdout=subprocess.PIPE, text=True)
    until = time.monotonic() + 30
    while not (tmp_path / "kotekan-def5678" / "build.log").exists() and time.monotonic() < until:
        time.sleep(0.1)
    live.write("12048.metrics", metrics(100, 9))
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 3 and "lost 4 packets" in out
