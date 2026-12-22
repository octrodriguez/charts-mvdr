"""jobs/kotekan_test_charts.sh with stub tools: control flow only (no GPU, Slurm or Kotekan build)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

JOB = Path(__file__).resolve().parents[1] / "jobs" / "kotekan_test_charts.sh"
DEFAULT_SUITES = ("test_fast_slow_klt_suite", "test_phase1_gains_loader",
                  "test_chained_mask_tracker_mvdr_suite", "test_beam_tracker_suite",
                  "test_tracker_sign_convention", "test_stage7_traceability_suite")

# make creates one executable per target in ./test_charts; each prints its working directory and
# exits with 3 if it is listed in FAIL_TARGETS.
MAKE_STUB = """#!/bin/sh
echo "make $*" >> "$STUB_LOG"
[ "${MAKE_FAIL:-0}" = 1 ] && exit 1
mkdir -p test_charts
for t in "$@"; do
    case "$t" in -*) continue ;; esac
    rc=0
    case " $FAIL_TARGETS " in *" $t "*) rc=3 ;; esac
    printf '#!/bin/sh\\necho "%s ran in $(pwd)"\\nexit %s\\n' "$t" "$rc" > "test_charts/$t"
    chmod 755 "test_charts/$t"
done
"""
STUBS = {
    "module": "#!/bin/sh\nexit 0\n",
    "git": "#!/bin/sh\necho abc1234\n",
    "hostname": "#!/bin/sh\necho stubnode\n",
    "cmake": '#!/bin/sh\necho "cmake $*" >> "$STUB_LOG"\n',
    "patchelf": "#!/bin/sh\nexit 1\n",
    "make": MAKE_STUB,
}


def _write_exec(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


@pytest.fixture
def layout(tmp_path):
    stubs = tmp_path / "stubs"
    for name, text in STUBS.items():
        _write_exec(stubs / name, text)
    pybin = tmp_path / "pybin"
    pybin.mkdir()
    (pybin / "python").symlink_to(sys.executable)
    scratch = tmp_path / "scratch"
    activate = scratch / "charts-utils" / ".venv" / "bin" / "activate"
    activate.parent.mkdir(parents=True)
    activate.write_text(f'PATH="{pybin}:$PATH"\n')
    src = tmp_path / "kotekan"
    (src / "test_charts").mkdir(parents=True)
    (src / "test_charts" / "test_cal_solver_workflow.py").write_text(
        "import os, sys\nprint('workflow ran in', os.getcwd())\n"
        "sys.exit(int(os.environ.get('CAL_RC', '0')))\n")
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "HOME": str(tmp_path), "SCRATCH": str(scratch),
           "KOTEKAN_SRC": str(src), "SLURM_CPUS_PER_TASK": "2",
           "STUB_LOG": str(tmp_path / "stub.log")}
    return src, env, tmp_path / "stub.log"


def _run(env, **extra):
    return subprocess.run(["bash", str(JOB)], env={**env, **extra}, capture_output=True,
                          text=True, timeout=120)


def test_job_script_parses():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0


def test_default_suites_pass_and_run_from_the_repository_root(layout):
    src, env, log = layout
    r = _run(env)
    assert r.returncode == 0, r.stdout + r.stderr
    for t in DEFAULT_SUITES:
        assert f"RESULT {t} PASS" in r.stdout
        assert f"{t} ran in {src}" in r.stdout
    calls = log.read_text()
    assert "-DCMAKE_BUILD_TYPE=Debug" in calls
    assert "make -j2 " + " ".join(DEFAULT_SUITES) in calls
    assert (src / "build-tests").is_dir() and not (src / "build").exists()


def test_a_failing_suite_fails_the_job_but_the_others_still_run(layout):
    _, env, _ = layout
    r = _run(env, FAIL_TARGETS="test_phase1_gains_loader")
    assert r.returncode == 1
    assert "RESULT test_phase1_gains_loader FAIL (exit 3)" in r.stdout
    for t in DEFAULT_SUITES:
        if t != "test_phase1_gains_loader":
            assert f"RESULT {t} PASS" in r.stdout


def test_a_build_failure_stops_the_job(layout):
    _, env, _ = layout
    r = _run(env, MAKE_FAIL="1")
    assert r.returncode != 0
    assert "RESULT" not in r.stdout


@pytest.mark.parametrize("rpath, expected", [("/usr/lib64", ""),
                                            ("/usr/lib64:/opt/cuda/lib64", "/opt/cuda/lib64")])
def test_rpath_fix_drops_system_entries(layout, tmp_path, rpath, expected):
    _, env, log = layout
    _write_exec(Path(env["PATH"].split(":")[0]) / "patchelf",
                "#!/bin/sh\n"
                f'if [ "$1" = --print-rpath ]; then echo "{rpath}"; exit 0; fi\n'
                'echo "patchelf $*" >> "$STUB_LOG"\n')
    r = _run(env, SUITES="test_phase1_gains_loader")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"patchelf --set-rpath {expected} " in log.read_text()
    assert "RPATH fixed:" in r.stdout


def test_selected_suites_and_build_type(layout):
    _, env, log = layout
    r = _run(env, SUITES="test_phase1_gains_loader", BUILD_TYPE="Release")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("RESULT ") == 1
    assert "-DCMAKE_BUILD_TYPE=Release" in log.read_text()


def test_workflow_test_needs_the_kotekan_binary(layout):
    _, env, log = layout
    r = _run(env, SUITES="none", CAL_SOLVER="true")
    assert r.returncode == 1
    assert "RESULT test_cal_solver_workflow FAIL (no " in r.stdout
    assert not log.exists()  # SUITES=none: no cmake, no make


@pytest.mark.parametrize("rc, word", [("0", "PASS"), ("1", "FAIL (exit 1)")])
def test_workflow_test_runs_from_the_repository_root(layout, rc, word):
    src, env, _ = layout
    _write_exec(src / "build" / "kotekan" / "kotekan", "#!/bin/sh\nexit 0\n")
    r = _run(env, SUITES="none", CAL_SOLVER="true", CAL_RC=rc)
    assert r.returncode == (0 if rc == "0" else 1)
    assert f"workflow ran in {src}" in r.stdout
    assert f"RESULT test_cal_solver_workflow {word}" in r.stdout


def test_invalid_cal_solver_value_is_rejected(layout):
    _, env, log = layout
    r = _run(env, CAL_SOLVER="yes")
    assert r.returncode == 2
    assert "CAL_SOLVER must be true or false" in r.stderr
    assert not log.exists()


def test_kotekan_src_is_required(layout):
    _, env, _ = layout
    env = {k: v for k, v in env.items() if k != "KOTEKAN_SRC"}
    r = _run(env)
    assert r.returncode != 0
    assert "KOTEKAN_SRC" in r.stderr
    assert os.path.exists(JOB)
