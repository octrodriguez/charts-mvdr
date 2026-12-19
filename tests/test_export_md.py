"""Tests for tools/export_md.py (submodule/dir handling) and jobs/build_kotekan.sh RPATH guard."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPORT_MD = ROOT / "tools" / "export_md.py"
BUILD_JOB = ROOT / "jobs" / "build_kotekan.sh"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_export_md_skips_git_submodule_directories(tmp_path):
    """A tracked gitlink (submodule directory) in git ls-files must be skipped, not raise IsADirectoryError."""
    sub = tmp_path / "sub_origin"
    sub.mkdir()
    _git(sub, "init")
    (sub / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(sub, "add", "mod.py")
    _git(sub, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "sub")
    sub_sha = _git(sub, "rev-parse", "HEAD")

    repo = tmp_path / "main_repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "sub_mod").mkdir()
    _git(repo, "add", "hello.py")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{sub_sha},sub_mod")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init")

    out_md = tmp_path / "bundle.md"
    r = subprocess.run(
        [sys.executable, str(EXPORT_MD), str(repo), "-o", str(out_md)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    txt = out_md.read_text(encoding="utf-8")
    assert "## FILE: hello.py" in txt
    assert "`sub_mod` (submodule/dir)" in txt


def test_build_kotekan_rpath_grep_guarded_under_pipefail():
    """jobs/build_kotekan.sh runs under set -euo pipefail; grep -v must not exit 1 when an RPATH
    contains only system entries like /usr/lib64."""
    txt = BUILD_JOB.read_text(encoding="utf-8")
    assert "{ grep -v -E '^(/usr/lib64|/lib64|)$' || true; }" in txt
