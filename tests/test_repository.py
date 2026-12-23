"""Step 0: the baseline submodule is pinned, unmodified and isolated from this repository."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
SUB = ROOT / MANIFEST["submodule"]["path"]


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_submodule_is_at_the_recorded_commit():
    assert git("rev-parse", "HEAD", cwd=SUB) == MANIFEST["submodule"]["commit"]
    recorded = git("ls-files", "--stage", MANIFEST["submodule"]["path"]).split()
    assert recorded[:2] == ["160000", MANIFEST["submodule"]["commit"]]


def test_submodule_has_no_changes():
    # --ignored also catches outputs that WP09's own .gitignore would hide
    status = git("status", "--porcelain", "--ignored", cwd=SUB)
    assert status == "", f"submodule was written to:\n{status}"


def test_importing_baseline_code_writes_nothing():
    """Compiled files are tracked in the submodule, so even an import without `python -B` could modify it."""
    code = "from wp10_hcdg.adapters import hmm; hmm.module('wp09.maintenance_log')"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    before = {p: p.stat().st_mtime_ns for p in SUB.rglob("*.pyc")}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)
    assert {p: p.stat().st_mtime_ns for p in SUB.rglob("*.pyc")} == before


def test_baseline_code_is_imported_only_through_the_adapter():
    for folder in ("wp10_hcdg", "wp11_fleet", "scripts", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"^\s*(from|import) wp0\d", text, re.M), f"{path} imports HMM-model directly"
            assert path.name in {"hmm.py", "test_repository.py"} or "sys.path" not in text, f"{path} edits sys.path"


@pytest.mark.parametrize("key", ["handbook", "labels"])
def test_pinned_file_bytes(key):
    entry = MANIFEST[key]
    assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_label_blob_is_the_one_in_the_pinned_commit():
    inside = Path(MANIFEST["labels"]["path"]).relative_to(MANIFEST["submodule"]["path"]).as_posix()
    assert git("rev-parse", f"HEAD:{inside}", cwd=SUB) == MANIFEST["labels"]["git_blob"]


def test_baseline_agent_files_are_not_copied_here():
    tracked = git("ls-files").splitlines()
    # our own lesson skills are the only agent files here, and none is a copy of a submodule skill
    ours = {f for f in tracked if f.startswith(".claude/")}
    assert all(f.startswith(".claude/skills/") for f in ours)
    theirs = {p.read_bytes() for p in (SUB / ".claude").rglob("*") if p.is_file()}
    assert not [f for f in ours if (ROOT / f).read_bytes() in theirs]
    assert not [f for f in tracked if f.startswith(".rca/") or f == "rca.config.json"]
    assert (ROOT / "CLAUDE.md").read_bytes() != (SUB / "CLAUDE.md").read_bytes()
