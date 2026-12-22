"""Step 0: the baseline submodule is pinned, unmodified and isolated from this repository."""

import hashlib
import json
import subprocess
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


@pytest.mark.parametrize("key", ["handbook", "labels"])
def test_pinned_file_bytes(key):
    entry = MANIFEST[key]
    assert hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_label_blob_is_the_one_in_the_pinned_commit():
    inside = Path(MANIFEST["labels"]["path"]).relative_to(MANIFEST["submodule"]["path"]).as_posix()
    assert git("rev-parse", f"HEAD:{inside}", cwd=SUB) == MANIFEST["labels"]["git_blob"]


def test_baseline_agent_files_are_not_copied_here():
    tracked = git("ls-files").splitlines()
    assert not [f for f in tracked if f.startswith((".claude/", ".rca/")) or f == "rca.config.json"]
    assert (ROOT / "CLAUDE.md").read_bytes() != (SUB / "CLAUDE.md").read_bytes()
