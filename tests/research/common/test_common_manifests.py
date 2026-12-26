"""Job rows, random streams, protected files and the command line."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from p14_common import cli, manifests
from p14_common.contracts import ContractError

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/common/audit.yaml"


def row(**more):
    return manifests.RunRow(**dict(track="a", stage="train", config_digest="c", scope=dict(fold=1), seed=17) | more)


def test_a_job_is_identified_by_what_determines_its_result():
    a = row()
    assert a.run_id == row(output="elsewhere").run_id
    assert len({a.run_id, row(seed=43).run_id, row(scenario="outage").run_id, row(inputs=dict(data="x")).run_id, row(code="abc").run_id, row(budget=dict(epochs=3)).run_id}) == 6


def test_job_lists_are_frozen(tmp_path):
    rows = [row(), row(seed=43, depends_on=(row().run_id,))]
    p = manifests.write_rows(tmp_path / "jobs.jsonl", rows)
    assert manifests.read_rows(p) == rows and manifests.validate(p) == []
    manifests.write_rows(p, rows)
    with pytest.raises(ContractError, match="never changed"):
        manifests.write_rows(p, rows[:1])
    with pytest.raises(ContractError, match="twice"):
        manifests.write_rows(tmp_path / "x.jsonl", [row(), row()])
    manifests.write_rows(tmp_path / "y.jsonl", rows[1:])
    assert "unknown job" in manifests.validate(tmp_path / "y.jsonl")[0]
    p.write_text(p.read_text().replace('"seed":17', '"seed":18'), encoding="utf-8")
    assert "changed after" in manifests.validate(p)[0]


def test_status_needs_a_reason_to_fail(tmp_path):
    assert manifests.get_status(tmp_path)["status"] == "PLANNED"
    for s in ("FAILED", "BLOCKED"):
        with pytest.raises(ContractError, match="reason"):
            manifests.set_status(tmp_path, s)
    with pytest.raises(ContractError, match="unknown status"):
        manifests.set_status(tmp_path, "DONE")
    manifests.set_status(tmp_path, "FAILED", reason="out of memory")
    assert manifests.get_status(tmp_path) == dict(status="FAILED", reason="out of memory")


def test_streams_are_reproducible_and_separate():
    a = manifests.stream(17, fold=1, stage="train").normal(size=4)
    assert np.array_equal(a, manifests.stream(17, stage="train", fold=1).normal(size=4))
    others = [manifests.stream(43, fold=1, stage="train"), manifests.stream(17, fold=2, stage="train"), manifests.stream(17, fold=1, stage="rollout"), manifests.stream(17, fold=1)]
    assert all(not np.array_equal(a, o.normal(size=4)) for o in others)
    assert 0 <= manifests.stream_seed(17, x=1) < 2 ** 63


def test_changed_missing_and_added_protected_files_are_found(tmp_path):
    (tmp_path / "a.txt").write_text("1")
    (tmp_path / "b.txt").write_text("2")
    before = manifests.protected_manifest(tmp_path, ["*.txt"])
    (tmp_path / "a.txt").write_text("3")
    (tmp_path / "b.txt").rename(tmp_path / "c.txt")
    assert manifests.compare_protected(before, manifests.protected_manifest(tmp_path, ["*.txt"])) == dict(changed=["a.txt"], missing=["b.txt"], added=["c.txt"])
    with pytest.raises(ContractError, match="no protected file"):
        manifests.protected_manifest(tmp_path, ["*.csv"])


def test_changes_outside_the_allowed_paths_are_found(tmp_path):
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (tmp_path / "old.txt").write_text("1")
    git("add", "."), git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/a.py").write_text("1")
    assert manifests.outside(tmp_path, ["mine/"])[0] == []
    (tmp_path / "mine2.py").write_text("1")  # a prefix is a folder, not the start of a name
    (tmp_path / "old.txt").write_text("2")
    git("add", "old.txt")
    assert manifests.outside(tmp_path, ["mine/"])[0] == ["mine2.py", "old.txt"]
    git("add", "."), git("commit", "-qm", "all")
    assert manifests.outside(tmp_path, ["mine/"])[0] == [] and manifests.outside(tmp_path, ["mine/"], base)[0] == ["mine2.py", "old.txt"]


def test_the_config_is_checked(tmp_path):
    text = CONFIG.read_text(encoding="utf-8")
    assert set(cli.config(CONFIG)["datasets"]) == {"nonastreda", "matwi", "nasa"}
    for bad, what in ((text + "\nextra: 1\n", "unknown"), (text.replace("schema: p14-common/1.0", "schema: other/9"), "written for")):
        (tmp_path / "c.yaml").write_text(bad, encoding="utf-8")
        with pytest.raises(ContractError, match=what):
            cli.config(tmp_path / "c.yaml")


def test_protect_and_validate_from_the_command_line(tmp_path):
    run = lambda *a: subprocess.run([sys.executable, "-B", "-m", "p14_common.cli", *a], cwd=ROOT, capture_output=True, text=True)
    out = tmp_path / "p.json"
    assert run("protect", "--config", str(CONFIG), "--out", str(out)).returncode == 0
    r = run("protect", "--config", str(CONFIG), "--against", str(out))
    assert r.returncode == 0 and json.loads(r.stdout) == dict(changed=[], missing=[], added=[])
    assert run("validate", "--manifest", str(out)).returncode == 0
    d = json.loads(out.read_text())
    d["files"]["manifest.json"] = "0" * 64
    out.write_text(json.dumps(d))
    assert run("validate", "--manifest", str(out)).returncode == 1
    assert run("protect", "--config", str(CONFIG), "--against", str(out)).returncode == 1
    assert run("audit", "--config", str(CONFIG)).returncode in (0, 1, 2)


def test_the_fixture_gives_the_registered_result():
    """Known effects: reading the speed helps where the cohort hides one and not where it does not."""
    want = json.loads((ROOT / "docs/research/common/fixture.json").read_text(encoding="utf-8"))
    got = json.loads(json.dumps(cli.fixture()))
    assert got["cohorts"] == want["cohorts"]
    for effect in ("null", "positive"):
        assert got["reference"][effect] == pytest.approx(want["reference"][effect], abs=2e-6)
    n, p = got["reference"]["null"], got["reference"]["positive"]
    assert p["interval"][0] > 0 and n["interval"][0] < 0 < n["interval"][1]


def test_the_shared_layer_knows_no_track():
    for f in [*(ROOT / "p14_common").glob("*.py"), *(ROOT / "tests/research/common").glob("*.py")]:
        text = f.read_text(encoding="utf-8")
        assert not any("import " + k in text or "from " + k in text for k in ("wp12" + "_research", "wp13" + "_evidence", "tor" + "ch")), f
