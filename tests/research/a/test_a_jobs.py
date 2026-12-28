"""The scripts around the cluster jobs: what is wrong in a job file or list is named before anything is submitted, and results arrive as they left."""

import json
import tarfile
from pathlib import Path

import pytest
from p14_common import manifests
from scripts.research.a import check_jobs, pack_results, package_ruche
from wp12_research.v4 import pilot

GOOD = (check_jobs.JOBS / "score.sbatch").read_text(encoding="utf-8")


def test_the_job_files_of_the_repository_are_sound():
    files = sorted(check_jobs.JOBS.glob("*.s*"))
    assert len(files) >= 11 and not [m for f in files for m in check_jobs.file_problems(f)]


@pytest.mark.parametrize("change, says", [
    (("--time=04:00:00", "--time=05:00:00"), "more than the 4 h"), (("#SBATCH --export=NONE\n", ""), "without export"), (("--export=NONE", "--export=ALL"), "shell of the submitter"),
    (("--cpus-per-task=40", "--cpus-per-task=64"), "processors"), (("--partition=cpu_med", "--partition=gpu"), "--gres"), (("begin\n", "begin\npip install torch\n"), "installs"),
    (("begin\n", "begin\nconda init bash\n"), "shell"), (("p14-a-v4-score", "scores"), "p14-a-")])
def test_a_damaged_job_file_is_named(tmp_path, change, says):
    assert change[0] in GOOD
    p = tmp_path / "x.sbatch"
    p.write_bytes(GOOD.replace(*change, 1).encode())
    assert any(says in m for m in check_jobs.file_problems(p)), check_jobs.file_problems(p)


def test_windows_line_ends_are_named(tmp_path):
    p = tmp_path / "x.sh"
    p.write_bytes(b"echo a\r\n")
    assert any("line ends" in m for m in check_jobs.file_problems(p))


def rows_in(root, code, broken=False):
    scope = dict(role="development", fit=[["x", "A"]], predict=[["x", "B"]], sealed=[], fold=0)
    a = manifests.RunRow("a", "physics", "c", scope, 17, candidate="full", code=code)
    b = manifests.RunRow("a", "synthetic", "c", scope, 17, candidate="a43", inputs=dict(upstream="u"), depends_on=(a.run_id,), code=code)
    c = manifests.RunRow("a", "forecast", "c", scope, 17, candidate="a43", inputs=dict(upstream="u"), depends_on=("0" * 16 if broken else b.run_id,), code=code)
    for n, v in dict(upstream=[a], tier1=[b, c], tier2=[]).items():
        manifests.write_rows(root / f"{n}.jsonl", v)
    return a, b, c


def test_lists_of_another_commit_or_with_a_lost_dependency_are_named(tmp_path):
    code = manifests.code_state(check_jobs.ROOT)["commit"]
    rows_in(tmp_path / "good", code), rows_in(tmp_path / "old", "1" * 40), rows_in(tmp_path / "broken", code, True)
    usual = {"the checkout has uncommitted changes"}
    assert set(check_jobs.list_problems(tmp_path / "good")[0]) <= usual
    assert any("another commit" in m for m in check_jobs.list_problems(tmp_path / "old")[0])
    assert any("no list holds" in m for m in check_jobs.list_problems(tmp_path / "broken")[0])
    assert "the phase `setup` writes them" in check_jobs.list_problems(tmp_path / "nowhere")[0][0]


def test_results_arrive_as_they_left_and_a_changed_archive_is_refused(tmp_path):
    state = tmp_path / "state"
    a, b, c = rows_in(state / "v4/lists/x", "0" * 40)
    for r, status in ((a, "SUCCEEDED"), (b, "FAILED"), (c, "SUCCEEDED")):
        manifests.set_status(state / "runs" / r.run_id, status, **({} if status == "SUCCEEDED" else dict(reason="made up")))
        manifests.write_atomic(state / "runs" / r.run_id / "fit.json", json.dumps(dict(checkpoints={"v4-joint": ["d1"]})))
    manifests.write_atomic(state / "runs" / c.run_id / "scores/natural-path.json", "{}")
    manifests.write_atomic(state / "runs" / c.run_id / "sealed/natural/seal.json", "{}")
    for d in ("d1", "d2"):
        manifests.write_atomic(state / "checkpoints/v4-joint" / d / "CHECKPOINT.json", json.dumps(dict(digest=d)))
        (state / "checkpoints/v4-joint" / d / "content.pt").write_bytes(d.encode())
    manifests.write_atomic(state / "v4/report/v4.md", "a page\n")
    goal, about, listed = pack_results.pack(state, state / "v4/lists/x", tmp_path / "out")
    assert about["count"] == dict(SUCCEEDED=2, FAILED=1) and not [n for n in listed if n.startswith("checkpoints") or "sealed" in n] and f"runs/{c.run_id}/scores/natural-path.json" in listed and "v4/report/v4.md" in listed
    assert pack_results.verify(goal, tmp_path / "back") == [] and (tmp_path / "back/v4/report/v4.md").read_text() == "a page\n" and json.loads((tmp_path / "back/manifest.json").read_text())["rows"][b.run_id]["status"] == "FAILED"
    more = pack_results.pack(state, state / "v4/lists/x", tmp_path / "more", seals=True, weights=("a43",))[2]
    assert f"runs/{c.run_id}/sealed/natural/seal.json" in more and "checkpoints/v4-joint/d1/content.pt" in more and "checkpoints/v4-joint/d2/content.pt" not in more
    raw = bytearray(goal.read_bytes())
    raw[len(raw) // 2] ^= 1
    goal.write_bytes(raw)
    assert "copy it again" in pack_results.verify(goal)[0]


def test_a_file_outside_the_target_folder_is_never_written(tmp_path):
    p = tmp_path / "x.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        pack_results.add(t, "../out.txt", b"a")
        pack_results.add(t, "manifest.json", json.dumps(dict(files={"../out.txt": dict(sha256="ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb")})).encode())
    p.with_name(p.name + ".sha256").write_text(f"{pack_results.sha(p)}  {p.name}\n")
    assert any("not a plain file" in m for m in pack_results.verify(p, tmp_path / "in/side")) and not (tmp_path / "in/out.txt").exists() and not Path(tmp_path / "out.txt").exists()


def test_mps_has_to_be_five_percent_faster(tmp_path):
    say = lambda name, cost, workers, recompute=True: manifests.write_atomic(tmp_path / f"{name}.json", json.dumps(dict(workers=workers, recompute=recompute, card_seconds_per_arm={str(workers): cost})))
    with pytest.raises(Exception, match="run the pilot"):
        pilot.choose(tmp_path)
    say("pilot", 100, 8)
    assert pilot.choose(tmp_path) == "8 1 0"
    say("pilot-mps", 97, 10)
    assert pilot.choose(tmp_path) == "8 1 0"
    say("pilot-mps", 80, 10, False)
    assert pilot.choose(tmp_path) == "10 0 1"


def test_the_installer_is_read_by_bash_and_never_touches_the_shell_or_wp09():
    text = (check_jobs.ROOT / "scripts/research/a/ruche_install.sh").read_bytes()
    assert b"\r" not in text and not [w for w in (b"conda init", b"conda activate", b"envs/p14", b"sbatch ", b"rm -r", b"git reset", b"git clean") if w in text]
    assert not [m for m in check_jobs.file_problems(check_jobs.ROOT / "scripts/research/a/ruche_install.sh") if "installs" not in m]  # installing is its task, on the login node


def test_a_package_has_the_same_bytes_for_the_same_files_and_is_made_again_when_one_changes(tmp_path):
    (tmp_path / "a").write_text("one")
    (tmp_path / "b").write_text("two")
    files = {"x/a": tmp_path / "a", "x/b": tmp_path / "b"}
    package_ruche.pack(tmp_path / "1.tar", files), package_ruche.pack(tmp_path / "2.tar", dict(reversed(files.items())))
    first = package_ruche.digest(tmp_path / "1.tar")
    assert first == package_ruche.digest(tmp_path / "2.tar")
    with tarfile.open(tmp_path / "1.tar") as f:
        assert f.getnames() == ["x/a", "x/b"] and f.extractfile("x/b").read() == b"two"
    (tmp_path / "b").write_text("three")
    package_ruche.pack(tmp_path / "1.tar", files)
    assert package_ruche.digest(tmp_path / "1.tar") != first
