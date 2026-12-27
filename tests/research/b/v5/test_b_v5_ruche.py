"""What carries a campaign on the cluster: the archive of the results, the check of the job files, leaving in time, and forgetting a failure whose cause is gone.
Nothing here talks to a scheduler."""

import importlib.util
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.research.b import collect_results, fetch_encoders, status
from wp13_evidence import common, optim
from wp13_evidence.v5 import cli, farm

ROOT = Path(__file__).resolve().parents[4]
JOBS = ROOT / "jobs" / "research" / "b" / "v5"
spec = importlib.util.spec_from_file_location("b_validate", JOBS / "validate.py")
validate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validate)


# results

@pytest.fixture
def campaign(tmp_path):
    """The folder of a small campaign: a list, a fit with weights, a forecast with a seal, scores and explanations"""
    root = tmp_path / "run"
    files = {"jobs.jsonl": "", "jobs.book.json": json.dumps(dict(name="b-v5-x")), "b-v5-profile-mps.json": "{}",
             "b-v5-x/task/a/status.json": "{}", "b-v5-x/task/a/history.json": "{}", "b-v5-x/task/a/checkpoint/weights.pt": "heavy", "b-v5-x/task/a/work/resume.pt": "heavy",
             "b-v5-x/predict/b/status.json": "{}", "b-v5-x/predict/b/seal/part.parquet": "forecasts", "b-v5-x/explain/c/records.jsonl": "{}\n", "b-v5-x/explain/c/regions.jsonl": "{}\n",
             "b-v5-x/adapt/d/support.json": "{}", "b-v5-x/scores/b/wear.matwi.json": "{}", "b-v5-x/report-1234/summary.md": "# x", "b-v5-x/farm/failed/e/1.json": "{}", "b-v5-x/farm/logs/e.log": "why", "b-v5-x/farm/logs/a.log": "fine"}
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    np.savez(root / "b-v5-x/scores/b/wear.matwi.npz", loss=np.arange(4.0))
    (root / "jobs.jsonl").write_text("".join(json.dumps(dict(output=f"b-v5-x/{v}")) + "\n" for v in ("task/a", "predict/b", "explain/c", "adapt/d")), encoding="utf-8")
    return root


def test_the_archive_has_everything_that_is_read_and_no_weights(campaign, tmp_path, capsys):
    archive = collect_results.pack(campaign / "jobs.jsonl", tmp_path / "out")
    into = collect_results.check(archive, tmp_path / "home")
    got = {p.relative_to(into).as_posix() for p in into.rglob("*") if p.is_file()} - {"FILES.json"}
    want = {p.relative_to(campaign).as_posix() for p in campaign.rglob("*") if p.is_file()}
    assert want - got == {"b-v5-x/task/a/checkpoint/weights.pt", "b-v5-x/task/a/work/resume.pt", "b-v5-x/predict/b/seal/part.parquet", "b-v5-x/farm/logs/a.log"} and not got - want
    assert np.array_equal(np.load(into / "b-v5-x/scores/b/wear.matwi.npz")["loss"], np.arange(4.0))
    more = collect_results.pack(campaign / "jobs.jsonl", tmp_path / "all", seals=True)
    with tarfile.open(more) as t:
        assert "b-v5-x/predict/b/seal/part.parquet" in t.getnames()


def test_a_damaged_archive_or_file_is_noticed_and_nothing_is_written_over(campaign, tmp_path):
    archive = collect_results.pack(campaign / "jobs.jsonl", tmp_path / "out")
    collect_results.check(archive, tmp_path / "home")
    with pytest.raises(FileExistsError):
        collect_results.check(archive, tmp_path / "home")
    with tarfile.open(archive) as t:
        held = {m.name: t.extractfile(m).read() for m in t.getmembers()}
    held["b-v5-x/report-1234/summary.md"] = b"# another"
    with tarfile.open(archive, "w:gz") as t:
        for name, blob in held.items():
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            t.addfile(info, io.BytesIO(blob))
    with pytest.raises(SystemExit, match="copy it again"):
        collect_results.check(archive, tmp_path / "two")
    archive.with_suffix(".sha256").unlink()
    with pytest.raises(SystemExit, match="1 files differ"):
        collect_results.check(archive, tmp_path / "three")


def test_the_state_of_a_campaign_is_read_where_its_fits_are(tmp_path):
    """Regression: V5 keeps its list above the folder of the campaign and V3 inside it. Every finished fit of V5 was reported as planned."""
    row = lambda name, i, data: dict(run_id=i, stage="task", output=f"{name}/task/{i}", scope=dict(fit=[dict(dataset="synthetic")], predict=[dict(dataset=data)]))
    for folder, name, data in (("b-old", "b-old", "matwi"), ("try", "b-v5-x", "synthetic")):
        at = tmp_path / "runs" / folder
        common.write(at / "jobs-1.jsonl", "".join(json.dumps(row(name, i, data)) + "\n" for i in "abcd"))
        root = tmp_path / "runs" if folder == name else at
        for i, s in (("a", dict(status="SUCCEEDED", seconds=5.0)), ("b", dict(status="BLOCKED", reason="no answer")), ("c", dict(status="RUNNING"))):
            common.write(root / name / "task" / i / "status.json", json.dumps(s))
    old, new = status.campaigns(tmp_path)
    assert (old["campaign"], old["synthetic"], new["campaign"], new["synthetic"]) == ("b-old", False, "try", True)
    for c in (old, new):
        assert c["states"] == {"SUCCEEDED": 1, "BLOCKED": 1, "STARTED, NOT FINISHED": 1, "PLANNED": 1} and c["wall_seconds"] == 5 and c["failed"] == [dict(run_id="b", stage="task", reason="no answer")]


# job files

def test_the_job_files_respect_the_cluster():
    files = sorted([*JOBS.glob("*.sbatch"), *JOBS.parent.glob("*.sbatch")])
    assert len(files) == 8 and {p.name: validate.job(p) for p in files} == {p.name: [] for p in files}


@pytest.mark.parametrize("old,new,why", [("--time=", "--time=9-", "more than the 24 h"), ("--job-name=p14-b-", "--job-name=other-", "has to begin with"), ("--export=NONE", "--export=ALL", "--export has to be NONE"),
                                         ("#!/bin/bash", "#!/bin/sh", "first line"), ("\n", "\r\n", "Windows line ends"), ("gpu_or_stop", "true", "does not test the GPU"), ("--cpus-per-task=", "--cpus-per-task=9", "cores, gpua100 allows"),
                                         ("set -uo pipefail", "set -uo pipefail\nscancel 1", "never stops another"), ("--partition=gpua100", "--partition=gpua1000", "unknown partition")])
def test_a_wrong_job_file_is_named_with_its_reason(tmp_path, old, new, why):
    text = (JOBS / "farm.sbatch").read_bytes().decode("utf-8")
    assert old in text
    path = tmp_path / "farm.sbatch"
    path.write_bytes(text.replace(old, new).encode("utf-8"))
    assert any(why in b for b in validate.job(path)), validate.job(path)


def test_a_list_out_of_order_is_noticed(tmp_path):
    path = tmp_path / "jobs.jsonl"
    rows = [dict(run_id="a", output="x/a", depends_on=["b"]), dict(run_id="b", output="x/a", depends_on=[])]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    bad, n = validate.listed(path)
    assert n == 2 and len(bad) == 3 and "needs b" in bad[0] and "where another row writes" in bad[1] and "book" in bad[2]


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_without_the_word_nothing_is_submitted(tmp_path):
    """The lines are printed; `sbatch` is a trap that would leave a trace"""
    (tmp_path / "jobs.jsonl").write_text("", encoding="utf-8")
    trap = tmp_path / "bin"
    trap.mkdir()
    (trap / "sbatch").write_text("#!/bin/bash\ntouch \"$(dirname \"$0\")/called\"\n", encoding="utf-8", newline="\n")
    say = lambda *more: subprocess.run(["bash", "-c", f'PATH="$(cd "$0" && pwd):$PATH" bash jobs/research/b/v5/submit.sh configs/research/b/v5/full.yaml "$1" {" ".join(more)}', trap.as_posix(), (tmp_path / "jobs.jsonl").as_posix()],
                                       cwd=ROOT, capture_output=True, text=True)
    r = say("--gpus 4 --rounds 2 --wave 0 --mps")
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and not (trap / "called").exists() and "nothing was submitted" in lines[-1]
    assert [("--array=0-3" in v, "afterany" in v) for v in lines[:-1]] == [(True, False), (True, True), (False, True)]
    assert say("--gpus 5").returncode == 2 and "at most four A100" in say("--gpus 5").stderr and say("--speed 1").returncode == 2


# time and failures

def test_a_fit_leaves_when_it_is_asked_and_goes_on_where_it_was(tmp_path, monkeypatch):
    def fit(folder, leave=None):
        torch.manual_seed(0)
        net = torch.nn.Linear(3, 1)
        monkeypatch.setattr(optim.Pace, "leave", leave)
        x = torch.randn(8, 3, generator=torch.Generator().manual_seed(1))
        step = lambda epoch, i, rng: [(net(x) - x.sum(1, keepdim=True)).square().mean()]
        r = optim.loop(net, optim.groups([(net, "new")]), step, None, optim.Schedule(epochs=4), 2, 17, "test", folder)
        return r, net.weight.detach().clone()
    whole, w = fit(tmp_path / "whole")
    gone, _ = fit(tmp_path / "parts", lambda: True)
    assert gone is None and (tmp_path / "parts/resume.pt").exists()
    r, p = fit(tmp_path / "parts")
    assert r.epoch == whole.epoch == 4 and torch.allclose(w, p, atol=1e-7) and not (tmp_path / "parts/resume.pt").exists()


def test_a_failure_is_forgotten_only_when_somebody_says_so(tmp_path):
    board = farm.Board(tmp_path, "one")
    (tmp_path / "failed" / "a").mkdir(parents=True, exist_ok=True)
    (tmp_path / "failed" / "a" / "1.json").write_text(json.dumps(dict(kind="code", reason="x")), encoding="utf-8")
    assert board.forgive(["b"]) == 0 and (tmp_path / "failed/a").exists()
    assert farm.Board(tmp_path, "two").forgive() == 1 and not (tmp_path / "failed/a").exists()
    assert len(list((tmp_path / "left").glob("failed-a-*/1.json"))) == 1  # the record itself is kept
    a = cli.checked(["--config", "c", "--stage", "status", "--manifest", "m", "--retry"])
    assert a.retry and cli.checked(["--config", "c", "--stage", "status", "--manifest", "m"]).retry is None


def test_an_encoder_that_is_not_there_is_named(tmp_path, capsys):
    text = (ROOT / "configs/research/b/encoder_registry.yaml").read_text(encoding="utf-8").replace("bc7d5ab40c02133386a28e2c127f35c17c86901d", "f" * 40)
    (tmp_path / "r.yaml").write_text(text, encoding="utf-8")
    assert fetch_encoders.main(["--registry", str(tmp_path / "r.yaml"), "--check", "--only", "mantis"]) == 1
    assert "WRONG  mantis" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        fetch_encoders.main(["--check", "--only", "resnet"])
