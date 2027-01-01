"""What carries a campaign on the cluster: the archive of the results, the check of the job files, leaving in time, and forgetting a failure whose cause is gone.
Nothing here talks to a scheduler."""

import importlib.util
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.research.b import choose_profile, collect_results, fetch_encoders, gpu_probe, status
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
    assert len(files) == 9 and {p.name: validate.job(p) for p in files} == {p.name: [] for p in files}


@pytest.mark.parametrize("old,new,why", [("--time=", "--time=9-", "more than the 24 h"), ("--job-name=p14-b-", "--job-name=other-", "has to begin with"), ("--export=NONE", "--export=ALL", "--export has to be NONE"),
                                         ("#!/bin/bash", "#!/bin/sh", "first line"), ("\n", "\r\n", "Windows line ends"), ("\ngpu_or_stop", "\ntrue", "does not test the GPU"), ("\nchecked_or_stop", "\ntrue", "without a passed check"), ("--cpus-per-task=", "--cpus-per-task=9", "cores, gpua100 allows"),
                                         ("set -uo pipefail", "set -uo pipefail\nscancel 1", "never stops another"), ("--partition=gpua100", "--partition=gpua1000", "unknown partition"),
                                         ("--exclude=ruche-gpu13,ruche-gpu16", "--exclude=ruche-gpu13", "may get ruche-gpu16")])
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
    other = (tmp_path / "other.jsonl").as_posix()
    (tmp_path / "other.jsonl").write_text("", encoding="utf-8")
    r = say(f"--gpus 4 --rounds 2 --wave 0 --exclude ruche-gpu11 --also configs/research/b/v5/transfer.yaml {other}")
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and not (trap / "called").exists() and "nothing was submitted" in lines[-1]
    farms, ends = lines[:-3], lines[-3:-1]
    # every GPU has a chain of its own, no farm may get a broken node, and every campaign is sealed after the last farm
    assert [(f"--array={i // 2} " in v, "afterany" in v) for i, v in enumerate(farms)] == [(True, i % 2 == 1) for i in range(8)]
    assert all("ruche-gpu13" in v and "ruche-gpu16" in v and "ruche-gpu11" in v and "--wave 0" in v and f"--also configs/research/b/v5/transfer.yaml" in v for v in farms)
    assert [("finish.sbatch" in v, v.count("JOB"), n in v) for v, n in zip(ends, ("v5/full.yaml", "v5/transfer.yaml"))] == [(True, 4, True)] * 2
    assert say("--gpus 5").returncode == 2 and "at most four A100" in say("--gpus 5").stderr and say("--speed 1").returncode == 2


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
@pytest.mark.parametrize("script,farm", [("v5/submit.sh", "p14-b-v5-farm"), ("submit.sh", "p14-b-train")])
def test_a_second_farm_is_never_submitted(tmp_path, script, farm):
    """Regression: `squeue | grep -q` under pipefail fails if grep has found its line and leaves while squeue still writes. That meant `no farm is queued`, and so did a scheduler that did not answer."""
    trap = tmp_path / "bin"
    trap.mkdir()
    (tmp_path / "jobs.jsonl").write_text("", encoding="utf-8")
    write = lambda name, text: (trap / name).write_text(f"#!/bin/bash\n{text}\n", encoding="utf-8", newline="\n")
    write("sbatch", 'touch "$(dirname "$0")/called"; echo 1')
    write("python3", "exit 0")
    say = lambda: subprocess.run(["bash", "-c", f'PATH="$(cd "$0" && pwd):$PATH" bash jobs/research/b/{script} configs/research/b/v5/full.yaml "$1" --submit', trap.as_posix(), (tmp_path / "jobs.jsonl").as_posix()], cwd=ROOT, capture_output=True, text=True)
    write("squeue", f"echo {farm}; for i in {{1..20000}}; do echo another-job-$i || exit 1; done")
    r = say()
    assert r.returncode == 2 and "queued already" in r.stderr and not (trap / "called").exists()
    write("squeue", "exit 1")
    r = say()
    assert r.returncode == 2 and "does not answer" in r.stderr and not (trap / "called").exists()
    write("squeue", "echo somebody-elses-job")
    assert say().returncode == 0 and (trap / "called").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_the_data_come_to_the_node_without_what_no_loader_opens(tmp_path):
    """Regression: the archive has no folder `common`, so copying failed every time and all farms read thousands of small files over the network"""
    state, disk = tmp_path / "state", tmp_path / "disk"
    for name in ("data", "cache/tokens", "extracted", "windows", "raw"):
        (state / name).mkdir(parents=True)
        (state / name / "x").write_text(name, encoding="utf-8")
    disk.mkdir()
    script = r"""S=$(cd "$0" && pwd); NODE_DISK=$(cd "$1" && pwd); export P14_STATE=$S P14_EXTRACTED=$S/extracted P14_WINDOWS=$S/windows P14_COMMON_CACHE=$S/common HCDG_RAW=$S/raw SLURM_JOB_ID=1
eval "$(sed -n '/^near() {/,/^}/p' jobs/research/b/v5/env.sh)"; near; echo "$P14_STATE $P14_WINDOWS"; cat "$P14_STATE/data/x" "$P14_STATE/cache/tokens/x" "$P14_EXTRACTED/x" "$P14_WINDOWS/x" "$HCDG_RAW/x"
"""
    r = subprocess.run(["bash", "-c", script, state.as_posix(), disk.as_posix()], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "GB copied to" in r.stdout and r.stdout.splitlines()[1].count("/p14-b") == 2 and r.stdout.endswith("datacache/tokensextractedwindowsraw"), (r.stdout, r.stderr)


def shell(script, *paths, **more):
    """Runs a piece of bash with the functions of the two environment files, but without what they load"""
    take = "for f in unchanged checked_or_stop; do eval \"$(sed -n \"/^$f() {/,/^}/p\" jobs/research/b/env.sh)\"; done; "
    return subprocess.run(["bash", "-c", take + script, *(p.as_posix() for p in paths)], cwd=ROOT, capture_output=True, text=True, **more)


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="no bash or git here")
def test_no_job_starts_without_a_passed_check_of_its_code(tmp_path):
    """A mark holds for its commit and for later ones that differ only in what the profile fills in"""
    repo, state = tmp_path / "repo", tmp_path / "state"
    (state / "checks").mkdir(parents=True)
    names = ("wp13_evidence/model.py", "configs/research/b/v5/hardware.yaml", "configs/research/b/v5/arms.yaml", "configs/research/b/v5/losses.yaml")
    for n in names:
        (repo / n).parent.mkdir(parents=True, exist_ok=True)
        (repo / n).write_text("a\n", encoding="utf-8", newline="\n")
    git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "core.autocrlf=false", *a], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    commit = lambda: (git("add", "-A"), git("commit", "-q", "-m", "x"), git("rev-parse", "HEAD"))[-1]
    ask = lambda: shell('P14_STATE=$(cd "$1" && pwd); cd "$0"; checked_or_stop; echo started', repo, state)
    git("init", "-q")
    first = commit()
    r = ask()
    assert r.returncode == 4 and "NOT CHECKED" in r.stderr and "started" not in r.stdout
    (state / "checks" / first).write_text("job 1", encoding="utf-8")
    assert "started" in ask().stdout
    (repo / names[0]).write_text("b\n", encoding="utf-8", newline="\n")
    r = ask()
    assert r.returncode == 4 and "differ from the commit" in r.stderr  # what runs is what was committed
    git("checkout", "-q", "--", ".")
    for changed, fine in ((names[1:3], True), (names[3:], False)):
        for n in changed:
            (repo / n).write_text("b\n", encoding="utf-8", newline="\n")
        commit()
        assert ("started" in ask().stdout) == fine, changed


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_the_check_marks_a_commit_only_if_every_step_has_passed(tmp_path):
    """The end of check.sbatch with made-up exit codes: all steps ran and gave 0, one failed, the GPU failed and nothing else ran"""
    text = (JOBS / "check.sbatch").read_text(encoding="utf-8")
    end, every = text[text.index("echo; bad=0"):], "gpu gpu_v5 tests plan preflight rehearsal transfer"
    assert re.findall(r"^ *step (\w+) ", text, re.M) == every.split()
    for names, codes, passed in ((every, "0 0 0 0 0 0 0", True), (every, "0 0 0 0 0 1 0", False), (every, "0 0 0 1 0 0 0", False), ("gpu", "0", False), ("gpu", "1", False)):
        for n in names.split():
            (tmp_path / f"{n}.log").write_text("tests/a.py: exit 0\nwhy", encoding="utf-8")
        (tmp_path / "abc").unlink(missing_ok=True)
        r = shell(f'LOG=$(cd "$0" && pwd); MARKS=$LOG commit=abc SLURM_JOB_ID=1 names=({names}) codes=({codes})\n{end}', tmp_path)
        assert (r.returncode == 0, (tmp_path / "abc").exists(), "NOT PASSED" not in r.stdout) == (passed,) * 3, r
    assert [n in text for n in ("scripts.research.b.gpu_check ", "scripts.research.b.gpu_check_v5 ", "--junitxml", "timeout 90m", "faulthandler_timeout", "plan_check --results", "xargs", "rehearsal fixture", "rehearsal-transfer fixture")] == [True] * 9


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


# a step that was killed

def half_done(folder, names):
    """What an attempt leaves behind that ended between its results and its last word"""
    for n in names:
        path = folder / n
        path.mkdir(parents=True) if "." not in n else path.write_text("first")
        if "." not in n:
            (path / "numbers").write_text("first")
    (folder / "work").mkdir()
    (folder / "work" / "resume.pt").write_text("training goes on from here")


def test_a_step_that_was_killed_after_its_results_can_be_done_again(tmp_path):
    """A teacher writes its weights and then forecasts for minutes. A job that ended in between could never be finished: the second attempt refused to replace the weights, and all that needs it stood still"""
    from types import SimpleNamespace as Bag

    from wp13_evidence import common, jobs, teacher

    class Step(jobs.Job):
        def __init__(self, folder):
            self.folder, self.row, self.device = folder, Bag(run_id="r", stage="teacher"), "cpu"

        def run_teacher(self):
            about = dict(scope="s", config_digest="c", code="k", schema=common.contracts.SCHEMA_VERSION)
            d = common.checkpoint(self.folder / "checkpoint", {"weights.pt": b"second"}, about)
            teacher.write_shard(self.folder / "shard", [], about, {})
            assert (self.folder / "work" / "resume.pt").exists(), "training has to go on from where it was"
            return dict(checkpoint=d)
    folder = tmp_path / "teacher" / "r"
    half_done(folder, jobs.ONCE)
    common.status(folder, "RUNNING", run_id="r", stage="teacher")
    assert Step(folder).run()["status"] == "SUCCEEDED"
    assert (folder / "checkpoint" / "weights.pt").read_bytes() == b"second"
    left = list((folder / "left").iterdir())
    assert len(left) == 1 and {p.name for p in left[0].iterdir()} == set(jobs.ONCE), "nothing is deleted"
    assert all((p if p.is_file() else p / "numbers").read_text() == "first" for p in left[0].iterdir())
    # a finished step is left alone, and one that has nothing to put away gets no such folder
    assert Step(folder).run()["status"] == "SUCCEEDED" and len(list((folder / "left").iterdir())) == 1
    new = tmp_path / "teacher" / "n"
    (new / "work").mkdir(parents=True)
    (new / "work" / "resume.pt").write_text("")
    assert Step(new).run()["status"] == "SUCCEEDED" and not (new / "left").exists()


def test_everything_that_is_written_only_once_can_be_put_away():
    """The list of names is compared with what the steps of both models really write"""
    import re
    from pathlib import Path

    import wp13_evidence
    from wp13_evidence import jobs
    root = Path(wp13_evidence.__file__).parent
    source = "".join((root / n).read_text(encoding="utf-8") for n in ("jobs.py", "v5/jobs.py"))
    once = set(re.findall(r"(?:checkpoint|save_model|write_shard|seal)\((?:[^\n\"]*, )?self\.folder / \"(\w+)\"", source))
    assert once == {"checkpoint", "shard", "table", "seal"}
    assert set(jobs.ONCE) == once | {"again", "gradient_audit.json", "gradient_audit.parquet"}  # the audit and the copy that a new process reads


def test_a_crash_below_python_names_its_place_in_the_log(tmp_path):
    """An access violation leaves no exception. Without a word in the log nobody could tell it from a process that the system has ended"""
    import sys
    log = tmp_path / "r.log"
    code = f"import faulthandler, threading\nfrom wp13_evidence.v5 import farm\ndef the_place(*a): faulthandler._sigsegv()\nfarm._child(the_place, 0, {str(log)!r}, threading.Event(), 1.0)"
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, timeout=120)
    said = log.read_text(encoding="utf-8", errors="replace")
    assert r.returncode != 0 and "the_place" in said and re.search("atal", said)


# nodes that broke

GPU_JOBS = [p for p in sorted([*JOBS.glob("*.sbatch"), *JOBS.parent.glob("*.sbatch")]) if "--gres=gpu" in p.read_text(encoding="utf-8")]


def test_no_gpu_job_goes_to_a_node_that_broke_before(tmp_path, monkeypatch):
    """notes/bad_gpu_nodes.md of the HMM repository: ruche-gpu13 and ruche-gpu16"""
    assert validate.broken() == {"ruche-gpu13", "ruche-gpu16"} and len(GPU_JOBS) == 8
    assert all(set(validate.options(p.read_text(encoding="utf-8"))["exclude"].split(",")) >= validate.broken() for p in GPU_JOBS)
    more = tmp_path / "bad_nodes.txt"
    more.write_text((JOBS.parent / "bad_nodes.txt").read_text(encoding="utf-8") + "ruche-gpu11  2027-01-02  broke\n", encoding="utf-8")
    monkeypatch.setattr(validate, "BROKEN", more)
    assert all(any("ruche-gpu11" in b for b in validate.job(p)) for p in GPU_JOBS)


NODE = r"""cd "$2"; take() { for f in "$@"; do eval "$(sed -n "/^$f() {/,/^}/p" jobs/research/b/env.sh)"; done; eval "$(grep '^bad_nodes()' jobs/research/b/env.sh)"; }
take bad_node gpu_sound gpu_or_stop; S=$(cd "$0" && pwd); export P14_BAD_NODES=$S/bad; PATH="$S/bin:$PATH"
"""


def pretend(tmp_path, **programs):
    (tmp_path / "bin").mkdir(exist_ok=True)
    for name, text in programs.items():
        (tmp_path / "bin" / name.replace("_", "-")).write_text(f"#!/bin/bash\n{text}\n", encoding="utf-8", newline="\n")
    return lambda script: subprocess.run(["bash", "-c", NODE + script, tmp_path.as_posix(), "x", ROOT.as_posix()], capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_a_broken_node_is_remembered_and_a_broken_program_is_not(tmp_path):
    name = 'echo ruche-gpu15'
    run = pretend(tmp_path, hostname=name, nvidia_smi="echo card", python='echo "the GPU is sound"')
    r = run("gpu_or_stop; echo works; bad_nodes")
    assert r.returncode == 0 and r.stdout.splitlines()[-2:] == ["works", "ruche-gpu13,ruche-gpu16"]
    run = pretend(tmp_path, python='echo "ModuleNotFoundError: torch"; exit 1')
    r = run("gpu_or_stop; echo works")
    assert r.returncode == 2 and not (tmp_path / "bad").exists(), "the environment is wrong, not the node"
    run = pretend(tmp_path, python='echo "the GPU is NOT sound: answer 7 differs from the first one"; exit 1')
    r = run("gpu_or_stop echo moved; echo works")
    assert r.returncode == 3 and "moved" in r.stdout and "works" not in r.stdout and "BAD GPU NODE: ruche-gpu15: answer 7 differs" in r.stderr
    assert "answer 7 differs" in (tmp_path / "bad/ruche-gpu15").read_text(encoding="utf-8")
    run = pretend(tmp_path, python="exit 99")  # a later job on the same node is not even asked
    r = run("gpu_or_stop; echo works")
    assert r.returncode == 3 and "on the list" in r.stderr and run("bad_nodes").stdout.strip() == "ruche-gpu13,ruche-gpu15,ruche-gpu16"
    run = pretend(tmp_path, hostname="echo ruche-gpu12", nvidia_smi="exit 9")
    assert run("gpu_or_stop").returncode == 3 and "does not answer" in (tmp_path / "bad/ruche-gpu12").read_text(encoding="utf-8")


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_a_farm_gives_its_node_a_second_chance_and_then_moves(tmp_path):
    """The end of farm.sbatch with a pretended farm: it ends with 9 when the GPU failed under its fits"""
    text = (JOBS / "farm.sbatch").read_text(encoding="utf-8")
    move, body = text[text.index("elsewhere() {"):text.index("REST=(")], text[text.index("trap '"):]
    script = f"""cd "$1"; S=$(cd "$0" && pwd); PATH="$S/bin:$PATH"; set -uo pipefail; CONFIG=c LIST=l SHARED=1 REST=(--wave 0); SLURM_JOB_PARTITION=gpua100 SLURM_CPUS_PER_TASK=8 SLURM_ARRAY_TASK_ID=2
MOVED=$2 SLURM_JOB_END_TIME=$(($(date +%s) + $3)); mps() {{ echo on; }}; mps_off() {{ echo off; }}; bad_nodes() {{ echo ruche-gpu13; }}; bad_node() {{ echo "bad: $1"; }}
gpu_sound() {{ return $(cat "$S/sound"); }}
{move}{body}"""
    (tmp_path / "bin").mkdir()
    write = lambda name, text: (tmp_path / "bin" / name).write_text(f"#!/bin/bash\n{text}\n", encoding="utf-8", newline="\n")
    write("sbatch", 'echo "$*" > "$(dirname "$0")/../moved"; echo 4711')
    write("python", 'd=$(dirname "$0")/..; echo "$*" >> $d/calls; n=$(wc -l < $d/calls); set -- $(cat $d/codes); exit ${!n}')

    def farm_(codes, sound=0, moved=0, left=7200):
        for n in ("calls", "moved"):
            (tmp_path / n).unlink(missing_ok=True)
        (tmp_path / "codes").write_text(codes), (tmp_path / "sound").write_text(str(sound))
        r = subprocess.run(["bash", "-c", script, tmp_path.as_posix(), ROOT.as_posix(), str(moved), str(left)], capture_output=True, text=True)
        calls = (tmp_path / "calls").read_text().splitlines()
        return r.returncode, len(calls), "bad: " in r.stdout, (tmp_path / "moved").read_text().strip() if (tmp_path / "moved").exists() else None, calls[0]
    code, n, bad, moved, call = farm_("0 0")
    assert (code, n, bad, moved) == (0, 1, False, None) and call.endswith("--stage farm --manifest l --device cuda --require-cuda --threads 1 --wave 0")
    assert farm_("9 0")[:4] == (0, 2, False, None)  # one crash ends all clients of the shared service; the node is fine
    code, n, bad, moved, _ = farm_("9 9")
    assert (code, n, bad) == (9, 2, True) and moved == "--parsable --exclude=ruche-gpu13 --partition=gpua100 --cpus-per-task=8 --array=2 jobs/research/b/v5/farm.sbatch --moved 1 c l --wave 0"
    code, n, _, moved, _ = farm_("9 0", sound=3)
    assert (code, n) == (9, 1) and moved  # the longer test has found it
    assert farm_("9 9", moved=1)[3] is None and farm_("9 9", left=600)[3] is None and farm_("1 0")[:4] == (1, 1, False, None)


def test_the_probe_of_a_gpu_sees_what_one_small_question_does_not():
    ticks, good = iter(range(100)), torch.ones(4)
    clock = lambda: float(next(ticks))
    after = lambda n, bad: (lambda k=iter(range(100)): bad if next(k) >= n else good)
    assert gpu_probe.answers("cpu", 20, clock=clock, work=after(99, good)) is None
    assert gpu_probe.answers("cpu", 20, clock=clock, work=after(5, torch.tensor([1, 1, 1, float("nan")]))) == "answer 6 is not finite"
    assert gpu_probe.answers("cpu", 20, clock=clock, work=after(7, good + 1e-6)) == "answer 8 differs from the first one"
    assert gpu_probe.errors("0\n") == gpu_probe.errors("[N/A]\n") == 0 and gpu_probe.errors("2\n1\n") == 3
    assert gpu_probe.occupied(39 * 2 ** 30, 40 * 2 ** 30) is None and "12 of 40 GB" in gpu_probe.occupied(28 * 2 ** 30, 40 * 2 ** 30)
    assert gpu_probe.main(["--device", "cpu", "--seconds", "0.2", "--share", "0.6"]) == 0
    assert torch.cuda.is_available() or gpu_probe.main(["--seconds", "0", "--share", "0"]) == 1


# one job instead of three, and every GPU for itself

@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash here")
def test_the_first_job_does_everything_up_to_the_hours_of_the_campaign(tmp_path):
    text = (JOBS / "start.sbatch").read_text(encoding="utf-8")
    body = text[text.index("for part in"):]
    assert all(f"/{n}.sbatch" in body for n in ("tokens", "check", "profile"))
    script = f"""cd "$0"; bash() {{ echo "ran $1"; [[ "$1" != *"$FAILS"* ]]; }}; commit=abc P14_STATE=$0/state
{body}"""
    run = lambda fails: subprocess.run(["bash", "-c", f"FAILS={fails}\n{script}", tmp_path.as_posix()], capture_output=True, text=True)
    r = run("none")
    assert r.returncode == 0 and [v.split("/")[-1] for v in r.stdout.splitlines() if v.startswith("ran")] == ["tokens.sbatch", "check.sbatch", "profile.sbatch"] and "READY" in r.stdout
    r = run("check")
    assert r.returncode == 1 and "profile" not in r.stdout and "STOPPED" in r.stdout
    (tmp_path / "state/checks").mkdir(parents=True)
    (tmp_path / "state/checks/abc").write_text("passed")
    r = run("none")
    assert "ran jobs/research/b/v5/check.sbatch" not in r.stdout and "profile.sbatch" in r.stdout


def test_the_better_profile_is_chosen_and_fills_in_what_a_person_would(tmp_path):
    pack = lambda stage, **gain: dict(stage=stage, size="base", rates=gain, gain=gain)
    alone = dict(code="x", mps=False, raw={"1": 2.0, "4": 3.0}, packs=dict(a=pack("joint", **{"1": 1.0}), b=pack("ssl", **{"1": 1.0})), flop_layers=14, workers=4, reserve_gb=dict(base=5.5, small=2.0))
    shared = dict(alone, mps=True, raw={"1": 1.9, "5": 7.0}, packs=dict(a=pack("joint", **{"1": 1.0, "5": 3.7})), workers=5)
    for name, p in (("b-v5-profile", alone), ("b-v5-profile-mps", shared)):
        (tmp_path / f"{name}.json").write_text(json.dumps(p), encoding="utf-8")
    best, rate = choose_profile.choose(tmp_path)
    assert best["mps"] and best["chosen"] == "b-v5-profile-mps.json" and max(rate.values()) == 7.0 and best["packs"]["a"]["gain"]["5"] == 3.7 and "b" in best["packs"]
    files = tmp_path / "files"
    files.mkdir()
    for n in ("hardware.yaml", "arms.yaml"):
        shutil.copy(ROOT / "configs/research/b/v5" / n, files / n)
    before = {n: (files / n).read_text(encoding="utf-8").splitlines() for n in ("hardware.yaml", "arms.yaml")}
    choose_profile.write(best, files)
    import yaml
    h, a = (yaml.safe_load((files / n).read_text(encoding="utf-8")) for n in ("hardware.yaml", "arms.yaml"))
    assert (h["workers"], a["flop_layers"]) == (5, 14) and h["reserve_gb"] == dict(small=2.0, base=5.5, large=12.0)
    changed = {n: sum(x != y for x, y in zip(before[n], (files / n).read_text(encoding="utf-8").splitlines(), strict=True)) for n in before}
    assert changed == {"hardware.yaml": 2, "arms.yaml": 1}
    (tmp_path / "b-v5-profile.json").write_text(json.dumps(dict(alone, code="y")), encoding="utf-8")
    with pytest.raises(SystemExit, match="different code"):
        choose_profile.choose(tmp_path)
