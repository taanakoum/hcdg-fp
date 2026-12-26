"""The command line end to end on the fixture campaign, and the walls around it."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/b/fixture.yaml"


@pytest.fixture(scope="module")
def state(tmp_path_factory):
    folder = tmp_path_factory.mktemp("state")
    old = os.environ.get("P14_STATE")
    os.environ["P14_STATE"] = str(folder)
    yield folder
    os.environ.pop("P14_STATE") if old is None else os.environ.__setitem__("P14_STATE", old)


@pytest.fixture(scope="module")
def campaign(state):
    from wp13_evidence import run
    manifest = run.main(["--config", str(CONFIG), "--stage", "preflight"])
    run.main(["--config", str(CONFIG), "--stage", "resume", "--manifest", str(manifest)])
    return manifest


def test_every_stage_runs_and_leaves_a_status(campaign, state):
    from wp13_evidence import common
    rows = common.manifests.read_rows(campaign)
    assert {r.stage for r in rows} == {"pretrain", "train", "teacher", "gain", "calibrate", "predict", "seal", "score"}
    for r in rows:
        s = common.manifests.get_status(state / "runs" / r.output)
        assert s["status"] == "SUCCEEDED" and s["run_id"] == r.run_id and s["device"] == "cpu"
    index = json.loads((state / "runs" / next(r for r in rows if r.stage == "seal").output / "index.json").read_text())
    assert len(index["seals"]) == sum(r.stage == "predict" for r in rows)


def test_report_ablation_explanations_and_transfer(campaign, state):
    from wp13_evidence import common, explanations, run
    call = lambda stage, *more: run.main(["--config", str(CONFIG), "--stage", stage, "--manifest", str(campaign), *more])
    folder = call("report")
    rows = list(csv.DictReader(open(folder / "comparisons.csv", encoding="utf-8")))
    assert {(r["control"], r["candidate"]) for r in rows} == {("unsupervised", "field"), ("plain", "v3"), ("v3", "field")}
    over = list(csv.DictReader(open(folder / "overview.csv", encoding="utf-8")))
    assert {"constant", "elapsed", "plain", "field"} <= {r["arm"] for r in over} and json.loads((folder / "summary.json").read_text())["synthetic"] is True
    assert {r["switch"] for r in call("ablate")} == {"beta0", "shuffled_utility", "mean_utility"}
    folder = call("explain", "--task", "wear.synthetic")
    records = [json.loads(v) for p in folder.glob("*/*/records.jsonl") for v in p.read_text().splitlines()]
    schema = explanations.schema()
    assert records and all(set(r) <= set(schema["properties"]) and set(schema["required"]) <= set(r) for r in records)
    assert all("cause" in " ".join(r["limitations"]) for r in records)
    # explanations speak about the forecast that was sealed, correction included
    row = {r.run_id: r for r in common.manifests.read_rows(campaign)}
    path = next(p for p in folder.glob("field/*/records.jsonl"))
    seal = next(r for r in row.values() if r.stage == "predict" and r.depends_on == (path.parent.name,))
    sealed = {p.query_id: p for p in common.artifacts.open_seal(state / "runs" / seal.output / "seal").predictions}
    wear = [json.loads(v) for v in path.read_text().splitlines() if '"task": "wear.synthetic"' in v]
    assert wear and all(r["forecast"] == pytest.approx(sealed[r["query_id"]].point["wear.synthetic/mean"], rel=1e-5) for r in wear)
    assert (state / "runs" / row[path.parent.name].output / "calibration.json").exists()
    folder = call("transfer")
    few = [json.loads(v) for v in (folder / "few_shot.jsonl").read_text().splitlines()]
    assert {r["status"] for r in few} >= {"unsupported"}


def test_a_finished_job_is_not_repeated_and_a_wrong_row_is_refused(campaign):
    from wp13_evidence import run
    call = lambda stage, row: run.main(["--config", str(CONFIG), "--stage", stage, "--manifest", str(campaign), "--row", row])
    call("train", "1")
    with pytest.raises(SystemExit):
        call("score", "1")
    with pytest.raises(SystemExit):
        run.main(["--config", str(CONFIG), "--stage", "train", "--manifest", str(campaign)])


def test_a_job_waits_for_what_it_needs(state, tmp_path):
    from wp13_evidence import common, run
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    c["name"] = "b-early"
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(c), encoding="utf-8")
    m = run.main(["--config", str(p), "--stage", "preflight"])
    rows = common.manifests.read_rows(m)
    with pytest.raises(RuntimeError, match="finish first"):
        run.main(["--config", str(p), "--stage", "score", "--manifest", str(m), "--row", "all"])
    s = common.manifests.get_status(state / "runs" / next(r for r in rows if r.stage == "score").output)
    assert s["status"] == "FAILED" and "finish first" in s["reason"]


def test_flags_change_what_is_executed(state, tmp_path):
    from wp13_evidence import run
    import torch
    with pytest.raises(RuntimeError):
        run.main(["--config", str(CONFIG), "--stage", "preflight", "--require-cuda"])
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            run.main(["--config", str(CONFIG), "--stage", "preflight", "--device", "cuda"])
    before = torch.get_num_threads()
    run.main(["--config", str(CONFIG), "--stage", "simulate", "--threads", "1"])
    assert torch.get_num_threads() == 1
    torch.set_num_threads(before)


@pytest.mark.parametrize("change", [dict(epochs=3), dict(arms=["best"]), dict(plain=dict(epoch=3)), dict(data=dict(datasets=[])), dict(comparisons=[["v3"]]), dict(scenarios=["outage"]), dict(amp="fp16")])
def test_a_wrong_setting_is_an_error(change):
    from wp13_evidence import config
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        config.Config({**c, **change})


@pytest.mark.parametrize("name", ["full", "pilot", "tokens"])
def test_the_registered_configurations_are_valid(name, state):
    from wp13_evidence import config
    c = config.load(CONFIG.with_name(f"{name}.yaml"))
    assert c.model["dim"] == 256 and c.model["layers"] == 6 and c.encoders["signal"] == "mantis" and c.encoders["image"] == "dinov2"
    assert c.encoders["text"] == ("words" if name == "pilot" else "qwen3")
    assert c.variants("signal") == (["clean", "hide1"] if name == "pilot" else ["clean", "hide1", "hide2", "hide3", "hide4", "noise10", "noise20"]) and "blur1" not in c.variants("signal")


@pytest.mark.parametrize("world", ["task", "redundant", "xor", "null"])
def test_the_recovery_study_differs_in_its_world_only(world, state):
    from wp13_evidence import config, synthetic
    c, first = (config.load(CONFIG.with_name(f"synthetic-{w}.yaml")) for w in (world, "task"))
    assert c.data["world"] == world and world in synthetic.WORLDS and c.name == f"b-synthetic-{world}"
    assert {k: v for k, v in c.values.items() if k not in ("name", "data")} == {k: v for k, v in first.values.items() if k not in ("name", "data")}


def test_the_package_imports_without_the_foundation_and_without_the_other_track():
    """Importing needs neither; using the foundation when it is missing stops with a typed error"""
    code = ("import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in ('p14_common', 'wp12_research'): raise ModuleNotFoundError(name)\n"
            "sys.meta_path.insert(0, Block())\n"
            "from wp13_evidence import ports, common\n"
            "try: common.contracts\n"
            "except common.FoundationMissing: print('typed')\n")
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "typed", r.stderr
    source = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "wp13_evidence").glob("*.py"))
    assert "wp12_research" not in source and "scheduler" not in source.replace("optimizer, scheduler", "")
