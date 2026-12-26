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
    table = lambda name: list(csv.DictReader(open(folder / name, encoding="utf-8")))
    assert {r["arm"] for r in table("interactions.csv") if r["explained"]} == {"unsupervised", "v3", "field"} and all(float(r["order_gap"]) < 1e-5 for r in table("interactions.csv") if r["arm"] == "field")
    assert table("conflicts.csv") and all(v["constant"] is not None for p in (state / "runs").glob("*/score/*/scores/*/wear.synthetic.json") for r in [json.loads(p.read_text())] if r["arm"] == "field"
                                          for v in __import__("wp13_evidence.evaluate", fromlist=["x"]).utility_rows(r))
    assert {r["looks"] for r in table("ages.csv")} == {"0", "1", "2"} and {r["arm"] for r in table("regimes.csv") if r["tempering"]} == {"plain", "unsupervised", "v3", "field"}
    folder = call("detect")
    alarms = table("alarms.csv")
    assert {(r["signal"], r["arm"]) for r in alarms if r["status"] == "scored"} >= {("surprise", "surprise"), ("status", "plain"), ("onset", "field")} and table("summary.csv")
    assert {r["switch"] for r in call("ablate")} == {"beta0", "shuffled_utility", "mean_utility"}
    folder = call("explain", "--task", "wear.synthetic")
    records = [json.loads(v) for p in folder.glob("*/*/records.jsonl") for v in p.read_text().splitlines()]
    schema = explanations.schema()
    assert any("age" in r and r["age"] > 0 for r in records)
    assert records and all(set(r) <= set(schema["properties"]) and set(schema["required"]) <= set(r) for r in records)
    assert all("cause" in " ".join(r["limitations"]) for r in records)
    # explanations speak about the forecast that was sealed, correction included
    assert {"random", "improvement", "uncertain", "assets"} <= set(table("deletions.csv")[0])
    row = {r.run_id: r for r in common.manifests.read_rows(campaign)}
    path = next(p for p in folder.glob("field/*/records.jsonl"))
    seal = next(r for r in row.values() if r.stage == "predict" and r.depends_on == (path.parent.name,))
    sealed = {p["query_id"]: p for p in common.artifacts.open_seal(state / "runs" / seal.output / "seal").predictions}
    wear = [json.loads(v) for v in path.read_text().splitlines() if '"task": "wear.synthetic"' in v]
    assert wear and all(r["forecast"] == pytest.approx(sealed[r["query_id"]]["point"]["wear.synthetic/mean"], rel=1e-5) for r in wear)
    assert (state / "runs" / row[path.parent.name].output / "calibration.json").exists()
    folder = call("transfer")
    few = [json.loads(v) for v in (folder / "few_shot.jsonl").read_text().splitlines()]
    assert {r["status"] for r in few} == {"scored", "unsupported"} and {r["method"] for r in few if r["status"] == "scored"} == {"prototypes", "linear", "frozen", "lora8", "local"}
    rows = table("summary.csv")
    assert {(r["method"], r["budget"]) for r in rows} >= {("frozen", "0"), ("frozen", "1"), ("local", "1")} and not any(r["method"] == "local" and r["budget"] == "0" for r in rows)
    call("transfer")  # a finished fold is read back, not repeated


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


@pytest.mark.parametrize("change", [dict(epochs=3), dict(arms=["best"]), dict(plain=dict(epoch=3)), dict(data=dict(datasets=[])), dict(comparisons=[["v3"]]), dict(scenarios=["outage"]), dict(amp="fp16"), dict(split=dict(by="tool")), dict(split=dict(by="device", folds=2)), dict(transfer=dict(tuned=["lora4"]))])
def test_a_wrong_setting_is_an_error(change):
    from wp13_evidence import config
    c = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        config.Config({**c, **change})


@pytest.mark.parametrize("name", ["full", "pilot", "tokens", "transfer", "device", "setting"])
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


def test_the_requirement_table_points_to_real_code_and_tests():
    rows = list(csv.DictReader(open(ROOT / "docs/research/b/requirements.csv", encoding="utf-8")))
    assert len({r["id"] for r in rows}) == len(rows) > 50
    for r in rows:
        assert not r["module"] or (ROOT / r["module"]).exists(), r["id"]
        assert r["status"].split(":")[0] in ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED", "FAILED"), r["id"]
        if r["fixture"]:
            file, name = r["fixture"].split("::")
            assert f"def {name}(" in (ROOT / "tests/research/b" / f"{file}.py").read_text(encoding="utf-8"), r["id"]
        assert r["blocker"] or r["status"] != "BLOCKED", r["id"]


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


def test_scripts_and_tests_of_this_track_change_no_import_path():
    """The repository allows that in one adapter only (`tests/test_repository.py`), and the scripts run as modules"""
    word = "sys." + "path"
    for folder in ("scripts/research/b", "tests/research/b", "wp13_evidence"):
        for path in (ROOT / folder).rglob("*.py"):
            assert word not in path.read_text(encoding="utf-8"), path
    for name in ("gpu_check", "support_matrix", "check_conditions"):
        r = subprocess.run([sys.executable, "-B", "-m", f"scripts.research.b.{name}", "--help"], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
