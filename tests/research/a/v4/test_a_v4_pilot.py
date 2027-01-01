"""The pilot (V4, III.2): processes start together, count what they do, and the choice weighs throughput against memory."""

import json

import pytest
from p14_common import manifests
from p14_common.contracts import ContractError
from wp12_research import run
from wp12_research.v4 import config, jobs, pilot

V4 = "configs/research/a/v4/full.yaml"


def entry(tried, per_update, mb, per_query=1.0):
    n = int(tried.split("+")[0])
    return dict(tried=tried, workers=n, recompute=pilot.HOW[tried.partition("+")[2]], card_mb=mb, stages={s: dict(seconds_per_update=per_update, seconds_per_look=per_update) for s in pilot.STAGES}, forecast=dict(seconds_per_query=per_query))


def test_the_smallest_number_within_five_percent_that_fits_is_recommended():
    c = config.read(V4)
    tried = [entry("1", 1.0, 2000), entry("4", 1.2, 8000), entry("8", 1.6, 16000), entry("10", 1.95, 20000), entry("8+norecompute", 1.0, 31000), dict(tried="12", workers=12, failed="out of memory")]
    best, order = pilot.recommend(tried, c, 32000)
    assert best["tried"] == "8" and order["10"] < order["8"] < order["4"] < order["1"] and "8+norecompute" not in order  # 10 is less than 5 % better; the last one leaves no room
    assert pilot.recommend(tried, c, 40000)[0]["tried"] == "8+norecompute"
    with pytest.raises(ContractError, match="fits"):
        pilot.recommend(tried[-1:], c, 32000)
    s = pilot.seconds(tried[0], c)
    assert s["joint"] == 60 * (2 * 8 + 1) and set(s) == {*pilot.STAGES, "forecast"}


def test_the_joint_stage_is_weighed_over_its_thirds():
    """32, 64 and 128 particles for a third of the epochs each; an update costs 1 s and 1 s more for every 32 particles."""
    assert pilot.of_the_stage(2.0, 5.0, dict(first=32, last=128)) == pytest.approx((2 + 3 + 5) / 3)
    assert pilot.of_the_stage(2.0, 3.0, dict(first=32, last=64)) == pytest.approx((2 + 3 + 3) / 3)
    assert pilot.of_the_stage(2.0, 2.1, dict(first=12, last=12)) == 2.1


def test_the_trial_with_mps_and_a_job_that_starts_again_get_folders_of_their_own(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    rooms = [pilot.own_room(tmp_path, m) for m in (False, True, False)]
    assert [r.name for r in rooms] == ["77", "77-mps", "77.2"]
    for r in rooms:
        (r / "4").mkdir()  # the same trial in each of them


def test_two_processes_run_every_stage_together_and_store_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    small = config.fixture(config.read(V4))
    w = run.world(small.full["dataset"])
    got = jobs.manifest(small, w.store().digest, "0" * 40, run.splits(jobs.v31_of(small)[0] | dict(dataset=small.full["dataset"])), ("a43",))
    manifests.write_rows(tmp_path / "jobs.jsonl", [r for v in got.values() for r in v])
    assert pilot.main(["--config", V4, "--manifest", str(tmp_path / "jobs.jsonl"), "--device", "cpu", "--fixture", "--try", "2", "--window", "0.5"]) == 0
    out = json.loads((tmp_path / "v4/pilot/pilot.json").read_text())
    m = out["tried"][0]
    assert out["workers"] == 2 and set(out["stage_seconds"]) == {*pilot.STAGES, "forecast"} and all(v > 0 for v in out["stage_seconds"].values())
    assert all(m["stages"][s]["updates_per_minute"] > 0 for s in pilot.STAGES) and m["forecast"]["queries_per_minute"] > 0
    joint = m["stages"]["joint"]
    assert min(joint["with_first_particles"], joint["with_last_particles"]) <= joint["seconds_per_update"] <= max(joint["with_first_particles"], joint["with_last_particles"]) and pilot.GROWN not in m["stages"]
    assert not [p for p in (tmp_path / "checkpoints").glob("v4-*")]  # what the pilot trains is not a result
    rows = manifests.read_rows(tmp_path / "jobs.jsonl")
    h = jobs.plan([r for r in rows if r.stage != "physics"], dict(out["stage_seconds"], other=1.0), 1, 2)
    assert h["hours"] > 0


def test_what_does_not_fit_is_tried_with_two_processes_fewer():
    c, how = config.read(V4), lambda t: pilot.smaller(t, 32000, 40000)
    full, none = entry("10+norecompute", 1.0, 31000), dict(tried="10+lives", workers=10, failed="out of memory")
    assert how(full) == "8+norecompute" and how(none) == "8+lives" and how(entry("10", 1.0, 20000)) is None
    assert how(dict(entry("10", 1.0, 20000), host_mb_of_one=4000)) == "8"  # the memory of the node counts too
    assert how(dict(tried="10", workers=10, failed="ValueError")) is None and how(dict(tried="5", workers=5, failed="out of memory")) is None
    fast = entry("6+norecompute", 1.0, 20000)
    assert pilot.recommend([entry("10", 2.0, 9000), full, fast], c, 32000)[0]["tried"] == "6+norecompute"  # fewer processes that start half as much
    with pytest.raises(SystemExit):
        pilot.main(["--config", V4, "--manifest", "x", "--try", "10+half"])
