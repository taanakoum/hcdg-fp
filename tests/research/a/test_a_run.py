"""The command line end to end on SYNTHETIC tools, with scoring in a process of its own."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from p14_common import manifests
from p14_common.contracts import ContractError
from wp12_research import run, scenarios

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/research/a/fixture.yaml"


def cli(state, *args, ok=True):
    env = dict(os.environ, P14_STATE=str(state), OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
    out = subprocess.run([sys.executable, "-B", "-m", "wp12_research.run", "--config", str(CONFIG), *map(str, args)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert (out.returncode == 0) == ok, out.stdout[-2000:] + out.stderr[-3000:]
    return out.stdout + out.stderr


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    state = tmp_path_factory.mktemp("state")
    cli(state, "--stage", "prepare", "--dirty", "--out", state / "jobs")
    log = cli(state, "--stage", "ablate", "--manifest", state / "jobs/primary.jsonl", "--device", "cpu", "--threads", 2)
    return state, log


def test_a_row_is_fitted_forecast_sealed_and_scored_in_another_process(finished):
    state, _ = finished
    rows = manifests.read_rows(state / "jobs/primary.jsonl")
    assert [r.candidate for r in rows] == ["full", "level_only"]
    cli(state, "--stage", "score", "--manifest", state / "jobs/primary.jsonl")
    for r in rows:
        where = state / "runs" / r.run_id
        assert manifests.get_status(where)["status"] == "SUCCEEDED" and not (where / "lock").exists()
        seals = sorted(p.name for p in (where / "sealed").iterdir())
        assert seals == (["anchored", "matched", "natural"] if r.candidate == "full" else ["anchored", "natural"])
        for s in seals:
            body = json.loads((where / "scores" / f"{s}-path.json").read_text())
            assert body["failed"] == 0 and body["queries"] > 5 and body["summary"]["energy"]["mean"] > 0
        assert json.loads((where / "fit.json").read_text())["hardware"]["device"] == "cpu"


def test_a_finished_row_is_left_alone_and_forecasts_need_a_checkpoint(finished, tmp_path):
    state, _ = finished
    assert "[1/" not in cli(state, "--stage", "resume", "--manifest", state / "jobs/primary.jsonl", "--device", "cpu")
    log = cli(tmp_path, "--stage", "predict", "--manifest", state / "jobs/primary.jsonl", "--row", 0, "--device", "cpu", ok=False)
    assert "no checkpoint" in log


def test_a_changed_configuration_does_not_run_under_an_old_row(finished, monkeypatch):
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(state))
    c = run.read_config(CONFIG)
    names, _ = run.beside(CONFIG)
    row = manifests.read_rows(state / "jobs/primary.jsonl")[0]
    c["settings"]["law"]["steps"] = 21
    with pytest.raises(ContractError, match="another configuration"):
        run.fitted(row, c, names, "cpu")


def test_no_silent_processor_when_a_gpu_was_asked_for(tmp_path):
    cli(tmp_path, "--stage", "prepare", "--dirty", "--out", tmp_path / "jobs")
    log = cli(tmp_path, "--stage", "train", "--manifest", tmp_path / "jobs/primary.jsonl", "--row", 0, "--device", "cuda", "--require-cuda", ok=False)
    assert "CUDA is not available" in log


def test_two_writers_cannot_share_a_row(finished, monkeypatch, tmp_path):
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    c = run.read_config(CONFIG)
    row = manifests.read_rows(state / "jobs/primary.jsonl")[0]
    (tmp_path / "runs" / row.run_id).mkdir(parents=True)
    (tmp_path / "runs" / row.run_id / "lock").write_text("")
    with pytest.raises(ContractError, match="another job"):
        run.execute(row, c, run.beside(CONFIG)[0], "cpu")


def test_a_job_that_is_told_to_stop_leaves_a_row_that_can_go_on(finished, monkeypatch, tmp_path):
    """The scheduler ends a job with SIGTERM. The row must not stay locked."""
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    row, old = manifests.read_rows(state / "jobs/primary.jsonl")[0], signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(run, "fitted", lambda *a, **k: signal.raise_signal(signal.SIGTERM))
    try:
        with pytest.raises(SystemExit):
            run.run_rows(argparse.Namespace(config=CONFIG, manifest=str(state / "jobs/primary.jsonl"), row=0, candidate=None, device="cpu", require_cuda=False, minutes=None), run.read_config(CONFIG), "resume")
    finally:
        signal.signal(signal.SIGTERM, old)
    where = tmp_path / "runs" / row.run_id
    assert not (where / "lock").exists() and manifests.get_status(where)["status"] == "RUNNING"


def test_every_registered_candidate_has_valid_settings_and_its_own_identity():
    from p14_common.contracts import digest
    from wp12_research.train import identity
    c = run.read_config(ROOT / "configs/research/a/full.yaml")
    names, extra = run.beside(ROOT / "configs/research/a/full.yaml")
    keys = {n: digest(identity(run.settings(c, v))) for n, v in names.items()}
    assert len(set(keys.values())) == len(keys) >= 30  # no candidate is another one under a second name
    for group in extra.values():
        for s in group:
            scenarios.scenario(s)
    assert all(v.get("control", "full") in names for v in names.values())


def test_the_development_splits_seal_one_tool_each_and_forecast_every_tool_once():
    s = run.development_splits()
    assert len(s) == 10 and len({v.predict[0] for v in s}) == 10 and len({v.sealed[0] for v in s}) == 10
    assert all(len(v.fit) == 8 and v.predict[0] != v.sealed[0] and v.role == "inner" for v in s)
    assert {v.fold: v.predict[0].name.split("/")[-1] for v in s} == {0: "T10", 1: "T3", 2: "T2", 3: "T6", 4: "T4", 5: "T1", 6: "T7", 7: "T5", 8: "T8", 9: "T9"}


def test_blocks_are_known_where_the_passes_have_them():
    w, a = run.world("nonastreda"), run.development_splits()[4].predict[0]
    b = run.blocks_of(w.records, a)
    assert set(b.values()) == {"B1", "B2", "B3", "B4"} and all(q.split("/")[1].endswith(v) for q, v in b.items())
    assert set(run.protocols(dict(path_scale=(1.0, 2.0, 3.0)), True)) - set(run.protocols(dict(path_scale=(1.0, 2.0, 3.0)))) == {"ahead", "same"}


def test_outer_splits_are_never_scored(finished, monkeypatch):
    import dataclasses
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(state))
    row = manifests.read_rows(state / "jobs/primary.jsonl")[0]
    with pytest.raises(ContractError, match="outer"):
        run.score_row(dataclasses.replace(row, scope=dict(row.scope, role="outer")), "synthetic-positive")


def violations(x, s, at="$"):
    """The part of JSON Schema that docs/research/a/inference.schema.json uses."""
    kinds = dict(string=str, integer=int, number=(int, float), object=dict, array=list, boolean=bool, null=type(None))
    types = [s["type"]] if isinstance(s.get("type"), str) else s.get("type", [])
    if types and not any(isinstance(x, kinds[k]) and (k == "boolean" or not isinstance(x, bool)) for k in types):
        return [f"{at}: {type(x).__name__} is not {types}"]
    out = [f"{at}: {x!r}"] if "const" in s and x != s["const"] or "pattern" in s and isinstance(x, str) and not re.search(s["pattern"], x) or "minimum" in s and x < s["minimum"] else []
    if isinstance(x, dict):
        known, other = s.get("properties", {}), s.get("additionalProperties", True)
        out += [f"{at}: no {k}" for k in s.get("required", ()) if k not in x] + [f"{at}: unknown {k}" for k in x if k not in known and other is False]
        out += [m for k, v in x.items() for m in violations(v, known.get(k, other if isinstance(other, dict) else {}), f"{at}.{k}")]
    return out + ([m for k, v in enumerate(x) for m in violations(v, s["items"], f"{at}[{k}]")] if isinstance(x, list) and "items" in s else [])


def test_sealed_forecasts_follow_the_published_schema(finished):
    state, _ = finished
    schema = json.loads((run.ROOT / "docs/research/a/inference.schema.json").read_text(encoding="utf-8"))
    lines = [json.loads(v) for p in (state / "runs").glob("*/sealed/*/predictions.jsonl") for v in p.read_text(encoding="utf-8").splitlines()]
    assert lines and [m for v in lines for m in violations(v, schema)] == []
    undocumented = {k for v in lines for k in v["point"]} - set(schema["properties"]["point"]["properties"])
    assert not undocumented
    assert violations(dict(lines[0], seed="17", extra=1), schema) == ["$: unknown extra", "$.seed: str is not ['integer']"]


def test_the_local_queue_finishes_a_list_reports_failures_and_goes_on_where_it_stopped(tmp_path):
    cli(tmp_path, "--stage", "prepare", "--dirty", "--out", tmp_path / "jobs")
    jobs = tmp_path / "jobs/primary.jsonl"
    rows = manifests.read_rows(jobs)
    lock = tmp_path / "runs" / rows[1].run_id / "lock"  # as if another job had the second row
    lock.parent.mkdir(parents=True)
    lock.touch()

    def queue():
        env = dict(os.environ, P14_STATE=str(tmp_path), CUDA_VISIBLE_DEVICES="")
        return subprocess.run([sys.executable, "-B", "-m", "scripts.research.a.local_queue", "--manifests", str(jobs), "--config", str(CONFIG), "--workers", "2", "--cpu-only"],
                              cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    first = queue()
    assert first.returncode == 1 and "2 rows to do" in first.stdout and "1 failed: ['primary[1]']" in first.stdout, first.stdout + first.stderr
    lock.unlink()
    second = queue()
    assert second.returncode == 0 and "1 rows to do" in second.stdout and "finished; 0 failed" in second.stdout, second.stdout + second.stderr
    assert all(manifests.get_status(tmp_path / "runs" / r.run_id)["status"] == "SUCCEEDED" for r in rows)


def test_a_card_that_is_hidden_is_no_card(monkeypatch):
    """PyTorch 2.7 answers is_available() with True and counts zero devices when CUDA_VISIBLE_DEVICES is empty."""
    import torch

    from wp12_research.hardware import cuda_ready
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert not cuda_ready()
    with pytest.raises(ContractError, match="CUDA is not available"):
        run.device_of(argparse.Namespace(device="cuda", require_cuda=True), dict(settings={}))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert cuda_ready()
