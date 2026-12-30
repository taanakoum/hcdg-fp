"""The studies on SYNTHETIC tools: they read finished rows, change one thing at a time and count tools, not queries."""

import json

import numpy as np
import pytest

from p14_common import manifests
from p14_common.contracts import ContractError
from test_a_run import cli, finished  # noqa: F401  (the same finished rows)
from wp12_research import run, studies, worlds


def cells(gain, tools=10, seeds=(17, 43)):
    """Fabricated scores: level_only at 1 + noise per tool, full better by `gain`."""
    rng = np.random.default_rng(0)
    base = {f"T{t}": 1 + 0.2 * rng.normal() for t in range(1, tools + 1)}
    make = lambda d: {s: {t: dict(energy=v - d + 0.01 * s) for t, v in base.items()} for s in seeds}
    return {("level_only", "natural", "path"): make(0), ("full", "natural", "path"): make(gain)}


def test_a_contrast_counts_tools_and_averages_seeds_first():
    c = studies.contrast(cells(0.1), ("level_only", "natural", "path"), ("full", "natural", "path"), "energy", (17, 43))
    assert c["improvement"] == pytest.approx(0.1) and c["tools"] == c["improved"] == 10 and c["interval"][0] == pytest.approx(0.1)
    assert c["sign_flip_p"] == pytest.approx(2 / 2 ** 10)
    worse = studies.contrast(cells(-0.1), ("level_only", "natural", "path"), ("full", "natural", "path"), "energy", (17, 43))
    assert worse["improvement"] == pytest.approx(-0.1) and worse["improved"] == 0


def test_a_tool_without_every_seed_or_with_a_missing_score_is_left_out():
    d = cells(0.1)
    del d[("full", "natural", "path")][43]["T3"]
    d[("level_only", "natural", "path")][17]["T5"]["energy"] = None
    c = studies.contrast(d, ("level_only", "natural", "path"), ("full", "natural", "path"), "energy", (17, 43))
    assert c["tools"] == 8 and not {"T3", "T5"} & set(c["per_tool"])
    assert studies.contrast(cells(0.1, tools=2), ("level_only", "natural", "path"), ("full", "natural", "path"), "energy", (17, 43)) is None


def test_legacy_reports_average_repeated_folds_and_reject_a_missing_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    rows = []
    for fold in (1, 2):
        scope = dict(role="development", fit=[["x", "x/A"]], predict=[["x", "x/T1"]], sealed=[], fold=fold)
        r = manifests.RunRow("a", "forecast", "cfg", scope, 17, "natural", "full", code="0" * 40)
        rows.append(r)
        where = run.folder(r)
        manifests.set_status(where, "SUCCEEDED")
        manifests.write_atomic(where / "scores/natural-path.json", json.dumps(dict(summary=dict(energy=dict(mean=float(fold))), queries=3, failed=0)))
    path = tmp_path / "jobs.jsonl"
    manifests.write_rows(path, rows)
    def cell():
        return studies.collect([path])[0]["full", "natural", "path"]
    assert cell()[17]["T1"]["folds"] == [1, 2] and studies.averaged(cell(), [17], "energy") == {"T1": 1.5}
    (run.folder(rows[1]) / "scores/natural-path.json").unlink()
    assert cell()[17]["T1"]["incomplete"] and studies.averaged(cell(), [17], "energy") == {}


def test_earlier_models_are_compared_on_the_same_tools(tmp_path):
    data = {("full", "natural", "registered"): {s: {f"T{t}": dict(absolute_error=300.0 + t, log_score=3.0, interval_score=10.0) for t in range(1, 6)} for s in (17, 43)}}
    old = {"step 9": {f"T{t}": dict(absolute_error=400.0 + t, log_score=3.5, interval_score=12.0) for t in range(2, 9)},
           "elapsed life": {f"T{t}": dict(absolute_error=600.0 + t, interval_score=9.0) for t in range(1, 11)}}
    (tmp_path / "old.json").write_text(json.dumps(dict(per_tool=old)))
    got = {(c["control"].split("/")[0], c["score"]): c for c in studies.earlier(data, tmp_path / "old.json", (17, 43))}
    assert set(got) == {("step 9", "log_score"), ("step 9", "absolute_error"), ("step 9", "interval_score"), ("elapsed life", "absolute_error")}
    c = got["step 9", "absolute_error"]
    assert c["improvement"] == pytest.approx(100) and c["tools"] == 4 and c["seeds"] == [17, 43]


def test_convergence_rollout_and_explanation_use_the_stored_model(finished, monkeypatch):  # noqa: F811
    state, _ = finished
    jobs = state / "jobs/primary.jsonl"
    monkeypatch.setenv("P14_STATE", str(state))
    monkeypatch.setattr(studies, "LADDER", dict(particles=[dict(particles=32), dict(particles=64)], seeds=[dict(noise=0), dict(noise=1), dict(noise=0)]))
    base = ["--config", str(run.ROOT / "configs/research/a/fixture.yaml"), "--manifest", str(jobs), "--row", "0", "--device", "cpu", "--threads", "2"]
    with pytest.raises(ContractError, match="one row"):
        studies.one_row(type("A", (), dict(manifest=str(jobs), row=None, candidate=None)))
    assert run.main([*base, "--stage", "filter"]) == 0
    body = json.loads(next((state / "studies").glob("convergence-*.json")).read_text())
    first, other, last = body["ladders"]["seeds"]
    shifts = ("risk_change_p95", "median_shift_p95_s", "mean_shift_p95_s", "wear_shift_p95_um")
    assert all(first[k] == last[k] == 0 for k in shifts)  # same noise, same forecast
    assert other["wear_shift_p95_um"] > 0 and other["mean_shift_p95_s"] > 0  # both queries are far from the limit: every risk is zero
    assert body["code"]["commit"] and body["ladders"]["particles"][0]["share_risk_below_001"] <= 1
    assert run.main([*base, "--stage", "explain"]) == 0
    out = json.loads(next((state / "studies").glob("explain-*.json")).read_text())["forecasts"]
    assert set(out) == {"as read", "between", "within", "none"} and len({len(v) for v in out.values()}) == 1
    assert [r["query"] for r in out["none"]] == [r["query"] for r in out["as read"]]
    assert run.main([*base, "--stage", "rollout", "--pass", "4"]) == 0


def test_history_and_long_steps_are_studied_on_a_finished_row(finished, monkeypatch):  # noqa: F811
    from wp12_research import resolution
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(state))
    read = run.read_config
    monkeypatch.setattr(run, "read_config", lambda p: dict(read(p), resolution=dict(steps=4, rows=4, paths=8)))
    monkeypatch.setattr(resolution.study.__wrapped__, "__defaults__", (2, 400, dict(trained=(0.2,), left_out=(0.4,)), (0.3,), (1, 4), None))
    base = ["--config", str(run.ROOT / "configs/research/a/fixture.yaml"), "--manifest", str(state / "jobs/primary.jsonl"), "--row", "0", "--device", "cpu", "--threads", "2"]
    assert run.main([*base, "--stage", "resolution"]) == 0
    r = json.loads(next((state / "studies").glob("resolution-*.json")).read_text())
    assert set(r["methods"]) == {"1 substeps", "4 substeps", "learned long step"} and r["never_trained_on"] == [0.3, 0.5] and r["trained"]["steps"] == 4
    assert all(0 <= v["left_out"]["partition_probability"] <= 1 and isinstance(v["left_out"]["accepted"], bool) for v in r["methods"].values())
    assert run.main([*base, "--stage", "conditioning"]) == 0
    h = json.loads(next((state / "studies").glob("conditioning-*.json")).read_text())
    assert h["asset"] == "S1" or "S1" in h["asset"]
    assert "history" in h and "dependence" in h


def test_the_report_is_made_of_scored_rows_only(finished, tmp_path):  # noqa: F811
    state, _ = finished
    jobs = state / "jobs/primary.jsonl"
    cli(state, "--stage", "score", "--manifest", jobs)
    cli(state, "--stage", "report", "--manifest", jobs, "--out", tmp_path)
    body = json.loads((tmp_path / "nonastreda-development.json").read_text())
    assert body["primary"] == {} and body["status"]["full"] == dict(succeeded=1, rows=1)  # one tool is no comparison
    row = next(r for r in body["table"] if (r["candidate"], r["scenario"], r["protocol"]) == ("full", "natural", "path"))
    r = manifests.read_rows(jobs)[0]
    assert row["energy"] == json.loads((state / "runs" / r.run_id / "scores/natural-path.json").read_text())["summary"]["energy"]["mean"]
    assert "| full | natural |" in (tmp_path / "nonastreda-development.md").read_text()


def test_the_report_compares_the_primary_pair_tool_by_tool_with_its_diagnostics(tmp_path, monkeypatch):
    """Invented scores of ten tools: `full` is better by 0.1 everywhere, by 2 um eight passes later, and equal at the same block."""
    from types import SimpleNamespace
    seeds, data = (17, 43, 101), {}
    for n, gain in (("level_only", 0.0), ("full", 0.1)):
        for scenario in ("natural", "anchored", "matched")[:3 if gain else 2]:
            cell = lambda f: {s: {f"T{t}": f(t) for t in range(1, 11)} for s in seeds}
            data[n, scenario, "path"] = cell(lambda t: dict(energy=0.5 + 0.01 * t - gain, variogram=1.0))
            data[n, scenario, "registered"] = cell(lambda t: dict(log_score=4.0 - gain, absolute_error=300.0 + t - 10 * gain))
            data[n, scenario, "ahead"] = cell(lambda t: {"absolute_error_8 passes": 15.0 + t - 20 * gain, "absolute_error_16 passes": None if t == 1 else 20.0})
            data[n, scenario, "same"] = cell(lambda t: dict(energy=0.4))
            data[n, scenario, "progress"] = cell(lambda t: dict(log_density=9.0 - 5 * gain, crps_every_gap=6.0 - 10 * gain))
    # one more objective: worse on both sides; and three long-lived tools that are missed by more when no other long-lived tool was seen
    data["energy_only", "anchored", "path"] = {17: {f"T{t}": dict(energy=0.9) for t in range(1, 11)}}
    data["energy_only", "natural", "registered"] = {17: {f"T{t}": dict(log_score=9.0) for t in range(1, 11)}}
    few = lambda e: {("full", "anchored", "path"): {17: {f"T{t}": dict(energy=e) for t in (3, 9, 10)}}}
    arms = {"forecast": data, "long-lived held": few(0.8), "others held": few(0.5)}
    monkeypatch.setattr(studies, "collect", lambda paths, stage="forecast": (arms[stage], {}))
    monkeypatch.setattr(manifests, "read_rows", lambda p: [])
    config = dict(seeds=seeds, dataset="none")
    args = SimpleNamespace(manifest="x.jsonl", config=str(run.ROOT / "configs/research/a/full.yaml"), out=str(tmp_path))
    assert studies.report(args, config) == 0
    b = json.loads((tmp_path / "nonastreda-development.json").read_text())
    c = b["primary"]["sensors only, shared damage: energy"]
    assert c["control"] == "level_only/natural/path" and c["candidate"] == "full/matched/path" and abs(c["improvement"] - 0.1) < 1e-9 and c["improved"] == 10 and c["seeds"] == list(seeds)
    d = b["diagnostics"]["measured anchor: wear 8 passes later, error in um"]
    assert abs(d["improvement"] - 2) < 1e-9 and d["tools"] == 10 and b["diagnostics"]["measured anchor: wear 16 passes later, error in um"]["tools"] == 9
    text = (tmp_path / "nonastreda-development.md").read_text()
    e = b["diagnostics"]["measured anchor: log density of the changes (nats)"], b["diagnostics"]["sensors only, own damage: CRPS at every later reading (um)"]
    assert [round(v["improvement"], 6) for v in e] == [0.5, 1.0]
    assert {r["candidate"]: r["not_beaten"] for r in b["trade_off"]} == {"full": True, "energy_only": False}
    assert [(r["tool"], r["without_others"], r["without_long_lived"]) for r in b["long_lived"]] == [("T10", 0.5, 0.8), ("T3", 0.5, 0.8), ("T9", 0.5, 0.8)]
    assert "| energy_only | 0.900 | 9.000 | yes |" in text and "| T9 | anchored | energy | 0.500 | 0.800 |" in text
    assert "### Diagnostics of the same pair" in text and "| measured anchor: wear 8 passes later, error in um | 20.5 | 18.5 | 2.00 |" in text


def test_cohorts_never_share_a_store_digest_and_each_is_kept_as_soon_as_it_is_done(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from wp12_research import fixture
    a, b = (fixture.setting("null", 0, tools=4, seed=s) for s in (100, 106))
    assert a[2].digest != b[2].digest and a[2].digest == fixture.setting("null", 0, tools=4, seed=100)[2].digest
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    done = []

    class Fake:
        def __init__(self, world, seed, where, small, tools):
            self.about = world.name, seed, tools

        def check(self, name):
            done.append((name, *self.about))
            yes = worlds.CHECKS[name].found
            return dict(check=name, world=self.about[0], cohort=self.about[1], tools=self.about[2], expected=yes, control=1.0, candidate=0.9, gain=0.1 * yes, found=yes, worse=False)

    monkeypatch.setattr(worlds, "Setting", Fake)
    config = run.read_config(run.ROOT / "configs/research/a/fixture.yaml")
    assert studies.simulate(SimpleNamespace(row=3, tool="speed"), config) == 0 and len(done) == 3
    assert studies.simulate(SimpleNamespace(row=3, tool="plain", sizes="10,30"), config) == 0
    plain = [c for c, v in worlds.CHECKS.items() if v.world.name == "plain"]
    assert len(done) == 2 * 3 * len(plain) and len(set(done)) == len(done)  # the first three were stored
    body = {(r["check"], r["tools"]): r for r in json.loads((tmp_path / "studies/synthetic.json").read_text())["summary"]}
    assert body["speed", 10]["found"] == 3 and body["no-acceleration", 30]["found"] == 0 and body["speed", 30]["cohorts"] == 3
    with pytest.raises(ContractError, match="no check"):
        studies.simulate(SimpleNamespace(row=1, tool="nothing"), config)
