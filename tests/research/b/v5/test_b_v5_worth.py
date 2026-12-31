"""What a source was worth, on tables small enough to compute by hand, and what a campaign says about its own time and gaps"""

import dataclasses
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from wp13_evidence import common, optim, scores
from wp13_evidence.v5 import cost, farm, jobs, scoring, worth
from wp13_evidence.views import EDGES

NONE = np.nan
FIRST = {(m, s): k for k, (m, s, _) in enumerate(EDGES)}


def columns(rows, **more):
    """Arrays of a table from [(asset, query, seed, {(source, given): value})]"""
    g = np.full((len(rows), len(EDGES)), NONE)
    for i, (*_, gains) in enumerate(rows):
        for k, v in gains.items():
            g[i, FIRST[k]] = v
    return {"asset": np.array([r[0] for r in rows]), "query": np.array([r[1] for r in rows]), "seed": np.array([r[2] for r in rows]), "gain/0": g} | more


def spread(rows):
    return columns(rows)["gain/0"]


# descriptions of gains

def test_a_forecast_that_promises_more_than_it_gets_is_told_so():
    """Asset a has nine looks and asset b one: both weigh the same"""
    rows = [("a", f"a{i}", 17, {(0, 0): 0.2}) for i in range(9)] + [("b", "b0", 17, {(0, 0): 0.6})]
    said = spread([(*r[:3], {(0, 0): 0.5}) for r in rows])
    t = columns(rows, **{"belief/0": said, "error/temper/0": np.array([0.1] * 9 + [-0.3])})
    (r,) = worth.regimes(t, task="wear")
    assert (r["task"], r["source"], r["assets"]) == ("wear", 0, 2)
    assert r["utility"] == pytest.approx(0.4) and r["believed"] == pytest.approx(0.5) and r["gap"] == pytest.approx(-0.1) and r["tempering"] == pytest.approx(-0.1)
    assert r["gap_low"] <= r["gap"] <= r["gap_high"] and r["tempering_better"] == 1  # of two assets
    del t["belief/0"]
    assert worth.regimes(t) == [] and worth.regimes(dict(asset=t["asset"])) == []


def test_gains_by_the_age_of_what_is_known():
    rows = [("a", "a0", 17, {(1, 0): 1.0}), ("a", "a1", 17, {(1, 0): 3.0}), ("b", "b0", 17, {(1, 0): 5.0})]
    t = columns(rows, age=np.array([[0, 0.0], [2, 120.0], [2, 60.0]]), **{"gain_hat/0": spread([("", "", 0, {(1, 0): v}) for v in (1.0, 2.0, 5.0)]), "constant/0": spread([("", "", 0, {(1, 0): 1.0})] * 3)})
    fresh, old = worth.ages(t, arm="v5")
    assert (fresh["looks"], fresh["assets"], fresh["realized"]) == (0, 1, 1.0) and fresh["explained"] is None  # the constant is right already: nothing is left to explain
    assert (old["looks"], old["seconds"], old["assets"], old["realized"], old["predicted"]) == (2, 90.0, 2, 4.0, 3.5)
    assert old["explained"] == pytest.approx(1 - 0.5 / 10)  # squared errors 1 and 0 against 4 and 16
    del t["age"]
    assert worth.ages(t) == []


def scored(rows):
    return SimpleNamespace(arrays=lambda: columns(rows))


def test_two_tasks_can_want_opposite_things():
    """Wear and life of the same looks: opposite gains. Two seeds of one task agree completely, which is what makes the first number readable."""
    gains = {(0, 0): 1.0, (1, 0): 2.0, (2, 0): 3.0, (0, 2): -1.0}
    rows = lambda sign, seed: [(a, f"{a}{i}", seed, {k: sign * (v + i) if v > 0 else sign * v for k, v in gains.items()}) for a in "ab" for i in range(3)]
    found = worth.conflicts({("wear.nonastreda", "v5", "natural"): scored(rows(1, 17) + rows(1, 43)), ("life.nonastreda", "v5", "natural"): scored(rows(-1, 17)), ("life.nonastreda", "v5", "hidden"): scored(rows(1, 17)),
                             ("wear.matwi", "v5", "natural"): scored(rows(1, 17))})
    by = {(r["task_a"], r["task_b"]): r for r in found}
    assert set(by) == {("life.nonastreda", "wear.nonastreda"), ("wear.nonastreda", "wear.nonastreda")}  # one seed has nothing to agree with, and data sets share no looks
    mixed, same = by["life.nonastreda", "wear.nonastreda"], by["wear.nonastreda", "wear.nonastreda"]
    assert mixed["assets"] == 2 and mixed["rank"] == pytest.approx(-1) and mixed["opposite"] == 1.0
    assert same["rank"] == pytest.approx(1) and same["opposite"] == 0.0


def test_a_task_of_two_data_sets_meets_the_tasks_of_each():
    """Regression: the fault of a bearing belongs to two data sets, and its gains were never compared with those of the lifetime of the same bearing"""
    rows = lambda assets, sign: [(a, f"{a}-{i}", 17, {(0, 0): sign * (1.0 + i), (1, 0): sign * (4.0 + i)}) for a in assets for i in range(3)]
    found = worth.conflicts({("fault.bearing", "v5", "natural"): scored(rows(("cwru/a", "xjtu/b", "xjtu/c"), 1)), ("life.xjtu", "v5", "natural"): scored(rows(("xjtu/b", "xjtu/c"), -1))})
    (r,) = found
    assert (r["dataset"], r["task_a"], r["task_b"], r["assets"], r["opposite"]) == ("xjtu", "fault.bearing", "life.xjtu", 2, 1.0) and r["rank"] == pytest.approx(-1)


def test_the_true_worth_of_a_source_stands_beside_the_learned_one():
    """Two units of loss are one normalized unit. The rows of a table that was normalized by zero are left out."""
    rows = [("a", f"a{i}", 17, {(0, 0): g, (0, 2): 0.0}) for i, g in enumerate((0.5, 1.0, 1.5))] + [("b", "b0", 17, {(0, 0): 9.0})]
    t = columns(rows, loss=np.array([4.0, 4.0, 4.0, 1.0]), normalized=np.array([2.0, 2.0, 2.0, 0.0]), **{"gain_hat/0": spread([("", "", 0, {(0, 0): g, (0, 2): 0.0}) for g in (0.5, 1.0, 1.5)] + [("", "", 0, {(0, 0): 9.0})])})
    truth = lambda g: np.array([g if k == FIRST[0, 0] else 0.0 for k in range(len(EDGES))])
    known = {f"a{i}": (truth(g), 3.0) for i, g in enumerate((1.0, 2.0, 3.0))} | {"b0": (truth(1.0), 0.0)}
    alone, second, every = worth.recoveries(t, known, arm="v5")
    assert (alone["source"], alone["given"], alone["assets"]) == (0, 0, 1) and alone["truth"] == alone["realized"] == alone["predicted"] == 1.0  # 1, 2, 3 in units of two
    assert (second["given"], second["truth"]) == (2, 0.0)
    assert every["source"] == "all" and every["loss"] == 2.0 and every["least_loss"] == 1.5 and every["rank"] == pytest.approx(1) and every["explained"] == pytest.approx(1)
    assert worth.recoveries({k: v[3:] for k, v in t.items()}, known) == []


# the list of seals

def test_a_seal_names_what_will_never_come_and_waits_for_the_rest(tmp_path):
    """One forecast is there, one fit cannot be answered by the data, one failed for good and takes the forecast above it with it. Nothing is hidden."""
    row = lambda i, stage="predict", needs=(): SimpleNamespace(run_id=i, stage=stage, candidate=f"arm-{i}", seed=17, scope=dict(fold="f0"), scenario="natural", depends_on=tuple(needs), output=f"c/{i}")
    rows = [row("good"), row("fit", "joint"), row("above", needs=["fit"]), row("silent"), row("late")]
    top = row("s", "seal", ["good", "above", "silent", "late"])
    job = object.__new__(jobs.Job)
    job.rows, job.row, job.root, job.folder, job.config = {r.run_id: r for r in [*rows, top]}, top, tmp_path, tmp_path / top.output, SimpleNamespace(name="c")
    common.status(tmp_path / "c/good", "SUCCEEDED", run_id="good")
    board, sealed = farm.Board(tmp_path / "c" / "farm", "test"), []
    for _ in range(farm.AGAIN["code"] + 1):
        board.fail("fit", "code", "Traceback\nFloatingPointError: the loss is not finite")
    board.fail("silent", "unsupported", "no_label_compatible_output")
    with pytest.MonkeyPatch.context() as p:
        p.setattr(common.artifacts, "open_seal", lambda path: sealed.append(path) or SimpleNamespace(digest="d1"))
        with pytest.raises(RuntimeError, match="late is ready"):
            job.run_seal()
        assert not (job.folder / "index.json").exists()
        common.status(tmp_path / "c/late", "SUCCEEDED", run_id="late")
        assert job.run_seal() == dict(seals=2, missing=2, failed_audits=0)
    index = json.loads((job.folder / "index.json").read_text(encoding="utf-8"))
    assert [s["run_id"] for s in index["seals"]] == ["good", "late"] and index["digest"] == common.contracts.digest(index["seals"])
    said = {m["run_id"]: m for m in index["missing"]}
    assert (said["above"]["state"], said["silent"]["state"]) == ("blocked", "unsupported")
    assert said["silent"]["reason"] == "no_label_compatible_output" and "stands on a fit" in said["above"]["reason"] and said["above"]["arm"] == "arm-above"


# time

def test_a_fit_says_where_its_time_went(tmp_path, monkeypatch):
    """Two epochs of three updates, a pause, two more. A clock that ticks by one at every look: training and judging are counted apart, also over the pause."""
    ticks = iter(range(10 ** 6))
    monkeypatch.setattr(optim.time, "time", lambda: float(next(ticks)))
    torch.manual_seed(0)
    fit = lambda **more: optim.loop(net, optim.groups([(net, "new")]), lambda e, i, g: iter([net(torch.ones(1, 1)).square().sum()]), lambda e: 1.0 / (e + 1), optim.Schedule(epochs=4, patience=9, steps=3), 7, 0, "x", folder=tmp_path, **more)
    net = torch.nn.Linear(1, 1, bias=False)
    assert fit(stop_after=2) is None
    t = fit().timing
    assert (t["updates"], t["validations"], t["whole"]) == (12, 4, 7)  # a whole pass has seven updates, although this schedule makes three of them
    assert t["training"] >= 4 and t["judging"] == 4.0


def test_a_profile_with_the_shared_service_is_another_file(tmp_path, monkeypatch):
    """Processes that take turns and processes that compute at once are two machines: neither measurement may replace the other"""
    row = SimpleNamespace(run_id="a", stage="joint", candidate="v5", output="p/a", budget=dict(model=dict(width=8)))
    common.status(tmp_path / "p/a", "SUCCEEDED", run_id="a", seconds=30.0, peak_bytes=2 ** 31, gpu=None)
    common.write(tmp_path / "p/a/history.json", json.dumps(dict(result=dict(timing=dict(updates=4, training=8.0, validations=2, judging=3.0, whole=40)))))
    l = SimpleNamespace(root=tmp_path, rows=[row], about=dict(a=dict(size="base")), book=dict(code="code:x"), folder=tmp_path / "p")
    config, ran, asked = SimpleNamespace(name="p", digest="d", hardware={}), [], []
    monkeypatch.setattr(jobs, "world_of", lambda c: None)
    monkeypatch.setattr(cost, "matched", lambda *a: asked.append(a) or dict(v5=90, one_layer=10, each_more=10, layers=9))  # has a test of its own
    supervise = lambda *a, **more: ran.append(more)
    monkeypatch.delenv("CUDA_MPS_PIPE_DIRECTORY", raising=False)
    alone = cost.profile(config, l, SimpleNamespace(device="cpu"), supervise)
    monkeypatch.setenv("CUDA_MPS_PIPE_DIRECTORY", str(tmp_path))
    shared = cost.profile(config, l, SimpleNamespace(device="cpu"), supervise)
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["p-mps.json", "p.json"] and (alone["mps"], shared["mps"]) == (False, True) and len(ran) == 2 == len(asked)
    assert alone["flop_layers"] == 9 == json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["flop_layers"]
    (m,) = alone["kinds"].values()
    assert (m["update"], m["validation"], m["whole"], m["rest"], m["peak"]) == (2.0, 1.5, 40, 19.0, 2.0) and alone["reserve_gb"] == dict(base=round(2 * cost.FREE + 0.7, 1))
