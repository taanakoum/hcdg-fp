"""Splits by group, target assets in small numbers, and what the source checkpoint may and may not bring along."""

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from b_small import World

from wp13_evidence import adaptation, common, jobs, optim, packing, registry, report


@pytest.fixture(scope="module")
def small():
    return World("task", assets=8, passes=6, held=4, tasks=("wear.synthetic", "damage.synthetic", "life.synthetic"))


@pytest.fixture(scope="module")
def base(small):
    return small.plain(epochs=2)


def test_a_write_waits_for_a_file_that_is_held_for_a_moment(tmp_path, monkeypatch):
    calls = []

    def write(path, text):
        calls.append(1)
        if len(calls) < 3:
            e = PermissionError("held")
            e.winerror = 5
            raise e
        return "done"
    assert common.patient(write, "a", "b") == "done" and len(calls) == 3

    def never(path):
        calls.append(1)
        raise PermissionError("a checkpoint is never replaced")
    n = len(calls)
    with pytest.raises(PermissionError, match="never replaced"):
        common.patient(never, "a")
    assert len(calls) == n + 1


def test_a_split_by_device_or_setting_holds_out_whole_groups(small):
    world = SimpleNamespace(cohorts={"synthetic": small.cohort}, assets=small.cohort.assets)
    config = lambda by, only=None: SimpleNamespace(split=dict(by=by, role="development", folds=None, only=only))
    g = jobs.group_of(world, "device")
    s = jobs.scopes(config("device"), world.assets, g)
    assert len(s) == 2 and {a for v in s for a in v.predict} == set(world.assets)
    for v in s:
        assert len({g[a] for a in v.predict}) == 1 and {g[a] for a in v.predict}.isdisjoint({g[a] for a in v.fit}) and len(v.fit) + len(v.predict) == 8
    assert [v.fold for v in jobs.scopes(config("device", [1]), world.assets, g)] == [1]
    assert len(set(jobs.group_of(world, "setting").values())) == 2  # two published speeds
    with pytest.raises(common.contracts.Unsupported):  # one data set alone cannot be left out
        jobs.scopes(config("dataset"), world.assets, jobs.group_of(world, "dataset"))
    alone = SimpleNamespace(cohorts={"synthetic": dataclasses.replace(small.cohort, device={a: "one" for a in world.assets})})
    assert jobs.group_of(alone, "device") == {}


def test_every_target_asset_judges_and_none_supports_its_own_judgement(small):
    a = list(small.cohort.assets)
    d = adaptation.draws(a, 17, (0, 1, 2, 8), 10)
    assert {v for r in d for v in r["evaluation"]} == set(a) and all(len(r["evaluation"]) == 1 for r in d)
    for r in d:
        assert (r["assets"] is None) == (r["size"] == 8) and not set(r["assets"] or ()) & set(r["evaluation"])
    one = [r for r in d if r["draw"] == 3]
    assert len({r["evaluation"] for r in one}) == 1 and set(one[1]["assets"]) <= set(one[2]["assets"])
    assert all(len(r["evaluation"]) == 4 for r in adaptation.draws(a, 17, (0, 1, 2), 4)) and d == adaptation.draws(a, 17, (0, 1, 2, 8), 10)


def test_a_clock_that_the_checkpoint_never_saw_is_unknown_and_adds_nothing(small):
    from wp13_evidence.backbone import Clocks
    f = dataclasses.replace(small.study.fitted, clock={})
    assert not f.knows("sensor_megasamples") and f.clocks(12.0, "sensor_megasamples") == 0 and f.knows("cutting_s") and f.clocks(12.0, "cutting_s") == 12
    assert dataclasses.replace(f, clock={"sensor_megasamples": 4.0}).clocks(12.0, "sensor_megasamples") == 300
    c, z = Clocks(8), torch.zeros(1, 3, dtype=torch.float64)
    known = torch.tensor([[False, True, True]])
    assert torch.equal(c(z, known, torch.tensor([0])), c(z, known, torch.tensor([1]))) and packing.UNITS[1] == "sensor_megasamples"


def test_adapting_to_a_target_leaves_the_checkpoint_alone(small, base):
    before = {k: v.clone() for k, v in base.state_dict().items()}
    held = list(small.scope.predict)
    drawn = adaptation.draws(held, 17, (0, 1), 1)
    rows = adaptation.few_shot_tuned(base, small.study.fitted, small.study, drawn, ["frozen", "lora8", "local"], optim.Schedule(epochs=1), 17, small.tasks)
    assert all(torch.equal(v, before[k]) for k, v in base.state_dict().items())
    by = {(r["budget"], r["method"], r.get("task")): r for r in rows}
    assert by[0, "local", None]["reason"] == "no_support" and {k[2] for k in by if k[1] == "local" and k[0]} == set(small.tasks)
    judge = drawn[0]["evaluation"]
    # without support every pretrained way is the checkpoint itself, scored on assets that no label was read of
    scope = common.splits.FitScope("transfer", small.study.train_scope.fit, judge)
    s = type(small.study)(small.study.cohorts, scope, small.readers, small.tasks, (), dataclasses.replace(small.study.fitted, scope=scope.digest))
    zero = adaptation.judged(base, s)
    for t in small.tasks:
        assert {a: v["loss"] for a, v in by[0, "frozen", t]["per_asset"].items()} == zero[t] and by[0, "lora8", t]["per_asset"] == by[0, "frozen", t]["per_asset"]
        assert by[1, "frozen", t]["per_asset"] != by[0, "frozen", t]["per_asset"] and all(math.isfinite(v["loss"]) for v in by[1, "local", t]["per_asset"].values())


def test_what_adaptation_starts_from(small, base):
    held = small.scope.predict
    none = optim.Schedule(epochs=1, rates=(("new", 0.0), ("adapter", 0.0), ("native", 0.0)))
    get = lambda how, model=base: adaptation.adapt(model, small.study.fitted, small.study, held[:1], held[1:], how, none, 17, small.tasks)
    m, s = get("frozen")
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in base.state_dict().items()) and m.fits["wear.synthetic"] == base.fits["wear.synthetic"]
    assert s.fitted.context == small.study.fitted.context  # scales travel with the checkpoint
    m, s = get("local")
    assert not any(torch.equal(v, base.state_dict()[k]) for k, v in m.state_dict().items() if k.startswith("backbone.blocks.0.") and v.dim() > 1)
    assert m.fits["wear.synthetic"] != base.fits["wear.synthetic"] and s.fitted.meta != small.study.fitted.meta
    # a task that the source never had gets a new head with statistics of the support assets
    from wp13_evidence.train import Model
    fits = {k: v for k, v in base.fits.items() if k != "wear.synthetic"}
    poorer = Model(base.config, fits, base.horizons)
    poorer.load_state_dict({k: v for k, v in base.state_dict().items() if k in poorer.state_dict()})
    m, _ = get("lora8", poorer)
    assert set(m.fits) == set(base.fits) and m.fits["life.synthetic"] == base.fits["life.synthetic"] and m.fits["wear.synthetic"].assets == 1


def test_the_table_says_where_the_source_did_harm():
    row = lambda m, **per: dict(dataset="d", task="t", budget=1, method=m, status="scored", per_asset={a: dict(loss=v) for a, v in per.items()})
    rows = [row("frozen", a=1.0, b=5.0), row("frozen", a=2.0, b=5.0), row("local", a=3.0, b=4.0), dict(status="unsupported")]
    t = {r["method"]: r for r in report.transfers(rows)}
    assert t["frozen"]["loss"] == 3.25 and t["frozen"]["improvement"] == pytest.approx((1.5 - 1.0) / 2) and t["frozen"]["worse"] == 1 and "worse" not in t["local"]
    probe = [dict(row("linear", a=v), features=f) for f, v in (("pretrained", 1.0), ("random", 2.0))]
    t = {r["method"]: r for r in report.transfers(probe)}
    assert t["linear on pretrained features"]["improvement"] == 1 and "worse" not in t["linear on random features"]


def test_support_labels_and_evaluation_labels_are_read_by_different_scopes(small, base, monkeypatch):
    from wp13_evidence import targets
    seen, old = [], targets.Supervision.__init__

    def spy(self, scope, cohorts, wanted=None, fit_on=None):
        seen.append(scope.fit)
        return old(self, scope, cohorts, wanted, fit_on)
    monkeypatch.setattr(targets.Supervision, "__init__", spy)
    held = small.scope.predict
    m, s = adaptation.adapt(base, small.study.fitted, small.study, held[:2], held[2:], "frozen", optim.Schedule(epochs=1), 17, small.tasks)
    assert seen and all(set(v) == set(held[:2]) for v in seen)
    adaptation.judged(m, s)
    assert set(seen[-1]) == set(held[2:]) and np.isfinite(registry.task("life.synthetic").width)
