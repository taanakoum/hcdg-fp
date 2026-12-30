"""What a V5 forecast stood on: a record is a rerun without the recording, the same queries for every seed, no outcome, and seeds that agree or do not"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from wp13_evidence import common, evaluate, explanations, registry
from wp13_evidence.v5 import config, explain, jobs

FILES = Path(__file__).resolve().parents[4] / "configs" / "research" / "b" / "v5"
FEW = dict(queries=2, older=2, regions=1, random=4)


def frozen(small, net, asset, replay=None):
    return evaluate.Frozen(jobs.Deployed(net), small.study, small.world.scope, 17, "m", "c", asset, replay)


@pytest.fixture(scope="module")
def told(small):
    net, a = small.net(stir=0.1), small.world.scope.predict[0]
    return net, a, explain.explain(frozen(small, net, a), SimpleNamespace(candidate="v5", seed=17), 0.25, FEW)


def test_the_queries_are_the_same_for_every_seed_and_end_with_the_last():
    assert explain.places(10, 4) == [2, 4, 7, 9] and explain.places(3, 8) == [0, 1, 2] and explain.places(1, 4) == [0] and explain.places(0, 4) == []


def test_every_change_is_a_rerun_without_the_recording(small, told):
    """Fresh and older recordings: the concealed forecast is what the sealed forecaster says if the recording had never been made"""
    net, a, (records, _) = told
    f = frozen(small, net, a)
    numbers, checked = {q.query_id: i for i, q in enumerate(f.timeline.queries)}, {True: 0, False: 0}
    for r in records:
        if r["status"] != "supported" or r["task"] != "wear.synthetic" or checked["age" in r] >= 2:
            continue
        n = numbers[r["query_id"]]
        roots = {i for e in f.timeline.sight(n).events if e.event_id in r["event_ids"] for i in e.roots}
        without = frozen(small, net, a, ("w", common.replay.Intervention("w", never=frozenset(roots)), {}, {}))
        p = evaluate.forecast_asset(without, numbers=[n])[0].point["wear.synthetic/mean"]
        assert r["concealed"] == pytest.approx(p, rel=1e-5) and r["change"] == pytest.approx(r["forecast"] - p, abs=1e-3)
        checked["age" in r] += 1
    assert min(checked.values()) >= 1
    assert all(set(r) <= set(explanations.schema()["properties"]) for r in records)


def test_one_pass_over_the_deletions_answers_for_every_task(small, told):
    net, a, (_, regions) = told
    names = sorted({r["task"] for r in regions})
    assert set(names) == {k for k in net.fits if registry.task(k).covers("synthetic")} and len(names) > 1
    f = frozen(small, net, a)
    n = len(f.timeline.queries) - 1
    e = next(e for e in f.timeline.sight(n).fresh if e.modality != "text")
    names = names[:2]
    of = lambda names: explanations.localize(f, n, e.event_id, names, np.random.default_rng(3), 2)
    together, single = of(tuple(names)), [r for k in names for r in of(k)]
    assert len(together) == len(single) > len(names)
    for x, y in zip(together, single):
        assert (x["task"], x["where"]) == (y["task"], y["where"]) and x["informativeness"] == pytest.approx(y["informativeness"], rel=1e-9, abs=1e-15)


def test_every_region_is_also_covered_by_another_part_of_the_recording(small):
    """The control for artifacts of the mask runs through the same network, and gives another answer than the mask"""
    a = small.world.scope.predict[0]
    f = frozen(small, small.net(stir=0.05).eval(), a)
    n = len(f.timeline.queries) - 1
    e = next(e for e in f.timeline.sight(n).fresh if e.modality != "text")
    rows = explanations.localize(f, n, e.event_id, "wear.synthetic", np.random.default_rng(3), 1)
    masked, instead = ([r[k] for r in rows] for k in ("informativeness", "replaced"))
    assert len(rows) > 2 and min(instead) > -1e-6  # a divergence, as exact as the integral behind it
    assert max(instead) > 1e-6 and max(abs(x - y) for x, y in zip(masked, instead)) > 1e-6
    assert f.study.cohorts["synthetic"] is small.world.cohort  # the recording itself is as it was


def test_no_outcome_is_read(small, told, monkeypatch):
    net, a, before = told

    def refuse(*_, **__):
        raise AssertionError("an explanation asked for an outcome")
    monkeypatch.setattr(common.labels.LabelRegistry, "outcomes", refuse)
    monkeypatch.setattr(common.labels.OutcomeStore, "open", refuse)
    after = explain.explain(frozen(small, net, a), SimpleNamespace(candidate="v5", seed=17), 0.25, FEW)
    assert json.dumps(after) == json.dumps(before)


def record(seed, query, source, value, asset="a", **more):
    return dict(arm="v5", task="wear.synthetic", status="supported", asset=asset, query_id=f"{asset}/{query}", seed=seed, source=[source], informativeness=value, **more)


def test_seeds_that_agree_and_seeds_that_do_not():
    course = [0.1, 0.4, 0.2, 0.7]
    alike = [record(s, q, m, v * k * (1 + s)) for s in (0, 1) for q, v in enumerate(course) for m, k in (("force", 2), ("image", 1))]
    r, = explain.agreement(alike)
    assert (r["same"], r["chance"], r["assets"]) == (1.0, 0.5, 1) and r["ranks"] == pytest.approx(1.0) and r["improvement"] == pytest.approx(0.5)
    against = alike[:8] + [record(1, q, m, (1 - v) * k) for q, v in enumerate(course) for m, k in (("force", 1), ("image", 2))]
    r, = explain.agreement(against)
    assert r["same"] == 0.0 and r["ranks"] == pytest.approx(-1.0)
    # older recordings, single seeds and records without an answer say nothing here
    assert explain.agreement(alike[:8]) == [] and explain.agreement([dict(r, age=2.0) for r in alike]) == [] and explain.agreement([dict(r, status="abstained") for r in alike]) == []
    # an asset counts once, however many queries it has
    more = alike + [record(s, q, m, (v if s else 1 - v) * (k if s else 3 - k), "b") for s in (0, 1) for q, v in enumerate(course * 3) for m, k in (("force", 2), ("image", 1))]
    r, = explain.agreement(more)
    assert r["assets"] == 2 and r["same"] == pytest.approx(0.5) and math.isfinite(r["ranks"])


def test_the_campaign_explains_the_named_arms_in_every_fold_and_seed():
    c = config.load(FILES / "full.yaml")
    small = c.fixture(["v5", "v5-plain", "plain"])
    rows = jobs.plan(small, jobs.world_of(small), "code:x").rows
    told = [r for r in rows if r.stage == "explain"]
    assert sorted(r.candidate for r in told) == ["v5", "v5-plain"] and "explain" in jobs.GPU and "explain" not in jobs.SEALED
    networks = {r.candidate: r.depends_on for r in rows if r.stage == "predict" and r.scenario == "natural"}
    assert all(r.depends_on == networks[r.candidate] for r in told)  # the network whose forecasts are sealed
    assert set(c.arms["explain"]["arms"]) == {"v5", "v5-free", "v5-plain"}
    seal = next(r for r in rows if r.stage == "seal")
    assert not {r.run_id for r in told} & set(seal.depends_on)


@pytest.mark.parametrize("change,message", [(dict(arms=["v3"]), "no V5 network v3"), (dict(arms=["v7"]), "no V5 network v7"), (dict(queries=0), "queries is a number from 1"), (dict(speed=1), "unknown")])
def test_a_wrong_request_is_refused(change, message):
    parts = {k: yaml.safe_load((FILES / f"{k}.yaml").read_text(encoding="utf-8")) for k in config.PARTS}
    main = yaml.safe_load((FILES / "full.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match=message):
        config.Config(main, dict(parts, arms=dict(parts["arms"], explain=dict(parts["arms"]["explain"], **change))))
