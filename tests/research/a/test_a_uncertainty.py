"""The parts that the width of a forecast is made of (C3), on invented numbers and on SYNTHETIC tools."""

import dataclasses
import json

import numpy as np
import pytest

from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from test_a_run import finished  # noqa: F401
from test_a_train import fitted, quick_grid, world  # noqa: F401  (fixtures)
from wp12_research import run
from wp12_research import uncertainty as un


def test_shares_of_the_variance_are_recovered():
    rng = np.random.default_rng(0)
    w, r, e = rng.normal(size=(3, 20_000))
    p = un.split(2 * w + r + e, w, r)  # variances 4, 1 and 1
    assert p["present_wear"] == pytest.approx(4 / 6, abs=0.03) and p["lasting_rate"] == pytest.approx(1 / 6, abs=0.02) and p["future"] == pytest.approx(1 / 6, abs=0.03)
    assert sum(p.values()) == pytest.approx(1)
    tied = un.split(2 * w + e, w, w + 0.1 * r)  # the posterior ties them: neither can claim alone what both explain
    assert tied["present_wear"] == pytest.approx(0.4, abs=0.03) and tied["lasting_rate"] == pytest.approx(0.4, abs=0.03)
    against = un.split(w + r + 0.3 * e, w, r - 0.9 * w)  # tied the other way round: each says little until the other is known
    assert against["future"] < 0.1 and min(against.values()) >= 0
    assert un.explained(e, w, r) < 0.02 and un.explained(np.ones(50), np.arange(50)) == 0.0


def test_filters_and_paths_are_told_apart():
    rng = np.random.default_rng(1)
    got = np.array([un.nested(rng.normal(0, 3, (4, 1)) + rng.normal(0, 2, (4, 4))) for _ in range(4000)])
    assert np.sqrt((got ** 2).mean(0)) == pytest.approx([3, 2], abs=0.15)
    assert un.nested(np.ones((3, 3))) == (0.0, 0.0)


def test_the_parts_of_a_fitted_model(world):  # noqa: F811
    c, scope, store, labels, *_ = world
    a = fitted(world, filter=dict(particles=96))
    b = dataclasses.replace(a, parts=dataclasses.replace(a.parts, process=un.copy.deepcopy(a.parts.process)))
    b.parts.process.mu.data += 0.8  # another fit that learned a faster fleet
    asked = queries(c.records, scope.predict[0])
    prefixes = [visible_prefix(c.records, c.links, q, None, REGISTRY) for q in asked[2:8:2]]
    rows = un.study([a, b], store, prefixes, draws=32, filters=3, paths=2)
    assert len(rows) == 3 and [r["exposure"] for r in rows] == sorted(r["exposure"] for r in rows)
    for r in rows:
        for part in ("life", "change"):
            assert sum(r[part].values()) == pytest.approx(1) and all(0 <= v <= 1 for v in r[part].values())
        e = r["error_of"]["change_400_um"]
        assert e["few_tools"] > 0 and e["paths"] > 0 and e["particles"] >= 0 and e["parameters"] is not None, e
    assert max(r["error_of"]["change_400_um"]["parameters"] for r in rows) > 0.5, [r["error_of"]["change_400_um"] for r in rows]
    s = un.summary(rows)
    assert set(s) == {"early", "middle", "late"} and s["late"]["life_sd"] == rows[2]["life_sd"]
    again = un.study([a, b], store, prefixes, draws=32, filters=3, paths=2)
    assert json.dumps(again) == json.dumps(rows)


def test_the_stage_runs_on_a_finished_row(finished, monkeypatch):  # noqa: F811
    state, _ = finished
    monkeypatch.setenv("P14_STATE", str(state))
    base = ["--config", str(run.ROOT / "configs/research/a/fixture.yaml"), "--manifest", str(state / "jobs/primary.jsonl"), "--row", "0", "--device", "cpu", "--threads", "2"]
    assert run.main([*base, "--stage", "uncertainty"]) == 0
    body = json.loads(next((state / "studies").glob("uncertainty-*.json")).read_text())
    assert body["fits"] == [17] and body["rows"][0]["error_of"]["life_s"]["parameters"] is None and body["code"]["commit"]
