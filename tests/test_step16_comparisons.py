"""Pieces of the comparisons around the final model (D-127 to D-130), and what their stored results claim to be."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import run_step16 as r
from scripts.run_heads import RESULTS
from wp10_hcdg import dynamics, train
from wp10_hcdg.eval import BIN_EDGES
from wp10_hcdg.filter import Replay
from wp10_hcdg.lineage import Factor

SPLIT = train.splits("inner")[0]


def test_arrival_moves_only_the_date():
    """A late reading keeps its likelihood, enters where it first counted, and stays there."""
    own, wear = [], np.arange(5.0)
    run = SimpleNamespace(_likelihood=lambda f: own.append(f.origin) or -0.5 * (wear[None] - 3) ** 2)
    step = SimpleNamespace(forward=lambda p: np.concatenate([p[:, :1] * 0.5, p[:, 1:] * 0.5 + p[:, :-1] * 0.5], axis=1))
    run.replay = Replay(np.array([[1.0, 0, 0, 0, 0]]), lambda a, b: step, None)
    moved = r.AtArrival(run)
    f = Factor("a", "s", 1.0, ("e",), ("e",))
    moved.update_to([1.0], [])
    moved.update_to([1.0, 2.0], [f])
    late = moved.update_to([1.0, 2.0, 3.0], [f])
    assert own == [1.0]  # read once, at its true origin
    assert moved.inner.evidence == [(), ("a",), ()]
    fresh = Replay(np.array([[1.0, 0, 0, 0, 0]]), lambda a, b: step, lambda f: -0.5 * (wear[None] - 3) ** 2)
    assert not np.allclose(late, fresh.update_to([1.0, 2.0, 3.0], [f]))


def test_person_periods_end_with_the_event():
    x, y, owner = r.expand(np.array([[1.0], [2.0]]), np.array([650.0, 300.0]), top=0.5)
    assert y.tolist() == [0, 0, 1, 1] and owner.tolist() == [0, 0, 0, 1]
    assert x[:, 0].tolist() == [1, 1, 1, 2] and x[:, 1].max() == 0.5  # horizons beyond the trained ones are held


def test_hazard_recovers_a_constant_rate(monkeypatch):
    """Lives drawn with a constant hazard must give an exponential survival curve."""
    rng = np.random.default_rng(0)
    data = {t: rng.exponential(1500, 400) for t in "abc"}
    monkeypatch.setattr(r, "periods", lambda t: ([np.zeros((400, 2)), np.zeros((400, 36)), np.zeros((400, 7))], data[t]))
    _, (out, inputs, mean, sd, top) = r.hazard(("a", "b", "c"))
    u = np.array([0.15, 0.75, 1.5])
    x = (np.column_stack([np.repeat(inputs([np.zeros((1, 2)), np.zeros((1, 36)), np.zeros((1, 7))]), 3, axis=0), u, u ** 2]) - mean) / sd
    beta = out[0.01]
    assert 1 / (1 + np.exp(-(beta[0] + x @ beta[1:]))) == pytest.approx(1 - np.exp(-300 / 1500), abs=0.03)


def test_kaplan_meier_is_the_share_of_tools_that_lasted_longer():
    f = r.kaplan_meier(SPLIT)
    life = sorted(1000 * train._end(r.FORCE, t) for t in SPLIT.fit)
    assert f["survival"][0, 0] == 1 and np.all(np.diff(f["survival"], axis=1) <= 0)
    first = train.pass_ends(SPLIT.predict)[1][0]
    assert f["mean"][0] == pytest.approx(np.mean(life) - first, abs=30)


def test_slope_ignores_an_outlier_and_shrinks_when_it_knows_little():
    s = np.arange(100.0, 1100, 100)
    w = 30 + 0.04 * s
    w[4] += 60
    assert r.theil_sen(s, w)[0] == pytest.approx(0.04, abs=0.004)
    c = SimpleNamespace(intercept=0.0, slope=1.0)
    ok = np.ones(10, bool)
    one = r.shrunk_life(w, ok, s, c, 3000.0, (0.02, 1e6, 100.0))
    assert one[0] == 2900 and one[1] == pytest.approx((110 - w[0] - 0.02 * 100) / 0.02)
    free = r.shrunk_life(w, ok, s, c, 3000.0, (0.02, 1e-12, 100.0))
    assert free[-1] == pytest.approx(r.slope_life(w, ok, s, c, 3000.0)[-1], rel=1e-3)


def test_one_speed_leaves_a_single_rate():
    process, prior = r.one_speed(SPLIT.fit, 1.25)
    assert (prior.p.sum(axis=1) > 0).sum() == 1 and prior.p.sum() == pytest.approx(1)
    own = train.fit_process(SPLIT.fit, 1.25, "all passes")[1]
    assert (own.p.sum(axis=1) > 1e-6).sum() > 10  # the final model lets tools differ
    assert process.noise in train.NOISES and dynamics.grid(1.25).wear.shape == (prior.p.shape[1],)


@pytest.mark.parametrize("c", [1.0, 1.5])
def test_expected_future_wear_follows_the_process(c):
    rng, s = np.random.default_rng(0), np.array([1000.0, 1800.0])
    w = np.array([dynamics.simulate(rng, s, dynamics.Process(c, 0.4), 30.0, 25.0) for _ in range(20000)])
    speed = 25.0 * c * (s[0] / 1000) ** (c - 1)
    assert r.expected_wear(w[:, 0].mean(), speed, c, *s) == pytest.approx(w[:, 1].mean(), rel=0.01)


@pytest.mark.parametrize("part, splits", [("comparators", 90), ("errors", 90), ("late", 40), ("records", 40), ("rates", 40), ("slope", 90), ("ahead", 40)])
def test_stored_results_are_inner_and_cover_ten_tools(part, splits):
    d = json.loads((RESULTS / f"step-16-{part}.json").read_text(encoding="utf-8"))
    assert d["scope"].startswith(str(splits)) and "inner" in d["scope"]
    assert all(v["tools"] == 10 for v in d.get("models", {}).values())


def test_the_final_model_scores_as_in_step_9():
    new = json.loads((RESULTS / "step-16-comparators.json").read_text(encoding="utf-8"))["models"]["final model"]
    old = json.loads((RESULTS / "step-09-final.json").read_text(encoding="utf-8"))["models"]["chosen per fold"]
    assert new["mae"] == pytest.approx(old["mae"], abs=1e-6) and len(BIN_EDGES) == 251
