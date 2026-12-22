"""Step 4: stored WP09 forecasts reproduce their published inner scores, and the outer ones stay sealed."""

import copy
import json

import numpy as np
import pytest

from scripts import run_baselines
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines


@pytest.fixture(scope="module")
def result():
    return run_baselines.run()


def test_published_inner_scores_are_reproduced(result):
    for r in result["reproduction"].values():
        assert r["recomputed_mae"] == pytest.approx(r["published_mae"], abs=1e-6)
    assert result["reproduction"]["A1rwWF"]["recomputed_mae"] == pytest.approx(526.03, abs=0.01)


def test_stored_result_matches_a_fresh_run(result):
    assert json.loads(run_baselines.OUT.read_text(encoding="utf-8")) == json.loads(json.dumps(result))


def test_exclusions_have_one_known_reason(result):
    assert result["queries"]["excluded"] == {"at or after the 110 um endpoint": 155}


def test_outer_forecasts_are_sealed(monkeypatch, tmp_path):
    monkeypatch.setattr(baselines, "SEAL", tmp_path / "absent.json")
    with pytest.raises(PermissionError, match="sealed"):
        baselines.stored("A1rwWF", "outer")


def test_controls_use_only_fit_tools():
    s = train.splits("inner")[0]
    c = ev.controls(s)
    life = {t: next(iter(ev.controls(s._replace(fit=(t,)))["elapsed"]["mean"])) for t in s.fit}
    assert c["elapsed"]["mean"][0] == pytest.approx(np.mean(list(life.values())))
    assert len(set(c["constant"]["mean"])) == 1


def test_scoring_refuses_a_missing_query():
    s = train.splits("inner")[0]
    f = copy.deepcopy(ev.controls(s)["elapsed"])
    for k in f:
        f[k] = f[k][1:]
    with pytest.raises(ValueError, match="no forecast"):
        ev.tool_scores(f, ev.truth()[s.predict])


def test_a_forecast_of_zero_remaining_life_can_be_scored():
    """Elapsed life reaches exactly zero on tools that outlive the fleet; WP09's scorer takes logarithms."""
    zero = dict(events=["a"], mean=[0.0], median=[0.0], lo=[0.0], hi=[0.0])
    assert ev.tool_scores(zero, {"a": 50.0})["mae"] == 50.0


def test_log_score_and_equal_tool_weighting():
    edges = ev.BIN_EDGES
    s = np.exp(-edges / 1000)
    f = dict(events=["a", "b"], mean=[1000.0] * 2, median=[693.0] * 2, lo=[51.0] * 2, hi=[2996.0] * 2,
             survival=[s.tolist()] * 2)
    m = ev.tool_scores(f, {"a": 30.0, "b": 90.0})
    first, second = -np.log(1 - np.exp(-0.06)), -np.log(np.exp(-0.06) - np.exp(-0.12))
    assert m["log_score"] == pytest.approx((first + second) / 2)
    assert m["coverage90"] == 0.5
    # a tool forecast in many folds counts as much as a tool forecast in one
    r = ev.equal_tool({(0, "x"): dict(m, mae=10.0), (1, "x"): dict(m, mae=20.0), (0, "y"): dict(m, mae=100.0)})
    assert r["mae"] == pytest.approx((15 + 100) / 2)


def test_better_forecasts_score_better():
    """A log score must prefer the true distribution to a wider or a shifted one."""
    rng = np.random.default_rng(0)
    y = {str(i): v for i, v in enumerate(rng.exponential(1000, 4000))}

    def score(scale):
        s = np.exp(-ev.BIN_EDGES / scale).tolist()
        n = len(y)
        return ev.tool_scores(dict(events=list(y), mean=[1.0] * n, median=[1.0] * n, lo=[1.0] * n, hi=[1.0] * n,
                                   survival=[s] * n), y)["log_score"]
    assert score(1000) < min(score(700), score(1400))
