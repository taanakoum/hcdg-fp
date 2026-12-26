"""Scores against closed forms and brute force."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from p14_common import metrics
from p14_common.contracts import Asset, ContractError, Outcome, Unsupported


def test_energy_score_equals_its_definition_in_any_chunks():
    rng = np.random.default_rng(0)
    x, y, scale = rng.normal(size=(40, 3)), np.array([0.3, np.nan, -1.0]), np.array([1.0, 2.0, 4.0])
    j = [0, 2]
    z, t = x[:, j] / scale[j], y[j] / scale[j]
    pairs = [np.linalg.norm(z[a] - z[b]) for a in range(40) for b in range(40) if a != b]
    want = (np.linalg.norm(z - t, axis=1).mean() - 0.5 * np.mean(pairs)) / math.sqrt(2)
    for chunk in (1, 7, 512):
        assert metrics.energy_score(x, y, scale=scale, chunk=chunk) == pytest.approx(want, abs=1e-12)


def test_energy_score_prefers_the_truth_and_is_crps_in_one_dimension():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    def mean(mu, sd):
        return np.mean([metrics.energy_score(rng.normal(mu, sd, (60, 1)), np.array([v])) for v in y])
    right = mean(0, 1)
    assert right < min(mean(0.7, 1), mean(0, 2.5), mean(0, 0.3))
    x = rng.normal(size=300)
    assert metrics.crps(x, 0.4) == pytest.approx(metrics.energy_score(x[:, None], np.array([0.4])), abs=1e-12)
    exact = 0.4 * (2 * norm.cdf(0.4) - 1) + 2 * norm.pdf(0.4) - 1 / math.sqrt(math.pi)
    assert metrics.crps(rng.normal(size=200_000), 0.4) == pytest.approx(exact, abs=0.004)


def test_variogram_sees_dependence_and_needs_two_coordinates():
    rng = np.random.default_rng(2)
    common = rng.normal(size=(4000, 1))
    y = np.array([1.5, 1.5])
    tied, loose = common + 0.05 * rng.normal(size=(4000, 2)), rng.normal(size=(4000, 2))
    assert metrics.variogram_score(tied, y) < metrics.variogram_score(loose, y)
    assert metrics.variogram_score(tied, np.array([1.0, np.nan])) is None


def test_scores_refuse_what_they_cannot_do():
    with pytest.raises(Unsupported, match="no_supported"):
        metrics.energy_score(np.ones((3, 2)), np.array([np.nan, np.nan]))
    with pytest.raises(ContractError, match="not finite"):
        metrics.energy_score(np.array([[1.0], [np.nan]]), np.array([1.0]))
    with pytest.raises(ContractError, match="positive"):
        metrics.energy_score(np.ones((3, 1)), np.array([1.0]), scale=np.array([0.0]))


def test_event_scores_for_points_brackets_and_censoring():
    edges, rate = np.arange(0, 6001, 60.0), 1 / 1000
    s = np.exp(-rate * edges)
    v, floored = metrics.event_log_score(s, edges, "observed", 125.0)
    assert v == pytest.approx(-math.log(math.exp(-0.12) - math.exp(-0.18))) and not floored
    assert metrics.event_log_score(s, edges, "interval", 120.0, 600.0)[0] == pytest.approx(-math.log(math.exp(-0.12) - math.exp(-0.6)))
    assert metrics.event_log_score(s, edges, "right_censored", 1200.0)[0] == pytest.approx(1.2)
    sure = np.where(edges < 100, 1.0, 0.0)
    assert metrics.event_log_score(sure, edges, "observed", 3000.0) == (pytest.approx(-math.log(1e-12)), True)
    with pytest.raises(Unsupported, match="beyond"):
        metrics.event_log_score(s, edges, "observed", 7000.0)
    with pytest.raises(ContractError, match="never rises"):
        metrics.event_log_score(s[::-1], edges, "observed", 100.0)


def test_brier_is_silent_where_the_record_does_not_tell():
    edges = np.arange(0, 1201, 60.0)
    s = 1 - edges / 2400
    p = 300 / 2400
    assert metrics.brier(s, edges, 300, "observed", 200.0) == pytest.approx((1 - p) ** 2)
    assert metrics.brier(s, edges, 300, "observed", 400.0) == pytest.approx(p ** 2)
    assert metrics.brier(s, edges, 300, "right_censored", 200.0) is None
    assert metrics.brier(s, edges, 300, "right_censored", 300.0) == pytest.approx(p ** 2)
    assert metrics.brier(s, edges, 300, "interval", 200.0, 400.0) is None


def test_intervals():
    assert metrics.interval_score(0.0, 10.0, 5.0) == 10 and metrics.interval_score(0.0, 10.0, 12.0) == pytest.approx(10 + 20 * 2)


def test_tools_count_equally_whatever_their_number_of_queries_and_seeds():
    rows = [dict(asset="a", seed=1, value=v) for v in (1.0, 3.0)] + [dict(asset="a", seed=2, value=4.0)] + [dict(asset="b", seed=1, value=10.0)] * 50
    r = metrics.average(rows)
    assert r["per_asset"] == dict(a=3.0, b=10.0) and r["mean"] == 6.5 and r["assets"] == 2
    r = metrics.average([*rows, dict(asset="b", seed=1, value=None)])
    assert r["mean"] is None and r["failed"] == 1 and r["per_asset"]["a"] == 3.0


def test_forecasts_and_outcomes_are_joined_by_id():
    a, b = Asset("d", "d/a"), Asset("d", "d/b")
    y = {q: Outcome(q, a, "raw_wear", 1.0, "um") for q in ("q1", "q2")}
    p = [dict(query_id="q2", asset="d/a"), dict(query_id="q1", asset="d/a"), dict(query_id="q3", asset="d/a")]
    assert [x["query_id"] for x, _ in metrics.join(p, y)] == ["q1", "q2"]
    for bad, what in ((p[1:], "no forecast"), ([*p, p[0]], "two forecasts"), ([dict(p[0], asset="d/b"), p[1]], "the outcome for")):
        with pytest.raises(ContractError, match=what):
            metrics.join(bad, y)
    with pytest.raises(ContractError, match="no outcome"):
        metrics.join(p, y, ["q3"])
    assert b != a


def test_paired_comparison():
    c, d = {f"t{i}": 10.0 + i for i in range(8)}, {f"t{i}": 9.0 + i for i in range(8)}
    r = metrics.paired(c, d)
    assert r.improvement == 1.0 and r.interval == (1.0, 1.0) and r.improved == 8 and r.sign_flip_p == pytest.approx(2 / 256)
    rng = np.random.default_rng(0)
    noise = {k: v + rng.normal() for k, v in c.items()}
    r = metrics.paired(c, noise)
    want = [c[k] - noise[k] for k in sorted(c)]
    assert r.improvement == pytest.approx(np.mean(want)) and r.interval[0] < 0 < r.interval[1] and r.draws == 10_000
    assert r.without["t0"] == pytest.approx(np.mean(want[1:]))
    grouped = metrics.paired(c, noise, clusters={k: k in ("t0", "t1") for k in c})
    assert grouped.improvement == r.improvement and grouped.interval != r.interval
    with pytest.raises(ContractError, match="different assets"):
        metrics.paired(c, {k: v for k, v in d.items() if k != "t0"})


def test_holm():
    assert metrics.holm(dict(a=0.01, b=0.04, c=0.03)) == dict(a=pytest.approx(0.03), c=pytest.approx(0.06), b=pytest.approx(0.06))
