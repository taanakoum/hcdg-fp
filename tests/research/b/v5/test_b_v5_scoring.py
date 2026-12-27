"""Scores of many forecasts at once: against the foundation's scorer, against single forecasts, and against other ways to compute the same numbers"""

import dataclasses
import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import t as student

from wp13_evidence import common, evaluate, heads, registry, scores
from wp13_evidence.gains import third_order
from wp13_evidence.targets import TaskFit
from wp13_evidence.v5 import flows, scoring
from wp13_evidence.views import EDGES, FACES

D = torch.float64


def mixtures(n, k, seed, spread=3.0):
    """n laws of k Student parts each, far enough apart to have several modes"""
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randn(n, k, generator=g, dtype=D), spread * torch.randn(n, k, generator=g, dtype=D), torch.randn(n, k, generator=g, dtype=D) - 1], -1).flatten(-2)


# numbers of the laws

def test_the_distribution_of_a_student_law_in_closed_form():
    z = np.concatenate([np.linspace(-40, 40, 801), [-1e4, 1e4]])
    assert np.abs(scores.student_cdf(torch.from_numpy(z)).numpy() - student.cdf(z, scores.NU)).max() < 1e-12


@pytest.mark.parametrize("level", [0.01, 0.05, 0.5, 0.95, 0.99])
def test_quantiles_of_many_mixtures_solve_their_own_equation(level):
    p = mixtures(6, 4, 1).reshape(2, 3, -1)
    q = scores.student_mixture_quantiles(p, level)
    assert q.shape == (2, 3)
    for i in np.ndindex(2, 3):
        want = brentq(lambda x: scores.student_mixture_cdf(p[i], x)[0] - level, -200, 200, xtol=1e-12)
        assert float(q[i]) == pytest.approx(want, abs=1e-8) and scores.student_mixture_quantile(p[i], level) == pytest.approx(want, abs=1e-8)


def density(law, y):
    """Written out, without the code under test"""
    c = math.gamma(3) / (math.gamma(2.5) * math.sqrt(5 * math.pi))
    return sum(w / s * c * (1 + ((y - m) / s) ** 2 / 5) ** -3 for w, m, s in zip(*law))


def exact(p, q, reach=400.0):
    """KL of two Student mixtures by adaptive integration, one pair at a time"""
    def parts(v):
        w, m, s = v.reshape(-1, 3).T.tolist()
        z = sum(math.exp(x) for x in w)
        return [math.exp(x) / z for x in w], m, [math.log1p(math.exp(x)) + scores.MIN_SCALE for x in s]
    a, b = parts(p), parts(q)
    edges = [-reach, *sorted({*a[1], *b[1]}), reach]
    return sum(quad(lambda y: density(a, y) * math.log(density(a, y) / density(b, y)), lo, hi, limit=200, epsabs=1e-9)[0] for lo, hi in zip(edges[:-1], edges[1:]) if hi > lo)


def test_belief_on_a_common_grid_is_the_divergence_itself():
    p = mixtures(9, 3, 2).reshape(3, 3, -1)
    a, b = [0, 1, 2], [1, 2, 0]
    fit = TaskFit(mean=0.0, sd=1.0, reference=1.0)
    got = heads.wear_law(fit).between(p, (a, b))
    for r in range(3):
        for e in range(3):
            assert float(got[r, e]) == pytest.approx(exact(p[r, a[e]], p[r, b[e]]), rel=2e-3, abs=2e-4)


def test_a_narrow_law_far_from_a_wide_one_gets_a_finer_grid():
    """512 points would miss a law ten thousand times narrower than its neighbour, and would say so by a mass that is not one"""
    raw = lambda s: math.log(math.expm1(s))
    p = torch.tensor([[[0.0, 5.0, raw(0.002)], [0.0, 0.0, raw(20.0)]]], dtype=D)
    got = heads.wear_law(TaskFit(mean=0.0, sd=1.0, reference=1.0)).between(p, ([0, 1], [1, 1]))
    one = scores.student_kl(*(torch.tensor(v, dtype=D) for v in (5.0, 0.002 + scores.MIN_SCALE, 0.0, 20.0 + scores.MIN_SCALE)))
    assert float(got[0, 0]) == pytest.approx(float(one), rel=5e-3) and float(got[0, 1]) == pytest.approx(0.0, abs=1e-9)


def test_quantiles_of_many_flows_are_those_of_one():
    g = torch.Generator().manual_seed(3)
    k = 3
    p = flows.pack(*(torch.randn(4, k, generator=g, dtype=D) for _ in range(3)), 0.3 * torch.randn(4, k, flows.LAYERS * flows.RAW, generator=g, dtype=D))
    for level in (0.05, 0.5, 0.95):
        q = flows.mixture_quantiles(p, level)
        for i in range(4):
            assert float(q[i]) == pytest.approx(flows.mixture_quantile(p[i], level), abs=1e-9)
            assert flows.mixture_cdf(p[i], float(q[i]))[0] == pytest.approx(level, abs=1e-6)


# forecasts of a network

@pytest.fixture(scope="module")
def forecasts(small, tmp_path_factory):
    """(sealed forecasts of the held-out asset, world, network) of an untrained network whose parts all take part"""
    w = small.world
    net = small.net(stir=0.05, draws=(2, 2)).eval()
    f = evaluate.Frozen(net, w.study, w.scope, 17, "model", "config", w.scope.predict[0])
    row = common.manifests.RunRow("b", "predict", "config", common.contracts.plain(w.scope), 17, code="x")
    path = common.seal(evaluate.forecast_asset(f), row, tmp_path_factory.mktemp("scoring") / "seal")
    return common.artifacts.open_seal(path), type("W", (), dict(cohorts={"synthetic": w.cohort})), net


def items_of(forecasts, scope, name):
    sealed, world, _ = forecasts
    t = registry.task(name)
    return t, scoring.joined(sealed, world.cohorts["synthetic"].outcomes(scope.predict).open(sealed, t.kind, t.definition))


@pytest.mark.parametrize("name", ["wear.synthetic", "life.synthetic", "grade.synthetic", "damage.synthetic", "fault.synthetic", "status.synthetic"])
def test_many_forecasts_score_like_one_and_like_the_foundation(forecasts, small, name):
    scope = small.world.scope
    t, rows = items_of(forecasts, scope, name)
    assert rows, name
    both = scoring.table(t, rows)
    for i, r in enumerate(rows):
        one = scoring.table(t, [r])
        for k, v in one.items():
            assert np.array_equal(v[0], both[k][i]) if v.dtype.kind in "Ub" else np.allclose(v[0], both[k][i], rtol=1e-9, atol=1e-9, equal_nan=True), (name, k)
        for k in both.keys() - one.keys():  # what this row does not have is said to be missing
            assert np.isnan(both[k][i]).all(), (name, k)
    sealed, world, _ = forecasts
    was = common.score(sealed.path, world.cohorts["synthetic"].outcomes(scope.predict), evaluate.protocol_of(t))
    mine = scoring.Scored([dict(scoring.score_seal(world, sealed, scope)[name][0], seed=17, arm="x")]).summary
    for k, v in was["summary"].items():
        if k in ("loss", "normalized"):
            assert mine[k]["mean"] == pytest.approx(v["mean"], rel=1e-12) and mine[k]["assets"] == v["assets"] and mine[k]["queries"] == v["queries"]


def test_edges_and_faces_are_differences_of_the_losses(forecasts, small):
    t, rows = items_of(forecasts, small.world.scope, "wear.synthetic")
    x, net = scoring.table(t, rows), forecasts[2]
    unit = net.fits[t.name].reference
    e = scoring.edges(x, 0.0)
    at = {q: i for i, q in enumerate(x["query"])}
    assert len(e["realized"]) and {"gain", "logvar", "positive", "q10", "q90", "belief", "cells"} <= set(e)
    for q, k, g in zip(e["query"], e["edge"], e["realized"]):
        view = x["loss_view"][at[q]]
        assert g == pytest.approx((view[EDGES[k][1]] - view[EDGES[k][2]]) / unit, rel=1e-9)
    f = scoring.faces(x, 0.0)
    if f is None:
        pytest.skip("no look of this asset has two sources")
    full = np.isfinite(f["third"])
    assert full.sum() <= len(at) and np.array_equal(f["face"][full], np.zeros(full.sum()))
    i = x["pair/0"][np.isfinite(x["pair/0"]).any(1)][0]
    assert np.allclose(f["third"][0], third_order(torch.from_numpy(i[None])).numpy()[0], equal_nan=True) and len(FACES) == 6


# what is kept

def part(asset, seed, value, failed=False, query=0):
    t = dict(asset=np.array([asset]), query=np.array([f"{asset}/{query}"]), seed=np.array([seed]), failed=np.array([failed]), loss=np.array([math.nan if failed else value]))
    return dict(means=scoring.means(t), queries=1, failed=int(failed), seed=seed, arm="v5"), t


def test_files_give_back_what_was_written(tmp_path):
    x = dict(asset=np.array(["d/a", "d/b"]), query=np.array(["d/a/1", "d/b/1"]), seed=np.array([17, 17]), failed=np.array([False, False]), loss=np.array([1 / 3, 2 / 3]), **{"gain/0": np.array([[0.1] * 12, [math.nan] * 12])})
    scoring.save(tmp_path / "scores" / "one", "wear.d", dict(means=scoring.means(x), queries=2, failed=0), x, arm="v5", seed=17, scenario="natural", fold=0)
    scoring.save(tmp_path / "scores" / "two", "wear.d", dict(means=dict(loss={"d/a": [1.0, 1]}), queries=1, failed=0), None, arm="v5", seed=17, scenario="outage", fold=0)
    found = scoring.collect(tmp_path / "scores")
    assert set(found) == {("wear.d", "v5", "natural"), ("wear.d", "v5", "outage")} and found["wear.d", "v5", "outage"].arrays() is None
    back = found["wear.d", "v5", "natural"]
    assert np.array_equal(back.arrays()["loss"], x["loss"]) and back.arrays()["gain/0"].dtype == np.float32 and back["queries"] == 2
    assert back.summary["loss"]["per_asset"] == {"d/a": pytest.approx(1 / 3), "d/b": pytest.approx(2 / 3)}


def test_a_failed_forecast_is_no_better_than_a_bad_one():
    parts = [part("d/a", 17, 1.0), part("d/a", 43, 3.0), part("d/b", 17, 5.0), part("d/b", 43, 0.0, failed=True)]
    r = scoring.Scored([p for p, _ in parts], [t for _, t in parts])
    s = r.summary["loss"]
    assert s["per_asset"] == {"d/a": 2.0, "d/b": None} and s["mean"] is None and s["mean_of_succeeded"] == pytest.approx(3.5) and s["failed"] == 1 and r["failed"] == 1
    assert len(r.arrays()["loss"]) == 3  # tables of single forecasts leave it out, the comparison of the arm does not


def test_scoring_an_asset_twice_is_an_error():
    parts = [part("d/a", 17, 1.0)[0], part("d/a", 17, 2.0)[0]]
    with pytest.raises(common.contracts.ContractError, match="twice"):
        scoring.Scored(parts).summary


def test_a_lost_forecast_stops_the_scorer(forecasts, small):
    sealed, world, _ = forecasts
    t = registry.task("wear.synthetic")
    have = world.cohorts["synthetic"].outcomes(small.world.scope.predict).open(sealed, t.kind, t.definition)
    known = {q for q, o in have.items() if o.status != "unsupported"}
    gone = next(p for p in sealed.predictions if p["query_id"] in known)
    assert len(scoring.joined(sealed, have)) == len(known)
    with pytest.raises(common.contracts.ContractError):
        scoring.joined(dataclasses.replace(sealed, predictions=tuple(p for p in sealed.predictions if p is not gone)), have)


def test_rounding_does_not_break_ties():
    """Equal gains of different looks are divided by a unit that is stored in 32 bits: the noise of that must not enter a rank"""
    a, g = np.array(["a"] * 40 + ["b"] * 40), np.tile(np.repeat([0.0, 0.1, 0.2, 0.4], 10), 2)
    u = np.random.default_rng(0).normal(size=80) + g
    want = scoring.ranked(a, g, u)
    noisy = scoring.ranked(a, (g / np.float32(0.3)) * (1 + 1e-9 * np.arange(80)), u)
    assert noisy == pytest.approx(want, abs=1e-12)
    from scipy.stats import spearmanr
    assert want == pytest.approx([spearmanr(g[a == k], u[a == k]).statistic for k in "ab"], abs=1e-12)
    assert scoring.ranked(a, g, np.full(80, 0.5) + 1e-12 * np.arange(80)) == []  # a constant prediction ranks nothing


def test_a_view_is_not_better_by_the_last_digit():
    from wp13_evidence.v5 import report
    t = dict(asset=np.array(["a"] * 2), query=np.array(["1", "2"]), seed=np.array([17, 17]), loss=np.array([1.0, 1.0]), loss_view=np.array([[1.0, 1.0 - 2e-16] + [np.nan] * 5 + [1.0], [0.5] + [np.nan] * 6 + [1.0]]))
    r = report.regrets(t, {})
    assert r["fewer_sources_were_better"] == 0.5 and r["regret_against_hindsight"] == pytest.approx(0.25)


def test_assets_weigh_the_same_whatever_their_number_of_looks():
    a = np.array(["a"] * 9 + ["b"])
    assert scoring.by_asset(a, np.array([1.0] * 9 + [3.0])) == pytest.approx(2.0)
    assert scoring.by_asset(a, np.array([math.nan] * 9 + [3.0])) == pytest.approx(3.0) and scoring.by_asset(a, np.full(10, math.nan)) is None
