"""Scores of many forecasts at once: against the foundation's scorer, against single forecasts, and against other ways to compute the same numbers"""

import csv
import dataclasses
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import t as student

from wp13_evidence import common, evaluate, heads, history, registry, scores, targets
from wp13_evidence import report as old
from wp13_evidence.gains import third_order
from wp13_evidence.targets import TaskFit
from wp13_evidence.v5 import flows, report, scoring, worth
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
    t = dict(asset=np.array(["a"] * 2), query=np.array(["1", "2"]), seed=np.array([17, 17]), loss=np.array([1.0, 1.0]), loss_view=np.array([[1.0, 1.0 - 2e-16] + [np.nan] * 5 + [1.0], [0.5] + [np.nan] * 6 + [1.0]]))
    r = report.regrets(t, {})
    assert r["fewer_sources_were_better"] == 0.5 and r["regret_against_hindsight"] == pytest.approx(0.25)


def test_assets_weigh_the_same_whatever_their_number_of_looks():
    a = np.array(["a"] * 9 + ["b"])
    assert scoring.by_asset(a, np.array([1.0] * 9 + [3.0])) == pytest.approx(2.0)
    assert scoring.by_asset(a, np.array([math.nan] * 9 + [3.0])) == pytest.approx(3.0) and scoring.by_asset(a, np.full(10, math.nan)) is None


# several data sets, and more assets than a table of all sign patterns can hold

BEARINGS = [f"cwru/b{i}" for i in range(10)] + [f"xjtu/b{i}" for i in range(15)]


def result(task, arm, losses, scenario="natural", **more):
    means = {k: {a: [float(v), 2] for a, v in per.items()} for k, per in dict(loss=losses, normalized=losses).items()}
    return (task, arm, scenario), scoring.Scored([dict(means=means, queries=2 * len(losses), failed=0, seed=17, arm=arm, **more)])


def test_a_task_with_25_assets_stays_in_its_family():
    """Regression: with more than 20 assets the foundation gives no p. fault.bearing left the family, its hypothesis could never hold, and Holm became milder for the others"""
    base = dict.fromkeys(BEARINGS, 1.0)
    better = {a: 0.8 - 0.001 * i for i, a in enumerate(BEARINGS)}
    tools = {f"nonastreda/T{i}": 1.0 for i in range(1, 11)}
    results = dict([result("fault.bearing", "v5-free", base), result("fault.bearing", "v5", better), result("wear.nonastreda", "v5-free", tools), result("wear.nonastreda", "v5", {a: v - 0.1 for a, v in tools.items()})])
    rows = {r["task"]: r for r in report.compared(report.same_cells(results, [("v5-free", "v5")]), {"fault.bearing", "wear.nonastreda"})}
    assert rows["fault.bearing"]["assets"] == 25 and rows["fault.bearing"]["sign_flip"] < 1e-4 and rows["fault.bearing"]["holm"] == pytest.approx(2 * rows["fault.bearing"]["sign_flip"])
    assert rows["wear.nonastreda"]["sign_flip"] == rows["wear.nonastreda"]["holm"] == 2 / 2 ** 10
    assert {r["verdict"] for r in report.hypotheses([*rows.values()], [], []) if r["id"] == "V5-H1"} == {"holds"}
    assert rows["wear.nonastreda"]["exploratory"] and not rows["fault.bearing"]["exploratory"]


def test_random_signs_agree_with_all_signs():
    d = np.random.default_rng(4).normal(0.3, 1.0, 18)
    whole, padded = evaluate.sign_flip(d), np.concatenate([d, np.zeros(5)])  # five assets without a difference change no pattern of the others
    drawn = evaluate.sign_flip(padded)
    assert whole == common.metrics.sign_flip(d) and common.metrics.sign_flip(padded) is None
    assert drawn == pytest.approx(whole, abs=4 * math.sqrt(whole / 100_000)) and drawn == evaluate.sign_flip(padded)
    assert evaluate.sign_flip(np.ones(40)) == pytest.approx(1 / 100_001)  # never zero


def test_a_data_set_does_not_weigh_more_because_it_has_more_assets():
    """Regression: 15 bearings of XJTU-SY and 10 of CWRU were one mean"""
    value = {a: 0.0 if a.startswith("cwru") else 1.0 for a in BEARINGS}
    names, x = np.array(BEARINGS), np.array([*value.values()])
    assert scoring.even(value) == scoring.by_asset(names, x) == 0.5
    assert result("fault.bearing", "v5", value)[1].summary["loss"]["mean"] == 0.5
    c = scoring.contest(value, dict.fromkeys(BEARINGS, 0.25))
    assert c["improvement"] == pytest.approx(0.25) and c["without"]["xjtu/b3"] == pytest.approx(0.25) and c["interval"] == pytest.approx((0.25, 0.25))  # nothing varies inside a data set
    results = dict([result("fault.bearing", "v5-free", dict.fromkeys(BEARINGS, 1.0)), result("fault.bearing", "v5", {a: 0.5 if a.startswith("cwru") else 1.1 for a in BEARINGS})])
    rows = {r["dataset"]: r for r in report.domains(results, [("v5-free", "v5")])}
    assert (rows["cwru"]["improvement"], rows["cwru"]["assets"], rows["cwru"]["worst"]) == (0.5, 10, False)
    assert rows["xjtu"]["improvement"] == pytest.approx(-0.1) and rows["xjtu"]["worst"]
    one = {a: v for a, v in value.items() if a.startswith("xjtu")}
    noisy = {a: 0.1 * i for i, a in enumerate(one)}
    assert scoring.contest(one, noisy) == evaluate.compare(one, noisy)  # one data set: the numbers of the foundation
    assert scoring.interval(noisy) == old.interval(noisy)
    assert report.exceedance(dict(asset=names, realized=x, positive=np.full(25, 0.9)))[0]["observed"] == 0.5 and worth.per_asset(names, x) == value


def test_every_single_difference_and_what_a_scenario_costs():
    tools = [f"nasa/c{i}" for i in range(4)]
    of = lambda *v: dict(zip(tools, v))
    results = dict([result("wear.nasa", "v5-free", of(1.0, 1.0, 1.0, 1.0)), result("wear.nasa", "v5", of(0.5, 0.9, 1.0, 1.4)), result("wear.nasa", "v5", of(0.7, 0.9, 1.0, 1.8), "history_without_01")])
    rows = report.paired(report.same_cells(results, [("v5-free", "v5")]))
    assert [r["improvement"] for r in rows] == pytest.approx([0.5, 0.1, 0.0, -0.4]) and [r["asset"] for r in rows] == tools
    (cost,) = report.outages(results)
    assert (cost["scenario"], cost["assets"], cost["worse"], cost["untouched"]) == ("history_without_01", 4, 2, 2) and cost["cost"] == pytest.approx(0.15)


def test_two_arms_are_compared_under_the_seeds_that_both_have():
    """Regression: the arms of the first tier have three seeds and the others one. The mean of three seeds against one seed held the noise between seeds, and a scenario
    that changes nothing had a cost"""
    def several(task, arm, by, scenario="natural"):
        parts = [result(task, arm, dict(v), scenario)[1].parts[0] | dict(seed=s) for s, v in by.items()]
        return (task, arm, scenario), scoring.Scored(parts)
    v5 = {17: {"nasa/a": 1.0, "nasa/b": 2.0}, 43: {"nasa/a": 3.0, "nasa/b": 5.0}, 101: {"nasa/a": 7.0, "nasa/b": 9.0}}
    results = dict([several("wear.nasa", "v5", v5), several("wear.nasa", "v5-gaussian", {17: {"nasa/a": 1.5, "nasa/b": 2.25}}), several("wear.nasa", "v5", {17: v5[17]}, "feed_without_2"),
                    several("wear.nasa", "v5-free", {17: {"nasa/a": 2.0}, 43: {"nasa/a": 2.0, "nasa/b": 6.0}, 101: {"nasa/c": 1.0}})])
    cells = report.same_cells(results, [("v5-gaussian", "v5"), ("v5-free", "v5")])
    one, free = ([r for r in report.paired(cells) if r["control"] == c] for c in ("v5-gaussian", "v5-free"))
    assert [r["improvement"] for r in one] == [0.5, 0.25]  # exactly the difference of seed 17
    assert [(r["asset"], r["control_loss"], r["candidate_loss"]) for r in free] == [("nasa/a", 2.0, 2.0), ("nasa/b", 6.0, 5.0)]  # a under 17 and 43, b under 43
    table = {r["control"]: r for r in report.compared(cells, {"wear.nasa"})}
    assert table["v5-gaussian"]["seeds"] == 1 and table["v5-free"]["seeds"] == 1 and table["v5-free"]["not_compared"] == 1 and {r["seeds"] for r in report.domains(results, [("v5-gaussian", "v5")])} == {1}
    (still,) = report.outages(results)
    assert (still["cost"], still["untouched"], still["seeds"]) == (0.0, 2, 1)
    assert results["wear.nasa", "v5", "natural"].summary["loss"]["per_asset"]["nasa/a"] == pytest.approx(11 / 3)  # the overview keeps every seed


# what the outcomes can say

def outcome(asset, query, status, value=None, lower=None, upper=None):
    return SimpleNamespace(asset=SimpleNamespace(key=asset), query_id=f"{asset}/{query}", status=status, value=value, lower=lower, upper=upper)


def test_the_status_of_every_outcome_is_counted():
    outcomes = [outcome("nasa/a", 0, "interval", lower=700.0, upper=900.0), outcome("nasa/a", 1, "interval", lower=200.0, upper=400.0), outcome("nasa/a", 2, "unsupported"), outcome("nasa/b", 0, "right_censored", lower=350.0)]
    found = scoring.support(registry.task("life.nasa"), {o.query_id: o for o in outcomes})
    assert found["nasa/a"] == dict(interval=2, unsupported=1, known_300=1, happened_300=0, known_600=2, happened_600=1)
    assert found["nasa/b"] == dict(right_censored=1, known_300=1, happened_300=0, known_600=0, happened_600=0)
    (row,) = report.supported(dict([result("life.nasa", "v5", {"nasa/a": 1.0}, support=found, unit="cutting_s")]))
    assert (row["dataset"], row["unit"], row["assets"], row["interval"], row["right_censored"], row["unsupported"], row["observed"], row["known_600"]) == ("nasa", "cutting_s", 2, 2, 1, 1, 0, 2)


def test_weights_for_censoring_stand_beside_the_unweighted_score():
    """Four training lives, two of which leave at 100 s: what is known later stands for twice itself. Worked out by hand."""
    seen = targets.CODE["observed"]
    training = [("t", targets.CENSORED, math.nan, 100.0, math.inf)] * 2 + [("t", seen, 400.0, 400.0, 400.0), ("t", seen, 500.0, 500.0, 500.0)]  # G = 1/2 from 100 s on
    rows = [(None, None, o) for o in (outcome("nasa/a", 0, "observed", value=50.0), outcome("nasa/a", 1, "observed", value=900.0), outcome("nasa/a", 2, "right_censored", lower=120.0))]
    table = {"asset": np.array(["nasa/a"] * 3), "failed": np.zeros(3, bool), "error/brier_300": np.array([0.04, 0.25, np.nan]), "error/happened_300": np.array([1.0, 0.0, np.nan])}
    sums = lambda training: scoring.censoring(registry.task("life.nasa"), rows, table, training)
    got = dict(zip(scoring.COUNTS, sums(training)["300"]["nasa/a"]))
    assert (got["queries"], got["known"], got["happened"], got["weight"], got["largest"]) == (3, 2, 1, 1 + 2, 2)
    assert got["brier"] == pytest.approx(0.29) and got["brier_weighted"] == pytest.approx(0.04 + 2 * 0.25) and got["log"] == pytest.approx(-math.log(0.8) - math.log(0.5))
    (row,) = report.censored(dict([result("life.nasa", "v5", {"nasa/a": 1.0}, horizons=sums(training))]))
    assert (row["known"], row["unknown"], row["happened"]) == (2, 1, 1) and row["brier"] == pytest.approx(0.145) and row["brier_weighted"] == pytest.approx(0.54 / 3)
    assert dict(zip(scoring.COUNTS, sums([])["300"]["nasa/a"]))["weight"] == 2  # no training life: no weights, and nothing breaks


def test_a_bracket_is_covered_surely_or_perhaps():
    """Regression: a crossing between two inspections had no coverage at all, so all lives of NASA and the readings of nonastreda were silent about their intervals"""
    t, fit = registry.task("life.nasa"), TaskFit(mean=0.0, sd=1.0, bins=20, reference=1.0)
    s = dict(restricted_mean=600.0, tail=0.0, q05=100.0, q50=500.0, q95=1000.0, risk_300=0.2, risk_600=0.6)
    of = lambda **o: evaluate.errors(t, fit, s, outcome("nasa/a", 0, "interval", **o))
    inside, across, late = of(lower=400.0, upper=600.0), of(lower=900.0, upper=1300.0), of(lower=1100.0, upper=1300.0)
    assert [(e["covered_surely"], e["covered_perhaps"], e["width"]) for e in (inside, across, late)] == [(1, 1, 900), (0, 1, 900), (0, 0, 900)]
    assert (inside["before_q05"], inside["before_q50"], inside["before_q95"]) == (0, None, 1) and across["before_q95"] is None and late["before_q95"] == 0
    assert (inside["foretold_300"], inside["happened_300"], inside["foretold_600"], inside["happened_600"]) == (0.2, 0.0, 0.6, 1.0)
    late = evaluate.errors(t, fit, dict(s, q95=None), outcome("nasa/a", 0, "right_censored", lower=1300.0))
    assert late["before_q95"] is None and late["before_q50"] == 0.0


def test_calibration_judges_what_is_known():
    t = {"asset": np.array(["d/a", "d/a", "d/b", "d/b"]), "error/before_q50": np.array([1.0, 0.0, 1.0, np.nan]), "error/foretold_300": np.array([0.25, 0.25, 0.21, np.nan]), "error/happened_300": np.array([1.0, 0.0, 0.0, np.nan])}
    below, chance = report.calibration(t)
    assert (below["measure"], below["predicted"], below["observed"], below["unknown"]) == ("below q50", 0.5, 0.75, 1)
    assert (chance["group"], chance["queries"], chance["observed"]) == (2, 3, 0.25) and chance["predicted"] == pytest.approx(0.23)


# views and stochastic evidence

def test_every_view_has_a_loss_and_says_what_is_really_left():
    """Two looks. In the second the third source changes nothing beside the first: what it said was derived from it"""
    view = np.array([[4.0, 3.0] + [np.nan] * 6, [8.0, 6.0, np.nan, np.nan, 7.0, 6.0, np.nan, np.nan]])
    gain, at = np.full((2, 12), np.nan), {(m, s): i for i, (m, s, _) in enumerate(EDGES)}
    gain[0, at[0, 0]] = 1.0
    gain[1, at[0, 0]], gain[1, at[2, 0]], gain[1, at[0, 4]] = 2.0, 1.0, 1.0  # adding source 2 after source 0 is no edge
    rows = {r["sources"]: r for r in report.masks({"asset": np.array(["d/a", "d/b"]), "loss_view": view, "gain/0": gain})}
    assert set(rows) == {"none", "0", "2", "0+2"} and (rows["none"]["loss"], rows["none"]["more_than_everything"], rows["none"]["queries"]) == (6.0, 1.5, 2)
    assert rows["0+2"]["effective"] == "0:1" and rows["0"]["effective"] == "0:2" and (rows["2"]["queries"], rows["2"]["not_possible"]) == (1, 1)


def test_a_posterior_that_says_nothing_new_has_collapsed():
    t = {"asset": np.array(["d/a", "d/a", "d/b"]), "failed": np.zeros(3, bool), "fresh": np.array([1.0, 0.0, 1.0]), "nats": np.zeros((3, 64)), "spread": np.array([0.1, 9.0, 0.3])}
    r = scoring.Scored([dict(seed=17, fold=2, arm="v5-latent", means={}, queries=3, failed=0, arrays=True)], [t])
    (v,) = report.posterior(r)
    assert (v["collapsed"], v["nats"], v["queries"], v["fold"]) == (1.0, 0.0, 2, 2) and v["spread"] == pytest.approx(0.2)
    t["nats"][:, :16] = 0.5
    (v,) = report.posterior(r)
    assert v["collapsed"] == 0.75 and v["nats"] == pytest.approx(8.0)


def test_groups_and_support_come_with_the_scores(forecasts, small):
    sealed, world, _ = forecasts
    found = scoring.score_seal(world, sealed, small.world.scope)
    summary, t = found["wear.synthetic"]
    a = small.world.scope.predict[0].key
    assert set(summary["groups"]) == {a} and sum(v for k, v in summary["support"][a].items() if k != "unsupported") == summary["queries"]
    r = scoring.Scored([dict(summary, groups={a: dict(device="one", setting="fast")}, seed=17, arm="v5")], [t])
    rows = {(v["by"], v["group"]): v for v in report.subgroups(r, r.arrays())}
    assert set(rows) == {("device", "one"), ("setting", "fast")} and rows["device", "one"]["loss"] == pytest.approx(r.summary["loss"]["mean"]) and rows["device", "one"]["gain_edges"] > 0
    life = found["life.synthetic"][0]
    for h, per in life["horizons"].items():
        got = dict(zip(scoring.COUNTS, per[a]))
        assert got["queries"] == life["queries"] and got["known"] == life["support"][a][f"known_{h}"] and got["brier"] / got["known"] == pytest.approx(life["means"][f"brier_{h}"][a][0])


def test_without_any_recording_the_clock_speaks_and_no_finding_is_named(small, tmp_path):
    """All sources out for the whole life: the loss of the clock and the refusals have numbers of their own"""
    w = small.world
    a = w.scope.predict[0]
    i, variants = history.tested(w.cohort, a, "history_without_012")
    f = evaluate.Frozen(small.net(stir=0.05).eval(), w.study, w.scope, 17, "model", "config", a, ("history_without_012", i, variants, {}))
    row = common.manifests.RunRow("b", "predict", "config", common.contracts.plain(w.scope), 17, code="x")
    sealed = common.artifacts.open_seal(common.seal(evaluate.forecast_asset(f, "history_without_012"), row, tmp_path / "seal"))
    found = scoring.score_seal(type("W", (), dict(cohorts={"synthetic": w.cohort})), sealed, w.scope, gains=False)
    for name, refuses in (("wear.synthetic", 0.0), ("damage.synthetic", 1.0)):
        m = found[name][0]["means"]
        assert m["clock_only"][a.key][0] == 1.0 and m["loss_clock_only"][a.key] == m["loss"][a.key] and m["abstained"][a.key][0] == refuses


# reports of a campaign that has little

def ledger(tmp_path, rows=(), transfer=None):
    config = SimpleNamespace(digest="d" * 40, name="c", primary=["fault.bearing"], data=dict(datasets=["nasa", "cwru"]), fixture_run=False, arms=dict(transfer=transfer))
    return config, SimpleNamespace(folder=tmp_path / "c", root=tmp_path, rows=list(rows), book=dict(code="x", arms=[dict(arm="v5")]))


def test_a_target_that_only_transfers_still_has_a_report(tmp_path):
    """Regression, seen on NASA to CWRU: every plain forecast is blocked for lack of a shared task, so the only scores are those after a transfer, and the report stopped"""
    assets = [f"cwru/b{i}" for i in range(5)]
    job = lambda i, stage, fit=(), predict=assets, **budget: SimpleNamespace(run_id=i, stage=stage, candidate=f"v5/{i}", seed=17, scope=dict(fold=0, fit=list(fit), predict=predict), output=f"c/{stage}/{i}", budget=budget)
    rows = [job("p", "predict"), job("embed", "embed", predict=[*assets, "cwru/b8", "cwru/b9"], support=0)]
    common.status(tmp_path / rows[0].output, "BLOCKED", run_id="p", reason="no_label_compatible_output: no output of ['wear.nasa'] exists for ['cwru']")
    for i, way in enumerate(("adapter", "twin")):
        rows.append(job(way, "adapt", ["cwru/b8", "cwru/b9"], way=way, draw=0, support=2))
        common.status(tmp_path / rows[-1].output, "SUCCEEDED", run_id=way)
        common.write(tmp_path / rows[-1].output / "support.json", json.dumps(dict(epoch=3, chosen=True, rank=None, support={"fault.bearing": 0.7}, tasks=["fault.bearing"], classes={"fault.bearing": dict(inner_race=1, cage=0)})))
        scoring.save(tmp_path / "c/scores" / way, "fault.bearing", dict(means=dict(loss={a: [0.5 + 0.1 * i, 4] for a in assets}, correct={a: [0.25, 4] for a in assets}), queries=20, failed=0), None,
                     arm=f"v5/{way}", seed=17, scenario="natural", fold=0, adapt=dict(way=way, draw=0, support=2, losses={"fault.bearing": 0.7 + 0.1 * i}))
    rows.append(job("labels", "labels"))
    common.status(tmp_path / rows[-1].output, "SUCCEEDED", run_id="labels")
    log = dict(labelled=9, weighted=False, complete=4, identities=1e-12, integration={"life.nasa": dict(mean=1e-5, largest=2e-4)}, censoring={"life.nasa@300": dict(known=5, unknown=4, largest=3.0, assets=2, gain=0.1, gain_weighted=0.2)})
    common.write(tmp_path / rows[-1].output / "table" / "CHECKPOINT.json", json.dumps(dict(about=dict(log=log))))
    folder = report.write(*ledger(tmp_path, rows, dict(budgets=[0, 1, 2, 8], draws=2)))
    read = lambda n: list(csv.DictReader(io.StringIO((folder / f"{n}.csv").read_text(encoding="utf-8"))))
    moved = {r["way"]: r for r in read("transfer")}
    assert set(moved) == {"adapter", "twin", "choice"} and float(moved["adapter"]["loss"]) == 0.5 and float(moved["adapter"]["correct"]) == 0.25 and read("overview") == []
    assert [r["state"] for r in read("failures")] == ["no answer in the data"]
    assert [(r["measure"], r["ask"], r["largest"], r["unknown"]) for r in read("labels")] == [("integration error", "life.nasa", "0.0002", ""), ("censoring", "life.nasa@300", "3", "4")]
    held = read("supports")
    assert [(r["way"], r["assets"], r["classes"]) for r in held if r["supported"] == "True"] == [(w, "cwru/b8 cwru/b9", "fault.bearing: inner_race 1, cage 0") for w in ("adapter", "twin")]
    assert [(r["budget"], "too few" in r["assets"]) for r in held if r["supported"] == "False"] == [("8", True)]
    said = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert said["unsupported_jobs"] == 1 and "fault" not in said["unsupported"]["cwru"] and "life" in said["unsupported"]["cwru"]
    with pytest.raises(SystemExit, match="no scores"):
        report.write(*ledger(tmp_path / "other"))


def test_an_audit_with_problems_is_in_the_table_of_audits(tmp_path):
    """Regression: an audit that finds something ends as a failed job, and the table left failed jobs out"""
    row = SimpleNamespace(run_id="a", stage="audit", candidate="v5", seed=17, scope=dict(fold=0), output="c/audit/a", budget={})
    common.status(tmp_path / row.output, "FAILED", run_id="a", reason="1 parts do not learn as intended")
    common.write(tmp_path / row.output / "gradient_audit.json", json.dumps(dict(rows=40, problems=["gain: no gradient"], reproduced=True, absent=[])))
    _, audits, _, failures, _ = report.jobs_tables(ledger(tmp_path, [row])[1])
    assert (audits[0]["problems"], audits[0]["first"], audits[0]["status"]) == (1, "gain: no gradient", "FAILED") and failures[0]["run_id"] == "a"


def test_a_fit_that_crashed_is_in_the_table_of_failures(tmp_path):
    """Regression, seen on XJTU-SY: an audit died below Python, its folder still said RUNNING, and the report said that no job had failed"""
    from wp13_evidence.v5 import farm
    rows = [SimpleNamespace(run_id=i, stage=stage, candidate="v5", seed=17, scope=dict(fold=0), output=f"c/{stage}/{i}", budget={}, depends_on=needs)
            for i, stage, needs in (("crashed", "teacher", ()), ("child", "labels", ("crashed",)), ("ended", "teacher", ()), ("twice", "teacher", ()), ("later", "teacher", ()), ("seal", "seal", ("child",)))]
    board = farm.Board(tmp_path / "c" / "farm", "test")
    for i, state in (("crashed", "RUNNING"), ("ended", "RUNNING"), ("twice", "SUCCEEDED")):
        common.status(tmp_path / f"c/teacher/{i}", state, run_id=i)
    board.fail("crashed", "code", "Fatal\naccess violation")
    board.fail("twice", "killed", "the first attempt was ended")
    failures = report.jobs_tables(ledger(tmp_path, rows)[1])[3]
    assert {r["run_id"]: (r["state"], r["reason"]) for r in failures} == {
        "crashed": ("failed", "access violation"), "child": ("needs something that failed", ""), "seal": ("needs something that failed", ""), "ended": ("began and did not end", "")}


def test_a_law_of_gains_is_compared_asset_by_asset():
    gains = [dict(arm=a, task="wear.nasa", horizon=0, source="all", log_score=v) for a, v in (("v5-gaussian", 2.0), ("v5", 1.5))]
    per = {("gains", "wear.nasa", "v5-gaussian"): {17: dict(a=2.0, b=2.0, c=2.0)}, ("gains", "wear.nasa", "v5"): {17: dict(a=1.0, b=1.5, c=2.0), 43: dict(a=9.0, b=9.0, c=9.0)}}  # the control has one seed
    r = next(r for r in report.hypotheses([], gains, [], per) if r["control"] == "v5-gaussian" and r["id"] == "V5-H3")
    assert r["improvement"] == 0.5 and r["assets"] == 3 and r["seeds"] == 1 and r["low"] <= 0.5 <= r["high"] and r["verdict"] == "lower"
    assert (r["control_value"], r["candidate_value"]) == (2.0, 1.5)
    del per["gains", "wear.nasa", "v5"][17]
    assert next(r for r in report.hypotheses([], gains, [], per) if r["control"] == "v5-gaussian")["verdict"] == "no seed in common"
