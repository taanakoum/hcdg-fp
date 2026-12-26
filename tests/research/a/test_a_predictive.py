"""Log density of the later changes, the evaluation at every gap, the trade-off table, and the checks on what history already says."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from wp12_research import predictive as P
from wp12_research import run

ROOT = Path(__file__).resolve().parents[3]


def arrays(change, error, grid=(0.0, 200.0, 400.0, 800.0)):
    return dict(grid=np.array(grid), change=np.asarray(change, float), noise=np.zeros((len(change), 3)), reading_error=np.array(error, float))


def test_one_path_with_a_known_start_gives_the_product_of_the_reading_errors():
    a = arrays([[0, 10, 20, 40]], (8.0, 5.0, 1.0))
    want = stats.t(5, scale=8).logpdf([15 - 10, 18 - 30])
    assert P.log_density(a, [15, 18], [200, 600]) == pytest.approx(want.sum(), abs=1e-9)  # 600 s lies between two points of the grid


def test_without_a_known_start_the_changes_share_its_error():
    """With normal errors the joint law of the changes has the covariance diag(s^2) + s^2 11' of chapter 3.1."""
    a = arrays([[0, 10, 20, 40]], (8.0, 0.0, 0.0))
    y = np.array([25.0, 32.0, 50.0])
    want = stats.multivariate_normal([10, 20, 40], 64 * (np.eye(3) + 1)).logpdf(y)
    assert P.log_density(a, y, [200, 400, 800]) == pytest.approx(want, abs=0.02)
    apart = stats.norm(scale=8 * np.sqrt(2)).logpdf(y - [10, 20, 40]).sum()
    assert abs(want - apart) > 0.2  # so the test would notice independent errors


def test_the_density_is_a_mean_over_paths_and_prefers_the_law_that_made_the_data():
    rng = np.random.default_rng(0)
    right = arrays(np.cumsum(rng.gamma(4, 5, (4000, 4)), 1) * [0, 1, 1, 1], (4.0, 5.0, 1.0))
    two = [P.log_density(dict(right, change=right["change"][i:i + 1]), [30], [200]) for i in (0, 1)]
    assert P.log_density(dict(right, change=right["change"][:2]), [30], [200]) == pytest.approx(np.logaddexp(*two) - np.log(2), abs=1e-9)
    late = dict(right, change=right["change"] * 1.5)
    gain = [P.log_density(right, y, [200, 400, 800]) - P.log_density(late, y, [200, 400, 800]) for y in right["change"][:200, 1:] + 4 * rng.standard_t(5, (200, 3))]
    assert np.mean(gain) > 0.3
    assert P.log_density({k: v for k, v in right.items() if k != "reading_error"}, [30], [200]) is None  # a forecast from before this was stated


def test_every_later_reading_is_scored_at_its_own_distance():
    rng = np.random.default_rng(1)
    a = arrays(np.linspace(0, 80, 4) * rng.normal(1, 0.1, (2000, 1)), (4.0, 5.0, 1.0), (0.0, 1000.0, 2000.0, 3200.0))
    later = {"q": {"1 passes": (100.0, 2.5), "4 passes": (500.0, 13.0), "9 passes": (1000.0, 90.0), "20 passes": (9999.0, 1.0), "200s": (200.0, 5.0)}}
    s = P.metric(later)(dict(query_id="q", exposure=0.0), a, None, None)
    assert s["covered_0-150s"] == 1.0 and s["covered_300-600s"] == 1.0 and s["covered_600-1200s"] == 0.0 and s["crps_150-300s"] is None and s["crps_2400-3200s"] is None
    assert s["crps_every_gap"] == pytest.approx(np.mean([s["crps_0-150s"], s["crps_300-600s"], s["crps_600-1200s"]])) and s["log_density"] > 0


def test_only_objectives_beaten_on_both_sides_leave_the_frontier():
    good = P.frontier(dict(full=(1.0, 5.0), energy=(0.9, 6.0), event=(1.2, 4.0), poor=(1.1, 5.5), same=(1.0, 5.0), missing=(None, 1.0)))
    assert good == dict(full=True, energy=True, event=True, poor=False, same=True)


def test_a_proxy_that_the_history_rebuilds_is_named():
    rng = np.random.default_rng(2)
    tool, W = np.repeat(np.arange(8), 30), np.tile(np.linspace(20, 120, 30), 8)
    H = rng.normal(size=(240, 5))
    copy = P.history_share(H, H @ [1, 2, 0, 0, 1.0], tool, W[:, None])
    fresh = P.history_share(H, W + rng.normal(0, 5, 240), tool, W[:, None])
    assert copy["rebuilt"] and not fresh["rebuilt"] and fresh["history"] < 0.1 < 0.9 < fresh["wear_and_exposure"]
    assert P.history_share(H[:20], W[:20], tool[:20], W[:20, None]) is None


def test_errors_that_go_together_are_found_and_independent_ones_are_not():
    rng, rows = np.random.default_rng(3), []
    for t in range(9):
        a, b = np.zeros(200), rng.normal(size=200)
        for i in range(1, 200):
            a[i] = 0.7 * a[i - 1] + rng.normal()
        rows += [(t, 0, i, a[i]) for i in range(200)] + [(t, 1, i, b[i]) for i in range(200)] + [(t, 2, i, 0.8 * b[i] + 0.6 * rng.normal()) for i in range(200)]
    t, k, at, e = map(np.array, zip(*rows))
    d = P.dependence(e, t, k, at, "abc")
    assert d["following"]["a"]["correlation"] == pytest.approx(0.7, abs=0.05) and abs(d["following"]["b"]["correlation"]) < 0.07
    assert d["together"]["b and c"]["correlation"] == pytest.approx(0.8, abs=0.05) and abs(d["together"]["a and b"]["correlation"]) < 0.07


def test_the_innovations_of_the_law_are_free_of_its_lasting_error():
    """Made-up readings with a lasting error of 12 um per tool: with the state alone successive errors go together, after the earlier readings
    of the tool have been taken into account they do not."""
    from p14_common.synthetic import REGISTRY
    from wp12_research import fixture
    from wp12_research import train as tr
    from wp12_research.conditional_innovations import no_baseline
    from wp12_research.process import Noise, ProcessSpec, WearProcess
    c, scope, store, labels, _ = fixture.setting("positive", 1, tools=9)
    d = tr.TrainingData(scope, "synthetic", c.records, c.links, REGISTRY, store, labels)
    rng, prox = np.random.default_rng(4), []
    for t, e in enumerate(d.events):
        n = len(e.at)
        prox.append(tr.Proxies(np.column_stack([d.wear[t][e.at - 1] + rng.normal(0, 12) + rng.normal(0, 3, n), np.full((n, 3), np.nan)]), np.full((n, 4), 3.0), np.zeros((n, 0), np.float32)))
    p = WearProcess(ProcessSpec("static"), mu=3.9, sigma_u=0.4).requires_grad_(False)
    s = tr.configure(dict(law=dict(history="none", bias="all")))["law"]
    law, _ = tr.make_law(d, prox, s, 0)
    fit = tr.LawFit(d, prox, p, law, None, no_baseline, tr.reference_paths(d, p, 4.0, 0, 8, particles=96))
    fit.start(list(range(len(d.events))))
    e = fit.innovations(Noise(0))
    assert e.shape == (3, len(fit.t), 4) and np.isnan(e[:, :, 1:]).all()
    at = np.array([d.events[t].at[i] for t, i in zip(fit.t.numpy(), fit.i.numpy())])
    seen = [P.dependence(v[:, 0], fit.t.numpy(), fit.src.numpy(), at, d.sources.names)["following"] for v in e]
    name = max(seen[0], key=lambda k: seen[0][k]["tools"])
    assert seen[0][name]["correlation"] > 0.6 and abs(seen[2][name]["correlation"]) < 0.3
    assert torch.isfinite(fit.density(Noise(0))).all()


def test_the_history_only_control_shows_nothing_new():
    from dataclasses import replace

    from wp12_research import scenarios
    from wp12_research.observations import Proxies

    class E:
        ids, src = tuple("abcdef"), np.array([0, 1, 0, 1, 0, 1])
    z = np.arange(24.0).reshape(6, 4)
    f = scenarios.Wrong.__new__(scenarios.Wrong)
    f.how = scenarios.scenario("history-only")
    _, new = f.adjust(E, Proxies(z, np.ones((6, 4)), np.zeros((6, 0))))
    assert np.isnan(new.z[:2]).all() and np.array_equal(new.z[2:], z[:4]) and replace(new, z=z).z is z


def test_the_long_life_challenge_withholds_the_longest_and_as_many_others():
    config = run.read_config(ROOT / "configs/research/a/full.yaml")
    try:
        arms = run.long_lived_splits(config)
    except FileNotFoundError:
        pytest.skip("the raw data are not on this computer")
    a, b = arms["long-lived held"], arms["others held"]
    long = {s.predict[0] for s in a}
    assert len(a) == len(b) == len(long) == 3
    for x, y in zip(a, b):
        assert x.predict == y.predict and len(x.fit) == len(y.fit) < 8 and not set(x.fit) & long and set(y.fit) & long
        assert not set(x.fit) & set(x.sealed) and not set(y.fit) & set(y.sealed)
    assert json.dumps([s.digest for s in a]) != json.dumps([s.digest for s in b])
