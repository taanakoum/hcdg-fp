"""Wear per cutting edge (step 12, D-091 and D-092)."""

import numpy as np
import pytest

from scripts import run_edges as edges
from wp10_hcdg import dynamics
from wp10_hcdg.dynamics import Process
from wp10_hcdg.rate import log_rate


@pytest.fixture(autouse=True)
def small(monkeypatch, tmp_path):
    """A coarse grid, one exponent and an own cache."""
    monkeypatch.setattr(edges, "SPACING", 4.0)
    monkeypatch.setattr(edges, "CS", (1.0,))
    monkeypatch.setattr(edges, "KAPPAS", (0.1,))
    monkeypatch.setattr(edges, "NOISES", (4.5,))
    monkeypatch.setattr(edges, "STARTS", ((18.0, 8.0),))
    monkeypatch.setattr(edges, "CACHE", tmp_path)
    cached = (edges.tables, edges.edge_likelihood, edges.engine)
    [f.cache_clear() for f in cached]
    yield
    [f.cache_clear() for f in cached]


def simulated(rng, sd_v, runs=12, rate=100.0, noise=4.5, kappa=0.1):
    """Grades of one tool: every pass wears all four edges, one edge is photographed per pass."""
    s = np.arange(1, 4 * runs + 1) * 1200 / (4 * runs) * 100 / rate
    r = rate / dynamics.clock(dynamics.S_REF, 1.0) * np.exp(sd_v * rng.standard_normal(4))
    a = np.diff(np.append(0, dynamics.clock(s / 1000, 1.0)))
    w = 18 + np.cumsum(rng.gamma(a / kappa, kappa * r[:, None], (4, len(s))), axis=1)
    return [(k % 4, float(t), float(w[k % 4, k] + noise * rng.standard_t(5))) for k, t in enumerate(s)]


def test_edge_table_is_the_likelihood_of_the_registered_filter():
    rows = [(300.0, 25.0), (900.0, 60.0), (1500.0, 88.0)]
    g = dynamics.grid(1.0, edges.SPACING)
    want = dynamics.grade_tables([y for _, y in rows], [t for t, _ in rows], 1.0, edges.KAPPAS, edges.NOISES, g)
    got = edges.edge_table(rows, 1.0)[0, 0]
    want = want[0.1, 4.5][:len(got)]
    keep = want > want.max() - 20
    got, want = got[keep], want[keep]
    np.testing.assert_allclose(got - want, (got - want)[0], atol=1e-6)


def test_evidence_tells_edge_rates_from_edge_starts(monkeypatch):
    """Planted uneven rates favour a spread between edges; planted equal rates do so no more than by chance."""
    monkeypatch.setattr(edges, "KAPPAS", (0.02,))  # at 0.1 random wear alone spreads the edges by 29% and hides the rates
    rng, change = np.random.default_rng(0), {}
    for sd in (0.0, 0.4):
        rows = {f"sim/{sd}-{i}": simulated(rng, sd, kappa=0.02) for i in range(5)}
        monkeypatch.setattr(edges, "grades", lambda t, rows=rows: (rows[t], np.inf))
        total = sum(edges.evidence(t, "all") for t in rows)
        change[sd] = max(total[:, :, :, :, i].max() for i in (3, 4, 5)) - total[:, :, :, :, 0].max()
    assert change[0.0] < 1.35 and change[0.4] > 5  # 1.35: 95% point for a spread that is truly zero, at its boundary


def test_edge_order_does_not_matter(monkeypatch):
    rows = simulated(np.random.default_rng(1), 0.3)
    monkeypatch.setattr(edges, "grades", lambda t: ([((e + (t == "sim/b")) % 4, s, y) for e, s, y in rows], np.inf))
    np.testing.assert_allclose(edges.evidence("sim/a", "all"), edges.evidence("sim/b", "all"), rtol=1e-6)


def test_first_edge_forecast_agrees_with_simulation(monkeypatch):
    """Before any grade: the mean time to the first of four edges, against 20,000 simulated tools."""
    monkeypatch.setattr(edges, "SPACING", 1.0)
    monkeypatch.setattr(edges, "grades", lambda t: ([], 0.0))
    monkeypatch.setattr(edges, "worst_end", lambda t: (150.0, 0))
    monkeypatch.setattr(edges.train, "series", lambda t: dict(exposure_s=[100.0]))
    i = (0, 0, 0, 0, edges.SD_V.index(0.2), len(edges.MU) - 4, edges.SD_U.index(0.2))
    got = edges.worst_forecast("sim/x", i)["bias"] + 50
    rng, n = np.random.default_rng(2), 20000
    x = log_rate(dynamics.grid(1.0, 1.0).rate, 1.0)
    r = np.exp(rng.normal(edges.MU[i[5]], 0.2, n)[:, None] + rng.normal(0, 0.2, (n, 4))) / dynamics.clock(dynamics.S_REF, 1.0)
    assert x[0] < edges.MU[i[5]] < x[-1]
    s = np.arange(0, 12000, 20.0)
    a = np.diff(dynamics.clock(s / 1000, 1.0))
    w = np.zeros((n, 4)) + np.clip(rng.normal(18, 8, (n, 4)), 0, None)
    end = np.full(n, s[-1])
    for k, d in enumerate(a):
        w += rng.gamma(d / 0.1, 0.1 * r)
        end = np.where((w.max(axis=1) >= 110) & (end == s[-1]), s[k + 1], end)
    alive = end > 100
    assert abs(got - (end[alive] - 100).mean()) < 0.03 * end.mean()
