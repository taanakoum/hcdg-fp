"""First passage of the wear limit (handbook sections 8 and 23)."""

import numpy as np
import pytest

from wp10_hcdg import dynamics
from wp10_hcdg.dynamics import Process
from wp10_hcdg.numerics import Grid
from wp10_hcdg.survival import SurvivalTable, log_censored, log_interval, summary, survival


def point(g, wear, rate=0):
    p = np.zeros((len(g.rate), len(g.wear)))
    p[rate, np.flatnonzero(np.isclose(g.wear, wear))[0]] = 1
    return p


def spread(g, seed=0):
    w = np.exp(-0.5 * ((g.wear - 60) / 12) ** 2)
    r = np.exp(-0.5 * ((np.log(g.rate) - np.log(g.rate).mean()) / 0.3) ** 2)
    p = r[:, None] * w
    return p / p.sum()


def test_handbook_survival_value():
    """Section 23: 0.467204 analytically, and by simulation in one step or two."""
    process, g = Process(1.5, 0.2), Grid(1.0, 100.0, (14.0,))
    s = survival(point(g, 40), g, process, 70.0, 1000.0, [1200.0])[0]
    assert s == pytest.approx(0.467204, abs=1e-6)
    rng = np.random.default_rng(20261219)
    a = (dynamics.clock(2.2, 1.5) - 1) / 0.2
    first = (dynamics.clock(1.4, 1.5) - 1) / 0.2
    se = np.sqrt(s * (1 - s) / 300_000)
    one = np.mean(40 + rng.gamma(a, 2.8, 300_000) < 70)
    two = np.mean(40 + rng.gamma(first, 2.8, 300_000) + rng.gamma(a - first, 2.8, 300_000) < 70)
    assert abs(one - s) < 4 * se and abs(two - s) < 4 * se


def test_zero_horizon_is_the_alive_indicator():
    process, g = Process(), Grid(1.0, 200.0, (20.0,))
    assert survival(point(g, 109), g, process, 110.0, 500.0, [0.0])[0] == 1
    assert survival(point(g, 111), g, process, 110.0, 500.0, [0.0, 60.0]).tolist() == [0, 0]


def test_a_node_at_the_limit_is_half_below_it():
    process, g = Process(), Grid(1.0, 200.0, (20.0,))
    s = survival(point(g, 110), g, process, 110.0, 500.0, [0.0, 600.0])
    assert s[0] == 0.5 and s[1] < 1e-6
    # a limit between two nodes needs no split
    assert survival(point(g, 110), g, process, 110.4, 500.0, [0.0])[0] == 1


def test_survival_converges_quickly_in_the_spacing():
    """Fails if the node at the limit counts as fully crossed: the error is then about spacing / 2 times the density."""
    process, exact = Process(1.0, 0.02), None
    error = {}
    for spacing in (0.125, 0.5, 1.0):
        g = Grid(spacing, 200.0, (30.0,))
        w = np.exp(-0.5 * ((g.wear - 108) / 4) ** 2)[None]
        s = survival(w / w.sum(), g, process, 110.0, 2000.0, [0.0, 60.0, 300.0])
        exact = s if exact is None else exact
        error[spacing] = abs(s - exact).max()
    assert error[1.0] < 0.004 and error[0.5] < 0.001


def test_survival_falls_with_horizon_and_rises_with_the_limit():
    process, h = Process(1.5, 0.05), np.arange(0, 9000, 60.0)
    g = dynamics.grid(1.5)
    s = [survival(spread(g), g, process, b, 1500.0, h) for b in (90.0, 110.0, 130.0)]
    assert all((np.diff(x) <= 1e-15).all() for x in s)
    assert (s[0] <= s[1]).all() and (s[1] <= s[2]).all()


@pytest.mark.parametrize("c,kappa", [(1.0, 0.02), (1.25, 0.05), (1.5, 0.2), (2.0, 0.4)])
def test_table_matches_the_direct_sum(c, kappa):
    process, h = Process(c, kappa), np.arange(0, 15001, 60.0)
    g = dynamics.grid(c)
    table = SurvivalTable(g, process, 110.0, 21000.0)
    for s0 in (97.0, 1500.0, 5500.0):
        assert table(spread(g), s0, h) == pytest.approx(survival(spread(g), g, process, 110.0, s0, h), abs=5e-4)


def test_summary_of_a_known_distribution():
    h = np.arange(0, 30001, 30.0)
    s = 0.8 * np.exp(-h / 1000)
    r = summary(h, s)
    assert r["mean"] == pytest.approx(800, rel=1e-3)
    assert r["crossed_mass"] == pytest.approx(0.2)
    assert r["quantiles"][0.1] == 0 and r["quantiles"][0.5] == pytest.approx(1000 * np.log(1.6), rel=1e-3)
    assert r["tail_mass"] < 1e-12


def test_unresolved_tail_is_reported_not_treated_as_failure():
    h = np.arange(0, 601, 60.0)
    assert summary(h, np.full(len(h), 0.9))["tail_mass"] == pytest.approx(0.9)


def test_interval_and_censoring_likelihoods():
    a, b = np.exp(-1.0), np.exp(-1.2)
    assert log_interval(a, b) == pytest.approx(np.log(a - b))
    assert log_interval(1e-200, 0.5e-200) == pytest.approx(np.log(0.5e-200))
    assert log_interval(0.3, 0.3) == -np.inf
    assert log_censored(a) == pytest.approx(-1.0)


@pytest.mark.parametrize("c,kappa", [(1.0, 0.02), (1.5, 0.1)])
def test_first_passage_agrees_with_simulated_tools(c, kappa):
    """Whole chain: prior, forward filter without evidence, survival, against directly simulated crossing times."""
    process, g = Process(c, kappa), dynamics.grid(c, spacing=0.5, rates=97)
    x = np.log(g.rate * dynamics.clock(dynamics.S_REF, c))
    p = np.exp(-0.5 * ((x - np.log(90)) / 0.25) ** 2)[:, None] * np.exp(-0.5 * ((g.wear - 25) / 5) ** 2)
    p /= p.sum()
    now = np.arange(1, 13) * 97.0
    for step in dynamics.transitions(now, process, g):
        p = step.forward(p)
    h = np.array([0, 300.0, 600.0, 1200.0, 2400.0])
    s = survival(p, g, process, 110.0, now[-1], h)
    rng = np.random.default_rng(11)
    n = 200_000
    rate = 90 * np.exp(0.25 * rng.normal(size=n)) / dynamics.clock(dynamics.S_REF, c)
    w0 = np.abs(25 + 5 * rng.normal(size=n))
    for k, x in enumerate(h):
        a = dynamics.clock((now[-1] + x) / 1000, c) / kappa
        assert s[k] == pytest.approx(np.mean(w0 + rng.gamma(a, kappa * rate) < 110), abs=0.006)
