"""Wear transition kernel and process prior (handbook sections 4, 7 and 23)."""

import numpy as np
import pytest
from scipy import stats
from scipy.special import gammainc

from wp10_hcdg import dynamics
from wp10_hcdg.dynamics import Process
from wp10_hcdg.numerics import (Grid, NumericsError, Transition, increment_kernel, multivariate_t, student_t)


def test_zero_exposure_is_the_identity():
    k = increment_kernel(0, [1.0, 5.0], 1.0, 20)
    assert (k[:, 0] == 1).all() and k.sum() == 2
    g = Grid(1.0, 50.0, (5.0, 20.0))
    p = np.random.default_rng(0).random((2, 51))
    assert (Transition(0, 0.1, g).forward(p) == p).all() and (Transition(0, 0.1, g).backward(p) == p).all()


def test_exposure_cannot_decrease():
    with pytest.raises(NumericsError):
        increment_kernel(-0.1, [1.0], 1.0, 20)


@pytest.mark.parametrize("shape", [1e-3, 0.05, 0.5, 3.0, 40.0])
def test_kernel_keeps_mass_and_mean(shape):
    scales = np.array([0.3, 2.0, 6.0]) / max(shape, 1)
    k = increment_kernel(shape, scales, 0.5, 1200)
    assert (k >= 0).all()
    assert k.sum(axis=1) == pytest.approx(1, abs=1e-12)
    assert k @ (np.arange(1200) * 0.5) == pytest.approx(shape * scales, rel=1e-6)


@pytest.mark.parametrize("spacing,expected", [(5.0, 0.522181), (2.5, 0.524356), (1.0, 0.531325), (0.5, 0.533453)])
def test_handbook_grid_values(spacing, expected):
    """Section 23: thirty steps of shape 0.5 and scale 2 have mean 30 and P(W < 30) = 0.534346."""
    g = Grid(spacing, 170.0, (2.0,))
    p = np.zeros((1, len(g.wear)))
    p[0, 0] = 1
    step = Transition(0.5, 1.0, g)
    for _ in range(30):
        p = step.forward(p)
    cdf = p[0, g.wear < 30].sum() + 0.5 * p[0, np.isclose(g.wear, 30)].sum()
    assert p @ g.wear == pytest.approx(30, abs=1e-4)
    assert cdf == pytest.approx(expected, abs=2e-6)
    if spacing == 0.5:
        assert abs(cdf - gammainc(15, 15)) < 0.005


def test_mass_beyond_the_grid_is_kept_in_the_top_node():
    g = Grid(1.0, 60.0, (10.0, 40.0))
    p = np.zeros((2, 61))
    p[:, 50] = 0.5
    out = Transition(2.0, 1.0, g).forward(p)
    assert out.sum(axis=1) == pytest.approx(0.5)
    # exact mass of the increments that reach the last cell, up to the split of that cell
    exact = 0.5 * stats.gamma.sf(10, 2.0, scale=[10.0, 40.0])
    assert (out[:, -1] >= exact - 1e-9).all() and out[:, -1] == pytest.approx(exact, abs=0.02)


def test_backward_is_the_adjoint_of_forward():
    rng = np.random.default_rng(1)
    g = Grid(1.0, 80.0, (5.0, 30.0, 60.0))
    p, f = rng.random((2, 3, 81))
    step = Transition(0.7, 0.2, g)
    assert (step.forward(p) * f).sum(axis=1) == pytest.approx((p * step.backward(f)).sum(axis=1), rel=1e-10)


def test_splitting_an_interval_without_information_changes_little():
    """The continuous law is unchanged by splitting; the grid adds diffusion that must shrink with the spacing."""
    error = []
    for spacing in (2.0, 1.0, 0.5):
        g = Grid(spacing, 200.0, (30.0,))
        p = np.zeros((1, len(g.wear)))
        p[0, round(20 / spacing)] = 1
        whole = Transition(10.0, 0.1, g).forward(p)
        parts = p
        for _ in range(20):
            parts = Transition(0.5, 0.1, g).forward(parts)
        error.append(abs(np.cumsum(whole) - np.cumsum(parts)).max())
        assert parts @ g.wear == pytest.approx(whole @ g.wear, abs=1e-6)
    assert error[0] > error[1] > error[2] and error[2] < 0.01


def test_student_t_matches_scipy():
    e = np.linspace(-40, 40, 17)
    assert student_t(e, 7.0) == pytest.approx(stats.t.logpdf(e, 5, scale=7.0))
    cov = np.array([[4.0, 1.0], [1.0, 9.0]])
    x = np.random.default_rng(0).normal(size=(6, 2)) * 5
    assert multivariate_t(x, cov) == pytest.approx(stats.multivariate_t(shape=cov, df=5).logpdf(x))
    assert multivariate_t(e[:, None], np.array([[49.0]])) == pytest.approx(student_t(e, 7.0))


def _fleet(seed, tools=12, process=Process(1.5, 0.05, 6.0), median=90.0, sd=0.3):
    rng = np.random.default_rng(seed)
    s = np.arange(1, 41) * 97.0
    out = []
    for _ in range(tools):
        rate = median * np.exp(sd * rng.normal()) / dynamics.clock(dynamics.S_REF, process.c)
        w = dynamics.simulate(rng, s, process, max(0, rng.normal(20, 4)), rate)
        out.append((rate, w, (w + process.noise * rng.standard_t(5, len(s))).tolist()))
    return s, out


def test_simulated_population_is_recovered():
    process = Process(1.5, 0.05, 6.0)
    g = dynamics.grid(process.c)
    s, fleet = _fleet(3)
    steps = dynamics.transitions(s, process, g)
    tables = [dynamics.grade_table(y, steps, process, g) for _, _, y in fleet]
    prior = dynamics.fit_prior(tables, process, g)
    assert prior.p.sum() == pytest.approx(1)
    assert prior.summary["rate_median"] == pytest.approx(90, rel=0.25)
    assert 0.15 < prior.summary["rate_sd"] < 0.5
    assert prior.summary["w0_mean"] == pytest.approx(20, abs=6)
    # each tool's own rate is recovered well inside the population spread
    error = []
    for (rate, _, _), t in zip(fleet, tables):
        post = np.exp(t - t.max()) * prior.p.T
        error.append(np.log(rate) - post.sum(0) @ np.log(g.rate) / post.sum())
    assert np.sqrt(np.mean(np.square(error))) < 0.12


def test_evidence_prefers_the_true_clock():
    s, fleet = _fleet(5)
    evidence = {}
    for c in (1.0, 1.5, 2.0):
        process = Process(c, 0.05, 6.0)
        g = dynamics.grid(c)
        steps = dynamics.transitions(s, process, g)
        evidence[c] = dynamics.fit_prior([dynamics.grade_table(y, steps, process, g) for _, _, y in fleet],
                                         process, g).log_evidence
    assert max(evidence, key=evidence.get) == 1.5


def test_simulation_is_deterministic():
    assert _fleet(7)[1][0][2] == _fleet(7)[1][0][2]


def test_production_grid_meets_the_frozen_tolerances():
    """G1: below 1% survival probability and 10 s median remaining life against a grid twice as fine."""
    import json

    from scripts import check_convergence
    g = dynamics.grid(1.0)
    assert (g.spacing, len(g.rates)) == check_convergence.GRIDS["0.5 um, 49 rates"]
    rows = [r for r in json.loads(check_convergence.OUT.read_text(encoding="utf-8")) if r["grid"] == "0.5 um, 49 rates"]
    assert len(rows) == 2 * len(check_convergence.PROCESSES)
    assert max(r["worst_survival_change"] for r in rows) < 0.01
    assert max(r["median_rul_change_s"] for r in rows) < 10
