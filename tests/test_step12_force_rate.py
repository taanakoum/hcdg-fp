"""Force in the wear rate and the repaired life evidence (step 12, D-089)."""

import numpy as np
import pytest

from wp10_hcdg import calibration, features, rate, train
from wp10_hcdg.adapters import hmm
from wp10_hcdg.dynamics import Process, grid, transitions
from wp10_hcdg.filter import marginals
from wp10_hcdg.heads import Spec
from wp10_hcdg.numerics import student_t
from wp10_hcdg.survival import SurvivalTable

FORCE = Spec("force", (("force_abs", 0),))
SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")
CAL = calibration.LifeCalibration(intercept=0.1, slope=0.8, drift=0.0, mean_life=4.0, spread=6.0, between=0.1, noise=0.05, repeat=0.2, tools=8)
M, S, LIFE = np.array([-1.2, -1.0]), np.array([0.5, 0.6]), np.linspace(1, 8, 200)


def test_defaults_are_the_frozen_likelihood():
    """The changes are extra arguments: without them the value is the one of D-051, written out here."""
    n, d = 2 * 0.8 / 1.2, LIFE - 4.0
    scale = np.sqrt(0.1 * (1 + 1 / 8 + d ** 2 / 6) + 0.05 / n)
    np.testing.assert_array_equal(CAL.loglik(M, S, LIFE), student_t(-1.1 - 0.1 - 0.8 * d, scale, 6))


def test_leverage_widens_the_evidence():
    width = [np.ptp(LIFE[(v := CAL.loglik(M, S, LIFE, h)) > v.max() - 1]) for h in (0.0, 4.0, 20.0)]
    assert width[0] < width[1] < width[2]


def test_flat_part_bounds_what_force_can_overrule():
    """However far off the reading, the ratio between two lives stays below the density ratio to the flat part."""
    weight, density = 0.1, 0.05
    for shift in (0, -5, -50):
        v = CAL.loglik(M + shift, S, LIFE, 0.0, (weight, density))
        peak = CAL.loglik(M + shift, S, LIFE).max()
        assert np.ptp(v) <= np.logaddexp(np.log1p(-weight) + peak, np.log(weight * density)) - np.log(weight * density) + 1e-9
        assert np.ptp(v) <= np.ptp(CAL.loglik(M + shift, S, LIFE)) + 1e-9


def test_force_without_fz_ignores_fz():
    f = hmm.module("wp02.features").physical_features
    rng, t = np.random.default_rng(0), np.arange(4000) / 1000
    x = rng.standard_normal((4000, 3)) + 1
    y = x.copy()
    y[:, 2] = 7 * rng.standard_normal(4000) - 30
    a, b = (np.concatenate([np.ravel(p) for p in f(v, t, 1000.0)[:2]]) for v in (x, y))
    same = np.isclose(a, b, equal_nan=True)
    assert len(a) == 36 and same[features.FORCE_XY].all()
    assert not same[np.setdiff1d(np.arange(36), features.FORCE_XY)].any()


def test_rate_evidence_equals_a_prior_that_depends_on_force():
    """The rate is static, so weighting it at the forecast is the same as weighting it before the first pass."""
    process, g = Process(1.0, 0.1), grid(1.0, spacing=4.0, rates=9)
    table = SurvivalTable(g, process, 110.0, 9000.0, knots=20)
    exposure = np.arange(1, 9) * 200.0
    steps = transitions(exposure, process, g)
    prior = np.zeros((1, len(g.rate), len(g.wear)))
    prior[0, :, :8] = 1 / (8 * len(g.rate))
    after = {k: student_t(20 + 8 * k - g.wear, 9.0, 5)[None, None] for k in range(7)}
    log = student_t(np.log(g.rate) - np.log(60), 0.3, 6)
    w = np.exp(log - log.max())
    late = list(marginals(prior, steps, after))
    for a, b in zip(late, marginals(prior * w[None, :, None], steps, after)):
        a = a * w[:, None]
        np.testing.assert_allclose(table(a / a.sum(), 0.0, np.linspace(0, 5000, 20)), table(b / b.sum(), 0.0, np.linspace(0, 5000, 20)), atol=1e-10)


def test_fitting_never_reads_the_forecast_tool(monkeypatch):
    """Neither its grades nor its endpoint enter the fitted relation."""
    clear = lambda: [f.cache_clear() for f in (rate.targets, rate.fit_rate)]
    clear()
    base = rate.fit_rate(FORCE, SPLIT.fit, 1.0)
    tables, end = train.grade_tables, train._end

    def guard(f, i):
        def g(*a, **k):
            assert a[i] != SPLIT.predict, "label of the forecast tool requested"
            return f(*a, **k)
        return g
    monkeypatch.setattr(train, "grade_tables", guard(tables, 0))
    monkeypatch.setattr(train, "_end", guard(end, 1))
    clear()
    again = rate.fit_rate(FORCE, SPLIT.fit, 1.0)
    again.readings(SPLIT.predict)
    assert again == base


def test_later_force_changes_no_earlier_reading(monkeypatch):
    fitted, rows = rate.fit_rate(FORCE, SPLIT.fit, 1.0), train.head_rows
    base = fitted.readings(SPLIT.predict)

    def changed(spec, tool, store=None):
        blocks, *rest = rows(spec, tool, store)
        return [np.where((np.arange(len(b)) >= 20)[:, None] & (tool == SPLIT.predict), b + 9, b) for b in blocks], *rest
    monkeypatch.setattr(train, "head_rows", changed)
    after = fitted.readings(SPLIT.predict)
    for a, b in zip(base, after):
        np.testing.assert_array_equal(a[:20], b[:20])
    assert not np.array_equal(base[0][20:], after[0][20:], equal_nan=True)


@pytest.mark.parametrize("robust", (None, "variance", "mixed"))
def test_no_reading_leaves_the_rate_as_it_was(robust):
    fitted = rate.fit_rate(FORCE, SPLIT.fit, 1.0)
    np.testing.assert_array_equal(fitted.loglik(M[:0], S[:0], S[:0], grid(1.0).rate, robust), 0)


def test_calibration_recovers_a_planted_relation_with_the_rate():
    """Force reads the log rate with a tool error: slope and tool error come back."""
    rng = np.random.default_rng(3)
    y = rng.normal(4.5, 0.4, 400)
    s = [np.linspace(0.1, 3, 30) for _ in y]
    c = calibration.fit_life([1 + 0.5 * v + rng.normal(0, 0.1) + rng.normal(0, 0.1, 30) for v in y], s, y)
    np.testing.assert_allclose([c.slope, c.between ** 0.5], [0.5, 0.1], atol=0.03)


def test_usual_leverage_leaves_the_variance_nearly_unchanged():
    """D-096: at the leverage of the calibration tools nothing is counted twice; more leverage widens, less narrows."""
    life = train.fit_life(FORCE, SPLIT.fit)
    usual = rate.usual_leverage(FORCE, SPLIT.fit)
    m = life.calibration.intercept + life.calibration.drift * S  # a tool of average life
    base = life.calibration.loglik(m, S, LIFE)
    width = lambda v: np.ptp(LIFE[v > v.max() - 1])
    at = {k: rate.life_loglik(life, m, S, np.full(2, k * usual), LIFE, "relative") for k in (0.3, 1.0, 4.0)}
    n = len(SPLIT.fit)
    assert abs((1 + (1 + usual) / n) / (1 + (1 + usual) / (n - 1)) - 1) < 0.15
    assert at[0.3].max() > at[1.0].max() > at[4.0].max()
    assert abs(at[1.0].max() - base.max()) < 0.1
    assert width(at[0.3]) <= width(at[1.0]) <= width(at[4.0])
