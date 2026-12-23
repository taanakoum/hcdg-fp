"""Evidence on total life (candidate G2, D-051)."""

import numpy as np
from scipy.stats import norm

from wp10_hcdg import calibration, train
from wp10_hcdg.heads import Spec
from wp10_hcdg.survival import reweight

FORCE = Spec("force", (("force_abs", 0),))
SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")


def simulated(rng, tools=400, passes=30, slope=0.6, tool_sd=0.4, noise=0.3):
    life = rng.normal(4, 0.8, tools)
    s = [np.linspace(0.1, 3, passes) for _ in life]
    m = [1 + slope * t - 0.7 * x + rng.normal(0, tool_sd) + rng.normal(0, noise, passes) for t, x in zip(life, s)]
    return m, s, life


def test_life_calibration_recovers_a_known_sensor():
    c = calibration.fit_life(*simulated(np.random.default_rng(0)))
    np.testing.assert_allclose([c.slope, c.drift, c.between ** 0.5, c.noise ** 0.5], [0.6, -0.7, 0.4, 0.3], atol=0.04)
    assert c.repeat < 0.05


def test_reweighting_matches_a_conjugate_update():
    edges = np.arange(0, 12, 0.01)
    s = norm.sf(edges, 5, 0.8)
    mid = (edges[:-1] + edges[1:]) / 2
    out = reweight(s, norm.logpdf(6.0, mid, 0.6), norm.logpdf(6.0, 0, 0.6))
    v = 1 / (1 / 0.64 + 1 / 0.36)
    np.testing.assert_allclose(out, norm.sf(edges, v * (5 / 0.64 + 6 / 0.36), v ** 0.5), atol=2e-3)
    np.testing.assert_allclose(reweight(s, np.zeros(len(mid)), 0.0), s, atol=1e-12)


def test_a_reweighted_forecast_is_calibrated_on_simulated_tools():
    """Truth falls in the 80% interval about 80% of the time when calibrated on eight tools only."""
    rng, inside = np.random.default_rng(1), []
    edges = np.arange(0, 12, 0.02)
    mid = (edges[:-1] + edges[1:]) / 2
    for _ in range(400):
        m, s, life = simulated(rng, tools=9)
        c = calibration.fit_life(m[:8], s[:8], life[:8])
        if not c.usable:
            continue
        out = reweight(norm.sf(edges, 4, 0.8), c.loglik(m[8], s[8], mid), -np.inf)
        u = np.interp(life[8], edges, 1 - out)
        inside.append(0.1 < u < 0.9)
    assert 0.74 < np.mean(inside) < 0.88


def test_later_force_changes_no_earlier_forecast(monkeypatch):
    n = len(train.pass_ends(SPLIT.predict)[0])
    flat = np.tile(np.linspace(1, 0, len(train.BIN_EDGES)), (n, 1))
    f = dict(events=train.pass_ends(SPLIT.predict)[0], survival=flat, overflow=[0] * n, wear=[0] * n, wear_sd=[0] * n, rate=[0] * n)
    base = train.add_life(f, SPLIT.fit, SPLIT.predict, FORCE)
    rows = train.head_rows

    def changed(spec, tool, store=None):
        blocks, *rest = rows(spec, tool, store)
        return [np.where((np.arange(len(b)) >= 20)[:, None] & (tool == SPLIT.predict), b + 9, b) for b in blocks], *rest
    monkeypatch.setattr(train, "head_rows", changed)
    train._life_ridge.cache_clear()
    after = train.add_life(f, SPLIT.fit, SPLIT.predict, FORCE)
    train._life_ridge.cache_clear()
    np.testing.assert_array_equal(base["survival"][:20], after["survival"][:20])
    assert not np.array_equal(base["survival"][20:], after["survival"][20:])


def test_readings_outside_the_training_range_are_masked():
    """The guard never sees the forecast tool's labels, keeps clean readings and drops noisy ones."""
    life = train.fit_life(FORCE, SPLIT.fit)
    m, _, new = life.readings(SPLIT.predict)
    _, _, unguarded = life.readings(SPLIT.predict, guard=False)
    assert new.sum() >= 0.8 * unguarded.sum()
    _, _, noisy = life.readings(SPLIT.predict, train.source.ROOT / "data/corrupted")
    np.testing.assert_array_equal(noisy[:10], new[:10])
    assert noisy[10:].sum() < 0.1 * unguarded[10:].sum()
