"""Wear that raises its own rate (candidate G3, D-062)."""

import numpy as np

from scripts.run_structure import Engine, feedback_grid
from wp10_hcdg import dynamics, train
from wp10_hcdg.dynamics import Process
from wp10_hcdg.eval import BIN_EDGES


def test_the_scale_and_its_inverse_agree():
    g = feedback_grid(1.0, 2.0)
    np.testing.assert_allclose(g.scale(g.wear), g.scaled, atol=1e-9)
    assert 390 < g.wear[-1] < 410


def test_first_passage_matches_a_simulated_feedback_process():
    """Small steps of dW = r (1 + g W/100) dGamma, against the survival table."""
    process, gain = Process(1.0, 0.05, 6.0), 1.0
    engine = Engine(process, gain)
    grid = engine.grid
    r = int(abs(grid.rate - 20).argmin())
    p = np.zeros((len(grid.rate), len(grid.wear)))
    start = int(abs(grid.wear - 40).argmin())
    p[r, start] = 1
    s = engine.table(p, 1000.0, BIN_EDGES)
    rng, n, step = np.random.default_rng(0), 20000, 0.01
    w, crossed = np.full(n, grid.wear[start]), np.full(n, np.inf)
    for k in range(600):
        w = w + grid.rate[r] * (1 + gain * w / 100) * rng.gamma(step / process.kappa, process.kappa, n)
        crossed = np.where((w >= 110) & ~np.isfinite(crossed), (k + 1) * step * 1000, crossed)
    for h in (1200, 1800, 2400):
        assert abs((crossed > h).mean() - np.interp(h, BIN_EDGES, s)) < 0.02


def test_without_feedback_it_is_the_main_process():
    small = Engine(Process(1.0, 0.4, 6.0), 1e-6)
    plain = train.Forecaster(Process(1.0, 0.4, 6.0))
    n = len(small.grid.wear)
    np.testing.assert_allclose(small.grid.wear, plain.grid.wear[:n], rtol=1e-3)
    p = np.zeros((49, n))
    p[20, 60] = 1
    np.testing.assert_allclose(small.table(p, 500.0, BIN_EDGES), plain.table(p, 500.0, BIN_EDGES), atol=1e-4)
