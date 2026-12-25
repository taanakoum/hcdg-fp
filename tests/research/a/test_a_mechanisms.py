"""Ratio identity, tail mass, no source counted twice, and what a mixture may and may not do."""

import math

import numpy as np
import pytest
import torch

from wp12_research import mechanisms as M
from wp12_research.evaluate import GRID
from wp12_research.process import Noise, ProcessSpec, State, WearProcess


def cohort(n=400, passes=6, seed=0, signal=0.25):
    """log T normal; a history h and a force reading x that both say something about it."""
    rng = np.random.default_rng(seed)
    y = rng.normal(math.log(3.0), 0.35, n)
    rows = []
    for t in range(n):
        for s in np.linspace(0.05, 0.9, passes) * math.exp(y[t]):
            rows.append((t, s, y[t], y[t] + rng.normal(0, 0.4), y[t] + rng.normal(0, signal)))
    t, s, y, h, x = map(np.array, zip(*rows))
    return t.astype(int), s, y, h, x


def exact(m, sd, s, bins=M.BINS):
    """P(bin | T > s) for log T ~ N(m, sd), by brute force."""
    from scipy.stats import norm
    with np.errstate(divide="ignore"):
        z = (np.log(s + bins) - m) / sd
    f = norm.sf(z) / norm.sf((np.log(s) - m) / sd)
    return f[:-1] - f[1:]


def test_the_cut_off_law_recovers_a_known_one_and_keeps_all_mass():
    t, s, y, h, x = cohort()
    law = M.fit_law(np.stack([h, x], 1), y, s, t, 1e-3)
    prec = 1 / 0.35 ** 2 + 1 / 0.4 ** 2 + 1 / 0.25 ** 2
    assert law.tau == pytest.approx(prec ** -0.5, rel=0.12)
    assert law.beta[1:] / law.sd == pytest.approx(np.array([1 / 0.4 ** 2, 1 / 0.25 ** 2]) / prec, abs=0.08)
    p = law.bins(np.stack([h, x], 1)[:50], s[:50])
    assert p.shape == (50, 10) and np.allclose(p.sum(1), 1) and (p >= 0).all()  # the tail is a bin like the others
    late = law.survival([[0.0, 0.0]], [50.0], [0.0, 1.0])[0]  # far beyond every training life
    assert late[0] == pytest.approx(1) and 0 < late[1] < 1


def test_the_ratio_times_the_history_law_is_the_law_with_force():
    """R_b = P(b | x, H) / P(b | H) = p(x | b, H) / p(x | H): checked against densities known in closed form."""
    s, h, x = 1.0, 0.9, 1.3
    m0, v0 = math.log(3.0), 0.35 ** 2
    v1 = 1 / (1 / v0 + 1 / 0.16)
    m1 = v1 * (m0 / v0 + h / 0.16)
    v2 = 1 / (1 / v1 + 1 / 0.0625)
    m2 = v2 * (m1 / v1 + x / 0.0625)
    den, num = exact(m1, v1 ** 0.5, s), exact(m2, v2 ** 0.5, s)
    R = M.ratio(num[None], den[None], 1.0)[0]
    # the other side of the identity, by integration over log T inside each bin
    from scipy.stats import norm
    grid = np.linspace(math.log(s), 4.5, 400001)
    w = norm.pdf(grid, m1, v1 ** 0.5)
    k = np.searchsorted(M.BINS, np.exp(grid) - s, side="right") - 1
    top = np.bincount(np.clip(k, 0, 9), w * norm.pdf(x, grid, 0.25), minlength=10) / np.bincount(np.clip(k, 0, 9), w, minlength=10)
    known = (den > 1e-3) & (num > 1e-5)
    assert known.sum() >= 6
    assert R[known] == pytest.approx((top / ((w * norm.pdf(x, grid, 0.25)).sum() / w.sum()))[known], rel=1e-3)
    assert den[known] @ R[known] == pytest.approx(num[known].sum())
    assert M.ratio(num[None], den[None], 0.0)[0] == pytest.approx(np.ones(10))  # full shrinkage: force says nothing
    assert M.ratio(np.array([[0.5, 0.5]]), np.array([[0.0, 1.0]]), 1.0)[0, 0] == 1.0  # never divided by an unsupported bin


def process():
    return WearProcess(ProcessSpec("static", 1.0, 0.2), math.log(27.0), 0.4, 25.0, 3.0).requires_grad_(False)


def state(n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = lambda: torch.randn(1, n, dtype=torch.float64, generator=g)
    return State(60 + 5 * z(), 0.4 * z(), torch.zeros(1, n, dtype=torch.float64))


def test_wear_and_first_passage_lie_on_one_path():
    y, s = state(), torch.full((1, 1), 1.0, dtype=torch.float64)
    path, low, high = M.joint_paths(process(), y, s, 15.0, Noise(1), (90.0, 110.0, 130.0), None)
    assert (low <= high).all() and (low[0] <= low[1]).all() and (low[1] <= low[2]).all()
    for k, at in ((10, 0.875), (-1, 3.2)):  # the last point of the main score and the last of all
        assert GRID[1:][k] == 1000 * at and torch.equal(path[:, k] >= 110, high[1, 0] <= at + 1e-9)
    assert (torch.where(low[1] < 3.2, high[1] - low[1], torch.zeros_like(low[1])) <= 0.0501).all()  # brackets no wider than a bin of the survival grid
    assert (torch.diff(torch.cat([y.W[0][:, None], path], 1), dim=1) >= 0).all()
    from wp12_research.survival import crossings
    lo2, hi2 = crossings(process(), y, s, 15.0, Noise(2), (110.0,), None)
    q = lambda a, b: np.quantile(0.5 * (a + b).numpy(), [0.1, 0.5, 0.9])
    assert q(low[1, 0], high[1, 0]) == pytest.approx(q(lo2[0, 0], hi2[0, 0]), rel=0.05)


def test_laws_are_chosen_on_tools_left_out_and_noise_is_shrunk_away():
    t, s, y, h, x = cohort(n=10, passes=8, seed=3)
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 10)[t]  # a persistent reading that says nothing
    law, out = M.select_law(np.stack([h, noise], 1), y, s, t)
    assert out.shape == (len(y), 10) and np.allclose(out.sum(1), 1)
    good, _ = M.select_law(np.stack([h, x], 1), y, s, t)
    assert abs(law.beta[2]) < abs(good.beta[2])


def test_the_gate_falls_back_to_fixed_weights_when_nothing_tells_the_components_apart():
    rng = np.random.default_rng(0)
    tool, x = np.repeat(np.arange(10), 30), rng.normal(size=(300, 3))
    p = np.stack([np.full(300, 0.2), np.full(300, 0.1)], 1) * rng.uniform(0.8, 1.2, (300, 2))
    g = M.fit_gate(x, p, tool)
    w = g(x)
    assert np.allclose(w.sum(1), 1) and w[:, 0].mean() > 0.6 and w[:, 0].std() < 0.1
    p = np.where(x[:, :1] > 0, [[0.4, 0.05]], [[0.05, 0.4]])  # now one input tells which mechanism to trust
    g = M.fit_gate(x, p, tool)
    assert g(x)[x[:, 0] > 0.5, 0].min() > 0.7 > 0.3 > g(x)[x[:, 0] < -0.5, 0].max()
    assert g.report["by_penalty"][g.report["penalty"]] < min(g.report["equal"], *g.report["single"])


def test_a_mixture_averages_whole_forecasts():
    a = dict(survival=np.linspace(1, 0, 5), survival_90=np.zeros(5), survival_130=np.ones(5), change=np.zeros((100, 3)), noise=np.zeros((100, 3)), grid=np.arange(4), survival_edges=np.arange(5))
    b = {**a, "survival": np.ones(5), "change": np.ones((100, 3))}
    m = M.mix([a, b], [1, 3], np.random.default_rng(0), 100)
    assert m["survival"] == pytest.approx(0.25 * a["survival"] + 0.75) and m["change"].mean() == pytest.approx(0.75) and len(m["change"]) == 100


def test_force_may_not_sit_in_the_path_and_in_the_ratio():
    class P:
        absent, scope, digest, config_digest, seed = (), None, "", "", 1

    class L:
        source = 0
    with pytest.raises(ValueError, match="twice"):
        M.Reweighted(P(), {}, L(), "ratio")
