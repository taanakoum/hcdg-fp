"""Rollouts, first passages and what is read off them (V4, II.1, II.4 and II.6)."""

import math

import numpy as np
import pytest
import torch
from v4_kit import D, dyn, model, released, run

from wp12_research.process import Noise
from wp12_research.survival import EDGES, summary, survival_from_hits
from wp12_research.v4.paths import draws, rollout, survival_at


def begin(law, N=2, M=64, level=60.0, **design):
    d = dyn(law, 1, **design)
    ctx = d.context(torch.zeros(N, 0, dtype=D))
    n = Noise(4)
    x = d.prior.unpack(n.normal((N, M, d.prior.size)), torch.zeros(N, M, dtype=torch.long), D)
    from dataclasses import replace
    return d, replace(x, W=torch.full((N, M, 1), level, dtype=D)), ctx, torch.full((N, 1), 1.0, dtype=D)


def test_a_passage_at_an_exact_time_is_a_step_and_not_a_ramp():
    """A4.3 knows the time of a passage; its bracket has no width. A quarter of the paths passes at 100 s, one at 900 s, one at once, one never."""
    t = torch.tensor([[0.1, 0.9, 0.0, math.inf]], dtype=D)
    S = survival_from_hits(t, t)[0].numpy()
    assert S[0] == 0.75 and S[EDGES == 60][0] == 0.75 and S[EDGES == 120][0] == 0.5 and S[EDGES == 840][0] == 0.5 and S[EDGES == 960][0] == 0.25 and S[-1] == 0.25
    wide = survival_from_hits(torch.tensor([[0.06]], dtype=D), torch.tensor([[0.18]], dtype=D))[0].numpy()
    assert wide[1] == 1 and abs(wide[2] - 0.5) < 1e-12 and wide[3] == 0  # inside a real bracket the time is spread evenly


@pytest.mark.parametrize("law", ["gamma", "flow", "jumps"])
def test_wear_and_first_passage_tell_the_same_story(law):
    """The wear never falls, so the share of paths below the limit at a time is the survival at that time."""
    d, x, ctx, s = begin(law)
    with torch.no_grad():
        u = rollout(d, x, ctx, s, [0.0, 0.2, 0.4, 0.8, 1.2], Noise(5), (90.0, 110.0))
        assert torch.equal(u.wear[..., 0], x.W[..., 0]) and bool((u.wear.diff(dim=-1) >= 0).all())
        share = survival_at(u.wear, (90.0, 110.0))
        for i in range(2):
            low = (u.low[i][..., None] > torch.tensor([0.0, 0.2, 0.4, 0.8, 1.2], dtype=D)).double().mean(1)
            high = (u.high[i][..., None] > torch.tensor([0.0, 0.2, 0.4, 0.8, 1.2], dtype=D)).double().mean(1)
            assert bool((low <= share[:, i] + 1e-12).all()) and bool((high >= share[:, i] - 1e-12).all())
            if law != "gamma":
                assert torch.allclose(low, share[:, i])


def test_regime_dwell_includes_censored_exposure_and_counts_grid_exits():
    d, x, ctx, s = begin("gamma", N=1, M=64)
    dwell = torch.zeros(4, 2, dtype=D)
    with torch.no_grad():
        u = rollout(d, x, ctx, s, [0.05], Noise(3), dwell=dwell)
    assert dwell[:, 0].sum() == pytest.approx(64 * 0.05)
    assert dwell[0, 1] == (u.end.k != x.k).sum()
    assert not dwell[1:].any()


def test_a_walk_that_ends_with_the_last_passage_finds_the_same_passages():
    d, x, ctx, s = begin("jumps", level=100.0)
    with torch.no_grad():
        a = rollout(d, x, ctx, s, [3.0], Noise(6), (105.0, 110.0))
        b = rollout(d, x, ctx, s, [3.0], Noise(6), (105.0, 110.0), until_passed=True)
    assert torch.equal(a.high, b.high) and torch.isfinite(b.high).all() and bool((b.wear <= a.wear).all()) and float(b.wear.max()) < float(a.wear.max())


@pytest.mark.parametrize("law", ["gamma", "flow", "jumps"])
def test_steps_computed_again_give_the_same_gradients(law):
    d, x, ctx, s = begin(law, M=8)

    def loss(recompute):
        u = rollout(d, x, d.context(torch.zeros(2, 0, dtype=D)), s, [0.1, 0.25], Noise(7), (110.0,), recompute=recompute)
        v = u.wear.sum() + u.discrete.sum()
        return v, torch.autograd.grad(v, [p for p in d.parameters() if p.requires_grad], allow_unused=True)
    (a, g), (b, h) = loss(False), loss(True)
    assert torch.equal(a, b) and all((p is None) == (q is None) and (p is None or torch.allclose(p, q, rtol=1e-12, atol=1e-14)) for p, q in zip(g, h))
    assert sum(p is not None and bool((p != 0).any()) for p in g) > 10


def test_equal_draws_keep_the_weights():
    d, e, q = model()
    tl = released(N=1, G=3, share=1.0)
    with torch.no_grad():
        r = run((d, e, q), tl, 512, threshold=0.0)
    x, lw = r.last.x, r.last.logw
    y, i = draws(x, lw, 20_000, Noise(8))
    assert abs(float(y.W.mean() - (torch.exp(lw)[..., None] * x.W).sum())) < 0.01 and torch.equal(y.W[0, :, 0], x.W[0, i[0], 0])


def test_the_median_of_a_steady_wear_is_where_it_should_be():
    """No jumps, one regime and a rate that hardly moves: 50 um at 75 um per ks take 667 s."""
    d, x, ctx, s = begin("jumps", jumps=False, N=1, M=400)
    with torch.no_grad():
        for p in (*d.drift.parameters(), *d.spread.parameters()):
            p.zero_()
        r = float(d.heads(x, ctx).rate.mean())
        u = rollout(d, x, ctx, s, [5.0], Noise(9), (110.0,), until_passed=True)
    m = summary(survival_from_hits(u.low, u.high)[0, 0].numpy())["median"]
    assert abs(m - 1000 * 50 / r) < 0.15 * 1000 * 50 / r and np.isfinite(m)


def test_an_open_cell_is_never_drawn_again():
    """A4.2: resampling, a second walk from the end of the first, a part of the particles and a late reading all keep the increment of the cell a path is in."""
    from dataclasses import replace

    from wp12_research.v4 import filter as particles
    d, x, ctx, s = begin("flow", M=16)
    with torch.no_grad():
        a = rollout(d, x, ctx, s, [0.02], Noise(1))
        goal, i = a.end.cell.right, torch.randint(0, 16, (2, 16), generator=torch.Generator().manual_seed(0))
        go = lambda y: rollout(d, y, ctx, s + 0.02, [0.03, 0.1], Noise(2)).wear[..., 0]
        assert torch.allclose(go(a.end), goal) and torch.allclose(go(a.end.take(i)), goal.gather(1, i)) and torch.allclose(go(a.end.map(lambda t: t[:, 4:8])), goal[:, 4:8])
        parts, tl = model("flow"), released(N=1, G=6, seed=2)
        f, there = particles.Filter(*parts, particles.Settings(particles=32)), tl.there.clone()
        there[:, 3] = False
        run = particles.Session(f, Noise(3))
        run.advance(replace(tl, there=there, keys=tuple("012345678"[:7])))
        old = run.states[2].x.cell
        late = run.advance(replace(tl, keys=tuple("012abcd")))
        full = f.run(tl, Noise(3))
        assert late.recomputed == 4 and torch.equal(run.states[2].x.cell.right, old.right)
        assert 0 < float(tl.s[0, 2]) / d.design.mesh % 1 < 1 and torch.equal(run.states[2].x.cell.index, torch.floor(tl.s[:, 2] / d.design.mesh).long())
        assert torch.equal(late.last.x.W, full.last.x.W) and torch.equal(late.last.logw, full.last.logw)
