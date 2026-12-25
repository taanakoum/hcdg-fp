"""The bias of a source is integrated out, not guessed. Before, every particle held one guess for a whole life and the filter collapsed onto
the few guesses that survived the first readings: forecasts changed by half an hour with the random numbers alone. The bias also wanders with
cutting time, because the errors of consecutive real readings are alike and those of distant ones are not."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy import stats

from wp12_research.conditional_innovations import SIZE, ObservationModel, no_baseline
from wp12_research.process import Noise, ProcessSpec, State, WearProcess
from wp12_research.smc import Filter, Settings, Timeline, cells, joined

torch.set_num_threads(2)
D = torch.float64


def law(nu=5.0, level=0.7, speed=0.6):
    torch.manual_seed(0)
    o = ObservationModel(("photo", "force"), (0, 1), rank=0, nu=nu, scale=(20.0, 5.0, 5.0, 5.0))
    with torch.no_grad():
        o.load.zero_()
        o.load[:, 0, 0], o.load[:, 1, 1:] = level, speed
        o.slope[:, 1:] = 0.5
        o.raw_diag.fill_(math.log(math.expm1(0.3 - o.floor)))
    return o.requires_grad_(False)


def life(seed=0, G=40):
    """One tool that wears at 40 um per ks, read twice per pass by sources that are wrong by the same amount every time."""
    rng, s = np.random.default_rng(seed), np.concatenate([[0.0], 0.1 * np.arange(1, G)])
    W, bias = 20 + 40 * s, rng.normal(size=(2, 2))
    z = np.stack([np.stack([W + 14 * bias[k, 0], *(0.5 * 40 * h + 3 * bias[k, 1] * np.ones(G) for h in (0.2, 0.4, 0.8))], -1) for k in range(2)], 1) + rng.normal(size=(G, 2, 4)) * [6, 1.5, 1.5, 1.5]
    ok = np.ones((G, 2, 4), bool)
    ok[0] = False
    f, at = lambda a: torch.as_tensor(np.asarray(a)[None]), np.tile(np.arange(G)[:, None], (1, 2))
    return Timeline(f(s), torch.zeros(1, G, 0, dtype=torch.float64), f(np.tile([0, 1], (G, 1))), f(np.where(ok, z, 0.0)), f(ok), f(at), torch.ones(1, G, 2, dtype=torch.bool)), W


def test_random_numbers_do_not_decide_what_a_biased_source_says():
    p, (tl, W) = WearProcess(ProcessSpec("ou", 1.0, 0.1), mu=math.log(40.0), w0_mean=20.0, w0_sd=3.0).requires_grad_(False), life()
    runs = [Filter(p, law(), settings=Settings(256, 30), baseline=no_baseline).run(tl, Noise(k)) for k in range(6)]
    evidence = np.array([float(r.log_z) for r in runs])
    mean = [float((torch.exp(Filter.combine(r.last.logw, r.last.log_z, r.quadrature, 1)) * joined(r.last.x, 1).W).sum()) for r in runs]
    assert evidence.std(ddof=1) < 1.0 and np.std(mean, ddof=1) < 3.0 and abs(np.mean(mean) - W[-1]) < 10


def readings(o, n=4, K=1, seed=1):
    """(arguments of n readings of one source at a fixed state, residuals before any bias)."""
    rng, p = np.random.default_rng(seed), WearProcess(ProcessSpec("static"), mu=math.log(40.0)).requires_grad_(False)
    x = State(torch.full((1, K), 60.0, dtype=D), torch.zeros(1, K, dtype=D), torch.zeros(1, K, dtype=D), o.know_nothing((1, K), D, "cpu"))
    z = torch.as_tensor([[60.0, 4, 8, 16]] + rng.normal(size=(n, 4)) * [15, 3, 3, 3] + [8, 1, 1, 1])
    ok = torch.ones(n, 4, dtype=torch.bool)
    ok[1, 0] = ok[2, 2] = ok[2, 3] = False
    one = torch.ones(1, 1, dtype=D)
    call = lambda i: (p, torch.tensor([1]), z[i:i + 1], ok[i:i + 1], x.W, x, one, 0 * one, no_baseline, None, torch.zeros(1, 0, dtype=D))
    return p, x, z, ok, call


@pytest.mark.parametrize("wander", [False, True])
def test_with_normal_errors_the_evidence_is_the_joint_normal_density(wander):
    """With wandering biases as well: then two readings share the bias in proportion to exp(-distance / memory)."""
    o, gap = law(nu=math.inf), np.array([0.3, 0.1, 0.0, 0.7]) * wander
    o.load.add_(0.3 * Noise(3, t="load").normal(o.load.shape))  # every part of the bias may touch every coordinate
    o.log_memory.copy_(torch.log(torch.tensor([[9.0, 9.0], [0.4, 1.3]], dtype=D)))
    p, x, z, ok, call = readings(o)
    total, b = 0.0, x.b
    for i in range(4):
        b = o.fade(b, torch.tensor([[gap[i]]], dtype=D))
        a = list(call(i))
        a[5] = State(x.W, x.u, x.v, b)
        ll, b = o.assimilate(*a, Noise(0))
        total += float(ll[0, 0])
    e, low, _ = zip(*(o.residual(*call(i)) for i in range(4)))
    keep = ok.flatten().numpy()
    s, L = np.cumsum(gap), o.load[1].numpy()
    alike = np.exp(-np.abs(s[:, None] - s[None])[..., None] / np.array([0.4, 1.3, 1.3, 1.3]))  # [reading, reading, part of the bias]
    S = np.einsum("ikj,ja,jb->iakb", alike, L, L).reshape(16, 16)
    now = np.einsum("kj,ja->kaj", alike[-1], L).reshape(16, 4)[keep]
    for i in range(4):
        S[4 * i:4 * i + 4, 4 * i:4 * i + 4] += (low[i][0] @ low[i][0].T).numpy()
    S, r = S[np.ix_(keep, keep)], torch.cat([v[0, 0] for v in e]).numpy()[keep]
    assert total == pytest.approx(stats.multivariate_normal(cov=S).logpdf(r), abs=1e-6)
    gain = now.T @ np.linalg.solve(S, r)
    assert np.allclose(o.bias_mean(b)[0, 0, 4:].numpy(), gain, atol=1e-6) and torch.allclose(b[0, 0, :SIZE], x.b[0, 0, :SIZE], atol=1e-14)  # the other source is untouched


def test_with_heavy_tails_it_agrees_with_a_dense_sum_over_the_bias():
    o, K = law(), 40_000
    p, x, z, ok, call = readings(o, K=K)
    lw, b = torch.zeros(1, K, dtype=D), x.b
    for i in range(4):
        a = list(call(i))
        a[5] = State(x.W, x.u, x.v, b)
        ll, b = o.assimilate(*a, Noise(7, t=i))
        lw = lw + ll
    g = torch.linspace(-5, 5, 201, dtype=D)
    B = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(1, -1, 2)
    _, y, *_ = readings(o, K=B.shape[1])
    full = State(y.W, y.u, y.v, torch.cat([torch.zeros(1, B.shape[1], 4, dtype=D), B, torch.zeros_like(B)], -1))
    dense = -(B ** 2).sum(-1) / 2 - math.log(2 * math.pi) + 2 * math.log(0.05)
    for i in range(4):
        a = list(readings(o, K=B.shape[1])[4](i))
        a[5] = full
        dense = dense + o.loglik(*a)
    assert float(torch.logsumexp(lw, 1) - math.log(K)) == pytest.approx(float(torch.logsumexp(dense, 1)), abs=0.02)
    mean = (torch.softmax(lw, 1)[..., None] * o.bias_mean(b)[..., 4:6]).sum(1)[0]
    assert torch.allclose(mean, (torch.softmax(dense, 1)[..., None] * B).sum(1)[0], atol=0.02)
    assert float(lw.std()) < 1.0  # and with little scatter from particle to particle


def test_no_coordinate_is_ever_taken_for_exact():
    o = law()
    o.raw_diag.fill_(-50.0)
    o.factor.zero_()
    low, _ = o.scale_cholesky(torch.tensor([0, 1]), torch.ones(2, 4, dtype=torch.bool), None)
    assert float(torch.diagonal(low, dim1=-2, dim2=-1).min()) == pytest.approx(o.floor, rel=1e-6) and o.floor >= 0.1


def test_a_constant_offset_in_any_direction_is_not_taken_for_wear():
    """The 200 s number of one source is off by the same amount at every pass while the others are not. With a single lasting error for all
    three rates this offset was new evidence at every pass, and forty passes of it moved the wear."""
    p, (tl, W) = WearProcess(ProcessSpec("ou", 1.0, 0.1), mu=math.log(40.0), w0_mean=20.0, w0_sd=3.0).requires_grad_(False), life()
    tl = replace(tl, z=tl.z + tl.valid * torch.as_tensor(W)[None, :, None, None] / 100 * torch.tensor([0.0, 5, 10, 1], dtype=D))
    z = tl.z.clone()
    z[:, 1:, 0, 1] += 5.0  # um; the lasting error of the test law is 3 um

    def wear(o, z):
        r = [Filter(p, o, settings=Settings(256, 15), baseline=no_baseline).run(replace(tl, z=z), Noise(k)) for k in range(3)]
        return np.mean([float((torch.exp(Filter.combine(v.last.logw, v.last.log_z, v.quadrature, 1)) * joined(v.last.x, 1).W).sum()) for v in r])
    one, each = law(), law()
    each.load.zero_()
    each.load[:, range(4), range(4)] = torch.tensor([0.7, 0.6, 0.6, 0.6], dtype=D)
    for o in (one, each):
        o.trend[:, 0] = torch.tensor([1.0, 2.0, 0.2], dtype=D)  # what each rate does with the wear in every tool; as uneven as in the real law
    shift = {n: abs(wear(o, z) - wear(o, tl.z)) for n, o in (("one", one), ("each", each))}
    print(shift)
    assert shift["each"] < 3 and shift["one"] > 2 * shift["each"]


def test_a_reading_that_comes_after_the_forecast_does_not_touch_it():
    """Both readings of a position share a source family here; the photo sits in the first slot and is released after the forecast."""
    p, (tl, _) = WearProcess(ProcessSpec("ou", 1.0, 0.1), mu=math.log(40.0), w0_mean=20.0, w0_sd=3.0).requires_grad_(False), life(G=6)
    o = law()
    o.family.zero_()
    early = tl.early.clone()
    early[:, :, 0] = False
    z = tl.z.clone()
    z[:, 5, 0] += 100
    run = lambda v: Filter(p, o, settings=Settings(64, 9), baseline=no_baseline).run(v, Noise(1))
    a, b = run(replace(tl, early=early)), run(replace(tl, early=early, z=z))
    assert torch.equal(a.early[5][1], b.early[5][1]) and not torch.isclose(a.log_z, b.log_z).any()  # all weights are equal after resampling


def test_cells_and_nodes_are_two_ways_to_the_same_answer():
    p, (tl, _) = WearProcess(ProcessSpec("ou", 1.0, 0.1), mu=math.log(40.0), w0_mean=20.0, w0_sd=3.0).requires_grad_(False), life(G=8)
    run = lambda bank, n: np.mean([float(Filter(p, law(), settings=Settings(512, n, bank), baseline=no_baseline).run(tl, Noise(k)).log_z) for k in range(6)])
    assert run("cells", 15) == pytest.approx(run("nodes", 61), abs=0.3)  # sd of one run 0.2; fifteen nodes are off by 0.8 however many particles
    q, lw = cells(15)
    assert float(torch.exp(lw).sum()) == pytest.approx(1, abs=1e-12) and float(q[0]) == 0


def test_a_bias_fades_step_by_step_as_in_one_step_and_ends_at_its_prior():
    o = law()
    o.log_memory.copy_(torch.log(torch.tensor([[0.5, 2.0], [1.0, 3.0]], dtype=D)))
    half = 0.1 * Noise(0, t="half").normal((4, 4))
    b = torch.cat([torch.tensor([1.5, -2.0, 0.3, 0.1], dtype=D), (0.3 * torch.eye(4, dtype=D) + half @ half.T).flatten(), o.know_nothing((1, 1), D, "cpu")[0, 0, SIZE:]])[None, None]
    step = lambda b, d: o.fade(b, torch.tensor([[d]], dtype=D))
    assert torch.allclose(step(step(b, 0.2), 0.5), step(b, 0.7), atol=1e-12) and torch.equal(step(b, 0.0), b)
    assert torch.allclose(step(b, 500.0), o.know_nothing((1, 1), D, "cpu"), atol=1e-12)


def test_the_density_that_the_law_is_fitted_with_is_the_joint_one():
    """All readings of one tool, two families, wandering biases: a dense normal density over every coordinate says the same."""
    from p14_common.synthetic import REGISTRY
    from wp12_research import fixture
    from wp12_research import train as tr
    c, scope, store, labels, _ = fixture.setting("positive", 1, tools=4)
    d, rng = tr.TrainingData(scope, "synthetic", c.records, c.links, REGISTRY, store, labels), np.random.default_rng(0)
    prox = [tr.Proxies(np.where(rng.random((len(e.ids), 4)) < 0.1, np.nan, rng.normal(size=(len(e.ids), 4)) * 5 + [40, 1, 2, 3]), None, np.zeros((len(e.ids), 0))) for e in d.events]
    torch.manual_seed(0)
    o = ObservationModel(d.sources.names, d.sources.families, rank=0, nu=math.inf).requires_grad_(False)
    o.log_memory.copy_(torch.log(0.2 + torch.rand(o.families, 2, dtype=D)))
    o.load.add_(0.2)
    G, T = max(len(e.s) for e in d.events), len(d.events)
    W = torch.cumsum(torch.rand(T, 1, G, dtype=D) * 8, -1)
    p = WearProcess(ProcessSpec("static"), mu=3.5).requires_grad_(False)
    f = tr.LawFit(d, prox, p, o, None, no_baseline, (W, torch.zeros_like(W), torch.zeros(T, 1, dtype=D)))
    got = f.density(Noise(0))
    e, low, _ = o.residual(p, f.src, f.z, f.valid, f.W0, State(f.W, f.u, f.v), f.s, f.duration, no_baseline, None, torch.zeros(len(f.t), 0, dtype=D))
    memory, family, s = o.memory.numpy(), o.family[f.src].numpy(), f.s[:, 0].numpy()
    for t in range(T):
        i = np.flatnonzero(f.t.numpy() == t)
        n, S, L = len(i), np.zeros((4 * len(i), 4 * len(i))), o.load[f.src[i]].numpy()
        for a in range(n):
            S[4 * a:4 * a + 4, 4 * a:4 * a + 4] += (low[i[a]] @ low[i[a]].T).numpy()
            for b in range(n):
                if family[i[a]] == family[i[b]]:
                    S[4 * a:4 * a + 4, 4 * b:4 * b + 4] += L[a].T @ np.diag(np.exp(-abs(s[i[a]] - s[i[b]]) / memory[family[i[a]]])) @ L[b]
        keep = f.valid[i].numpy().ravel()
        assert float(got[t]) == pytest.approx(stats.multivariate_normal(cov=S[np.ix_(keep, keep)]).logpdf(e[i, 0].numpy().ravel()[keep]), rel=1e-6)


def test_biases_shared_by_candidates_equal_biases_carried_by_each():
    """What the filter saves in memory must not change a number."""
    from wp12_research.conditional_innovations import SIZE
    from wp12_research.smc import Shared
    rng = torch.Generator().manual_seed(0)
    base, parent = torch.randn(3, 5, 4 * SIZE, dtype=D, generator=rng), torch.arange(5).repeat_interleave(8)
    whole, s = base[:, parent].clone(), Shared(base, parent)
    for family in (2, 0, 2):
        assert torch.equal(s.of(family), whole[..., SIZE * family:SIZE * (family + 1)])
        new = torch.randn(3, 40, SIZE, dtype=D, generator=rng)
        s.own[family], whole[..., SIZE * family:SIZE * (family + 1)] = new, new
    idx = torch.randint(0, 40, (3, 5), generator=rng)
    assert torch.equal(s.chosen(idx), torch.gather(whole, 1, idx[..., None].expand(-1, -1, 4 * SIZE)))


def test_the_written_out_cholesky_equals_the_library():
    from wp12_research.conditional_innovations import small_cholesky, small_solve
    a = torch.randn(4, 7, 200, dtype=D, generator=torch.Generator().manual_seed(1))
    A = torch.einsum("ikn,jkn->ijn", a, a) + torch.eye(4, dtype=D)[..., None]
    low, b = small_cholesky(A), torch.randn(4, 200, dtype=D, generator=torch.Generator().manual_seed(2))
    full = torch.linalg.cholesky(A.permute(2, 0, 1))
    assert all(torch.allclose(low[i][j], full[:, i, j], atol=1e-12, rtol=0) for i in range(4) for j in range(i + 1))
    assert torch.allclose(small_solve(low, b).T, torch.linalg.solve_triangular(full, b.T[..., None], upper=False)[..., 0], atol=1e-12, rtol=0)
