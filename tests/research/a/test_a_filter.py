import math

import numpy as np
import pytest
import torch
from scipy import stats

from wp10_hcdg import dynamics
from wp12_research.conditional_innovations import ObservationModel, log_t, no_baseline, submatrix_cholesky
from wp12_research.process import Noise, NumericsError, ProcessSpec, WearProcess
from wp12_research.smc import Filter, Proposal, Settings, Timeline, diagnostics, joined, quadrature, systematic

D = torch.float64


def timeline(s, grades=None, readings=(), width=0, T=1):
    """readings: (position, slot, source, begin, [4 values or nan], early)"""
    G = len(s)
    R = max([r[1] for r in readings], default=0) + 1
    z = torch.full((T, G, R, 4), float("nan"), dtype=D)
    src, begin, early = (torch.zeros(T, G, R, dtype=torch.long) for _ in range(3))
    begin += torch.arange(G)[None, :, None]
    for g, r, source, start, values, is_early in readings:
        z[:, g, r], src[:, g, r], begin[:, g, r], early[:, g, r] = torch.tensor(values, dtype=D), source, start, int(is_early)
    y = torch.full((T, G), float("nan"), dtype=D)
    for g, v in (grades or {}).items():
        y[:, g] = v
    h = (Noise(1, what="h").normal((T, G, R, width)), Noise(2, what="h").normal((T, G, R, width))) if width else (None, None)
    return Timeline(torch.tensor(s, dtype=D).expand(T, G), torch.zeros(T, G, 0, dtype=D), src, torch.nan_to_num(z), torch.isfinite(z), begin, early.bool(), *h,
                    torch.nan_to_num(y), torch.isfinite(y))


def static(**kw):
    more = dict(mu=math.log(35), sigma_u=0.3, w0_mean=12.0, w0_sd=4.0) | kw
    return WearProcess(ProcessSpec("static", kappa=0.1), **more).requires_grad_(False)


def ou(**kw):
    more = dict(mu=math.log(35), sigma_u=0.3, w0_mean=12.0, w0_sd=4.0, sigma_v=0.4) | kw
    return WearProcess(ProcessSpec("ou", kappa=0.1), **more).requires_grad_(False)


def observation(rank=0, nu=5.0, history=8):
    torch.manual_seed(5)
    o = ObservationModel(("force", "photo"), (0, 1), history=history, rank=rank, nu=nu).requires_grad_(False)
    o.w3.normal_(0, 0.05)
    if rank:
        o.up.normal_(0, 0.3)
        o.spread.normal_(0, 0.1)
    return o


def exact(process, s, grades, sigma, nodes):
    """Evidence and posterior mean of the last wear on the fine grid of the earlier steps, for the same static law."""
    q, lw = quadrature(nodes)
    rates = torch.exp(process.mu + process.sigma_u * q).numpy()
    g = dynamics.Grid(0.25, 300.0, tuple(rates))
    m, sd = float(process.w0_mean), float(process.w0_sd)
    edges = np.concatenate([[0.0], g.wear + 0.125])
    p0 = np.diff(stats.truncnorm(-m / sd, np.inf, loc=m, scale=sd).cdf(edges))
    f = np.tile(p0, (len(rates), 1)) * np.exp(lw.numpy())[:, None]
    ends = [1000 * v for v in s[1:]]
    for k, step in enumerate(dynamics.transitions(ends, dynamics.Process(1.0, process.spec.kappa), g)):
        f = step.forward(f)
        if k + 1 in grades:
            f = f * np.exp(dynamics.student_t(grades[k + 1] - g.wear, sigma, 5.0))
    return math.log(f.sum()), float((f.sum(0) / f.sum()) @ g.wear)


S, Y = [0.0, 0.2, 0.5, 0.9, 1.4], {1: 21.0, 2: 30.0, 4: 80.0}


@pytest.fixture(scope="module")
def reference():
    p = static()
    return p, exact(p, S, Y, 6.0, 15)


def mean_wear(result, g):
    x, lw = result.early[g]
    return float((torch.exp(lw) * joined(x, result.timeline.tools).W).sum(-1)[0])


def test_evidence_and_posterior_equal_the_exact_grid(reference):
    p, (log_z, mean) = reference
    runs = [Filter(p, settings=Settings(particles=2048, nodes=15, grades=True), grade_sigma=6.0).run(timeline(S, Y), Noise(k, t="exact")) for k in range(6)]
    z = np.array([float(r.log_z[0]) for r in runs])
    assert abs(np.log(np.exp(z - z.max()).mean()) + z.max() - log_z) < 0.03
    m = np.mean([float((torch.exp(r.last.logw + r.last.log_z[:, None] + r.quadrature[1][:, None] - r.log_z) * r.last.x.W).sum()) for r in runs])
    assert abs(m - mean) < 0.3


def test_the_number_of_nodes_does_not_matter_once_it_is_large_enough(reference):
    p, _ = reference
    z = [exact(p, S, Y, 6.0, n)[0] for n in (9, 15, 25)]
    assert abs(z[1] - z[2]) < 0.01 and abs(z[0] - z[2]) < 0.05


def test_joint_density_equals_the_textbook_one_and_leaves_out_what_is_missing():
    A = np.array([[2.0, 0.3, 0.1, 0], [0.3, 1.5, 0.2, 0.1], [0.1, 0.2, 1.0, 0.3], [0, 0.1, 0.3, 0.8]])
    e = np.array([0.5, -1.0, 0.3, 2.0])
    for keep in ([0, 1, 2, 3], [0, 2], [3]):
        v = torch.zeros(4, dtype=torch.bool)
        v[keep] = True
        low, jitter = submatrix_cholesky(torch.tensor(A)[None], v[None])
        assert jitter == 1e-8
        r = torch.where(v, torch.tensor(e), torch.zeros(4, dtype=D))[None, None]
        for nu, law in ((5.0, stats.multivariate_t(shape=A[np.ix_(keep, keep)], df=5)), (math.inf, stats.multivariate_normal(cov=A[np.ix_(keep, keep)]))):
            assert abs(float(log_t(r, low, v[None].sum(-1), nu)) - law.logpdf(e[keep])) < 1e-6
    with pytest.raises(NumericsError):
        submatrix_cholesky(-torch.eye(4, dtype=D)[None], torch.ones(1, 4, dtype=torch.bool))


def test_no_visible_coordinate_gives_exactly_no_evidence():
    p, o = ou(), observation(rank=4)
    empty = [(2, 0, 0, 1, [float("nan")] * 4, True)]
    a = Filter(p, o, settings=Settings(64, 5), baseline=no_baseline).run(timeline(S, readings=empty, width=8), Noise(1))
    assert float(a.log_z[0]) == 0 and float(a.last.logw.std()) < 1e-12


READ = [(1, 0, 0, 0, [20, 1, 2, 3], True), (1, 1, 1, 1, [22, float("nan"), 1, 2], False), (3, 0, 0, 2, [50, 2, 4, 9], True), (4, 1, 1, 4, [85, 3, float("nan"), 9], False)]


def test_a_proposal_changes_the_effort_and_not_the_answer():
    p, o, tl = ou(), observation(rank=4), timeline(S, readings=READ, width=8)
    torch.manual_seed(0)
    q = Proposal(8).requires_grad_(False)
    plain = [Filter(p, o, settings=Settings(1500, 5), baseline=no_baseline).run(tl, Noise(k, t="p")) for k in range(6)]
    q.net[-1].weight.normal_(0, 0.02)
    q.net[-1].bias.copy_(torch.tensor([0.25, -0.3]))
    tilted = [Filter(p, o, q, Settings(1500, 5), baseline=no_baseline).run(tl, Noise(k, t="q")) for k in range(6)]
    a, b = (np.array([float(r.log_z[0]) for r in runs]) for runs in (plain, tilted))
    assert abs(a.mean() - b.mean()) < 3 * math.sqrt(a.var() / 6 + b.var() / 6) + 0.02
    assert abs(np.mean([mean_wear(r, 4) for r in plain]) - np.mean([mean_wear(r, 4) for r in tilted])) < 0.6


def test_the_mixture_density_integrates_to_one():
    q = Proposal(2)
    e = torch.linspace(-30, 30, 60_001, dtype=D)[None]
    p = torch.exp(q.log_prob(e, torch.tensor([[2.0]], dtype=D), torch.tensor([[0.3]], dtype=D)))
    assert abs(float(torch.trapezoid(p[0], e[0])) - 1) < 1e-8
    x = ou().initial(torch.full((1, 3), 0.5, dtype=D), torch.zeros(1, 1, dtype=D))
    shift, scale = q(torch.zeros(1, 2, dtype=D), x, torch.tensor(0.05), torch.tensor(0.1))
    assert float(shift.detach().abs().max()) == 0 and torch.allclose(scale, torch.ones_like(scale))


def test_going_on_from_a_checkpoint_equals_a_run_from_the_start():
    p, o, tl = ou(), observation(rank=4), timeline(S, readings=READ, width=8)
    f = Filter(p, o, settings=Settings(128, 5, keep="all", rejuvenate=True, threshold=0.9), baseline=no_baseline)
    whole = f.run(tl, Noise(3, tool="T"))
    again = f.run(tl, Noise(3, tool="T"), start=whole.checkpoints[2])
    assert again.recomputed == 2 and torch.equal(whole.last.x.W, again.last.x.W) and torch.equal(whole.last.logw, again.last.logw)
    assert torch.equal(whole.log_z, again.log_z) and torch.equal(whole.last.x.b, again.last.x.b)


def test_moving_the_bias_keeps_its_posterior():
    p, o = ou(), observation()
    tl = timeline(S, readings=[(g, 1, 1, g, [15 + 20 * S[g] * 3, float("nan"), float("nan"), float("nan")], False) for g in (1, 2, 3, 4)])
    mean = lambda f, seeds: np.mean([float((torch.exp(Filter.combine(r.last.logw, r.last.log_z, r.quadrature, 1)) * joined(r.last.x, 1).b[..., 2]).sum())
                                     for r in (f.run(tl, Noise(k, t="b")) for k in seeds)])
    reference = mean(Filter(p, o, settings=Settings(6000, 5), baseline=no_baseline), range(4))
    moved = Filter(p, o, settings=Settings(600, 5, rejuvenate=True, threshold=0.95), baseline=no_baseline)
    assert abs(mean(moved, range(12)) - reference) < 0.06
    d = diagnostics(moved.run(tl, Noise(1)))
    assert 0.2 < d["accepted"] < 1 and d["distinct_ancestors"] > 10


def test_evidence_that_no_state_supports_is_an_error():
    p, o = static(), observation(nu=math.inf)
    with pytest.raises(NumericsError):
        Filter(p, o, settings=Settings(64, 3), baseline=no_baseline).run(timeline(S, readings=[(1, 0, 0, 0, [1e200, 0, 0, 0], True)]), Noise(0))


def test_a_long_outage_keeps_what_the_tool_has_shown():
    """A fast tool that falls silent stays a fast tool; it does not go back to the fleet."""
    p = static()
    f = Filter(p, settings=Settings(512, 15, grades=True), grade_sigma=2.0)
    fast = {1: 25.0, 2: 45.0, 3: 75.0}
    s = [0.0, 0.3, 0.6, 1.0] + [1.0 + 0.1 * k for k in range(1, 9)]
    u = lambda r: float((torch.exp(Filter.combine(r.last.logw, r.last.log_z, r.quadrature, 1)) * joined(r.last.x, 1).u).sum())
    assert u(f.run(timeline(s[:4], fast), Noise(1))) > 0.3
    assert abs(u(f.run(timeline(s, fast), Noise(1))) - u(f.run(timeline(s[:4], fast), Noise(1)))) < 1e-9


def test_systematic_resampling_is_unbiased_in_number():
    lw = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=D))
    n = torch.zeros(4)
    for k in range(4000):
        n += torch.bincount(systematic(lw, Noise(k, t="res").uniform((1, 1)))[0], minlength=4)
    assert torch.allclose(n / 16_000, torch.tensor([0.5, 0.3, 0.15, 0.05]), atol=0.01)


def test_gradient_through_the_filter_agrees_with_the_exact_slope(reference):
    """The detached ancestors bias the slope; for this short record the bias is small against its size."""
    p, _ = reference
    h = 0.05
    slope = (exact(static(mu=math.log(35) + h), S, Y, 6.0, 15)[0] - exact(static(mu=math.log(35) - h), S, Y, 6.0, 15)[0]) / (2 * h)
    g = []
    for k in range(6):
        q = static().requires_grad_(True)
        Filter(q, settings=Settings(1024, 15, grades=True), grade_sigma=6.0).run(timeline(S, Y), Noise(k, t="grad")).log_z.sum().backward()
        g.append(float(q.mu.grad))
    assert abs(np.mean(g) - slope) < 0.15 * abs(slope) + 0.1
