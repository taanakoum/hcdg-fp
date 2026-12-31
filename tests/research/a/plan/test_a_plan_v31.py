"""The formulas of part V of the plan, the V3.1 control, written out a second time. Line numbers: Project14_A_V4_Neural_Generative_Degradation_Dynamics.md.
Values with a unit are odd on purpose (no rate, step, scale or clock is one), so that a factor that is forgotten or used twice shows."""

import itertools
import math

import numpy as np
import pytest
import torch
from plan_kit import D, campaign, proves
from scipy import stats
from wp12_research import conditional_innovations, path_scores, process, progression_targets, resolution, smc
from wp12_research.v4 import alternatives
from wp12_research.v4.config import upstream


def law(kind="neural", **more):
    """The process as the campaign configures it, with weights that are not at their start."""
    s = upstream(campaign())["settings"]["process"]
    assert (s["clock"], s["relaxation"], s["dispersion"], s["kind"]) == (1.0, 1.0, "rate", "neural")  # 562, 564
    p = process.WearProcess(process.ProcessSpec(**(dict(kind=kind, clock=1.4, kappa=0.3, dispersion=s["dispersion"], relaxation=0.8, contexts=2) | more)), mu=3.9)
    with torch.no_grad():
        p.gamma.copy_(torch.tensor([0.2, -0.1])[:len(p.gamma)])
        for q in p.drift.parameters() if kind == "neural" else ():
            q.add_(0.4 * torch.randn(q.shape, dtype=D, generator=torch.Generator().manual_seed(1)))
    return p


STATE = process.State(torch.tensor([[30.0, 75.0, 101.0]], dtype=D), torch.tensor([[0.3, -0.2, 0.1]], dtype=D), torch.tensor([[0.2, 0.0, -0.4]], dtype=D))
CONTEXT = torch.tensor([[0.5, -1.0]], dtype=D)


@proves("V31-OU", "V31-GAMMA")
def test_the_step_is_the_one_of_the_plan():
    """Lines 564 to 569: r = exp(mu + gamma C + u + v), a = exp(-lambda d), v' = a v + (1 - a) f(W, C) + sigma sqrt(-expm1(-2 lambda d) / (2 lambda)) eps,
    and G ~ Gamma(shape dLambda / kappa, scale kappa r), both from the same left state."""
    p, s, d = law(), 0.7, 0.05
    W, u, v = STATE.W, STATE.u, STATE.v
    with torch.no_grad():
        r = torch.exp(3.9 + 0.2 * 0.5 + 0.1 + u + v)
        elapsed = (s + d) ** 1.4 - s ** 1.4
        shape, scale = p.gamma_law(u, v, s, torch.tensor(d, dtype=D), CONTEXT)
        assert torch.allclose(shape, torch.full_like(r, elapsed / 0.3)) and torch.allclose(scale, 0.3 * r)
        f, a = p.equilibrium(W, CONTEXT), math.exp(-0.8 * d)
        assert bool((f.abs() < 1).all()) and float(p.equilibrium(torch.full((1, 1), p.spec.reference_wear, dtype=D), torch.zeros(1, 2, dtype=D)).abs()) == 0  # bounded and centred
        mean, sd = p.ou(W, v, d, CONTEXT)
        assert torch.allclose(mean, a * v + (1 - a) * f) and float(sd) == pytest.approx(0.1 * math.sqrt((1 - math.exp(-2 * 0.8 * d)) / (2 * 0.8)), rel=1e-5)
        eps = torch.tensor([[1.0, -2.0, 0.5]], dtype=D)
        y = p.step(STATE, s, torch.full((1, 1), d, dtype=D), process.Noise(1), CONTEXT, eps=eps)
        assert torch.allclose(y.v, mean + sd * eps) and torch.equal(y.u, u) and bool((y.W > W).all())
        want = stats.gamma.logpdf((y.W - W).numpy(), elapsed / 0.3, scale=(0.3 * r).numpy()) + stats.norm.logpdf(y.v.numpy(), mean.numpy(), sd.numpy())
        assert np.allclose(p.log_transition(STATE, y, s, torch.tensor(d, dtype=D), CONTEXT).numpy(), want)
        still = p.step(STATE, s, torch.zeros(1, 1, dtype=D), process.Noise(1), CONTEXT)
        assert torch.equal(still.W, W) and torch.equal(still.v, v)  # 571: the identity at zero
        assert float(law(relaxation=0.0).ou(W, v, 0.3, CONTEXT)[1]) == pytest.approx(0.1 * math.sqrt(0.3), rel=1e-5)  # 571: the limit of lambda = 0
        assert [m.out_features for m in p.drift if isinstance(m, torch.nn.Linear)] == [32, 32, 1]  # two hidden layers of 32


@proves("V31-GAMMA", "V31-COMPOSE")
def test_two_steps_are_one_step():
    """Lines 661 to 672 and 781: Gamma shapes and OU variances compose exactly for a frozen rate."""
    p = law(kind="ou")
    with torch.no_grad():
        shape = lambda s, d: float(p.gamma_law(STATE.u, STATE.v, s, torch.tensor(d, dtype=D), CONTEXT)[0][0, 0])
        assert shape(0.2, 0.5) + shape(0.7, 0.3) == pytest.approx(shape(0.2, 0.8), rel=1e-12)
        var = lambda d: float(p.ou(STATE.W, STATE.v, d, CONTEXT)[1]) ** 2
        assert var(0.7) == pytest.approx(math.exp(-2 * 0.8 * 0.4) * var(0.3) + var(0.4), rel=1e-12)


@proves("V31-T")
def test_a_reading_has_the_normalised_student_t_of_the_plan():
    """Lines 575 to 581: with the scale matrix diag(softplus^2) + U U^T, the principal submatrix of what is there, and zero for nothing."""
    g = torch.Generator().manual_seed(2)
    U, d, e = torch.randn(4, 2, dtype=D, generator=g), 0.5 + torch.rand(4, dtype=D, generator=g), torch.randn(1, 3, 4, dtype=D, generator=g)
    S, valid, nu = torch.diag(d ** 2) + U @ U.T, torch.tensor([[True, False, True, True]]), 5.0
    low, more = conditional_innovations.submatrix_cholesky(S[None], valid)
    got = conditional_innovations.log_t(torch.where(valid[:, None], e, torch.zeros_like(e)), low, valid.sum(-1), nu)
    o = [0, 2, 3]
    s, r, n = S[o][:, o], e[0][:, o], 3
    q = (r @ torch.linalg.inv(s) * r).sum(-1)
    loss = math.lgamma(nu / 2) - math.lgamma((nu + n) / 2) + n / 2 * math.log(nu * math.pi) + 0.5 * torch.logdet(s) + (nu + n) / 2 * torch.log(1 + q / nu)
    assert torch.allclose(got[0], -loss, atol=1e-6) and more == 0
    assert upstream(campaign())["settings"]["law"]["nu"] == 5.0 and upstream(campaign())["settings"]["law"]["rank"] == 4  # 573, 765


@proves("V31-ENERGY", "V31-COV", "II6-08")
def test_the_scores_of_a_path_and_the_error_of_a_change():
    """Lines 607, 733 to 735 and 773 to 775."""
    g = torch.Generator().manual_seed(3)
    x, y, scale = torch.randn(1, 7, 3, dtype=D, generator=g) * 9, torch.randn(1, 3, dtype=D, generator=g) * 9, torch.tensor([10.0, 15.0, 25.0], dtype=D)
    valid = torch.tensor([[True, False, True]])
    a, b, M = (x[0] / scale)[:, [0, 2]], (y[0] / scale)[[0, 2]], 7
    want = ((a - b).norm(dim=1).mean() - torch.cdist(a, a).sum() / (2 * M * (M - 1))) / math.sqrt(2)
    assert float(path_scores.energy(x, y, valid, scale)) == pytest.approx(float(want), rel=1e-10)
    cov = path_scores.change_covariance([2.0, 3.0, 4.0], 5.0)
    assert torch.allclose(cov, torch.diag(torch.tensor([4.0, 9.0, 16.0], dtype=D)) + 25.0)
    from wp12_research.v4 import objectives
    full = torch.ones(1, 3, dtype=torch.bool)
    pairs = [(abs(y[0, j] / scale[j] - y[0, k] / scale[k]) ** 0.5 - ((x[0, :, j] / scale[j] - x[0, :, k] / scale[k]).abs() ** 0.5).mean()) ** 2 for j, k in itertools.combinations(range(3), 2)]
    assert float(objectives.variogram(x, y, full, scale)) == pytest.approx(float(sum(pairs) / 3), rel=1e-3)


@proves("V31-WINDOWS")
def test_the_horizon_windows_are_those_of_the_plan():
    """Line 556: nearest reading within min(0.2 h, 75 s), the earlier one on a tie, windows that do not overlap, actual gaps."""
    assert [progression_targets.tolerance(h) for h in (200.0, 400.0, 800.0)] == [40.0, 75.0, 75.0] and tuple(progression_targets.HORIZONS) == (200.0, 400.0, 800.0)
    s = np.array([0.0, 161.0, 190.0, 210.0, 324.0, 470.0, 726.0, 880.0])
    assert progression_targets.choose(s)[0].tolist() == [2, 5, 6]  # 190 and 210 are equally near, 324 is out of reach of 400
    t = progression_targets.make(s, 10 + s / 10)
    assert np.allclose(np.asarray(t.y)[0] if hasattr(t, "y") else np.asarray(t.change)[0], [19.0, 47.0, 72.6])


@proves("V31-PROPOSAL")
def test_the_proposal_of_v31_is_bounded_and_scored_as_a_mixture():
    """Line 587: shift 3 tanh, spread 0.1 + 1.9 sigmoid, start at zero shift and unit scale, 90 % learned and 10 % standard normal by logsumexp."""
    q = smc.Proposal()
    d = torch.full((1, 1), 0.05, dtype=D)
    shift, scale = q(torch.randn(1, 128, dtype=D), STATE, d, d)
    assert torch.allclose(shift, torch.zeros_like(shift)) and torch.allclose(scale, torch.ones_like(scale))
    assert [m.out_features for m in q.net if isinstance(m, torch.nn.Linear)] == [128, 64, 2]
    with torch.no_grad():
        q.net[-1].bias.fill_(50.0)
        hi = q(torch.zeros(1, 128, dtype=D), STATE, d, d)
        q.net[-1].bias.fill_(-50.0)
        lo = q(torch.zeros(1, 128, dtype=D), STATE, d, d)
    assert torch.allclose(hi[0], torch.full_like(shift, 3.0)) and torch.allclose(hi[1], torch.full_like(shift, 2.0)) and torch.allclose(lo[0], torch.full_like(shift, -3.0)) and torch.allclose(lo[1], torch.full_like(shift, 0.1))
    e, m, s = torch.tensor([[0.3, 4.0]], dtype=D), torch.tensor([[1.0, -2.0]], dtype=D), torch.tensor([[0.4, 1.7]], dtype=D)
    want = np.logaddexp(math.log(0.9) + stats.norm.logpdf(e, m, s), math.log(0.1) + stats.norm.logpdf(e))
    assert np.allclose(q.log_prob(e, m, s), want)
    x, lw = smc.quadrature(15)  # 605: Gauss-Hermite nodes of the normal prior
    assert len(x) == 15 and float((torch.exp(lw) * x ** 2).sum()) == pytest.approx(1, abs=1e-10) and float((torch.exp(lw) * x ** 4).sum()) == pytest.approx(3, abs=1e-9)


@proves("V31-COARSE")
def test_the_coarse_operator_of_v31():
    """Line 791: four residual blocks of 128, SiLU, a positive softplus increment scaled by the duration, the identity at zero."""
    p, net = law(contexts=0), resolution.CoarseOperator()
    assert len(net.blocks) == 4 and all(m.a.out_features == 128 for m in net.blocks) and any(isinstance(m, torch.nn.SiLU) for m in net.modules()) | ("silu" in resolution.Residual.forward.__code__.co_names)
    with torch.no_grad():
        still, moved = (net(p, STATE, 0.4, torch.full((1, 1), v, dtype=D), process.Noise(1)) for v in (0.0, 0.3))
    assert torch.equal(still.W, STATE.W) and torch.equal(still.v, STATE.v) and bool((moved.W > STATE.W).all())


@proves("V31-CHECKS")
def test_the_reference_checks_of_section_5():
    """Lines 657 to 678, as printed there for track A."""
    from scipy.special import logsumexp
    r, k, c = 9.0, 0.3, 1.4
    t = np.array([0.0, 0.2, 0.7, 1.0])
    shape, scale = np.diff(t ** c) / k, k * r
    assert np.allclose([sum(shape) * scale, sum(shape) * scale ** 2], [r, k * r * r]) and np.isclose(stats.gamma.cdf(8, sum(shape), scale=scale), stats.gamma.cdf(8, 1 / k, scale=scale))
    w = np.array([-1000.0, -1001.0, -1002.0])
    p = np.exp(w - logsumexp(w))
    assert np.isclose(p.sum(), 1) and 1 <= 1 / (p @ p) <= 3
    x = torch.tensor([[[0.0], [2.0], [4.0]]], dtype=D)
    assert float(path_scores.energy(x, torch.tensor([[2.0]], dtype=D), torch.tensor([[True]]), torch.ones(1, dtype=D))) == pytest.approx(0, abs=1e-12)


@proves("II7-03")
def test_the_diffusion_rival_has_a_cosine_schedule_and_learns_the_injected_noise():
    """Line 196: 100 cosine noise steps, MSE on the injected Gaussian noise."""
    d, x = alternatives.Diffusion(), torch.randn(6, 32)
    f = lambda t: math.cos((t / 100 + 0.008) / 1.008 * math.pi / 2) ** 2
    assert np.allclose(d.keep[:100].numpy(), [f(t) / f(0) for t in range(100)], atol=1e-9) and float(d.keep[100]) < 1e-5
    noise, seen = process.Noise(4), []
    t = (noise.uniform((6,)) * 100).long().clamp_max(99) + 1
    e = noise.normal(x.shape).float()
    d.denoise = lambda noisy, time, c, a: (seen.append((noisy, time)), (torch.zeros_like(noisy), None))[1]
    assert float(d.loss(x, torch.zeros(6, d.CONDITION), process.Noise(4))) == pytest.approx(float((e ** 2).mean()), rel=1e-5)
    a = d.keep[t][:, None].float()
    assert torch.allclose(seen[0][0], torch.sqrt(a) * x + torch.sqrt(1 - a) * e, atol=1e-6) and torch.allclose(seen[0][1].float(), t.float() / 100)
