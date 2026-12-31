"""The joint law of a release group (V4, II.5): normalised, exact on subsets, one lasting error per life."""

import itertools
import math

import numpy as np
import pytest
import torch
from v4_kit import D, FAMILIES, shake

from wp12_research.process import Noise
from wp12_research.v4 import emissions as em
from wp12_research.v4.posterior import How, from_law

VIEW = torch.tensor([[0, 2, 3, 5]])


def law(kind, seed=0, **k):
    torch.manual_seed(seed)
    return shake(em.Emission(kind, 7, FAMILIES, **k).double(), 0.2, seed)


def ask(e, y, there, P=1, bias=None, noise=None, view=VIEW, W=50.0, seed=1, h=None):
    g = torch.Generator().manual_seed(seed)
    b = torch.randn(1, 1, 193, dtype=D, generator=g).expand(len(y), P, 193)
    h = torch.randn(1, 128, dtype=D, generator=g).expand(len(y), 128) if h is None else h
    noise = noise or Noise(1)
    bias = e.start((len(y), P), noise) if bias is None else bias
    one = torch.ones(len(y), P, dtype=D)
    return e(y, there, view.expand(len(y), 4), W * one, 60.0 * one, torch.full((len(y), 1), 1.0, dtype=D), b, h, bias, noise.at(g=1))


def test_the_mixture_has_the_declared_size():
    e = em.Emission("mixture", 7, FAMILIES)
    assert e.net[0].in_features == 321 and [m.out_features for m in e.net if hasattr(m, "out_features")] == [128, 128, 5 * (1 + 2 * 16 + 2 * 16)]
    w, mean, sd, U = e.parameters_at(torch.zeros(1, 1, 193), torch.zeros(1, 128))
    assert w.shape == (1, 1, 5) and mean.shape == (1, 1, 5, 16) and U.shape == (1, 1, 5, 16, 2) and sd.min() >= em.FLOOR
    assert len({tuple(v) for v in mean[0, 0].detach().numpy().round(6)}) == 5  # the components start apart


@pytest.mark.parametrize("kind", em.KINDS)
def test_two_coordinates_have_a_density_that_integrates_to_one(kind):
    e = law(kind)
    there = torch.zeros(1, 16, dtype=torch.bool)
    there[0, [0, 9]] = True  # the level of the first source and one change of the third
    g = torch.linspace(-9, 9, 121, dtype=D)
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    y = torch.zeros(len(grid), 16, dtype=D)
    y[:, [0, 9]] = grid * e.scale[[0, 9]] + torch.tensor([50.0, 10.0])
    with torch.no_grad():
        if kind == "student":  # the precision factor is sampled: average the density
            bias = e.start((len(y), 1), Noise(1)).expand(len(y), 200, -1)
            p = torch.exp(ask(e, y, there.expand(len(y), 16), 200, bias)[0]).mean(1)
        else:
            bias = None if kind == "mixture" else torch.zeros(len(y), 1, 8, dtype=D)
            p = torch.exp(ask(e, y, there.expand(len(y), 16), 1, bias)[0])[:, 0]
    total = float(torch.trapezoid(torch.trapezoid(p.view(121, 121), dx=float(g[1] - g[0])), dx=float(g[1] - g[0])))
    assert abs(total - 1) < (0.03 if kind == "student" else 0.01)


def test_absent_coordinates_are_left_out_exactly():
    """The observed principal submatrix, against integrating the absent coordinate out of the joint mixture density."""
    e = law("mixture")
    there = torch.zeros(1, 16, dtype=torch.bool)
    there[0, [0, 4]] = True
    y = torch.zeros(1, 16, dtype=D)
    y[0, 0], y[0, 4] = 55.0, 47.0
    one = there.clone()
    one[0, 4] = False
    with torch.no_grad():
        few = torch.exp(ask(e, y, one)[0])
        g = torch.linspace(-12, 12, 2001, dtype=D)
        many = y.repeat(2001, 1)
        many[:, 4] = 50 + 20 * g
        p = torch.exp(ask(e, many, there.expand(2001, 16))[0])[:, 0]
    assert abs(float(torch.trapezoid(p, g)) / float(few) - 1) < 1e-4
    junk = y.clone()
    junk[0, 1] = 1e6  # a number under a mask that says absent
    with torch.no_grad():
        assert torch.equal(ask(e, junk, there)[0], ask(e, y, there)[0])


USED = [0, 1, 4]  # level and 200 s change of the first family, level of the second
FAR, NEAR = [[v] * 3 for v in (62.0, 58.0, 66.0)], [[62.0, 14.0, 55.0], [58.0, 10.0, 49.0], [66.0, 17.0, 58.0]]


def three_groups(e, values, P, bias=None):
    """log mean over P particles of the density of three groups of one life, and the posterior mean [8] of the lasting errors."""
    there, total, n = torch.zeros(1, 16, dtype=torch.bool), 0.0, Noise(2)
    there[0, USED] = True
    known, bias = bias, e.start((1, P), Noise(1)) if bias is None else bias
    for i, v in enumerate(values):
        y = torch.zeros(1, 16, dtype=D)
        y[0, USED] = torch.tensor(v, dtype=D)
        ll, after, _ = ask(e, y, there, P, bias, n.at(i=i))
        bias, total = after if known is None else known, total + ll
    return float(torch.logsumexp(total, 1) - math.log(P)), (torch.softmax(total, 1)[0, :, None] * bias[0, :, :8]).sum(0)


def enumerated(e, values):
    """The same by the sum over all 125 sequences of components, each one normal law of nine numbers that share the lasting errors."""
    g = torch.Generator().manual_seed(1)
    b, h = torch.randn(1, 1, 193, dtype=D, generator=g), torch.randn(1, 128, dtype=D, generator=g)
    lw, mean, sd, U = (t[0, 0] for t in e.parameters_at(b, h))
    mean, S = mean[:, USED], torch.diag_embed(sd[:, USED] ** 2) + U[:, USED] @ U[:, USED].transpose(-1, -2)
    width, one = torch.exp(e.log_width[VIEW[0]]).flatten()[USED], torch.ones(1, 1, dtype=D)
    base, H = e.base(50 * one, 60 * one, one, VIEW)[0, 0, USED], torch.cat([e.loading()[USED] / width[:, None]] * 3)
    r, terms, means = [(torch.tensor(v, dtype=D) / e.scale[USED] - base) / width for v in values], [], []
    for c in itertools.product(range(5), repeat=3):
        A = torch.block_diag(*[S[k] for k in c]) + H @ H.T
        z = torch.cat([r[i] - mean[k] for i, k in enumerate(c)])
        terms.append(sum(lw[k] for k in c) + torch.distributions.MultivariateNormal(torch.zeros(9, dtype=D), A).log_prob(z))
        means.append(H.T @ torch.linalg.solve(A, z))
    return torch.logsumexp(torch.stack(terms), 0) - 3 * torch.log(width).sum(), torch.softmax(torch.stack(terms), 0) @ torch.stack(means)


@pytest.mark.parametrize("values", [NEAR, FAR])
def test_the_lasting_error_of_the_mixture_is_integrated_out_exactly(values):
    e = law("mixture", 3)
    with torch.no_grad():
        (exact, want), (got, known) = enumerated(e, values), three_groups(e, values, 4000)
    assert abs(got - exact) < 0.02 and float((known - want).abs().max()) < 0.03
    assert float(want[:4].abs().max()) > 0.1 and float(known[4:].abs().max()) < 1e-9  # families that never spoke stay unknown


@pytest.mark.parametrize("values", [NEAR, FAR])
def test_the_component_behind_a_lasting_error_carries_its_gradient(values):
    """Later groups meet the lasting error that the drawn component left. Without the probability of that draw the gradient is wrong by 9 to 15 percent."""
    e, P, total = law("mixture", 3), 6000, 0.0
    there, bias, n = torch.zeros(1, 16, dtype=torch.bool), e.start((1, P), Noise(1)), Noise(2)
    there[0, USED] = True
    for i, v in enumerate(values):
        y = torch.zeros(1, 16, dtype=D)
        y[0, USED] = torch.tensor(v, dtype=D)
        ll, bias, drawn = ask(e, y, there, P, bias, n.at(i=i))
        total = total + ll + from_law(drawn, How())
    exact, sampled = (torch.autograd.grad(z, e.net[-1].bias)[0] for z in (enumerated(e, values)[0], torch.logsumexp(total, 1)[0]))
    assert float((sampled - exact).norm() / exact.norm()) < 0.04


def test_the_draw_behind_a_lasting_error_is_named_in_every_law():
    """E[d log q] = 0 for the law that drew it; a law that draws nothing names nothing."""
    there, y = torch.zeros(1, 16, dtype=torch.bool), torch.zeros(1, 16, dtype=D)
    there[0, USED], y[0, USED] = True, torch.tensor(NEAR[0], dtype=D)
    for kind in em.KINDS:
        e = law(kind)
        drawn = ask(e, y, there, 4000)[2][0]
        if kind == "flow":
            assert not drawn.any()
            continue
        g = torch.stack([torch.autograd.grad(drawn[a:a + 400].mean(), e.slope, retain_graph=True)[0] for a in range(0, 4000, 400)])
        assert g.any() and bool((g.mean(0).abs() <= 5 * g.std(0) / math.sqrt(10) + 1e-9).all())


def test_the_lasting_error_of_the_student_is_integrated_out():
    """Against drawing the lasting errors; the readings lie where draws reach them."""
    e, P = law("student", 3), 40_000
    with torch.no_grad():
        got, _ = three_groups(e, NEAR, P)
        ref, _ = three_groups(e, NEAR, P, torch.cat([Noise(5).normal((1, P, 8)), torch.zeros(1, P, 64, dtype=D)], -1))  # a known error is a posterior without spread
    assert e.loading().shape == (16, 8) and abs(got - ref) < 0.05


def test_the_flow_draws_its_lasting_error_once_and_reads_in_a_fixed_order():
    e = law("flow")
    b = e.start((2, 5), Noise(1))
    assert b.shape == (2, 5, 8) and torch.equal(b, e.start((2, 5), Noise(1)))
    y, there = torch.randn(1, 16, dtype=D) * 10 + 40, torch.ones(1, 16, dtype=torch.bool)
    with torch.no_grad():
        ll, after, drawn = ask(e, y, there, 5, b[:1])
        assert torch.equal(after, b[:1]) and ll.shape == (1, 5)
        cut = there.clone()
        cut[0, 5:] = False  # the first five, with their own pattern of presence
        other = y.clone()
        other[0, 5:] = 0
        assert torch.equal(ask(e, y, cut, 5, b[:1])[0], ask(e, other, cut, 5, b[:1])[0])


def test_a_group_without_a_reading_adds_exactly_nothing():
    for kind in em.KINDS:
        e = law(kind)
        y, there = torch.zeros(2, 16, dtype=D), torch.zeros(2, 16, dtype=torch.bool)
        there[1, 3] = True
        with torch.no_grad():
            ll, _, drawn = ask(e, y, there, 4)
            assert (ll[0] == 0).all() and (ll[1] != 0).all()


def test_the_rate_arm_hides_every_change_and_no_level():
    e = law("mixture", rate_evidence=False)
    there = torch.ones(1, 16, dtype=torch.bool)
    assert e.visible(there)[0].nonzero()[:, 0].tolist() == [0, 4, 8, 12]
    y = torch.randn(1, 16, dtype=D) * 10 + 40
    z = y.clone()
    z[0, [1, 2, 3, 5]] += 30
    with torch.no_grad():
        assert torch.equal(ask(e, y, there)[0], ask(e, z, there)[0])


@pytest.mark.parametrize("kind", em.KINDS)
def test_a_reading_that_ignores_the_wear_loses_likelihood(kind):
    """The location is tied to the wear, so a learned reading that turns into a constant is not rewarded (II.2)."""
    e = em.Emission(kind, 7, FAMILIES).double()
    there = torch.zeros(1, 16, dtype=torch.bool)
    there[0, 0] = True
    wear = np.linspace(20, 100, 9)
    with torch.no_grad():
        f = lambda level: sum(float(torch.logsumexp(ask(e, torch.full((1, 16), v, dtype=D), there, 400, W=w)[0], 1) - math.log(400)) for v, w in zip(level, wear))
        assert f(wear) > f(np.full(9, wear.mean())) + 5


def test_the_covariance_fails_loudly():
    with pytest.raises(ArithmeticError):
        em.normal_logpdf(torch.zeros(1, 2, dtype=D), torch.tensor([[[1.0, 2.0], [2.0, 1.0]]], dtype=D), torch.ones(1, 2, dtype=torch.bool))
