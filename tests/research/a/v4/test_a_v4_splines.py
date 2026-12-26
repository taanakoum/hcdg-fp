"""Monotone splines and the flows made of them (V4, II.4 A4.2 and II.5): inverse, Jacobian, tails, density."""

import math

import torch

from wp12_research.v4 import splines as sp

D = torch.float64


def raws(n, spread=2.0, seed=0):
    return spread * torch.randn(n, sp.NUMBERS, dtype=D, generator=torch.Generator().manual_seed(seed))


def test_inverse_and_jacobian_agree_with_numerical_differentiation():
    raw = raws(400)
    x = 12 * torch.rand(400, dtype=D, generator=torch.Generator().manual_seed(1)) - 6
    y, slope = sp.spline(x, raw)
    back, reverse = sp.spline(y, raw, inverse=True)
    assert (back - x).abs().max() < 1e-9 and (slope + reverse).abs().max() < 1e-7
    h = 1e-6
    numeric = (sp.spline(x + h, raw)[0] - sp.spline(x - h, raw)[0]) / (2 * h)
    X = sp.knots(raw)[0]
    clear = (x[:, None] - X).abs().min(-1).values > 1e-4  # a slope is continuous at a knot, its derivative is not
    assert ((numeric - torch.exp(slope)).abs() - 1e-5 * torch.exp(slope))[clear].max() < 1e-8


def test_the_map_rises_joins_its_tails_and_starts_as_the_identity():
    x = torch.linspace(-7, 7, 4001, dtype=D)
    for r in raws(20, 3.0):
        y, _ = sp.spline(x, r.expand(len(x), -1))
        assert (y.diff() > 0).all()
        assert torch.equal(y[x.abs() >= 5], x[x.abs() >= 5])
        edge = torch.tensor([-5.0, 5.0], dtype=D)
        near = sp.spline(edge * (1 - 1e-12), r.expand(2, -1))
        assert (near[0] - edge).abs().max() < 1e-7 and near[1].abs().max() < 1e-3  # value and slope join the identity
    y, slope = sp.spline(x, torch.zeros(len(x), sp.NUMBERS, dtype=D))
    assert (y - x).abs().max() < 1e-12 and slope.abs().max() < 1e-12


def test_no_width_height_or_slope_falls_below_its_minimum():
    X, Y, S = sp.knots(raws(200, 30.0))
    assert X.diff().min() >= sp.LEAST - 1e-12 and Y.diff().min() >= sp.LEAST - 1e-12 and S.min() >= sp.LEAST
    assert torch.equal(S[:, [0, -1]], torch.ones(200, 2, dtype=D)) and (X[:, -1] == 5).all() and (Y[:, 0] == -5).all()


def test_gradients_reach_all_numbers_and_the_input():
    raw = raws(64).requires_grad_()
    x = (8 * torch.rand(64, dtype=D, generator=torch.Generator().manual_seed(3)) - 4).requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: sp.spline(a, b), (x[:6], raw[:6]), eps=1e-6, atol=1e-5)
    assert torch.autograd.gradcheck(lambda a, b: sp.spline(a, b, inverse=True), (x[:6], raw[:6]), eps=1e-6, atol=1e-5)


def flow(size, seed=0, spread=8.0):
    torch.manual_seed(seed)
    f = sp.Flow(size, 5, 32).double()
    with torch.no_grad():
        for b in f.blocks:
            b.net[-1].weight.mul_(spread)
            b.net[-1].bias.normal_(0, 0.5)
    return f


def test_a_flow_is_inverted_and_its_determinant_is_that_of_autograd():
    for size in (8, 12, 81):  # 81 is odd: reversing the order alone would always move the same half
        f, c = flow(size), torch.randn(3, 5, dtype=D)
        eps = torch.randn(3, size, dtype=D)
        x, slope = f(eps, c)
        back, reverse = f.inverse(x, c)
        assert (back - eps).abs().max() < 1e-7 and (slope + reverse).abs().max() < 1e-6
        J = torch.autograd.functional.jacobian(lambda e: f(e, c[:1])[0], eps[:1])[0, :, 0]
        assert abs(float(torch.linalg.slogdet(J)[1]) - float(slope[0])) < 1e-7
        moved = [set(b.moved.tolist()) for b in f.blocks]
        assert all(a | b == set(range(size)) and not a & b for a, b in zip(moved, moved[1:]))  # every coordinate moves in one of two blocks
        assert f.blocks[1].still.tolist() == sorted(f.blocks[1].still.tolist(), reverse=True)


def test_the_density_of_a_flow_integrates_to_one():
    f, c = flow(2, 1), torch.randn(1, 5, dtype=D)
    g = torch.linspace(-7, 7, 501, dtype=D)
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    p = torch.exp(f.log_prob(grid, c.expand(len(grid), -1))).view(501, 501)
    assert abs(float(torch.trapezoid(torch.trapezoid(p, dx=float(g[1] - g[0])), dx=float(g[1] - g[0]))) - 1) < 2e-3


def test_the_share_in_the_tails_is_reported():
    assert sp.outside(torch.tensor([0.0, 4.9, 5.0, -8.0])) == 0.5
    e = torch.zeros(1, 3)
    assert math.isclose(float(sp.log_normal(e)), -1.5 * math.log(2 * math.pi), rel_tol=1e-12)
