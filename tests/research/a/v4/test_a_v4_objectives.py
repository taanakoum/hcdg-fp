"""Every loss term against an answer known otherwise (II.6)."""

import math

import numpy as np
import pytest
import torch
from wp12_research.v4 import objectives as O

D = torch.float64


def test_the_energy_score_is_that_of_its_definition_and_is_lowest_for_the_true_law():
    g = torch.Generator().manual_seed(0)
    x, y, scale = torch.randn(1, 40, 3, dtype=D, generator=g) * 3, torch.randn(1, 3, dtype=D, generator=g), torch.tensor([2.0, 3.0, 4.0], dtype=D)
    a, b = (x[0] / scale).numpy(), (y[0] / scale).numpy()
    J = math.sqrt(3)
    want = np.linalg.norm(a - b, axis=1).mean() / J - 0.5 * np.linalg.norm(a[:, None] - a[None], axis=-1).sum() / (40 * 39) / J
    got = O.energy(x, y, torch.ones(1, 3, dtype=torch.bool), scale, torch.zeros(1, dtype=torch.long))
    assert float(got) == pytest.approx(want, rel=1e-5)
    hidden = torch.tensor([[True, False, True]])  # an unsupported horizon has no part in it, whatever stands there
    f = lambda z: O.energy(z, torch.where(hidden, y, torch.nan), hidden, scale, torch.zeros(1, dtype=torch.long))
    other = x.clone()
    other[..., 1] += 100
    assert float(f(x)) == float(f(other)) and float(O.energy(x, y, torch.zeros(1, 3, dtype=torch.bool), scale, torch.zeros(1, dtype=torch.long))) == 0
    truth = torch.randn(400, 3, dtype=D, generator=g)
    score = lambda shift, spread: float(O.energy(shift + spread * torch.randn(400, 64, 3, dtype=D, generator=g), truth, torch.ones(400, 3, dtype=torch.bool), torch.ones(3, dtype=D), torch.zeros(400, dtype=torch.long)))
    assert score(0, 1) < min(score(0.7, 1), score(0, 2), score(0, 0.4))


def test_tools_weigh_the_same_whatever_their_number_of_queries():
    assert float(O.equal_tools(torch.tensor([1.0, 1, 1, 1, 5]), torch.tensor([0, 0, 0, 0, 1]))) == 3.0


def test_the_event_term_is_the_share_of_paths_and_what_has_crossed_already_leaves():
    low, high, start = (torch.tensor([v], dtype=D) for v in ([100.0, 105, 111, 120], [105.0, 112, 115, 125], [90.0, 95, 100, 115]))
    tool = torch.zeros(1, dtype=torch.long)
    term = lambda status, t=1e-4: float(O.event(low, high, start, 110.0, torch.tensor([status]), tool, t))
    assert term(1) == pytest.approx(-math.log((2 - 1) / 3), abs=1e-6)  # below at the first time: two of the three that still could; at the second: one
    assert term(0) == pytest.approx(-math.log(2 / 3), abs=1e-6)
    assert O.temperature(0) == 2.0 and O.temperature(20) == O.temperature(50) == 0.25 and O.temperature(10) == pytest.approx(math.sqrt(0.5))
    w = low.clone().requires_grad_(True)
    O.event(w, w + 5, start, 110.0, torch.tensor([0]), tool, 1.0).backward()
    assert bool((w.grad >= 0).all()) and float(w.grad.sum()) > 0  # a record that ends below the limit asks for less wear


def test_a_rare_passage_keeps_its_digits_and_its_gradient():
    """The probability of an interval far in the tail, against arithmetic with 60 digits. A subtraction and a floor at 1e-4 gave 9.21 for all of these and
    no gradient at all."""
    from mpmath import exp, log, mp, mpf
    mp.dps = 60
    tool, tau, start = torch.zeros(1, dtype=torch.long), 0.25, torch.full((1, 2), 60.0, dtype=D)
    s = lambda a: 1 / (1 + exp(-mpf(a)))
    last = 0.0
    for low, high in (([100.0, 101.0], [106.0, 107.0]), ([100.0, 101.0], [100.5, 101.5]), ([140.0, 150.0], [141.0, 152.0]), ([100.0, 100.0], [100.0 + 1e-9, 100.0])):
        a, b = (torch.tensor([v], dtype=D, requires_grad=True) for v in (low, high))
        facts = {}
        got = O.event(a, b, start, 110.0, torch.tensor([1]), tool, tau, None, facts)
        want = -log(sum(s((110 - mpf(x)) / tau) - s((110 - mpf(y)) / tau) for x, y in zip(low, high)) / 2)
        assert float(got) == pytest.approx(float(want), rel=1e-6) and float(got) > 9.21
        grads = torch.autograd.grad(got, (a, b))
        assert all(torch.isfinite(g).all() for g in grads) and any(float(g.abs().max()) > 0 for g in grads)
        assert facts == dict(events=1, events_rare=1, events_floored=0)
        last = float(got)
    w = torch.full((1, 2), 100.0, dtype=D)
    facts = {}
    O.event(w, w, start, 110.0, torch.tensor([1]), tool, tau, None, facts)  # wear that does not move at all cannot pass anything
    assert facts["events_floored"] == 1 and last > 0
    p = torch.softmax(torch.randn(1, 2, dtype=D), -1)
    x, y = torch.tensor([[108.0, 109.0]], dtype=D), torch.tensor([[111.0, 112.0]], dtype=D)
    S = lambda W: (p * torch.sigmoid((110 - W) / 1.0)).sum()
    assert float(O.event(x, y, start, 110.0, torch.tensor([1]), tool, 1.0, p)) == pytest.approx(-math.log((S(x) - S(y)) / S(start)), rel=1e-9)


def test_the_exact_last_gamma_step_agrees_with_draws_and_its_gradient_with_differences():
    W, r, k = torch.full((1,), 105.0, dtype=D), torch.full((1,), 40.0, dtype=D, requires_grad=True), torch.full((1,), 2.0, dtype=D, requires_grad=True)
    p = O.exact_gamma_survival(W, r, k, 0.1, 110.0)
    x = np.random.default_rng(0).gamma(40 * 0.1 / 2, 2, 400_000)
    assert float(p.detach()) == pytest.approx((x < 5).mean(), abs=0.003)
    p.sum().backward()
    for v, n in ((r, 0), (k, 1)):
        h, a = 1e-4, [40.0, 2.0]
        up, down = list(a), list(a)
        up[n] += h
        down[n] -= h
        f = lambda b: float(O.exact_gamma_survival(W, torch.tensor([b[0]], dtype=D), torch.tensor([b[1]], dtype=D), 0.1, 110.0))
        assert float(v.grad) == pytest.approx((f(up) - f(down)) / (2 * h), rel=1e-3)
    assert float(O.exact_gamma_survival(torch.tensor([111.0], dtype=D), r.detach(), k.detach(), 0.1, 110.0)) == 0


def test_the_residual_term_shares_the_error_of_the_first_reading():
    s, y, ok = 3.0, torch.tensor([[4.0, 9.0, 16.0]], dtype=D), torch.ones(1, 3, dtype=torch.bool)
    out = torch.zeros(1, 6, dtype=D)
    c = np.asarray(O.CHANGE)
    S = np.diag(c ** 2) + s ** 2 * (np.eye(3) + 1)
    e, nu = y[0].numpy(), 5.0
    want = math.lgamma((nu + 3) / 2) - math.lgamma(nu / 2) - 1.5 * math.log(nu * math.pi) - 0.5 * np.linalg.slogdet(S)[1] - (nu + 3) / 2 * math.log1p(e @ np.linalg.solve(S, e) / nu)
    assert float(O.residual(out, y, ok, s, torch.zeros(1, dtype=torch.long))) == pytest.approx(-want / 3, rel=1e-9)


def test_the_order_term_asks_only_where_readings_can_tell_two_tools_apart():
    level, tool, ok = torch.tensor([50.0, 51.0], dtype=D), torch.tensor([0, 1]), torch.ones(2, dtype=torch.bool)
    f = lambda rate, change: float(O.rank(torch.tensor(rate, dtype=D), torch.tensor(change, dtype=D), level, ok, tool, 1.0))
    assert f([20.0, 0.0], [30.0, 5.0]) < f([0.0, 20.0], [30.0, 5.0])
    assert f([20.0, 0.0], [10.0, 10.2]) == f([0.0, 20.0], [10.0, 10.2])  # the difference is inside the reading error
    far = float(O.rank(torch.tensor([20.0, 0.0], dtype=D), torch.tensor([30.0, 5.0], dtype=D), torch.tensor([20.0, 90.0], dtype=D), ok, tool, 1.0))
    assert far == 0  # not the same damage


def test_one_long_step_that_does_what_many_do_costs_nothing():
    from wp12_research.v4.state import Scales
    g = torch.Generator().manual_seed(1)
    draw = lambda add=0.0: (100 + add + torch.randn(4, 256, dtype=D, generator=g), torch.randn(4, 256, 64, dtype=D, generator=g), torch.randn(4, 256, 32, dtype=D, generator=g))
    same, off = float(O.discrepancy(draw(), draw(), (110.0,), Scales())), float(O.discrepancy(draw(12.0), draw(), (110.0,), Scales()))
    assert abs(same) < 0.05 < off
    fine = tuple(t.requires_grad_(True) for t in draw())
    coarse = tuple(t.requires_grad_(True) for t in draw())
    O.discrepancy(coarse, fine, (110.0,), Scales()).backward()
    assert all(t.grad is None for t in fine) and all(float(t.grad.abs().sum()) > 0 for t in coarse)


def test_the_weights_of_the_specification_make_the_total(small):
    w = small.config.arm("a43")["losses"]["weights"]
    assert w == dict(gen=1.0, energy=1.0, event=1.0, resid=0.5, rank=0.1, align=0.1, ssl=0.2, cross_tool=0.1, resolution=0.0)
    parts = {k: torch.tensor(1.0) for k in O.COMPONENTS}
    assert float(O.total(parts, w)) == pytest.approx(4.0) and float(O.total(dict(parts, event=None), w)) == pytest.approx(3.0)  # a term without support is left out
