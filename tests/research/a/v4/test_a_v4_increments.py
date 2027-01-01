"""The three laws of the wear increment (V4, II.4): moments, densities, gradients, crossings, thinning."""

import math

import numpy as np
import pytest
import torch

from wp12_research.process import Noise
from wp12_research.v4 import increments as inc
from wp12_research.v4.splines import NUMBERS

D = torch.float64
T = lambda *v: torch.tensor(v, dtype=D)


def raw(seed=0, spread=1.0, n=1):
    return (spread * torch.randn(n, 1, NUMBERS, dtype=D, generator=torch.Generator().manual_seed(seed)))


def test_gamma_moments_at_a_rate_that_is_not_one():
    """E dW = r d and Var dW = r kappa d. With the parameterisation of V3.1 the variance would be kappa r^2 d; at r = 12 the two differ 12-fold."""
    r, k, d, P = 12.0, 0.4, 0.05, 400_000
    x = inc.gamma_step(torch.full((1, P), r, dtype=D), torch.full((1, P), k, dtype=D), d, Noise(1)).dW[0]
    assert abs(float(x.mean()) - r * d) < 4 * math.sqrt(r * k * d / P)
    assert abs(float(x.var()) / (r * k * d) - 1) < 0.02
    assert abs(float(x.var()) / (k * r * r * d) - 1) > 0.9


def test_a_gamma_step_of_length_zero_is_the_identity_and_steps_add_up():
    r, k = torch.full((2, 200_000), 40.0, dtype=D), torch.full((2, 200_000), 6.0, dtype=D)
    one = inc.gamma_step(r, k, T([0.0], [0.05]), Noise(1))
    assert (one.dW[0] == 0).all() and (one.dW[1] > 0).all()
    two = sum(inc.gamma_step(r, k, 0.025, Noise(2, half=i)).dW for i in range(2))[0]
    q = torch.tensor([0.1, 0.5, 0.9], dtype=D)
    assert torch.allclose(torch.quantile(two, q), torch.quantile(one.dW[1], q), rtol=0.03)


def test_small_shapes_stay_exact_and_lost_draws_are_counted():
    r, k = torch.full((1, 100_000), 1.0, dtype=D), torch.full((1, 100_000), 50.0, dtype=D)  # shape 0.001
    s = inc.gamma_step(r, k, 0.05, Noise(1))
    assert abs(float(s.dW.mean()) - 0.05) < 4 * math.sqrt(50 * 0.05 / 1e5) and s.dW.min() >= 0
    assert s.underflow == int((s.dW == 0).sum()) > 0  # nothing is lifted to a floor
    log_y = inc.log_gamma_draw(Noise(4), torch.full((200_000,), 0.001, dtype=D))
    assert torch.isfinite(log_y).all()  # the logarithm itself is never lost


def test_the_gamma_density_is_that_of_the_draws_and_the_gradient_of_the_moments_is_analytic():
    from scipy.stats import gamma
    r, k, d = 30.0, 4.0, 0.05
    x = np.array([0.1, 1.0, 3.0])
    mine = inc.gamma_log_density(torch.tensor(x), T(r), T(k), d).numpy()
    assert np.allclose(mine, gamma.logpdf(x, r * d / k, scale=k), atol=1e-10)
    a, b = T(r).requires_grad_(), T(k).requires_grad_()
    y = inc.gamma_step(a.expand(1, 400_000), b.expand(1, 400_000), d, Noise(3)).dW
    g = torch.autograd.grad(y.mean(), (a, b), retain_graph=True)
    assert abs(float(g[0]) - d) < 0.01 * d and abs(float(g[1])) < 2e-3  # d mean / d r = d, d mean / d kappa = 0
    g = torch.autograd.grad((y ** 2).mean(), (a, b))
    assert abs(float(g[0]) / (2 * r * d * d + k * d) - 1) < 0.03 and abs(float(g[1]) / (r * d) - 1) < 0.03
    with pytest.raises(ArithmeticError):
        inc.gamma_step(T(0.0)[None], T(1.0)[None], d, Noise(1))


def test_the_positive_flow_has_the_density_of_the_specification():
    """log p(x) = log phi(e) - log |T'| - log(d r_ref) - log sigma(y); it integrates to one and has the mean of the quadrature."""
    rw, scale = raw(2)[0, 0], 0.05 * 60
    eps = torch.randn(1000, dtype=D, generator=torch.Generator().manual_seed(1))
    x, lp = inc.positive_flow(eps, rw.expand(1000, -1), scale)
    assert (x > 0).all() and torch.allclose(lp, inc.positive_flow_density(x, rw.expand(1000, -1), scale), atol=1e-7)
    e = torch.linspace(-9, 9, 200_001, dtype=D)
    x, lp = inc.positive_flow(e, rw.expand(len(e), -1), scale)
    assert abs(float(torch.trapezoid(torch.exp(lp), x)) - 1) < 1e-4
    mean = float(torch.trapezoid(torch.exp(lp) * x, x))
    q32, q64 = (scale * float(inc.expected_softplus(rw, n)) for n in (32, 64))
    assert abs(q32 / mean - 1) < 0.01 and abs(q64 / mean - 1) < 1e-3


def test_the_implied_rate_with_32_nodes_agrees_with_64():
    r = 0.7 * torch.randn(500, NUMBERS, dtype=D, generator=torch.Generator().manual_seed(5))
    a, b, h = inc.expected_softplus(r, 32), inc.expected_softplus(r, 64), inc.expected_softplus(r, 32, "hermite")
    off = lambda v: (v - b).abs() / b
    assert off(a).max() < 0.03 and off(a).median() < 1e-3
    assert off(h).max() > 3 * off(a).max()  # why the nodes sit between the knots
    assert torch.allclose(inc.expected_softplus(torch.zeros(1, NUMBERS, dtype=D), 64), inc.expected_softplus(torch.zeros(1, NUMBERS, dtype=D), 64, "hermite"), rtol=1e-5)


def test_jumps_add_a_compound_poisson_part_with_the_right_moments():
    P, r, lam, d, ref = 200_000, 50.0, 6.0, 0.05, 4.0
    rw = raw(3, 0.5).expand(1, P, NUMBERS)
    f = lambda **k: inc.jump_step(torch.full((1, P), r, dtype=D), torch.full((1, P), lam, dtype=D), rw, ref, d, Noise(1), **k)
    s = f()
    assert abs(float(s.count.double().mean()) - lam * d) < 4 * math.sqrt(lam * d / P) and abs(float(s.count.double().var()) - lam * d) < 0.02
    mean = ref * float(inc.expected_softplus(rw[0, 0], 64))
    assert abs(float(s.dW.mean()) - (r * d + lam * d * mean)) < 0.03
    assert (s.dW >= r * d - 1e-12).all() and torch.allclose(s.sizes.sum(-1) + r * d, s.dW)
    there = s.times < math.inf
    assert torch.equal(there.sum(-1), s.count) and (s.times[there] <= d).all() and (s.times.diff(dim=-1).nan_to_num() >= 0).all()
    off = f(on=False)
    assert torch.equal(off.dW, torch.full((1, P), r * d, dtype=D)) and off.count.sum() == 0


def test_counts_are_poisson_to_the_last_one():
    from scipy.stats import poisson
    n = inc.poisson(Noise(1), torch.full((500_000,), 2.5, dtype=D))
    k = np.arange(10)
    assert np.abs(np.bincount(n.numpy(), minlength=10)[:10] / 5e5 - poisson.pmf(k, 2.5)).max() < 3e-3
    assert np.allclose(inc.log_poisson(torch.tensor(k), torch.full((10,), 2.5, dtype=D)).numpy(), poisson.logpmf(k, 2.5))
    with pytest.raises(ArithmeticError):
        inc.poisson(Noise(1), T(60.0))

    class Last:
        """The largest uniform number there is. The summed distribution can stay a bit below it, and 401 jumps were counted then."""
        def uniform(self, shape):
            return torch.full(shape, 1 - 2.0 ** -53, dtype=D)
    mean = torch.logspace(-4, 1.6, 2000, dtype=D)
    n = inc.poisson(Last(), mean)
    assert poisson.sf(n.numpy() - 1, mean.numpy()).min() > 1e-18 and n[0] <= 5 and n[-1] > 90


def test_the_first_passage_is_exact_between_and_at_jumps():
    """Against a path on a very fine grid."""
    P, d = 4000, 0.05
    W = 100 + 12 * torch.rand(1, P, dtype=D, generator=torch.Generator().manual_seed(1))
    r = 20 + 100 * torch.rand(1, P, dtype=D, generator=torch.Generator().manual_seed(2))
    s = inc.jump_step(r, torch.full((1, P), 30.0, dtype=D), raw(4, 0.5).expand(1, P, NUMBERS), 2.0, d, Noise(1))
    t = inc.first_passage(W, r, d, s, 110.0)
    grid = torch.linspace(0, d, 5001, dtype=D)
    path = inc.at_offsets(W, r, d, s, grid)
    assert (path.diff(dim=-1) >= 0).all() and torch.allclose(path[..., -1], W + s.dW)
    up = path >= 110
    want = torch.where(up.any(-1), grid[up.to(torch.uint8).argmax(-1)], torch.full_like(W, math.inf))
    hit = torch.isfinite(want)
    assert torch.equal(hit, torch.isfinite(t)) and 0 < hit.double().mean() < 1
    assert (want - t)[hit].min() >= -1e-12 and (want - t)[hit].max() <= d / 5000 + 1e-12
    assert (t[W >= 110] == 0).all()


def test_one_step_agrees_with_event_driven_thinning_when_the_intensity_depends_on_the_wear():
    """Frozen intensity per step against the reference with a declared bound: the difference falls with the step."""
    P, D0, r = 60_000, 0.2, torch.full((1, 60_000), 60.0, dtype=D)
    lam = lambda W: 2 + 0.25 * (W - 50).clamp(0, 40)
    rw = raw(6, 0.3).expand(1, P, NUMBERS)
    size = lambda W, e: 5.0 * torch.nn.functional.softplus(inc.spline(e, rw)[0])
    W0 = torch.full((1, P), 50.0, dtype=D)
    ref, n, over = inc.thinned(lam, size, 12.0, D0, W0, r, Noise(1))
    assert over == 0 and (n > 0).any()

    def steps(k):
        W, c = W0, 0
        for i in range(k):
            s = inc.jump_step(r, lam(W), rw, 5.0, D0 / k, Noise(2, k=k, i=i))
            W, c = W + s.dW, c + s.count
        return W, c
    coarse, fine = steps(1), steps(16)
    m = float(n.double().mean())
    se = math.sqrt(2 * float(n.double().var()) / P)
    assert abs(float(fine[1].double().mean()) - m) < 4 * se + 0.03 * m
    assert m - float(coarse[1].double().mean()) > 8 * se  # one long step misses the rise of the intensity
    assert abs(float(fine[0].mean()) - float(ref.mean())) < 0.3
    assert inc.thinned(lam, size, 1.0, D0, W0, r, Noise(1))[2] > 0  # a bound that does not hold is reported


@pytest.mark.parametrize("law", ["gamma", "flow", "jumps"])
def test_a_tilted_law_carries_the_exact_ratio_of_its_densities(law):
    """E_q[p / q] = 1 and E_q[p / q f] = E_p[f], for the value and for its mean."""
    P = 400_000
    one = torch.ones(1, P, dtype=D)
    rw = raw(7, 0.5).expand(1, P, NUMBERS)
    free = Noise(9).uniform((1, P)) < 0.1
    tilt = inc.Tilt(0.4 * one, 0.3 * one, free)
    run = dict(gamma=lambda t, n: inc.gamma_step(40 * one, 5 * one, 0.05, n, t), flow=lambda t, n: inc.flow_step(rw, 0.05, 60.0, n, tilt=t),
               jumps=lambda t, n: inc.jump_step(40 * one, 4 * one, rw, 5.0, 0.05, n, t))[law]
    s, plain = run(tilt, Noise(1)), run(None, Noise(2))
    w = torch.exp(s.log_p - torch.logaddexp(math.log(0.9) + s.log_q, math.log(0.1) + s.log_p))
    assert abs(float(w.mean()) - 1) < 0.01
    for f in (lambda x: x, lambda x: (x > 3).double()):
        assert abs(float((w * f(s.dW)).mean()) - float(f(plain.dW).mean())) < 0.02 * max(1, float(f(plain.dW).mean()))
    assert abs(float(s.dW.mean()) - float(plain.dW.mean())) > 0.05  # the tilt does something


def test_the_score_function_term_agrees_with_enumeration():
    """d/dlambda E[cost(N)] for a small mean: the sum over all counts against log-probability weighting with a baseline."""
    from wp12_research.v4.objectives import score_function
    lam = T(8.0).requires_grad_()
    cost = lambda n: (n - 1.0) ** 2 + 2 * n
    k = torch.arange(60)
    exact = torch.autograd.grad((torch.exp(inc.log_poisson(k, lam.expand(60) * 0.05)) * cost(k)).sum(), lam)[0]
    n = inc.poisson(Noise(1), torch.full((400_000,), 0.4, dtype=D))
    c = cost(n)
    est = torch.autograd.grad(score_function(c, inc.log_poisson(n, lam.expand(len(n)) * 0.05), c.mean()).mean(), lam)[0]
    assert abs(float(est / exact) - 1) < 0.03


def test_counts_at_once_are_those_of_one_jump_after_another():
    """The sums of all counts together against the loop that they replaced, for means from zero to fifty."""
    def one_by_one(u, mean):
        p = torch.exp(-mean)
        total, count, k = p, torch.zeros_like(mean), 0
        while bool((u > total).any()) and k <= 400:
            k += 1
            p = p * mean / k
            count = count + ((u > total) & ((k <= mean) | (p > 1e-17)))
            total = total + p
        return count.long()
    for top in (0.02, 1.0, 50.0):
        mean = torch.linspace(0, top, 4000, dtype=D).repeat(10)
        assert torch.equal(inc.poisson(Noise(4), mean), one_by_one(Noise(4).uniform(mean.shape), mean))
    assert torch.equal(inc.poisson(Noise(4), torch.zeros(5, dtype=D)), torch.zeros(5, dtype=torch.long))
