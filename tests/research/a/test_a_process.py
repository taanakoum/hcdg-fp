import math

import numpy as np
import pytest
import torch
from scipy import stats

from wp10_hcdg import dynamics
from wp12_research.path_scores import change_covariance, energy, graded_changes, rounding_log_mass
from wp12_research.process import Noise, NumericsError, ProcessSpec, State, WearProcess, rollout, substeps

N = Noise(17, test="process")


def state(n, W=20.0, u=0.0, v=0.0, rows=1):
    f = lambda x: torch.full((rows, n), float(x), dtype=torch.float64)
    return State(f(W), f(u), f(v))


def process(kind="neural", **kw):
    more = {k: kw.pop(k) for k in ("mu", "sigma_u", "w0_mean", "w0_sd", "sigma_v") if k in kw}
    torch.manual_seed(3)
    p = WearProcess(ProcessSpec(kind, **kw), **more)
    if kind == "neural":
        with torch.no_grad():
            p.drift[-1].weight.mul_(100)
    return p.requires_grad_(False)


def test_the_increment_has_the_registered_mean_and_variance():
    p = process("static", kappa=0.2, mu=math.log(30))
    y = p.step(state(400_000), torch.zeros(1, 1, dtype=torch.float64), 0.5, N.at(t="moments"))
    g = (y.W - 20.0)[0]
    assert abs(float(g.mean()) - 15.0) < 0.05
    assert abs(float(g.var()) - 0.2 * 30 ** 2 * 0.5) < 1.0  # kappa r^2 dLambda: the second argument is a scale, not torch's rate


def test_the_other_dispersion_is_a_separate_law():
    p = process("static", kappa=2.0, dispersion="mean", mu=math.log(30))
    g = (p.step(state(400_000), torch.zeros(1, 1, dtype=torch.float64), 0.5, N.at(t="mean")).W - 20.0)[0]
    assert abs(float(g.mean()) - 15) < 0.05 and abs(float(g.var()) - 2.0 * 15) < 0.4


@pytest.mark.parametrize("kind", ["static", "ou", "neural"])
def test_no_cutting_time_means_no_change(kind):
    p, x = process(kind), state(8, rows=2, v=0.3)
    y = p.step(x, torch.ones(2, 1, dtype=torch.float64), torch.tensor([[0.0], [0.1]], dtype=torch.float64), N.at(t=kind))
    assert torch.equal(y.W[0], x.W[0]) and torch.equal(y.v[0], x.v[0]) and bool((y.W[1] > x.W[1]).all())
    assert p.step(x, 1.0, torch.zeros(2, 1, dtype=torch.float64), N) is x
    assert rollout(p, x, torch.ones(2, 1, dtype=torch.float64), [torch.ones(2, 1, dtype=torch.float64)], N)[0][0] is x


def test_wear_never_falls_and_time_never_runs_back():
    p = process()
    states = rollout(p, state(500), torch.zeros(1, 1, dtype=torch.float64), [torch.full((1, 1), e, dtype=torch.float64) for e in (0.1, 0.4, 0.4, 1.3)], N.at(t="path"))
    W = torch.stack([y.W for y, _ in states])
    assert bool((W[1:] >= W[:-1]).all()) and torch.equal(W[1], W[2])
    with pytest.raises(NumericsError):
        rollout(p, state(5), torch.ones(1, 1, dtype=torch.float64), [torch.zeros(1, 1, dtype=torch.float64)], N)
    with pytest.raises(NumericsError):
        substeps(-0.1, 0.05)


@pytest.mark.parametrize("c", [1.0, 1.5])
def test_without_transient_parts_it_is_the_process_of_the_earlier_steps(c):
    """Same law as wp10_hcdg.dynamics for one tool: same first two moments and the same distribution function, on a nonlinear clock too."""
    kappa, rate = 0.1, 40.0
    p = process("ou", kappa=kappa, clock=c, mu=math.log(rate))
    p.raw_sigma_v.fill_(-60.0)  # sigma_v = 1e-6
    y = rollout(p, state(200_000), torch.full((1, 1), 0.5, dtype=torch.float64), [torch.full((1, 1), 1.7, dtype=torch.float64)], N.at(t="static", c=c))[0][0]
    shape = float(dynamics.clock(1.7, c) - dynamics.clock(0.5, c)) / kappa
    law = stats.gamma(shape, loc=20, scale=kappa * rate)
    x = np.quantile(y.W.numpy(), [0.05, 0.25, 0.5, 0.75, 0.95])
    assert np.abs(law.cdf(x) - [0.05, 0.25, 0.5, 0.75, 0.95]).max() < 0.005
    g = dynamics.grid(c, spacing=0.5, top=400)
    k = int(np.argmin(np.abs(g.rate - rate)))
    start = np.zeros((len(g.rate), len(g.wear)))
    start[:, int(np.argmin(np.abs(g.wear - 20)))] = 1.0
    old = dynamics.transitions([500, 1700], dynamics.Process(c, kappa), g)[1].forward(start)[k]
    grid_law = stats.gamma(shape, loc=20, scale=kappa * g.rate[k])
    assert abs(np.interp(60, g.wear, np.cumsum(old)) - grid_law.cdf(60)) < 0.02


def test_ornstein_uhlenbeck_step_is_exact_and_has_its_limits():
    p = process("ou", relaxation=2.0, sigma_v=0.3)
    x = state(1, v=0.4)
    m1, s1 = p.ou(x.W, x.v, 0.3)
    m2, s2 = p.ou(x.W, m1, 0.5)
    m, s = p.ou(x.W, x.v, 0.8)
    assert torch.allclose(m, m2) and torch.allclose(s ** 2, s2 ** 2 + (math.exp(-2 * 0.5) * s1) ** 2)
    slow, tiny = process("ou", relaxation=0.0, sigma_v=0.3), process("ou", relaxation=1e-9, sigma_v=0.3)
    assert torch.allclose(slow.ou(x.W, x.v, 0.7)[1], tiny.ou(x.W, x.v, 0.7)[1], atol=1e-8)
    assert abs(float(slow.ou(x.W, x.v, 0.7)[1]) - 0.3 * math.sqrt(0.7)) < 1e-6


def test_the_neural_equilibrium_is_bounded_and_zero_at_the_reference():
    p = process(reference_wear=20.0)
    W = torch.linspace(0, 400, 200, dtype=torch.float64)[None]
    f = p.equilibrium(W)
    assert float(f.abs().max()) < 1 and float(f.abs().max()) > 0.01
    assert float(p.equilibrium(torch.full((1, 1), 20.0, dtype=torch.float64))) == 0


def test_the_unused_tool_starts_from_a_normal_law_cut_at_zero():
    p = process("static", w0_mean=5.0, w0_sd=6.0)
    u = (torch.arange(50_000, dtype=torch.float64)[None] + 0.5) / 50_000
    W = p.initial(u, torch.zeros(1, 1, dtype=torch.float64)).W.numpy()[0]
    law = stats.truncnorm(-5 / 6, np.inf, loc=5, scale=6)
    assert W.min() >= 0 and abs(W.mean() - law.mean()) < 0.01 and abs(W.std() - law.std()) < 0.01


def test_analytic_last_increment_equals_simulation_and_has_a_gradient():
    p = process("static", kappa=0.1, mu=math.log(60)).requires_grad_(True)
    s, x = torch.zeros(1, 1, dtype=torch.float64), state(400_000, W=60)
    exact = p.below(state(1, W=60), s, 0.8, 110.0)
    drawn = (p.step(x, s, 0.8, N.at(t="below")).W < 110).double().mean()
    assert abs(float(exact) - float(drawn)) < 0.003
    exact.sum().backward()
    h = 1e-5
    q = [float(process("static", kappa=0.1, mu=math.log(60) + d).below(state(1, W=60), s, 0.8, 110.0)) for d in (h, -h)]
    assert abs(float(p.mu.grad) - (q[0] - q[1]) / (2 * h)) < 1e-6
    assert float(p.below(state(1, W=120), s, 0.8, 110.0)) == 0 and float(p.below(state(1, W=60), s, 0.0, 110.0)) == 1


def test_streams_depend_on_names_and_not_on_order():
    a, b = Noise(17, tool="T1"), Noise(17, tool="T1")
    b.at(position=9).normal((5,))
    assert torch.equal(a.at(position=3).normal((5,)), b.at(position=3).normal((5,)))
    assert not torch.equal(a.at(position=3).normal((5,)), a.at(position=4).normal((5,)))


def test_energy_score_equals_the_shared_one_and_handles_missing_horizons():
    from p14_common import metrics
    x = N.at(t="energy").normal((3, 40, 3)) * 10
    y = torch.tensor([[1.0, 2, 3], [0, 0, 0], [5, 5, 5]], dtype=torch.float64)
    ok = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0]], dtype=torch.bool)
    scale = torch.tensor([5.0, 10, 20], dtype=torch.float64)
    ours = energy(x, y, ok, scale)
    for i in range(3):
        assert abs(float(ours[i]) - metrics.energy_score(x[i].numpy(), y[i].numpy(), ok[i].numpy(), scale.numpy())) < 1e-10
    with pytest.raises(NumericsError):
        energy(x, y, torch.zeros_like(ok), scale)


def test_the_shared_reading_at_the_start_correlates_the_changes_once():
    assert torch.equal(change_covariance([1, 2], 3), torch.tensor([[10.0, 9], [9, 13]], dtype=torch.float64))
    start = torch.full((1, 200_000), 50.0, dtype=torch.float64)
    future = torch.stack([start, start], dim=-1)
    free = graded_changes(start, future, 3.0, math.inf, N.at(t="free"))[0]
    known = graded_changes(start, future, 3.0, math.inf, N.at(t="known"), anchor=torch.tensor([50.0], dtype=torch.float64))[0]
    assert np.allclose(np.cov(free.numpy().T), [[18, 9], [9, 18]], atol=0.2)
    assert np.allclose(np.cov(known.numpy().T), [[9, 0], [0, 9]], atol=0.2)  # a known anchor adds no second error


def test_a_rounded_reading_is_scored_by_the_mass_of_its_interval():
    grid = np.arange(-2000, 2001, 10.0)
    assert abs(np.exp(rounding_log_mass(3.0, 8.0, 5.0, grid, 10.0)).sum() - 1) < 1e-6
