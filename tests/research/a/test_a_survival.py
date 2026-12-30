import math

import numpy as np
import pytest
import torch
from scipy import stats

from wp12_research import resolution
from wp12_research.process import Noise, ProcessSpec, State, WearProcess, rollout
from wp12_research.survival import EDGES, EndpointBridge, at_floor, crossings, interval_nll, rao_blackwell, summary, survival_from_hits

D = torch.float64
N = Noise(17, test="survival")
ZERO = torch.zeros(1, 1, dtype=D)


def state(n, W=60.0):
    f = lambda x: torch.full((1, n), float(x), dtype=D)
    return State(f(W), f(0), f(0))


@pytest.fixture(scope="module")
def static():
    return WearProcess(ProcessSpec("static", kappa=0.1), mu=math.log(50)).requires_grad_(False)


@pytest.fixture(scope="module")
def neural():
    torch.manual_seed(2)
    p = WearProcess(ProcessSpec("neural", kappa=0.1), mu=math.log(50), sigma_v=0.4).requires_grad_(False)
    p.drift[-1].weight.mul_(60)
    return p


def analytic(t, W=60.0, limit=110.0):
    return stats.gamma(np.maximum(t, 1e-9) / 0.1, scale=0.1 * 50).cdf(limit - W)


def test_static_survival_equals_the_analytic_law(static):
    t = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.5])
    smooth = rao_blackwell(static, state(20_000), ZERO, torch.tensor(t[1:]), N.at(t="rb"))[0, 0]
    assert np.abs(smooth.numpy() - analytic(t[1:])).max() < 0.01
    low, high = crossings(static, state(20_000), ZERO, 3.0, N.at(t="hits"))
    s = survival_from_hits(low[0], high[0], 1000 * t)[0].numpy()
    assert np.abs(s - np.where(t > 0, analytic(t), 1)).max() < 0.02


def test_risk_is_ordered_over_time_and_over_limits(neural):
    limits = (90.0, 110.0, 130.0)
    s = rao_blackwell(neural, state(64), ZERO, torch.linspace(0.1, 3, 20, dtype=D), N.at(t="order"), limits)[0]
    assert bool((s[:, 1:] <= s[:, :-1]).all()) and bool((s[1:] >= s[:-1]).all())
    low, high = crossings(neural, state(500), ZERO, 3.0, N.at(t="order"), limits)
    assert bool((low[1:] >= low[:-1]).all()) and bool((high >= low).all())


def test_smooth_and_counted_crossings_agree_for_the_neural_process(neural):
    t = torch.tensor([0.3, 0.6, 1.0, 1.5], dtype=D)
    a = rao_blackwell(neural, state(20_000), ZERO, t, N.at(t="a"))[0, 0].numpy()
    low, high = crossings(neural, state(20_000), ZERO, 1.6, N.at(t="b"))
    assert np.abs(a - survival_from_hits(low[0], high[0], 1000 * t.numpy())[0].numpy()).max() < 0.02


def test_the_smooth_survival_has_the_right_slope(neural):
    def value(shift, grad=False):
        p = WearProcess(neural.spec, mu=math.log(50) + shift, sigma_v=0.4)
        p.drift.load_state_dict(neural.drift.state_dict())
        p.requires_grad_(grad)
        s = rao_blackwell(p, state(400), ZERO, torch.tensor([0.5, 1.0], dtype=D), N.at(t="slope"))[0, 0]
        return p, s[1]
    p, s = value(0.0, True)
    s.backward()
    h = 1e-6  # a path that ends close to the limit makes larger steps inexact
    assert abs(float(p.mu.grad) - float(value(h)[1] - value(-h)[1]) / (2 * h)) < 1e-5


def test_a_passed_limit_is_a_mass_at_zero_and_an_unreached_one_stays_open(static):
    x = State(torch.tensor([[120.0, 60.0]], dtype=D), torch.zeros(1, 2, dtype=D), torch.zeros(1, 2, dtype=D))
    low, high = crossings(static, x, ZERO, 0.05, N.at(t="mass"))
    assert low[0, 0].tolist() == [0.0, math.inf] and float(high[0, 0, 0]) == 0
    s = survival_from_hits(low[0], high[0])[0].numpy()
    out = summary(s)
    assert out["crossed"] == 0.5 and out["tail"] == 0.5 and out["mean"] is None and out["median"] == 0.0 and out["q95"] is None
    assert out["risk_0"] <= out["risk_300"] <= out["risk_600"]


def test_event_probabilities_and_censoring():
    s = torch.tensor([[1.0, 0.7, 0.4, 0.1]] * 2, dtype=D)
    v = interval_nll(s, torch.tensor([1, 2]), torch.tensor([1, 0]))
    assert torch.allclose(v, -torch.log(torch.tensor([0.3, 0.4], dtype=D)))


def test_a_rare_event_keeps_its_gradient_and_only_an_impossible_one_reaches_the_floor():
    rare = torch.tensor([[1.0, 0.7 + 1e-9, 0.7]], dtype=D, requires_grad=True)
    v = interval_nll(rare, torch.tensor([1]), torch.tensor([1]))
    v.sum().backward()
    assert v.item() == pytest.approx(-math.log(1e-9), abs=1e-6) and rare.grad[0, 1] < 0 < rare.grad[0, 2] and at_floor(v) == 0
    never = torch.tensor([[1.0, 0.7, 0.7]], dtype=D, requires_grad=True)
    v = interval_nll(never, torch.tensor([1]), torch.tensor([1]))
    v.sum().backward()
    assert v.item() == pytest.approx(-math.log(1e-12)) and at_floor(v) == 1 and torch.isfinite(never.grad).all()


def test_summary_of_a_known_law():
    t = EDGES / 1000
    out = summary(stats.expon(scale=1.0).sf(t))
    assert abs(out["restricted_mean"] - 1000) < 2 and abs(out["median"] - 1000 * math.log(2)) < 1 and abs(out["risk_300"] - (1 - math.exp(-0.3))) < 1e-6


def test_the_endpoint_bridge_is_monotone_and_learns_a_shifted_endpoint():
    rng = np.random.default_rng(0)
    scale = rng.uniform(600, 3000, 300)
    S = np.exp(-(EDGES[None] / scale[:, None]) ** 2)
    y = 0.7 * scale * rng.weibull(2, 300)
    b = EndpointBridge().fit(S, y, np.full(300, 1 / 300))
    T = b(torch.tensor(S)).detach().numpy()
    assert (np.diff(T, axis=1) <= 0).all()
    k = np.searchsorted(EDGES, y, side="right") - 1
    before, after = (np.log(np.maximum(s[np.arange(300), k] - s[np.arange(300), k + 1], 1e-9)).mean() for s in (S, T))
    assert after > before + 0.1


def test_substeps_converge_and_partitions_agree(neural):
    x, d = state(1, 40.0), torch.tensor([[0.8]], dtype=D)
    gap = [resolution.compare(neural, resolution.fixed_substeps(neural, n), x, ZERO, d, N.at(t="mesh"), (60, 80, 110), 40_000)["probability"] for n in (1, 4, 16)]
    assert gap[2] < 0.01 and gap[2] <= gap[0] + 0.005
    end = d
    direct = rollout(neural, state(60_000, 40.0), ZERO, [end], N.at(t="direct"))[0][0].W
    split = rollout(neural, state(60_000, 40.0), ZERO, [0.37 * end, end], N.at(t="split"))[1][0].W
    assert stats.ks_2samp(direct[0].numpy(), split[0].numpy()).statistic < 0.012


def test_the_coarse_operator_learns_without_touching_the_physics(neural):
    torch.manual_seed(0)
    op = resolution.CoarseOperator()
    before = {k: v.clone() for k, v in neural.state_dict().items()}
    x = state(16)
    assert torch.equal(op(neural, x, ZERO, 0.0, N).W, x.W)
    assert bool((op(neural, x, ZERO, 0.4, N).W > x.W).all())
    loss = resolution.train(neural, op, N.at(t="op"), steps=60, rows=32, paths=32, lr=1e-3)
    assert np.mean(loss[-10:]) < 0.9 * np.mean(loss[:5])
    assert all(torch.equal(v, before[k]) for k, v in neural.state_dict().items())
    assert all(p.grad is None for p in neural.parameters())


def test_durations_left_out_of_the_training_are_left_out():
    a, b = resolution.BAND
    d = resolution.starts(WearProcess(ProcessSpec("static")), 4000, N.at(t="band"), 0.8, (a, b))[2].numpy()
    assert not ((d > a) & (d < b)).any() and 0.02 <= d.min() < 0.05 and 0.75 < d.max() <= 0.8
    assert stats.kstest(np.where(d < a, d, d - (b - a))[:, 0], stats.uniform(0.02, 0.58).cdf).pvalue > 0.01  # even over what is left
    for k in ("left_out",):
        assert all(a < v < b for v in resolution.DURATIONS[k])
    assert all(not a <= v <= b and v <= 0.8 for v in resolution.DURATIONS["trained"]) and min(resolution.DURATIONS["longer"]) > 0.8


def test_the_study_finds_a_method_that_is_wrong_and_one_that_depends_on_the_partition(neural):
    """A step that loses wear, and more of it over a long duration, must fail; the many short steps must pass and agree over unequal parts."""
    class Short(torch.nn.Module):
        def forward(self, process, x, s, d, noise, C=None):
            y = resolution.fixed_substeps(process, 8)(x, s, d, noise)
            return y.__class__(x.W + 0.9 * (y.W - x.W) - 2.0 * (d > 0.3), y.u, y.v, y.b)
    out = resolution.study(neural, Short(), N.at(t="study"), (60, 110), rows=2, paths=30_000, durations=dict(trained=(0.4,), left_out=(0.45,)), splits=(0.4,), substeps=(1, 8))
    good, bad = out["methods"]["8 substeps"], out["methods"]["learned long step"]
    for kind in ("trained", "left_out"):
        assert good[kind]["accepted"] and not bad[kind]["accepted"]
        assert max(bad[kind]["quantiles_um"]) > 2 * max(good[kind]["quantiles_um"])
        assert max(bad[kind]["partition_quantiles_um"]) > max(good[kind]["partition_quantiles_um"])
        assert out["noise_floor"][kind]["probability"] < 0.015
