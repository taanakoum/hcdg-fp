"""Parts II.1 to II.5 of the V4 plan on the arms that the campaign builds: sizes, formulas, bounds. Numbers and formulas come from the wording of the
plan (line numbers of Project14_A_V4_Neural_Generative_Degradation_Dynamics.md in every test), and are written out here a second time."""

import math

import pytest
import torch
from plan_kit import D, SCALES, built, campaign, particles, proves, silu_between, widths
from scipy import stats
from torch.nn import functional as F
from wp12_research.process import Noise
from wp12_research.v4 import dynamics, increments, posterior, splines, state


@pytest.fixture(scope="module")
def main():
    return built("a43")


def step(m, x, ctx, d, xi, k=None):
    N, P = x.shape
    return m.dynamics.step(x, ctx, torch.full((N, 1), 0.4, dtype=D), torch.full((N, 1), d, dtype=D), Noise(1), dynamics.Choice(k=x.k if k is None else k, xi=xi))


# sizes

@proves("II2-05", "II2-06", "II3-01", "II3-05", "II3-07", "II4-09", "II4-10", "II2-18", "II2-19")
def test_the_heads_of_the_dynamics_have_the_widths_of_the_plan(main):
    d = main.dynamics
    want = {"drift": [193, 256, 256, 128, 64], "spread": [193, 128, 128, 512], "rate": [193, 128, 1], "generator": [193, 128, 4], "intensity": [193, 128, 1], "increment": [193, 128, 128, 23]}  # 105, 111, 113, 147, 133
    for name, w in want.items():
        assert widths(getattr(d, name)) == w and silu_between(getattr(d, name)), name  # 95: SiLU after every hidden layer, last linear
    assert widths(d.memory.drift) == [193, 128, 128, 32] and silu_between(d.memory.drift)  # 101
    assert 1 + 64 + 32 + 16 + 16 + 64 == 193 and tuple(d.regime.weight.shape) == (4, 16)  # 95
    assert torch.equal(built("a43", moved=0).dynamics.memory.decay, torch.zeros(32, dtype=D))  # 101: d initialized at zero


@proves("II2-04", "II2-07", "II2-08", "II2-11")
def test_context_start_and_individual_effect_have_the_widths_of_the_plan(main):
    d = main.dynamics
    assert widths(d.context.net)[1:] == [128, 64] and silu_between(d.context.net)  # 95: Linear(input,128), SiLU, Linear(128,64)
    assert widths(d.prior.e0) == [64, 128, 32]  # 95: 64-128-32 for mean and log SD
    assert widths(main.proposal.start.encoder.net) == [128, 128, 64, 32]  # 95
    assert widths(d.prior.k0) == [64, 64, 4]  # 97
    two = built("a43", contexts=3).dynamics.context.net
    assert widths(two)[0] >= 6  # 95: standardized operating values and their missing bits


@proves("II2-10")
def test_the_support_adapter_scales_and_shifts_and_starts_as_the_identity():
    m = built("support_adapter", moved=0)
    a = m.dynamics.adapter
    assert widths(a.net) == [128, 128, 128]  # 95
    x, ctx = particles(m)
    before = m.dynamics.heads(x, ctx).drift
    m.dynamics.adapt(torch.randn(3, 128, dtype=D))
    assert torch.equal(m.dynamics.heads(x, ctx).drift, before)  # residual starts at zero
    with torch.no_grad():
        a.net[-1].bias.add_(0.5)
    m.dynamics.adapt(torch.randn(3, 128, dtype=D))
    moved = m.dynamics.heads(x, ctx).drift
    assert not torch.allclose(moved, before)
    m.dynamics.adapt(None)
    assert torch.equal(m.dynamics.heads(x, ctx).drift, before)  # no support means identity


@proves("II5-01", "II5-02", "II5-03", "II4-05")
def test_both_flows_have_six_blocks_eight_bins_and_the_coordinates_of_the_plan(main):
    p = main.proposal
    assert p.start.flow.size == 81 and len(p.start.flow.blocks) == 6 and len(p.path.flow.blocks) == 6  # 151, 153
    for b in p.start.flow.blocks:
        assert widths(b.net)[1:3] == [256, 256] and widths(b.net)[-1] == 23 * len(b.moved)  # hidden width 256 twice; 133: 23 values
        assert widths(b.net)[0] == len(b.still) + 128 + 64 + 16  # 128 history, 64 context and k as its embedding
    for a, b in zip(p.start.flow.blocks, p.start.flow.blocks[1:]):
        assert not set(a.moved.tolist()) & set(b.moved.tolist()) and (a.moved.diff() > 0).all() != (b.moved.diff() > 0).all()  # alternating, order reversed
    assert p.path.flow.size == 12 and built("no_memory").proposal.path.flow.size == 8 and built("steady_memory").proposal.path.flow.size == 8  # 153: 8 or 12
    assert widths(p.start.k)[-1] == 4


@proves("II5-08")
def test_the_mixture_reads_321_numbers_and_gives_five_components(main):
    e = main.emission
    assert (e.kind, e.components) == ("mixture", 5)
    n = e.size
    assert widths(e.net) == [321, 128, 128, 5 * (1 + 2 * n + 2 * n)] and silu_between(e.net)  # 155
    x, ctx = particles(main)
    log_w, mean, sd, U = e.parameters_at(main.dynamics.features(x, ctx), torch.randn(2, 128, dtype=D))
    assert log_w.shape[-1] == 5 and mean.shape[-1] == sd.shape[-1] == n and U.shape[-2:] == (n, 2) and bool((sd > 0).all())
    assert torch.allclose(log_w.exp().sum(-1), torch.ones(2, 5, dtype=D))


@proves("II2-20", "II2-22")
def test_the_two_other_guides_are_the_ones_of_the_plan():
    m = built("cde_guide").history.other
    assert widths(m.squeeze) == [128, 32] and widths(m.field) == [128, 128, 4352] and 4352 == 128 * 34 and m.substeps == 4  # 101
    g = built("grud_guide").history.other
    assert any(isinstance(v, (torch.nn.GRUCell, torch.nn.GRU)) for v in g.modules())


# formulas

@proves("II3-02", "II3-03", "II3-04", "II2-18", "II2-19", "II3-01")
def test_one_step_is_the_equation_of_the_plan(main):
    m, (x, ctx), d = main, particles(main), 0.05
    xi = torch.randn(2, 5, 12, dtype=D, generator=torch.Generator().manual_seed(1))
    out = step(m, x, ctx, d, xi)
    b = torch.cat([x.W / SCALES.wear, x.z, x.m, x.e, m.dynamics.regime.weight[x.k], ctx[:, None].expand(2, 5, 64)], -1)  # 95
    f = 3 * torch.tanh(m.dynamics.drift(b)) - 0.1 * x.z  # 105
    G = 0.5 * torch.tanh(m.dynamics.spread(b)).reshape(2, 5, 64, 8) / math.sqrt(8)
    assert torch.allclose(out.x.z, x.z + f * d + math.sqrt(d) * torch.einsum("npij,npj->npi", G, xi[..., :8]), atol=1e-12)  # 108
    g = m.dynamics.memory
    fm = torch.tanh(g.drift(b)) - F.softplus(g.decay) * x.m  # 101, from the same left state
    Gm = g.spread(b)
    assert Gm.shape[-1] == 32 * 4  # rank four
    still = step(m, x, ctx, d, torch.cat([xi[..., :8], torch.zeros(2, 5, 4, dtype=D)], -1))
    assert torch.allclose(still.x.m, x.m + fm * d, atol=1e-12)
    noise = (out.x.m - still.x.m) / math.sqrt(d)
    size = torch.linalg.vector_norm(xi[..., 8:], dim=-1)
    assert bool((noise.abs() > 0).any()) and bool((noise.abs().amax(-1) <= size).all())  # bounded
    assert torch.equal(out.x.e, x.e)  # 95: e is retained through the lifecycle


@proves("II3-05", "II1-14", "II4-02")
def test_the_rate_is_a_positive_readout_times_the_scale_of_the_fit(main):
    x, ctx = particles(main)
    h = main.dynamics.heads(x, ctx)
    raw = main.dynamics.rate(h.b)
    assert torch.allclose(h.rate, SCALES.rate * (torch.log1p(torch.exp(raw)) + 1e-6), rtol=1e-12)  # 111: the scale multiplies the whole expression
    assert h.rate.shape == (2, 5, 1)


@proves("II3-06")
def test_the_experts_are_four_separate_heads_chosen_by_the_regime():
    m = built("rate_experts")
    x, ctx = particles(m)
    b = m.dynamics.features(x, ctx)
    heads = m.dynamics.rate.experts
    assert len(heads) == 4 and all(widths(h) == [193, 128, 1] for h in heads)
    own = torch.stack([heads[int(k)](b[i, j]) for i in range(2) for j, k in enumerate(x.k[i])]).reshape(2, 5, 1)
    assert torch.allclose(m.dynamics.rate_of(b, x.k), SCALES.rate * (F.softplus(own) + 1e-6), rtol=1e-12)


@proves("II3-07", "II3-08")
def test_the_generator_is_built_row_by_row_and_exponentiated(main):
    x, ctx = particles(main)
    Q = main.dynamics.generator_matrix(x, ctx)
    for k in range(4):  # 113: every row by putting in its regime embedding
        b = torch.cat([x.W / SCALES.wear, x.z, x.m, x.e, main.dynamics.regime.weight[k].expand(2, 5, 16), ctx[:, None].expand(2, 5, 64)], -1)
        off = F.softplus(main.dynamics.generator(b))
        for j in range(4):
            want = off[..., j] if j != k else -(off.sum(-1) - off[..., k])
            assert torch.allclose(Q[..., k, j], want, atol=1e-12)
    log_p = main.dynamics.log_regimes(x, ctx, torch.full((2, 1), 0.05, dtype=D))
    P = torch.matrix_exp(0.05 * Q)
    row = torch.stack([torch.stack([P[i, j, x.k[i, j]] for j in range(5)]) for i in range(2)])
    assert torch.allclose(log_p.exp(), row, atol=1e-12) and torch.allclose(log_p.exp().sum(-1), torch.ones(2, 5, dtype=D))
    assert built("one_regime").dynamics.generator is None


@proves("II3-02")
def test_the_wide_arm_has_twice_the_bounds_and_nothing_else():
    a, b = built("a43"), built("wide_bounds")
    x, ctx = particles(a)
    p, q = a.dynamics.heads(x, ctx), b.dynamics.heads(x, ctx)
    assert torch.allclose(q.drift + 0.1 * x.z, 2 * (p.drift + 0.1 * x.z)) and torch.allclose(q.spread, 2 * p.spread)  # 105
    assert {"drift", "diffusion"} <= set(a.dynamics.saturation(x, ctx))  # reported


@proves("II1-14", "II4-02")
@pytest.mark.parametrize("arm", ["a43", "a41", "a42", "a43_continuous"])
def test_no_exposure_changes_nothing(arm):
    m = built(arm)
    x, ctx = particles(m)
    out = step(m, x, ctx, 0.0, torch.randn(2, 5, m.dynamics.innovations, dtype=D), k=(x.k + 1) % 4).x  # 89, 125
    assert all(torch.equal(getattr(out, n), getattr(x, n)) for n in ("W", "z", "m", "e", "k"))


@proves("II4-01", "II4-02")
def test_a41_is_the_gamma_law_of_the_plan_at_a_rate_that_is_not_one():
    m = built("a41")
    assert widths(m.dynamics.kappa) == [193, 128, 1]  # 119
    r, kappa, d = 12.0, 0.4, 0.05
    dW = torch.linspace(0.05, 3, 25, dtype=D)
    ours = increments.gamma_log_density(dW, torch.full((25,), r, dtype=D), torch.full((25,), kappa, dtype=D), d)
    assert torch.allclose(ours, torch.tensor(stats.gamma(a=r * d / kappa, scale=kappa).logpdf(dW.numpy())), atol=1e-10)  # 122: shape r d / kappa, rate 1 / kappa
    n = 400_000
    x = increments.gamma_step(torch.full((1, n), r, dtype=D), torch.full((1, n), kappa, dtype=D), d, Noise(3)).dW
    assert abs(float(x.mean()) / (r * d) - 1) < 0.01 and abs(float(x.var()) / (r * kappa * d) - 1) < 0.03  # E = r d, Var = r kappa d
    # pathwise gradient of the mean: dE/dr = d
    r_ = torch.full((1, n), r, dtype=D, requires_grad=True)
    g = torch.autograd.grad(increments.gamma_step(r_, torch.full((1, n), kappa, dtype=D), d, Noise(3)).dW.sum(), r_)[0].mean()
    assert abs(float(g) / d - 1) < 0.03
    tiny = increments.gamma_step(torch.full((1, 2000), 0.01, dtype=D), torch.full((1, 2000), 5.0, dtype=D), 0.0125, Noise(4))
    assert tiny.dW.dtype == D and int((tiny.dW == 0).sum()) == tiny.underflow > 0  # 125: float64, underflow counted, no floor
    x, ctx = particles(m)
    h = m.dynamics.heads(x, ctx)
    assert bool((h.kappa > 0).all())


def by_hand(e, raw):
    """The rational-quadratic spline of lines 133 to 137, one number at a time."""
    w, h, s = raw[:8], raw[8:16], raw[16:]
    size = lambda v: [0.001 + (10 - 8 * 0.001) * float(p) for p in torch.softmax(v, 0)]
    W, H = size(w), size(h)
    slope = [1.0, *(0.001 + float(F.softplus(v + math.log(math.expm1(0.999)))) for v in s), 1.0]
    if not -5 < e < 5:
        return e, 1.0
    x, y = -5.0, -5.0
    for i in range(8):
        if e < x + W[i] or i == 7:
            u, t, a, b = (e - x) / W[i], H[i] / W[i], slope[i], slope[i + 1]
            low = t + (b + a - 2 * t) * u * (1 - u)
            return y + H[i] * (t * u * u + a * u * (1 - u)) / low, t * t * (b * u * u + 2 * t * u * (1 - u) + a * (1 - u) ** 2) / low ** 2
        x, y = x + W[i], y + H[i]


@proves("II4-03", "II4-05", "II4-06")
def test_the_spline_and_the_density_of_a42_follow_the_formula():
    g = torch.Generator().manual_seed(2)
    raw = 1.5 * torch.randn(40, 23, dtype=D, generator=g)
    e = torch.linspace(-5.6, 5.6, 40, dtype=D)
    y, log_slope = splines.spline(e, raw)
    for i in range(40):
        want, d = by_hand(float(e[i]), raw[i])
        assert abs(float(y[i]) - want) < 1e-9 and abs(float(log_slope[i]) - math.log(d)) < 1e-9  # 133, 136
    near = (splines.spline(e + 1e-6, raw)[0] - splines.spline(e - 1e-6, raw)[0]) / 2e-6
    assert torch.allclose(near, log_slope.exp(), rtol=1e-5)  # 139: Jacobian against numerical differentiation
    assert torch.allclose(splines.spline(y, raw, inverse=True)[0], e, atol=1e-9)  # and the inverse
    d, ref = 0.05, 70.0
    x, log_p = increments.positive_flow(e, raw, d * ref)
    assert torch.allclose(x, d * ref * F.softplus(y))  # 127
    want = stats.norm.logpdf(e.numpy()) - log_slope.numpy() - math.log(d * ref) - F.logsigmoid(y).numpy()  # 130
    assert torch.allclose(log_p, torch.tensor(want), atol=1e-10) and torch.allclose(increments.positive_flow_density(x, raw, d * ref), log_p, atol=1e-7)


@proves("II4-04", "II4-07")
def test_a42_reports_the_mean_it_implies_and_is_drawn_once_per_cell():
    m = built("a42")
    assert m.dynamics.design.mesh == 0.05 and widths(m.dynamics.increment) == [195, 128, 128, 23]  # 133: b, log d and the rate head as an extra feature
    x, ctx = particles(m)
    h = m.dynamics.heads(x, ctx)
    many = F.softplus(splines.spline(torch.tensor(stats.norm.ppf((torch.arange(40000).numpy() + 0.5) / 40000)), h.raw[0, 0].expand(40000, 23))[0]).mean()
    assert abs(float(m.dynamics.speed(h)[0, 0]) / (SCALES.rate * float(many)) - 1) < 0.01  # 133: the implied conditional mean x / d
    assert torch.allclose(m.dynamics.speed(h, 32), m.dynamics.speed(h, 64), rtol=0.02)
    # 139: a query inside the cell reads the same draw on a straight line; no new increment
    s, d = torch.full((2, 1), 0.4, dtype=D), torch.full((2, 1), 0.02, dtype=D)
    one = m.dynamics.step(x, ctx, s, d, Noise(1).at(step=0)).x
    two = m.dynamics.step(one, ctx, s + d, torch.full((2, 1), 0.03, dtype=D), Noise(1).at(step=1)).x
    whole = m.dynamics.step(x, ctx, s, torch.full((2, 1), 0.05, dtype=D), Noise(1).at(step=0)).x
    assert torch.allclose(two.W, whole.W, atol=1e-9) and torch.allclose(one.W, x.W + 0.4 * (whole.W - x.W), atol=1e-9)
    c = campaign()
    assert {c.arm(n)["model"]["mesh"] for n in ("a42", "coarse_mesh", "fine_mesh")} == {0.05, 0.1, 0.025}  # separately trained meshes


@proves("II4-08", "II4-09", "II4-10", "II2-03")
def test_a43_is_the_integral_of_the_rate_plus_jumps_and_has_a_switch(main):
    x, ctx = particles(main, P=4000)
    h = main.dynamics.heads(x, ctx)
    assert torch.allclose(h.intensity, F.softplus(main.dynamics.intensity(h.b)[..., 0]))  # 147
    d = 0.05
    inc = increments.jump_step(h.scalar_rate, 40 * torch.ones_like(h.intensity), h.raw, SCALES.jump, d, Noise(2))
    assert abs(float(inc.count.double().mean()) / (40 * d) - 1) < 0.03 and abs(float(inc.count.double().var()) / (40 * d) - 1) < 0.05  # Poisson
    t = inc.times.nan_to_num(posinf=9.0)
    assert bool((t.diff(dim=-1) >= 0).all()) and bool((inc.times[inc.times < math.inf] <= d).all())  # sorted uniform times inside the step
    assert bool((inc.sizes[inc.times < math.inf] > 0).all())
    assert torch.allclose(inc.dW, h.scalar_rate * d + inc.sizes.sum(-1), atol=1e-12)  # 144
    off = built("a43_continuous")
    y = step(off, *particles(off), d, torch.zeros(2, 5, 12, dtype=D))
    assert torch.allclose(y.x.W - particles(off)[0].W, y.heads.rate * d, atol=1e-12) and not hasattr(off.dynamics, "intensity")


@proves("II4-10")
def test_the_first_crossing_is_recomputed_between_jumps_and_at_each_jump():
    W, r = torch.tensor([[90.0]], dtype=D), torch.tensor([[100.0]], dtype=D)
    inc = increments.Increment(torch.tensor([[17.0]], dtype=D), W * 0, W * 0, W * 0, torch.tensor([[[0.03, 0.06]]], dtype=D), torch.tensor([[[4.0, 3.0]]], dtype=D), torch.tensor([[2]]))
    hit = lambda limit: float(increments.first_passage(W, r, torch.tensor([[0.1]], dtype=D), inc, limit))
    assert abs(hit(92.0) - 0.02) < 1e-12  # on the line before the first jump
    assert abs(hit(95.0) - 0.03) < 1e-12  # by the first jump, 93 to 97
    assert abs(hit(99.0) - 0.05) < 1e-12  # on the line after it
    assert abs(hit(102.0) - 0.06) < 1e-12  # by the second jump, 100 to 103
    assert abs(hit(105.0) - 0.08) < 1e-12 and hit(107.5) == math.inf


@proves("II5-05")
def test_a_tenth_of_the_transition_is_mixed_with_the_whole_joint_proposal():
    p, q = torch.tensor([-3.0, -1.0], dtype=D), torch.tensor([-1.0, -4.0], dtype=D)
    got = posterior.mixture_ratio(p, q, posterior.How())
    assert torch.allclose(got, p - torch.log(0.9 * q.exp() + 0.1 * p.exp()), atol=1e-12)  # 153
    assert torch.allclose(posterior.mixture_ratio(p, q, posterior.How(pure=True)), p - q)  # the pure flow of the variational experiment


@proves("II1-13")
def test_the_state_has_the_shapes_of_the_plan(main):
    x, ctx = particles(main, N=3, P=7)
    out = step(main, x, ctx, 0.05, torch.zeros(3, 7, 12, dtype=D))
    assert tuple(out.x.W.shape) == (3, 7, 1) == tuple(out.heads.rate.shape) and tuple(out.x.z.shape) == (3, 7, 64) and tuple(out.x.m.shape) == (3, 7, 32)  # 89
    assert tuple(out.x.e.shape) == (3, 7, 16) and tuple(out.x.k.shape) == (3, 7) and out.x.k.dtype == torch.long
    assert tuple(out.heads.drift.shape) == (3, 7, 64) and tuple(out.heads.spread.shape) == (3, 7, 64, 8) and tuple(out.heads.memory.shape) == (3, 7, 32)  # 79


@proves("II2-13", "II2-14")
def test_the_wear_strata_have_the_width_of_the_plan():
    import numpy as np
    for width in (0.5, 0.25):  # 97
        e = state.strata(120.0, width)
        assert e[0] == 0 and np.allclose(np.diff(e[:-1]), width) and e[-2] == 120.0 and e[-1] == np.inf


@proves("IV-01")
def test_the_reference_block_of_the_plan():
    """Lines 240 to 270, copied."""
    from math import exp, expm1, isclose, log, log1p

    def check(a, b):
        assert isclose(a, b, abs_tol=1e-8, rel_tol=1e-7), (a, b)
    r, k, dt = 12., .4, .05
    shape = r * dt / k
    check(shape * k, r * dt)
    check(shape * k * k, r * k * dt)
    check(2 * (r * dt / 2 / k), shape)
    assert 1 + 64 + 32 + 16 + 16 + 64 == 193 and 1 + 64 + 16 == 81

    def R(u):
        a, b, s = .7, 1.3, 1.4
        return s * (s * u * u + a * u * (1 - u)) / (s + (a + b - 2 * s) * u * (1 - u))
    check(R(0), 0)
    check(R(1), 1.4)
    assert all(R(i / 100) < R((i + 1) / 100) for i in range(100))

    def inc(e):
        return r * dt * log1p(exp(e))
    for e in [-3., 0., 3.]:
        check(log(expm1(inc(e) / (r * dt))), e)
        check((inc(e + 1e-5) - inc(e - 1e-5)) / 2e-5, r * dt / (1 + exp(-e)))
    p, q = [.2, .3, .5], [.8, .1, .1]
    mix = [.9 * x + .1 * y for x, y in zip(q, p)]
    lik = [.7, .3, .1]
    check(sum(m * a / m * b for m, a, b in zip(mix, p, lik)), sum(a * b for a, b in zip(p, lik)))
    W = [90, 95, 101, 110, 115]
    assert [next(i for i, w in enumerate(W) if w >= x) for x in [100, 110, 114]] == [2, 3, 4]
    print("PASS: dimensions, Gamma, spline, flow Jacobian, importance, first hits")
