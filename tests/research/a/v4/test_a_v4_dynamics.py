"""State, memory and one step of the latent dynamics (V4, II.1 to II.4)."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from v4_kit import D, dyn, shake

from wp12_research.process import Noise, NumericsError
from wp12_research.v4 import dynamics as dy
from wp12_research.v4 import increments, memory, paths, state

LAWS = ("gamma", "flow", "jumps")


def start(d, N=2, P=16, seed=5):
    ctx = d.context(torch.zeros(N, d.design.contexts, dtype=D))
    n = Noise(seed)
    x = d.prior.location(ctx)[0][:, None] + n.normal((N, P, d.prior.size))
    k = torch.randint(0, d.design.regimes, (N, P), generator=torch.Generator().manual_seed(seed))
    return d.prior.unpack(x, k, D), ctx


@pytest.mark.parametrize("law", LAWS)
def test_shapes_positive_rate_and_no_change_without_exposure(law):
    d = shake(dyn(law))
    x, ctx = start(d)
    h = d.heads(x, ctx)
    assert h.b.shape == (2, 16, 193) and h.drift.shape == (2, 16, 64) and h.spread.shape == (2, 16, 64, 8) and h.memory.shape == (2, 16, 32) and h.memory_spread.shape == (2, 16, 32, 4)
    assert (h.rate > 0).all() and h.rate.dtype == D and h.rate.shape == x.W.shape
    out = d.step(x, ctx, torch.zeros(2, 1, dtype=D), torch.tensor([[0.0], [0.05]], dtype=D), Noise(1)).x
    for n in ("W", "z", "m", "e", "k"):
        assert torch.equal(getattr(out, n)[0], getattr(x, n)[0])  # to the last bit
    assert (out.W[1] > x.W[1]).all() and not torch.equal(out.z[1], x.z[1]) and torch.equal(out.e, x.e)
    with pytest.raises(NumericsError):
        d.step(x, ctx, torch.zeros(2, 1, dtype=D), torch.full((2, 1), -0.01, dtype=D), Noise(1))


def test_the_rate_scale_multiplies_the_whole_expression():
    d = dyn()
    x, ctx = start(d)
    r = d.heads(x, ctx).rate
    d.scales = replace(d.scales, rate=2 * d.scales.rate)
    assert torch.allclose(d.heads(x, ctx).rate, 2 * r, rtol=1e-12)
    with torch.no_grad():
        d.rate[-1].weight.zero_(), d.rate[-1].bias.fill_(-800.0)
    assert torch.allclose(d.heads(x, ctx).rate, torch.full_like(r, 1e-6 * d.scales.rate), rtol=1e-9)


def test_the_state_moves_by_the_left_point_rule_with_eight_and_four_innovations():
    d = shake(dyn())
    x, ctx = start(d)
    assert d.innovations == 12
    xi, dt = Noise(9).normal((2, 16, 12)), torch.full((2, 1), 0.04, dtype=D)
    h = d.heads(x, ctx)
    out = d.step(x, ctx, torch.zeros(2, 1, dtype=D), dt, Noise(1), dy.Choice(x.k, xi)).x
    want = x.z + h.drift * 0.04 + 0.2 * torch.einsum("npij,npj->npi", h.spread, xi[..., :8])
    assert torch.allclose(out.z, want, atol=1e-12)
    want = x.m + h.memory * 0.04 + 0.2 * torch.einsum("npij,npj->npi", h.memory_spread, xi[..., 8:])
    assert torch.allclose(out.m, want, atol=1e-12)
    assert (h.drift + 0.1 * x.z).abs().max() <= 3 and h.spread.abs().max() <= 0.5 / math.sqrt(8) + 1e-12
    twice = dy.Dynamics(replace(d.design, bound=2.0)).double()
    twice.load_state_dict(d.state_dict())
    assert torch.allclose(twice.heads(x, ctx).drift + 0.1 * x.z, 2 * (h.drift + 0.1 * x.z))
    seen = d.saturation(x, ctx)
    assert set(seen) == {"drift", "diffusion", "memory", "memory_diffusion", "regime_row_sum_error"} and seen["regime_row_sum_error"] < 1e-12


def test_the_memory_starts_empty_and_its_absence_is_an_arm():
    for kind, n in (("none", 0), ("deterministic", 0), ("stochastic", 4)):
        d = dyn(memory=kind)
        x, ctx = start(d)
        assert (x.m == 0).all() and d.innovations == 8 + n
        out = d.step(x, ctx, torch.zeros(2, 1, dtype=D), torch.full((2, 1), 0.05, dtype=D), Noise(1)).x
        assert bool((out.m == 0).all()) == (kind == "none")
    d = dyn(memory="deterministic")
    b, m = torch.zeros(1, 1, 193, dtype=D), torch.ones(1, 1, 32, dtype=D)
    f, _ = d.memory(b, m)
    assert torch.allclose(f, torch.tanh(d.memory.drift(b)) - math.log(2), atol=1e-12)  # softplus(0) = log 2


def test_the_generator_is_one_and_its_rows_use_their_own_embedding():
    d = shake(dyn(), 1.0)
    x, ctx = start(d)
    Q = d.generator_matrix(x, ctx)
    assert Q.sum(-1).abs().max() < 1e-12 and (Q[..., ~torch.eye(4, dtype=bool)] > 0).all()
    for k in range(4):
        b = d.features(replace(x, k=torch.full_like(x.k, k)), ctx)
        q = torch.nn.functional.softplus(d.generator(b).double())
        assert torch.allclose(Q[..., k, [j for j in range(4) if j != k]], q[..., [j for j in range(4) if j != k]])
    for dt in (0.0, 0.05, 3.0):
        p = torch.exp(d.log_regimes(x, ctx, dt))
        full = torch.linalg.matrix_exp(Q * dt)
        assert torch.allclose(p, torch.stack([torch.stack([full[i, j, x.k[i, j]] for j in range(16)]) for i in range(2)]), atol=1e-12)
        assert (p.sum(-1) - 1).abs().max() < 1e-10
    one = dyn(regimes=1)
    y, c = start(one)
    assert (one.log_regimes(y, c, 0.1) == 0).all() and one.generator is None


def test_a_relabelled_regime_gives_the_same_law():
    """The numbers of the regimes have no meaning: exchanging the embeddings and the columns of the generator changes nothing."""
    d = shake(dyn(rate="experts"), 1.0)
    e = dy.Dynamics(d.design).double()
    e.load_state_dict(d.state_dict())
    perm = torch.tensor([2, 0, 3, 1])  # old label of new label
    with torch.no_grad():
        e.regime.weight.copy_(d.regime.weight[perm])
        for f in ("weight", "bias"):
            getattr(e.generator[-1], f).copy_(getattr(d.generator[-1], f)[perm])
            for a, b in enumerate(perm.tolist()):
                for l in (0, 2):
                    getattr(e.rate.experts[a][l], f).copy_(getattr(d.rate.experts[b][l], f))
    x, ctx = start(d)
    y = replace(x, k=torch.argsort(perm)[x.k])
    assert torch.allclose(d.heads(x, ctx).rate, e.heads(y, ctx).rate, atol=1e-10)
    assert torch.allclose(d.log_regimes(x, ctx, 0.4)[..., perm], e.log_regimes(y, ctx, 0.4), atol=1e-10)


def test_experts_are_independent_heads_chosen_by_the_regime():
    d = dyn(rate="experts")
    x, ctx = start(d, P=8)
    d.heads(x, ctx).rate[x.k == 2].sum().backward()
    grads = [sum(float(p.grad.abs().sum()) if p.grad is not None else 0 for p in f.parameters()) for f in d.rate.experts]
    assert grads[2] > 0 and grads[0] == grads[1] == grads[3] == 0


def test_the_declared_mesh_draws_once_and_queries_only_read_the_line():
    """A4.2: one more output time changes nothing, and a cell is drawn a single time whatever the substeps."""
    d = shake(dyn("flow"))
    x, ctx = start(d)
    s = torch.zeros(2, 1, dtype=D)
    few = paths.rollout(d, x, ctx, s, [0.2, 0.4], Noise(1), (60.0,))
    assert few.wear.shape == (2, 16, 2)
    many = paths.rollout(d, x, ctx, s, [0.0, 0.013, 0.05, 0.2, 0.21, 0.37, 0.4], Noise(1), (60.0,))
    assert torch.allclose(many.wear[..., [3, 6]], few.wear, atol=1e-9) and torch.equal(many.high, few.high) and torch.equal(many.end.z, few.end.z)
    assert torch.equal(many.wear[..., 0], x.W[..., 0]) and (many.wear.diff(dim=-1) > 0).all()
    own = paths.rollout(d, x, ctx, s + torch.tensor([[0.0], [0.03]], dtype=D), torch.tensor([[0.1, 0.4], [0.17, 0.2]], dtype=D), Noise(1))  # every row its own times
    alone = paths.rollout(d, x, ctx, s + torch.tensor([[0.0], [0.03]], dtype=D), torch.tensor([[0.4], [0.2]], dtype=D), Noise(1))
    assert torch.allclose(own.wear[..., 1:], alone.wear, atol=1e-9) and (own.wear.diff(dim=-1) > 0).all()
    y = d.step(x, ctx, s, torch.full((2, 1), 0.02, dtype=D), Noise(4)).x
    z = d.step(y, ctx, s + 0.02, torch.full((2, 1), 0.03, dtype=D), Noise(5))
    assert z.dW is None  # still the same cell: nothing is drawn
    assert torch.allclose(z.x.W[..., 0], y.cell.right) and torch.allclose(y.W[..., 0], y.cell.left + 0.4 * (y.cell.right - y.cell.left))
    assert (z.x.W > y.W).all()


def test_wear_that_is_set_inside_a_cell_goes_on_from_there():
    """The matched regime gives every arm the same present wear. The line of the open cell has to move along, or the next step falls back to the old wear."""
    d = shake(dyn("flow"))
    x, ctx = start(d)
    s = torch.zeros(2, 1, dtype=D)
    y = d.step(x, ctx, s, torch.full((2, 1), 0.02, dtype=D), Noise(4)).x
    W = y.W + torch.linspace(-9, 30, y.W.shape[1], dtype=D)[None, :, None]
    m = y.at_wear(W)
    own, told = (d.step(v, ctx, s + 0.02, torch.full((2, 1), 0.03, dtype=D), Noise(5)) for v in (y, m))
    assert torch.equal(m.W, W) and torch.allclose(told.x.W - W, own.x.W - y.W, atol=1e-9) and (told.x.W > W).all()
    f = paths.rollout(d, m, ctx, s + 0.02, [1e-9, 0.01, 0.03, 0.1, 0.4], Noise(6), (float(W.median()) + 1.0,))
    assert torch.allclose(f.wear[..., 0], W[..., 0], atol=1e-5) and (f.wear.diff(dim=-1) >= 0).all() and (f.wear[..., 0] >= W[..., 0] - 1e-9).all()
    a, b = d.crossing(m, told, s + 0.02, 0.03, float(W[0, 5, 0]) + 0.01), told.x.W[..., 0] >= float(W[0, 5, 0]) + 0.01
    assert torch.equal(torch.isfinite(a[0]), b) and (a[0][b] >= 0).all()


def test_a_walk_that_starts_inside_a_cell_takes_only_what_is_left_of_it():
    d = shake(dyn("flow"))
    x, ctx = start(d)
    begin = torch.full((2, 1), 0.03, dtype=D)
    y = d.step(x, ctx, begin, torch.full((2, 1), 0.02, dtype=D), Noise(4))  # the last two fifths of the first cell
    assert torch.allclose(y.x.W[..., 0] - x.W[..., 0], 0.4 * y.dW.dW) and (y.x.W > x.W).all()
    z = d.step(x, ctx, begin, torch.full((2, 1), 1e-9, dtype=D), Noise(4)).x
    assert torch.allclose(z.W, x.W, atol=1e-5)


def test_states_with_and_without_an_open_cell_go_on_together():
    """An unused tool has no cell yet, a tool in the middle of its life has one. Put together, the first draws its cell and the second keeps its own."""
    d = shake(dyn("flow"))
    x, ctx = start(d)
    half = d.step(x, ctx, torch.zeros(2, 1, dtype=D), torch.full((2, 1), 0.02, dtype=D), Noise(4)).x
    both = state.Latent.cat([x, half])
    assert both.cell.index.tolist() == [-1, -1, 0, 0]
    y = d.step(both, torch.cat([ctx, ctx]), torch.tensor([[0.0], [0.0], [0.02], [0.02]], dtype=D), torch.tensor([[0.05], [0.05], [0.03], [0.03]], dtype=D), Noise(8)).x
    assert y.cell.index.tolist() == [0] * 4 and torch.allclose(y.W[2:, :, 0], half.cell.right) and (y.W > both.W).all()


def test_a_step_beyond_the_cell_of_the_declared_mesh_is_refused():
    """The line of a cell ends with the cell. Steps of 0.1 ks on a mesh of 0.05 ks would lose every second increment."""
    d = shake(dyn("flow"))
    x, ctx = start(d)
    with pytest.raises(NumericsError):
        paths.rollout(d, x, ctx, torch.zeros(2, 1, dtype=D), [0.4], Noise(1), longest=0.1)


def test_steps_stop_at_every_point_of_the_declared_mesh():
    m = dy.mesh(torch.tensor([0.0, 0.03], dtype=D), torch.tensor([0.12, 0.05], dtype=D), 0.05, 0.05)
    assert np.allclose(m.numpy(), [[0.05, 0.05, 0.02], [0.02, 0, 0]])
    free = dy.mesh(torch.tensor([0.0, 0.03], dtype=D), torch.tensor([0.12, 0.05], dtype=D), 0.05)
    assert free.shape == (2, 3) and torch.allclose(free.sum(1), torch.tensor([0.12, 0.02], dtype=D)) and free.max() <= 0.05
    with pytest.raises(ValueError):
        dy.Design(law="flow", max_step=0.03)


@pytest.mark.parametrize("law", LAWS)
def test_the_first_passage_agrees_with_the_wear_at_every_offset(law):
    """P(T > h) = P(W(h) < limit), path by path, for all three laws."""
    d = shake(dyn(law, seed=2))
    x, ctx = start(d, N=1, P=400)
    at = np.arange(0.05, 0.85, 0.1)
    f = paths.rollout(d, x, ctx, torch.zeros(1, 1, dtype=D), at, Noise(2), (30.0, 60.0))
    for i, b in enumerate((30.0, 60.0)):
        for j, h in enumerate(at):
            assert torch.equal(f.high[i, 0] <= h + 1e-12, f.wear[0, :, j] >= b)
    assert (f.low <= f.high).all() and (f.wear.diff(dim=-1) >= 0).all()
    assert (f.low == f.high)[torch.isfinite(f.high)].all() == (law != "gamma")


@pytest.mark.parametrize("law", ["gamma", "jumps"])
def test_refining_the_solver_converges_with_coupled_noise(law):
    """0.1, 0.05, 0.025 and 0.0125 ks with innovations that are sums of the finest ones: the state differences shrink with the step."""
    from wp12_research.v4.refine import refine
    d = shake(dyn(law, seed=3), 0.5)
    x, ctx = start(d, N=1, P=300)
    out = refine(d, x, ctx, torch.zeros(1, 1, dtype=D), 0.4, Noise(1), steps=(0.1, 0.05, 0.025, 0.0125))
    err = [out[h]["state_rms"] for h in (0.1, 0.05, 0.025)]
    assert err[0] > err[1] > err[2] > 0 and out[0.0125]["state_rms"] == 0
    assert out[0.05]["wear_mean_um"] < 1.0
    assert all(v["usual"]["agrees"] for v in out.values())  # and it is the law that the forecasts use


def test_regimes_of_the_reference_change_at_the_rates_of_the_generator():
    """A constant generator has an exact answer, exp(d Q). Targets drawn among four for candidates of three gave every change 0.75 of its rate."""
    from wp12_research.v4 import refine
    d = dyn("jumps", seed=4, jumps=False)
    with torch.no_grad():
        d.generator[-1].weight.zero_()
        d.generator[-1].bias.copy_(torch.tensor([0.5, 1.0, 2.0, 0.2], dtype=D))
        x, ctx = start(d, N=1, P=6000)
        x = replace(x, k=torch.zeros_like(x.k))
        s = torch.zeros(1, 1, dtype=D)
        w = refine.world(x.shape, 4, 0.1, d.innovations, Noise(3), 1.0, 30.0)
        want = torch.matrix_exp(0.4 * d.generator_matrix(x, ctx)[0, 0])[0]
        for group in (1, 4):
            y = refine.solve(d, x, ctx, s, w, 4, group, 0.1, Noise(3), (1.0, 30.0))
            got = torch.stack([(y.k == j).double().mean() for j in range(4)])
            assert ((got - want).abs() < 4 * torch.sqrt(want * (1 - want) / 6000)).all()
        slow = torch.matrix_exp(0.3 * d.generator_matrix(x, ctx)[0, 0])[0]
        assert ((slow - want).abs() > 8 * torch.sqrt(want * (1 - want) / 6000)).any()  # the test would have seen the old rate


def test_no_support_is_the_identity_and_a_support_set_changes_the_drift():
    d = dyn(support=True)
    x, ctx = start(d)
    a = d.heads(x, ctx).drift
    d.adapt(None)
    assert torch.equal(d.heads(x, ctx).drift, a)
    S = torch.randn(3, 128, dtype=D)
    d.adapt(S)
    assert torch.equal(d.heads(x, ctx).drift, a)  # the residual starts at zero
    with torch.no_grad():
        d.adapter.net[-1].weight.normal_(0, 0.1)
    d.adapt(S)
    b = d.heads(x, ctx).drift
    d.adapt(S[[2, 0, 1]])
    assert not torch.equal(a, b) and torch.allclose(d.heads(x, ctx).drift, b)  # the order of the support tools does not matter
    assert d.saturation(x, ctx)["drift"] < 0.5
    with torch.no_grad():
        d.adapter.net[-1].bias[64:] = 50.0
    d.adapt(S)
    assert d.saturation(x, ctx)["drift"] == 1  # what is reported is the drift that the step uses


def test_the_start_has_the_fitted_wear_and_the_right_density():
    p = state.Prior(state.Scales(), (15.0, 4.0)).double()
    raw = p.w0_mean + torch.nn.functional.softplus(p.w0_raw_sd) * Noise(1).normal((200_000,))
    W = p.wear(raw)
    assert abs(float(W.mean()) - 15) < 0.6 and abs(float(W.std()) - 4) < 0.5 and W.min() > 0
    h = 1e-6
    assert torch.allclose(p.log_slope(raw[:50]), torch.log((p.wear(raw[:50] + h) - p.wear(raw[:50] - h)) / (2 * h)), atol=1e-6)
    assert state.Prior(state.Scales()).size == 81 and state.Prior(state.Scales(), individual=False).size == 65


def test_every_arm_gets_the_same_wear_keeps_its_own_law_given_it_and_says_what_is_lost():
    rng = np.random.default_rng(1)
    edges = state.strata(110.0)
    assert np.isclose(np.diff(edges[:-1]), 0.5).all() and edges[-1] == np.inf and len(state.strata(110.0, 0.25)) == 2 * (len(edges) - 2) + 2
    wear, u = rng.normal(60, 8, 20_000), rng.random(20_000)
    W, rate = rng.normal(70, 12, 60_000), rng.gamma(9, 8, 60_000)
    speed = rate + 2 * (W - 60)  # in this arm the rate follows the wear
    w = np.exp(-((W - 66) / 9) ** 2)
    m = state.conditioned(W, w / w.sum(), wear, edges, u)
    ok = m.index >= 0
    assert np.abs(W[m.index[ok]] - wear[ok]).max() <= 0.5 and m.lost < 0.01 and m.thin < 0.02 and m.least >= 1
    slope, middle = np.polyfit(wear[ok] - 60, speed[m.index[ok]], 1)
    assert abs(slope - 2) < 0.1 and abs(middle - 72) < 1.5  # E(rate | wear) is that of the arm, though its wear has another distribution
    w2 = w * np.where(rate > 72, 3.0, 1.0)  # weights inside a stratum decide
    assert speed[state.conditioned(W, w2 / w2.sum(), wear, edges, u).index[ok]].mean() > speed[m.index[ok]].mean() + 5


def test_strata_without_a_particle_are_counted_and_never_given_to_others():
    rng = np.random.default_rng(2)
    edges, wear, u = state.strata(110.0), rng.normal(60, 8, 5000), rng.random(5000)
    W = rng.normal(70, 12, 20_000)
    W = W[W >= 60]
    m = state.conditioned(W, np.ones(len(W)) / len(W), wear, edges, u)
    assert m.lost == np.mean(wear < 60) and m.thin >= m.lost and ((m.index < 0) == (wear < 60)).all() and len(m.empty) == len(np.unique(m.stratum[wear < 60]))
    speed = rng.gamma(9, 8, len(W))
    rates = rng.gamma(9, 8, 5000)
    r = np.concatenate([[0.0], np.quantile(rates, np.arange(1, 8) / 8), [np.inf]])
    k = state.conditioned(W, np.ones(len(W)) / len(W), wear, edges, u, speed, rates, r)
    ok = k.index >= 0
    assert (state.place(speed[k.index[ok]], r) == state.place(rates[ok], r)).all() and np.abs(W[k.index[ok]] - wear[ok]).max() <= 0.5 and k.lost >= m.lost


# the bridge and the path of the history

def test_the_bridge_without_effect_is_the_control_to_the_last_bit():
    from wp12_research.process import ProcessSpec, WearProcess, rollout
    torch.manual_seed(1)
    plain = WearProcess(ProcessSpec(kind="ou"))
    torch.manual_seed(1)
    bridge = WearProcess(ProcessSpec(kind="ou", memory=32, memory_kind="bridge"))
    assert isinstance(bridge.memory, memory.BridgeMemory) and abs(float(bridge.memory.alpha.detach()) - 2 / (1 + math.exp(2))) < 1e-6
    n = Noise(3)
    go = lambda p: rollout(p, p.initial(n.at(a=1).uniform((2, 200)), 0.3 * n.at(a=2).normal((2, 200))), torch.zeros(2, 1, dtype=D), [0.3, 0.8], n.at(a=3))[-1][0]
    with torch.no_grad():
        a, b = go(plain), go(bridge)
        assert not torch.equal(a.W, b.W) and a.W.shape == b.W.shape
        bridge.memory.fixed_alpha = 0.0
        c = go(bridge)
    assert torch.equal(a.W, c.W) and torch.equal(a.v, c.v)


def test_the_neural_cde_sees_no_future_and_holds_its_state_through_an_outage():
    torch.manual_seed(0)
    cde = memory.CDEHistory().double()
    with torch.no_grad():
        cde.field[-1].weight.mul_(10)
    assert cde.field[-1].out_features == 4352 == 128 * 34 and cde.substeps == 4
    N, G = 2, 6
    h, there = torch.randn(N, G, 128, dtype=D), torch.ones(N, G, dtype=torch.bool)
    s, clock = torch.cumsum(torch.rand(N, G, dtype=D) * 0.1, 1), torch.cumsum(torch.rand(N, G, dtype=D), 1)
    out = cde(h, there, s, clock)
    g = h.clone()
    g[:, 4:] = 50.0
    assert torch.equal(cde(g, there, s, clock)[:, :4], out[:, :4])  # what comes later changes nothing before it
    gone = there.clone()
    gone[:, 3] = False
    a, b = cde(h, gone, s, clock), cde(g, gone, s, clock)
    assert torch.equal(a[:, 3], b[:, 3]) and not torch.allclose(a[:, 3], a[:, 2])  # the content is held, the clocks go on
    fine = memory.CDEHistory(substeps=32).double()
    fine.load_state_dict(cde.state_dict())
    assert (fine(h, there, s, clock) - out).abs().max() < 0.02 * out.abs().max()
    with pytest.raises(NumericsError):
        cde(h, there, s.flip(1), clock)


@pytest.mark.parametrize("guide", ["cde", "gru_d"])
def test_other_guides_of_the_proposal_see_only_what_was_released(guide):
    """h+ of a reading may know the reading itself and everything released before it, and nothing that came later."""
    from p14_common.replay import queries, visible_prefix
    from p14_common.synthetic import REGISTRY, cohort
    from wp12_research.observations import SOURCES, Scaler, compile_events
    from wp12_research.v4.history import History, Inputs
    c = cohort("positive")
    e = compile_events(visible_prefix(c.records, c.links, queries(c.records, c.assets[1])[-1], None, REGISTRY), SOURCES["synthetic"])
    n = len(e.ids)
    torch.manual_seed(0)
    net = History("synthetic", 20, guide=guide).eval()
    x, meta = torch.randn(1, n, 20), torch.tensor(Scaler()(e.meta).astype(np.float32))[None]

    def both(x):
        given = Inputs((e,), x, meta, None, torch.ones(1, n, dtype=torch.bool))
        lo, own = net(given)
        return lo, net.guided(given, own), own
    lo, hi, own = both(x)
    assert hi.shape == (1, n, 128) and not torch.allclose(own, hi)
    main = History("synthetic", 20).eval()
    main.encoder.load_state_dict(net.encoder.state_dict())
    assert torch.equal(main([e], x, meta)[1], own) and main.guided(None, own) is own  # the history that everything else reads stays that of the main arm
    for i in (n // 3, n - 1):
        y = x.clone()
        y[0, i] += 50
        lo2, hi2, _ = both(y)
        before = torch.tensor(e.release < e.release[i])
        assert before.any() and torch.equal(hi[0][before], hi2[0][before]) and torch.equal(lo[0, i], lo2[0, i]) and not torch.allclose(hi[0, i], hi2[0, i])


def test_jumps_can_be_switched_off_and_leave_the_rate_alone():
    a, b = dyn(seed=4), dyn(seed=4, jumps=False)
    x, ctx = start(a)
    go = lambda d: d.step(x, ctx, torch.zeros(2, 1, dtype=D), torch.full((2, 1), 0.05, dtype=D), Noise(1))
    with torch.no_grad():
        a.intensity[-1].bias.fill_(6.0)
    p, q = go(a), go(b)
    assert torch.allclose(q.x.W - x.W, 0.05 * q.heads.rate) and torch.equal(p.heads.rate, q.heads.rate) and (p.x.W > q.x.W).any()
    assert (a.speed(p.heads) > p.heads.scalar_rate).all() and torch.equal(b.speed(q.heads), q.heads.scalar_rate)
    assert isinstance(p.dW, increments.Increment)


def test_the_row_of_the_exponential_is_that_of_the_whole_matrix():
    """exp(d Q) by uniformisation against torch.matrix_exp, values and gradients, from steps of length zero to exits far beyond any step of these models."""
    g = torch.Generator().manual_seed(2)
    q = torch.rand(6, 40, 4, 4, dtype=D, generator=g) * 10.0 ** torch.randint(-6, 1, (6, 40, 4, 1), generator=g) * (1 - torch.eye(4, dtype=D))
    k = torch.randint(0, 4, (6, 40), generator=g)
    for d in (0.0, 0.05, 0.8, 12.0):
        a = ((q - torch.diag_embed(q.sum(-1))) * d).requires_grad_(True)
        row, whole = dy.row_of_exponential(a, k), torch.matrix_exp(a)
        want = torch.gather(whole, -2, k[..., None, None].expand(6, 40, 1, 4))[..., 0, :]
        assert torch.allclose(row, want, atol=1e-14, rtol=1e-11) and torch.allclose(row.sum(-1), torch.ones(6, 40, dtype=D), atol=1e-13)
        v = torch.randn(6, 40, 4, dtype=D, generator=g)
        # a generator moves only within the generators: its exits are the sums of its other entries
        inside = lambda G: G - G.diagonal(dim1=-2, dim2=-1)[..., None]
        one, two = (inside(torch.autograd.grad((u * v).sum(), a, retain_graph=True)[0]) for u in (row, want))
        assert torch.allclose(one, two, atol=1e-11, rtol=1e-9)
