"""Parts II.2 (memories), II.3 (solver) and II.5 (filter, laws of the readings) of the V4 plan, checked by formulas that are written out here from its wording.
Line numbers: Project14_A_V4_Neural_Generative_Degradation_Dynamics.md."""

import math
from dataclasses import replace

import pytest
import torch
from plan_kit import SCALES, D, built, campaign, proves, widths
from torch.distributions import MultivariateNormal
from wp12_research.process import Noise, NumericsError
from wp12_research.v4 import dynamics, filter as particles, history, memory, objectives, posterior, refine


def story(N=1, G=5, S=1, families=4, seed=2, share=0.7):
    """Released groups [N, G + 1, S] with their two contexts; every number is made up."""
    g = torch.Generator().manual_seed(seed)
    s = torch.cat([torch.zeros(N, 1, dtype=D), torch.cumsum(0.06 + 0.07 * torch.rand(N, G, dtype=D, generator=g), 1)], 1)
    there = torch.rand(N, G + 1, S, 4 * families, generator=g) < share
    there[:, 0] = False
    y = 30 + 60 * s[:, :, None, None] + 10 * torch.randn(N, G + 1, S, 4 * families, dtype=D, generator=g)
    h = lambda *n: torch.randn(*n, 128, dtype=D, generator=g)
    hi, flags = h(N, G + 1), torch.ones(N, G + 1, S, dtype=torch.bool)
    return history.Released(s, torch.zeros(N, G + 1, 0, dtype=D), y, there, torch.tensor([0, 2, 3, 5][:families]).expand(N, G + 1, S, families).clone(), flags, h(N, G + 1, S), hi, hi[:, 1],
                            torch.zeros(N, G + 1, dtype=D), torch.zeros(N, G + 1, dtype=torch.bool), keys=tuple(map(str, range(G + 1))))


def filtered(m, tl, P=64, how=posterior.How(), noise=5, emission=True, **more):
    with torch.no_grad():
        return particles.Filter(m.dynamics, m.emission if emission is True else emission, m.proposal, particles.Settings(particles=P, how=how, **more)).run(tl, Noise(noise))


@pytest.fixture(scope="module")
def main():
    """The main arm for four families of recordings."""
    return built("a43", moved=0.05)


# II.5, the filter

@proves("II5-11", "II1-09", "II5-05")
def test_the_filter_is_the_loop_of_the_plan(main):
    """Lines 157 to 171, computed a second time from what every step adds: a = old weights + log ratio + grouped likelihood, logZ = logsumexp(a), and
    systematic resampling with equal weights where the effective size falls below P/2."""
    tl, P = story(G=8, share=1.0), 64
    r = filtered(main, tl, P, trace=True)
    assert campaign().arm("a43")["filter"]["threshold"] == 0.5  # ESS < P/2
    logw, total, again = torch.full((1, P), -math.log(P), dtype=D) + r.gains[0], torch.zeros(1, dtype=D), []
    total, logw = torch.logsumexp(logw, -1), logw - torch.logsumexp(logw, -1, keepdim=True)
    for gain, (_, stored, log_z) in zip(r.gains[1:], r.trace):
        a = logw + gain
        total, logw = total + torch.logsumexp(a, -1), a - torch.logsumexp(a, -1, keepdim=True)
        ess = 1 / torch.exp(2 * logw).sum()
        again.append(bool(ess < P / 2))
        if again[-1]:
            logw = torch.full_like(logw, -math.log(P))
        assert torch.allclose(log_z, total, atol=1e-9) and torch.allclose(stored, logw, atol=1e-9)
    assert any(again) and not all(again) and [bool(v) for v in r.resampled] == again
    assert not r.gains[3].isnan().any() and len({int(n) for n in r.ancestors}) > 1


@proves("II5-11")
def test_a_reading_that_no_particle_supports_is_a_failure_and_no_number(main):
    tl = story()
    y = tl.y.clone()
    y[:, 3] = float("inf")
    with pytest.raises(NumericsError):
        filtered(main, replace(tl, y=y, there=torch.ones_like(tl.there)))


@proves("II5-10", "II6-02", "II2-01")
def test_every_group_is_charged_once_absent_ones_never_and_h_plus_stays_out_of_the_likelihood(main):
    """Lines 93 and 155: h- conditions the likelihood, h+ the proposal alone; new content enters one factor."""
    tl, asked = story(S=2, share=1.0), []

    class Watched:
        start = staticmethod(lambda shape, noise: torch.zeros(*shape, 1, dtype=D))

        def __call__(self, y, there, view, W, speed, s, b, h, bias, noise):
            asked.append((float(y.sum()), h.clone()))
            return torch.zeros_like(W), bias, torch.zeros_like(W)
    r = filtered(main, tl, how=posterior.How(guided=False), emission=Watched())
    want = [(float(tl.y[0, g, n].sum()), tl.h_minus[:, g, n]) for g in range(1, 6) for n in range(2)]
    assert [a for a, _ in asked] == [a for a, _ in want] and all(torch.equal(a[1], b[1]) for a, b in zip(asked, want))
    assert float(r.log_z.abs().max()) < 1e-12  # with the transition as proposal and no likelihood nothing is left
    asked.clear()
    filtered(main, replace(tl, there=torch.zeros_like(tl.there)), how=posterior.How(guided=False), emission=Watched())
    assert not asked
    other = replace(tl, h_plus=tl.h_plus + 1, first=tl.first + 1)
    same = [filtered(main, t, how=posterior.How(guided=False)) for t in (tl, other)]
    assert torch.equal(same[0].log_z, same[1].log_z)
    assert not torch.equal(filtered(main, tl).last.x.z, filtered(main, other).last.x.z)  # the proposal does read it


@proves("II5-12", "II3-11", "II1-09")
def test_a_late_reading_is_replayed_from_its_own_place_and_nothing_is_paid_twice(main):
    """Lines 115 and 173: rewind to the acquisition, replay what is now permitted, replace that suffix; what was published stays."""
    full = story(G=6, share=1.0)
    gone = replace(full, there=full.there & (torch.arange(7) != 3)[None, :, None, None], keys=("0", "1", "2", "without 3", "4", "5", "6"))
    f = particles.Filter(main.dynamics, main.emission, main.proposal, particles.Settings(particles=48))
    with torch.no_grad():
        s = particles.Session(f, Noise(5))
        before = s.advance(gone)
        kept = before.last.x.W.clone(), before.log_z.clone()
        after, fresh = s.advance(full), f.run(full, Noise(5))
    assert after.recomputed == 4 and torch.equal(after.log_z, fresh.log_z) and torch.equal(after.last.x.W, fresh.last.x.W)
    assert torch.equal(before.last.x.W, kept[0]) and torch.equal(before.log_z, kept[1]) and not torch.equal(after.log_z, kept[1])


@proves("II6-01")
def test_the_two_estimators_of_the_generative_loss(main):
    """Line 177: mean(Q - L) over paths, initial prior and every changed transition included; or minus the sum of the log normalisers."""
    tl = story(G=4, share=1.0)
    r = filtered(main, tl, 32, resample=False, how=posterior.How(True, True, True))
    path = sum(r.gains)  # log joint minus log proposal of every path
    assert len(r.gains) == 5 and float(r.gains[0].abs().max()) > 0  # the start counts too
    assert float(objectives.variational(r)[0]) == pytest.approx(-float(path.mean()), rel=1e-12)
    r = filtered(main, tl, 32)
    assert float(objectives.particle(r)) == pytest.approx(-float(r.log_z.sum()), rel=1e-12)
    arms = campaign()
    assert arms.arm("a43")["estimator"] == "variational" and arms.arm("particle_training")["estimator"] == "particle"


@proves("II2-09", "II2-12")
def test_the_individual_effect_is_drawn_once_and_a_measured_anchor_is_paid_once(main):
    tl = story(G=5, share=1.0)
    r = filtered(main, tl, 64, trace=True, threshold=0.0)
    assert all(torch.equal(x.e, r.trace[0][0].e) for x, *_ in r.trace) and float(r.trace[0][0].e.std()) > 0  # 95
    graded = replace(tl, grade=torch.where(torch.arange(6) == 4, 60.0, 0.0)[None].double(), graded=(torch.arange(6) == 4)[None])
    with torch.no_grad():
        on = particles.Filter(main.dynamics, main.emission, main.proposal, particles.Settings(particles=64, threshold=0.0, trace=True, grades=True), grade=(8.0, 5.0)).run(graded, Noise(5))
    more = [a - b for a, b in zip(on.gains, r.gains)]
    W = r.trace[3][0].W[..., 0]
    law = torch.distributions.StudentT(torch.tensor(5.0, dtype=D), W, 8.0).log_prob(torch.tensor(60.0, dtype=D))  # 97: the likelihood of that measurement, once
    assert all(float(v.abs().max()) == 0 for g, v in enumerate(more) if g != 4) and torch.allclose(more[4], law, atol=1e-9)


# II.5, what a reading says

@proves("II5-08", "II5-07")
def test_the_mixture_is_five_normals_with_diagonal_and_two_factors_on_what_was_observed(main):
    """Line 155: covariance diag(SD^2) + U U^T, the observed principal submatrix, logsumexp over five components."""
    e = main.emission
    n, D_ = 3, e.size
    b, h = torch.randn(1, n, 193, dtype=D), torch.randn(1, 128, dtype=D)
    there = torch.rand(1, D_, generator=torch.Generator().manual_seed(1)) < 0.6
    out = e.net(torch.cat([b, h[:, None].expand(1, n, 128)], -1)).unflatten(-1, (5, 1 + 4 * D_))
    logits, mean, raw, U = out[..., 0], out[..., 1:1 + D_], out[..., 1 + D_:1 + 2 * D_], out[..., 1 + 2 * D_:].unflatten(-1, (D_, 2))
    log_w, got_mean, sd, got_U = e.parameters_at(b, h)
    assert torch.allclose(log_w, torch.log_softmax(logits, -1)) and torch.allclose(got_mean, mean) and torch.allclose(got_U, U)
    assert torch.allclose(sd, torch.nn.functional.softplus(raw) + 0.2)  # positive; the floor of 0.2 is a declared addition
    from wp12_research.v4 import emissions
    keep = [p.detach().clone() for p in (e.load, e.log_width)]
    with torch.no_grad():
        e.load.zero_()  # without the lasting error of a source the density is that of the plan and nothing else
        W, speed, s, view, y = 40 + 10 * torch.rand(1, n, dtype=D), 50 + torch.rand(1, n, dtype=D), torch.ones(1, 1, dtype=D), torch.tensor([[0, 2, 3, 5]]), 40 + 10 * torch.randn(1, D_, dtype=D)
        got, _, _ = e(y, there, view, W, speed, s, b, h, e.start((1, n), Noise(1)), Noise(1))
        o, width = there[0].nonzero()[:, 0], torch.exp(e.log_width[e.row[view]]).flatten(-2)[0]
        r = (y[0] / torch.tensor(emissions.SCALE * 4, dtype=D) - e.base(W, speed, s, view)[0]) / width
        for i in range(n):
            each = [log_w[0, i, c] + MultivariateNormal(mean[0, i, c][o], (torch.diag(sd[0, i, c] ** 2) + U[0, i, c] @ U[0, i, c].T)[o][:, o]).log_prob(r[i][o]) for c in range(5)]
            assert float(got[0, i]) == pytest.approx(float(torch.logsumexp(torch.stack(each), 0) - torch.log(width[o]).sum()), abs=1e-8)
        e.load.copy_(keep[0])


@proves("II5-09", "II5-07")
def test_the_spline_law_reads_one_coordinate_after_the_other_and_knows_which_are_there():
    """Line 155: a fixed order; b, h-, availability bits and earlier observed values; no marginal by deleting outputs."""
    e = built("flow_observation", moved=0.1).emission
    n, D_ = 1, e.size
    b, h, bias = torch.randn(1, n, 193, dtype=D), torch.randn(1, 128, dtype=D), e.start((1, n), Noise(1))
    assert e.net[0].in_features == 193 + 128 + 3 * D_  # context, history, which are there, their values, which one is asked
    there = torch.zeros(1, D_, dtype=torch.bool)
    there[0, [1, 4, 6]] = True
    say = lambda y, t=there, h=h: float(e(y, t, torch.tensor([[0, 2, 3, 5]]), torch.full((1, n), 40.0, dtype=D), torch.full((1, n), 50.0, dtype=D), torch.ones(1, 1, dtype=D), b, h, bias, Noise(1))[0].sum())
    y = 40 + 5 * torch.randn(1, D_, dtype=D)
    move = lambda j: y + 9.0 * torch.nn.functional.one_hot(torch.tensor(j), D_)
    with torch.no_grad():
        assert say(move(2)) == say(y) and all(say(move(j)) != say(y) for j in (1, 4, 6)) and say(y, h=h + 1) != say(y)  # an absent coordinate is not read
        only = lambda *j: torch.isin(torch.arange(D_), torch.tensor(j))[None]
        assert say(y, only(1)) + say(y, only(4)) != pytest.approx(say(y, only(1, 4)), abs=1e-6)  # not the product of the marginals, and the pattern is an input
        grid = torch.linspace(-400, 500, 6001, dtype=D)
        view, one = torch.tensor([[0, 2, 3, 5]]).expand(6001, 4), torch.ones(6001, 1, dtype=D)
        at = y.expand(6001, D_).clone()
        at[:, 4] = grid
        dense = lambda t: e(at, t.expand(6001, D_), view, 40 * one, 50 * one, one, b.expand(6001, n, 193), h.expand(6001, 128), bias.expand(6001, n, -1), Noise(1))[0][:, 0]
        assert float(torch.trapezoid(torch.exp(dense(only(4))), grid / e.scale[4])) == pytest.approx(1, abs=2e-3)


# II.2, memories

@proves("II2-16", "II2-17", "II-02")
def test_the_bridge_memory_of_v32_is_the_one_of_the_plan():
    """Line 99: m = 0 at the start, two residual blocks of width 128 on [m, W, v, context], drift 32 and diffusion 32 x 4, Euler-Maruyama, and
    alpha tanh(g(m)) on the log rate with alpha = 2 sigmoid(a), a = -2, g 32-64-1; alpha = 0 is V3.1."""
    from types import SimpleNamespace
    m = memory.BridgeMemory(contexts=3, dtype=D)
    assert m.enter.in_features == 32 + 1 + 1 + 3 and m.enter.out_features == 128 and len(m.blocks) == 2 and m.drift.out_features == 32 and m.spread.out_features == 32 * 4
    assert widths(m.g) == [32, 64, 1] and float(m.raw_alpha.detach()) == -2.0
    start, effect = m.start(torch.ones(1, 5, dtype=D))
    assert not start.any() and start.shape == (1, 5, 32)
    M = torch.randn(1, 5, 32, dtype=D)
    with torch.no_grad():
        want = 2 / (1 + math.exp(2)) * torch.tanh(m.g(M)[..., 0])
        assert torch.allclose(m.modulation(M), want) and not memory.BridgeMemory(contexts=3, fixed_alpha=0.0, dtype=D).modulation(M).any()
        x, C = SimpleNamespace(W=torch.full((1, 5), 50.0, dtype=D), v=torch.randn(1, 5, dtype=D), M=M), torch.randn(1, 3, dtype=D)
        at = lambda d: m.move(x, torch.full((1, 1), d, dtype=D), Noise(2), C)
        a, b = at(0.04), at(0.01)  # with one draw of the innovations: f d + G sqrt(d) xi
        noise = ((a - M) - 4 * (b - M)) / (0.2 - 4 * 0.1)
        f = ((a - M) - 0.2 * noise) / 0.04
        assert torch.allclose(at(0.09), M + 0.09 * f + 0.3 * noise, atol=1e-9) and torch.linalg.matrix_rank(torch.cat([m.move(x, torch.full((1, 1), 0.01, dtype=D), Noise(k), C) - M - 0.01 * f for k in range(8)])[:, 0]) == 4


@proves("II2-20", "II2-21")
def test_the_neural_cde_advances_time_before_content_with_four_steps_of_runge_kutta():
    """Line 101, integrated a second time here: 32 channels, exposure and release time; two linear pieces per release, four RK4 substeps each."""
    net = memory.CDEHistory().double()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, dtype=D, generator=torch.Generator().manual_seed(1)))
        h, there = torch.randn(1, 4, 128, dtype=D), torch.tensor([[True, False, True, True]])
        s, release = torch.tensor([[0.1, 0.2, 0.25, 0.4]], dtype=D), torch.tensor([[1.0, 2.0, 4.0, 5.0]], dtype=D)
        H, X = net.first.expand(1, 128), torch.zeros(1, 34, dtype=D)
        for g in range(4):
            time = X.clone()
            time[:, 32], time[:, 33] = s[:, g], release[:, g]
            content = time.clone()
            if there[0, g]:
                content[:, :32] = net.squeeze(h[:, g])  # without a reading the last one is held
            for to in (time, content):
                dX, X = to - X, to
                f = lambda H: net.slope(H, dX)
                for _ in range(4):
                    k1 = f(H)
                    k2 = f(H + k1 / 8)
                    k3 = f(H + k2 / 8)
                    H = H + (k1 + 2 * k2 + 2 * k3 + f(H + k3 / 4)) / 24
            assert torch.allclose(net(h, there, s, release)[:, g], net.leave(H), atol=1e-10)
        later = h.clone()
        later[:, 3] += 5
        assert torch.equal(net(later, there, s, release)[:, :3], net(h, there, s, release)[:, :3])  # no point of the future


# II.3, the solver

@proves("II3-09")
def test_no_step_is_longer_than_the_plan_allows_and_each_ends_at_the_acquisition():
    assert campaign().arm("a43")["model"]["max_step"] == 0.05  # 115
    s0, s1 = torch.tensor([0.0, 0.31], dtype=D), torch.tensor([0.12, 0.31], dtype=D)
    d = dynamics.mesh(s0, s1, 0.05)
    assert float(d.max()) <= 0.05 + 1e-12 and torch.allclose(d.sum(1), s1 - s0, atol=1e-12)


@proves("II3-10", "II4-11")
def test_coarse_and_fine_solutions_share_their_brownian_increments_by_summation():
    """Line 115: coupled by summation. Line 147: an event-driven reference with a declared bound of the intensity."""
    main = built("a43", moved=0.02).dynamics
    seen, step = {}, main.step
    y, _, _ = particles.StartProposal.draw(particles._Size(main.prior.size), main.prior, None, torch.zeros(1, dtype=torch.bool), torch.zeros(1, 64, dtype=D), 8, Noise(1), posterior.How(guided=False)), 0, 0
    x, ctx, s = main.prior.unpack(y[0], y[1], D), torch.zeros(1, 64, dtype=D), torch.zeros(1, 1, dtype=D)

    def watched(x, ctx, s, d, noise, choice=None):
        if choice is not None:
            seen.setdefault(round(float(d.max()), 4), []).append(choice.xi)
        return step(x, ctx, s, d, noise, choice)
    main.step = watched
    try:
        refine.refine(main, x, ctx, s, 0.2, Noise(3))
    finally:
        del main.step
    fine = torch.stack(seen[0.0125]) * math.sqrt(0.0125)  # increments of the Brownian motion
    for d, n in ((0.025, 2), (0.05, 4), (0.1, 8)):
        assert torch.allclose(torch.stack(seen[d]) * math.sqrt(d), fine.unflatten(0, (-1, n)).sum(1), atol=1e-12)
    with pytest.raises(NumericsError, match="declared bound"):
        refine.refine(main, x, ctx, s, 0.2, Noise(3), jump_bound=1e-9)
    assert SCALES.jump == main.scales.jump
