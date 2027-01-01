"""The learned proposal and the filter around it (V4, II.5 and II.6): exact ratios, one joint mixture, correct gradients, replay."""

import math
from dataclasses import replace

import pytest
import torch
from v4_kit import D, FAMILIES, dyn, model, released, run, shake

from wp12_research.process import Noise, NumericsError
from wp12_research.v4 import emissions, filter as particles, objectives, posterior
from wp12_research.v4.posterior import How

LAWS = ("gamma", "flow", "jumps")


def test_the_reference_mixture_of_the_specification_corrects_its_proposal():
    p, q = torch.tensor([0.2, 0.3, 0.5], dtype=D).log(), torch.tensor([0.8, 0.1, 0.1], dtype=D).log()
    lik, w = torch.tensor([0.7, 0.3, 0.1], dtype=D), torch.exp(posterior.mixture_ratio(p, q, How()))
    mix = 0.9 * q.exp() + 0.1 * p.exp()
    assert abs(float((mix * w * lik).sum() - (p.exp() * lik).sum())) < 1e-12


@pytest.mark.parametrize("how", [How(), How(pure=True, path=True)])
def test_the_start_carries_the_exact_ratio_of_all_its_variables(how):
    """E_q[p / q f] = E_p[f] for the wear, the hidden state, the individual effect and the regime together."""
    d = dyn()
    q = shake(posterior.StartProposal(d.prior).double(), 0.2)
    ctx, h, P = d.context(torch.zeros(1, 0, dtype=D)), torch.randn(1, 128, dtype=D, generator=torch.Generator().manual_seed(1)), 60_000
    with torch.no_grad():
        x, k, draw = q.draw(d.prior, h, torch.tensor([True]), ctx, P, Noise(1), how)
        y, j, plain = q.draw(d.prior, h, torch.tensor([True]), ctx, P, Noise(2), replace(how, guided=False))
    assert (plain.ratio == 0).all()
    w = torch.exp(draw.ratio[0])
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    assert abs(float(w.mean()) - 1) < 5 / math.sqrt(ess) and ess < 0.9 * P  # corrected, and not trivially so
    if not how.pure:
        assert w.max() <= 10 + 1e-9  # one tenth of the transition bounds every weight
    for f in (lambda v, c: v[..., 0], lambda v, c: v[..., 5] ** 2, lambda v, c: v[..., 70], lambda v, c: (c == 1).double()):
        a, b = f(x, k)[0], f(y, j)[0]
        assert abs(float((w * a).sum() / w.sum() - b.mean())) < 6 * float(a.std()) / math.sqrt(ess)


def test_a_tool_without_a_visible_reading_starts_from_the_prior():
    d, e, q = model()
    shake(q, 0.3)
    tl = released(N=2)
    tl = replace(tl, there=tl.there & torch.tensor([True, False])[:, None, None, None])
    a, b = run((d, e, q), tl), run((d, e, q), tl, how=How(False))
    assert torch.equal(a.start[0][1], b.start[0][1]) and not torch.equal(a.start[0][0], b.start[0][0])
    assert torch.equal(a.last.x.W[1], b.last.x.W[1]) and float(a.log_z[1]) == 0  # and nothing on its way is guided
    moved = run((d, e, q), replace(tl, first=tl.first + 5, h_plus=tl.h_plus + 5))
    assert torch.equal(a.last.x.W[1], moved.last.x.W[1])


@pytest.mark.parametrize("law,tilt", [("gamma", True), ("flow", True), ("jumps", True), ("jumps", False)])
def test_a_proposal_changes_the_effort_and_not_the_answer(law, tilt):
    """Same evidence and same posterior wear with the learned proposal (random weights, so a bad one) and with the transition."""
    d, e, q = model(law, tilt=tilt, seed=2)
    shake(d, 0.15), shake(q, 0.1)
    tl = released(N=1, G=3, share=0.4, seed=4)
    a, b = [], []
    with torch.no_grad():
        for r in range(6):
            a.append(run((d, e, q), tl, 1500, noise=Noise(10 + r))), b.append(run((d, e, q), tl, 1500, How(False), Noise(30 + r)))
    z = lambda rs: torch.stack([r.log_z[0] for r in rs])
    W = lambda rs: torch.stack([(torch.exp(r.last.logw) * r.last.x.W[..., 0]).sum() for r in rs])
    for f in (z, W):
        gap, se = float(f(a).mean() - f(b).mean()), math.sqrt(float(f(a).var() / 6 + f(b).var() / 6))
        assert abs(gap) < 4 * se + 0.02, (law, tilt, gap, se)
    assert any(not torch.equal(x.last.x.W, y.last.x.W) for x, y in zip(a, b))


def test_held_discrete_draws_have_the_gradient_of_the_exact_sum():
    """Four regimes, one likelihood each: log Z by enumeration against draws from the law and against draws from a proposal."""
    theta = torch.tensor([0.3, -0.5, 0.1, 0.8], dtype=D).requires_grad_()
    ll, other = torch.tensor([-1.0, 0.5, -2.0, 0.2], dtype=D), torch.tensor([1.0, 0.0, 0.5, -1.0], dtype=D)
    lp = lambda: torch.log_softmax(theta, -1)
    exact = torch.autograd.grad(torch.logsumexp(lp() + ll, -1), theta)[0]
    n, u = 400_000, Noise(1).uniform((400_000,))
    k = posterior.pick(lp().expand(n, -1), u)
    law = torch.logsumexp(ll[k] + posterior.from_law(lp()[k], How()), 0)
    assert torch.allclose(torch.autograd.grad(law, theta)[0], exact, atol=5e-3)
    q = torch.log_softmax(other, -1)
    k = posterior.pick(torch.logaddexp(math.log(0.9) + q, math.log(0.1) + lp()).expand(n, -1), u)
    guided = torch.logsumexp(ll[k] + posterior.mixture_ratio(lp()[k], q[k], How()), 0)
    assert torch.allclose(torch.autograd.grad(guided, theta)[0], exact, atol=5e-3)
    assert abs(float((guided - law).detach())) < 0.01  # the value is that of the evidence either way


def test_the_variational_loss_is_a_bound_and_its_gradient_that_of_the_exact_mean():
    """Tiny problem with one discrete and one normal draw: E_q[Q - L] by enumeration and quadrature against sampled paths with the zero-valued term."""
    from types import SimpleNamespace
    phi = torch.tensor([0.4, -0.2, 0.6], dtype=D).requires_grad_()
    prior, means = torch.tensor([0.5, 0.5], dtype=D).log(), torch.tensor([-1.0, 2.0], dtype=D)
    y = 1.3

    def gain(k, eps):  # k ~ softmax(phi[:2]), x = phi[2] + eps; p(x | k) = N(mean_k, 1), p(y | x) = N(x, 1)
        lq = torch.log_softmax(phi[:2], -1)[k] - 0.5 * eps ** 2
        x = phi[2] + eps
        return prior[k] - 0.5 * (x - means[k]) ** 2 - 0.5 * (y - x) ** 2 - lq
    e = torch.linspace(-8, 8, 4001, dtype=D)
    w = torch.exp(-0.5 * e ** 2) / torch.exp(-0.5 * e ** 2).sum()
    exact = -sum(torch.log_softmax(phi[:2], -1)[k].exp() * (w * gain(torch.full((4001,), k), e)).sum() for k in (0, 1))
    g = torch.autograd.grad(exact, phi)[0]
    n = 400_000
    k = posterior.pick(torch.log_softmax(phi[:2], -1).expand(n, -1), Noise(1).uniform((n,)))
    a = gain(k, Noise(2).normal((n,)))[None]
    lq = torch.log_softmax(phi[:2], -1)[k][None]
    value, _ = objectives.variational(SimpleNamespace(gains=[a], discrete=[lq], lefts=[]))
    assert abs(float((value - exact).detach())) < 0.01 and torch.allclose(torch.autograd.grad(value, phi)[0], g, atol=0.02)


def test_support_that_is_missing_cannot_be_created_by_logits():
    lp = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=D).log()
    out = posterior.tilted(lp, torch.tensor([-50.0, 0.0, 90.0, 90.0]))
    assert torch.isneginf(out[2:]).all() and abs(float(out.exp().sum()) - 1) < 1e-12 and out[0] < out[1]


# the filter

@pytest.mark.parametrize("law", LAWS)
def test_a_restart_from_any_checkpoint_gives_the_same_numbers(law):
    d, e, q = model(law, tilt=True)
    shake(q, 0.1)
    tl = released(N=1, G=5, seed=2)
    f = particles.Filter(d, e, q, particles.Settings(particles=48, keep="all"))
    with torch.no_grad():
        whole = f.run(tl, Noise(5))
        for g in (0, 2, 4):
            part = f.run(tl, Noise(5), whole.checkpoints[g])
            assert torch.equal(part.last.x.W, whole.last.x.W) and torch.equal(part.last.x.z, whole.last.x.z) and torch.equal(part.log_z, whole.log_z)
            assert torch.equal(part.last.x.bias, whole.last.x.bias) and torch.equal(part.last.ancestor, whole.last.ancestor)


def test_a_late_reading_rewinds_replaces_the_suffix_and_is_paid_once():
    d, e, q = model()
    shake(q, 0.1)
    full = replace(released(N=1, G=5, seed=2), keys=("0", "1", "2", "3", "4", "5"))
    before = replace(full, there=full.there & (torch.arange(6) != 3)[None, :, None, None], keys=("0", "1", "2", "3'", "4", "5"))
    cut = lambda tl, g: replace(tl, **{n: getattr(tl, n)[:, :g + 1] for n in ("s", "C", "y", "there", "view", "early", "h_minus", "h_plus", "grade", "graded")}, keys=tl.keys[:g + 1])
    f = particles.Filter(d, e, q, particles.Settings(particles=48))
    with torch.no_grad():
        s = particles.Session(f, Noise(5))
        early = s.advance(cut(before, 4))
        sealed = early.last.x.W.clone()
        out = s.advance(full)
        fresh = f.run(full, Noise(5))
        assert out.recomputed == 3 and torch.equal(out.last.x.W, fresh.last.x.W) and torch.equal(out.log_z, fresh.log_z)
        assert torch.equal(early.last.x.W, sealed)  # what was published stays
        assert s.advance(full).recomputed == 0


def test_the_future_changes_nothing_before_it_and_no_reading_leaves_the_prior():
    d, e, q = model()
    tl = released(N=2, G=5)
    y = tl.y.clone()
    y[:, 4:] += 100
    with torch.no_grad():
        a, b = (run((d, e, q), t, keep="all") for t in (tl, replace(tl, y=y)))
        assert torch.equal(a.checkpoints[3].x.W, b.checkpoints[3].x.W) and not torch.equal(a.log_z, b.log_z)
        none = run((d, e, q), replace(tl, there=torch.zeros_like(tl.there)))
    assert (none.log_z == 0).all() and torch.equal(none.last.logw, torch.full_like(none.last.logw, -math.log(64)))


def test_equal_exposure_does_not_mean_equal_availability():
    """Two groups at one position: the forecast of that position may use the first, which had arrived, and not the second."""
    d, e, q = model()
    tl = released(N=1, G=3, S=2, share=1.0)
    tl = replace(tl, early=torch.tensor([[[True, False]]]).expand(1, 4, 2).clone())
    y = tl.y.clone()
    y[:, 2, 1] += 40  # the later group of position 2
    with torch.no_grad():
        a, b = (run((d, e, q), t, wanted=(2,)) for t in (tl, replace(tl, y=y)))
        assert torch.equal(a.early[2][1], b.early[2][1]) and torch.equal(a.early[2][0].bias, b.early[2][0].bias)
        assert not torch.equal(a.last.logw, b.last.logw)
        y = tl.y.clone()
        y[:, 2, 0] += 40
        assert not torch.equal(run((d, e, q), replace(tl, y=y), wanted=(2,)).early[2][1], a.early[2][1])


def test_resampling_keeps_every_linked_part_of_a_particle_together():
    d, e, q = model()
    tl = released(N=1, G=4, share=1.0, seed=6)
    with torch.no_grad():
        r = run((d, e, q), tl, 256, threshold=1.0)
    assert all(bool(v.all()) for v in r.resampled)
    c = r.last
    assert torch.equal(c.x.W[..., 0], c.lineage[-1]) and all((b >= a).all() for a, b in zip(c.lineage, c.lineage[1:]))  # one unbroken life each
    first = {int(a): float(w) for a, w in zip(torch.arange(256), run((d, e, q), tl, 256, keep="all").checkpoints[0].x.W[0, :, 0])}
    assert all(first[int(a)] == float(w) for a, w in zip(c.ancestor[0], c.lineage[0][0]))
    assert torch.equal(c.x.e[0][c.ancestor[0] == c.ancestor[0][0]].std(0) if (c.ancestor[0] == c.ancestor[0][0]).sum() > 1 else torch.zeros(16, dtype=D), torch.zeros(16, dtype=D))


def test_no_support_fails_with_a_reason():
    d, e, q = model()
    tl = released(N=1, G=2)
    y = tl.y.clone()
    y[tl.there] = float("inf")
    with pytest.raises((NumericsError, ArithmeticError)):
        run((d, e, q), replace(tl, y=y))


def test_gradient_checkpoints_change_nothing():
    grads = []
    for save in (False, True):
        d, e, q = model()
        r = run((d, e, q), released(), 16, checkpoint_gradients=save)
        objectives.particle(r).backward()
        grads.append(torch.cat([p.grad.flatten() for m in (d, e) for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(*grads, atol=1e-10)


def test_float32_networks_agree_with_double_ones():
    a, b = model(double=False), model(double=True)
    for m, n in zip(a, b):
        n.load_state_dict({k: v.to(n.state_dict()[k].dtype) for k, v in m.state_dict().items()})
    tl = released(seed=3)
    with torch.no_grad():
        x = run(a, tl, 64, resample=False)
        y = run(b, tl, 64, resample=False)
    assert torch.allclose(x.log_z, y.log_z, atol=1e-3) and torch.allclose(x.last.x.W, y.last.x.W, atol=1e-3)
    assert x.last.x.W.dtype == x.log_z.dtype == D and x.last.x.z.dtype == torch.float32
    assert emissions.Emission("mixture", 7, FAMILIES).size == 16


def test_a_held_draw_leaves_no_gradient_behind_and_keeps_its_density():
    """The density behind a held draw is a constant of the weight. The weight still says what it is, and the law still learns from it."""
    parts = model("jumps", tilt=True)
    [shake(p) for p in parts]
    tl, (d, e, q) = released(), parts
    out = run(parts, tl, P=24)
    out.log_z.sum().backward()
    assert all(p.grad is None or not p.grad.abs().any() for p in q.parameters())
    assert all(any(p.grad is not None and p.grad.abs().any() for p in net.parameters()) for net in (d.drift, d.rate, d.generator, d.intensity, e))
    with torch.no_grad():
        again = run(parts, tl, P=24)
    assert torch.equal(out.log_z, again.log_z)
    free = run(parts, tl, P=24, how=posterior.How(True, True, True), resample=False)
    assert torch.autograd.grad(free.last.logw.sum(), q.path.flow.blocks[0].net[0].weight)[0].abs().any()  # draws that carry a gradient still do
