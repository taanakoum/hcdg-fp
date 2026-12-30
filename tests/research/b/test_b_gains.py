"""Labels of usefulness, the networks that predict them, and the way into the router."""

import math

import numpy as np
import pytest
import torch
from b_small import evidence

from wp13_evidence import gains, router, views

D = torch.float64


def test_contrasts_have_the_sign_of_the_task_file():
    """XOR: each source alone is useless, both together give log 2"""
    l = torch.full((1, 8), math.log(2), dtype=D)
    l[0, [3, 7]] = 0.0
    edges, faces = torch.ones(1, 12, dtype=torch.bool), torch.ones(1, 6, dtype=torch.bool)
    g, i = gains.contrasts(l, 2.0, edges, faces)
    at = lambda m, s: views.EDGES.index((m, s, s | 1 << m))
    assert float(g[0, at(0, 0)]) == 0 and float(g[0, at(0, 2)]) == pytest.approx(math.log(2) / 2)
    face = next(k for k, f in enumerate(views.FACES) if f[:3] == (0, 1, 0))
    assert float(i[0, face]) == pytest.approx(math.log(2) / 2)
    edges[0, at(0, 2)] = False
    assert torch.isnan(gains.contrasts(l, 2.0, edges, faces)[0][0, at(0, 2)])


def test_dividends_rebuild_every_view_gain_and_interaction():
    """The seven dividends carry exactly the information of the eight losses; singles are first gains, pairs the first interactions, the triple V3's residual"""
    l = torch.randn(7, 8, generator=torch.Generator().manual_seed(0), dtype=D)
    ok = torch.ones(7, 12, dtype=torch.bool), torch.ones(7, 6, dtype=torch.bool)
    g, i = gains.contrasts(l, 1.0, *ok)
    d = gains.dividends(-l)
    F = gains.EvidenceField
    v = F.value(d)
    assert torch.allclose(v, l[:, :1] - l) and torch.allclose(F.gain(v), g) and torch.allclose(F.pairs(v), i)
    for m in range(3):
        assert torch.allclose(d[:, views.SUBSETS.index(1 << m)], g[:, views.EDGES.index((m, 0, 1 << m))])
    assert torch.allclose(d[:, views.SUBSETS.index(3)], i[:, next(k for k, f in enumerate(views.FACES) if f[:3] == (0, 1, 0))])
    assert torch.allclose(d[:, 6], gains.third_order(i))


def test_the_field_never_contradicts_itself_and_the_direct_network_does():
    """Going from nothing to everything must give one total, in whatever order the sources are added"""
    x = evidence()
    torch.manual_seed(0)
    field, direct = gains.EvidenceField(32).eval(), gains.GainNet(32).eval()
    orders = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    def totals(g):
        out = []
        for o in orders:
            s, total = 0, 0.0
            for m in o:
                total, s = total + g[..., views.EDGES.index((m, s, s | 1 << m))], s | 1 << m
            out.append(total)
        return torch.stack(out).std(0).max()
    with torch.no_grad():
        assert float(totals(field(x).gain)) < 1e-5 < 1e-3 < float(totals(direct(x).gain))


def test_shapes_and_sizes_of_the_registered_networks():
    net, pair = gains.GainNet(256), gains.PairNet(256)
    assert [m for m in net.net if isinstance(m, torch.nn.Linear)][0].in_features == 786
    assert [m.out_features for m in net.net if isinstance(m, torch.nn.Linear)] == [256, 128, 2]
    assert pair.p.weight.shape == (16, 256) and pair.d.weight.shape == (16, 512) and pair.p.bias is None and pair.d.bias is None
    x = evidence(d=256)
    p = net(x)
    p = p.detach()
    assert p.gain.shape == (5, 3, 12) and float(p.logvar.min()) >= -6 and float(p.logvar.max()) <= 4
    # the pair formula by hand for one face
    m, n, s = views.FACES[4][:3]
    dq = torch.cat([x.q[2, 1], x.h[2, s]]) @ pair.d.weight.T
    assert float(pair(x)[2, 1, 4]) == pytest.approx(float(((x.e[2, m] @ pair.p.weight.T) * (x.e[2, n] @ pair.p.weight.T) * dq).sum() / 4), rel=1e-4)


def test_conditional_utility_is_the_gain_given_the_others():
    p = gains.Predicted(torch.arange(12.0)[None, None], torch.zeros(1, 1, 12))
    u = gains.modifier("conditional", p)
    for s in range(8):
        for m in range(3):
            rest = s & ~(1 << m)
            assert float(u[0, s, 0, m]) == views.EDGES.index((m, rest, rest | 1 << m))


def test_expansion_adds_half_of_every_present_interaction_once():
    g, i = torch.zeros(1, 1, 12), torch.zeros(1, 1, 6)
    for m, v in enumerate((1.0, 2.0, 4.0)):
        g[0, 0, views.EDGES.index((m, 0, 1 << m))] = v
    first = {f[:2]: k for k, f in enumerate(views.FACES) if f[2] == 0}
    for k, v in ((0, 1), 0.2), ((0, 2), 0.4), ((1, 2), 0.8):
        i[0, 0, first[k]] = v
    u = gains.modifier("expansion", gains.Predicted(g, g), i)
    assert u[0, 7, 0].tolist() == pytest.approx([1 + 0.3, 2 + 0.5, 4 + 0.6]) and u[0, 3, 0, :2].tolist() == pytest.approx([1.1, 2.1])


def test_absent_sources_leave_a_finite_gradient_in_the_encoder():
    """Regression: two absent observations are equal, and the root of a zero distance has no slope"""
    x = evidence()
    x.e[0], x.recent[0], x.there[0], x.recent_there[0] = 0, 0, False, False
    for net in (gains.EvidenceField(32), gains.GainNet(32), gains.PairNet(32), gains.QualityGate(32)):
        x.e, x.h, x.q, x.recent = (v.detach().requires_grad_() for v in (x.e, x.h, x.q, x.recent))
        y = net(x)
        (y if torch.is_tensor(y) else y.gain + (0 if y.interaction is None else y.interaction.sum())).sum().backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in (x.e, x.h, x.q, x.recent, *net.parameters()))


def test_transfer_uncertainty_only_lowers_utility():
    x = evidence()
    p = gains.EvidenceField(32).eval()(x)
    a, b = gains.modifier("conditional", p), gains.modifier("conditional", p, lam=1.0)
    assert (b < a).all()


def test_quasi_likelihood_finds_mean_and_variance_and_ignores_invalid_edges():
    k = torch.Generator().manual_seed(0)
    g = 0.7 + 0.3 * torch.randn(1000, 1, 12, generator=k, dtype=D)
    g[::3, :, 5] = math.nan
    u, v = torch.zeros((), dtype=D, requires_grad=True), torch.zeros((), dtype=D, requires_grad=True)
    opt = torch.optim.Adam([u, v], lr=0.1)
    for _ in range(150):
        opt.zero_grad()
        loss, _ = gains.utility_loss(gains.Predicted(u.expand(1000, 1, 12), v.expand(1000, 1, 12)), g, None)
        loss.backward()
        opt.step()
    assert float(u.detach()) == pytest.approx(0.7, abs=0.015) and float(torch.exp(v.detach())) == pytest.approx(0.09, rel=0.05)
    assert gains.utility_loss(gains.Predicted(u, v), torch.full((2, 1, 12), math.nan), None) == (None, {})


def test_teacher_spread_gives_the_variance_between_teachers():
    k = torch.Generator().manual_seed(1)
    df, true = 2, 0.25
    s2 = true * torch.distributions.Chi2(df).sample((3000, 1, 12)).double() / df
    v = torch.zeros((), dtype=D, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.05)
    zero = torch.zeros(3000, 1, 12, dtype=D)
    for _ in range(300):
        opt.zero_grad()
        gains.utility_loss(gains.Predicted(zero, zero, transfer=v.expand(3000, 1, 12)), zero, None, None, (s2, df))[0].backward()
        opt.step()
    assert float(torch.exp(v.detach())) == pytest.approx(true, rel=0.06) and k is not None


# routing

def reveal(q=2, a=3, f=4, t=5, d=32, seed=0):
    k = torch.Generator().manual_seed(seed)
    tokens, mask = torch.randn(q, f, t, d, generator=k), torch.ones(q, f, t, dtype=torch.bool)
    mask[0, 1, 3:] = False
    source, member = torch.tensor([[0, 1, 2, -1]] * q), torch.ones(q, 1, f, dtype=torch.bool)
    return torch.randn(q, a, d, generator=k), tokens, mask, source, member


def test_router_formula_by_hand():
    torch.manual_seed(0)
    net = router.Router(32, 4, 64, 0.0).eval()
    q, tokens, mask, source, member = reveal()
    member[0, 0, 2] = False
    u = torch.randn(2, 1, 3, 3)
    with torch.no_grad():
        y, mass = net(q, tokens, mask, source, member, u, beta=2.0, tau=0.25)
        flat = net.memory_norm(tokens[0].reshape(-1, 32))
        Q, K, V = net.q(net.norm(q[0, 1])).view(4, 8), net.k(flat).view(-1, 4, 8), net.v(flat).view(-1, 4, 8)
        ok = (mask[0] & member[0, 0][:, None]).reshape(-1)
        count, out = {0: 5, 1: 3, 3: 5}, []
        for h in range(4):
            logit = []
            for j in range(20):
                s = j // 5
                logit.append(float(Q[h] @ K[j, h]) / math.sqrt(8) - math.log(count.get(s, 1)) + (2 * math.tanh(float(u[0, 0, 1, s]) / 0.25) if s < 3 else 0.0))
            z = torch.tensor(logit).masked_fill(~ok, -math.inf)
            w = torch.softmax(torch.cat([z, torch.zeros(1)]), 0)
            out.append(w[:-1] @ V[:, h])
        x = q[0, 1] + net.out(torch.cat(out))
        assert torch.allclose(y[0, 0, 1], x + net.ff(x), atol=1e-5)
    assert torch.allclose(mass.sum(-1), torch.ones(2, 1, 3)) and float(mass[0, 0, :, 2].max()) == 0


def test_beta_zero_is_plain_attention_and_utility_moves_weight_monotonically():
    torch.manual_seed(0)
    net = router.Router(32, 4, 64, 0.0).eval()
    r = reveal()
    with torch.no_grad():
        plain, m0 = net(*r)
        zero, _ = net(*r, torch.randn(2, 1, 3, 3), beta=0.0)
        assert torch.equal(plain, zero)
        u, last = torch.zeros(2, 1, 3, 3), None
        for v in (-2.0, -0.5, 0.0, 0.5, 2.0):
            u[..., 1] = v
            mass = net(*r, u, beta=1.0, tau=1.0)[1][..., 1]
            assert last is None or (mass > last).all()
            last = mass
        assert (mass > 0).all() and m0 is not None


def test_a_concealed_source_cannot_be_read():
    torch.manual_seed(0)
    net = router.Router(32, 4, 64, 0.0).eval()
    q, tokens, mask, source, member = reveal()
    member[:, 0, 1] = False
    other = tokens.clone()
    other[:, 1] = 1e3
    with torch.no_grad():
        assert torch.equal(net(q, tokens, mask, source, member)[0], net(q, other, mask, source, member)[0])
        nothing = net(q, tokens, mask, source, torch.zeros_like(member))
    assert torch.isfinite(nothing[0]).all() and torch.allclose(nothing[1][..., -1], torch.ones(2, 1, 3))


def test_local_utility_is_zero_without_support_and_consistent_with_it():
    torch.manual_seed(0)
    field, adapter = gains.EvidenceField(32).eval(), gains.LocalAdapter()
    with torch.no_grad():
        p = field(evidence(seed=1))
        none = adapter.fit(p.features[:0], p.gain[:0].double())
        assert torch.equal(adapter.apply(p, none).gain, p.gain)
        # labels made of the shared gain plus a real local part in the span of the features are recovered
        c = torch.randn(3, 64) * 0.2
        true = adapter.apply(p, c)
        fit = adapter.fit(p.features, (true.gain - p.gain).double())
        better = adapter.apply(p, fit)
        assert float((better.gain - true.gain).abs().mean()) < 0.35 * float((p.gain - true.gain).abs().mean())
        total = lambda g, o: sum(g[..., views.EDGES.index(e)] for e in o)
        assert torch.allclose(total(better.gain, [(0, 0, 1), (1, 1, 3), (2, 3, 7)]), total(better.gain, [(2, 0, 4), (1, 4, 6), (0, 6, 7)]), atol=1e-5)


def test_shuffled_labels_keep_their_values_and_lose_their_queries():
    from wp13_evidence import teacher
    rng = np.random.default_rng(0)
    rows = {(f"synthetic/W1/P{i}/end", 0): teacher.Row(*(rng.normal(size=(2, n)) for n in (12, 6, 12, 12)), 1) for i in range(30)}
    t = teacher.GainTable({"synthetic": ()}, rows, {})
    s = t.shuffled(17)
    a, b = (np.stack([v.gain[:, 0] for v in x.rows.values()]) for x in (t, s))
    assert not np.array_equal(a, b) and np.allclose(np.sort(a, 0), np.sort(b, 0))


def test_the_strength_of_the_local_part_is_learned_from_the_source_alone():
    """Regression: the episodes existed and nothing called them, so the default strength was used everywhere"""
    from wp13_evidence import adaptation, common
    torch.manual_seed(0)
    field, a = gains.EvidenceField(32).eval(), [common.splits.asset(f"x/{k}") for k in "abcdef"]
    source, target, domain = a[:4], a[4:], {k: ("x", "one" if i < 4 else "two") for i, k in enumerate(a)}
    with torch.no_grad():
        c = torch.randn(3, 64) * 0.2
        p = {k: field(evidence(seed=i)) for i, k in enumerate(a)}
        local = {k: (v, gains.LocalAdapter().apply(v, c).gain.double()) for k, v in p.items()}  # a local part that all assets share
        noise = {k: (v, v.gain.double() + torch.randn(v.gain.shape, dtype=D)) for k, v in p.items()}  # nothing that an asset could tell about another
    teach = lambda data, who=a: adaptation.learned(data, who, target, domain, 17, steps=20)
    (one, how), (other, _) = teach(local), teach(noise)
    assert how["learned"] and (how["source"], how["episodes"], how["seen_by_the_field"]) == (4, 20, True)  # the target was offered and did not take part
    start = float(gains.LocalAdapter().log_strength)
    assert float(one.log_strength) < start < float(other.log_strength)  # trusted where it helps, held back where it is noise
    two, _ = teach({k: (v, g if k in source else -50 * g) for k, (v, g) in local.items()})
    assert torch.equal(one.log_strength, two.log_strength)
    stay, why = teach(local, [a[0], *target])
    assert float(stay.log_strength) == start and why == dict(learned=False, reason="no_domain_with_two_assets")


def test_the_learned_strength_stands_beside_the_default_one():
    from wp13_evidence import report
    row = lambda name, value, draw, both: dict(dataset="matwi", budget=1, draw=draw, status="scored", strength=name, value=value, target_seen=False, chosen="both",
                                               errors=dict(shared=dict(a=1.0, b=2.0), both=dict(zip("ab", both))))
    rows = report.local_utility([row("default", 2.7, 0, (0.8, 1.8)), row("default", 2.7, 1, (0.6, 2.0)), row("learned", 0.5, 0, (0.5, 1.5)), dict(dataset="cwru", status="unsupported", reason="fewer")])
    got = {(r["strength"], r["way"]): r for r in rows if r.get("way")}
    assert got["default", "both"]["error"] == pytest.approx(1.3) and got["default", "both"]["against_shared"] == pytest.approx(0.2) == pytest.approx(got["default", "chosen"]["against_shared"])
    assert got["learned", "both"]["against_shared"] == 0.5 and got["learned", "shared"]["value"] == 0.5 and rows[-1] == dict(dataset="cwru", budget=None, reason="fewer")
