"""Every formula of the plan, computed a second time.

The value that is expected is worked out here from the wording of the plan (`l. n` is the line), with plain loops, SciPy or autograd, and without the function under test. Where the code does more
than the wording, for numerical reasons, the decision that says so is named. Networks and capacities are judged in `test_b_v5_plan.py`, the scores of V3 in `../test_b_plan.py`.
"""

import math
from itertools import permutations
from types import SimpleNamespace as Bag

import numpy as np
import pytest
import torch
from scipy import integrate, stats
from torch import nn

from wp13_evidence import heads, pretrain, registry, scores
from wp13_evidence.backbone import Backbone
from wp13_evidence.targets import CENSORED, INTERVAL, OBSERVED, Target, TaskFit
from wp13_evidence.v5 import comparators, domain, evidence_graph as graphs, experts, flows, imputation, latent, lifetime, model, objectives, report, tasks, teachers, utility
from wp13_evidence.views import EDGES, FACES

F64 = torch.float64
SUBSETS = range(8)
inside = lambda a, t: a & ~t == 0
size = lambda s: bin(s).count("1")
Phi = stats.norm.cdf


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def rand(*shape):
    return torch.randn(*shape, dtype=F64)


# II.3 gains, variance between teachers, divergence

def test_l111_the_gain_of_one_teacher():
    """g_jm(S) = [l_j(S) - l_j(S + m)] / R"""
    l, R = rand(5, 8).exp(), 1.7
    g = graphs.edges(graphs.benefit(l, R))
    for k, (m, s, _) in enumerate(EDGES):
        assert not s >> m & 1 and torch.allclose(g[:, k], (l[:, s] - l[:, s + 2 ** m]) / R)


def labels(gain, **more):
    j, g = gain.shape[:2]
    return teachers.Labels(gain, np.full((j, g, 8), np.nan), np.zeros((j, g, 12)), np.zeros((j, g, 12), bool), np.zeros(0), np.ones(g), tuple(("attention", 17 + i, 0) for i in range(j)), asset="nasa/a", **more)


def table(rows):
    ask = Bag(task="wear.nasa", horizon=None)
    return teachers.Table({"nasa": (ask,)}, {}, rows, {})


def test_l112_the_variance_between_teachers_is_the_sample_variance():
    """V = var_j g_jm, "Use sample variance with at least two teachers" """
    g = rand(4, 1, 12).numpy()
    said = table({("nasa/q", 0): labels(g)}).spread()["wear.nasa@0"]
    want = np.mean([sum((g[j, 0, k] - g[:, 0, k].mean()) ** 2 for j in range(4)) / 3 for k in range(12)])
    assert said["total"] == pytest.approx(want) and said["queries"] == 1
    assert table({("nasa/q", 0): labels(g[:1])}).spread()["wear.nasa@0"]["queries"] == 0, "one teacher says nothing about disagreement"


def test_l118_divergence_of_finite_outcomes():
    """I = KL(p(with m) || p(without m)), "For finite outcomes sum probabilities times log ratios": in this direction"""
    a, b = rand(3, 4), rand(3, 4)
    p, q = torch.softmax(a, -1), torch.softmax(b, -1)
    want = (p * (p / q).log()).sum(-1)
    assert torch.allclose(heads.divergence(Bag(head="categorical"), None, a, b), want) and not torch.allclose(want, (q * (q / p).log()).sum(-1))
    t = registry.task("fault.bearing")
    a, b = rand(3, len(t.classes)), rand(3, len(t.classes))
    p, q = torch.sigmoid(a), torch.sigmoid(b)
    want = (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).mean(-1)
    assert t.head == "multilabel" and torch.allclose(heads.divergence(t, None, a, b), want), "findings that may come together: per finding, as their score"


def test_l121_divergence_of_wear():
    """"use 256 common samples from the revealed predictive density and average log-density differences"; the samples are the 256 mid-quantiles of that density (B5-060)"""
    m1, s1, m0, s0 = 0.3, 0.5, -0.4, 0.9
    y = m1 + s1 * stats.t.ppf((np.arange(256) + 0.5) / 256, 5)
    want = np.mean(stats.t.logpdf(y, 5, m1, s1) - stats.t.logpdf(y, 5, m0, s0))
    got = float(scores.student_kl(*(torch.tensor(v, dtype=F64) for v in (m1, s1, m0, s0))))
    exact = integrate.quad(lambda v: stats.t.pdf(v, 5, m1, s1) * (stats.t.logpdf(v, 5, m1, s1) - stats.t.logpdf(v, 5, m0, s0)), -60, 60, limit=400)[0]
    assert got == pytest.approx(want, abs=1e-10) and got == pytest.approx(exact, rel=0.01)


def test_l121_divergence_of_wear_flows():
    """The arm with flows as wear laws: the same average over the revealed density, against the integral of p log(p / q) over the axis"""
    p, q = (flows.pack(rand(2), 0.4 * rand(2) + at, 0.3 * rand(2), 0.3 * rand(2, flows.LAYERS * flows.RAW)) for at in (0.3, -0.4))
    y = torch.linspace(-15, 15, 60001, dtype=F64)
    a, b = (-flows.mixture_nll(v.expand(len(y), -1), y) for v in (p, q))
    integral = lambda v: float(torch.trapezoid(v, y))
    want = integral(a.exp() * (a - b))
    assert integral(a.exp()) == pytest.approx(1, abs=1e-5) and integral(b.exp()) == pytest.approx(1, abs=1e-5)
    assert float(flows.mixture_kl(p, q)) == pytest.approx(want, rel=0.02) and want != pytest.approx(integral(b.exp() * (b - a)), rel=0.05)
    assert float(heads.divergence(registry.task("wear.nonastreda"), TaskFit(0.0, 1.0, (1,), form="flow"), p, q)) == pytest.approx(float(flows.mixture_kl(p, q)), abs=1e-12)


def test_l121_divergence_of_lifetimes():
    """"integrate over common bins including zero and a final tail cell. Use the same grid for both arms" """
    t = registry.task("life.nonastreda")
    fit = TaskFit(0.0, 1.0, (1,), 10, False, 0, 1.0)
    a, b = rand(12), rand(12)  # crossed, tail, ten bins

    def cells(p):
        zero = 1 / (1 + math.exp(-p[0]))
        left, out = 1 - zero, [zero]
        for z in p[2:]:
            h = 1 / (1 + math.exp(-z))
            out.append(left * h)
            left *= 1 - h
        return np.array([*out, left])
    law = scores.SurvivalLaw(a[2:], 60, a[0], a[1])
    p, q = cells(a.tolist()), cells(b.tolist())
    assert p.sum() == pytest.approx(1) and torch.allclose(law.log_masses().exp(), torch.from_numpy(p))
    assert float(scores.discrete_kl(law.log_masses(), scores.SurvivalLaw(b[2:], 60, b[0], b[1]).log_masses())) == pytest.approx(float((p * np.log(p / q)).sum()))
    assert float(heads.divergence(t, fit, a, b)) == pytest.approx(float((p * np.log(p / q)).sum()))


def test_l123_the_binary_score_by_a_horizon():
    """"use a binary event log score only for known event status ... No unknown status becomes a negative" """
    t, width = registry.task("life.nonastreda"), 60
    fit = TaskFit(0.0, 1.0, (1,), 10, False, 0, 1.0)
    p, horizon = rand(5, 1, 12), 150.0  # crossed, tail, ten bins; two bins and a half

    def survival(v):
        hazards = [1 / (1 + math.exp(-z)) for z in v[2:]]
        return (1 - 1 / (1 + math.exp(-v[0]))) * (1 - hazards[0]) * (1 - hazards[1]) * (1 - hazards[2]) ** 0.5  # within a bin the rate is constant
    assert t.width == width
    # an event before, an event after, censored after, censored before, an interval across the horizon
    y = Target(torch.tensor([OBSERVED, OBSERVED, CENSORED, CENSORED, INTERVAL]), torch.zeros(5, dtype=F64), torch.tensor([100.0, 400.0, 300.0, 100.0, 100.0], dtype=F64),
               torch.tensor([100.0, 400.0, np.inf, np.inf, 200.0], dtype=F64), torch.zeros(5))
    got = teachers.horizon_losses(t, fit, p, y, torch.full((5,), horizon, dtype=F64))[:, 0].tolist()
    s = [survival(v[0].tolist()) for v in p]
    assert got[:3] == pytest.approx([-math.log(1 - s[0]), -math.log(s[1]), -math.log(s[2])]) and all(math.isnan(v) for v in got[3:])


def test_l123_eight_uniform_horizons_per_landmark():
    """"eight fit-seeded uniform horizons over the supported range per training landmark" """
    t, ids = registry.task("life.nonastreda"), [f"q{i}" for i in range(400)]
    draw = lambda seed, ids=ids: teachers.drawn_horizons(t, None, seed, ids, (120.0, 900.0))
    h = draw(17)
    assert h.shape == (400, 8) and h.dtype == F64 and float(h.min()) >= 120 and float(h.max()) <= 900
    assert stats.kstest(((h - 120) / 780).flatten().numpy(), "uniform").pvalue > 0.01
    assert abs(np.corrcoef(h[:-1].mean(1), h[1:].mean(1))[0, 1]) < 0.15, "each landmark has its own"
    assert torch.equal(h, draw(17)) and torch.equal(h[5:7], draw(17, ids[5:7])), "the same in every batch and every repetition"
    assert not torch.equal(h, draw(18)) and len(set(h.flatten().tolist())) == 3200


def test_l123_weights_against_censoring():
    """"inverse-probability-of-censoring sensitivity capped at 10": 1 / G just before the event or at the horizon, G by Kaplan-Meier of the censoring times"""
    rows = [("a", OBSERVED, 0, 100.0, 100.0), ("b", CENSORED, 0, 200.0, np.inf), ("c", OBSERVED, 0, 300.0, 300.0), ("d", CENSORED, 0, 400.0, np.inf), ("e", OBSERVED, 0, 500.0, 500.0)]
    G = lambda t: (1.0 if t <= 200 else 1 - 1 / 4) * (1.0 if t <= 400 else 1 - 1 / 2)
    target = Bag(code=torch.tensor([OBSERVED] * 3 + [CENSORED]), upper=torch.tensor([100.0, 300.0, 500.0, np.inf], dtype=F64))
    got = teachers.Censoring(rows).weight(target, torch.tensor([600.0, 600.0, 600.0, 350.0], dtype=F64))
    assert got.tolist() == pytest.approx([1 / G(100), 1 / G(300), 1 / G(500), 1 / G(350)])
    many = [(str(i), CENSORED, 0, float(i), np.inf) for i in range(1, 60)] + [("z", OBSERVED, 0, 100.0, 100.0)]
    assert float(teachers.Censoring(many).weight(Bag(code=torch.tensor([OBSERVED]), upper=torch.tensor([100.0], dtype=F64)), torch.tensor([200.0], dtype=F64))) == 10


def test_l632_the_scale_of_every_horizon():
    """"R_k=max(0.0001,mean absolute fit-only reference loss for task k) using a cross-fitted ... unconditional survival reference": for an event by a horizon the same rule as for any other task.
    One event among 200 assets makes the reference at the first horizons much smaller than at the last"""
    from wp13_evidence import targets
    rows = [("early", OBSERVED, 70.0, 70.0, 70.0)] + [(f"a{i}", OBSERVED, 600.0 + 3 * i, 600.0 + 3 * i, 600.0 + 3 * i) for i in range(199)]
    task, fit = Bag(name="life", head="survival", width=60.0), Bag(bins=20)
    _, found = teachers.horizon_facts(Bag(tasks=[task], rows={"life": dict(enumerate(rows))}, fits={"life": fit}), [r[0] for r in rows])
    R = dict((h, v) for h, v in found["life"])
    assert min(R.values()) < 0.1 * max(R.values()) and len(R) > 10
    for h, v in R.items():
        losses = []
        for r in rows:
            law = scores.SurvivalLaw(*(lambda z, p0: (z, task.width, p0))(*targets._hazard([o for o in rows if o is not r], task.width, fit.bins)))
            p = float(law.risk(h))
            losses.append(-math.log(p if r[4] <= h else 1 - p))
        assert v == pytest.approx(max(0.0001, np.mean(losses))), h


# II.4 coalitions

def test_l130_coefficients_and_their_sum():
    """c(T) = sum over A in T of (-1)^(|T| - |A|) F(A), F(S) = [l(empty) - l(S)] / R; "Reconstruct F(S) by summing c(T) for T contained in S" """
    l, R = rand(8).exp(), 0.6
    F = [(float(l[0]) - float(l[s])) / R for s in SUBSETS]
    c = graphs.coefficients(graphs.benefit(l, R))
    assert c.tolist() == pytest.approx([sum((-1) ** (size(t) - size(a)) * F[a] for a in SUBSETS if inside(a, t)) for t in SUBSETS])
    assert graphs.rebuild(c).tolist() == pytest.approx([sum(float(c[t]) for t in SUBSETS if inside(t, s)) for s in SUBSETS]) and graphs.rebuild(c).tolist() == pytest.approx(F)


def test_l133_conditional_pairs_the_triple_and_shapley():
    """pair = [l(S+m) + l(S+n) - l(S+m+n) - l(S)] / R; "Triple target equals the pair target with the third group present minus its value when absent"; Shapley over permutations"""
    l, R = rand(8).exp(), 0.6
    f = graphs.benefit(l, R)
    pair, c = graphs.faces(f), graphs.coefficients(f)
    by = {}
    for k, (m, n, s, *_) in enumerate(FACES):
        want = float(l[s | 1 << m] + l[s | 1 << n] - l[s | 1 << m | 1 << n] - l[s]) / R
        by[frozenset((m, n)), s] = want
        assert float(pair[k]) == pytest.approx(want) and float(graphs.faces_of(c)[k]) == pytest.approx(want)
    for m, n in ((0, 1), (0, 2), (1, 2)):
        third = 7 ^ (1 << m | 1 << n)
        assert float(c[7]) == pytest.approx(by[frozenset((m, n)), third] - by[frozenset((m, n)), 0])
    share = [0.0] * 3
    for order in permutations(range(3)):
        seen = 0
        for m in order:
            share[m] += float(l[seen] - l[seen | 1 << m]) / R / 6
            seen |= 1 << m
    assert graphs.shapley(f).tolist() == pytest.approx(share)
    got = table({("nasa/q", 0): labels(graphs.edges(f)[None, None].numpy())}).shapley().rows["nasa/q", 0].gain[0, 0]
    assert got.tolist() == pytest.approx([share[m] for m, _, _ in EDGES])


# II.2 latent evidence and II.6 domain code

def test_l100_the_divergence_and_the_draw_of_latent_evidence():
    e = latent.Evidence(8).double()
    with torch.no_grad():
        for p in e.parameters():
            p.add_(0.3 * torch.randn_like(p))
    x, h, q, noise = rand(2, 8), rand(2, 8), rand(2, 8), rand(2, 64)
    out, kl, _ = e(x, h, q, torch.tensor([True, False]), noise)
    m, s = e.posterior(torch.cat([x, h, q], -1)).chunk(2, -1)
    m0, s0 = e.prior(torch.cat([h, q], -1)).chunk(2, -1)
    normal = torch.distributions.Normal
    want = torch.distributions.kl_divergence(normal(m, s.clamp(-6, 2).exp()), normal(m0, s0.clamp(-6, 2).exp())).sum(-1)
    z = m + s.clamp(-6, 2).exp() * noise
    assert float(kl[0]) == pytest.approx(float(want[0])) and float(kl[1]) == 0
    assert torch.allclose(out[0], (x + e.back[1](torch.cat([x, e.back[0](z)], -1)))[0]) and torch.equal(out[1], x[1]), "missing content never becomes a draw"


def test_l201_the_divergences_are_added_and_the_evidence_is_a_mean_over_what_exists():
    """"L_latent is the sum of domain and optional evidence KL terms". A source that is missing has no draw and does not make the mean smaller"""
    draws = [Bag(evidence_kl=torch.tensor(v, dtype=F64)) for v in ([[2.0, 0.0], [4.0, 6.0]], [[1.0, 0.0], [5.0, 0.0]])]
    code = Bag(kl=lambda: torch.tensor(0.5, dtype=F64), count=3)
    assert float(objectives.latent_loss(Bag(code=None, draws=draws))) == pytest.approx((2 + 4 + 6 + 1 + 5) / 5)
    assert float(objectives.latent_loss(Bag(code=code, draws=draws))) == pytest.approx(0.5 + 18 / 5)
    assert float(objectives.latent_loss(Bag(code=code, draws=draws), evidence=False)) == 0.5 == float(objectives.latent_loss(Bag(code=code, draws=[Bag(evidence_kl=None)])))


def test_l155_the_divergence_and_the_draws_of_the_domain_code():
    m, s, e = rand(32), rand(32) / 3, rand(4, 32)
    c = domain.Code(m, s, 2)
    normal = torch.distributions.Normal
    assert float(c.kl()) == pytest.approx(float(torch.distributions.kl_divergence(normal(m, s.exp()), normal(torch.zeros(32, dtype=F64), torch.ones(32, dtype=F64))).sum()))
    assert torch.allclose(c.draws(4, noise=e), m + s.exp() * e)


def test_l155_a_code_is_the_mean_over_assets():
    d = domain.Domain(8).double()
    h, k = rand(3, 8), rand(3, d.context.in_features)
    z = torch.stack([d.asset(torch.cat([h[i], d.context(k[i])])) for i in range(3)]).mean(0)
    m, s = d.posterior(z).chunk(2, -1)
    c = d.infer(h, k)
    assert torch.allclose(c.mean, m) and torch.allclose(c.log_sd, s.clamp(-6, 2)) and c.count == 3


def test_l155_an_asset_is_the_mean_of_all_its_legal_states(small):
    """"Map each asset's mean legal representation": the mean over every state that the asset has been in, not over some of them"""
    from b_small import World

    from wp13_evidence.v5 import train
    s = World("task", assets=3, passes=12).study
    net, a = small.net(stir=0.05).eval(), next(iter(s.cohorts["synthetic"].assets))
    n = len(s.timeline(a).queries)
    assert n > 8
    with torch.no_grad():
        looks = [s.pack(s.reveals(a, [i])) for i in range(n)]
        states = [net.represent(net.encode(b)).mean(0) for b in looks]
        got, settings = train.support_row(net, s, a)
    assert torch.allclose(got, torch.stack(states).mean(0), atol=1e-5)
    assert torch.allclose(settings, torch.stack([b.q_context[0] for b in looks]).to(settings).mean(0), atol=1e-5)


def test_l157_the_gate_of_the_local_correction():
    """"Multiply by a support-conditioned sigmoid gate" """
    n = domain.Local(15).double()
    with torch.no_grad():
        for p in n.parameters():
            p.add_(0.2 * torch.randn_like(p))
    z, c = rand(5, 128), rand(32)
    gate = torch.sigmoid(n.gate(torch.cat([c, torch.tensor([math.log1p(4)], dtype=F64)])))
    assert 0 < float(gate) < 1 and torch.allclose(n(z, c, 4), gate * n.net(torch.cat([z, c.expand(5, -1)], -1)))


# II.5 laws of the gain

def test_l149_the_hurdle():
    """"learned point mass at zero and continuous conditional law on nonzero values" """
    w, mu, sd, zero = torch.log_softmax(rand(5), -1), rand(5), rand(5).exp(), torch.tensor(0.4, dtype=F64)
    law, p0 = utility.Law(w, mu, sd, zero), 1 / (1 + math.exp(-0.4))
    rest = lambda x: sum(float(w[k].exp()) * stats.norm.pdf(x, float(mu[k]), float(sd[k])) for k in range(5))
    at = torch.tensor(0.7, dtype=F64)
    assert float(law.log_prob(at, torch.tensor(False))) == pytest.approx(math.log((1 - p0) * rest(0.7))) and float(law.log_prob(torch.tensor(0.0, dtype=F64), torch.tensor(True))) == pytest.approx(math.log(p0))
    assert float(law.mean()) == pytest.approx((1 - p0) * float((w.exp() * mu).sum()))
    left = sum(float(w[k].exp()) * Phi((0.2 - float(mu[k])) / float(sd[k])) for k in range(5))
    assert float(law.below(0.2)) == pytest.approx(p0 + (1 - p0) * left)


def test_l151_the_density_of_the_flow():
    """"a final learned location and positive scale. Evaluate density by inversion and subtract forward log Jacobians": the slope of its own distribution function"""
    flow = flows.Flow([rand(1, 23) for _ in range(6)], torch.tensor([0.3], dtype=F64), torch.tensor([-0.2], dtype=F64))
    law, y, d = utility.FlowLaw(flow), torch.linspace(-2, 2.5, 7, dtype=F64), 1e-5
    for v in y:
        slope = (law.below(v + d) - law.below(v - d)) / (2 * d)
        assert float(torch.exp(law.log_prob(v[None]))) == pytest.approx(float(slope), rel=1e-4)
    z = rand(1)
    out, total = z.clone(), torch.zeros(1, dtype=F64)
    for r in flow.raws:
        out, s = flows.forward(r, out)
        total = total + s
    back = flow.log_prob(flow.loc + flow.scale * out)
    assert float(back) == pytest.approx(float(-0.5 * z * z - 0.5 * math.log(2 * math.pi) - total - torch.log(flow.scale)), rel=1e-8)


# II.6 the attention of V4

def test_l161_the_modifier_of_v4():
    """(estimated U - lambda sqrt(estimated V)), before beta tanh(. / tau), which `test_b_plan.py` checks in the router. The network says log(1 + V)"""
    u, v, i = rand(1, 1, 12), rand(1, 1, 12).exp(), rand(1, 1, 12).exp()
    d = Bag(stats=torch.cat([u[..., None], torch.zeros(1, 1, 12, 6, dtype=F64)], -1), moments=torch.stack([torch.log1p(v), torch.log1p(i)], -1))
    out = model.Model._modifier(Bag(config=Bag(lam=0.25, inform=0.0)), d, torch.ones(1, 3, dtype=torch.bool))
    for s in SUBSETS:
        for m in range(3):
            k = EDGES.index((m, s & ~(1 << m), s | 1 << m))
            assert float(out[0, 0, s, m]) == pytest.approx(float(u[0, 0, k] - 0.25 * torch.sqrt(v[0, 0, k])))


# II.7 experts and router

def test_l165_the_fourteen_numbers_of_a_source():
    """"[expected gain, SD, probability positive, adverse probability, three quantiles, estimated informativeness, estimated teacher variance, sum of incident pair effects, triple effect, support bit]
    ... zero the value and append two interaction-support indicators". Informativeness and variance enter as log(1 + x), and every number is limited to +-10 (B5-060)"""
    stat, moment, c = rand(1, 1, 12, 7), rand(1, 1, 12, 2), rand(1, 1, 8)
    draw = Bag(stats=stat, moments=moment, effects=c)
    got = model.Model.features(Bag(config=Bag(highest=3)), draw, torch.tensor([[True, True, True]]))[0, 0]
    for s in SUBSETS:
        for m in range(3):
            if not s >> m & 1:
                assert float(got[s, m].abs().max()) == 0
                continue
            k = EDGES.index((m, s & ~(1 << m), s | 1 << m))
            pairs = sum(float(c[0, 0, 1 << m | 1 << n]) for n in range(3) if n != m and s >> n & 1)
            want = [*stat[0, 0, k].tolist(), float(moment[0, 0, k, 1]), float(moment[0, 0, k, 0]), pairs, float(c[0, 0, 7]) if s == 7 else 0.0, 1.0, float(size(s) >= 2), float(s == 7)]
            assert len(want) == 14 and got[s, m].tolist() == pytest.approx(want)
    alone = model.Model.features(Bag(config=Bag(highest=3)), draw, torch.tensor([[True, False, False]]))[0, 0]
    assert alone[7, 0, 9:].tolist() == [0, 0, 1, 0, 0] and float(alone[7, 1:].abs().max()) == 0


def test_l165_mean_and_maximum_over_visible_sources():
    r = experts.Router(8, 4).double()
    source, x, h = rand(1, 3, 8), rand(1, 1, 1, 3, 14), rand(1, 1, 10)
    out = r.inputs(source, x, torch.tensor([[[True, False, True]]]), h)[0, 0, 0]
    z = [r.source(torch.cat([source[0, m], x[0, 0, 0, m]])) + r.horizon(h[0, 0]) for m in (0, 2)]
    assert torch.allclose(out, torch.cat([(z[0] + z[1]) / 2, torch.maximum(z[0], z[1])]))
    assert float(r.inputs(source, x, torch.zeros(1, 1, 3, dtype=torch.bool), h).abs().max()) == 0, "Empty sets use zero summaries"


def test_l165_the_two_best_renormalized():
    """"top-two routing with renormalization and a straight-through dense gradient control" """
    logits = {}
    for mode in ("learned", "top2", "top2-hard"):
        torch.manual_seed(1)
        r = experts.Router(4, 5, mode).double()
        nn.init.normal_(r.net[-1].weight, std=0.5)
        x = [v.requires_grad_() for v in (rand(1, 1, 1, 256), rand(1, 1, 1, 4))]
        w = r(x[0], x[1], torch.zeros(1, 1, 1, 4, dtype=F64), torch.zeros(32, dtype=F64), torch.zeros(1, 1, dtype=torch.bool)).exp()[0, 0, 0]
        (w * torch.arange(5, dtype=F64)).sum().backward()
        logits[mode] = w.detach(), x[0].grad
    p, (hard, _), (soft, _) = logits["learned"][0], logits["top2-hard"], logits["top2"]
    best = p.argsort(descending=True)[:2]
    want = torch.zeros(5, dtype=F64)
    want[best] = p[best] / p[best].sum()
    assert torch.allclose(hard, want) and torch.allclose(soft, want) and float(p.sum()) == pytest.approx(1)
    assert torch.allclose(logits["top2"][1], logits["learned"][1], atol=1e-9), "the gradient of all experts"


def test_l167_the_attention_of_an_expert():
    """Eight heads, "Add projected utility features to keys", a null key, a prefix residual and a feed-forward block"""
    e = experts.Expert(16, 8).double().eval()
    q, x, f, g = rand(1, 1, 1, 16), rand(1, 4, 16), rand(1, 1, 1, 3, 14), rand(1, 1, 1, 16)
    seen, group = torch.tensor([[[True, True, False, True]]]), torch.tensor([[0, 2, 1, 2]])
    out, _ = e(q, x, seen, group, f, g)
    ask, parts = e.q(e.norm(q[0, 0, 0]) + e.summary(g[0, 0, 0])).reshape(8, 2), []
    for h in range(8):
        a = [ask[h] @ (e.k(e.memory_norm(x[0, n])) + e.worth(f[0, 0, 0, int(group[0, n])])).reshape(8, 2)[h] / math.sqrt(2) for n in (0, 1, 3)] + [ask[h] @ e.null.reshape(8, 2)[h] / math.sqrt(2)]
        w = torch.softmax(torch.stack(a), 0)
        parts.append(sum(w[k] * e.v(e.memory_norm(x[0, n])).reshape(8, 2)[h] for k, n in enumerate((0, 1, 3))))
    y = q[0, 0, 0] + e.out(torch.cat(parts))
    assert torch.allclose(out[0, 0, 0], y + e.ff(y))


def test_l169_mixtures_of_whole_laws():
    """p(y) = sum of pi_j p_j(y) and its loss -logsumexp(log pi_j + log p_j(y)), for classes, ordered grades and findings that are independent inside an expert"""
    w = torch.log_softmax(rand(1, 1, 3), -1)
    pi = w[0, 0].exp().tolist()
    fault, raw = Bag(head="categorical"), rand(1, 1, 3, 4)
    p = sum(pi[j] * torch.softmax(raw[0, 0, j], -1)[1] for j in range(3))
    assert float(tasks.Forecast(fault, None, w, raw).log_prob(torch.tensor([1.0], dtype=F64))) == pytest.approx(math.log(float(p)))
    grade = registry.task("grade.nonastreda")
    k = len(grade.classes)
    raw = rand(1, 1, 3, k)
    total = sum(math.exp(float(tasks.Forecast(grade, None, w, raw).log_prob(torch.tensor([float(j)], dtype=F64)))) for j in range(k))
    q = lambda j, r: 1.0 if j == 0 else 0.0 if j == k else 1 / (1 + math.exp(-(float(r[0]) - float(scores.cutpoints(r[1:])[j - 1]))))
    p = sum(pi[j] * (q(1, raw[0, 0, j]) - q(2, raw[0, 0, j])) for j in range(3))
    assert total == pytest.approx(1) and float(tasks.Forecast(grade, None, w, raw).log_prob(torch.tensor([1.0], dtype=F64))) == pytest.approx(math.log(p))
    damage = registry.task("damage.matwi")
    n = len(damage.classes)
    raw, value = rand(1, 1, 3, n), 0b01 | (1 << (n + 1))  # the first finding is there, the second was not annotated
    bits = [1 if j == 0 else 0 for j in range(n)]
    known = [j != 1 for j in range(n)]
    p = sum(pi[j] * math.prod(1 / (1 + math.exp(-float(raw[0, 0, j, i]) * (1 if bits[i] else -1))) for i in range(n) if known[i]) for j in range(3))
    assert float(tasks.Forecast(damage, None, w, raw).log_prob(torch.tensor([float(value)], dtype=F64))) == pytest.approx(math.log(p))


# II.8 lifetime

def lives(crossed=True):
    net = lifetime.HazardNet(8).double()
    with torch.no_grad():
        net.last.bias.add_(0.5)
    h, c, w = rand(3, 8), rand(3), torch.log_softmax(rand(3), -1)
    law = lifetime.Hazard(net, h, c if crossed else None)
    lam = lambda j, s: float(net(h[j:j + 1], torch.tensor([s], dtype=F64)))
    p0 = [1 / (1 + math.exp(-float(v))) if crossed else 0.0 for v in c]
    A = lambda j, t: integrate.quad(lambda x: lam(j, 1000 * x), 0, t / 1000, limit=800, epsabs=1e-10)[0]
    pi = w.exp().tolist()
    S = lambda t: sum(pi[j] * (1 - p0[j]) * math.exp(-A(j, t)) for j in range(3))
    f = lambda t: sum(pi[j] * (1 - p0[j]) * math.exp(-A(j, t)) * lam(j, t) / 1000 for j in range(3))
    return lifetime.Mixture(law, w), S, f, sum(pi[j] * p0[j] for j in range(3))


def test_l178_to_181_survival_density_and_every_score():
    """S_j(t) = (1 - p0) exp(-A(t / 1000)), f = S lambda / 1000; "-log f, zero by -log mass, interval (l,u] by -log[S(l)-S(u)], and right censoring by -log S(c) ... dividing eligible probability by
    S(entry) ... S(0-)=1 for intervals including zero" """
    m, S, f, zero = lives()
    t = lambda v: torch.tensor(v, dtype=F64)
    assert float(m.nll("observed", t(130.0))) == pytest.approx(-math.log(f(130)), abs=1e-7) and float(m.nll("observed", t(0.0))) == pytest.approx(-math.log(zero))
    assert float(m.nll("interval", t(60.0), t(250.0))) == pytest.approx(-math.log(S(60) - S(250)), abs=1e-7) and float(m.nll("right_censored", t(250.0))) == pytest.approx(-math.log(S(250)), abs=1e-7)
    assert float(m.nll("interval", t(-1.0), t(130.0))) == pytest.approx(-math.log(1 - S(130)), abs=1e-7)
    assert float(m.nll("observed", t(130.0), entry=t(60.0))) == pytest.approx(-math.log(f(130) / S(60)), abs=1e-7)
    assert float(m.nll("right_censored", t(250.0), entry=t(60.0))) == pytest.approx(-math.log(S(250) / S(60)), abs=1e-7)
    slope = (float(m.log_survival(130 - 0.01).exp()) - float(m.log_survival(130 + 0.01).exp())) / 0.02
    assert slope == pytest.approx(f(130), rel=1e-5), "the density is per second, the hazard per 1000 s"
    half = float(m.quantile(0.5 + zero / 2, 60000))
    assert 1 - float(m.log_survival(half).exp()) == pytest.approx(0.5 + zero / 2, abs=1e-9)


def test_l183_the_flow_of_a_lifetime_with_a_mass_at_zero():
    """"Multiply both positive laws by 1-p0 and include atom separately" """
    flow, c = flows.Flow([rand(2, 23) / 3 for _ in range(6)], rand(2) / 3, rand(2) / 3), rand(2)
    law, w = lifetime.LifeFlow(flow, c), torch.log_softmax(rand(2), -1)
    m, keep = lifetime.Mixture(law, w), 1 - torch.sigmoid(c)
    z = flow.inverse(torch.log(torch.tensor([1.5, 1.5], dtype=F64)))[0]
    assert float(m.log_survival(1500.0).exp()) == pytest.approx(float((w.exp() * keep * torch.tensor(Phi(-z.numpy()))).sum())) and float(m.log_zero().exp()) == pytest.approx(float((w.exp() * torch.sigmoid(c)).sum()))
    slope = (m.log_survival(1499.99).exp() - m.log_survival(1500.01).exp()) / 0.02
    assert float(m.nll("observed", torch.tensor(1500.0, dtype=F64))) == pytest.approx(-math.log(float(slope)), abs=1e-5)


def test_l185_onset_by_a_neural_intensity():
    """"For exact events minimize integrated intensity minus sum log intensity. For uncertain onset use interval survival probabilities"; the experts are combined inside the intensity, which l. 171
    allows ("time-varying weights on nonnegative instantaneous hazards and integrate the resulting hazard once")"""
    net, h, w = lifetime.HazardNet(8).double(), rand(1, 1, 2, 8), torch.log_softmax(rand(1, 1, 2), -1)
    f = tasks.Forecast(Bag(head="onset", name="x"), None, w, life=lifetime.Hazard(net, h))
    lam = lambda s: sum(float(w[0, 0, j].exp()) * float(net(h[0, 0, j:j + 1], torch.tensor([s], dtype=F64))) for j in range(2)) / 1000
    A = lambda t: integrate.quad(lam, 0, t, limit=400, epsabs=1e-11)[0]
    one = lambda v: torch.tensor([v], dtype=F64)
    row = lambda code, value, low, up: Target(torch.tensor([code]), one(value), one(low), one(up), one(90.0))
    assert float(f.loss(row(OBSERVED, 40.0, 40.0, 40.0))) == pytest.approx(A(40) - math.log(lam(40.0)), abs=1e-7)
    assert float(f.loss(row(INTERVAL, math.nan, 0.0, 90.0))) == pytest.approx(-math.log(1 - math.exp(-A(90))), abs=1e-7)
    assert float(f.loss(row(CENSORED, math.nan, 90.0, math.inf))) == pytest.approx(A(90), abs=1e-7)


# II.9 losses

def fake(draws=1):
    """One query, one ask, two teachers: everything that `utility_losses` reads"""
    gain, inform = rand(2, 1, 1, 12), rand(2, 1, 1, 12).exp()
    f = rand(2, 1, 1, 8)
    f[..., 0] = 0
    effect = graphs.coefficients(f)
    effect[..., 0] = math.nan
    t = Bag(reported={"nasa": (Bag(task="wear.nasa", horizon=None),)}, batch=lambda *a: (gain, effect, inform, torch.zeros(2, 1, 1, 12, dtype=torch.bool), torch.ones(1, 1, dtype=F64)), asks=lambda d, n: [0])
    b = Bag(dataset="nasa", query_ids=["nasa/q"], device="cpu", assets=["a"], edge_valid=torch.ones(1, 12, dtype=torch.bool), mask_valid=torch.ones(1, 8, dtype=torch.bool))
    ds = []
    for _ in range(draws):
        law = utility.Law(torch.log_softmax(rand(1, 1, 12, 5), -1), rand(1, 1, 12, 5), rand(1, 1, 12, 5).exp())
        c = rand(1, 1, 8)
        c[..., 0] = 0
        ds.append(Bag(law=law, moments=rand(1, 1, 12, 2), effects=c, effects_logvar=rand(1, 1, 8), stats=utility.describe(law)))
    return Bag(config=Bag(law="mixture", highest=3)), Bag(draws=ds, asks=(0,)), b, t, gain, effect, inform


def test_l137_the_inputs_of_the_readout_of_a_set():
    """"For each subset concatenate coordinatewise sum, product and maximum (192), its query and common context (2d), plus a three-way cardinality indicator" """
    d = 6
    n = graphs.Effects(d).double()
    n.eval()
    e, q, h = rand(1, 1, 8, 3, d), rand(1, 1, d), rand(1, d)
    c, v = n(e, q, h)
    assert float(c[0, 0, 0]) == 0
    for s in range(1, 8):
        own = [n.member(e[0, 0, s, m]) for m in range(3) if s >> m & 1]  # of the members alone: the others say nothing
        total, product, most = sum(own), own[0], own[0]
        for x in own[1:]:
            product, most = product * x, torch.maximum(most, x)
        y = n.net(torch.cat([total, product, most, q[0, 0], h[0], torch.tensor([float(len(own) == k) for k in (1, 2, 3)], dtype=F64)]))
        assert float(c[0, 0, s]) == pytest.approx(float(y[0])) and float(v[0, 0, s]) == pytest.approx(min(max(float(y[1]), -6), 4))


def test_l649_the_pairs_of_the_arm_with_the_original_interaction():
    """"I = sum(P(e_m) * P(e_n) * D([q,h(S)]))/4 with bias-free maps", P to 16 and D to 16 numbers: V5 has a readout of its own for this comparison"""
    d = 6
    n = graphs.Rank16(d).double()
    assert n.p.bias is None and n.d.bias is None and n.p.weight.shape == (16, d) and n.d.weight.shape == (16, 2 * d)
    e, q, h = rand(1, 1, 8, 3, d), rand(1, 1, d), rand(1, d)
    c, _ = n(e, q, h)
    for s, (a, b) in {3: (0, 1), 5: (0, 2), 6: (1, 2)}.items():
        P, D = n.p.weight, n.d.weight @ torch.cat([q[0, 0], h[0]])
        assert float(c[0, 0, s]) == pytest.approx(float(sum((P @ e[0, 0, s, a])[k] * (P @ e[0, 0, s, b])[k] * D[k] for k in range(16)) / 4))
    assert float(c[0, 0, 0]) == float(c[0, 0, 7]) == 0


def test_l137_and_l141_the_losses_of_the_utility_network():
    """Mixture NLL of "each individual teacher gain with equal weight within query"; squared error of log(1 + V) and log(1 + mean I); "Gaussian NLL ... plus 0.1 squared error"; conditional faces;
    "squared difference between reconstructed and independently predicted coalition benefits" """
    net, out, b, t, gain, effect, inform = fake()
    got, d = objectives.utility_losses(net, out, b, t, 0, {("wear.nasa", "a"): 1.0}), out.draws[0]
    pi, mu, sd = d.law.log_weight.exp()[0, 0], d.law.mu[0, 0], d.law.sd[0, 0]
    nll = [[-math.log(sum(float(pi[k, r]) * stats.norm.pdf(float(gain[j, 0, 0, k]), float(mu[k, r]), float(sd[k, r])) for r in range(5))) for k in range(12)] for j in range(2)]
    assert float(got["gain"]) == pytest.approx(np.mean(nll))
    V, I = gain[:, 0, 0].var(0, unbiased=True), inform[:, 0, 0].mean(0)
    assert float(got["variance"]) == pytest.approx(float(((d.moments[0, 0, :, 0] - torch.log(1 + V)) ** 2).mean())) and float(got["info"]) == pytest.approx(float(((d.moments[0, 0, :, 1] - torch.log(1 + I)) ** 2).mean()))
    c, v = d.effects[0, 0], d.effects_logvar[0, 0]
    z = effect[:, 0, 0, 1:] - c[1:]
    direct = (0.5 * (torch.exp(-v[1:]) * z ** 2 + v[1:]) + 0.1 * z ** 2).mean()
    pair = lambda c, m, n, s: float(c[1 << m | 1 << n]) + (float(c[7]) if s else 0.0)  # with the third source there, the triple comes on top
    faces = np.mean([(pair(torch.nan_to_num(effect[j, 0, 0]), m, n, s) - pair(c, m, n, s)) ** 2 for j in range(2) for m, n, s, *_ in FACES])
    assert float(got["interaction"]) == pytest.approx(float(direct) + 0.1 * faces)
    U, total = (pi * mu).sum(-1), 0.0
    for s in SUBSETS:
        members = [m for m in range(3) if s >> m & 1]
        orders = list(permutations(members))
        whole = 0.0
        for o in orders:
            seen = 0
            for m in o:
                whole += float(U[EDGES.index((m, seen, seen | 1 << m))]) / len(orders)
                seen |= 1 << m
        total += (sum(float(c[t]) for t in SUBSETS if inside(t, s)) - whole) ** 2 / 8
    assert float(got["reconstruction"]) == pytest.approx(total)


def test_l196_the_sum_of_all_losses():
    """L_B with the weights as they are written; "with the stated warmup applied once" """
    w = dict(tasks=1, gain=0.5, interaction=0.125, reconstruction=0.1, info=0.1, variance=0.1, ssl=0.2, episode=0.2, latent=0.001, balance=0.01, diversity=0.001)
    parts = {k: torch.tensor(float(v), dtype=F64) for k, v in zip(w, range(3, 14))}
    for epoch, share in ((0, 0.0), (4, 0.4), (10, 1.0), (29, 1.0)):
        assert float(objectives.total(parts, w, epoch)) == pytest.approx(sum(w[k] * float(parts[k]) * (share if k == "latent" else 1) for k in w))


def test_l201_balance():
    """L_balance = K sum_j (mean batch pi_j - 1/K)^2 over a whole update, though the assets are differentiated one after the other"""
    log_weight = [torch.log_softmax(rand(q, 2, 3, 4), -1) for q in (2, 5, 1)]
    b, value = objectives.Balance(8), 0.0
    for w in log_weight:
        value += float(b(Bag(draws=[Bag(log_weight=w)])))
    share = sum(w.exp().mean((1, 2)).sum(0) for w in log_weight) / 8
    assert value == pytest.approx(4 * float(((share - 0.25) ** 2).sum()))


def test_l201_diversity():
    """"mean squared cosine between distinct expert residuals before task heads" """
    r = rand(2, 1, 1, 3, 6)
    pairs = [(float(r[q, 0, 0, i] @ r[q, 0, 0, j]) / float(r[q, 0, 0, i].norm() * r[q, 0, 0, j].norm())) ** 2 for q in range(2) for i in range(3) for j in range(3) if i != j]
    assert float(objectives.diversity(Bag(draws=[Bag(log_weight=torch.zeros(2, 1, 1, 3), residuals=r)]))) == pytest.approx(np.mean(pairs))


def test_l554_the_losses_of_pretraining():
    """"For unit vectors use mean 1-cosine on masked valid targets, symmetric cross-entropy over verified aligned pairs at temperature 0.1, and mean squared error on normalized next-event teacher
    targets". The squared error is the squared distance of two unit vectors, averaged over the recordings and not over the coordinates (B5-060)"""
    p = pretrain.Pretext(history(8), 0.0).double()
    # what follows: the state is the mean of the four slots of the last release group
    context = Bag(tokens=rand(1, 9, 8), group=torch.tensor([[-1, 0, 0, 0, 0, 1, 1, 1, 1]]))
    batch = Bag(row_event=torch.tensor([[0, 1]]), row_group=torch.tensor([[0, 1]]), ev_modality=torch.tensor([0, 1]))
    teacher = Bag(tokens=rand(2, 3, 8), mask=torch.tensor([[True, True, True], [True, True, False]]))
    loss, n, _ = p.following(batch, None, context, teacher)
    guess = p.next(context.tokens[0, 1:5].mean(0) + p.which.weight[1])
    truth = teacher.tokens[1, :2].mean(0)
    assert n == 1 and float(loss) == pytest.approx(2 - 2 * float(torch.cosine_similarity(guess, truth, 0)), abs=1e-6)
    # pairs: 0-1 of one tool and 2-3 of another, in both directions
    local = Bag(tokens=rand(4, 2, 8), mask=torch.ones(4, 2, dtype=torch.bool))
    link = pretrain.Pairs(torch.tensor([0, 1, 2, 3]), torch.tensor([1, 0, 3, 2]), torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]).bool())
    z = [torch.nn.functional.normalize(p.project(local.tokens[i].mean(0)), dim=0) for i in range(4)]
    cos = lambda i, j: float(z[i] @ z[j]) / 0.1
    want = np.mean([-cos(a, b) + math.log(math.exp(cos(a, b)) + math.exp(cos(a, c))) for a, b, c in ((0, 1, 3), (1, 0, 2), (2, 3, 1), (3, 2, 0))])
    assert float(p.retrieval(link, local)[0]) == pytest.approx(want, abs=1e-5)


def history(d):
    return Backbone(dict(signal=4, image=4, text=4), d, 2, 1, 16)


# II.10 controls that generate

def test_l205_diffusion():
    """"regress Gaussian noise with 100 cosine steps"; sampling by the usual ancestral step, here in the form that starts from the noise. A clean value is kept within +-6 SD (B5-060)"""
    a = imputation.cosine()
    s = [math.cos((k / 100 + 0.008) / 1.008 * math.pi / 2) ** 2 for k in range(101)]
    assert len(a) == 101 and a[:100].tolist() == pytest.approx([v / s[0] for v in s[:100]], abs=1e-12) and 0 < float(a[100]) < 1e-4
    x, c, seen = rand(6, 3), rand(6, 2), []

    class Net(nn.Module):
        def forward(self, noisy, t, cond):
            seen.append((noisy, t))
            return 0.2 * noisy
    loss = imputation.diffusion_loss(Net(), x, c, torch.Generator().manual_seed(5))
    g = torch.Generator().manual_seed(5)
    t, e = torch.randint(1, 101, (6,), generator=g), torch.randn(6, 3, generator=g, dtype=F64)
    noisy = a[t].sqrt()[:, None] * x + (1 - a[t]).sqrt()[:, None] * e
    assert torch.allclose(seen[0][0], noisy) and torch.allclose(seen[0][1], t / 100) and torch.allclose(loss, ((0.2 * noisy - e) ** 2).mean(-1))
    noise = rand(101, 4, 3)
    y = noise[0].clone()
    for k in range(100, 0, -1):
        alpha = a[k] / a[k - 1]
        e = 0.2 * y
        clean = ((y - (1 - a[k]).sqrt() * e) / a[k].sqrt())
        e = (y - a[k].sqrt() * clean.clamp(-6, 6)) / (1 - a[k]).sqrt()
        y = (y - (1 - alpha) / (1 - a[k]).sqrt() * e) / alpha.sqrt()
        if k > 1:
            y = y + ((1 - alpha) * (1 - a[k - 1]) / (1 - a[k])).sqrt() * noise[101 - k]
    assert torch.allclose(imputation.diffusion_sample(Net(), noise, c[:4]), y, atol=1e-8)


def test_l205_flow_matching():
    """"regress x-eps on (1-s)eps+s x with s uniform and integrate by 32 Heun steps" """
    x, seen = rand(6, 3), []

    class Net(nn.Module):
        def forward(self, at, s, cond):
            seen.append((at, s))
            return at
    loss = imputation.matching_loss(Net(), x, None, torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(7)
    s, e = torch.rand(6, generator=g, dtype=F64), torch.randn(6, 3, generator=g, dtype=F64)
    at = (1 - s)[:, None] * e + s[:, None] * x
    assert torch.allclose(seen[0][0], at) and torch.allclose(loss, ((at - (x - e)) ** 2).mean(-1))
    h = 1 / 32
    assert torch.allclose(imputation.heun(Net(), x, None), x * (1 + h + h * h / 2) ** 32)


def test_l207_the_smallest_subset_within_tolerance():
    """"predict each subset's loss relative to full availability, choose minimum cardinality within validation tolerance" """
    l = rand(8).exp()
    g = graphs.edges(graphs.benefit(l))
    over = comparators.excess(g[None, None], torch.tensor([7]))[0, 0]
    assert over.tolist() == pytest.approx([float(l[s] - l[7]) for s in SUBSETS])
    said = torch.tensor([[[0.9, 0.3, 0.05, 0.02, 0.5, 0.0, 0.04, 0.0]]], dtype=F64)
    pick = lambda tolerance: int(comparators.choose(said, torch.tensor([[7]]), tolerance)[0, 0, 0])
    assert [pick(1.0), pick(0.1), pick(0.03), pick(-1.0)] == [0, 2, 5, 7]


def test_l209_two_regrets():
    """"routing regret versus plain attention and the unattainable hindsight best subset separately" """
    t = dict(asset=np.array(["nasa/a", "nasa/a", "nasa/b"]), query=np.array(["p", "q", "r"]), seed=np.array([17, 17, 17]), loss=np.array([0.8, 0.5, 0.4]),
             loss_view=np.array([[1.0, 0.7, 0.9, 0.8], [0.5, np.nan, np.nan, 0.5], [0.6, 0.4, 0.4, 0.4]]))
    r = report.regrets(t, {("p", 17): 0.95, ("q", 17): 0.45, ("r", 17): 0.7})
    assert r["regret_against_plain"] == pytest.approx(((0.8 - 0.95 + 0.5 - 0.45) / 2 + (0.4 - 0.7)) / 2), "queries inside an asset first, then assets"
    assert r["regret_against_hindsight"] == pytest.approx((((0.8 - 0.7) + 0) / 2 + 0) / 2) and r["queries"] == 3
