"""The formulas of part V of the plan, the V3.1 control, written out a second time. Line numbers: Project14_A_V4_Neural_Generative_Degradation_Dynamics.md.
Values with a unit are odd on purpose (no rate, step, scale or clock is one), so that a factor that is forgotten or used twice shows."""

import itertools
import math

import numpy as np
import pytest
import torch
from plan_kit import D, campaign, proves
from scipy import stats
from wp12_research import conditional_innovations, path_scores, process, progression_targets, resolution, smc
from wp12_research.v4 import alternatives
from wp12_research.v4.config import upstream


def law(kind="neural", **more):
    """The process as the campaign configures it, with weights that are not at their start."""
    s = upstream(campaign())["settings"]["process"]
    assert (s["clock"], s["relaxation"], s["dispersion"], s["kind"]) == (1.0, 1.0, "rate", "neural")  # 562, 564
    p = process.WearProcess(process.ProcessSpec(**(dict(kind=kind, clock=1.4, kappa=0.3, dispersion=s["dispersion"], relaxation=0.8, contexts=2) | more)), mu=3.9)
    with torch.no_grad():
        p.gamma.copy_(torch.tensor([0.2, -0.1])[:len(p.gamma)])
        for q in p.drift.parameters() if kind == "neural" else ():
            q.add_(0.4 * torch.randn(q.shape, dtype=D, generator=torch.Generator().manual_seed(1)))
    return p


STATE = process.State(torch.tensor([[30.0, 75.0, 101.0]], dtype=D), torch.tensor([[0.3, -0.2, 0.1]], dtype=D), torch.tensor([[0.2, 0.0, -0.4]], dtype=D))
CONTEXT = torch.tensor([[0.5, -1.0]], dtype=D)


@proves("V-133", "V-134")
def test_the_step_is_the_one_of_the_plan():
    """Lines 564 to 569: r = exp(mu + gamma C + u + v), a = exp(-lambda d), v' = a v + (1 - a) f(W, C) + sigma sqrt(-expm1(-2 lambda d) / (2 lambda)) eps,
    and G ~ Gamma(shape dLambda / kappa, scale kappa r), both from the same left state."""
    p, s, d = law(), 0.7, 0.05
    W, u, v = STATE.W, STATE.u, STATE.v
    with torch.no_grad():
        r = torch.exp(3.9 + 0.2 * 0.5 + 0.1 + u + v)
        elapsed = (s + d) ** 1.4 - s ** 1.4
        shape, scale = p.gamma_law(u, v, s, torch.tensor(d, dtype=D), CONTEXT)
        assert torch.allclose(shape, torch.full_like(r, elapsed / 0.3)) and torch.allclose(scale, 0.3 * r)
        f, a = p.equilibrium(W, CONTEXT), math.exp(-0.8 * d)
        assert bool((f.abs() < 1).all()) and float(p.equilibrium(torch.full((1, 1), p.spec.reference_wear, dtype=D), torch.zeros(1, 2, dtype=D)).abs()) == 0  # bounded and centred
        mean, sd = p.ou(W, v, d, CONTEXT)
        assert torch.allclose(mean, a * v + (1 - a) * f) and float(sd) == pytest.approx(0.1 * math.sqrt((1 - math.exp(-2 * 0.8 * d)) / (2 * 0.8)), rel=1e-5)
        eps = torch.tensor([[1.0, -2.0, 0.5]], dtype=D)
        y = p.step(STATE, s, torch.full((1, 1), d, dtype=D), process.Noise(1), CONTEXT, eps=eps)
        assert torch.allclose(y.v, mean + sd * eps) and torch.equal(y.u, u) and bool((y.W > W).all())
        want = stats.gamma.logpdf((y.W - W).numpy(), elapsed / 0.3, scale=(0.3 * r).numpy()) + stats.norm.logpdf(y.v.numpy(), mean.numpy(), sd.numpy())
        assert np.allclose(p.log_transition(STATE, y, s, torch.tensor(d, dtype=D), CONTEXT).numpy(), want)
        still = p.step(STATE, s, torch.zeros(1, 1, dtype=D), process.Noise(1), CONTEXT)
        assert torch.equal(still.W, W) and torch.equal(still.v, v)  # 571: the identity at zero
        assert float(law(relaxation=0.0).ou(W, v, 0.3, CONTEXT)[1]) == pytest.approx(0.1 * math.sqrt(0.3), rel=1e-5)  # 571: the limit of lambda = 0
        assert [m.out_features for m in p.drift if isinstance(m, torch.nn.Linear)] == [32, 32, 1]  # two hidden layers of 32


@proves("V-134", "V-049")
def test_two_steps_are_one_step():
    """Lines 661 to 672 and 781: Gamma shapes and OU variances compose exactly for a frozen rate."""
    p = law(kind="ou")
    with torch.no_grad():
        shape = lambda s, d: float(p.gamma_law(STATE.u, STATE.v, s, torch.tensor(d, dtype=D), CONTEXT)[0][0, 0])
        assert shape(0.2, 0.5) + shape(0.7, 0.3) == pytest.approx(shape(0.2, 0.8), rel=1e-12)
        var = lambda d: float(p.ou(STATE.W, STATE.v, d, CONTEXT)[1]) ** 2
        assert var(0.7) == pytest.approx(math.exp(-2 * 0.8 * 0.4) * var(0.3) + var(0.4), rel=1e-12)


@proves("V-138", "V-139")
def test_a_reading_has_the_normalised_student_t_of_the_plan():
    """Lines 575 to 581: with the scale matrix diag(softplus^2) + U U^T, the principal submatrix of what is there, and zero for nothing."""
    g = torch.Generator().manual_seed(2)
    U, d, e = torch.randn(4, 2, dtype=D, generator=g), 0.5 + torch.rand(4, dtype=D, generator=g), torch.randn(1, 3, 4, dtype=D, generator=g)
    S, valid, nu = torch.diag(d ** 2) + U @ U.T, torch.tensor([[True, False, True, True]]), 5.0
    low, more = conditional_innovations.submatrix_cholesky(S[None], valid)
    got = conditional_innovations.log_t(torch.where(valid[:, None], e, torch.zeros_like(e)), low, valid.sum(-1), nu)
    o = [0, 2, 3]
    s, r, n = S[o][:, o], e[0][:, o], 3
    q = (r @ torch.linalg.inv(s) * r).sum(-1)
    loss = math.lgamma(nu / 2) - math.lgamma((nu + n) / 2) + n / 2 * math.log(nu * math.pi) + 0.5 * torch.logdet(s) + (nu + n) / 2 * torch.log(1 + q / nu)
    assert torch.allclose(got[0], -loss, atol=1e-6) and more == 0
    assert upstream(campaign())["settings"]["law"]["nu"] == 5.0 and upstream(campaign())["settings"]["law"]["rank"] == 4  # 573, 765


@proves("V-149", "V-192", "II6-08")
def test_the_scores_of_a_path_and_the_error_of_a_change():
    """Lines 607, 733 to 735 and 773 to 775."""
    g = torch.Generator().manual_seed(3)
    x, y, scale = torch.randn(1, 7, 3, dtype=D, generator=g) * 9, torch.randn(1, 3, dtype=D, generator=g) * 9, torch.tensor([10.0, 15.0, 25.0], dtype=D)
    valid = torch.tensor([[True, False, True]])
    a, b, M = (x[0] / scale)[:, [0, 2]], (y[0] / scale)[[0, 2]], 7
    want = ((a - b).norm(dim=1).mean() - torch.cdist(a, a).sum() / (2 * M * (M - 1))) / math.sqrt(2)
    assert float(path_scores.energy(x, y, valid, scale)) == pytest.approx(float(want), rel=1e-10)
    from wp12_research.v4 import objectives
    full = torch.ones(1, 3, dtype=torch.bool)
    pairs = [(abs(y[0, j] / scale[j] - y[0, k] / scale[k]) ** 0.5 - ((x[0, :, j] / scale[j] - x[0, :, k] / scale[k]).abs() ** 0.5).mean()) ** 2 for j, k in itertools.combinations(range(3), 2)]
    assert float(objectives.variogram(x, y, full, scale)) == pytest.approx(float(sum(pairs) / 3), rel=1e-3)


@proves("V-184")
def test_the_changes_of_one_start_share_its_error_in_the_density_that_the_reader_learns():
    """Line 753: diag(sigma_1^2, ..., sigma_J^2) + sigma_0^2 1 1^T. Here on the loss itself: two readings of one tool, the second without its middle horizon, under
    the Student-t with five degrees of freedom (574), per observed horizon."""
    from types import SimpleNamespace
    from wp12_research import readers
    change, width, sigma = np.array([[12.0, -5.0, 30.0], [3.0, np.nan, 9.0]]), np.array([7.0, 11.0, 13.0]), 5.0
    rows = SimpleNamespace(level=np.array([50.0, 60.0]), residual=change, tool=np.zeros(2), block=np.zeros(2), phase=np.zeros(2), ids=[0, 1], sigma=sigma)
    loss = readers.Losses(rows, None, 50.0, 20.0, width, "cpu", np.zeros(3))
    mean, log_sd = np.array([[0.2, 0.1, -0.3], [0.0, 0.0, 0.4]]), np.array([[0.3, -0.2, 0.1], [0.0, 0.0, -0.4]])
    got = loss.change_nll(dict(change=torch.tensor(mean, dtype=torch.float32), change_log_sd=torch.tensor(log_sd, dtype=torch.float32)), torch.arange(2))
    want = []
    for k, on in enumerate(([0, 1, 2], [0, 2])):
        S = np.diag((width * np.exp(log_sd[k])) ** 2 + sigma ** 2) + sigma ** 2
        want.append(-stats.multivariate_t.logpdf(change[k, on], (width * mean[k])[on], S[np.ix_(on, on)], df=5) / len(on))
    assert float(got) == pytest.approx(np.mean(want), rel=1e-5)


@proves("V-127")
def test_the_horizon_windows_are_those_of_the_plan():
    """Line 556: nearest reading within min(0.2 h, 75 s), the earlier one on a tie, windows that do not overlap, actual gaps."""
    assert [progression_targets.tolerance(h) for h in (200.0, 400.0, 800.0)] == [40.0, 75.0, 75.0] and tuple(progression_targets.HORIZONS) == (200.0, 400.0, 800.0)
    s = np.array([0.0, 161.0, 190.0, 210.0, 324.0, 470.0, 726.0, 880.0])
    assert progression_targets.choose(s)[0].tolist() == [2, 5, 6]  # 190 and 210 are equally near, 324 is out of reach of 400
    t = progression_targets.make(s, 10 + s / 10)
    assert np.allclose(np.asarray(t.y)[0] if hasattr(t, "y") else np.asarray(t.change)[0], [19.0, 47.0, 72.6])


@proves("V-252")
def test_the_shuffled_graph_keeps_what_may_be_read_and_changes_which_relation_belongs_to_it(small):
    """Line 1102: equal results after shuffling admissible relations undermine the graph claim. So the control reads nothing that the graph may not read, as many
    neighbours, the same set of relations, and has them at other readings."""
    from wp12_research.graph import EvidenceGraph, admissible
    events = small.tools.events[:3]
    a, b = (EvidenceGraph(9, 24, window=4, shuffled=v).neighbours(events, "cpu") for v in (False, True))
    ok = torch.as_tensor(admissible(events, a["E"])[0])
    assert not (b["inside"] & ~ok).any() and torch.equal(a["inside"].sum(-1), b["inside"].sum(-1))
    same, there = 0, 0
    for t in range(len(events)):
        for i in range(a["E"]):
            j = ok[t, i]
            assert torch.equal(a["rel"][t, i][j].sort().values, b["rel"][t, i][j].sort().values)
            if int(j.sum()) > 3:
                same, there = same + int((a["edge"][t, i][j] == b["edge"][t, i][j]).all(-1).sum()), there + int(j.sum())
    assert same < 0.4 * there


@proves("V-167")
def test_what_a_training_view_lacks_is_gone_before_the_graph_reads(small, monkeypatch):
    """Line 633: 0.50 natural, 0.20 deletions, 0.15 a source out for a block, 0.10 delays, 0.05 corruption, applied once, with the realised delay logged."""
    from wp12_research import availability, train
    e, p, told, rng = small.tools.events[0], small.tools.proxies[0], {}, np.random.default_rng(3)
    plain = sum(availability.disturbed(e, p, rng, 0.5, told)[0] is e and True for _ in range(4000))
    share = {k: told[k] / 4000 for k in ("deleted", "outage", "late", "corrupted")}
    assert all(abs(share[k] - v) < 0.025 for k, v in dict(deleted=0.2, outage=0.15, late=0.1, corrupted=0.05).items()) and abs((plain / 4000) - 0.55) < 0.03  # a wrong level keeps the events
    assert told["late_readings"] > 0 and told["delay_ks"] > 0
    source = __import__("inspect").getsource(train.forecast_steps)
    assert source.index("availability.disturbed") < source.index("contexts(graph")


@proves("V-046", "V-187")
def test_the_exchange_of_rate_evidence_leaves_everything_else(small):
    """Line 762: rate representations permuted within matched strata across tools, against permutations within the tool, with damage and context fixed."""
    from wp12_research import scenarios
    d, k = small.up.data, 0
    e = d.events[k]
    z = d.fitted_reader["z"][e.asset]
    prox = scenarios.Proxies(z, np.ones_like(z), np.zeros((len(z), 0), np.float32))
    for how in ("between", "within", "none"):
        x = scenarios.Exchanged.__new__(scenarios.Exchanged)
        x.how, x.near, x.band, x.chance, x.lost = how, 10.0, 1.0, 17, 0
        every = [d.fitted_reader["z"][v.asset] for v in d.events[1:]]
        x.level, x.rate = np.concatenate([v[:, :1] for v in every]), np.concatenate([v[:, 1:] for v in every])
        x.src, x.age = np.concatenate([v.src for v in d.events[1:]]), np.concatenate([v.s[v.at] for v in d.events[1:]])
        events, got = x.adjust(e, prox)
        assert events is e and np.array_equal(got.z[:, 0], z[:, 0], equal_nan=True)
        some = np.isfinite(got.z[:, 1:]).all(1)
        if how == "none":
            assert not np.isfinite(got.z[:, 1:]).any()
        for i in np.flatnonzero(some & np.isfinite(z[:, 1:]).any(1)):
            if how == "between":
                j = np.flatnonzero((x.rate == got.z[i, 1:]).all(1) & (x.src == e.src[i]))
                assert len(j) and (np.abs(x.level[j, 0] - z[i, 0]) < 10).any() and (np.abs(x.age[j] - e.s[e.at[i]]) <= 1).any()
            else:
                j = np.flatnonzero((z[:, 1:] == got.z[i, 1:]).all(1))
                assert i not in j and (e.place[j] == e.place[i]).any() and (e.src[j] == e.src[i]).any()


@proves("V-140", "V-141")
def test_the_proposal_of_v31_is_bounded_and_scored_as_a_mixture():
    """Line 584: shift 3 tanh, spread 0.1 + 1.9 sigmoid, start at zero shift and unit scale, 90 % learned and 10 % standard normal by logsumexp."""
    from wp12_research import run
    from wp12_research.v4 import jobs
    base, (names, _) = jobs.v31_of(campaign())
    s = run.settings(base, names["full"])["proposal"]
    assert s["steps"] > 0  # the control trains it
    q = smc.Proposal(gamma=s["gamma"])  # as train.fit_proposal builds it
    d = torch.full((1, 1), 0.05, dtype=D)
    shift, scale = q(torch.randn(1, 128, dtype=D), STATE, d, d)
    assert torch.allclose(shift, torch.zeros_like(shift)) and torch.allclose(scale, torch.ones_like(scale))
    assert [m.out_features for m in q.net if isinstance(m, torch.nn.Linear)] == [128, 64, 2]
    with torch.no_grad():
        q.net[-1].bias.fill_(50.0)
        hi = q(torch.zeros(1, 128, dtype=D), STATE, d, d)
        q.net[-1].bias.fill_(-50.0)
        lo = q(torch.zeros(1, 128, dtype=D), STATE, d, d)
    assert torch.allclose(hi[0], torch.full_like(shift, 3.0)) and torch.allclose(hi[1], torch.full_like(shift, 2.0)) and torch.allclose(lo[0], torch.full_like(shift, -3.0)) and torch.allclose(lo[1], torch.full_like(shift, 0.1))
    e, m, s = torch.tensor([[0.3, 4.0]], dtype=D), torch.tensor([[1.0, -2.0]], dtype=D), torch.tensor([[0.4, 1.7]], dtype=D)
    want = np.logaddexp(math.log(0.9) + stats.norm.logpdf(e, m, s), math.log(0.1) + stats.norm.logpdf(e))
    assert np.allclose(q.log_prob(e, m, s), want)
    x, lw = smc.quadrature(15)  # 605: Gauss-Hermite nodes of the normal prior
    assert len(x) == 15 and float((torch.exp(lw) * x ** 2).sum()) == pytest.approx(1, abs=1e-10) and float((torch.exp(lw) * x ** 4).sum()) == pytest.approx(3, abs=1e-9)


@proves("V-194")
def test_the_coarse_operator_of_v31():
    """Line 791: four residual blocks of 128, SiLU, a positive softplus increment scaled by the duration, the identity at zero."""
    p, net = law(contexts=0), resolution.CoarseOperator()
    assert len(net.blocks) == 4 and all(m.a.out_features == 128 for m in net.blocks) and any(isinstance(m, torch.nn.SiLU) for m in net.modules()) | ("silu" in resolution.Residual.forward.__code__.co_names)
    with torch.no_grad():
        still, moved = (net(p, STATE, 0.4, torch.full((1, 1), v, dtype=D), process.Noise(1)) for v in (0.0, 0.3))
    assert torch.equal(still.W, STATE.W) and torch.equal(still.v, STATE.v) and bool((moved.W > STATE.W).all())


@proves("V-174")
def test_the_reference_checks_of_section_5():
    """Lines 657 to 678, as printed there for track A."""
    from scipy.special import logsumexp
    r, k, c = 9.0, 0.3, 1.4
    t = np.array([0.0, 0.2, 0.7, 1.0])
    shape, scale = np.diff(t ** c) / k, k * r
    assert np.allclose([sum(shape) * scale, sum(shape) * scale ** 2], [r, k * r * r]) and np.isclose(stats.gamma.cdf(8, sum(shape), scale=scale), stats.gamma.cdf(8, 1 / k, scale=scale))
    w = np.array([-1000.0, -1001.0, -1002.0])
    p = np.exp(w - logsumexp(w))
    assert np.isclose(p.sum(), 1) and 1 <= 1 / (p @ p) <= 3
    x = torch.tensor([[[0.0], [2.0], [4.0]]], dtype=D)
    assert float(path_scores.energy(x, torch.tensor([[2.0]], dtype=D), torch.tensor([[True]]), torch.ones(1, dtype=D))) == pytest.approx(0, abs=1e-12)


@proves("II7-03")
def test_the_diffusion_rival_has_a_cosine_schedule_and_learns_the_injected_noise():
    """Line 196: 100 cosine noise steps, MSE on the injected Gaussian noise."""
    d, x = alternatives.Diffusion(), torch.randn(6, 32)
    f = lambda t: math.cos((t / 100 + 0.008) / 1.008 * math.pi / 2) ** 2
    assert np.allclose(d.keep[:100].numpy(), [f(t) / f(0) for t in range(100)], atol=1e-9) and float(d.keep[100]) < 1e-5
    noise, seen = process.Noise(4), []
    t = (noise.uniform((6,)) * 100).long().clamp_max(99) + 1
    e = noise.normal(x.shape).float()
    d.denoise = lambda noisy, time, c, a: (seen.append((noisy, time)), (torch.zeros_like(noisy), None))[1]
    assert float(d.loss(x, torch.zeros(6, d.CONDITION), process.Noise(4))) == pytest.approx(float((e ** 2).mean()), rel=1e-5)
    a = d.keep[t][:, None].float()
    assert torch.allclose(seen[0][0], torch.sqrt(a) * x + torch.sqrt(1 - a) * e, atol=1e-6) and torch.allclose(seen[0][1].float(), t.float() / 100)


@proves("V-165")
def test_every_stage_of_v31_divides_a_term_by_its_mean_size_on_training_tools():
    """Line 629: divide each optimised component by a fixed positive mean absolute reference magnitude from training only, floored at 0.0001. Three batches with the
    values 2, -4 and 6 before the first update give 4, whatever comes later."""
    from types import SimpleNamespace
    from wp12_research import readers, train
    assert readers.sizes([dict(a=2.0, b=1e-9), dict(a=-4.0), dict(a=6.0)]) == dict(a=4.0, b=1e-4)
    net = torch.nn.Linear(1, 1)
    values = iter([2.0, -4.0, 6.0] + [100.0] * 50)
    data = SimpleNamespace(device="cpu", landmarks=lambda tools, rng: iter([[0], [1], [2]]), batch=lambda i: dict(force=(np.array(i), torch.ones(1, 1), None, None, None)))
    losses = SimpleNamespace(level_nll=lambda out, i: out.sum() * 0 + next(values))

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, name, x, ok, meta, num):
            return self.net(x)
    s = readers.NeuralSettings(rate=False, nuisance_weight=0.0, align="off", rank_weight=0.0)
    *_, info = readers.supervised(Encoder(), data, losses, [0], None, s, np.random.default_rng(1), epochs=2)
    assert info["reference"] == dict(level=4.0) and [h["level"] for h in info["history"]] == [100.0, 100.0]
    settings = train.configure(upstream(campaign())["settings"])
    assert settings["forecast"]["references"] == settings["joint"]["references"] == campaign().losses["reference_batches"] > 1
