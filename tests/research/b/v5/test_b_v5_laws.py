"""Laws of gains and lifetimes: densities, tails, quantiles and scores against independent numbers."""

import math

import numpy as np
import pytest
import torch

from wp13_evidence import heads, registry, scores, targets
from wp13_evidence.v5 import flows, lifetime, tasks, utility

D = torch.float64


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.manual_seed(0)


# splines

def test_the_spline_can_be_undone_and_its_slope_is_the_derivative():
    raw = torch.randn(200, flows.RAW, dtype=D) * 2
    z = torch.linspace(-7, 7, 200, dtype=D)
    y, slope = flows.forward(raw, z)
    back, slope2 = flows.inverse(raw, y)
    assert torch.allclose(back, z, atol=1e-9) and torch.allclose(slope, slope2, atol=1e-8)
    e = 1e-6
    number = (flows.forward(raw, z + e)[0] - flows.forward(raw, z - e)[0]) / (2 * e)
    assert torch.allclose(torch.exp(slope), number, rtol=1e-4)
    outside = z.abs() >= flows.BOUND
    assert torch.equal(y[outside], z[outside]) and bool((slope[outside] == 0).all()) and bool((torch.exp(slope) > 0).all())
    assert torch.allclose(flows.forward(torch.zeros(1, flows.RAW, dtype=D), torch.tensor([1.234], dtype=D))[0], torch.tensor([1.234], dtype=D))


def test_the_flow_density_is_one_in_total_and_starts_standard_normal():
    c = flows.Conditioner(16).double()
    x = torch.randn(1, 16, dtype=D)
    y = torch.linspace(-12, 12, 24001, dtype=D)
    start = c(x)
    assert torch.allclose(torch.exp(start.log_prob(y[:, None])[:, 0]), torch.exp(-0.5 * y ** 2) / math.sqrt(2 * math.pi), atol=0.01)
    with torch.no_grad():
        for n in c.nets:
            n[-1].bias += 0.3 * torch.randn(flows.RAW)  # much more would make a spike that no grid can integrate
        c.last.bias += torch.tensor([0.3, -0.4])
    p = torch.exp(c(x).log_prob(y[:, None]))[:, 0]
    assert float(torch.trapezoid(p, y)) == pytest.approx(1, abs=1e-5)
    law = utility.FlowLaw(c(x))
    assert float(law.mean()[0]) == pytest.approx(float(torch.trapezoid(p * y, y)), abs=2e-3)
    assert float(law.below(0.2)[0]) == pytest.approx(float(torch.trapezoid(p[y <= 0.2], y[y <= 0.2])), abs=1e-3)
    assert float(law.below(law.quantile(0.9))[0]) == pytest.approx(0.9, abs=1e-9)


# gains

def example(n=6, zero=False):
    r = torch.randn(n, 5, dtype=D)
    return utility.Law(torch.log_softmax(torch.randn(n, 5, dtype=D), -1), r, torch.nn.functional.softplus(torch.randn(n, 5, dtype=D)) + 1e-3, torch.randn(n, dtype=D) if zero else None)


def test_moments_chances_and_quantiles_of_a_mixture_match_its_density():
    law, x = example(), torch.linspace(-15, 15, 30001, dtype=D)
    p = torch.exp(torch.stack([law.log_prob(v.expand(6)) for v in x], -1))
    area = lambda y: torch.trapezoid(y, x, dim=-1)
    assert torch.allclose(area(p), torch.ones(6, dtype=D), atol=1e-6)
    assert torch.allclose(law.mean(), area(p * x), atol=1e-6)
    assert torch.allclose(law.variance(), area(p * x ** 2) - area(p * x) ** 2, atol=1e-5)
    assert torch.allclose(law.above(0.0), area(p * (x > 0)), atol=2e-3) and torch.allclose(law.below(-0.1), area(p * (x < -0.1)), atol=2e-3)
    for q in utility.LEVELS:
        assert torch.allclose(law.below(law.quantile(q)), torch.full((6,), q, dtype=D), atol=1e-9)


def test_a_quantile_has_the_gradient_of_the_implicit_function():
    a, mu, s = torch.randn(5, dtype=D), torch.randn(5, dtype=D, requires_grad=True), torch.ones(5, dtype=D)
    q = lambda m: utility.Law(torch.log_softmax(a, -1), m, s).quantile(0.9)
    q(mu).backward()
    e = 1e-5
    for i in range(5):
        step = torch.zeros(5, dtype=D)
        step[i] = e
        with torch.no_grad():
            assert float(mu.grad[i]) == pytest.approx(float((q(mu + step) - q(mu - step)) / (2 * e)), abs=1e-6)


def test_ties_are_a_mass_only_where_the_forecasts_are_identical():
    """A small gain is no tie: it is scored by the density"""
    law = example(zero=True)
    g = torch.zeros(6, dtype=D)
    tie = torch.tensor([True, False] * 3)
    l = law.log_prob(g, tie)
    assert torch.allclose(l[tie], torch.nn.functional.logsigmoid(law.zero)[tie]) and not torch.allclose(l[~tie], torch.nn.functional.logsigmoid(law.zero)[~tie])
    assert torch.allclose(law.above(0.0) + law.below(0.0) + torch.sigmoid(law.zero), torch.ones(6, dtype=D))
    assert float(utility.Law(law.log_weight[:1], law.mu[:1], law.sd[:1], torch.tensor([9.0], dtype=D)).quantile(0.5)[0]) == pytest.approx(0, abs=1e-6)


def test_every_teacher_is_one_observation_and_a_missing_one_is_none():
    law = example()
    g = torch.randn(3, 6, dtype=D)
    g[1, 2] = math.nan
    l = utility.nll(law, "mixture", g)
    assert torch.isnan(l[1, 2]) and torch.allclose(l[0], -law.log_prob(g[0])) and int(torch.isnan(l).sum()) == 1
    net = utility.Utility(8, "mse")
    y = net.law(torch.zeros(2, 128))
    assert torch.allclose(utility.nll(y, "mse", torch.ones(1, 2, dtype=D)), (1 - y.mu[None, :, 0]) ** 2)


# lifetimes

def hazard(k=3, crossed=True, literal=False, dim=8, shape=(2,)):
    nets = [lifetime.HazardNet(dim, 1500.0, lifetime.LITERAL if literal else lifetime.SCALES).double() for _ in range(k)]
    return lifetime.Hazard(tasks.Experts(nets), torch.randn(*shape, k, dim, dtype=D), torch.randn(*shape, k, dtype=D) - 2 if crossed else None, 8 if literal else 1)


def flow(k=3, crossed=True, dim=8):
    c = flows.Conditioner(dim).double()
    with torch.no_grad():
        for n in c.nets:
            n[-1].weight += 0.3 * torch.randn_like(n[-1].weight)
    return lifetime.LifeFlow(c(torch.randn(2, k, dim, dtype=D)), torch.randn(2, k, dtype=D) - 2 if crossed else None)


def grid(k=3, crossed=True):
    return lifetime.Grid(torch.randn(2, k, 40, dtype=D) - 3, 60.0, torch.randn(2, k, dtype=D) - 2 if crossed else None)


LAWS = dict(hazard=hazard, flow=flow, grid=grid)


@pytest.mark.parametrize("name", LAWS)
def test_survival_density_and_mass_at_zero_make_one(name):
    m = lifetime.Mixture(LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    edges = [60.0 * i for i in range(41)]
    s = torch.stack([torch.exp(m.log_survival(t)) for t in edges], -1)
    assert bool((s.diff(dim=-1) < 0).all())
    assert torch.allclose(torch.exp(m.log_zero()) + s[:, 0], torch.ones(2, dtype=D), atol=1e-12)
    for t in (90.0, 777.0, 1510.0):  # density per second, not per kilosecond
        e = 0.01
        slope = (torch.exp(m.log_survival(t - e)) - torch.exp(m.log_survival(t + e))) / (2 * e)
        assert torch.allclose(torch.exp(m.log_density(t)), slope, rtol=1e-5)
    assert torch.equal(m.log_survival(-1.0), torch.zeros(2, dtype=D))


def test_the_integral_of_the_hazard_has_converged():
    """Twice the points or half the cells change nothing; the literal time scales need eight parts per cell for the same accuracy (B5-003)"""
    for literal in (False, True):
        law = hazard(literal=literal)
        t = torch.full((2, 3), 2345.6, dtype=D)
        a = law.cumulative(t)
        fine = lifetime.Hazard(law.net, law.h, law.crossed, 2 * law.parts).cumulative(t)
        dense = lifetime.Hazard(law.net, law.h, law.crossed, law.parts, 32).cumulative(t)
        assert torch.allclose(a, fine, rtol=1e-7, atol=1e-7) and torch.allclose(a, dense, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("name", LAWS)
def test_scores_of_every_kind_of_label(name):
    m = lifetime.Mixture(LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    S = lambda t: torch.exp(m.log_survival(t))
    assert torch.allclose(m.nll("right_censored", 400.0), -torch.log(S(400.0)))
    assert torch.allclose(m.nll("interval", 300.0, 600.0), -torch.log(S(300.0) - S(600.0)))
    assert torch.allclose(m.nll("interval", -5.0, 60.0), -torch.log(1 - S(60.0)))  # an interval over zero holds the mass at zero
    assert torch.allclose(m.nll("observed", 0.0), -m.log_zero()) and torch.allclose(m.nll("observed", 610.0), -m.log_density(610.0))
    assert torch.allclose(m.nll("observed", 610.0, cell=60.0), -torch.log(S(600.0) - S(660.0)))
    # late entry: the whole mixture is conditioned, not each expert on its own
    assert torch.allclose(m.nll("right_censored", 900.0, entry=300.0), -torch.log(S(900.0) / S(300.0)))
    with pytest.raises(ValueError):
        lifetime.Mixture(LAWS[name](crossed=False), torch.zeros(2, 3, dtype=D) - math.log(3)).nll("observed", 0.0)


@pytest.mark.parametrize("name", LAWS)
def test_quantiles_come_from_the_final_law_and_not_from_the_experts(name):
    law, w = LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1)
    m = lifetime.Mixture(law, w)
    q = m.quantile(0.5, 6000.0)
    inside = torch.isfinite(q)
    if bool(inside.any()):
        t = torch.where(inside, q, torch.ones_like(q))
        assert torch.allclose((1 - torch.exp(m.log_survival(t)))[inside], torch.full((int(inside.sum()),), 0.5, dtype=D).clamp(min=float(torch.exp(m.log_zero()).min())), atol=1e-6) or bool((q[inside] == 0).any())
    t = torch.linspace(0, 2400, 4801, dtype=D)
    s = torch.stack([torch.exp(m.log_survival(float(v))) for v in t[::40]], -1)
    assert torch.allclose(m.restricted_mean(2400.0), torch.trapezoid(s, t[::40], dim=-1), rtol=1e-3)


@pytest.mark.parametrize("name", LAWS)
def test_the_export_is_exact_at_the_edges_of_the_bins(name):
    """What the common scorer reads: hazards of 60 s bins with the same survival at 0, 60, ..., and the same interval losses"""
    task = registry.task("life.synthetic")
    fit = targets.TaskFit(bins=20, landmarks_free=False, tail_events=1)
    m = lifetime.Mixture(LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    law = heads.law(task, fit, m.params(20, 60.0))
    want = torch.stack([m.log_survival(60.0 * j) for j in range(22)], -1)
    assert torch.allclose(law.log_edges(), want[:, :21], atol=1e-7) and torch.allclose(law.log_survival(torch.tensor([1260.0])), want[:, 21:], atol=1e-7)
    assert torch.allclose(law.nll("interval", torch.tensor([300.0, 300.0]), torch.tensor([600.0, 600.0])), m.nll("interval", 300.0, 600.0), atol=1e-7)


# mixtures of whole laws

def forecast(name, k=3, q=4):
    t = registry.task(name)
    counts = (3, 4, 5)[:max(len(t.classes), 2)] if t.head in ("ordinal", "categorical", "status") else ()
    fit = targets.TaskFit(mean=80.0, sd=20.0, counts=counts)
    raw = torch.randn(q, 1, k, heads.width(t, fit) if t.head != "ordinal" else 3, dtype=D)
    return t, fit, tasks.Forecast(t, fit, torch.log_softmax(torch.randn(q, 1, k, dtype=D), -1), raw)


def label(values):
    v = torch.tensor(values, dtype=D)
    return targets.Target(torch.full((len(v),), targets.OBSERVED), v, v, v, torch.full((len(v),), math.nan, dtype=D))


@pytest.mark.parametrize("name, values", [("status.synthetic", [0, 1, 1, 0]), ("wear.synthetic", [60.0, 90.0, 140.0, 20.0]), ("grade.synthetic", [0, 1, 2, 1]), ("damage.synthetic", [2, 0, 1, 1])])
def test_the_common_scorer_gives_a_mixture_the_score_that_trained_it(name, values):
    t, fit, f = forecast(name)
    assert torch.allclose(heads.losses(t, fit, f.params(), label(values)), f.loss(label(values)), atol=1e-7)
    y = values[0] if t.head != "student" else (values[0] - fit.mean) / fit.sd
    one = tasks.Forecast(t, fit, torch.zeros(4, 1, 1, dtype=D), f.raw[:, :, :1])
    by_hand = sum(math.exp(float(f.log_weight[0, 0, k])) * math.exp(-float(tasks.Forecast(t, fit, torch.zeros(4, 1, 1, dtype=D), f.raw[:, :, k:k + 1]).loss(label(values))[0, 0])) for k in range(3))
    assert float(f.loss(label(values))[0, 0]) == pytest.approx(-math.log(by_hand)) and math.isfinite(y) and one is not None


def test_a_mixture_lets_two_faults_depend_on_each_other():
    """Two experts that each see independent faults, one both and one none: their mixture knows that the faults come together, the product of its margins does not"""
    t = registry.task("fault.synthetic")
    raw = torch.tensor([[[[8.0, 8.0], [-8.0, -8.0]]]], dtype=D)
    f = tasks.Forecast(t, targets.TaskFit(), torch.full((1, 1, 2), math.log(0.5), dtype=D), raw)
    joint = float(f.loss(label([3]))[0, 0])
    margins = float(heads.losses(t, targets.TaskFit(), f.params(), label([3]))[0, 0])
    assert joint == pytest.approx(math.log(2) / 2, abs=1e-3) and margins == pytest.approx(math.log(2), abs=1e-3)


def test_averaging_draws_averages_their_laws():
    t, fit, a = forecast("wear.synthetic")
    _, _, b = forecast("wear.synthetic")
    y = label([60.0, 90.0, 140.0, 20.0])
    both = tasks.join([a, b]).loss(y)
    assert torch.allclose(both, -torch.logsumexp(torch.stack([-a.loss(y), -b.loss(y)]) - math.log(2), 0))


def test_the_divergence_of_two_wear_mixtures():
    p, q = torch.randn(1, 9, dtype=D), torch.randn(1, 9, dtype=D)
    y = torch.linspace(-400, 400, 800001, dtype=D)
    lp, lq = (-scores.student_mixture_nll(v[:, None], y[None]) for v in (p, q))
    exact = float(torch.trapezoid(torch.exp(lp) * (lp - lq), y, dim=-1))
    assert float(scores.student_mixture_kl(p, q)) == pytest.approx(exact, rel=0.02)
    assert float(scores.student_mixture_kl(p, p)) == 0
    one = torch.tensor([[0.0, 0.4, 0.2]], dtype=D)
    assert float(scores.student_mixture_kl(one, p)) >= 0 and torch.allclose(scores.student_mixture_nll(one, torch.tensor([1.0], dtype=D)), scores.student_nll(one[:, 1], scores.student_scale(one[:, 2]), torch.tensor([1.0], dtype=D)))
    level = scores.student_mixture_quantile(p[0], 0.8)
    assert scores.student_mixture_cdf(p[0], level)[0] == pytest.approx(0.8, abs=1e-9) and np.isfinite(level)


def test_onset_combines_the_hazards_of_an_interval_before_time_multiplies_them():
    """S over two intervals is the product of the factors of each interval. Mixing survival curves instead would give another number."""
    t = registry.task("onset.synthetic")
    law = hazard(crossed=False, shape=(1, 1))
    w = torch.log_softmax(torch.randn(1, 1, 3, dtype=D), -1)
    f = tasks.Forecast(t, targets.TaskFit(), w, life=law)
    span = torch.tensor([90.0], dtype=D)
    a = law.cumulative(torch.full((1, 1, 3), 90.0, dtype=D))
    assert torch.allclose(f.interval_hazard(span), (torch.exp(w) * a).sum(-1))
    nan = torch.tensor([math.nan], dtype=D)
    seen = targets.Target(torch.tensor([targets.INTERVAL]), nan, torch.zeros(1, dtype=D), span, span)
    none = targets.Target(torch.tensor([targets.CENSORED]), nan, span, torch.tensor([math.inf], dtype=D), span)
    assert torch.allclose(torch.exp(-f.loss(seen)) + torch.exp(-f.loss(none)), torch.ones(1, 1, dtype=D))
