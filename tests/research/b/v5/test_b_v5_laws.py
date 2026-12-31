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

def hazard(k=3, crossed=True, long=False, dim=8, shape=(2,)):
    nets = [lifetime.HazardNet(dim, 1500.0, lifetime.LONG if long else lifetime.SCALES).double() for _ in range(k)]
    return lifetime.Hazard(tasks.Experts(nets), torch.randn(*shape, k, dim, dtype=D), torch.randn(*shape, k, dtype=D) - 2 if crossed else None, 1 if long else lifetime.PARTS)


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
    """Plan II.8: "Double nodes and halve intervals for convergence." The scales of the plan, 1 to 1000 s, need eight parts per cell; ten times longer ones need one (B5-057)"""
    for long in (False, True):
        law = hazard(long=long)
        t = torch.full((2, 3), 2345.6, dtype=D)
        a = law.cumulative(t)
        fine = lifetime.Hazard(law.net, law.h, law.crossed, 2 * law.parts).cumulative(t)
        dense = lifetime.Hazard(law.net, law.h, law.crossed, law.parts, 32).cumulative(t)
        assert torch.allclose(a, fine, rtol=1e-7, atol=1e-7) and torch.allclose(a, dense, rtol=1e-7, atol=1e-7)



def test_a_long_life_is_integrated_in_pieces_with_the_same_gradient(monkeypatch):
    """What does not fit into the memory is computed again for its gradient: no life is cut, and no number changes"""
    law, t, out = hazard(), torch.full((2, 3), 2345.6, dtype=D), []
    for chunk in (2 ** 22, 2 ** 12):
        monkeypatch.setattr(lifetime, "CHUNK", chunk)
        law.edges, h = None, law.h.detach().requires_grad_()
        a = lifetime.Hazard(law.net, h, law.crossed).cumulative(t)
        out.append((a.detach(), *torch.autograd.grad(a.sum(), [h, *(p for n in law.net.nets for p in n.parameters())])))
    assert len(out[0]) > 5 and all(torch.allclose(x, y, rtol=1e-12, atol=1e-12) for x, y in zip(*out))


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
    want = torch.stack([m.log_survival(60.0 * j) for j in range(21)], -1)
    assert law.parts == m.law.fine and torch.allclose(law.log_edges()[:, ::law.parts], want, atol=1e-7)
    at = 1200.0 + 60.0 / law.parts  # one part into the tail
    assert torch.allclose(law.log_survival(torch.tensor([at])), m.log_survival(at)[:, None], atol=1e-7)
    masses = torch.cat([torch.exp(m.log_zero())[:, None], -torch.exp(want).diff(dim=-1), torch.exp(want[:, -1:])], -1)
    assert torch.allclose(torch.exp(law.log_masses()), masses, atol=1e-7)  # on the common bins, whatever the resolution of the law
    for t in (1.0, 60.0, 61.0, 610.0):  # an event is judged on its bin of 60 s, as every other decoder is
        assert torch.allclose(law.nll("observed", torch.tensor([t, t])), m.nll("observed", t, cell=60.0), atol=1e-7)
    assert torch.allclose(law.nll("interval", torch.tensor([300.0, 300.0]), torch.tensor([600.0, 600.0])), m.nll("interval", 300.0, 600.0), atol=1e-7)


@pytest.mark.parametrize("name", LAWS)
def test_a_sealed_lifetime_keeps_its_score_between_the_edges(name):
    """Readings of Nonastreda end intervals at any second. On bins of 60 s the sealed law was up to several hundredths of a nat away from the law itself. The
    error is of first order: half the width of a part, half the error. The spline of this test is bent far more than one that starts near the identity."""
    task, fit = registry.task("life.synthetic"), targets.TaskFit(bins=40, landmarks_free=False, tail_events=1)
    m = lifetime.Mixture(LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    two, worst = lambda v: torch.full((2,), float(v), dtype=D), {}
    for fine in (1, m.law.fine // 2, m.law.fine):
        law, e = heads.law(task, fit, m.params(40, 60.0, fine)), []
        for a, b in ((97.3, 131.8), (413.7, 702.1), (1511.1, 1602.9)):
            e += [law.nll("interval", two(a), two(b)) - m.nll("interval", a, b), law.nll("right_censored", two(a)) - m.nll("right_censored", a)]
        worst[fine] = float(torch.stack(e).abs().max())
    assert worst[m.law.fine] < (5e-3 if name == "flow" else 2e-3) and worst[m.law.fine] < worst[1] / 5 and worst[m.law.fine] < 0.7 * worst[m.law.fine // 2]


@pytest.mark.parametrize("name", LAWS)
def test_a_late_entry_conditions_the_law_in_training_and_in_scoring(name):
    """`entry` in a target: the asset would not be in the records without having survived until then. 0 is no condition, not survival of the first moment."""
    task, fit = registry.task("life.synthetic"), targets.TaskFit(bins=40, landmarks_free=False, tail_events=1)
    m = lifetime.Mixture(LAWS[name](shape=(2, 1)) if name == "hazard" else LAWS[name](), torch.log_softmax(torch.randn(2, 3, dtype=D), -1)[:, None] if name == "hazard" else torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    if name != "hazard":
        m = lifetime.Mixture(axis(m.law), m.log_weight[:, None])
    v = lambda *x: torch.tensor(x, dtype=D)
    S = lambda t: torch.exp(m.log_survival(t))[:, 0]
    for code, lower, upper, by_hand in ((targets.CENSORED, 900.0, math.inf, lambda: S(900.0)), (targets.INTERVAL, 600.0, 900.0, lambda: S(600.0) - S(900.0)), (targets.OBSERVED, 610.0, 610.0, lambda: S(600.0) - S(660.0))):
        y = targets.Target(torch.full((2,), code), v(lower, lower), v(lower, lower), v(upper, upper), v(60.0, 60.0), v(300.0, 0.0))
        want = -torch.log(by_hand() / torch.stack([S(300.0)[0], torch.ones((), dtype=D)]))
        assert torch.allclose(lifetime.losses(m, y, 60.0)[:, 0], want, atol=1e-9)
        assert torch.allclose(heads.losses(task, fit, m.params(40, 60.0), y)[:, 0], want, atol=1e-7)
    y = targets.Target(torch.full((2,), targets.OBSERVED), v(610.0, 610.0), v(610.0, 610.0), v(610.0, 610.0), v(60.0, 60.0), v(605.0, 605.0))  # entry inside the bin of the event
    want = -torch.log((S(605.0) - S(660.0)) / S(605.0))
    assert torch.allclose(lifetime.losses(m, y, 60.0)[:, 0], want, atol=1e-9) and torch.allclose(heads.losses(task, fit, m.params(40, 60.0), y)[:, 0], want, atol=1e-7)
    late = targets.Target(torch.full((2,), targets.CENSORED), v(200.0, 200.0), v(200.0, 200.0), v(math.inf, math.inf), v(60.0, 60.0), v(300.0, 300.0))
    for score in (lambda: lifetime.losses(m, late), lambda: heads.losses(task, fit, m.params(40, 60.0), late)):
        with pytest.raises(ValueError):
            score()


def axis(law):
    """The same law with an axis for the views"""
    if isinstance(law, lifetime.Grid):
        return lifetime.Grid(law.law.logits[:, None], 60.0, law.crossed[:, None])
    f = law.flow
    return lifetime.LifeFlow(flows.Flow.of([r[:, None] for r in f.raws], f.loc[:, None], f.scale[:, None]), law.crossed[:, None])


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


@pytest.mark.parametrize("name, values", [("status.synthetic", [0, 1, 1, 0]), ("wear.synthetic", [60.0, 90.0, 140.0, 20.0]), ("grade.synthetic", [0, 1, 2, 1]), ("damage.synthetic", [2, 0, 1, 1]), ("fault.synthetic", [3, 0, 1, 2])])
def test_the_common_scorer_gives_a_mixture_the_score_that_trained_it(name, values):
    t, fit, f = forecast(name)
    assert torch.allclose(heads.losses(t, fit, f.params(), label(values)), f.loss(label(values)), atol=1e-7)
    y = values[0] if t.head != "student" else (values[0] - fit.mean) / fit.sd
    one = tasks.Forecast(t, fit, torch.zeros(4, 1, 1, dtype=D), f.raw[:, :, :1])
    n = len(t.classes) if t.head == "multilabel" else 1  # findings count as one joint outcome, whose score is divided by their number
    by_hand = sum(math.exp(float(f.log_weight[0, 0, k])) * math.exp(-n * float(tasks.Forecast(t, fit, torch.zeros(4, 1, 1, dtype=D), f.raw[:, :, k:k + 1]).loss(label(values))[0, 0])) for k in range(3))
    assert float(f.loss(label(values))[0, 0]) == pytest.approx(-math.log(by_hand) / n) and math.isfinite(y) and one is not None


def test_a_mixture_lets_two_faults_depend_on_each_other():
    """Two experts that each see independent faults, one both and one none: their mixture knows that the faults come together, and the sealed forecast has to
    keep that knowledge. It once held the margins alone and was scored log 2 instead of half of it."""
    from wp13_evidence import calibration, evaluate
    t, fit = registry.task("fault.synthetic"), targets.TaskFit()
    raw = torch.tensor([[[[8.0, 8.0], [-8.0, -8.0]]]], dtype=D)
    f = tasks.Forecast(t, fit, torch.full((1, 1, 2), math.log(0.5), dtype=D), raw)
    p = f.params()
    assert float(f.loss(label([3]))[0, 0]) == pytest.approx(math.log(2) / 2, abs=1e-3)
    for y in range(4):
        assert float(heads.losses(t, fit, p, label([y]))[0, 0]) == pytest.approx(float(f.loss(label([y]))[0, 0]), abs=1e-12)
    said = evaluate.summary(t, fit, p[0])
    assert said["p_a"] == pytest.approx(0.5) and said["p_b"] == pytest.approx(0.5)
    # divergence of the joint laws against the sum over the four outcomes
    q = tasks.Forecast(t, fit, torch.log_softmax(torch.randn(1, 1, 2, dtype=D), -1), torch.randn(1, 1, 2, 2, dtype=D)).params()
    chance = lambda v: torch.stack([torch.exp(-2 * heads.losses(t, fit, v, label([y]))[0, 0]) for y in range(4)])
    a, b = chance(q), chance(p)
    assert float(a.sum()) == pytest.approx(1) and float(heads.divergence(t, fit, q, p)[0, 0]) == pytest.approx(float((a * torch.log(a / b)).sum()) / 2, rel=1e-9)
    cooler = calibration.apply(t, q, [0.5])
    assert torch.allclose(scores.multilabel_parts(cooler, 2)[0], scores.multilabel_parts(q, 2)[0]) and torch.allclose(scores.multilabel_parts(cooler, 2)[1], scores.multilabel_parts(q, 2)[1] * math.exp(-0.5))


def test_a_finding_that_nobody_judged_is_neither_present_nor_absent():
    """Bits 2 and 3 of a label with two findings say which of them were not looked at"""
    t, fit, f = forecast("fault.synthetic", q=3)
    y = label([1.0, 1.0 + 8.0, 3.0 + 4.0])  # a seen and b not there; a seen, b not judged; b seen, a not judged
    found, said = heads.losses(t, fit, f.params(), y), f.loss(y)
    assert torch.allclose(found, said, atol=1e-12)
    yes, _ = scores.multilabel_margins(f.params(), 2)
    assert float(found[1, 0]) == pytest.approx(-float(yes[1, 0, 0])) and float(found[2, 0]) == pytest.approx(-float(yes[2, 0, 1]))
    single = torch.randn(3, 1, 2, dtype=D)  # one law: the same rule, and with every finding judged the mean binary score of V3
    assert float(heads.losses(t, fit, single, y)[1, 0]) == pytest.approx(-float(torch.nn.functional.logsigmoid(single[1, 0, 0])))
    assert torch.allclose(heads.losses(t, fit, single, label([1.0, 2.0, 3.0]))[:, 0], scores.multilabel_nll(single[:, 0], torch.tensor([[1, 0], [0, 1], [1, 1]]), torch.ones(3, 2)))
    with pytest.raises(ValueError):
        f.loss(label([12.0, 1.0, 1.0]))
    row = lambda asset, v: (asset, targets.OBSERVED, float(v), float(v), float(v))
    rows = [row("a", 1), row("a", 1 + 8), row("b", 2), row("b", 3 + 8)]
    l, _ = targets.reference_losses(t, rows, rows, 0)
    p = [(3 + 0.5) / 5, (1 + 0.5) / 3]  # the first finding was judged four times, the second twice
    assert l[1] == pytest.approx(-math.log(p[0])) and l[0] == pytest.approx(-(math.log(p[0]) + math.log(1 - p[1])) / 2)


def test_a_wear_law_of_flows_is_sealed_and_scored_as_it_was_trained():
    from wp13_evidence import calibration, evaluate
    t, fit = registry.task("wear.synthetic"), targets.TaskFit(mean=80.0, sd=20.0, form="flow")
    head = tasks.Head(t, fit, 8, 0.0, wear="flow").double()
    with torch.no_grad():
        for n in head.net[-1].nets:
            n[-1].weight += 0.3 * torch.randn_like(n[-1].weight)
    f = tasks.Forecast(t, fit, torch.log_softmax(torch.randn(4, 1, 3, dtype=D), -1), head(torch.randn(4, 1, 3, 8, dtype=D)).detach())
    y, p = label([60.0, 90.0, 140.0, 20.0]), f.params()
    assert p.shape[-1] == 3 * flows.NUMBERS and torch.allclose(heads.losses(t, fit, p, y), f.loss(y), atol=1e-9)
    x = torch.linspace(-60, 60, 120001, dtype=D)
    density = torch.exp(-flows.mixture_nll(p[:1, 0].expand(len(x), -1), x))
    assert float(torch.trapezoid(density, x)) == pytest.approx(1, abs=1e-5) and float(flows.mixture_mean(p[0, 0])) == pytest.approx(float(torch.trapezoid(density * x, x)), abs=1e-3)
    said = evaluate.summary(t, fit, p[:1, 0])
    level = (said["q95"] - 80) / 20
    assert flows.mixture_cdf(p[0, 0], level)[0] == pytest.approx(0.95, abs=1e-8) and float(torch.trapezoid(density * (x <= level), x)) == pytest.approx(0.95, abs=1e-3)
    other = torch.exp(-flows.mixture_nll(p[1:2, 0].expand(len(x), -1), x))
    exact = float(torch.trapezoid(density * torch.log(density.clamp(min=1e-300) / other.clamp(min=1e-300)), x))
    assert float(heads.divergence(t, fit, p[0, 0], p[1, 0])) == pytest.approx(exact, rel=0.05, abs=0.01)
    wider = calibration.apply(t, p, [math.log(2.0)], fit)
    a, b = flows.parts(p)[1], flows.parts(wider)[1]
    assert torch.allclose(b.scale, 2 * a.scale, rtol=1e-6) and torch.equal(b.loc, a.loc)


def test_the_correction_of_a_lifetime_does_not_depend_on_its_resolution():
    """Numbers fitted on bins of 60 s, applied to a law on parts of 5 s: about the same law comes out"""
    from wp13_evidence import calibration
    task, fit = registry.task("life.synthetic"), targets.TaskFit(bins=20, landmarks_free=False, tail_events=1)
    m = lifetime.Mixture(hazard(), torch.log_softmax(torch.randn(2, 3, dtype=D), -1))
    coarse, fine = (heads.law(task, fit, calibration.apply(task, m.params(20, 60.0, n), [0.4, 0.1, 0.2], fit)) for n in (1, 12))
    before = heads.law(task, fit, m.params(20, 60.0))
    t = torch.tensor([600.0, 1200.0])
    assert torch.allclose(coarse.log_survival(t), fine.log_survival(t), rtol=0.01) and bool((coarse.log_survival(t) / before.log_survival(t) > 1.05).all())


def test_averaging_draws_averages_their_laws():
    t, fit, a = forecast("wear.synthetic")
    _, _, b = forecast("wear.synthetic")
    y = label([60.0, 90.0, 140.0, 20.0])
    both = tasks.join([a, b]).loss(y)
    assert torch.allclose(both, -torch.logsumexp(torch.stack([-a.loss(y), -b.loss(y)]) - math.log(2), 0))


@pytest.mark.parametrize("kind", ["mixture", "gaussian", "hurdle", "flow"])
def test_quantiles_over_several_draws_are_those_of_the_average_law(kind):
    """Two draws that lie apart: the 0.1 quantile of their average is near the lower one, the average of the two 0.1 quantiles is somewhere in the middle"""
    net = utility.Utility(8, kind).double()
    laws = [net.law(torch.randn(3, 128, dtype=D)), net.law(torch.randn(3, 128, dtype=D))]
    if kind == "flow":
        laws[0].flow.loc, laws[1].flow.loc = laws[0].flow.loc - 3, laws[1].flow.loc + 3
    else:
        laws[0].mu, laws[1].mu = laws[0].mu - 3, laws[1].mu + 3
    one, x = utility.join(laws), torch.tensor([-3.2, 0.1, 2.9], dtype=D)
    assert torch.allclose(one.below(x), (laws[0].below(x) + laws[1].below(x)) / 2, atol=1e-12) and torch.allclose(one.mean(), (laws[0].mean() + laws[1].mean()) / 2, atol=1e-12)
    assert torch.allclose(torch.exp(one.log_prob(x)), (torch.exp(laws[0].log_prob(x)) + torch.exp(laws[1].log_prob(x))) / 2, atol=1e-12)
    with torch.no_grad():
        for level in utility.LEVELS:
            q = one.quantile(level)
            assert bool((one.below(q - 1e-6) <= level + 1e-6).all()) and bool((one.below(q + 1e-6) >= level - 1e-6).all())
        wrong = (laws[0].quantile(0.1) + laws[1].quantile(0.1)) / 2
        assert bool((one.quantile(0.1) < wrong - 1).all())
        s = utility.describe(one)
        assert torch.allclose(s[:, 1] ** 2, one.variance()) and float(s[:, 1].min()) > 2.5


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


def test_an_onset_that_is_known_to_the_second_has_a_density():
    """Regression: a label with an exact time had no score and was dropped in silence. Integrated intensity minus log intensity is minus the log of the density:
    together with the chance of no event it makes one, and it does not need the next inspection."""
    t, law = registry.task("onset.synthetic"), hazard(crossed=False, shape=(1, 1))
    f = tasks.Forecast(t, targets.TaskFit(), torch.log_softmax(torch.randn(1, 1, 3, dtype=D), -1), life=law)
    one = lambda v: torch.tensor([float(v)], dtype=D)
    seen = lambda at, span: f.loss(targets.Target(torch.tensor([targets.OBSERVED]), one(at), one(at), one(at), one(span)))
    x = np.linspace(0.5, 119.5, 120)
    density = sum(float(torch.exp(-seen(v, 120.0))) for v in x)
    none = float(torch.exp(-f.loss(targets.Target(torch.tensor([targets.CENSORED]), one(math.nan), one(120), one(math.inf), one(120)))))
    assert density + none == pytest.approx(1, abs=1e-5) and 0 < none < 1
    assert torch.equal(seen(40, 120.0), seen(40, math.nan))
    assert torch.allclose(seen(150, 120.0), f.loss(targets.Target(torch.tensor([targets.CENSORED]), one(math.nan), one(120), one(math.inf), one(120)))), "after the next look it is no event of this interval"


@pytest.mark.parametrize("kind", utility.KINDS)
def test_the_laws_of_gains_are_the_same_under_mixed_precision(kind):
    """Regression: a fit on a card computes in half precision with eight binary digits, and the utility network did so up to its last map"""
    net, x = utility.Utility(32, kind), [torch.randn(5, n) for n in (32, 32, 32, 16, 40, 24)]
    y = torch.randn(5, dtype=D) * 0.1

    def run():
        z = net.features(*x)
        law = net.law(z)
        return z, law.log_prob(y), net.moments(z)
    plain = run()
    with torch.autocast("cpu", torch.bfloat16):
        mixed = run()
    assert all(torch.equal(a, b) for a, b in zip(plain, mixed)) and plain[0].dtype == torch.float32


def test_the_hazard_is_the_same_under_mixed_precision():
    net, h, at = lifetime.HazardNet(8), torch.randn(3, 8), torch.linspace(1, 3000, 50, dtype=D).expand(3, -1)
    plain = net(h, at)
    with torch.autocast("cpu", torch.bfloat16):
        assert torch.equal(net(h, at), plain) and torch.equal(net(h.to(torch.bfloat16), at), net(h.to(torch.bfloat16).float(), at))
