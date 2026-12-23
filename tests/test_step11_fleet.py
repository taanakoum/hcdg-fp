"""Hierarchical wear model over several datasets (step 11)."""

import dataclasses

import numpy as np
import pytest

from wp10_hcdg.dynamics import Process
from wp10_hcdg.filter import run
from wp10_hcdg.numerics import student_t
from wp10_hcdg.survival import survival as reference_survival
from wp11_fleet import data, model, population


@pytest.fixture(autouse=True)
def small(monkeypatch, tmp_path):
    """Fewer grid nodes and an own cache keep these tests fast."""
    monkeypatch.setattr(model, "CS", np.array([1.0, 1.5]))
    monkeypatch.setattr(model, "KAPPAS", np.array([0.05, 0.2]))
    monkeypatch.setattr(model, "NOISES", np.array([5.0, 10.0]))
    monkeypatch.setattr(model, "CACHE", tmp_path)
    monkeypatch.setitem(data.UNIT, "sim", 1.0)
    model._load_table.cache_clear()
    model._alive.cache_clear()
    yield
    model._load_table.cache_clear()
    model._alive.cache_clear()


def simulated(rng, n, rate=75.0, rate_sd=0.3, x=None, beta=None, c=1.0, kappa=0.05, noise=5.0):
    out = []
    for i in range(n):
        xi = np.zeros(4) if x is None else x[i]
        r = rate * np.exp(rate_sd * rng.standard_normal() + (0 if beta is None else xi @ beta))
        s = np.arange(1, 61) * 0.1 * 75 / r
        w = 20 + np.cumsum(rng.gamma(np.diff(np.append(0, s ** c)) / kappa, kappa * r))
        end = data.crossing(s, w)
        out.append(data.Tool("sim", f"t{i}", tuple(s), tuple(w + noise * rng.standard_t(5, len(s))), end, tuple(xi)))
    return out


def fit(tools, prior=None, seed=0, n=400):
    return model.fit(tools, prior or model.Wide(), np.random.default_rng(seed), n=n)


def test_crossing_uses_the_isotonic_curve():
    assert data.isotonic([1, 3, 2, 4]).tolist() == [1, 2.5, 2.5, 4]
    assert data.crossing([1, 2, 3], [50, 90, 110]) == pytest.approx(2.5)
    assert data.crossing([1, 2], [50, 90]) is None
    assert data.crossing([1, 2, 3, 4], [50, 130, 40, 60]) is None  # one stray reading is no crossing


def test_datasets_have_the_common_form():
    for d in data.DATASETS:
        tools = data.load(d)
        assert len({t.name for t in tools}) == len(tools)
        for t in tools:
            assert (np.diff(t.exposure) > 0).all() and len(t.x) == len(data.CONDITIONS) and np.isfinite(t.x).all()
            assert np.isfinite(t.wear).all() and min(t.wear) > 0
    assert [sum(t.testable for t in data.load(d)) for d in data.DATASETS] == [10, 11, 8]
    assert not {"set1", "set6", "set17"} & {t.name for t in data.load("matwi")}


def test_table_equals_a_forward_filter():
    t = simulated(np.random.default_rng(1), 1)[0]
    t = dataclasses.replace(t, exposure=t.exposure[:5], wear=t.wear[:5], endpoint=None)
    g, tab = model.grid(), model.table(t)
    start, rate, cell = 10, 22, 1 * 4 + 0 * 2 + 1  # c = 1.5, kappa = 0.05, noise = 10
    p = np.zeros((len(g.rate), len(g.wear)))
    p[rate, start] = 1
    log = 0.0
    for step, y in zip(model._steps(np.array(t.exposure), 1.5, 0.05, g), t.wear):
        p = step.forward(p) * np.exp(student_t(y - g.wear, 10.0, model.NU))
        log += np.log(p.sum())
        p /= p.sum()
    assert np.log(tab.like[cell, start, rate]) + tab.log[cell] == pytest.approx(log, abs=1e-3)


def test_survival_equals_the_direct_sum():
    g, rng = model.grid(), np.random.default_rng(0)
    p = np.zeros((len(g.rate), len(g.wear)))
    p[15:30, 5:30] = rng.random((15, 25))
    p /= p.sum()
    h = np.array([0, 0.01, 0.1, 0.5, 1, 2, 5])
    got = model.survival(p, 1.5, 0.05, 0.4, h)
    assert np.allclose(got, reference_survival(p, g, Process(1.5, 0.05), 100.0, 400.0, 1000 * h), atol=2e-3)


def test_particles_agree_with_importance_sampling():
    tools = simulated(np.random.default_rng(2), 2)
    got = fit(tools, n=3000)["theta"]
    theta = model.Wide().sample(np.random.default_rng(5), 60000)
    life, z = model.reference(tools)
    like = np.concatenate([model.log_likelihood(v, [model.table(t) for t in tools], life, z) for v in np.split(theta, 60)])
    w = np.exp(like - like.max())
    w /= w.sum()
    assert 1 / (w ** 2).sum() > 200
    mean = w @ theta
    sd = np.sqrt(w @ (theta - mean) ** 2)
    assert (np.abs(got.mean(axis=0) - mean) < 0.3 * sd).all()
    assert (np.abs(np.log(got.std(axis=0) / sd)) < 0.3).all()


def test_later_readings_do_not_change_earlier_forecasts():
    tools = simulated(np.random.default_rng(3), 4)
    r, t = fit(tools[:3]), tools[3]
    a = model.forecast(t, [r])[0][:4]
    wear = np.array(t.wear)
    wear[4:] = 5.0
    assert a == model.forecast(t, [r], wear=tuple(wear))[0][:4]
    assert a == model.forecast(t, [r], exposure=t.exposure[:4], wear=t.wear[:4])[0]
    assert a == model.forecast(dataclasses.replace(t, endpoint=None), [r])[0][:4]


def test_joint_and_single_forecasts_agree():
    tools = simulated(np.random.default_rng(4), 4)
    a, b = fit(tools[:2]), fit(tools[1:3], seed=1)
    both, t = model.forecast(tools[3], [a, b]), tools[3]
    for r, rows in zip((a, b), both):
        assert np.allclose([q["mean"] for q in model.forecast(t, [r])[0]], [q["mean"] for q in rows], rtol=1e-9)


def test_forecast_does_not_depend_on_the_unit_of_time():
    tools = simulated(np.random.default_rng(6), 4, c=1.5)
    slow = [dataclasses.replace(t, exposure=tuple(3 * s for s in np.array(t.exposure)), endpoint=t.endpoint and 3 * t.endpoint)
            for t in tools]
    a = model.forecast(tools[3], [fit(tools[:3], n=1500)])[0][:5]
    b = model.forecast(slow[3], [fit(slow[:3], n=1500)])[0][:5]
    for x, y in zip(a, b):
        assert y["quantiles"][0.5] == pytest.approx(3 * x["quantiles"][0.5], rel=0.12)


def test_known_condition_is_learned_and_used():
    rng = np.random.default_rng(7)
    x = np.zeros((12, 4))
    x[::2, 0] = 1
    tools = simulated(rng, 12, rate_sd=0.1, x=x, beta=np.array([1.0, 0, 0, 0]))
    r = fit(tools[:10])
    assert r["theta"][:, model.BETA][:, 0].mean() == pytest.approx(1.0, abs=0.2)
    deep, shallow = (model.forecast(dataclasses.replace(tools[11], x=(v, 0, 0, 0)), [r])[0][0]["mean"] for v in (1.0, 0.0))
    assert deep < 0.6 * shallow


def test_population_without_datasets_is_centred_on_the_starting_prior():
    p = population.Population([], np.random.default_rng(0), draws=3000, thin=1)
    v = p.sample(np.random.default_rng(1), 20000)
    assert np.allclose(v.mean(axis=0), model.PRIOR_MEAN, atol=0.08)
    assert np.allclose(v.std(axis=0) / model.PRIOR_SD, np.sqrt(1.25), atol=0.08)
    one = v[:1]
    exact = p.log(one)[0] - p.log(one + 0.1)[0]
    m, s = p.m, p.s
    f = lambda q: np.log(np.mean(np.prod(np.exp(-0.5 * ((q - m) / s) ** 2) / s, axis=1)))
    assert exact == pytest.approx(f(one) - f(one + 0.1))


def test_message_recovers_a_gaussian_likelihood_and_never_adds_doubt():
    rng = np.random.default_rng(0)
    a = np.diag(np.linspace(1, 20, model.D))
    centre = model.PRIOR_MEAN + 0.3
    post = np.linalg.inv(a + np.diag(model.PRIOR_SD ** -2))
    mean = post @ (a @ centre + model.PRIOR_MEAN / model.PRIOR_SD ** 2)
    precision, b = population.message(rng.multivariate_normal(mean, post, 200000))
    assert np.allclose(np.diag(precision), np.diag(a), rtol=0.05)
    assert np.allclose(np.linalg.solve(precision, b), centre, atol=0.05)
    wide = population.message(rng.normal(model.PRIOR_MEAN, 1.2 * model.PRIOR_SD, (5000, model.D)))[0]
    assert np.linalg.eigvalsh(wide).min() > -1e-9


def test_agreeing_datasets_narrow_the_prior_and_disagreeing_ones_do_not():
    a = np.eye(model.D) * 400
    near = [(a, a @ (model.PRIOR_MEAN + d)) for d in (0.3, 0.32, 0.28, 0.3)]
    far = [(a, a @ (model.PRIOR_MEAN + d * model.PRIOR_SD)) for d in (-1.5, 1.5, -1, 1)]
    sd = [population.Population(v, np.random.default_rng(0)).sample(np.random.default_rng(1), 5000).std(axis=0) / model.PRIOR_SD
          for v in (near, far)]
    assert sd[0].max() < 0.6 and sd[1].min() > 0.6


def test_long_histories_do_not_underflow():
    """400 readings, some far off: without rescaling the evidence fell below the smallest float and gave NaN."""
    s = np.arange(1, 401) / 400
    y = 20 + 60 * s + np.where(np.arange(400) % 7 == 0, 60, 0)
    t = data.Tool("sim", "long", tuple(s), tuple(y), None)
    r = fit(simulated(np.random.default_rng(8), 2))
    q = model.forecast(t, [r])[0][-1]
    assert np.isfinite(list(q["quantiles"].values())).all() and q["quantiles"][0.95] > q["quantiles"][0.05]
