"""The fitting stages on SYNTHETIC tools: what they learn, what they may see, and that they can be resumed."""

import dataclasses

import numpy as np
import pytest
import torch

from p14_common.contracts import ContractError
from p14_common.synthetic import REGISTRY
from wp12_research import fixture
from wp12_research import train as tr
from wp12_research.evaluate import GRID
from wp12_research.observations import Proxies

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def data():
    c, scope, store, labels, out = fixture.setting("positive", 1)
    d = tr.TrainingData(scope, "synthetic", c.records, c.links, REGISTRY, store, labels)
    rate = np.array([c.truth[a.key]["rate"] for a in scope.fit])  # the exact grid fit has its own test; here only a sensible start is needed
    start = dict(kappa=0.05, sigma=4.0, mu=float(np.log(rate).mean()), sigma_u=float(np.log(rate).std()), w0_mean=10.0, w0_sd=4.0, log_evidence=0.0)
    d.sigma = start["sigma"]
    return d, start, c


def proxies(data, truth, informative):
    """Level readings that follow the wear; rate readings that follow the true speed of the tool, or nothing at all."""
    rng, out = np.random.default_rng(0), []
    rate = np.array([truth[e.asset]["rate"] for e in data.events])
    for t, e in enumerate(data.events):
        W = np.interp(e.s[e.at], e.s[e.passes], data.wear[t])
        z = np.column_stack([W + rng.normal(0, 4, len(W)), *(((rate[t] - rate.mean()) * h if informative else 0) + rng.normal(0, 3, len(W)) for h in (0.2, 0.4, 0.8))])
        out.append(Proxies(z, np.full_like(z, 4.0), np.zeros((len(W), 0), np.float32)))
    return out


def rates_of(c):
    return c.truth


@pytest.mark.parametrize("informative", [True, False])
def test_the_law_believes_a_rate_reading_only_as_far_as_it_follows_the_rate(data, informative):
    d, start, c = data
    prox = proxies(d, rates_of(c), informative)
    process = tr.process_of(tr.fit_dynamics(d, start, dict(tr.SCHEMA["process"], kind="static"), 0)).requires_grad_(False)
    src = np.concatenate([e.src for e in d.events])
    known = [k for k in np.unique(src) if (src == k).sum() >= 20]
    assert len(known) == 2
    base = tr.ChangeBaseline(weights=np.array([[27 * h, 0, 0] for h in (0.2, 0.4, 0.8)]), sd=np.full(3, 5.0))
    law = tr.fit_law(d, prox, process, start["sigma"], base, dict(tr.SCHEMA["law"], history="none", steps=60, paths=8), 0)
    slope = law["observation"].slope.detach().numpy()[known]
    assert (slope[:, 0] > 0.7).all()  # wear itself is read
    if informative:
        assert slope[:, 2:].min() > 0.5
    else:
        assert np.abs(slope[:, 1:]).max() < 0.3


def test_the_usual_growth_with_wear_and_exposure_does_not_hide_what_a_rate_reading_says(data):
    """A reader reports how far a tool departs from what is usual at its wear and exposure, on a scale of its own. What is usual changes along
    the life of every tool; if the slope has to follow that as well, it ends near zero."""
    d, start, c = data
    rng, truth, prox = np.random.default_rng(2), rates_of(c), []
    rate = np.array([truth[e.asset]["rate"] for e in d.events])
    for p, r in zip(proxies(d, truth, False), rate):
        n = len(p.z)
        prox.append(Proxies(np.column_stack([p.z[:, 0], *(0.3 * (r - rate.mean()) * h + rng.normal(0, 1.0, n) for h in (0.2, 0.4, 0.8))]), p.sd, p.vector))
    process = tr.process_of(tr.fit_dynamics(d, start, dict(tr.SCHEMA["process"], kind="static"), 0)).requires_grad_(False)
    usual = tr.ChangeBaseline(weights=np.array([[5 * h, 40 * h, 10 * h] for h in (0.2, 0.4, 0.8)]), sd=np.full(3, 5.0))
    law = tr.fit_law(d, prox, process, start["sigma"], usual, dict(tr.SCHEMA["law"], history="none", steps=60, paths=8), 0)
    src = np.concatenate([e.src for e in d.events])
    known = [k for k in np.unique(src) if (src == k).sum() >= 20]
    slope = law["observation"].slope.detach().numpy()[known][:, 2:]
    assert slope.min() > 0.15 and slope.max() < 0.5


SMALL = dict(reader=dict(kind="ridge"), process=dict(kind="ou", steps=0), law=dict(steps=10, paths=4, history="graph", window=8), forecast=dict(steps=1, paths=8, particles=12, nodes=5),
             filter=dict(particles=32, nodes=5))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    c, scope, store, labels, out = fixture.setting("positive", 1)
    return c, scope, store, labels, out, tr.Stages(tmp_path_factory.mktemp("stages"), "test")


def fitted(world, monkeypatch=None, **more):
    c, scope, store, labels, out, stages = world
    return tr.fit(scope, tr.configure(SMALL, more), 17, stages, "synthetic", store, labels, c.records, c.links, log=lambda m: None)


@pytest.fixture(autouse=True)
def quick_grid(monkeypatch):
    """The exact grid fit of the static process takes most of a minute and has its own test."""
    monkeypatch.setattr(tr, "exact_static", lambda data, c, individual=True, error=0.0: dict(kappa=0.05, sigma=4.0, mu=4.2, sigma_u=0.4 if individual else 0.02, w0_mean=12.0, w0_sd=4.0, log_evidence=0.0))


def forecasts(world, model, name="natural", n=4, **about):
    from p14_common import api
    from p14_common.replay import queries, visible_prefix
    from wp12_research import scenarios
    c, scope, store, labels, *_ = world
    a = scope.predict[0]
    mine, asked = [r for r in c.records if r.acquisition.asset == a], queries(c.records, a)
    f = scenarios.forecaster(model.parts, store, name, labels, asked, model.parts, make=lambda p, s, **k: model.forecaster(s, **k), draws=64, **about)
    with torch.no_grad():
        return [api.predict(visible_prefix(mine, c.links, q, scenarios.intervention(name, mine), REGISTRY), f, name, None) for q in asked[2:2 + n]]


@pytest.fixture(scope="module")
def larger(tmp_path_factory):
    """Nine tools that all reach the limit; most synthetic tools do not, and a life law needs lives."""
    c, scope, store, labels, out = fixture.setting("positive", 0, tools=26)
    worn = [a for a in c.assets if c.truth[a.key]["wear"][-1] > 118][:9]
    assert len(worn) == 9
    scope = dataclasses.replace(scope, fit=tuple(worn[1:]), predict=(worn[0],))
    return c, scope, store, labels, out, tr.Stages(tmp_path_factory.mktemp("stages"), "test")


@pytest.mark.parametrize("kind", ["physical", "clock_only", "direct", "ratio", "mixture"])
def test_every_mechanism_fits_and_forecasts(world, larger, kind):
    world = larger if kind in ("direct", "ratio", "mixture") else world
    m = fitted(world, mechanism=dict(kind=kind))
    P = forecasts(world, m)
    assert not any(p.failed for p in P), [p.failed for p in P]
    for p in P:
        s = p.arrays["survival"]
        assert (np.diff(s) <= 1e-9).all() and 0 <= s[-1] <= s[0] <= 1 and p.arrays["change"].shape == (64 if kind != "mixture" else 1024, len(GRID))
        assert p.point["wear"] > 0 and p.scope == m.parts.scope.digest
    again = forecasts(world, fitted(world, mechanism=dict(kind=kind)))
    assert all(np.array_equal(a.arrays["survival"], b.arrays["survival"]) for a, b in zip(P, again))  # from the stored stages, bit for bit


def test_the_matched_regime_shares_the_damage_and_the_anchor_is_told_once(world):
    m = fitted(world)
    control = fitted(world, law=dict(SMALL["law"], progression=False))
    c, scope, store, labels, *_ = world
    a, b = forecasts(world, control)[0], None
    from wp12_research import scenarios
    base = scenarios.forecaster
    try:
        scenarios.forecaster = lambda parts, s, name, l, q, _, **k: base(parts, s, name, l, q, control.parts, **k)
        b = forecasts(world, m, "matched")[0]
    finally:
        scenarios.forecaster = base
    assert np.allclose(a.arrays["wear_quantiles"], b.arrays["wear_quantiles"])  # same present wear, whatever the speed
    assert not np.array_equal(a.arrays["survival"], b.arrays["survival"])
    told = forecasts(world, m, "anchored")[0]
    assert np.ptp(told.arrays["wear_quantiles"]) < np.ptp(forecasts(world, m)[0].arrays["wear_quantiles"])


@pytest.mark.parametrize("kind", ["model", "broken", "repeat"])
def test_further_tools_are_added_to_training_only(world, kind):
    m = fitted(world, augment=dict(kind=kind, tools=3, steps=1))
    plain = fitted(world)
    assert m.parts.digest != plain.parts.digest and "augment" in m.report
    assert len(m.data.events) == len(plain.data.events) == 5  # the training data themselves are untouched
    prox = [Proxies(np.random.default_rng(t).normal(size=(len(e.ids), 4)), np.ones((len(e.ids), 4)), np.zeros((len(e.ids), 0), np.float32)) for t, e in enumerate(m.data.events)]
    parts = dict(process=m.parts.process, observation=m.parts.observation, graph=None)
    m.data.baseline = m.parts.baseline
    wide, px = tr.augmented(m.data, prox, dict(parts, graph=None) if m.parts.observation.rank == 0 else dict(parts, graph=m.parts.graph), kind, 3, 0)
    assert len(wide.events) == len(wide.targets) == len(wide.remaining()) == len(px) == 8
    if kind == "repeat":
        assert any(np.array_equal(wide.targets[5].wear, t.wear, equal_nan=True) for t in m.data.targets)
    else:
        assert not any(np.array_equal(wide.targets[5].wear, t.wear, equal_nan=True) for t in m.data.targets)


def test_settings_are_checked_and_the_device_is_no_part_of_a_result():
    with pytest.raises(ContractError, match="unknown setting"):
        tr.configure(dict(law=dict(rnak=4)))
    with pytest.raises(ContractError, match="wrong type"):
        tr.configure(dict(law=dict(rank="4")))
    a, b = tr.configure(dict(reader=dict(device="cuda"))), tr.configure(dict(reader=dict(device="cpu")))
    assert tr.identity(a) == tr.identity(b) and a != b


def test_a_missing_checkpoint_is_refused_when_only_forecasts_are_asked_for(world, tmp_path):
    c, scope, store, labels, *_ = world
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        tr.fit(scope, tr.configure(SMALL), 17, tr.Stages(tmp_path, "test", strict=True), "synthetic", store, labels, c.records, c.links, log=lambda m: None)


def test_labels_of_the_forecast_tool_are_never_read_while_fitting(world):
    c, scope, store, labels, *_ = world
    fitted(world)
    allowed = {scope.digest} | {s.digest for s in scope.nested(2)}
    assert {r[0] for r in labels.reads} - allowed == {d for d in {r[0] for r in labels.reads} if d not in allowed}
    for s in (scope, *scope.nested(2)):
        assert scope.predict[0] not in s.fit


def profiled(monkeypatch, loss, own=1.0):
    """The profile with made-up held-out losses. loss: {lambda: [per tool]}."""
    class D:
        assets, events, wear = tuple(range(8)), (), ()
    seen = []

    def steps_on(data, tl, new, sigma, s, seed, steps, lr, held, patience=3):
        lam = new()
        seen.append((lam, tuple(held)))
        return None, [], np.stack([np.asarray(loss[lam]) + 5, np.asarray(loss[lam])])
    monkeypatch.setattr(tr, "steps_on", steps_on)
    monkeypatch.setattr(tr, "grade_timeline", lambda data: None)
    monkeypatch.setattr(tr, "fresh_process", lambda start, s, seed: s["relaxation"])
    s = dict(tr.SCHEMA["process"], profile=tuple(loss), profile_steps=10, relaxation=own)
    return tr.profile_relaxation(D, dict(sigma=4.0), s), seen


def test_the_relaxation_moves_only_for_a_gain_beyond_the_spread_over_the_tools(monkeypatch):
    noise = np.array([1, -1, 1, -1, 1, -1, 1, -1.0])
    flat = {0.25: 200 - 0.1 + noise, 1.0: np.full(8, 200.0), 4.0: 200 + 0.2 - noise}
    out, seen = profiled(monkeypatch, flat)
    assert out["relaxation"] == 1.0 and out["best"] == 0.25 and out["equivalent"] == [0.25, 1.0, 4.0]
    assert sorted(t for lam, held in seen if lam == 4.0 for t in held) == list(range(8))  # every tool is judged once per value, by a fit without it
    clear = flat | {4.0: 200 - 2 + 0.1 * noise}
    out, _ = profiled(monkeypatch, clear)
    assert out["relaxation"] == out["best"] == 4.0 and out["equivalent"] == [4.0]


def test_the_profile_runs_on_the_process_itself(data):
    d, start, _ = data
    s = dict(tr.SCHEMA["process"], profile=(0.25, 4.0), profile_steps=10, particles=8, nodes=3)
    out = tr.profile_relaxation(d, start, s)
    assert set(out["table"]) == {0.25, 1.0, 4.0} and all(np.isfinite(v["by_tool"]).all() and len(v["by_tool"]) == len(d.events) for v in out["table"].values())
    assert len({v["held_out"] for v in out["table"].values()}) == 3  # the value does enter the likelihood


def test_the_joint_steps_end_where_two_tools_left_out_were_best(monkeypatch):
    calls = []

    def steps(data, prox, models, baseline, sigma, s, seed, n, train, held=()):
        calls.append((models, n, tuple(train), tuple(held)))
        return dict(process=models[0], observation=models[1], graph=models[2], history=[], reference={}, watch=[1.0, 0.8, 0.7, 0.9]), 4
    monkeypatch.setattr(tr, "forecast_steps", steps)

    class D:
        assets = tuple(range(8))
    s = dict(tr.SCHEMA["forecast"])
    out = tr.fit_forecast(D, None, "p", "law", "graph", None, 8.0, s, 17, ([2, 5], "law without", "graph without"))
    (a, n, train, held), (b, m, every, none) = calls
    assert a == ("p", "law without", "graph without") and held == (2, 5) and not set(train) & {2, 5} and n == s["steps"] == 120
    assert b == ("p", "law", "graph") and every == tuple(range(8)) and none == () and m == out["steps"] == 8
    calls.clear()
    tr.fit_forecast(D, None, "p", "law", "graph", None, 8.0, dict(s, stop=False, steps=7), 17)
    assert [(c[1], c[3]) for c in calls] == [(7, ())]


def test_watched_steps_change_nothing_and_leave_the_models_they_start_from_alone(world):
    """The tools left out are looked at only: with and without the watch the same steps give the same numbers."""
    m = fitted(world)
    d, p = m.data, m.parts
    rd = d.fitted_reader
    prox = [Proxies(rd["z"][e.asset], rd["sd"][e.asset], rd["vector"][e.asset]) for e in d.events]
    s = dict(tr.SCHEMA["forecast"], steps=4, paths=8, particles=8, nodes=3)
    before = {k: v.clone() for k, v in p.process.state_dict().items()}
    train, held = list(range(len(d.events) - 1)), [len(d.events) - 1]
    run = lambda h: tr.forecast_steps(d, prox, (p.process, p.observation, p.graph), p.baseline, p.grade_sigma, s, 3, 4, train, h)[0]
    a, b = run(held), run(())
    assert len(a["watch"]) >= 2 and b["watch"] == [] and a["history"] == b["history"]
    assert all(torch.allclose(x, y, rtol=0, atol=1e-8) for x, y in zip(a["process"].state_dict().values(), b["process"].state_dict().values()))  # two equal runs differ by 1e-12
    assert all(torch.equal(before[k], v) for k, v in p.process.state_dict().items())
    assert any(not torch.equal(before[k], v) for k, v in a["process"].state_dict().items())


def test_an_assumed_reading_error_is_kept(monkeypatch):
    monkeypatch.undo()
    import inspect
    text = inspect.getsource(tr.exact_static)
    assert "NOISES = NOISES if not error else (float(error),)" in text
    c = tr.configure(dict(process=dict(error=4.0)))
    assert tr.identity(c)["process"]["error"] == 4.0 and "error" not in tr.identity(tr.configure())["process"]
