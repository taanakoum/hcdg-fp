"""What a place on the tool adds to a reading (C1), which readings share errors (B5), and the plain and from-scratch readers (1.3), on SYNTHETIC
tools."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from p14_common.contracts import ContractError
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research import evaluate, fixture, progression_targets as pt, readers
from wp12_research import train as tr
from wp12_research.graph import peers
from wp12_research.observations import SOURCES, compile_events
from wp12_research.process import Noise

from test_a_graph import events, inputs, net  # noqa: F401  (a fixture)
from test_a_train import SMALL, fitted, forecasts, quick_grid, world  # noqa: F401  (fixtures)

torch.set_num_threads(2)
TRUE = np.array([6.0, 2.0, -3.0, -5.0])


def made(rng, tools=9, passes=40, spread=3.0, noise=1.5, slope=0.0):
    s, y, b, own = [], [], [], []
    for _ in range(tools):
        x = np.cumsum(rng.uniform(0.08, 0.11, passes))
        d = rng.normal(0, spread, 4)
        o = TRUE + d - d.mean()
        k = np.arange(passes) % 4
        s.append(x), b.append([f"B{i + 1}" for i in k]), own.append(o)
        y.append(10 + 25 * x + (1 + slope * (x - pt.MIDDLE)) * o[k] + rng.normal(0, noise, passes))
    return s, y, b, np.array(own)


def test_offsets_are_recovered_sum_to_zero_and_say_how_much_tools_differ():
    rng, e, found = np.random.default_rng(0), [], []
    for _ in range(30):
        s, y, b, own = made(rng)
        o = pt.fit_offsets(s, y, b)
        assert abs(o.mean.sum(0)).max() < 1e-9 and abs(o.own.sum(1)).max() < 1e-9 and not o.mean[:, 1].any()
        e.append(((o.own[:, :, 0] - own) ** 2).mean()), found.append(o.spread[0])
    assert math.sqrt(np.mean(e)) < 0.75  # a quarter of the reading error of one pass counts for one place: 1.5 / sqrt(10) = 0.47
    assert abs(np.mean(found) - 3.0 * math.sqrt(3 / 4)) < 0.4


def test_no_offset_is_found_where_there_is_none_and_growth_is_found_where_it_is():
    rng = np.random.default_rng(1)
    flat = [pt.fit_offsets(s, np.array(y) - TRUE[[int(k[1]) - 1 for k in np.array(b)[0]]] * 1.0, b) for s, y, b, _ in (made(rng, spread=0.0) for _ in range(20))]
    assert np.sqrt(np.mean([o.mean[:, 0] ** 2 for o in flat])) < 0.3
    s, y, b, own = made(rng, passes=60, slope=0.4, spread=0.5)
    o = pt.fit_offsets(s, y, b, growth=True)
    assert np.abs(o.mean[:, 1] - 0.4 * TRUE).max() < 0.8 and abs(o.of("B1", 3.0) - o.of("B1", 1.0) - 2 * o.mean[0, 1]) < 1e-9
    assert o.of(None, 1.0) == o.of("B9", 1.0) == 0.0


def test_one_place_or_too_few_tools_gives_no_offset():
    s, y, b, _ = made(np.random.default_rng(2))
    assert not pt.fit_offsets(s, y, [["B1"] * len(k) for k in b]).mean.any()
    assert not pt.fit_offsets(s[:2], y[:2], b[:2]).mean.any()


def test_the_place_that_is_due_follows_from_the_passes_so_far():
    names, s = [f"B{k % 4 + 1}" for k in range(11)], 0.1 * np.arange(1, 12)
    assert pt.places_ahead(names, 1000 * s) == ["B1", "B3", "B3"]  # the last pass was B3; two, four and eight passes later
    assert pt.places_ahead(names[:3], 1000 * s[:3]) == [None] * 3  # no round has been seen yet
    assert pt.places_ahead([None] * 6, 1000 * s[:6]) == [None] * 3


def test_a_model_with_offsets_forecasts_readings_at_the_place_that_is_due(world):
    """The wear of the tool is left alone; what is added is known from training tools and the pass order. Nothing later is used."""
    c, scope, store, labels, out, stages = world
    plain, m = fitted(world), fitted(world, process=dict(block_offsets=True))
    o = m.parts.offsets
    assert plain.parts.offsets is None and o.names == ("B1", "B2", "B3", "B4") and m.parts.config_digest != plain.parts.config_digest
    strong = pt.Offsets(o.names, np.column_stack([TRUE * 10, np.zeros(4)]), np.zeros(2), np.zeros((5, 4, 2)))
    a = dataclasses.replace(m.parts, offsets=strong)
    none = dataclasses.replace(m.parts, offsets=dataclasses.replace(strong, mean=np.zeros((4, 2))))
    asset = scope.predict[0]
    q = queries(c.records, asset)[7]
    prefix = visible_prefix(c.records, c.links, q, None, REGISTRY)
    f = evaluate.Forecaster(a, store, draws=64)
    shown = f.placed(prefix, 5, Noise(1))
    clock = [r.acquisition.block for r in prefix.clocks]
    now = int(clock[-1][1]) - 1
    assert torch.allclose(shown[:, 0], torch.full((5,), 10 * TRUE[now], dtype=torch.float64))
    e = compile_events(prefix, SOURCES["synthetic"])
    z = np.ones((len(e.ids), 4))
    dz = evaluate.without_offsets(z, e, strong, SOURCES["synthetic"]) - z
    photo = e.src == SOURCES["synthetic"].index("tool_photo")
    assert not dz[~photo].any() and not dz[:, 1:].any()
    assert np.allclose(dz[photo, 0], [-10 * TRUE[int(e.places[k][1]) - 1] for k in e.place[photo]])
    x, y = (forecasts(world, dataclasses.replace(m, parts=p), n=3) for p in (a, none))
    assert not any(p.failed for p in x + y)


def test_every_structure_of_the_lasting_errors_can_be_fitted(world):
    how = {k: fitted(world, law=dict(bias=k)).parts for k in ("family", "source", "all", "none")}
    n = {k: p.observation.families for k, p in how.items()}
    S = len(SOURCES["synthetic"].names)
    assert n["source"] == S and n["all"] == 1 and n["family"] == n["none"] <= S
    assert not how["none"].observation.biased and how["all"].observation.biased
    x = how["none"].observation
    assert not x.loading(torch.tensor([0, 1])).any() and how["family"].observation.loading(torch.tensor([0])).any()
    assert len({p.config_digest for p in how.values()}) == 4
    with pytest.raises(ContractError, match="structure"):
        fitted(world, law=dict(bias="half"))


def test_readings_without_weight_leave_the_clock_and_half_weight_is_the_root_of_the_density(world):
    """Between the two the mean need not move in a straight line: at half weight a reading also says less about the lasting error of its source."""
    from wp12_research.smc import Filter
    plain = dict(tries=1, particles=128, nodes=9)
    full, half, none = (fitted(world, filter=dict(plain, evidence=e)) for e in (1.0, 0.5, 0.0))
    wear = lambda P: np.array([p.point["wear"] for p in P])
    clock = wear(forecasts(world, full, "feeds-000"))
    assert np.allclose(wear(forecasts(world, none)), clock) and not np.allclose(wear(forecasts(world, full)), clock)
    c, scope, store, labels, *_ = world
    prefix = visible_prefix(c.records, c.links, queries(c.records, scope.predict[0])[4], None, REGISTRY)
    z = {}
    for m in (full, half, none):
        f = m.forecaster(store, draws=16)
        tl = f.timeline(prefix)[2]
        g = int(np.flatnonzero(tl.valid[0].reshape(tl.positions, -1).any(1).numpy())[0])
        with torch.no_grad():
            z[m.parts.settings.evidence] = float(Filter(m.parts.process, m.parts.observation, settings=m.parts.settings, baseline=m.parts.baseline).run(tl, Noise(3), stop=g).log_z)
    assert z[0.0] == pytest.approx(0, abs=1e-9) and z[1.0] != 0 and z[0.5] <= z[1.0] / 2 + 1e-9  # Jensen, on the same particles


def test_agreement_looks_only_at_other_sources_that_were_there(events):  # noqa: F811
    E = max(len(e.ids) for e in events)
    w = peers(events, E)
    for t, e in enumerate(events):
        for i, j in zip(*np.nonzero(w[t])):
            assert e.release[j] <= e.release[i] and e.at[j] <= e.at[i] and e.src[j] != e.src[i]
    assert np.allclose(w.sum(-1)[w.sum(-1) > 0], 1)
    x, m = inputs(events)
    plain, g = net(), net(agreement=True)
    g.load_state_dict(plain.state_dict(), strict=False)
    for a, b in zip(plain(events, x, m), g(events, x, m)):
        assert torch.equal(a, b)  # before any fit it is the graph without it
    with torch.no_grad():
        g.agree.weight.fill_(-1.0)
    lo, _ = g(events, x, m)
    assert not torch.allclose(lo, plain(events, x, m)[0])
    late = int(np.argmax(events[0].release))
    y = x.clone()
    y[0, late, 0] += 9
    before = torch.tensor(events[0].release < events[0].release[late])
    n = len(before)
    assert torch.equal(g(events, y, m)[0][0, :n][before], lo[0, :n][before])


def test_a_sentence_can_be_reduced_to_its_numbers_and_a_photo_to_its_measurements():
    c, scope, _, labels, _ = fixture.setting("positive", 1)
    store = fixture.FixtureStore(c, raw=True)
    text = next(i for i, v in store.items.items() if v.get("numbers") is not None)
    photo = next(i for i, v in store.items.items() if "raw" in v and v["raw"].dtype == np.uint8)
    assert not readers.look(store[text], words=False)["valid"].any() and np.array_equal(readers.look(store[text], words=False)["numbers"], store[text]["numbers"])
    plain = readers.look(store[photo], how="described")
    assert plain["tokens"].shape == (1, 1) and readers.look(store[photo], how="raw")["tokens"].dtype == np.uint8 and readers.look(store[photo]) is store[photo]


@pytest.mark.parametrize("how", [dict(kind="ridge", features="described"), dict(kind="ridge", words=False), dict(kind="neural", encoder="compact", words=False, pretrain_epochs=1, epochs=2),
                                 dict(kind="neural", pairs=False, pretrain_epochs=1, epochs=2)])
def test_the_other_readers_fit_and_forecast(world, how, tmp_path):
    c, scope, store, labels, out, _ = world
    other = (c, scope, fixture.FixtureStore(c, raw=True), labels, out, tr.Stages(tmp_path, "test"))
    P = forecasts(other, fitted(other, reader=how), n=2)
    assert not any(p.failed for p in P), [p.failed for p in P]


def test_part_of_the_weight_can_lie_on_the_worse_tools(world):
    a, b = fitted(world), fitted(world, forecast=dict(worst=0.5))
    assert a.parts.digest != b.parts.digest and a.parts.config_digest != b.parts.config_digest
