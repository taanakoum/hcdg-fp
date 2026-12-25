import copy
import pickle

import numpy as np
import pytest
import torch

from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY, cohort
from wp12_research import histories
from wp12_research.observations import SOURCES, Scaler, compile_events

SOURCE = SOURCES["synthetic"]
NAMES = ("graph", "gru_d", "transformer", "late_fusion")


@pytest.fixture(scope="module")
def events():
    c = cohort("positive")
    return [compile_events(visible_prefix(c.records, c.links, queries(c.records, a)[-1], None, REGISTRY), SOURCE) for a in c.assets[1:3]]


def inputs(events, F=20):
    rng, E = np.random.default_rng(0), max(len(e.ids) for e in events)
    x, m = np.zeros((len(events), E, F), np.float32), np.zeros((len(events), E, 16), np.float32)
    for t, e in enumerate(events):
        x[t, :len(e.ids)], m[t, :len(e.ids)] = rng.normal(size=(len(e.ids), F)), Scaler()(e.meta)
    return torch.tensor(x), torch.tensor(m)


def net(name):
    torch.manual_seed(0)
    return histories.make(name, len(SOURCE.names), 20).eval()


@pytest.mark.parametrize("name", NAMES)
def test_no_rival_sees_the_fresh_reading_or_the_future(name, events):
    g, (x, m) = net(name), inputs(events)
    lo, hi = g(events, x, m)
    assert lo.shape == hi.shape == (*x.shape[:2], 128) and torch.isfinite(lo).all()
    e, n = events[0], len(events[0].ids)
    for i in (3, n // 2, n - 1):
        y = x.clone()
        y[0, i] += 50
        lo2, hi2 = g(events, y, m)
        before = torch.tensor([bool(e.release[k] <= e.release[i]) for k in range(n)])
        assert torch.equal(lo[0, :n][before], lo2[0, :n][before]) and torch.equal(lo[1], lo2[1])
        assert not torch.allclose(hi[0, i], hi2[0, i])  # the proposal may look at it


@pytest.mark.parametrize("name", NAMES)
def test_every_rival_uses_the_past_learns_and_has_a_fair_size(name, events):
    g, (x, m) = net(name), inputs(events)
    lo, _ = g(events, x, m)
    y = x.clone()
    y[0, 0] += 50
    n = len(events[0].ids)
    assert not torch.allclose(lo[0, n - 1], g(events, y, m)[0][0, n - 1])
    g.train()
    lo, hi = g(events, x, m)
    (lo.pow(2).mean() + hi.pow(2).mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in g.parameters() if p.grad is not None)
    size = lambda n: sum(p.numel() for p in histories.make(n, 7, 124).parameters())
    assert 0.85 < size(name) / size("graph") < 1.15


def test_a_late_reading_joins_the_running_state_when_it_arrives_and_not_before(events):
    own, enters, past, s = histories.chain(events, max(len(v.ids) for v in events))
    assert (past <= np.maximum(own, 0)).all()
    t, late = np.argwhere(past < own)[0]  # a photo that came after something newer
    e = events[t]
    assert enters[t, late] and "photo" in e.ids[late]
    seen = [k for k in range(len(e.ids)) if own[t, k] < past[t, late]]
    assert seen and all(e.at[k] <= e.at[late] and e.release[k] < e.release[late] for k in seen)
    assert (np.diff(s, axis=1) >= 0).all()


def test_late_fusion_keeps_sources_apart_until_the_end(events):
    g, (x, m) = net("late_fusion"), inputs(events)
    e = events[0]
    k = int(e.src[0])
    y = x.clone()
    y[0, :len(e.ids)][torch.tensor(e.src == k)] += 5
    hi, hi2 = g(events, x, m)[1], g(events, y, m)[1]
    other = torch.tensor(np.flatnonzero(e.src != k))
    assert torch.equal(hi[0, other], hi2[0, other])


def test_neighbours_kept_from_the_last_call_change_nothing(events):
    g, (x, m) = net("graph"), inputs(events)
    a, again = g(events, x, m)[0], g(events, x, m)[0]
    n = len(events[0].ids)
    b = g(events[:1], x[:1, :n], m[:1, :n])[0]
    assert torch.equal(a, again) and torch.allclose(a[0, :n], b[0, :n], atol=1e-5) and torch.equal(g(events, x, m)[0], a)
    for twin in (copy.deepcopy(g), pickle.loads(pickle.dumps(g))):  # and they are not stored with the model
        assert twin._kept is None and torch.equal(twin(events, x, m)[0], a)
