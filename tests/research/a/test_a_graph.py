import numpy as np
import pytest
import torch

from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY, cohort
from wp12_research.graph import RELATIONS, EvidenceGraph, admissible
from wp12_research.observations import META, SOURCES, Scaler, compile_events

SOURCE = SOURCES["synthetic"]


@pytest.fixture(scope="module")
def events():
    c = cohort("positive")
    return [compile_events(visible_prefix(c.records, c.links, queries(c.records, a)[-1], None, REGISTRY), SOURCE) for a in c.assets[1:3]]


def inputs(events, F=20):
    rng = np.random.default_rng(0)
    E = max(len(e.ids) for e in events)
    x, m = np.zeros((len(events), E, F), np.float32), np.zeros((len(events), E, 16), np.float32)
    for t, e in enumerate(events):
        x[t, :len(e.ids)], m[t, :len(e.ids)] = rng.normal(size=(len(e.ids), F)), Scaler()(e.meta)
    return torch.tensor(x), torch.tensor(m)


def net(**kw):
    torch.manual_seed(0)
    return EvidenceGraph(len(SOURCE.names), 20, **kw).eval()


def test_a_neighbour_was_there_before(events):
    E = max(len(e.ids) for e in events)
    ok, rel, _ = admissible(events, E)
    e, n = events[0], len(events[0].ids)
    for i in range(n):
        for j in range(n):
            assert ok[0, i, j] == (e.release[j] < e.release[i] and e.at[j] <= e.at[i])
    assert not ok[0].diagonal().any() and ok[0].any() and not ok[0, n:].any()
    assert {RELATIONS[k] for k in np.unique(rel[0][ok[0]])} >= {"within_source", "query", "overlap"}


def test_the_question_never_sees_its_own_answer_or_the_future(events):
    g, (x, m) = net(), inputs(events)
    lo, hi = g(events, x, m)
    for i in (3, 7, len(events[0].ids) - 1):
        y = x.clone()
        y[0, i] += 50
        lo2, hi2 = g(events, y, m)
        before = torch.tensor([bool(events[0].release[k] <= events[0].release[i]) for k in range(len(events[0].ids))])
        n = len(before)
        assert torch.equal(lo[0, :n][before], lo2[0, :n][before])  # its own group and everything before is untouched
        assert not torch.allclose(hi[0, i], hi2[0, i])
        assert torch.equal(lo[1], lo2[1]) and torch.equal(hi[1], hi2[1])  # nor does it leak to another tool


def test_the_context_of_a_prefix_equals_that_inside_the_whole_record(events):
    c = cohort("positive")
    a = c.assets[1]
    g, whole = net(), events[0]
    x, m = inputs([whole])
    lo, hi = g([whole], x, m)
    part = compile_events(visible_prefix(c.records, c.links, queries(c.records, a)[7], None, REGISTRY), SOURCE)
    at = [whole.ids.index(i) for i in part.ids if i in whole.ids]
    keep = [k for k, i in enumerate(part.ids) if i in whole.ids]
    same = [k for k, (p, w) in enumerate(zip(keep, at)) if part.release[p] < part.release.max() - 3]
    lo2, hi2 = g([part], x[:, [whole.ids.index(i) if i in whole.ids else 0 for i in part.ids]], m[:, [whole.ids.index(i) if i in whole.ids else 0 for i in part.ids]])
    assert len(same) > 4
    first = [k for k in same if part.ids[keep[k]] == whole.ids[k]]  # up to the first place where a stand-in sentence was replaced by its photo
    for k in first[:6]:
        assert torch.allclose(lo2[0, keep[k]], lo[0, at[k]], atol=1e-5) and torch.allclose(hi2[0, keep[k]], hi[0, at[k]], atol=1e-5)


def test_memory_windows_and_the_shuffled_control_change_only_which_neighbours_count(events):
    x, m = inputs(events)
    full, eight, two = (net(window=w)(events, x, m)[0] for w in (None, 8, 2))
    assert not torch.allclose(full, two)
    g, s = net(window=8), net(window=8, shuffled=True)
    with torch.no_grad():
        a, b = (n.prepare(events, m, torch.zeros(2, 0), "cpu") for n in (g, s))
    assert torch.equal(a["inside"].sum(-1), b["inside"].sum(-1)) and not torch.equal(a["inside"], b["inside"])
    E = a["E"]
    assert not bool((b["inside"] & ~torch.tensor(admissible(events, E)[0])).any())  # never the future, not even in the control


def test_a_first_reading_has_a_context_too_and_everything_learns(events):
    g, (x, m) = net().train(), inputs(events)
    lo, hi = g(events, x, m)
    assert torch.isfinite(lo).all() and lo.shape[-1] == 128
    (lo.pow(2).mean() + hi.pow(2).mean()).backward()
    none = [n for n, p in g.named_parameters() if p.grad is None or not bool(p.grad.abs().sum() > 0)]
    assert not [n for n in none if not n.endswith("null_key")], none
    assert len(META) == 16


def test_metadata_scaling_uses_training_values_only_and_survives_constant_columns():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(5, 2, (50, 4)), np.ones((50, 4)), np.full((50, 1), np.nan), np.zeros((50, 3)), np.ones((50, 4))])
    s = Scaler().fit(x)
    out = s(np.vstack([x, x[:1] + 1000]))
    assert np.isfinite(out).all() and np.abs(out).max() <= 10 and (out[:50, 8] == 0).all()
    assert abs(np.median(out[:50, 0])) < 1e-9
