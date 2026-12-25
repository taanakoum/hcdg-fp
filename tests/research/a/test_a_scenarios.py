"""What was delivered, and the two mistakes that serve as controls. SYNTHETIC tools."""

import numpy as np
import pytest
import torch

from p14_common import api
from p14_common.contracts import ContractError
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research import fixture, scenarios
from wp12_research import train as tr

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    c, scope, store, labels, _ = fixture.setting("positive", 1)
    keep = tr.exact_static
    tr.exact_static = lambda *a, **k: dict(kappa=0.05, sigma=4.0, mu=4.2, sigma_u=0.4, w0_mean=12.0, w0_sd=4.0, log_evidence=0.0)
    try:
        small = tr.configure(dict(reader=dict(kind="ridge"), process=dict(kind="ou", steps=0), law=dict(steps=10, paths=4), forecast=dict(steps=0, bridge=False), filter=dict(particles=64, nodes=9)))
        m = tr.fit(scope, small, 17, tr.Stages(tmp_path_factory.mktemp("s"), "t"), "synthetic", store, labels, c.records, c.links, log=lambda _: None)
    finally:
        tr.exact_static = keep
    return m, c, scope, store, labels


def run(model, name, passes=(5, 11, 13), change=None, asset=None, memo=None):
    m, c, scope, store, labels = model
    a = scope.predict[0]
    mine, asked = [r for r in c.records if r.acquisition.asset == a], queries(c.records, a)
    f = scenarios.forecaster(m.parts, store, name, labels, asked, m.parts, draws=128, memo=memo)
    with torch.no_grad():
        return [api.predict(visible_prefix(mine, c.links, asked[i], change or scenarios.intervention(name, mine), REGISTRY), f, name, None) for i in passes]


def curves(P):
    assert not any(p.failed for p in P)
    return np.stack([p.arrays["survival"] for p in P])


def test_a_sentence_beside_its_recording_changes_nothing(model):
    m, c, scope, *_ = model
    mine = [r for r in c.records if r.acquisition.asset == scope.predict[0]]
    active = {r.event_id for q in queries(mine) for r in visible_prefix(mine, c.links, q, None, REGISTRY).active}
    spare = frozenset(r.event_id for r in mine if r.acquisition.modality.startswith("text") and r.event_id not in active)
    assert spare
    from p14_common.replay import Intervention
    assert np.array_equal(curves(run(model, "natural")), curves(run(model, "natural", change=Intervention("fewer", lost=spare))))


def test_counting_a_recording_twice_is_overconfident(model):
    wide = lambda P: np.mean([np.ptp(p.arrays["wear_quantiles"]) for p in P])
    assert wide(run(model, "copies-twice")) < 0.97 * wide(run(model, "natural"))


def test_late_photos_belong_where_they_were_made(model):
    at, wrong = run(model, "late-3"), run(model, "late-3-arrival")
    assert not np.array_equal(curves(at), curves(wrong))
    first = run(model, "late-3", passes=(1,))[0]  # nothing has arrived yet: both treatments agree
    assert np.array_equal(first.arrays["survival"], run(model, "late-3-arrival", passes=(1,))[0].arrays["survival"])


def test_every_combination_of_feeds_forecasts_and_the_empty_one_is_the_clock(model):
    m, *_ = model
    out = {n: run(model, n, passes=(11,))[0] for n in scenarios.FACTORIAL}
    assert not any(p.failed for p in out.values()) and len(out) == 8
    assert not out["feeds-000"].lineage.used
    assert len({p.arrays["survival"].tobytes() for p in out.values()}) >= 6
    assert out["feeds-000"].point["wear_sd"] > out["feeds-111"].point["wear_sd"]


def test_a_measured_wear_belongs_to_its_own_query(model):
    m, c, scope, store, labels = model
    asked = queries(c.records, scope.predict[0])
    told = scenarios.measured(scope, labels, asked[:4])
    assert set(told) <= {q.query_id for q in asked[:4]}
    with pytest.raises(ContractError, match="unknown scenario"):
        scenarios.scenario("natrual")


def test_scenarios_that_share_filter_results_forecast_the_same(model):
    """One memo for all scenarios of a row, as in the row runner: nothing may leak from one set of circumstances to another."""
    memo, names = {}, ("natural", "anchored", "matched", "late-3", "late-3-arrival", "copies-twice", "feeds-110", "natural")
    seen = []
    for name in names:
        one, own = run(model, name, memo=memo), run(model, name)
        seen.append(len(memo))
        assert np.array_equal(curves(one), curves(own)), name
        for a, b in zip(one, own):  # the history network works in single precision: a run that starts elsewhere differs in the ninth digit
            assert np.allclose(a.arrays["change"], b.arrays["change"], atol=0.011) and all(a.point[k] == pytest.approx(b.point[k], rel=1e-6, abs=1e-6) for k in a.point if a.point[k] is not None), name
    assert seen[0] == seen[1] == seen[2] == 3 and seen[-1] == seen[-2] and seen[4] > seen[3] and seen[5] > seen[4]
