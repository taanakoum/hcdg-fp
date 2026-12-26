"""Doubtful clocks, masks that say something, and the product of independent posteriors (1.1, B2, E6), on SYNTHETIC tools."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from p14_common.contracts import ContractError
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research import availability as av
from wp12_research import scenarios
from wp12_research.observations import SOURCES, compile_events

from test_a_scenarios import curves, model, run  # noqa: F401  (a fixture)
from test_a_train import quick_grid  # noqa: F401

torch.set_num_threads(2)


def tools(rng, n, delta, passes=50):
    s, came, wear = [], [], []
    for _ in range(n):
        x = np.cumsum(rng.uniform(0.08, 0.11, passes))
        w = 10 + rng.uniform(15, 40) * x
        ok = [True]
        for k in range(1, passes):
            ok.append(rng.random() < 1 / (1 + math.exp(-(0.5 + 0.8 * ok[-1] + delta * (w[k] - av.REFERENCE) / 100))))
        s.append(x), came.append(np.array(ok)), wear.append(w)
    return s, came, wear


@pytest.mark.parametrize("delta", [0.0, -3.0])
def test_the_effect_of_wear_on_a_delivery_is_recovered_on_many_tools(delta):
    r = av.fit_release(*tools(np.random.default_rng(1), 300, delta), ridge=0.01)
    assert abs(r.full[3] - delta) < 0.45 and len(r.plain) == 3 and r.passes == 15000


def test_with_nine_tools_no_effect_is_rarely_taken_for_one():
    rng = np.random.default_rng(2)
    found = [av.fit_release(*tools(rng, 9, 0.0)).full[3] for _ in range(60)]
    assert abs(np.mean(found)) < 0.35 and np.mean(np.abs(found) > 2) < 0.1


def test_a_machine_that_always_delivers_teaches_nothing():
    s, came, wear = tools(np.random.default_rng(3), 4, 0.0)
    r = av.fit_release(s, [np.ones_like(c) for c in came], wear)
    assert r.full[1:] == (0.0, 0.0, 0.0) and r.missing == 0


def test_the_mask_is_evidence_only_where_a_delivery_was_due():
    W = torch.tensor([[20.0, 100.0]], dtype=torch.float64)
    due, none = torch.tensor([[0.3]], dtype=torch.float64), torch.tensor([[torch.nan]], dtype=torch.float64)
    yes, no = torch.tensor([[True]]), torch.tensor([[False]])
    assert not av.log_mask(none, yes, W, 2.0).any()
    p = av.log_mask(due, yes, W, -2.0).exp() + av.log_mask(due, no, W, -2.0).exp()
    assert torch.allclose(p, torch.ones_like(p)) and av.log_mask(due, no, W, -2.0)[0, 1] > av.log_mask(due, no, W, -2.0)[0, 0]  # a worn tool loses more


def test_no_severity_is_the_ordinary_forecast_and_severity_moves_it(model):  # noqa: F811
    m, *_ = model
    parts = dataclasses.replace(m.parts, release=av.Release((0.5, 0.0, 0.0), (0.5, 0.0, 0.0, -1.0), 10, 2))
    changed = (dataclasses.replace(m, parts=parts), *model[1:]) if isinstance(model, tuple) else model
    a, b, c, d = (curves(run(changed, n)) for n in ("natural", "severity-+0", "severity--2", "severity-+2"))
    assert np.allclose(a, b) and not np.allclose(a, c) and not np.allclose(c, d)


def test_masks_alone_use_no_reading(model):  # noqa: F811
    m, *_ = model
    parts = dataclasses.replace(m.parts, release=av.Release((0.5, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0), 10, 2))
    a = curves(run((dataclasses.replace(m, parts=parts), *model[1:]), "masks-alone"))
    assert np.allclose(a, curves(run(model, "feeds-000")), atol=0.05)


def test_other_clocks_move_what_is_in_doubt_and_nothing_else(model):  # noqa: F811
    c = model[1]
    a = c.assets[1]
    q = queries(c.records, a)[6]
    e = compile_events(visible_prefix([r for r in c.records if r.acquisition.asset == a], c.links, q, None, REGISTRY), SOURCES["synthetic"])
    n = len(e.passes)
    copied = np.arange(n) == 2
    same = scenarios.reclocked(e, np.zeros(n, bool), np.zeros(n), 0.8, False)
    assert np.allclose(same.s, e.s)
    x = scenarios.reclocked(e, copied, np.zeros(n), 0.8, False)
    old, new = np.diff(np.concatenate([[0], e.s[e.passes]])), np.diff(np.concatenate([[0], x.s[x.passes]]))
    assert np.allclose(new[2], 0.8 * old[2]) and np.allclose(np.delete(new, 2), np.delete(old, 2)) and (np.diff(x.s) >= 0).all()
    gap = np.zeros(n)
    gap[3] = 0.4 * old[3]
    y = scenarios.reclocked(e, copied, gap, 1.0, True)
    new = np.diff(np.concatenate([[0], y.s[y.passes]]))
    assert np.allclose(new[3], 0.6 * old[3]) and np.allclose(np.delete(new, 3), np.delete(old, 3)) and (np.diff(y.s) >= -1e-12).all()


def test_doubtful_clocks_change_the_forecast_only_through_them(model):  # noqa: F811
    a, b, c = (curves(run(model, n)) for n in ("natural", "copied-100", "copied-120"))
    assert np.allclose(a, b) and not np.allclose(a, c)


def test_the_product_of_posteriors_forecasts_and_differs_from_the_filter(model):  # noqa: F811
    P, Q = run(model, "independent-product"), run(model, "natural")
    assert not any(p.failed for p in P) and not np.allclose(curves(P), curves(Q))
    alone = run(model, "feeds-000")
    for p, q, o in zip(P, Q, alone):
        assert p.point["wear_sd"] <= 1.3 * o.point["wear_sd"]  # evidence does not widen it beyond the forecast without any


def test_names_of_circumstances_are_checked():
    s = scenarios.scenario
    assert s("severity--1").mask == (-1.0, True) and s("masks-alone").mask == (None, False) and s("copied-80").clocks == (0.8, False) and s("gaps-out").clocks == (1.0, True)
    for n in ("severity-1", "copied", "masks"):
        with pytest.raises(ContractError):
            s(n)
