"""The rivals on made-up tools (V4, II.7): they stand on the fitted main arm, choose their epochs on tools that nothing has seen, and say what they cannot answer."""

import numpy as np
import pytest
import torch
from p14_common import api
from wp12_research.v4 import rivals
from wp12_research.v4.alternatives import LENGTH, STEPS


@pytest.fixture(autouse=True)
def few(monkeypatch, small):
    monkeypatch.setitem(small.config.losses["rival"], "each", 2)
    monkeypatch.setitem(small.config.losses["rival"], "batch", 8)
    monkeypatch.setitem(small.config.losses["rival"], "tuned", dict(landmarks=2, paths=4, updates=1))
    monkeypatch.setitem(small.config.losses["rival"], "reverse", dict(train=2, forecast=2))


def points(protocols):
    return set(protocols)


@pytest.mark.parametrize("arm", ["flow_matching", "direct_survival"])
def test_a_rival_leaves_the_main_arm_as_it_is_and_admits_what_it_cannot_say(small, fitted, arm):
    main = fitted("a43").fitted
    before = {k: v.clone() for k, v in main.model.state_dict().items()}
    got = fitted(arm)
    f, report = got.fitted, got.fitted.report
    assert all(torch.equal(before[k], v) for k, v in f.model.state_dict().items()) and f.parts.digest != main.parts.digest
    stages = ["survival"] if arm == "direct_survival" else ["synthetic", "imputed", "tuned"]
    assert list(report["rival"]) == stages and all(len(report["rival"][s]["watch"]) == report["rival"][s]["epochs"] + 1 or report["rival"][s]["watch"] for s in stages)
    q = got.asked[len(got.asked) // 2]
    p = api.predict(got.prefix(q), f.forecaster(small.store, draws=64), "natural", None)
    assert not p.failed, p.failed
    support = {s.task: s.supported for s in p.support}
    if arm == "direct_survival":
        assert support["wear_path"] is False and points(report["protocols"]) == {"event", "registered", "decisions"}
    else:
        assert support["life"] is False and points(report["protocols"]) == {"path", "decisions"}


def test_the_watched_rival_stands_on_a_main_arm_that_has_not_seen_the_tools_left_out(small, fitted):
    main = fitted("a43").fitted
    f = rivals.Fit(main, "flow_matching", small.config.arm("flow_matching"), 17, "cpu")
    assert f.watched.model is main.watched.model and f.watched.model is not main.model
    assert set(f.watched.held).isdisjoint(f.watched.train) and set(f.watched.train) | set(f.watched.held) == set(range(5)) and sorted(f.final.train) == list(range(5))


def test_imputed_paths_run_through_the_readings_and_never_fall(small, fitted):
    main = fitted("a43").fitted
    L = rivals.Lessons(main, 17, "cpu", 4)
    r, c, t = L.imputed(main)
    assert r.shape[1] == STEPS and bool((r > 0).all()) and len(r) == len(c) == len(t) == 4 * sum(len(e.passes) for e in main.tools.events)
    e, T = main.tools.events[0], main.tools
    first = r[(t == 0).numpy()][:4]
    k = int(np.searchsorted(e.s[e.passes], e.s[e.passes[0]] + STEPS * LENGTH, "right")) - 1
    line = np.concatenate([[0.0], np.cumsum(first.mean(0).cpu().numpy()) * LENGTH])  # mean path
    gain = float(np.interp(e.s[e.passes[k]] - e.s[e.passes[0]], np.arange(STEPS + 1) * LENGTH, line))  # at the last reading in the window; behind it the imputer goes on alone
    assert abs(gain - (T.wear[0][k] - T.wear[0][0])) < 12.0  # um: the readings err by about 3 um each
