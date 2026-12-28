"""The rivals on made-up tools (V4, II.7): they stand on the fitted main arm, choose their epochs on tools that nothing has seen, and say what they cannot answer."""

import numpy as np
import pytest
import torch
from p14_common import api
from wp12_research import claims
from wp12_research.process import NumericsError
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


@pytest.mark.parametrize("round_", ["watched", "final"])
def test_a_rival_stage_goes_on_where_it_was_stopped(small, fitted, tmp_path, monkeypatch, round_):
    """Stopped in either round and taken up again by a new process, it gives the networks of an uninterrupted run to the last bit."""
    main = fitted("a43").fitted
    monkeypatch.setitem(small.config.losses["rival"]["epochs"], "tuned", 3)
    new = lambda: rivals.Fit(main, "flow_matching", small.config.arm("flow_matching"), 17, "cpu", lambda m: None)

    class Stop(claims.Part):
        """Ends the job at the second epoch of the round; until then nothing is on the disk but what every epoch leaves."""
        def keep(self, content):
            state = content()
            torch.save(state, self.path)
            if state["round"] == round_ and state["epoch"] == 2:
                raise claims.Later("time is up")
    f = new()
    start, stage = f.start(), f.stages()[-1]
    monkeypatch.setattr(f, "loop", lambda stage, net, L, chosen=None, *a: type(f).loop(f, stage, net, L, None if chosen is None else 3, *a))  # the last round is long enough to be stopped
    whole, a = f.twice(stage, start)
    f = new()
    monkeypatch.setattr(f, "loop", lambda stage, net, L, chosen=None, *a: type(f).loop(f, stage, net, L, None if chosen is None else 3, *a))
    with pytest.raises(claims.Later):
        f.twice(f.stages()[-1], f.start(), Stop(tmp_path / "part"))
    f = new()
    monkeypatch.setattr(f, "loop", lambda stage, net, L, chosen=None, *a: type(f).loop(f, stage, net, L, None if chosen is None else 3, *a))
    went = []
    f.log = went.append
    parted, b = f.twice(f.stages()[-1], f.start(), claims.Part(tmp_path / "part"))
    assert any("goes on after epoch 2 of the round " + round_ in m for m in went) and a == b
    for k in ("watched", "final"):
        assert all(torch.equal(v, parted[k].state_dict()[n]) for n, v in whole[k].state_dict().items())


def test_an_update_without_a_finite_gradient_is_left_out_and_counted(small, fitted):
    f = rivals.Fit(fitted("a43").fitted, "flow_matching", small.config.arm("flow_matching"), 17, "cpu", lambda m: None)
    net = f.start()["final"]
    opt, before = f.optimizer(net), {n: v.clone() for n, v in net.state_dict().items()}
    bad = rivals.Stage("tuned", 1, 1, lambda net, L, rng, noise: sum((p * float("inf")).sum() for p in net.parameters()), None)
    for _ in range(10):
        assert f.update(bad, net, opt, f.final, 0) is None
    assert f.skipped == 10 and all(torch.equal(before[n], v) for n, v in net.state_dict().items())
    with pytest.raises(NumericsError):
        f.update(bad, net, opt, f.final, 0)
