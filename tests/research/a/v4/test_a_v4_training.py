"""What the trainer shows to the model and what a stage does with it."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from p14_common.contracts import ContractError
from wp12_research.process import Noise, NumericsError
from wp12_research.smc import systematic
from wp12_research.v4 import config, pipeline, training
from wp12_research.v4.tools import select


def late(e, p, rng, share):
    """Every reading of the second to fourth position reaches the forecaster five passes later."""
    block = (e.at >= 2) & (e.at < 5)
    due = np.minimum(np.searchsorted(e.passes, e.at) + 5, len(e.passes) - 1)
    return select(replace(e, release=np.where(block, np.maximum(e.release, e.end_release[e.passes[due]]), e.release)), p, np.arange(len(e.ids)))


def test_a_training_forecast_never_uses_a_reading_that_has_not_arrived(small, monkeypatch):
    t, shown = small.trainer(), []
    monkeypatch.setattr(training, "disturbed", late)
    t.s = dict(t.s, landmarks=50)
    first = t.futures
    monkeypatch.setattr(t, "futures", lambda T, marks, *a, **k: shown.append((marks, t.views)) or first(T, marks, *a, **k))
    t.terms(training.Plan(False, True, ("energy",)), t.tools, [0, 1], np.random.default_rng(0), Noise(1), 1.0, 8)
    marks, views = shown[0]
    assert len(marks) > 4
    for m in marks:
        e = views[m.a][0]
        assert not ((e.at < m.g) & (e.release > e.end_release[m.g])).any(), f"the forecast at position {m.g} knows a reading that arrives later"


def test_the_numbers_with_a_unit_can_reach_what_their_priors_expect(small):
    """Adam moves a number by at most the sum of its rates. The first slope of a predicted change is 1, its prior mean 0.5: a rate that cannot cover this
    in all stages together would leave the calibration as it was, and the arms `zero_calibration` and `shared_calibration` would compare nothing."""
    s = config.read("configs/research/a/v4/full.yaml").losses
    total = [s["stages"][n]["epochs"] * s["updates"] for n in ("synthetic", "observation", "joint")]
    warm = [max(1, min(s["warmup"], round(0.1 * s["stages"][n]["epochs"])) * s["updates"]) for n in ("synthetic", "observation", "joint")]
    reach = s["lr_physical"] * sum(training.rate_at(k, w, n) for w, n in zip(warm, total) for k in range(n))
    slope = small.make("a43")[0].emission.slope
    assert float(slope[:, 1:].detach().min()) == 1.0 and reach > 0.5


def test_the_last_stage_goes_on_where_the_joint_stage_ended(small, monkeypatch):
    """II.6: the step of the event term sharpens once, from 2 to 0.25 um, and the particles only grow."""
    t, seen = small.trainer(), []
    t.s = dict(t.s, particles=dict(first=32, last=128))

    def terms(plan, T, picked, rng, noise, tau, P, **about):
        seen.append((tau, P))
        raise NumericsError("asked")
    monkeypatch.setattr(t, "terms", terms)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
    for stage, epoch in (("joint", 0), ("joint", 20), ("joint", 59), ("final", 0), ("final", 19)):
        assert t.update(stage, training.PLANS[stage], opt, 0, epoch, t.s["stages"][stage]["epochs"], [0, 1], {}) is None
    assert seen == [(2.0, 32), (pytest.approx(0.25), 64), (pytest.approx(0.25), 128), (pytest.approx(0.25), 128), (pytest.approx(0.25), 128)]


def test_all_steps_of_the_lesson_at_once_say_what_each_says_alone(small):
    """Cross-entropy over the records of a filter: one call against one call per step, with the same draws."""
    t = small.trainer()
    t.train = list(range(len(t.tools.events)))
    *_, tl = t.see(t.tools, [0, 1])
    with torch.no_grad():
        out = t.filter(False, 24, record=True).run(tl, t.noise("proposal"))
    noise, q, keep = t.noise("proposal", task="lesson"), t.model.proposal, 8
    got = t.cross_entropy(out, tl, noise, keep)
    total, n, first = torch.zeros((), dtype=torch.float64), 0, replace(out, records=[])
    alone = t.cross_entropy(first, tl, noise, keep) * max(len(out.first), 1)
    for j, r in enumerate(out.records):
        u = r["use"]
        i = systematic(r["logw"][u], noise.at(record=j).uniform((int(u.sum()), 1)), keep)
        one = lambda v: torch.gather(v[u], 1, i.reshape(*i.shape, *[1] * (v.dim() - 2)).expand(*i.shape, *v.shape[2:]))
        ll = q.path.log_prob(one(r["xi"]), one(r["k"]), one(r["b"]), one(r["log_k"]), tl.h_plus.detach()[u, r["position"]], r["meta"][u])
        total, n = total - ll.mean(1).sum(), n + int(u.sum())
    assert len(out.records) > 5
    assert float(got.detach()) == pytest.approx(float((alone + total) / (len(out.first) + n)), rel=1e-5)


def test_what_is_kept_and_what_is_computed_again_never_changes_a_number(small, monkeypatch):
    """recompute 0, 1 and 2 (pipeline.recompute): the same terms and the same gradients."""
    seen = []
    for how in (0, 1, 2):
        t = small.trainer()
        t.recompute, t.train, t.stage = how, list(range(len(t.tools.events))), "joint"
        t.whole.requires_grad_(True)
        plan = training.PLANS["joint"]
        opt = torch.optim.SGD(t.groups(plan.parts, 1e-4), lr=0.0)
        terms = t.update("joint", plan, opt, 1, 0, 3, t.train, {})
        seen.append((terms, torch.cat([p.grad.flatten().double() for p in t.model.parameters() if p.grad is not None])))
    assert seen[0][0]["energy"] and all(a[0] == seen[0][0] and torch.allclose(a[1], seen[0][1], rtol=1e-5, atol=1e-9) for a in seen[1:])
    hardware = dict(checkpoint_gradients=True)
    for v in "012":
        monkeypatch.setenv("P14_RECOMPUTE", v)
        assert pipeline.recompute(hardware, "cuda") == int(v) and pipeline.recompute(hardware, "cpu") == 0
    monkeypatch.setenv("P14_RECOMPUTE", "yes")
    with pytest.raises(ContractError, match="0, 1 or 2"):
        pipeline.recompute(hardware, "cuda")
