"""What the plan wants watched, declared and reported, and the smaller formulas of II.2, II.6 and II.7 that the audit of 31 December found built otherwise. Line
numbers of Project14_A_V4_Neural_Generative_Degradation_Dynamics.md."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from plan_kit import D, built, campaign, particles, proves
from p14_common.contracts import Asset
from p14_common.splits import FitScope
from wp12_research import progression_targets, train
from wp12_research.observations import ChangeBaseline
from wp12_research.v4 import audit, bounds, emissions, jobs, scoring, splines


@proves("II6-06", "V-045")
def test_what_counts_as_the_usual_change_of_a_tool_is_fitted_without_this_tool(small):
    """Line 965: b is a cross-fitted prediction from damage and exposure. 186: L_resid is the cross-fitted score. Moving the future of one tool therefore moves
    its own residuals by exactly that much, and what is usual for the others changes."""
    d, s = small.up.data, small.v31["reader"]
    before = train.prepared(d, s)[0]
    other = copy.copy(d)
    other.targets = [progression_targets.Targets(t.s, t.wear, t.index, t.gap, t.change + 30.0 * (k == 1), t.reason) for k, t in enumerate(d.targets)]
    after, _, _, b, _ = train.prepared(other, s)
    own, ok = before.tool == 1, np.isfinite(before.residual)
    assert np.allclose((after.residual - before.residual)[own & ok.any(1)][ok[own & ok.any(1)]], 30.0)
    assert np.abs((after.residual - before.residual)[~own & ok.any(1)][ok[~own & ok.any(1)]]).max() > 0.5
    names = [a.key for a in d.assets]
    assert not np.allclose(b.weights, d.baseline.weights) and np.allclose(b.without(names[1]).weights, d.baseline.without(names[1]).weights)
    assert np.allclose(b.without("a tool that is to be forecast").weights, b.weights)


@proves("II6-06", "V-045")
def test_the_same_holds_for_the_progression_branch_of_v4(small, monkeypatch):
    t, seen = small.trainer(), []
    from wp12_research.v4 import training
    real = training.residuals
    monkeypatch.setattr(training, "residuals", lambda view, k, b: (seen.append(b), real(view, k, b))[1])
    t.stage = "observation"
    t.terms(training.PLANS["observation"], small.tools, [0, 2], np.random.default_rng(1), training.Noise(1, stage="x"), None, 12)
    names = [a.key for a in small.up.data.assets]
    assert [id(b) for b in seen] == [id(small.up.data.baseline.apart[names[k]]) for k in (0, 2)]


@proves("II2-10")
def test_the_support_set_scales_and_shifts_the_64_drift_features():
    """Line 95: mean of independent support embeddings through 128-128-128 to 64 scales and shifts; the residual starts at zero; no support is the identity."""
    net = campaign().arm("support_adapter")
    assert net["model"]["support"]
    m = built("support_adapter", moved=0.0).dynamics.adapter
    support = torch.randn(3, 128, dtype=D)
    scale, shift = m(support)
    assert m(None) is None and scale.shape == shift.shape == (64,) and torch.equal(scale, torch.ones(64, dtype=D)) and not bool(shift.any())
    with torch.no_grad():
        m.net[-1].bias[:64], m.net[-1].bias[64:] = 4.0, -7.0
    scale, shift = m(support)
    assert torch.allclose(scale, torch.full((64,), 5.0, dtype=D)) and torch.allclose(shift, torch.full((64,), -7.0, dtype=D))  # the plan names no bound


@proves("II1-06", "X-04")
def test_tails_and_bounds_are_counted_where_they_act():
    """Line 81: splines with tail checks. 95: saturation is reported. A bound of the code that the plan does not name must not decide a forecast unseen."""
    raw = torch.zeros(4, splines.NUMBERS, dtype=D)
    with bounds.watching() as seen:
        y, slope = splines.spline(torch.tensor([-9.0, -1.0, 2.0, 5.5], dtype=D), raw)
    assert seen == {"tails of the splines": 0.5} and float(y[0]) == -9.0 and float(slope[0]) == 0.0
    m = built("a43")
    x, ctx = particles(m)
    with bounds.watching() as seen:
        m.emission.parameters_at(m.dynamics.features(x, ctx), torch.zeros(2, 128, dtype=D))
        m.dynamics.prior.location(ctx)
    assert {"spread of the start", "floor of a reading's spread (mixture)"} == set(seen) and all(0 <= v <= 1 for v in seen.values())
    big = torch.full((3,), 50.0)
    with bounds.watching() as seen:
        assert float(bounds.bounded(big, 5, "x")[0]) == 5.0
    assert seen == {"x": 1.0} and bounds.WATCHED is None
    assert emissions.FLOOR == 0.2  # declared in DECISIONS.md, B4


@proves("II3-08")
def test_regimes_are_compared_in_the_order_of_their_rate_and_not_by_label():
    """Line 113: monitor occupancy and label permutation. The same two regimes under swapped labels are one table, and the swap is counted."""
    a = [dict(share=0.8, rate=40.0), dict(share=0.2, rate=90.0)]
    got = scoring.aligned([a, a[::-1], a])
    assert got["relabelled"] == 1 and got["fits"] == 3 and np.allclose(got["share"], [0.8, 0.2]) and np.allclose(got["rate"], [40, 90]) and np.allclose(got["least"], got["most"])
    m = built("a43")
    r = audit.regimes(m.dynamics, *particles(m))
    assert len(r) == 4 and sum(v["share"] for v in r) == pytest.approx(1) and len({round(v["rate"], 6) for v in r}) == 4


@proves("II7-05")
def test_a_comparison_can_be_weighted_against_the_loss_of_later_readings():
    """Line 198: informative scheduling sensitivity. Eight readings in four wear groups; in the group of the most worn ones only one of two has a later reading, so
    it counts twice."""
    t = SimpleNamespace(wear=np.arange(8.0), index=np.array([[1, -1, -1]] * 7 + [[-1, -1, -1]]))
    chance = scoring.odds({"T": t}, {"T": list("abcdefgh")})
    assert chance == dict(a=1, b=1, c=1, d=1, e=1, f=1, g=0.5, h=0.5)


@proves("II6-02", "I-03")
def test_priors_and_weights_of_the_fit_stand_in_the_versioned_settings():
    """Line 11: weights are versioned settings. 177: fit-only shrinkage priors declared in the manifest."""
    s = campaign().losses
    assert {"shrinkage", "pretexts", "floor", "long_step", "reference_batches"} <= set(s) and s["pretexts"] == dict(masked=1, retrieval=0.5, next=0.5)  # 189 and V3.1 1.3
    m = built("a43")
    e, by = built("a43").emission, s["priors"]
    assert set(by) == {"slope_level", "slope_change", "shift", "log_width", "trend", "load", "history"}
    with torch.no_grad():
        for v in (e.slope, e.shift, e.log_width, e.trend, e.load):
            v.zero_()
        e.shift[0, 0], e.slope[:, 0], e.slope[:, 1:] = 2.0, by["slope_level"]["mean"], by["slope_change"]["mean"]
    weight = sum(float((v.weight ** 2).sum()) for v in [e.net[-1]])
    normal = lambda x, mean, spread: (x - mean) ** 2 / (2 * spread ** 2)  # minus the log of a normal density, without its constant
    assert float(e.penalty(1e-3, by)) == pytest.approx(normal(2.0, by["shift"]["mean"], by["shift"]["spread"]) + 1e-3 * weight)
    assert float(e.penalty(1e-3, by | dict(shift=dict(mean=0.0, spread=0.5)))) == pytest.approx(normal(2.0, 0.0, 0.5) + 1e-3 * weight)  # what the file says is what counts
    a, b = (float(m.dynamics.penalty(w)) for w in (1e-3, 2e-3))
    want = sum(float((net[-1].weight ** 2).sum()) for net in [m.dynamics.drift] + ([m.dynamics.memory.drift] if m.dynamics.memory.kind != "none" else []))
    assert b == pytest.approx(2 * a) and a == pytest.approx(1e-3 * want)


@proves("I-24")
def test_a_job_row_names_everything_that_the_plan_lists():
    """Line 36: commit, parent hashes, training IDs, calibration IDs, exclusions, device, units, clock definition, output directory and status."""
    a = [Asset("nonastreda", f"nonastreda/T{i}") for i in range(1, 11)]
    scope = FitScope("development", tuple(a[2:]), (a[0],), (a[1],), 0)
    r = next(r for v in jobs.manifest(campaign(), "f" * 64, "0" * 40, [scope]).values() for r in v if r.stage == "joint" and r.candidate == "a43")
    assert r.code == "0" * 40 and r.depends_on and r.inputs["features"] == "f" * 64
    assert r.scope["fit"] and r.budget["calibration"]["tools"] == [v.name for v in a[2:]] and r.scope["sealed"] and not {a[0].name, a[1].name} & set(r.budget["calibration"]["tools"])
    assert r.budget["device"] == "cuda" and set(r.budget["units"]) == {"wear", "exposure", "rate"} and r.budget["clock"]


def test_a_baseline_without_names_behaves_as_before():
    b = ChangeBaseline()
    assert b.without("x") is b


@proves("I-10")
def test_the_documents_give_the_campaign_that_the_lists_hold():
    """Line 28: runbook and hand-over describe what is there. The row counts of all waves are made here as `lists` makes them, and looked up in the two documents."""
    from pathlib import Path
    from wp12_research import run
    from wp12_research.v4 import jobs as made
    lists = made.manifest(campaign(), "f" * 64, "0" * 40)
    fits = [len({(r.candidate, r.seed, r.scope["fold"], r.scope["predict"][0][1]) for r in rows if r.stage == "audit"}) for rows in lists.values()]
    base, (names, extra) = made.v31_of(campaign())
    v31 = run.job_lists(base, names, extra, "f" * 64, "0" * 40)
    v31 = run.in_waves([r for g, x in v31.items() if g not in ("physics", "readers") for r in x], v31["physics"] + v31["readers"])
    n, m = [f"{len(rows):,}" for rows in lists.values()], [f"{len(rows):,}" for rows in v31.values()]
    docs = Path(__file__).parents[4] / "docs/research/a/v4"
    hand, book = ((docs / name).read_text(encoding="utf-8") for name in ("HANDOFF.md", "RUCHE_RUNBOOK.md"))
    assert f"V4: {n[0]}, {n[1]}, {n[2]} and {n[3]} in waves 1 to 4 ({sum(fits[:4])} fits), {n[4]} in the optional wave 5. V3.1: {m[0]}, {m[1]}, {m[2]} and {m[3]} in waves 1 to 4, {m[4]} in wave 5" in hand
    assert all(f"| {k + 1} | {v} |" in book for k, v in enumerate(n[:4])) and f"| 5, optional | {n[4]} |" in book
    assert f"{sum(fits[:4])} fits of V4 and {sum(len(rows) for rows in list(v31.values())[:4])} rows of the V3.1 control" in book
