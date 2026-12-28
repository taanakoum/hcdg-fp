"""The audit finds what it is there to find (V4, III.1)."""

import json

import pyarrow.parquet as pq
import pytest
import torch
from wp12_research.v4 import audit, rivals, training

FIELDS = {"arm", "fold", "seed", "stage", "step", "module", "loss", "trainable", "parameters", "in_optimizer", "finite_fraction", "gradient_norm", "relative_update", "output_perturbation", "reason"}


@pytest.fixture
def quick(monkeypatch):
    """Small probes, and only two modules are disturbed: the test asks what is found, not how well."""
    monkeypatch.setattr(audit, "SIZES", (32, 16))
    monkeypatch.setattr(audit, "worth", lambda trainer, tl: {})


def go(small, tmp_path, arm="a43", stages=("observation",), change=None):
    model, s = small.make(arm)
    if change:
        change(model)
    return audit.audit(model, small.tools, s, 17, dict(arm=arm, fold=0), tmp_path, lambda m: None, stages, ["dynamics.drift", "emission.net"], **small.about)


def test_a_sound_arm_passes_and_every_line_is_filled(small, tmp_path, quick):
    r = go(small, tmp_path)
    assert r["passed"], r["problems"]
    rows = pq.read_table(tmp_path / "gradient_audit.parquet").to_pylist()
    assert FIELDS <= set(rows[0]) and len(r["perturbation"]) == 2 and {x["loss"] for x in rows} == {"gen", "resid", "rank", "align", "ssl", "total"}
    for x in rows:
        assert x["gradient_norm"] > 0 or x["reason"], x
        assert not x["trainable"] or x["in_optimizer"] and x["finite_fraction"] in (None, 1.0)
    assert r["new_process"]["code"] == 0 and max(r["new_process"]["largest_difference"].values()) == 0
    assert r["flow"]["from_later_readings"] == 0 and r["flow"]["density_into_readings"] == 0 and r["flow"]["from_earlier_readings"] > 0
    assert all(max(v.values()) > 0 for v in r["perturbation"].values()) and json.loads((tmp_path / "audit.json").read_text())["passed"]


def test_a_broken_gradient_is_caught(small, tmp_path, quick):
    def cut(model):
        first = model.dynamics.drift.forward
        model.dynamics.drift.forward = lambda b: first(b).detach()
    # a copy of the model carries a patched forward along, as a mistake in the code would be
    r = go(small, tmp_path, change=cut)
    assert not r["passed"] and any("dormant" in p and "dynamics.drift" in p for p in r["problems"])


def test_a_part_outside_the_optimizer_is_caught(small, tmp_path, quick, monkeypatch):
    first = training.Trainer.groups

    def short(self, parts, lr):
        out = first(self, parts, lr)
        lost = {id(p) for p in self.model.dynamics.rate.parameters()}
        return [dict(g, params=[p for p in g["params"] if id(p) not in lost]) for g in out]
    monkeypatch.setattr(training.Trainer, "groups", short)
    r = go(small, tmp_path)
    assert any("missing in optimizer" in p and "dynamics.rate" in p for p in r["problems"])


def test_a_gradient_from_the_future_is_caught(small):
    """A history that looks ahead: every context gets the last reading of the tool."""
    t = small.trainer()
    clean = audit.withheld(t, t.tools, [0, 1])
    assert clean["from_later_readings"] == 0 and clean["from_earlier_readings"] > 0
    first = t.model.history.forward

    def ahead(x):
        lo, hi = first(x)
        return lo + hi[:, -1:].mean(-1, keepdim=True), hi
    t.model.history.forward = ahead
    assert audit.withheld(t, t.tools, [0, 1])["from_later_readings"] > 0


def test_what_the_arm_fixes_stays_fixed_in_the_audit_too(small, tmp_path, quick):
    r = go(small, tmp_path, "zero_calibration")
    assert r["passed"], r["problems"]
    rows = [x for x in pq.read_table(tmp_path / "gradient_audit.parquet").to_pylist() if x["module"] in ("emission.slope", "emission.shift", "emission.log_width", "emission.trend")]
    assert rows and not any(x["trainable"] or x["in_optimizer"] or x["relative_update"] for x in rows) and {x["reason"] for x in rows} == {"fixed by the design of the arm"}


def test_a_fixed_part_that_has_moved_or_is_trained_is_caught(small, tmp_path, quick, monkeypatch):
    def move(model):
        with torch.no_grad():
            model.emission.shift[0, 0] += 1.0
    assert any("the fitted model has moved it" in p and "emission.shift" in p for p in go(small, tmp_path, "zero_calibration", change=move)["problems"])
    first = training.Trainer.groups

    def all_of_it(self, parts, lr):
        out = first(self, parts, lr)
        self.model.emission.shift.requires_grad_(True)
        return [*out, dict(params=[self.model.emission.shift], lr=lr, top=lr, weight_decay=0.0)]
    monkeypatch.setattr(training.Trainer, "groups", all_of_it)
    assert any("trained although fixed by the arm" in p and "emission.shift" in p for p in go(small, tmp_path, "zero_calibration")["problems"])


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_gradient_that_is_not_finite_is_reported_and_not_hidden(small, tmp_path, quick, value):
    def spoil(model):
        first = model.dynamics.drift.forward

        def forward(b):
            y = first(b)
            if y.requires_grad:
                y.register_hook(lambda g: g * value)
            return y
        model.dynamics.drift.forward = forward
    r = go(small, tmp_path, change=spoil)
    assert not r["passed"] and any("not finite: ['dynamics.drift" in p for p in r["problems"]) and any("update left out" in p for p in r["problems"])


@pytest.fixture
def brief(small, monkeypatch):
    s = small.config.losses["rival"]
    for k, v in dict(each=2, batch=8, tuned=dict(landmarks=2, paths=4, updates=1), reverse=dict(train=2, forecast=2)).items():
        monkeypatch.setitem(s, k, v)
    return small


@pytest.mark.parametrize("arm", ["flow_matching", "diffusion", "direct_survival"])
def test_a_rival_is_audited_by_the_step_that_trains_it(brief, fitted, tmp_path, arm):
    f, main = fitted(arm).fitted, fitted("a43").fitted
    settings = brief.config.arm(arm)
    before = {k: v.clone() for k, v in f.rival[1].state_dict().items()}
    r = audit.rival(f, None if arm == "direct_survival" else main, settings, 17, dict(arm=arm, fold=0), tmp_path)
    assert r["passed"], r["problems"]
    assert list(r["stages"]) == (["survival"] if arm == "direct_survival" else ["synthetic", "imputed", "tuned"]) and r["new_process"]["code"] == 0 and max(r["new_process"]["largest_difference"].values()) == 0
    rows = pq.read_table(tmp_path / "gradient_audit.parquet").to_pylist()
    assert FIELDS <= set(rows[0]) and all(x["in_optimizer"] and x["gradient_norm"] > 0 and x["relative_update"] > 0 and x["finite_fraction"] == 1.0 and x["output_perturbation"] > 0 for x in rows)
    assert all(max(s["change"].values()) > 0 for s in r["stages"].values()) and r["flow"]["into_the_main_arm"] == 0
    assert all(torch.equal(before[k], v) for k, v in f.rival[1].state_dict().items())


def test_a_broken_rival_does_not_pass(brief, fitted, tmp_path, monkeypatch):
    """A gradient that is not a number has no norm of zero, so looking for zeros is not enough; nor is a loss that leaves out a layer or reaches the main arm."""
    f, settings, first = fitted("flow_matching").fitted, brief.config.arm("flow_matching"), rivals.Fit.on_paths
    go = lambda name: audit.rival(f, None, settings, 17, dict(arm="flow_matching", fold=0), tmp_path / name, stages=["synthetic"])

    def broken(how):
        def on_paths(self, name, bank):
            s = first(self, name, bank)
            return rivals.Stage(s.name, s.epochs, s.updates, lambda net, L, rng, noise: how(s.one(net, L, rng, noise), net, L), s.look)
        monkeypatch.setattr(rivals.Fit, "on_paths", on_paths)

    broken(lambda loss, net, L: loss + torch.sqrt(0 * net.net.time[0].weight.sum()))  # finite value, gradient 0 / 0
    r = go("nan")
    assert not r["passed"] and any("not finite" in p for p in r["problems"])
    broken(lambda loss, net, L: loss + L.model.dynamics.prior.w0_mean.sum())
    assert any("into the main arm" in p for p in go("main")["problems"])
    broken(lambda loss, net, L: loss.detach() + (net.net.enter.weight ** 2).sum())
    r = go("part")
    assert not r["passed"] and any("dormant" in p and "net.blocks" in p for p in r["problems"])


def test_the_proposal_is_weighed_against_the_transition(small):
    t = small.trainer()
    *_, tl = t.see(t.tools, [0, 1])
    from dataclasses import replace
    got = audit.worth(t, replace(tl, graded=torch.zeros_like(tl.graded)), 2, 32)
    assert set(got) == {"learned", "transition"} and all({"ess_mean", "spread_of_it", "minus_log_density"} <= set(v) for v in got.values())
