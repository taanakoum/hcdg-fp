"""The audit finds what it is there to find (V4, III.1)."""

import json

import pyarrow.parquet as pq
import pytest
import torch
from wp12_research.v4 import audit, training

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


def test_the_proposal_is_weighed_against_the_transition(small):
    t = small.trainer()
    *_, tl = t.see(t.tools, [0, 1])
    from dataclasses import replace
    got = audit.worth(t, replace(tl, graded=torch.zeros_like(tl.graded)), 2, 32)
    assert set(got) == {"learned", "transition"} and all({"ess_mean", "spread_of_it", "minus_log_density"} <= set(v) for v in got.values())
