"""The studies around a fitted arm: they run, and they find what was put in."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from wp12_research import run
from wp12_research.process import Noise
from wp12_research.v4 import studies
from wp12_research.v4.objectives import LongStep


@pytest.fixture
def asked(small, fitted):
    """A row and a world as the job list gives them, on the made-up tools."""
    w = SimpleNamespace(records=small.records.records, links=small.records.links, registry=__import__("p14_common.synthetic", fromlist=["REGISTRY"]).REGISTRY)
    world = SimpleNamespace(w=w, config=small.config, input=lambda row: small.store, fit=lambda row, arm, *a, **k: fitted(arm).fitted)
    return SimpleNamespace(scope=run.plain_scope(small.scope), seed=17, candidate="a43"), world


def test_no_time_changes_nothing_in_the_long_step(small):
    model, _ = small.make()
    dyn = model.dynamics
    from wp12_research.v4.state import Latent
    x = Latent(torch.full((2, 5, 1), 60.0, dtype=torch.float64), torch.randn(2, 5, 64), torch.randn(2, 5, 32), torch.randn(2, 5, 16), torch.zeros(2, 5, dtype=torch.long))
    with torch.no_grad():
        W, z, m = LongStep()(dyn, x, dyn.context(torch.zeros(2, small.up.registry(small.store).contexts)), torch.zeros(2, 1, dtype=torch.float64), Noise(1))
    assert torch.equal(W, x.W[..., 0]) and torch.equal(z, x.z) and torch.equal(m, x.m)


def test_the_long_step_learns_apart_from_the_physics(small, asked, monkeypatch):
    row, world = asked
    monkeypatch.setattr(studies, "GAPS", (0.1, 0.2))
    monkeypatch.setattr(studies, "UNSEEN", (0.15,))
    monkeypatch.setattr(studies, "PIECES", (1, 2))
    model = world.fit(row, "a43").model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    got = studies.coarse(row, world, "cpu", lambda m: None, True, None, updates=20, rows=6, paths=16, M=32, most=2)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    table = got["own"]["table"]
    assert {r["gap"] for r in table} == set(studies.GAPS + studies.UNSEEN) and {r["by"] for r in table} == {"chance", "fine", *(f"coarse-{k}" for k in studies.PIECES)}
    assert np.mean(got["loss"][-1:]) < got["loss"][0] and set(got["own"]["accepted"]) == {f"coarse-{k}" for k in studies.PIECES}
    assert all(np.isfinite([r["risk_p95"], r["wear_p95_um"], r["bias_um"]]).all() for r in table)


def test_convergence_and_solver_studies_answer_every_question(small, asked, monkeypatch):
    row, world = asked
    monkeypatch.setattr(studies, "PARTICLES", (32, 64))
    monkeypatch.setattr(studies, "REFERENCE", 128)
    monkeypatch.setattr(studies, "RUNS", 2)
    monkeypatch.setattr(studies, "DRAWS", (64, 128))
    first = studies.lives
    monkeypatch.setattr(studies, "lives", lambda dyn, y, *a, **k: first(dyn, y.map(lambda t: t[:, :64]), *a, **k))
    got = studies.converge(row, world, "cpu", lambda m: None, True, None)
    assert [t["particles"] for t in got["particles"]] == [32, 64] and [t["draws"] for t in got["draws"]] == [64, 128]
    assert got["surrogate"]["smooth_0.25"] <= got["surrogate"]["smooth_2"] + 0.05 and {"resampled", "never", "cosine"} <= set(got["short"] or {"resampled": 0, "never": 0, "cosine": 0})
    monkeypatch.setattr(studies, "draws", lambda x, lw, M, n, f=studies.draws: f(x, lw, min(M, 32), n))
    r = studies.refine(row, world, "cpu", lambda m: None, True, None, particles=32, duration=0.2)
    assert r["worst"] and all(v["wear_rms_um"] >= 0 for v in r["worst"].values())


def test_paired_cohorts_differ_in_what_the_recordings_show_and_in_nothing_else():
    a, b = studies.cohort("positive", "with", 0), studies.cohort("positive", "without", 0)
    assert a.truth.keys() == b.truth.keys() and all(np.array_equal(a.truth[k]["wear"], b.truth[k]["wear"]) for k in a.truth)
    ra, rb = ({r.event_id: r.acquisition.payload_digest for r in c.records if r.acquisition.modality in studies.BLIND} for c in (a, b))
    assert ra.keys() == rb.keys() and any(ra[k] != rb[k] for k in ra) if ra else True
    null = studies.cohort("null", "with", 0)
    speeds = [np.ptp(np.asarray(t["log_speed"], float)) for t in null.truth.values()]
    assert max(speeds) < 1e-6 or len({round(float(np.mean(t["log_speed"])), 6) for t in null.truth.values()}) == 1


def test_the_readout_of_the_state_explains_only_what_is_there():
    rng = np.random.default_rng(0)
    X, tool = rng.normal(size=(400, 12)), np.repeat(np.arange(8), 50)
    assert studies.probe(X, X @ rng.normal(size=12), tool) > 0.95 and studies.probe(X, rng.normal(size=400), tool) < 0.1 and studies.probe(X, np.zeros(400), tool) is None
