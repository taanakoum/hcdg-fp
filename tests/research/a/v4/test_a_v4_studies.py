"""The studies around a fitted arm: they run, and they find what was put in."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from v4_kit import model, released
from v4_kit import run as filtered
from wp12_research import run, worlds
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
        W, z, m = LongStep()(dyn, x, dyn.context(torch.zeros(2, small.up.registry(small.store).contexts)), torch.zeros(2, 1, dtype=torch.float64), Noise(1), torch.ones(2, 1))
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
    one, two = r["refined"][:2]  # the same place with other random numbers, and errors against that of a wear reading of this fit
    assert one["position"] == two["position"] and (one["repeat"], two["repeat"]) == (0, 1) and one["steps"] != two["steps"]
    assert {v["reading_error_um"] for t in r["refined"] for v in t["steps"].values()} == {float(world.fit(row, "a43").model.fit_registry.grade[0])}
    assert r["same_law_as_the_forecasts"]["compared"] == sum(len(t["steps"]) for t in r["refined"]) > 0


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


def test_sudden_wear_is_the_plain_course_with_the_declared_change():
    """With the same name and seed the smooth part of the wear is the same to the last bit, so the difference is the jumps and nothing else."""
    from dataclasses import replace
    plain = worlds.World("same", speed=0.4)
    a, b = worlds.build(plain, 7, 2, 2), worlds.build(replace(plain, jumps=1.5), 7, 2, 2)
    assert sum(len(t["jumps"]) for t in b.truth.values()) > 4 and not any(t["jumps"] or t["spikes"] for t in a.truth.values())
    for k, t in b.truth.items():
        s, more = np.array(t["exposure"]), np.array(t["wear"]) - np.array(a.truth[k]["wear"])
        want = np.array([sum(v for at, v in t["jumps"] if at <= e) for e in s])
        assert np.allclose(more, want, atol=1e-6) and all(v >= 10 for _, v in t["jumps"])
    smooth = studies.SUDDEN["fast-smooth"]
    times = np.arange(600) * worlds.STEP
    extra = worlds.sudden(np.random.default_rng(42), smooth, times[-1])
    curve = worlds.course(np.random.default_rng(17), smooth, 0.0, times, extra)[0]
    assert np.allclose(np.diff(curve), worlds.BASE * worlds.STEP * extra[2][:-1])
    c = worlds.build(replace(plain, spikes=0.2), 7, 2, 2)
    off = np.concatenate([np.array([o.value for o in c.outcomes["raw_wear", ""]]) - np.array([o.value for o in a.outcomes["raw_wear", ""]])])
    assert all(c.truth[k]["wear"] == a.truth[k]["wear"] for k in a.truth) and set(np.round(np.abs(off[off != 0]) / 25, 6) >= 0.8) == {True} and 0 < (off != 0).mean() < 0.45
    d, e = (worlds.build(replace(plain, spells=((1, 0.4, f),)), 7, 2, 2) for f in (0.0, 3.0))
    for t in d.truth.values():
        stopped = np.asarray(t["speed"]) == 0
        assert np.any(stopped[:-1] & stopped[1:])
        assert np.all(np.diff(t["wear"])[stopped[:-1] & stopped[1:]] == 0)
    assert all(d.truth[k]["wear"][-1] < a.truth[k]["wear"][-1] < e.truth[k]["wear"][-1] for k in a.truth)


def test_the_filter_says_how_much_of_the_wear_came_in_jumps_and_changes_nothing_else():
    d, e, q = model("jumps")
    with torch.no_grad():
        d.intensity[-1].bias.fill_(3.0)  # about three jumps per ks
    tl = released(N=1, G=6)
    a, b = (filtered((d, e, q), tl, 64, keep="all", jumps=on) for on in (False, True))
    assert torch.equal(a.last.logw, b.last.logw) and torch.equal(a.last.x.W, b.last.x.W) and a.last.jumped == ()
    W, J = torch.stack(b.last.lineage, -1), torch.stack(b.last.jumped, -1)
    smooth = W[..., 1:] - W[..., :-1] - J[..., 1:]
    assert J.shape == W.shape and bool((J >= 0).all()) and bool((J[..., 1:] > 0).any()) and bool((smooth > 0).all())  # what is left is the integral of a positive rate


def test_jumps_are_counted_against_the_truth():
    row = lambda true, p, k: dict(from_s=100.0 * k, to_s=100.0 * (k + 1), true_um=true, covered=True, **{w: dict(probability=p, um=10 * p) for w in ("online", "later")})
    rows = [row(0.0, 0.1, 0), row(0.0, 0.9, 1), row(20.0, 0.2, 2), row(0.0, 0.0, 3), row(15.0, 0.8, 4)]
    futures = [dict(horizon=200.0, jump=True, covered=False, width=10.0), dict(horizon=200.0, jump=False, covered=True, width=6.0), dict(horizon=None, energy=0.3)]
    t = studies.tally(rows, futures)
    assert t["clean_intervals"] == 3 and t["clean_ks"] == pytest.approx(0.3) and t["jump_intervals"] == 2
    assert t["online"]["false"] == 1 and t["online"]["found"] == 1 and t["online"]["found_nearby"] == 2 and t["online"]["true_um"] == 35.0
    assert t["futures"] == {"200": dict(covered=1, asked=1, width=6.0), "200 with a jump": dict(covered=0, asked=1, width=10.0)} and t["energy"] == 0.3
    v = torch.tensor([3.0, 1.0, 2.0, 10.0], dtype=torch.float64)
    assert studies.quantiles(v, torch.tensor([0.1, 0.5, 0.35, 0.05], dtype=torch.float64), (0.05, 0.5, 0.95)).tolist() == [1.0, 1.0, 3.0]


def test_the_study_of_sudden_wear_runs_and_reports_every_interval(small, tmp_path, monkeypatch):
    from wp12_research.v4 import jobs, scoring
    monkeypatch.setattr(studies, "TOOLS", 5), monkeypatch.setattr(studies, "ASKED", 2), monkeypatch.setattr(studies, "PATHS", 64), monkeypatch.setattr(studies, "EVERY", 9)
    monkeypatch.setitem(studies.SUDDEN, "rare-jumps", worlds.World("rare-jumps", jumps=3.0, passes=14))
    row = SimpleNamespace(scenario="rare-jumps-0", candidate="a43", seed=17, code="0" * 40)
    from wp12_research import train
    settings = train.configure(small.v31, dict(reader=dict(kind="neural", epochs=1, pretrain_epochs=1, stop=False)))
    r = studies.sudden(row, SimpleNamespace(config=small.config, settings=settings), "cpu", lambda m: None, True, tmp_path, epochs=dict(synthetic=1, observation=1, proposal=1, joint=1))
    assert r["reader"] == "neural" and r["world"] == "rare-jumps" and r["cohort"] == 0 and len(r["tools"]) == 2 and not (tmp_path / "checkpoints").exists()
    for t in r["tools"].values():
        assert len(t["intervals"]) == 13 == t["present"] and t["clean_intervals"] + t["jump_intervals"] == 13 and t["futures"] and t["energy"] > 0
        assert sum(v["true_um"] > 0 for v in t["intervals"]) == t["jump_intervals"] and all(0 <= v[w]["probability"] <= 1 for v in t["intervals"] for w in ("online", "later"))
    monkeypatch.setattr(scoring, "reports", lambda book, stage: [(arm, None, r) for arm in ("a43", "a43_continuous")])
    got = scoring.sudden(None)
    assert {v["arm"] for v in got["lines"]} == {"a43", "a43_continuous"} and set(got["trusted"]) == {"few_false_jumps", "true_jumps_are_found", "intervals_hold_the_truth"}
    assert jobs.SUDDEN["worlds"] == tuple(studies.SUDDEN) and [n for n, w in studies.SUDDEN.items() if w.jumps] == ["rare-jumps"]
