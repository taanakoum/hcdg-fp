"""What is shared between data sets and what is not: scale, populations and reference sets."""

import numpy as np
import pytest
import torch

from p14_common.contracts import Asset
from wp12_research import domains as D

torch.set_num_threads(2)


def tools(n=8, rate=40.0, spread=0.3, seed=0, passes=16):
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        r = rate * np.exp(spread * rng.normal())
        s = np.cumsum(rng.uniform(0.12, 0.2, passes))
        w = 20 + np.cumsum(rng.gamma(np.diff(s, prepend=0) / 0.1, 0.1 * r)) + rng.normal(0, 3, passes)
        out.append(D.History(Asset("x", f"x/T{i}"), s, w))
    return out


START = dict(kappa=0.1, sigma=3.0, mu=float(np.log(40.0)), sigma_u=0.3, w0_mean=20.0, w0_sd=3.0)


def test_cohorts_are_put_on_shares_of_their_own_limit_and_life():
    from wp11_fleet import data
    h = D.histories("nonastreda")
    assert len(h) == 10
    t = data.load("nonastreda")[0]
    assert h[0].s[-1] == pytest.approx(t.exposure[-1] / 1000) and h[0].wear[0] == pytest.approx(t.wear[0] * 1.1)
    for name in ("matwi", "nasa"):
        assert all((np.diff(v.s) > 0).all() and v.s[0] > 0 for v in D.histories(name))


def test_a_population_moves_all_the_way_part_of_the_way_or_not_at_all():
    p, sigma, miss = *D.static(START), []
    for seed in range(5):
        fast = tools(4, rate=110.0, spread=0.1, seed=seed)
        realised = np.mean([np.log((h.wear[-1] - 20) / h.s[-1]) for h in fast])  # what these tools did, not what they were drawn from
        aligned, own = D.recentred(p, sigma, fast, 5.0, "aligned", 0)
        partial, mixed = D.recentred(p, sigma, fast, 5.0, "partial", 0)
        miss.append(float(aligned.mu) - realised)
        assert float(p.mu) < float(partial.mu) < float(aligned.mu) and own == 5.0 and 3.0 < mixed < 5.0
    assert abs(np.mean(miss)) < 0.1 and np.max(np.abs(miss)) < 0.25
    one = D.recentred(p, sigma, fast[:1], 5.0, "partial", 0)[0]
    assert float(one.mu) < float(partial.mu) + 0.15  # one tool moves the law less than four
    assert float(p.mu) == pytest.approx(np.log(40.0))  # the law that was borrowed is not changed


def test_the_less_is_assumed_to_differ_between_data_sets_the_less_a_population_moves():
    """The settings of the machine are hidden in Nonastreda. What they do to the rate has to fit into the assumed spread, so it is varied."""
    p, sigma = D.static(START)
    fast = tools(2, rate=110.0, spread=0.1, seed=3)
    mu = [float(D.recentred(p, sigma, fast, 5.0, "partial", 0, r)[0].mu) for r in (0.25, None, 1.0)]
    assert float(p.mu) < mu[0] < mu[1] < mu[2] and mu[1] == pytest.approx(float(D.recentred(p, sigma, fast, 5.0, "partial", 0, D.BETWEEN["rate"])[0].mu))


def test_the_right_law_scores_better_and_readings_of_the_future_change_nothing():
    h = tools(10, seed=2)
    right, sigma = D.static(START)
    wrong, _ = D.static(dict(START, mu=float(np.log(160.0)), sigma_u=0.05))
    a, cover = D.scores(right, sigma, h, 0, draws=200)
    assert np.nanmean(a) < np.nanmean(D.scores(wrong, sigma, h, 0, draws=200)[0]) and 0.6 < np.nanmean(cover) <= 1
    cut = [D.replace(v, wear=np.where(np.arange(len(v.wear)) > 12, v.wear + 50, v.wear)) for v in h]
    from wp12_research.smc import Filter, Settings
    from wp12_research.process import Noise
    from wp12_research.train import grade_timeline
    run = lambda x: Filter(right, settings=Settings(32, 5, grades=True, keep="all"), grade_sigma=sigma).run(grade_timeline(D.cohort(x)), Noise(0)).checkpoints[10]
    assert torch.equal(run(h).x.W, run(cut).x.W) and torch.equal(run(h).logw, run(cut).logw)


def test_reference_sets_are_nested_and_every_method_gets_the_same_ones():
    a, b = D.subsets(10, 2, 3, 17), D.subsets(10, 8, 3, 17)
    assert all(set(x) < set(y) for x, y in zip(a, b)) and [len(x) for x in b] == [8] * 3


def test_borrowing_is_judged_against_no_borrowing_on_the_same_tools_and_draws():
    rows = [dict(target="x", k=1, draw=d, method=m, tool=f"T{t}", energy=1.0 + t + (0.5 if m == "source" and t == 0 else -0.1 if m == "source" else 0), covered=0.9)
            for d in range(2) for t in range(5) for m in ("local", "source") if not (d == 1 and t == 4)]
    out = {r["method"]: r for r in D.summarise(rows)}
    assert out["source"]["gain"] == pytest.approx((-0.5 + 4 * 0.1) / 5) and out["source"]["improved"] == 4 and out["source"]["tools"] == 5
    assert out["source"]["harmed_draws"] == 1.0 and "gain" not in out["local"]


def test_a_tool_without_a_pair_at_400_s_keeps_its_score_and_the_study_can_be_saved(tmp_path, monkeypatch):
    """One such tool made the file of the whole study unwritable after every cohort had been computed."""
    from types import SimpleNamespace

    from p14_common import manifests
    from wp12_research import studies
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    monkeypatch.setattr(manifests, "code_state", lambda root: dict(commit="none"))
    monkeypatch.setattr(D, "histories", lambda d: tools(6, seed=len(d)))
    monkeypatch.setattr(D, "neural_source", lambda *a: (*D.static(START), {}))
    monkeypatch.setattr(D, "scores", lambda p, s, h, seed: (np.arange(len(h)) + 1.0, np.where(np.arange(len(h)) == 1, np.nan, 0.9)))
    args = SimpleNamespace(tool="nasa,matwi")
    assert studies.transfer(args, None) == 0
    done = sorted(f for f in (tmp_path / "studies").glob("transfer-*.json") if "grid" not in f.name)
    assert [f.name.split("-")[1] for f in done] == ["matwi", "nasa"]
    grid = [studies.read(f.stem) for f in sorted((tmp_path / "studies").glob("transfer-grid-*.json"))]
    assert len(grid) == 2 and all({r["method"] for r in b["summary"]} == {"local", "partial", "partial-neural", "partial@0.25", "partial@1", "partial-neural@0.25", "partial-neural@1"} for b in grid)
    for body in (studies.read(f.stem) for f in done):
        assert {r["covered"] for r in body["rows"]} == {0.9, None} and all(r["covered"] == pytest.approx(0.9) for r in body["summary"])
        assert len({r["tool"] for r in body["rows"]}) == 6
    monkeypatch.setattr(D, "scores", None)  # a cohort that is stored is not computed again
    assert studies.transfer(args, None) == 0


def test_the_learned_source_law_profiles_its_relaxation_without_the_target(monkeypatch):
    from wp12_research import train as tr
    seen = {}
    monkeypatch.setattr(D, "histories", lambda name: [name])
    monkeypatch.setattr(D, "cohort", lambda tools: tuple(tools))
    monkeypatch.setattr(tr, "profile_relaxation", lambda c, start, s: seen.update(profiled=c) or dict(relaxation=2.0, equivalent=[1.0, 2.0]))
    monkeypatch.setattr(tr, "fit_dynamics", lambda c, start, s, seed: seen.update(fitted=c, relaxation=s["relaxation"]) or dict(sigma=4.0, steps=20, watch=[1.0]))
    monkeypatch.setattr(tr, "process_of", lambda d: torch.nn.Linear(1, 1))
    tables = type("T", (), dict(fit=staticmethod(lambda tools: {})))
    info = D.neural_source("nasa", tables, tr.SCHEMA["process"])[2]
    assert seen["profiled"] == seen["fitted"] and set(seen["fitted"]) == {"nonastreda", "matwi"} and seen["relaxation"] == info["relaxation"] == 2.0
    D.neural_source("nasa", tables, dict(tr.SCHEMA["process"], profile=()))
    assert seen["relaxation"] == tr.SCHEMA["process"]["relaxation"]
