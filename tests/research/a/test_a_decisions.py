"""The decision tables (E3) on cases whose answer can be worked out by hand."""

from types import SimpleNamespace

import numpy as np
import pytest

from wp12_research import decisions as dc
from wp12_research import evaluate as ev

EDGES = np.arange(0, 6001, 60.0)


def curve(at, width=300.0):
    """A tool that fails uniformly within +-width of `at`."""
    return np.clip((at + width - EDGES) / (2 * width), 0, 1)


def scored(survival, exposure, left, asset="t/1", seed=17, **numerics):
    outcome = SimpleNamespace(status="observed", value=left)
    m = dc.metric(dict(exposure=exposure, numerics=numerics, clock_quality="copied" if exposure < 200 else "recorded"), dict(survival=survival, survival_edges=EDGES), outcome, None)
    return dict(asset=asset, seed=seed, exposure=exposure, scores=m)


def life(end=2000.0, off=0.0, asset="t/1", **how):
    return [scored(curve(end - s + off), s, end - s, asset, **how) for s in np.arange(100.0, end, 100.0)]


def test_the_numbers_of_one_forecast():
    m = scored(curve(1020.0), 500.0, 1120.0)["scores"]  # the kinks of the curve lie on the grid
    assert m["signed_error"] == pytest.approx(-100, abs=1) and m["absolute_error"] == pytest.approx(100, abs=1) and m["life"] == pytest.approx(1520, abs=1)
    assert m["risk_300"] == 0 and m["risk_600"] == 0 and m["covered_90"] == 1 and m["width_90"] == pytest.approx(540, abs=2) and m["covered_50"] == 1 and m["width_50"] == pytest.approx(300, abs=2)
    assert scored(curve(1020.0), 500.0, 1310.0)["scores"]["covered_90"] == 0
    t = np.arange(0, 3001, 60.0)
    F = 1 - np.interp(t, EDGES, curve(1020.0))
    assert m["integrated_brier"] == pytest.approx(np.mean((F - (t >= 1120)) ** 2))
    assert dc.metric(dict(exposure=1.0), dict(survival=curve(1000.0), survival_edges=EDGES), SimpleNamespace(status="censored", value=None), None) == dict(remaining=None)


def test_a_quantile_beyond_the_grid_is_missing_and_not_the_last_edge():
    m = scored(np.linspace(1, 0.5, len(EDGES)), 100.0, 1000.0)["scores"]
    assert m["covered_90"] is None and m["width_90"] is None


def test_the_first_alarm_counts_and_a_failed_forecast_raises_none():
    rows = life()
    a = dc.alarm(rows, 300.0, 0.5)  # risk within 300 s reaches one half when the mean is 300 s away
    assert a["alarm"] == 1700 and a["left"] == 300 and not a["missed"] and not a["early"] and a["discarded"] == 300
    assert dc.alarm(rows, 300.0, 0.5, runs=2)["left"] == 200
    assert dc.alarm(rows, 300.0, 0.5, delay=300.0)["missed"] and dc.alarm(rows, 300.0, 0.5, delay=100.0)["discarded"] == 200
    broken = [dict(r, scores=None) if r["exposure"] == 1700 else r for r in rows]
    assert dc.alarm(broken, 300.0, 0.5)["alarm"] == 1800
    broken = [dict(r, scores=None) if r["exposure"] == 1800 else r for r in rows]
    assert dc.alarm(broken, 300.0, 0.5, runs=2)["alarm"] is None  # 1700 and 1900 are not two in a row
    never = life(off=5000.0)
    assert dc.alarm(never, 300.0, 0.5) == dict(alarm=None, left=None, missed=True, early=False, discarded=0.0)
    soon = dc.alarm(life(off=-800.0), 300.0, 0.5)
    assert soon["early"] and soon["discarded"] == 1100


def test_the_frontier_weighs_tools_and_not_forecasts():
    rows = life() + life(end=600.0, off=5000.0, asset="t/2")  # the second tool is short and never warned
    line = next(r for r in dc.frontier(rows) if (r["horizon"], r["consecutive"], r["delay"], r["threshold"]) == (300.0, 1, 0.0, 0.5))
    assert line["tools"] == 2 and line["missed"] == 0.5 and line["never"] == 0.5 and line["discarded_s"] == 150 and line["cost_ratio"] == 1
    assert len(dc.frontier(rows)) == 2 * 2 * 3 * len(dc.THRESHOLDS)


def test_an_alarm_cannot_use_consecutive_predictions_from_different_rotations():
    a, b = life(), life(asset="t/2", off=5000.0)
    # Tool one has three rotations, tool two only one. Duplicate forecasts at
    # one exposure cannot trigger two consecutive alerts in any rotation.
    rows = [dict(r, fold=f) for f in (1, 2, 3) for r in a] + [dict(r, fold=1) for r in b]
    v = dc.frontier(rows, horizons=(300.0,), runs=(2,), delays=(0.0,), thresholds=(0.5,))[0]
    assert v["tools"] == 2 and v["never"] == pytest.approx(0.5) and v["lead_s"] == 200
    assert dc.equal(rows, lambda r: float(r["asset"] == "t/2")) == pytest.approx(0.5)
    assert len(dc.summary(rows)["signed_error"]) == 4


def test_reliability_and_strata():
    rows = life(off=-300.0) + life(asset="t/2")
    r = dc.reliability(rows, 600.0)
    assert sum(x["forecasts"] for x in r) == len(rows)
    top = r[-1]
    assert top["predicted"] == pytest.approx(1, abs=0.1) and top["observed"] < top["predicted"]  # the first tool cries too early
    s = dc.strata(rows, lambda x: bool(x["scores"]["copied_clock"]))
    assert s[True]["forecasts"] == 2 and s[False]["forecasts"] == len(rows) - 2 and s[True]["absolute_error"] == pytest.approx(150, abs=2)


def test_a_flag_that_knows_the_error_lowers_it_and_the_cost_is_shown():
    rng = np.random.default_rng(0)
    rows = []
    for t in range(6):
        off = rng.normal(0, 400, 20)
        rows += [scored(curve(2500.0 - s + o, 600.0), s, 2500.0 - s, f"t/{t}", disagreement=abs(o)) for s, o in zip(np.arange(100.0, 2100.0, 100.0), off)]
    out = dc.summary(rows, {(f"t/{t}", 17): (2300.0, 2700.0) for t in range(6)})
    by = out["selective"]["disagreement"]
    assert [b["kept"] for b in by] == [1.0, 0.8, 0.6, 0.4] and by[-1]["absolute_error"] < 0.5 * by[0]["absolute_error"] and by[-1]["inspections_per_tool"] == 12
    v = out["selective"]["life outside those of the training tools"]
    assert v["error_flagged"] > 200 > v["error_kept"] and 0 < v["share"] < 1
    assert out["failed"] == 0 and out["last_600_s"]["forecasts"] == 6 * 2 and set(out["coverage"]) == {"50%", "80%", "90%", "95%"}


def test_the_size_of_a_cohort_grows_with_the_spread():
    rng = np.random.default_rng(1)
    rows = dc.cohort(rng.normal(0, 0.1, 10), 1.0)["rows"]
    n = [r["tools_for_80_percent"] or 99 for r in rows]
    assert n == sorted(n) and n[0] < n[-1]
    # without any effect the test keeps its level
    none = dc.cohort(rng.normal(0, 0.1, 10), 1.0, effect=0.0)["rows"][1]["power"]
    assert all(p < 0.05 for p in none.values())


def test_the_distance_between_sources_uses_their_latest_reading_and_own_error():
    e = SimpleNamespace(passes=np.arange(1, 11), src=np.array([0, 1, 0, 1, 2]), at=np.array([2, 3, 9, 10, 1]))
    z = np.zeros((5, 4))
    z[:, 0] = [500, 20, 60, 30, 900]
    p = SimpleNamespace(z=z, sd=np.full((5, 4), 3.0))
    assert ev.disagreement(e, p) == pytest.approx(30 / np.hypot(3, 3))  # the old ones of sources 0 and 2 are out of date
    p.sd[2, 0] = np.nan
    assert ev.disagreement(e, p) is None


def test_forecasts_without_a_registered_life_give_empty_tables_and_no_nan():
    """The report could not be stored: with no tool to count, every share was the mean of nothing."""
    from p14_common.contracts import plain
    none = [dict(asset="T1", seed=17, exposure=100.0, scores=dict(remaining=None)), dict(asset="T2", seed=17, exposure=100.0, scores=None)]
    for rows in ([], none):
        out = dc.summary(rows)
        assert out["frontier"] == [] and out["last_600_s"] is None and out["forecasts"] == len(rows)
        plain(out)  # refuses a nan


def test_signed_errors_are_drawn_for_every_tool(tmp_path):
    """E3: one panel per tool, from the scored tables alone."""
    import importlib.util
    import json
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("figures", Path(__file__).resolve().parents[3] / "scripts/research/a/figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    tables = {"full": {"natural": {"signed_error": {"T1 seed 17 fold 1": [[100, -2]], "T1 seed 17 fold 2": [[100, 9]]}}}}
    assert set(figures.curves(tables)["T1"]["full"]) == {(17, 1), (17, 2)}
    legacy = {"full": {"natural": {"signed_error": {"T1 seed 17": [[100, -2]]}}}}
    assert 17 in figures.curves(legacy)["T1"]["full"]
    rng = np.random.default_rng(0)
    made = lambda b: dict(natural=dict(signed_error={f"T{t} seed {s}": [[100 * k, float(b + 40 * t - 3 * k + rng.normal(0, 20))] for k in range(20)] for t in range(1, 11) for s in (17, 43)}))
    (tmp_path / "d.json").write_text(json.dumps(dict(tables=dict(full=made(100), level_only=made(300)))), encoding="utf-8")
    figures.main(["--decisions", str(tmp_path / "d.json"), "--out", str(tmp_path)])
    text = (tmp_path / "signed-errors.svg").read_text(encoding="utf-8")
    assert all(f">T{t}<" in text for t in range(1, 11)) and "2 seeds" in text and "damage only" in text
    figures.main(["--decisions", str(tmp_path / "d.json"), "--out", str(tmp_path)])
    assert (tmp_path / "signed-errors.svg").read_text(encoding="utf-8") == text  # the same scores give the same file
