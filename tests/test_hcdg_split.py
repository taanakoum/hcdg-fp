"""Step 3: no tool crosses a split, the query list is frozen, and scoring data stay out of the runtime tables."""

import json

import pytest

from scripts import build_events, build_folds
from wp10_hcdg import contracts, train
from wp10_hcdg.adapters import outcomes, source

TOOLS = {f"nonastreda/T{i}" for i in range(1, 11)}


def test_stored_folds_and_queries_match_a_fresh_build():
    assert json.loads(build_folds.OUT.read_text(encoding="utf-8")) == build_folds.build()
    assert outcomes.read_store("queries") == outcomes.build_queries()


def test_every_tool_is_tested_once_and_never_fitted():
    outer = train.splits("outer")
    assert sorted(s.predict for s in outer) == sorted(TOOLS)
    assert all(set(s.fit) == TOOLS - {s.predict} for s in outer)


def test_inner_splits_never_touch_the_outer_test_tool():
    test = {s.fold: s.predict for s in train.splits("outer")}
    inner = train.splits("inner")
    assert len(inner) == 90
    assert all(set(s.fit) == TOOLS - {s.predict, test[s.fold]} and s.predict != test[s.fold] for s in inner)
    assert len({(s.fold, s.predict) for s in inner}) == 90


def test_registered_rotations_match_wp09():
    registered = source.read_verified(*source.overlay_spec("folds.json"))["content"]
    ours = {(s.fold, s.predict) for s in train.splits("inner", registered_only=True)}
    assert ours == {(f["fold"], f"nonastreda/{r['validation'][0]}") for f in registered for r in f["inner"]}
    assert len(ours) == 40


def test_a_crossing_tool_is_refused(monkeypatch):
    bad = json.loads(build_folds.OUT.read_text(encoding="utf-8"))["folds"]
    bad[0]["inner"][0]["fit"].append(bad[0]["test"])
    monkeypatch.setattr(train, "folds", lambda: bad)
    with pytest.raises(ValueError, match="cross a boundary"):
        train.splits("inner")


def test_fit_rows_exclude_the_predicted_and_test_tools():
    events = contracts.read(build_events.OUT / "events.parquet", contracts.EVENTS)
    s = train.splits("inner")[0]
    assert {r["tool_id"] for r in s.rows(events)} == set(s.fit)


def test_derived_rows_stay_with_their_root_tool():
    events = contracts.read(build_events.OUT / "events.parquet", contracts.EVENTS)
    assert all(root.startswith(r["tool_id"] + "R") for r in events for root in r["root_ids"])


def test_primary_queries_are_the_registered_357():
    q = [r for r in outcomes.read_store("queries") if r["protocol"] == "power-110"]
    assert len(q) == 357 and len({r["tool_id"] for r in q}) == 10 and all(r["rul_s"] > 0 for r in q)


def test_runtime_files_do_not_reveal_which_forecasts_are_scored():
    """The split file holds tool names only; the query list sits with the outcomes."""
    def leaves(x):
        return [y for v in (x.values() if isinstance(x, dict) else x) for y in leaves(v)] \
            if isinstance(x, (dict, list)) else [x]
    values = leaves(build_folds.build()["folds"])
    assert all(isinstance(v, int) or v in TOOLS for v in values)
    assert not (build_events.OUT / "queries.parquet").exists()
