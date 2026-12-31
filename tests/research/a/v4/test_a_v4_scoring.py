"""Comparisons of V4 on made-up score files whose answer is known by construction (II.7, III.2): the same questions, tools that count equally, nothing lost in silence."""

import json

import numpy as np
import pytest
from p14_common import manifests
from p14_common.splits import FitScope
from wp12_research import run
from wp12_research.v4 import config, scoring

V4, TOOLS = "configs/research/a/v4/full.yaml", ("S1", "S2", "S3", "S4", "S5")


class Made:
    """Writes finished forecast rows and their scores."""

    def __init__(self, root):
        self.root, self.rows = root, []

    def add(self, arm, tool, seed, scores, scenario="natural", protocol="path", name="energy", away=(), v4=True, status="SUCCEEDED", fold=0):
        r = manifests.RunRow("a", "forecast", "c", dict(role="development", fit=[["x", "x/A"]], predict=[["x", f"x/{tool}"]], sealed=[], fold=fold), seed, scenario, arm, inputs=dict(upstream="u") if v4 else {}, code="0" * 40)
        where = run.folder(r)
        if not any(x.run_id == r.run_id for x in self.rows):
            self.rows.append(r)
            manifests.set_status(where, status, **({} if status == "SUCCEEDED" else dict(reason="made up")))
            manifests.write_atomic(where / "fit.json", json.dumps(dict(hardware=dict(gpu=None))))
        s = [dict(query_id=q, scores=None if v is None else {name: v, "coordinates": 3}) for q, v in scores.items()]
        manifests.write_atomic(where / "scores" / f"{scenario}-{protocol}.json", json.dumps(dict(rows=s)))
        notes = {q: dict(failed=v is None, tasks=dict(matched=q not in away), used={}, roots=["force"], exposure=0.0, clock="known", overlap=dict(lost=0.2 if q in away else 0.0, empty=int(q in away), particles=1024), wear=1.0) for q, v in scores.items()}
        manifests.write_atomic(where / "scores" / f"{scenario}-support.json", json.dumps(notes))
        return r

    def book(self, name="jobs"):
        scoring.rows_at.cache_clear()
        return scoring.Book([manifests.write_rows(self.root / f"{name}.jsonl", self.rows)])


@pytest.fixture
def made(tmp_path, monkeypatch):
    monkeypatch.setenv("P14_STATE", str(tmp_path))
    return Made(tmp_path)


def test_repeated_rotations_pair_by_fold_and_keep_one_vote_per_tool(made):
    for tool in TOOLS:
        made.add("control", tool, 17, {"same_query": 6})
        made.add("candidate", tool, 17, {"same_query": 4})
    made.add("control", TOOLS[0], 17, {"same_query": 10}, fold=1)
    made.add("candidate", TOOLS[0], 17, {"same_query": 2}, fold=1)
    c = scoring.contrast(made.book(), "control", "candidate", "natural", "path", "energy", (17,))
    assert c["queries"] == 6 and c["tools"] == 5
    assert c["improvement"] == pytest.approx((5 + 2 * 4) / 5)


def test_a_split_that_only_one_side_was_asked_for_does_not_touch_the_comparison(made):
    """The main arm has every registered pair, the other arms one pair per tool. A failed or unfinished pair beside those that are compared changes nothing."""
    for tool in TOOLS:
        made.add("control", tool, 17, dict(q=6.0))
        made.add("candidate", tool, 17, dict(q=4.0))
        made.add("candidate", tool, 17, dict(q=2.0), scenario="outage")
    made.add("candidate", TOOLS[0], 17, dict(q=100.0), fold=1)
    made.add("candidate", TOOLS[1], 17, dict(q=100.0), fold=1, status="FAILED")
    r = made.add("candidate", TOOLS[2], 17, dict(q=100.0), fold=1)
    for f in (run.folder(r) / "scores").glob("*"):
        f.unlink()
    book = made.book()
    assert scoring.shared_seeds(book, ("control", "candidate"), "natural") == (17,)
    c = scoring.contrast(book, "control", "candidate", "natural", "path", "energy", (17,))
    assert c["improvement"] == 2.0 and c["tools"] == 5 and not c["undefined"] and not c["missing"] and not any(c["lost"].values()) and not c["failed_jobs"]
    pair = book.beside("candidate", "outage")
    c = scoring.compare_circumstances(pair, "candidate", "natural", "outage", "path", "energy", 17, TOOLS)
    assert c["loss"] == -2.0 and not c["undefined"] and len(pair.notes("candidate", "natural", 17, TOOLS[0])) == 1
    assert scoring.means(book, "candidate", "natural", "path", "energy", (17,))[0][TOOLS[1]] is None  # by itself the arm has a failure, and its table says so


def test_tools_count_equally(made):
    for i, t in enumerate(TOOLS):
        n = 2 + 10 * i  # a long tool must not weigh more
        made.add("control", t, 17, {f"q{k}": 2.0 for k in range(n)})
        made.add("candidate", t, 17, {f"q{k}": 1.0 if i == 0 else 2.0 for k in range(n)})
    c = scoring.contrast(made.book(), "control", "candidate", "natural", "path", "energy", (17,))
    assert c["improvement"] == pytest.approx(1 / 5) and c["improved"] == 1 and c["tools"] == 5 and c["undefined"] == [] and c["answered_only"] is None and not any(c["lost"].values())
    assert c["queries"] == sum(2 + 10 * i for i in range(5)) and c["tool_that_matters"] == "S1" and c["without_one_tool"][0] == 0.0  # everything came from one tool, and the table says so


def test_one_failed_forecast_leaves_the_comparison_undefined(made):
    """The shared contract: the average of the tool does not exist, so no average over tools does. A model may not win by failing on hard queries."""
    for i, t in enumerate(TOOLS):
        made.add("control", t, 17, dict(q0=1.0, q1=9.0))
        made.add("candidate", t, 17, dict(q0=1.0, q1=None if i == 4 else 9.0))  # it fails where the control is bad
        made.add("sound", t, 17, dict(q0=0.5, q1=8.0))
    book = made.book()
    c = scoring.contrast(book, "control", "candidate", "natural", "path", "energy", (17,))
    assert all(c[k] is None for k in scoring.SAID) and c["undefined"] == ["S5"] and c["lost"]["candidate"] == 1 and c["per_tool"]["S5"] is None and c["per_tool"]["S1"] == 0.0
    assert c["answered_only"]["improvement"] == 0.0 and c["answered_only"]["per_tool"]["S5"] == 0.0
    strict, rest, failed = scoring.means(book, "candidate", "natural", "path", "energy", (17,))
    assert strict == dict(S1=5.0, S2=5.0, S3=5.0, S4=5.0, S5=None) and rest["S5"] == 1.0 and failed == 1
    line = next(r for r in scoring.table(book) if r["arm"] == "candidate" and r["protocol"] == "path")
    assert line["energy"] is None and line["energy, answered only"] == pytest.approx(4.2) and line["failed"] == 1
    got = scoring.family(book, [("control", "candidate"), ("control", "sound")], (("natural", "path", "energy"),))
    assert got[0]["holm_p"] is None and got[1]["holm_p"] == pytest.approx(2 * got[1]["sign_flip_p"])  # it still counts among the pairs
    assert "undefined, failed on S5" in scoring.compared(got[0]) and "answered only" in scoring.compared(got[0]) and scoring.compared(got[0]).count("|") == scoring.COMPARED[0].count("|") == scoring.compared(got[1]).count("|")


def test_a_failed_job_is_a_failure_and_a_missing_one_is_named(made):
    for t in TOOLS:
        made.add("control", t, 17, dict(q0=2.0))
        if t != "S5":
            made.add("candidate", t, 17, dict(q0=1.0))
    c = scoring.contrast(made.book(), "control", "candidate", "natural", "path", "energy", (17,))
    assert c["improvement"] is None and c["missing"] == c["undefined"] == ["S5"] and c["answered_only"]["improvement"] == 1.0  # not run yet: nothing is said before it is there
    r = made.add("candidate", "S5", 17, dict(q0=1.0), status="FAILED")
    for f in (run.folder(r) / "scores").iterdir():
        f.unlink()
    book = made.book("again")
    strict, _, failures = scoring.means(book, "candidate", "natural", "path", "energy", book.seeds("candidate", "natural"))
    assert failures == 1 and strict["S5"] is None
    c = scoring.contrast(book, "control", "candidate", "natural", "path", "energy", (17,))
    assert c["improvement"] is None and c["undefined"] == ["S5"] and c["failed_jobs"] == [["candidate", 17, "S5"]] and c["answered_only"]["improvement"] == 1.0


def test_a_query_that_a_circumstance_cannot_ask_is_no_failure(made):
    """Where nobody measured the present wear, no arm can be asked for a forecast from it."""
    for t in TOOLS:
        for arm, v in (("control", 2.0), ("candidate", 1.0)):
            r = made.add(arm, t, 17, dict(q0=v, q1=None), "anchored")
            f = run.folder(r) / "scores/anchored-path.json"
            d = json.loads(f.read_text(encoding="utf-8"))
            d["rows"][1]["failed"] = "NumericsError: " + scoring.UNASKED
            manifests.write_atomic(f, json.dumps(d))
    c = scoring.contrast(made.book(), "control", "candidate", "anchored", "path", "energy", (17,))
    assert c["improvement"] == 1.0 and c["undefined"] == [] and c["lost"] == dict(control=0, candidate=0, overlap=0, unasked=5)


def test_seeds_are_averaged_within_a_tool_and_an_incomplete_seed_is_not_used(made):
    for t in TOOLS:
        for s in (17, 29):
            made.add("control", t, s, dict(q0=3.0))
            if (t, s) != ("S5", 29):
                made.add("candidate", t, s, dict(q0=1.0 if s == 17 else 2.0))
    book = made.book()
    assert book.seeds("control", "natural") == [17, 29] and book.seeds("candidate", "natural") == [17] and scoring.shared_seeds(book, ("control", "candidate"), "natural") == (17,)
    made.add("candidate", "S5", 29, dict(q0=2.0))
    book = made.book("again")
    c = scoring.contrast(book, "control", "candidate", "natural", "path", "energy", scoring.shared_seeds(book, ("control", "candidate"), "natural"))
    assert c["improvement"] == pytest.approx(1.5) and c["seeds"] == [17, 29]


def test_questions_without_overlap_leave_the_matched_comparison_and_are_counted(made):
    for t in TOOLS:
        made.add("control", t, 17, dict(q0=1.0, q1=9.0), "matched", away=("q1",))
        made.add("candidate", t, 17, dict(q0=1.0, q1=0.0), "matched")
    book = made.book()
    c = scoring.contrast(book, "control", "candidate", "matched", "path", "energy", (17,))
    assert c["improvement"] == 0.0 and c["lost"]["overlap"] == 5 and c["queries"] == 5
    o = {r["arm"]: r for r in scoring.overlap(book, 17)}
    assert o["control"]["with_empty_strata"] == 5 and o["control"]["probability_lost"] == pytest.approx(0.1) and o["candidate"]["with_empty_strata"] == 0


def test_two_tools_are_no_comparison_and_holm_never_lowers_a_p_value(made):
    rng = np.random.default_rng(0)
    for i, t in enumerate(TOOLS):
        made.add("control", t, 17, dict(q0=5.0))
        for arm, gain in (("good", 1.0), ("noise", 0.0)):
            made.add(arm, t, 17, dict(q0=5.0 - gain + 0.1 * rng.normal()))
        if i < 2:
            made.add("short", t, 17, dict(q0=0.0))
    got = scoring.family(made.book(), [("control", "good"), ("control", "noise"), ("control", "short")], (("natural", "path", "energy"),))
    assert [c["candidate"] for c in got] == ["good", "noise", "short"] and all(c["holm_p"] >= c["sign_flip_p"] for c in got[:2])
    assert got[2]["improvement"] is None and got[2]["holm_p"] is None and set(got[2]["missing"]) >= set(TOOLS[2:])
    assert got[0]["sign_flip_p"] == pytest.approx(2 / 32) and got[0]["holm_p"] == pytest.approx(6 / 32)  # all five signs agree: the smallest value that five tools can give, three times for three pairs


def test_a_circumstance_is_compared_on_the_same_questions_and_names_what_was_left(made):
    for t in TOOLS:
        made.add("a43", t, 17, dict(q0=1.0, q1=1.0))
        made.add("a43", t, 17, dict(q0=1.5, q1=None), "outage-signal")
    line = scoring.circumstances_of(made.book(), "a43", [("outages", "outage-signal")], 17)[0]
    assert line["path energy"]["loss"] is None and line["path energy"]["undefined"] == list(TOOLS) and line["path energy"]["answered_only"]["loss"] == pytest.approx(0.5) and line["path energy"]["answered_only"]["worse"] == 5 and line["failed"] == 5 and line["forecasts"] == 10 and line["feeds"] == ["signal"]


def test_step16_keeps_both_original_endpoints():
    ref = scoring.historical_reference()
    assert ref["wear16"]["models"]["own speed"]["mae"] == pytest.approx(17.6, abs=0.1)
    assert ref["lifetime"]["models"]["own speed"]["mae"] == pytest.approx(370.72, abs=0.01)
    assert ref["wear16"]["unit"] == "um" and ref["lifetime"]["unit"] == "cutting_s"
    assert len(ref["lifetime"]["models"]["one speed"]["per_tool"]) == 10


def test_v31_rows_enter_as_the_arms_v31_and_v32(made):
    for t in TOOLS:
        made.add("a43", t, 17, dict(q0=1.0))
        made.add("full", t, 17, dict(q0=2.0), v4=False)
        made.add("no_memory", t, 17, dict(q0=2.0), v4=False)
    book = made.book()
    assert book.arms() == ["a43", "v31"] and scoring.contrast(book, "v31", "a43", "natural", "path", "energy", (17,))["improvement"] == 1.0


def test_an_arm_is_evaluated_only_when_every_planned_row_is_scored_and_the_pairs_stand_beside_it(made, monkeypatch):
    from types import SimpleNamespace
    from dataclasses import replace
    cfg = config.read(V4)
    cfg.full["seeds"] = [17]
    monkeypatch.setattr(run, "splits", lambda c: [SimpleNamespace(fold=f, predict=[SimpleNamespace(name="x/S1")]) for f in (0, 1)])

    def add(fold, **more):
        forecast = made.add("a43", "S1", 17, dict(q0=1.0), fold=fold, **more)
        audit = replace(forecast, stage="audit")
        made.rows.append(audit)
        manifests.set_status(run.folder(audit), "SUCCEEDED")

    add(0)
    state = lambda file, n: next((v["state"], v["pairs"]) for v in scoring.matrix(made.book(file), cfg, {"a43": {"audits": n, "passed": n}}) if v["arm"] == "a43")
    assert state("one", 1) == ("EMPIRICALLY_EVALUATED", "1/2")  # all that this list plans, and visibly half of the registered pairs
    add(1)
    assert state("both", 2) == ("EMPIRICALLY_EVALUATED", "2/2")
    late = manifests.RunRow("a", "forecast", "x", made.rows[0].scope, 43, "natural", "a43", {}, made.rows[0].inputs, (), made.rows[0].code)
    made.rows.append(late)
    assert state("planned", 2)[0] != "EMPIRICALLY_EVALUATED"  # a planned row without a score


def test_the_report_is_written_with_most_arms_missing_and_says_that_it_is_synthetic(made):
    c = config.fixture(config.read(V4))
    w = run.world(c.full["dataset"])
    split = [FitScope("development", tuple(a for a in w.assets if a != one), (one,)) for one in w.assets[:4]]
    for s in split:
        for arm, v in (("a43", 1.0), ("a41", 1.5)):
            r = manifests.RunRow("a", "forecast", "c", run.plain_scope(s), 17, "anchored", arm, inputs=dict(upstream="u"), code="0" * 40)
            made.rows.append(r)
            manifests.set_status(run.folder(r), "SUCCEEDED")
            manifests.write_atomic(run.folder(r) / "fit.json", json.dumps(dict(hardware=dict(gpu=None))))
            manifests.write_atomic(run.folder(r) / "scores/anchored-path.json", json.dumps(dict(rows=[dict(query_id="q0", scores=dict(energy=v, coordinates=3))])))
            manifests.write_atomic(run.folder(r) / "scores/anchored-support.json", json.dumps(dict(q0=dict(failed=False, tasks={}, used={}, roots=[], exposure=0.0, clock="known", overlap=None, wear=1.0))))
    r = manifests.RunRow("a", "joint", "c", run.plain_scope(split[0]), 17, "natural", "a42", inputs=dict(upstream="u"), code="0" * 40)
    made.rows.append(r)
    manifests.set_status(run.folder(r), "FAILED", reason="NumericsError: made up")
    made.book()
    page = scoring.report([made.root / "jobs.jsonl"], c, made.root / "report").read_text(encoding="utf-8")
    body = json.loads((made.root / "report/v4.json").read_text(encoding="utf-8"))
    state = {m["arm"]: m["state"] for m in body["matrix"]}
    assert page.index("## Known truth") < page.index("Gradient audits: 0 of 0") < page.index("## The main arm against")  # nothing about a tool is read before it
    assert "**SYNTHETIC" in page and "NumericsError: made up" in page and state["a43"] == "IMPLEMENTED" and state["a42"] == "FAILED" and state["diffusion"] == "PLANNED"
    assert len(state) == len(c.arms["arms"]) and body["main_family"][0]["control"] == "a41" and body["main_family"][0]["improvement"] == pytest.approx(0.5)
    # the support counts, by hand: a reading within a quarter of the horizon
    t = body["support"]["per_tool"]
    assert set(t) == {s.predict[0].name.split("/")[-1] for s in split} and body["support"]["complete"] <= min(sum(v[h] for v in t.values()) for h in ("200s", "400s", "800s"))
