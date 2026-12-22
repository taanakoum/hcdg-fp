"""Step 2: the evidence tables are sound, contain no labels, and the checks catch each kind of damage."""

import copy
import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import pytest

from scripts import build_events
from wp10_hcdg import contracts
from wp10_hcdg.adapters import hmm, outcomes, source


@pytest.fixture(scope="module")
def sources():
    return build_events.load()


@pytest.fixture(scope="module")
def built(sources):
    return build_events.build(*sources)


@pytest.fixture
def two_tools(built):
    """T1 and T2 only, copied, so a test may damage them."""
    keep = {"nonastreda/T1", "nonastreda/T2"}
    events = [copy.deepcopy(r) for r in built[0] if r["tool_id"] in keep]
    ids = {r["event_id"] for r in events}
    return events, [dict(p) for p in built[1] if p["child_id"] in ids]


def row(events, event_id):
    return next(r for r in events if r["event_id"] == "nonastreda/" + event_id)


def test_real_tables_follow_every_rule(built):
    contracts.check(*built)


def test_stored_tables_match_a_fresh_build(built):
    assert contracts.read(build_events.OUT / "events.parquet", contracts.EVENTS) == built[0]
    assert contracts.read(build_events.OUT / "parents.parquet", contracts.PARENTS) == built[1]
    for name, rows in outcomes.build_store().items():
        assert outcomes.read_store(name) == rows


def test_counts_match_the_audited_data(built):
    count = {m: sum(r["modality"] == m for r in built[0]) for m in ("clock", "force", "tool_photo", "chip_photo")}
    assert count == dict(clock=512, force=378, tool_photo=512, chip_photo=512)
    assert sum(r["clock_quality"] == "copied" for r in built[0]) == 134
    assert {r["pass_id"]: round(r["imputed_gap"]) for r in built[0] if r["imputed_gap"]} \
        == {"T2R11B1": 385, "T4R10B1": 1541}


# --- each kind of damage is reported ---------------------------------------------------------------------------------

def damage_duplicate_id(ev, pa):
    ev.append(dict(ev[5]))


def damage_duplicate_link(ev, pa):
    pa.append(dict(pa[0]))


def damage_duplicate_recording(ev, pa):
    row(ev, "T1R4B1/force")["payload_digest"] = row(ev, "T1R3B1/force")["payload_digest"]


def damage_orphan(ev, pa):
    pa[0]["parent_id"] = "nonastreda/T1R99B1/force"


def damage_cycle(ev, pa):
    a, b = row(ev, "T1R3B1/log_force"), row(ev, "T1R3B1/log_clock")
    pa += [dict(child_id=x["event_id"], parent_id=y["event_id"], role="reference") for x, y in ((a, b), (b, a))]


def damage_other_tool(ev, pa):
    pa.append(dict(child_id="nonastreda/T2R3B1/log_force", parent_id="nonastreda/T1R2B2/force", role="reference"))


def damage_late_parent(ev, pa):
    pa.append(dict(child_id="nonastreda/T1R3B1/log_chip", parent_id="nonastreda/T1R5B1/chip_photo", role="reference"))


def damage_same_pass_photo(ev, pa):
    """The mistake the log generator avoids: describing the photo that is released after this pass."""
    for p in pa:
        if p["child_id"] == "nonastreda/T1R3B1/log_chip" and p["role"] == "content":
            p["parent_id"] = "nonastreda/T1R3B1/chip_photo"


def damage_roots(ev, pa):
    row(ev, "T1R3B1/log_force")["root_ids"] = ["nonastreda/T1R3B1/log_force"]


def damage_report_date(ev, pa):
    r = row(ev, "T1R3B1/log_chip")
    r["origin_start"] = r["origin_end"] = row(ev, "T1R3B1/end")["origin_end"]


def damage_reversed_origin(ev, pa):
    r = row(ev, "T1R3B1/force")
    r["origin_start"], r["origin_end"] = r["origin_end"], r["origin_start"]


def damage_infinite_origin(ev, pa):
    row(ev, "T1R3B1/tool_photo")["origin_end"] = float("inf")


def damage_future_evidence(ev, pa):
    row(ev, "T1R3B1/tool_photo")["origin_end"] += 50


def damage_overlapping_passes(ev, pa):
    row(ev, "T1R3B1/end")["origin_start"] -= 50


def damage_zero_pass(ev, pa):
    r = row(ev, "T1R3B1/end")
    r["origin_start"] = r["origin_end"]


def damage_exposure_unit(ev, pa):
    ev[0]["exposure_unit"] = "cutting_min"


def damage_time_unit(ev, pa):
    ev[0] |= dict(acquired_start=0.0, acquired_end=1.0, available_at=2.0, time_unit="fortnight")


def damage_missing_time_unit(ev, pa):
    ev[0] |= dict(acquired_start=0.0, acquired_end=1.0, available_at=2.0)


def damage_available_too_early(ev, pa):
    ev[0] |= dict(acquired_start=0.0, acquired_end=5.0, available_at=2.0, time_unit="s")


def damage_wall_clock_order(ev, pa):
    ev[0] |= dict(acquired_start=0.0, acquired_end=1.0, available_at=9.0, time_unit="s")
    ev[-1] |= dict(tool_id=ev[0]["tool_id"], acquired_start=0.0, acquired_end=1.0, available_at=2.0, time_unit="s")


def damage_modality(ev, pa):
    row(ev, "T1R3B1/tool_photo")["modality"] = "wear"


def damage_no_digest(ev, pa):
    row(ev, "T1R3B1/tool_photo")["payload_digest"] = None


def damage_no_parent(ev, pa):
    pa[:] = [p for p in pa if p["child_id"] != "nonastreda/T1R3B1/log_force"]
    row(ev, "T1R3B1/log_force")["root_ids"] = ["nonastreda/T1R3B1/log_force"]


EXPECTED = dict(
    duplicate_id="duplicate event ID", duplicate_link="duplicate parent link",
    duplicate_recording="payload stored as two acquisitions", orphan="orphan link", cycle="cycle",
    other_tool="another tool", late_parent="released after the child", same_pass_photo="released after the child",
    roots="root_ids", report_date="not dated at the evidence", reversed_origin="impossible origin",
    infinite_origin="impossible origin", future_evidence="is released at exposure",
    overlapping_passes="before the previous pass ended", zero_pass="positive duration",
    exposure_unit="unknown exposure_unit", time_unit="unknown time_unit", missing_time_unit="unknown time_unit",
    available_too_early="impossible times", wall_clock_order="contradicts the wall clock",
    modality="does not fit kind", no_digest="no payload digest", no_parent="without a content parent")


@pytest.mark.parametrize("kind", EXPECTED)
def test_damage_is_reported(two_tools, kind):
    contracts.check(*two_tools)
    globals()["damage_" + kind](*two_tools)
    with pytest.raises(contracts.ContractError, match=re.escape(EXPECTED[kind])):
        contracts.check(*two_tools)


# --- labels stay out -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["wear_um", "rul_s", "eligible", "endpoint_s", "label"])
def test_tables_have_no_place_for_a_label(two_tools, label):
    two_tools[0][0][label] = 1.0
    with pytest.raises(contracts.ContractError, match=label):
        contracts.check(*two_tools)


def test_events_are_built_without_opening_any_label_file(built):
    """Rebuild in a process that refuses to open label files, and confirm the refusal itself works."""
    code = """
import hashlib, json, re, sys
LABELS = re.compile(r"(wear|targets[^/]*|labels|labels_reg)[.](json|csv|npz)$|data/outcomes/")
def hook(event, args):
    if event == "open" and isinstance(args[0], str) and LABELS.search(args[0].replace("\\\\", "/")):
        raise PermissionError("label file opened: " + args[0])
sys.addaudithook(hook)
from scripts import build_events
from wp10_hcdg.adapters import hmm, outcomes, source
print(hashlib.sha256(json.dumps(build_events.build(*build_events.load())).encode()).hexdigest())
for attempt in (outcomes.wear, outcomes.build_store, lambda: open(source.raw_root() / "labels.csv"),
                lambda: open(outcomes.STORE / "wear.parquet")):
    try:
        attempt()
    except PermissionError:
        continue
    sys.exit("the guard did not work")
"""
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=source.ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == hashlib.sha256(json.dumps(built).encode()).hexdigest()


def test_outcomes_join_to_events_on_the_same_clock(built):
    exposure = {r["event_id"]: r["origin_end"] for r in built[0]}
    store = {n: outcomes.read_store(n) for n in ("wear", "endpoints", "targets")}
    assert {n: len(v) for n, v in store.items()} == dict(wear=512, endpoints=60, targets=512)
    for r in store["wear"] + store["targets"]:
        assert exposure[r["event_id"]] == pytest.approx(r["exposure_s"], abs=1e-6)
    end = {r["tool_id"]: r["endpoint_s"] for r in store["endpoints"] if r["registered"]}
    assert len(end) == 10 and sum(r["eligible"] for r in store["targets"]) == 357
    for r in store["targets"]:
        if r["eligible"]:
            assert r["rul_s"] == pytest.approx(end[r["tool_id"]] - r["exposure_s"], abs=1e-6)


# --- provenance matches what the log generator really does -----------------------------------------------------------

@pytest.mark.parametrize("tool", ["T1", "T4"])  # T1 starts at run 2; T4 has the longest gap
def test_declared_parents_are_exactly_what_changes_each_clause(sources, built, tool):
    """Change one photo, force sentence or clock value at a time and see which clauses of the real log change."""
    tool_logs = hmm.module("wp09.maintenance_log").tool_logs
    inputs = [r for r in sources[0] if r["tool"] == tool]
    rids = [r["event_id"][:-4] for r in inputs if r["kind"] == "pass_end"]
    rng = np.random.default_rng(0)
    photos = {r: rng.uniform(0.3, 0.6, 7) for r in rids}
    force = {r["event_id"]: f"Measured {r['event_id']}." for r in inputs if r["kind"] == "pass_end" and r["source_hash"]}
    marks = dict(log_force="Measured ", log_clock="Maintenance log:", log_chip="Chips from", log_work="Workpiece surface")

    def clauses(inputs, force, photos):
        out = {}
        for e, text in tool_logs(inputs, force, photos).items():
            at = sorted((text.index(m), n) for n, m in marks.items() if m in text)
            for (i, n), (j, _) in zip(at, at[1:] + [(len(text), "")]):
                out[f"nonastreda/{e[:-4]}/{n}"] = text[i:j].strip()
        return out

    base = clauses(inputs, force, photos)
    seen = set()

    def record(parent, *args):
        changed = clauses(*args)
        assert changed.keys() == base.keys()
        seen.update((c, f"nonastreda/{parent}") for c in base if base[c] != changed[c])

    for rid in rids:
        for part, cols in (("chip", slice(0, 4)), ("work", slice(4, 7))):
            for value in (0.001, 0.999):  # both directions, so a median over the first passes must move
                new = photos[rid].copy()
                new[cols] = value
                record(f"{rid}/{part}_photo", inputs, force, photos | {rid: new})
        if f"{rid}/end" in force:
            record(f"{rid}/force", inputs, force | {f"{rid}/end": "Measured otherwise."}, photos)
        record(f"{rid}/end", [r | dict(tau_s=r["tau_s"] + 10) if r["event_id"] == f"{rid}/end" else r for r in inputs],
               force, photos)
    ids = {r["event_id"] for r in built[0] if r["tool_id"] == f"nonastreda/{tool}"}
    assert base.keys() == {e for e in ids if "/log_" in e}
    declared = {(p["child_id"], p["parent_id"]) for p in built[1] if p["child_id"] in ids and p["role"] != "condition"}
    # At the second pass the only photo is compared with itself, so the workpiece sentence always says "unchanged".
    itself = (f"nonastreda/{rids[1]}/log_work", f"nonastreda/{rids[0]}/work_photo")
    assert declared - seen == {itself} and seen <= declared
    assert base[itself[0]].count("unchanged") == 3
    # a condition parent decides only whether the clause exists
    gone = clauses(inputs, {e: t for e, t in force.items() if e != f"{rids[5]}/end"}, photos)
    assert base.keys() - gone.keys() == {p["child_id"] for p in built[1] if p["parent_id"] == f"nonastreda/{rids[5]}/force"}
