"""Step 2: exposure adds up, and later data cannot change earlier events."""

import copy
import json

import pytest

from scripts import audit_clock, build_events
from wp10_hcdg.adapters import source


@pytest.fixture(scope="module")
def sources():
    return build_events.load()


def test_exposure_is_the_sum_of_durations_and_marked_gaps(sources):
    events, _ = build_events.build(*sources)
    total = {}
    for r in events:
        if r["kind"] == "pass_end":
            t = r["tool_id"]
            total[t] = total.get(t, 0.0) + r["imputed_gap"] + r["origin_end"] - r["origin_start"]
            assert total[t] == pytest.approx(r["origin_end"], abs=1e-4)
    assert len(total) == 10


@pytest.mark.parametrize("cut", [7, 8, 41, 60])  # after a pass end and after an inspection; early and late
def test_changing_the_future_leaves_earlier_events_identical(sources, cut):
    inputs, slots, index, photo_sha = copy.deepcopy(sources)
    before = build_events.build(*sources)
    seen = {}
    for r in inputs:
        n = seen[r["tool"]] = seen.get(r["tool"], -1) + 1
        if n <= cut:
            continue
        rid = r["event_id"].split("/")[0]
        r["tau_s"] += 1000
        if r["kind"] == "pass_end":
            r["dt_s"] += 500
            slots[rid]["duration_s"] += 7
            if r["source_hash"]:
                r["source_hash"] = index[rid]["hash"] = "changed " + rid
                index[rid]["start_sample"] += 1
        else:
            for part, ext in build_events.PHOTOS.items():
                photo_sha[f"{part}/{rid}.{ext}"] = f"changed {part} {rid}"
    after = build_events.build(inputs, slots, index, photo_sha)

    def visible(tables):
        early = [r for r in tables[0] if r["release_order"] <= cut]
        ids = {r["event_id"] for r in early}
        return early, [p for p in tables[1] if p["child_id"] in ids]

    assert visible(before) == visible(after)
    assert before != after


def test_one_tool_cannot_change_another(sources):
    inputs, *rest = sources
    full = build_events.build(inputs, *rest)[0]
    alone = build_events.build([r for r in inputs if r["tool"] == "T7"], *rest)[0]
    assert alone == [r for r in full if r["tool_id"] == "nonastreda/T7"]


def test_overlay_extends_the_original_release_without_changing_it(sources):
    """WP01 stops at the first photo labelled 'dulled', which would reveal the outcome through the length."""
    overlay = {r["event_id"]: r for r in sources[0]}
    original = source.release_file("non-gap-v1/inputs.json")
    assert len(original) == 616 and len(overlay) == 1024
    assert all(overlay[r["event_id"]] == r for r in original)


def test_stored_clock_audit_matches_a_fresh_run(sources):
    assert json.loads(audit_clock.OUT.read_text(encoding="utf-8")) == audit_clock.audit(build_events.build(*sources)[0])
