"""What a forecast can see. Every test changes something it must not depend on, or something it must."""

import dataclasses

import numpy as np
import pytest

from p14_common.api import predict
from p14_common.contracts import Availability, ContractError, HiddenAccess, Quality, Record
from p14_common.lineage import Ancestry, conceal
from p14_common.manifests import stream
from p14_common.replay import ForecastLog, Intervention, first_change, queries, replay, visible_prefix
from p14_common.splits import FitScope
from p14_common.synthetic import REGISTRY, cohort
from p14_common.testing import fit

C = cohort("positive")
T = C.assets[0]
Q = queries(C.records, T)


def see(k, records=C.records, links=C.links, intervention=None):
    return visible_prefix(records, links, Q[k], intervention, REGISTRY)


def change(event, **acquisition):
    return [Record(dataclasses.replace(r.acquisition, **acquisition), r.release) if r.event_id == event else r for r in C.records]


def used(p):
    return {e for e, _, _ in p.lineage.used}


def why(p, event):
    return dict(p.lineage.excluded).get(event)


def test_nothing_after_the_cutoff_matters():
    for k in (0, 4, 9):
        before = see(k)
        future = {r.event_id for r in C.records if r.acquisition.asset == T and r.release.order > Q[k].order}
        records = [Record(dataclasses.replace(r.acquisition, payload_digest="changed", quality=Quality(False, True), device="other") if r.event_id in future and
                          r.acquisition.view != "clock" else r.acquisition, r.release) for r in C.records]
        after = see(k, records)
        assert after.digest == before.digest and after.lineage == before.lineage
        cut = [r for r in C.records if r.event_id not in future]
        links = [v for v in C.links if v.child not in future and v.parent not in future]
        assert see(k, cut, links).lineage == before.lineage and see(k, cut, links).digest == before.digest


def test_an_inspection_at_the_same_exposure_comes_after_the_forecast():
    """The photo of pass k is dated at the very exposure of query k and must not be seen by it."""
    p = see(1)
    photo = next(r for r in C.records if r.event_id == f"{T.name}/P2/photo")
    assert photo.acquisition.origin.end == Q[1].exposure
    assert photo.event_id not in p.event_ids and photo.event_id in see(2).event_ids
    assert f"{T.name}/P2/force" in used(p)


def test_a_missing_first_force_is_not_replaced_by_the_first_photo():
    p = see(0)
    assert p.active == () and p.event_ids == {f"{T.name}/P1/end"}
    s = dict(p.lineage.sources)
    assert s["force"] == s["tool_photo"] == Availability.NEVER_ACQUIRED and s["vibration"] == Availability.STRUCTURALLY_ABSENT


def test_states_of_a_source_are_told_apart():
    a = Availability
    assert dict(see(1).lineage.sources)["force"] == a.CONSUMED
    assert dict(see(6).lineage.sources)["tool_photo"] == a.CONSUMED  # that of pass 5; the late one of pass 6 is not due yet
    assert dict(see(8).lineage.sources)["tool_photo"] == a.DELIVERED_UNUSABLE  # pass 8 failed its quality check
    assert dict(see(5, intervention=Intervention("lost", lost=frozenset({f"{T.name}/P6/force"}))).lineage.sources)["force"] == a.ACQUIRED_WITHHELD
    assert dict(see(5, intervention=Intervention.without(C.records, {"force"})).lineage.sources)["force"] == a.NEVER_ACQUIRED


def test_a_clause_never_repeats_its_source_and_stands_in_when_the_source_is_lost():
    p, force, text = see(6), f"{T.name}/P7/force", f"{T.name}/P7/log_force"
    assert force in used(p) and why(p, text) == f"duplicate_of:{force}"
    lost = see(6, intervention=Intervention("lost", lost=frozenset({force})))
    assert text in used(lost) and why(lost, force) == "delivery_lost"
    never = see(6, intervention=Intervention("never", never=frozenset({force})))
    assert text not in never.event_ids and why(never, text) == "ancestor_never_acquired"
    assert why(p, f"{T.name}/P7/log_clock") == "states_the_clock"


def test_duplicated_text_changes_nothing():
    text = next(r for r in C.records if r.event_id == f"{T.name}/P7/log_force")
    twin = Record(dataclasses.replace(text.acquisition, event_id=text.event_id + "-again"), dataclasses.replace(text.release, event_id=text.event_id + "-again"))
    links = [*C.links, dataclasses.replace(next(v for v in C.links if v.child == text.event_id), child=twin.event_id)]
    p = see(6, [*C.records, twin], links)
    assert used(p) == used(see(6)) and p.groups == see(6).groups


def test_a_second_delivery_of_the_same_recording_counts_once():
    f = next(r for r in C.records if r.event_id == f"{T.name}/P5/force")
    twin = Record(dataclasses.replace(f.acquisition, event_id="again", roots=("again",)), dataclasses.replace(f.release, event_id="again", order=f.release.order + 2))
    p = see(6, [*C.records, twin])
    assert used(p) == used(see(6)) and why(p, "again") == f"delivered_before_as:{f.event_id}"


def test_a_hidden_recording_takes_descendants_references_and_conditions_along():
    first = f"{T.name}/P1/photo"
    p = see(9, intervention=Intervention("never", never=frozenset({first})))
    gone = {k.child for k in C.links if k.parent == first}
    assert gone and not gone & p.event_ids
    assert all(first not in v for v in p.references.values())
    _, links, why_ = conceal(C.records, C.links, {f"{T.name}/P9/force"})
    assert why_[f"{T.name}/P9/log_photo"] == "ancestor_never_acquired"  # it could only be written because the force existed
    assert not [k for k in links if f"{T.name}/P9/force" in (k.child, k.parent)]
    with pytest.raises(ContractError, match="unknown event"):
        conceal(C.records, C.links, {"nobody"})


def test_a_change_of_a_later_reference_leaves_earlier_forecasts_alone():
    target = f"{T.name}/P8/photo"
    links = [*C.links, dataclasses.replace(C.links[0], child=f"{T.name}/P10/log_photo", parent=target, role="reference")]
    records = change(target, payload_digest="changed")
    for k in range(7):
        assert see(k, records, links).digest == see(k).digest


def test_a_late_photo_is_dated_at_its_origin_and_changes_only_later_forecasts():
    late = f"{T.name}/P6/photo"
    assert late not in see(7).event_ids and late in used(see(8))
    assert first_change(see(7), see(8)) == Q[5].exposure
    assert dict((e, s) for e, _, s in see(8).lineage.used)[late] == Q[5].exposure


def test_delay_is_counted_in_pass_ends():
    photo = f"{T.name}/P2/photo"
    for n in (0, 1, 3):
        d = Intervention("late", late=((photo, n),))
        assert photo not in see(1 + n, intervention=d).event_ids and photo in see(2 + n, intervention=d).event_ids
        if n:
            assert why(see(1 + n, intervention=d), photo) == "delivery_late"
    never = Intervention("late", late=((f"{T.name}/P{len(Q) - 1}/photo", 5),))
    assert f"{T.name}/P{len(Q) - 1}/photo" not in see(len(Q) - 1, intervention=never).event_ids


def test_a_replacement_supersedes_its_payload_from_its_delivery_on():
    old, new = f"{T.name}/P7/photo", f"{T.name}/P7/photo-2"
    assert old in used(see(7)) and new not in see(7).event_ids
    p = see(9)
    assert new in used(p) and why(p, old) == f"replaced_by:{new}"
    assert first_change(see(8), p) == Q[6].exposure


def test_a_report_about_a_replaced_payload_is_dropped():
    lost = Intervention("lost", lost=frozenset({f"{T.name}/P7/photo-2"}))
    text = f"{T.name}/P8/log_photo"
    assert why(see(9), text) == "made_from_replaced_payload"
    assert why(see(9, intervention=lost), text).startswith("duplicate_of")


def test_a_corrupted_payload_changes_the_information_from_its_release_on():
    e = f"{T.name}/P5/force"
    d = Intervention("corrupted", replaced=((e, "noisy"),))
    assert see(3, intervention=d).digest == see(3).digest
    assert see(4, intervention=d).digest != see(4).digest and first_change(see(4), see(4, intervention=d)) == Q[4].exposure


def test_all_absent_and_stale_evidence():
    nothing = Intervention.without(C.records, {"force", "tool_photo"})
    assert all(see(k, intervention=nothing).active == () for k in range(len(Q)))
    old = Intervention("stale", never=frozenset(r.event_id for r in C.records if r.acquisition.view == "raw" and r.acquisition.origin.end > Q[2].exposure))
    p = see(10, intervention=old)
    assert p.active and max(r.acquisition.origin.end for r in p.active) == Q[2].exposure  # the photo of pass 3 is the last thing known


def test_a_shared_recording_is_known_only_when_its_last_pass_ends():
    shared = f"{T.name}/P4/force"
    assert shared not in see(2).event_ids and shared in used(see(3))
    r = next(r for r in C.records if r.event_id == shared)
    assert r.acquisition.covered_pass_ids == ("P3", "P4") and r.acquisition.origin.start == Q[1].exposure


def test_a_device_change_is_visible_but_not_interpreted():
    records = change(f"{T.name}/P5/force", device="spindle-2")
    p = see(4, records)
    assert [r.acquisition.device for r in p.active if r.event_id == f"{T.name}/P5/force"] == ["spindle-2"]
    assert used(p) == used(see(4)) and see(3, records).digest == see(3).digest


def test_payloads_are_reachable_only_when_visible():
    p = see(4)
    assert p.payload(C.payloads, f"{T.name}/P5/force").shape[0] == 3
    for hidden in (f"{T.name}/P5/photo", f"{T.name}/P9/force", f"{C.assets[1].name}/P1/photo"):
        with pytest.raises(HiddenAccess):
            p.payload(C.payloads, hidden)


def test_an_unregistered_source_and_a_missing_registry_are_errors():
    with pytest.raises(ContractError, match="not registered"):
        see(5, change(f"{T.name}/P5/force", modality="temperature"))
    with pytest.raises(ContractError, match="registry"):
        visible_prefix(C.records, C.links, Q[0])


def test_a_clause_that_mixes_recordings_is_refused():
    e = f"{T.name}/P7/log_force"
    lost = Intervention("lost", lost=frozenset({f"{T.name}/P7/force"}))
    assert why(see(6, change(e, roots=("a", "b")), intervention=lost), e) == "clause_mixes_origins"


def test_incremental_replay_equals_a_fresh_run_and_goes_back_no_further_than_needed():
    def step(state, group, prefix):
        s, records = group
        return state + (s, *(r.acquisition.payload_digest for r in records))
    prefixes = [see(k) for k in range(len(Q))]
    out = list(replay(prefixes, (), step, lambda s, p: s))
    assert [v for v, _ in out] == [next(replay([p], (), step, lambda s, p: s))[0] for p in prefixes]
    redone = [n for _, n in out]
    assert max(redone[:8]) <= 2 and 2 <= redone[8] <= 4  # the late photo of pass 6 goes back three passes
    assert [v for v, _ in replay(prefixes, (), step, lambda s, p: s, keep=1)] == [v for v, _ in out]


def test_issued_forecasts_stay_as_they_are():
    model = fit(C, FitScope("development", tuple(a for a in C.assets if a != T), (T,)), True)
    log = ForecastLog()
    make = lambda k, i=None: predict(see(k, intervention=i), model, "natural", stream(17, query=Q[k].query_id))
    for k in range(8):
        log.issue(make(k))
    with pytest.raises(ContractError, match="issued already"):
        log.issue(make(3))
    again = make(3)
    assert np.array_equal(next(p for p in log if p.query_id == Q[3].query_id).arrays["change"], again.arrays["change"])


def test_ancestry_keeps_roles_apart():
    a = Ancestry(C.links)
    e = f"{T.name}/P5/log_photo"
    assert a.roots(e) == {f"{T.name}/P4/photo"} and a.roots(e, "reference") == {f"{T.name}/P1/photo"}
    assert e in a.descendants({f"{T.name}/P5/force"}) and e in a.descendants({f"{T.name}/P1/photo"})
