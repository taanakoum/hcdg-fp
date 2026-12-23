"""Evidence ownership, late arrivals and outages (handbook sections 6 and 21)."""

import numpy as np
import pytest

from wp10_hcdg import contracts, dynamics
from wp10_hcdg import filter as flt
from wp10_hcdg.dynamics import Process
from wp10_hcdg.lineage import Factor, Ledger, Outage, Policy, Source, first_change
from wp10_hcdg.numerics import Transition, multivariate_t, student_t

POLICY = Policy((Source("vibration", ("vibration",)), Source("image", ("tool_photo",)), Source("report", ("text_tool",))))
PROCESS = Process(1.0, 0.1, 5.0)
GRID = dynamics.grid(1.0, spacing=1.0, top=150.0, rates=15)


def event(name, kind, modality, start, end, available, roots=None, order=0):
    return dict.fromkeys(contracts.EVENTS.names) | dict(
        event_id=name, dataset="synthetic", tool_id="synthetic/A", run_id=1, pass_id=name, covered_pass_ids=[name],
        kind=kind, modality=modality, origin_start=float(start), origin_end=float(end), exposure_unit="cutting_s",
        acquired_start=float(start), acquired_end=float(end), available_at=float(available), time_unit="s",
        release_order=order, release_event_id=name, availability_basis="wall clock", context_status="unknown",
        acquisition_quality="usable", root_ids=roots or [name], payload_digest=f"digest of {name}", version="1")


def pass_end(name, start, end, order):
    return dict(event(name, "pass_end", "clock", start, end, end, order=order), clock_quality="recorded",
                imputed_gap=0.0, payload_digest=None)


V1 = event("V1", "acquisition", "vibration", 8, 10, 11, order=1)
R1 = event("R1", "derived", "text_tool", 10, 10, 14, ["I1"], order=2)
I1 = event("I1", "acquisition", "tool_photo", 10, 10, 18, order=3)
V2 = event("V2", "acquisition", "vibration", 19, 20, 21, order=5)
TABLE = [pass_end("P1", 0, 10, 0), V1, R1, I1, pass_end("P2", 10, 20, 4), V2]
PARENTS = [dict(child_id="R1", parent_id="I1", role="content")]
READING = {"V1": 42.0, "I1": 47.0, "R1": 52.0, "V2": 55.0}
SCALE = {"vibration": 9.0, "image": 4.0, "report": 8.0}


def prior():
    p = np.exp(-0.5 * ((np.arange(15) - 7) / 3) ** 2)[:, None] * np.exp(-0.5 * ((GRID.wear - 40) / 8) ** 2)
    return p / p.sum()


class Tool:
    """A tool whose wall clock is its exposure, with one stored reading per event."""

    def __init__(self, outage=Outage(), readings=READING, events=TABLE, parents=PARENTS, policy=POLICY):
        self.events, self.readings, self.decoded = events, readings, []
        self.ledger = Ledger(policy, parents, outage)
        self.replay = flt.Replay(prior(), self.step, self.likelihood)
        self.pending = sorted(events, key=lambda e: e["available_at"])
        self.published, self.factors = {}, ()

    @staticmethod
    def step(a, b):
        return Transition((b - a) / 10 / PROCESS.kappa, PROCESS.kappa, GRID)

    def likelihood(self, factor):
        self.decoded.append(factor.events)
        value = np.mean([self.readings[e] for e in factor.events])
        return student_t(value - GRID.wear, SCALE[factor.source])[None]

    def at(self, cutoff, again=()):
        while self.pending and self.pending[0]["available_at"] <= cutoff:
            self.ledger.release(self.pending.pop(0))
        for e in again:
            self.ledger.release(e)
        self.trace = self.ledger.resolve()
        self.changed_from = first_change(self.factors, self.trace.factors)
        self.factors = self.trace.factors
        self.replay.update_to(sorted({f.origin for f in self.factors}), self.factors)
        self.published[cutoff] = self.replay.at(cutoff)
        return self.published[cutoff]

    def roots(self):
        return {(f.source, f.roots) for f in self.factors}


def fresh(cutoff, **kw):
    t = Tool(**kw)
    return t.at(cutoff)


@pytest.mark.parametrize("keep", [1, 2, 3])
def test_a_short_memory_gives_the_same_belief(keep):
    """Evidence older than the kept beliefs restarts the replay from the prior instead of being misplaced."""
    full, short = Tool(), Tool()
    short.replay.keep = keep
    steps = [([10], ()), ([10, 20], ("V1",)), ([10, 20, 30, 40], ("V1",)), ([10, 20, 30, 40], ("V1", "V2")),
             ([10, 20, 30, 40, 50], ("V2",)), ([10, 20, 30, 40, 50], ("V2", "I1")), ([10, 20, 30, 40, 50], ("I1",))]
    at = {"V1": 10, "I1": 10, "V2": 20}
    for nodes, names in steps:
        factors = [Factor(n, "image" if n == "I1" else "vibration", at[n], (n,), (n,)) for n in names]
        np.testing.assert_array_equal(short.replay.update_to(nodes, factors), full.replay.update_to(nodes, factors))
    assert short.replay.recomputed > full.replay.recomputed and short.replay.after[0] is None


def test_fixture_tables_follow_the_contract():
    contracts.check(TABLE, PARENTS)
    late = dict(I1, acquired_end=16.0)  # taken only after its own report arrived
    assert any("acquired after the child" in p for p in contracts.problems([late if e is I1 else e for e in TABLE], PARENTS))


def test_fixture_1_nothing_is_used_or_decoded_before_it_arrives():
    t = Tool()
    t.at(10)
    assert t.roots() == set() and t.decoded == []
    t.at(12)
    assert t.roots() == {("vibration", ("V1",))} and t.decoded == [("V1",)]


def test_fixture_2_the_image_replaces_its_report_from_its_origin():
    t = Tool()
    t.at(12)
    t.at(15)
    assert t.roots() == {("vibration", ("V1",)), ("report", ("I1",))}
    t.at(18)
    assert t.roots() == {("vibration", ("V1",)), ("image", ("I1",))}
    assert t.changed_from == 10.0
    assert t.trace.excluded == {"R1": "already counted through image"}


def test_fixture_3_incremental_equals_fresh_and_duplicates_change_nothing():
    t = Tool()
    at_15 = [t.at(c) for c in (10, 12, 15)][-1].copy()
    t.at(18)
    final = t.at(22).copy()
    assert np.array_equal(final, fresh(22))
    assert np.array_equal(final, t.at(22, again=[I1, I1, V1]))
    assert np.array_equal(at_15, t.published[15])  # what was published stays
    assert np.array_equal(at_15, fresh(15))


def test_fixture_4_a_camera_failure_differs_from_an_encoder_failure():
    never_taken = Tool(Outage(recordings=frozenset({"I1"})))
    not_encoded = Tool(Outage(feeds=frozenset({"I1"})))
    a, b = never_taken.at(22), not_encoded.at(22)
    assert never_taken.roots() == {("vibration", ("V1",)), ("vibration", ("V2",))}
    assert not_encoded.roots() == {("vibration", ("V1",)), ("report", ("I1",)), ("vibration", ("V2",))}
    assert not np.allclose(a, b)


def test_fixture_5_later_changes_never_reach_earlier_forecasts():
    base = Tool()
    before = [base.at(c).copy() for c in (12, 15)]
    changed = Tool(readings=READING | {"I1": 140.0, "V2": 5.0})
    assert all(np.array_equal(x, changed.at(c)) for x, c in zip(before, (12, 15)))
    # and one tool cannot affect another: a second tool running in between leaves the first unchanged
    a, b = Tool(), Tool(readings=dict.fromkeys(READING, 90.0))
    a.at(12), b.at(12), b.at(22)
    assert np.array_equal(a.at(22), fresh(22))


def test_order_at_equal_origin_does_not_matter():
    a, b = dict(V1, available_at=11.0), dict(I1, available_at=11.5)
    swapped = [dict(V1, available_at=11.5), dict(I1, available_at=11.0)]
    assert np.array_equal(fresh(22, events=[a, b, V2]), fresh(22, events=swapped + [V2]))


def test_replay_restarts_at_the_changed_origin_only():
    late = event("V0", "acquisition", "vibration", 3, 5, 21.5, order=6)
    t = Tool(events=TABLE + [late], readings=READING | {"V0": 40.0})
    t.at(18)
    n = t.replay.recomputed
    t.at(21)
    assert t.replay.recomputed == n + 1  # only the new node at 20
    t.at(22)
    assert t.changed_from == 5.0
    assert np.array_equal(t.published[22], fresh(22, events=TABLE + [late], readings=READING | {"V0": 40.0}))


def test_a_report_that_partly_overlaps_is_not_counted_twice():
    """One report describes V1 and an image that never arrives; V1 already counts, so the report cannot be split."""
    both = event("R2", "derived", "text_tool", 8, 10, 14, ["I1", "V1"], order=1)
    links = [dict(child_id="R2", parent_id=p, role="content") for p in ("I1", "V1")]
    t = Tool(Outage(feeds=frozenset({"I1"})), events=[V1, both, I1, V2], parents=links,
             readings=READING | {"R2": 60.0})
    assert np.array_equal(t.at(22), fresh(22, events=[V1, V2]))
    assert t.trace.excluded == {"R2": "already counted through vibration"}
    # once the raw vibration feed is lost too, the report is the only carrier of both recordings
    t = Tool(Outage(feeds=frozenset({"I1", "V1"})), events=[V1, both, I1, V2], parents=links,
             readings=READING | {"R2": 60.0})
    t.at(22)
    assert ("report", ("I1", "V1")) in t.roots()


def test_losing_a_reference_recording_removes_what_was_compared_with_it():
    ref = event("I0", "acquisition", "tool_photo", 5, 5, 6)
    rel = event("R3", "derived", "text_tool", 10, 10, 14, ["I0", "I1"])
    links = [dict(child_id="R3", parent_id="I1", role="content"), dict(child_id="R3", parent_id="I0", role="reference")]
    kw = dict(events=[ref, V1, rel], parents=links, readings=READING | {"I0": 38.0, "R3": 50.0})
    t = Tool(**kw)
    t.at(15)
    report = [f for f in t.factors if f.source == "report"][0]
    assert report.roots == ("I1",) and report.references == ("I0",)  # a reference is not new evidence
    t = Tool(Outage(recordings=frozenset({"I0"})), **kw)
    t.at(15)
    assert t.roots() == {("vibration", ("V1",))}


def test_unusable_recordings_are_excluded_with_a_reason():
    t = Tool(events=[dict(V1, acquisition_quality="unusable"), I1], parents=[])
    t.at(22)
    assert t.trace.excluded == {"V1": "failed its quality check"} and t.roots() == {("image", ("I1",))}


def test_counting_one_recording_twice_would_be_overconfident():
    """What the ledger prevents: the section 23 example, prior N(50, 20^2) and one reading 70 +- 10."""
    w = np.arange(0, 200, 0.5)
    p = np.exp(-0.5 * ((w - 50) / 20) ** 2)[None]
    log = -0.5 * ((70 - w) / 10) ** 2
    g = dynamics.Grid(0.5, 199.5, (1.0,))
    once, _ = flt.update(p / p.sum(), log[None])
    twice, _ = flt.update(once, log[None])
    a, b = flt.moments(once, g), flt.moments(twice, g)
    assert (a["wear"], a["wear_sd"]) == pytest.approx((66.0, 8.9443), abs=0.01)
    assert (b["wear"], b["wear_sd"]) == pytest.approx((67.778, 6.6667), abs=0.01)


def test_a_joint_factor_replaces_its_parts_and_is_not_multiplied_with_them():
    """Correlated readings: conditional updating equals the joint density; adding a marginal on top does not."""
    cov = np.array([[36.0, 20.0], [20.0, 25.0]])
    e = np.stack([55.0 - GRID.wear, 60.0 - GRID.wear], axis=1)
    joint, first = multivariate_t(e, cov), student_t(e[:, 0], 6.0)
    base = prior()
    at_once, _ = flt.update(base, joint[None])
    in_turn, _ = flt.update(flt.update(base, first[None])[0], (joint - first)[None])
    assert np.allclose(at_once, in_turn, atol=1e-13)
    wrong, _ = flt.update(at_once, first[None])
    assert abs(wrong - at_once).max() > 1e-4
