"""The shared layer against the code and data of steps 1 to 16. Equivalence is checked, not assumed."""

import numpy as np
import pytest

from p14_common import adapters
from p14_common.contracts import Availability, ContractError, HiddenAccess, check_records
from p14_common.labels import inference, training_targets
from p14_common.replay import Intervention, queries, visible_prefix
from p14_common.splits import asset
from wp10_hcdg import contracts, lineage, train
from wp10_hcdg.adapters import baselines, source

RECORDS, LINKS = adapters.nonastreda()
REG = adapters.NONASTREDA
RAW_FIRST = lineage.Policy(tuple(lineage.Source(m, (m,)) for m in ("force", "chip_photo", "work_photo", "tool_photo", "text_force", "text_chip", "text_work")))
raw_data = pytest.mark.skipif(not (source.raw_root() / "forces_xyz_raw.mat").exists(), reason="raw Nonastreda files are not on this machine")
other_data = pytest.mark.skipif(not (adapters.raw_other() / "matwi/labels.csv").exists(), reason="MATWI and NASA are not on this machine")


def mine(tool):
    a = asset(tool)
    return [r for r in RECORDS if r.acquisition.asset == a], [k for k in LINKS if k.child.startswith(tool + "R")], a


def test_every_event_is_carried_over():
    assert len(RECORDS) == 3920 and len(LINKS) == 5482 and check_records(RECORDS, LINKS) == []
    from collections import Counter
    assert Counter(r.acquisition.modality for r in RECORDS) == dict(clock=512, force=378, tool_photo=512, chip_photo=512, work_photo=512, text_force=378, text_clock=378, text_chip=369, text_work=369)
    old = {r["event_id"]: r for r in contracts.read(source.ROOT / "data/events/events.parquet", contracts.EVENTS)}
    for r in RECORDS:
        a, o = r.acquisition, old[r.event_id]
        assert (a.origin.start, a.origin.end, r.release.order, a.payload_digest, a.pass_id) == (o["origin_start"], o["origin_end"], o["release_order"], o["payload_digest"], o["pass_id"])
        assert set(a.roots) <= set(o["root_ids"])


def test_queries_are_the_pass_ends_in_order():
    for t in ("nonastreda/T1", "nonastreda/T10"):
        q = queries(RECORDS, asset(t))
        assert ([v.query_id for v in q], [v.exposure for v in q]) == train.pass_ends(t)
    assert len(queries(RECORDS)) == 512


@pytest.mark.parametrize("tool", ["nonastreda/T1", "nonastreda/T10"])
@pytest.mark.parametrize("lost", [(), ("force",), ("chip_photo", "work_photo")])
def test_the_same_evidence_counts_as_in_the_ledger_of_step_8(tool, lost):
    records, links, a = mine(tool)
    feeds = frozenset(r.event_id for r in records if r.acquisition.modality in lost)
    events, parents = train.tool_events(tool)
    for q in queries(records, a)[::5]:
        ledger = lineage.Ledger(RAW_FIRST, parents, lineage.Outage(feeds=feeds))
        for e in events:
            if e["release_order"] <= q.order:
                ledger.release(e)
        p = visible_prefix(records, links, q, Intervention("lost", lost=feeds), REG)
        assert {e for f in ledger.resolve().factors for e in f.events} == {e for e, _, _ in p.lineage.used}
        assert {f.origin for f in ledger.resolve().factors} == {s for s, _ in p.groups}


def test_first_query_of_t1_sees_neither_force_nor_photo():
    records, links, a = mine("nonastreda/T1")
    p = visible_prefix(records, links, queries(records, a)[0], None, REG)
    assert p.event_ids == {"nonastreda/T1R2B1/end"} and p.active == ()
    s = dict(p.lineage.sources)
    assert s["force"] == Availability.NEVER_ACQUIRED and s["vibration"] == Availability.STRUCTURALLY_ABSENT


def test_the_clock_sentence_is_never_evidence():
    records, links, a = mine("nonastreda/T2")
    lost = Intervention("lost", lost=frozenset(r.event_id for r in records if r.acquisition.view == "raw"))
    p = visible_prefix(records, links, queries(records, a)[-1], lost, REG)
    kinds = {r.acquisition.modality for r in p.active}
    assert kinds == {"text_force", "text_chip", "text_work"}
    assert "states_the_clock" in dict(p.lineage.excluded).values()


def test_clause_texts_are_the_registered_ones():
    texts = adapters.clause_texts()
    by = {r.event_id: r.acquisition for r in RECORDS}
    assert len(texts) == 378 + 369 + 369
    for name in ("force", "chip", "work"):  # the digest in the event table is one of the recipe, so the texts are matched by pass
        with np.load(source.ROOT / f"data/features/log_{name}.npz") as f:
            described = {str(r).rsplit("/", 1)[0] + f"/log_{name}": (str(i).split("/")[1], str(t)) for r, i, t in zip(f["released"], f["ids"], f["text"])}
        assert len(described) == sum(a.modality == f"text_{name}" for a in by.values())
        assert all(texts[e] == t and by[e].covered_pass_ids[-1] == p for e, (p, t) in described.items())
    assert not [t for t in texts.values() if "cumulative" in t.lower()]


@pytest.mark.parametrize("role, n", [("outer", 10), ("inner", 90), ("registered_inner", 40)])
def test_splits_are_the_historical_ones(role, n):
    s = adapters.scopes(role)
    old = train.splits("outer" if role == "outer" else "inner", registered_only=role == "registered_inner")
    assert len(s) == n and [(v.fold, tuple(a.key for a in v.fit), v.predict[0].key) for v in s] == [(o.fold, o.fit, o.predict) for o in old]
    assert all(len(v.sealed) == (role != "outer") for v in s)


def test_labels_come_in_scope_and_not_during_inference():
    s, labels = adapters.scopes("inner")[0], adapters.nonastreda_labels()
    ids = [q.query_id for q in queries(RECORDS, s.fit[0])]
    t = training_targets(s, ids, labels)
    assert list(t.value) == train.series(s.fit[0].key)["grade"]
    for a in (*s.predict, *s.sealed):
        with pytest.raises(HiddenAccess):
            training_targets(s, [q.query_id for q in queries(RECORDS, a)], labels)
    with inference(), pytest.raises(HiddenAccess):
        labels.outcomes(s, "raw_wear")
    rul = labels.outcomes(s, "retrospective_rul", "power-110")
    assert len({o.asset for o in rul}) == 8 and all(o.value > 0 for o in rul)


def test_the_historical_scorer_reproduces_the_stored_inner_result():
    """526 s for the stored WP09 forecasts on the 40 registered inner comparisons, as in step 4. No outer outcome is read."""
    f = baselines.stored("A1rwWF")
    r = adapters.historical_scores(f)
    assert len(f) == 40 and r["mae"] == pytest.approx(526, abs=0.5)
    with inference(), pytest.raises(HiddenAccess):
        adapters.historical_scores(f)


@raw_data
def test_raw_payloads_match_their_digests():
    store = adapters.NonastredaPayloads(RECORDS)
    x = store["nonastreda/T1R2B2/force"]
    assert x.shape == (3, 96643 - 817) and np.isfinite(x).all()
    image = adapters.open_photo(store["nonastreda/T1R2B1/tool_photo"])
    assert image.ndim == 3 and image.shape[2] == 3 and 0 <= image.min() < image.max() <= 1
    assert "RMS" in store["nonastreda/T1R2B2/log_force"]
    old = train.features._stored("force")[1]
    from wp10_hcdg.adapters import hmm
    axis, _ = hmm.module("wp02.features").physical_features(x[:, -8192:].T, np.arange(8192) / 1000, 1000.0)
    assert np.allclose(axis, old["axis"][list(old["ids"]).index("nonastreda/T1R2B2/force")])


@other_data
def test_matwi_photos_follow_the_clock_and_not_their_own_counter():
    rows, orphans = adapters.matwi_rows()
    records, links = adapters.matwi()
    assert check_records(records, links) == [] and not orphans
    assert len({(r[0], r[1]) for r in rows}) == len(rows) == 1700
    by = {}
    for tool, name, _, sources in rows:
        for _, seen in sources.get("tool_photo", ()):
            assert seen >= sources["force"][0][1]  # never before the pass it is dated at
        by.setdefault(tool, []).append(sources["force"][0][1])
    assert all(v == sorted(v) for v in by.values())


@other_data
def test_other_data_sets_have_their_own_absences():
    for name, absent, present in (("matwi", "chip_photo", "tool_photo"), ("nasa", "tool_photo", "current")):
        records, links = adapters.records_of(name)
        reg = adapters.REGISTRIES[name]
        assert check_records(records, links) == []
        a = records[0].acquisition.asset
        p = visible_prefix(records, links, queries(records, a)[6], None, reg)
        s = dict(p.lineage.sources)
        assert s[absent] == Availability.STRUCTURALLY_ABSENT and s[present] == Availability.CONSUMED
        assert all(v == "duplicate_of:" + v.split(":")[1] for e, v in p.lineage.excluded if e.endswith("/text"))
        text = next(r for r in p.records if r.event_id.endswith("P" + p.query.query_id.split("/P")[1].split("/")[0] + "/text"))
        lost = Intervention("lost", lost=frozenset(r.event_id for r in records if r.acquisition.view == "raw"))
        assert text.event_id in {e for e, _, _ in visible_prefix(records, links, p.query, lost, reg).lineage.used}


def test_signal_functions_are_the_audited_ones():
    from wp11_fleet import signals
    rng, fs = np.random.default_rng(0), 1000.0
    x = np.concatenate([0.01 * rng.normal(size=(3000, 3)), rng.normal(size=(9000, 3)), 0.01 * rng.normal(size=(3000, 3))])
    roles = dict(load=(0, 1), thrust=(2,))
    assert np.array_equal(adapters.describe_signal(x, fs, roles), signals.describe(x, fs, roles), equal_nan=True)
    f = adapters.common_frames(x, fs)
    assert np.array_equal(f, signals.frames(x, fs)) and f.shape == (16, 3, 512)
    with pytest.raises(ContractError, match="cannot carry"):
        adapters.common_frames(x, 250.0)
