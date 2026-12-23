"""Real tools through the ledger: replay, delays, outages and the future (handbook sections 6, 7 and 21)."""

import numpy as np
import pytest

from wp10_hcdg import dynamics, train
from wp10_hcdg.dynamics import Process
from wp10_hcdg.heads import Spec
from wp10_hcdg.lineage import Outage

WORK = Spec("chip+work", (("chip_work", 0),))
PHOTO = Spec("photo", (("photo", 16),))
LOG = Spec("log work", (("log_work", 0),))
SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")
TOOL = SPLIT.predict


@pytest.fixture(scope="module")
def engine():
    return train.Forecaster(Process(1.5, 0.4, 6.0), spacing=2.0)


@pytest.fixture(scope="module")
def prior(engine):
    x = np.log(engine.grid.rate * dynamics.clock(dynamics.S_REF, 1.5))
    p = np.exp(-0.5 * ((x - np.log(90)) / 0.4) ** 2)[:, None] * np.exp(-0.5 * ((engine.grid.wear - 28) / 5) ** 2)
    return dynamics.Prior(p / p.sum(), 0.0)


@pytest.fixture(scope="module")
def fitted():
    return {s.name: train.fit_head(s, SPLIT.fit) for s in (WORK, PHOTO, LOG)}


def online(engine, prior, fitted, *names, **kw):
    run = train.Online(engine, prior, [fitted[n] for n in names], TOOL, **kw)
    return run.run(), run


def equal(a, b, upto=None):
    return all(np.array_equal(np.asarray(a[k])[:upto], np.asarray(b[k])[:upto]) for k in a)


def ids(modality):
    return [e["event_id"] for e in train.tool_events(TOOL)[0] if e["modality"] == modality]


def fresh(engine, prior, fitted, names, k, **kw):
    """Forecast k from a run that never updated before: one replay over the evidence released by then."""
    run = train.Online(engine, prior, [fitted[n] for n in names], TOOL, **kw)
    update, last = run.replay.update_to, []
    run.replay.update_to = lambda nodes, factors: last.append((nodes, factors)) or run.replay.prior
    run.run()
    p = update(*last[k])
    return engine.table(p.reshape(-1, *p.shape[-2:]).sum(axis=0), run.exposure[k], train.BIN_EDGES)


def test_event_by_event_equals_the_batch_filter(engine, prior, fitted):
    head = fitted["chip+work"]
    batch = engine(prior, TOOL, after=train.evidence(head, TOOL, engine.grid.wear), scenarios=head.calibration.weights)
    assert equal(batch, online(engine, prior, fitted, "chip+work")[0])


def test_no_evidence_equals_exposure_only(engine, prior, fitted):
    everything = Outage(recordings=frozenset(ids("chip_photo") + ids("work_photo")))
    f, run = online(engine, prior, fitted, "chip+work", outage=everything)
    assert all(not t.factors for t in run.trace)
    assert np.allclose(f["survival"], engine(prior, TOOL)["survival"], atol=1e-12)


def test_a_photo_changes_only_forecasts_made_after_it(engine, prior, fitted, monkeypatch):
    base, _ = online(engine, prior, fitted, "chip+work")
    original = train.head_rows

    def changed(spec, tool, store=None):
        blocks, *rest = original(spec, tool, store)
        blocks = [b.copy() for b in blocks]
        if tool == TOOL:
            blocks[0][20:] = blocks[0][20:] * 1.3 + 1  # every photo from pass 20 on
        return blocks, *rest
    monkeypatch.setattr(train, "head_rows", changed)
    after, _ = online(engine, prior, fitted, "chip+work")
    assert equal(base, after, 21) and not equal(base, after, 22)


@pytest.mark.parametrize("names", [("chip+work",), ("chip+work", "photo")])
def test_delayed_photos_replay_equals_a_fresh_run(engine, prior, fitted, names):
    late = {e: 1 + i % 5 for i, e in enumerate(ids("work_photo") + ids("tool_photo")) if i % 2}
    f, run = online(engine, prior, fitted, *names, delay=late)
    for k in (9, 23, len(run.names) - 1):
        assert np.array_equal(f["survival"][k], fresh(engine, prior, fitted, names, k, delay=late))
    # once everything has arrived the belief is the one without delays, given the same evidence
    on_time, prompt = online(engine, prior, fitted, *names)
    settled = [k for k in range(len(run.trace)) if run.trace[k].factors == prompt.trace[k].factors]
    assert settled and all(np.array_equal(f["survival"][k], on_time["survival"][k]) for k in settled)


def test_the_log_speaks_only_when_the_photo_feed_is_lost(engine, prior, fitted):
    clean, _ = online(engine, prior, fitted, "chip+work")
    f, run = online(engine, prior, fitted, "chip+work", "log work")
    assert all(x.source == "chip+work" for x in run.trace[-1].factors)
    assert np.allclose(f["survival"], clean["survival"], atol=1e-12)  # a silent second sensor changes nothing
    lost = frozenset(ids("work_photo")[10:20])
    feed, a = online(engine, prior, fitted, "chip+work", "log work", outage=Outage(feeds=lost))
    camera, b = online(engine, prior, fitted, "chip+work", "log work", outage=Outage(recordings=lost))
    assert {x.source for x in a.trace[-1].factors} == {"chip+work", "log work"}
    assert {x.source for x in b.trace[-1].factors} == {"chip+work"}
    assert not np.allclose(feed["survival"][25], camera["survival"][25])
    # losing the first photos for good also removes the clauses that were compared with them
    early = Outage(recordings=frozenset(ids("work_photo")[:1]))
    assert not [x for x in online(engine, prior, fitted, "log work", outage=early)[1].trace[-1].factors]


def test_every_unused_event_has_a_reason(engine, prior, fitted):
    _, run = online(engine, prior, fitted, "chip+work", "log work")
    released = {e["event_id"] for e in train.tool_events(TOOL)[0] if e["kind"] != "pass_end"}
    t = run.trace[-1]
    used = {e for f in t.factors for e in f.events}
    last = {e["event_id"] for e in train.tool_events(TOOL)[0] if e["release_order"] > max(
        x["release_order"] for x in train.tool_events(TOOL)[0] if x["kind"] == "pass_end")}
    assert used | set(t.excluded) == released - last and not used & set(t.excluded)


def test_the_belief_is_a_probability(engine, prior, fitted):
    run = train.Online(engine, prior, [fitted["chip+work"], fitted["photo"]], TOOL)
    run.replay.keep = None  # look at every belief, not only the latest ones
    run.run()
    assert len(run.replay.after) == len(run.exposure)
    for p in run.replay.before + run.replay.after:
        assert p.min() >= 0 and p.sum() == pytest.approx(1, abs=1e-9)


def first_use(run, event_id):
    return next((k for k, t in enumerate(run.trace) if any(event_id in f.events for f in t.factors)), None)


def test_when_delayed_evidence_first_counts(engine, prior, fitted):
    photo = f"{TOOL}R3B2/work_photo"
    taken = train.pass_ends(TOOL)[0].index(f"{TOOL}R3B2/end")
    for d in (0, 1, 3):
        _, run = online(engine, prior, fitted, "chip+work", delay={photo: d} if d else None)
        assert first_use(run, photo) == taken + 1 + d  # a photo never reaches the forecast of its own pass
    clause = ids("text_work")[8]
    written = train.pass_ends(TOOL)[0].index(clause.replace("log_work", "end"))
    for d in (0, 2):
        _, run = online(engine, prior, fitted, "log work", delay={clause: d} if d else None)
        assert first_use(run, clause) == written + d  # a log entry is there when its pass ends


FORCE = Spec("force", (("force_abs", 0),))


@pytest.fixture(scope="module")
def life():
    return train.fit_life(FORCE, SPLIT.fit)


def force_events(passes):
    ends = [e.rsplit("/", 1)[0] for e in train.pass_ends(TOOL)[0]]
    return frozenset(e["event_id"] for e in train.tool_events(TOOL)[0]
                     if e["modality"] == "force" and e["event_id"].rsplit("/", 1)[0] in {ends[k] for k in passes})


def test_life_evidence_event_by_event_equals_the_batch_result(engine, prior, fitted, life):
    base, _ = online(engine, prior, fitted, "chip+work")
    f, run = online(engine, prior, fitted, "chip+work", life=life)
    batch = train.add_life(base, SPLIT.fit, TOOL, FORCE)
    np.testing.assert_allclose(f["survival"], batch["survival"], atol=1e-12)
    np.testing.assert_allclose(f["mean"], batch["mean"], atol=1e-6)
    assert not equal(base, f)
    assert {x.source for x in run.trace[-1].factors} == {"chip+work", "life"}


def test_without_any_force_the_life_evidence_is_silent(engine, prior, fitted, life):
    base, _ = online(engine, prior, fitted, "chip+work")
    every = force_events(range(len(base["events"])))
    for outage in (Outage(recordings=every), Outage(feeds=every)):
        f, _ = online(engine, prior, fitted, "chip+work", life=life, outage=outage)
        assert equal(base, f)


def test_lost_or_late_force_changes_only_the_forecasts_it_would_have_reached(engine, prior, fitted, life):
    f, _ = online(engine, prior, fitted, "chip+work", life=life)
    passes = [k for k in range(len(f["events"])) if force_events([k])]
    k = passes[8]
    lost, _ = online(engine, prior, fitted, "chip+work", life=life, outage=Outage(recordings=force_events([k])))
    assert equal(f, lost, k) and not equal(f, lost, k + 1)
    late, _ = online(engine, prior, fitted, "chip+work", life=life, delay=dict.fromkeys(force_events([k]), 3))
    assert equal(f, late, k) and equal(lost, late, k + 3) and not equal(lost, late, k + 4)
    np.testing.assert_array_equal(late["survival"][k + 3:], f["survival"][k + 3:])


def test_one_recording_cannot_be_wear_and_life_evidence(engine, prior, fitted, life):
    wear = train.fit_head(Spec("force wear", (("force_abs", 0),)), SPLIT.fit)
    with pytest.raises(ValueError, match="cannot count"):
        train.Online(engine, prior, [wear], TOOL, life=life)
