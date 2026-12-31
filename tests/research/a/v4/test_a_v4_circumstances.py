"""What the main arm is told under other circumstances (III.2): the right recordings go, what was made from them goes too, and no length of a life is given away."""

import numpy as np
import pytest
from p14_common.contracts import ContractError
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research.scenarios import FEEDS
from wp12_research.v4 import circumstances as C


@pytest.fixture
def tool(small):
    asset = small.scope.predict[0]
    mine = [r for r in small.records.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    return asset, mine, [k for k in small.records.links if k.child in own], queries(mine, asset)


def seen(tool, name, n=-1):
    asset, mine, link, asked = tool
    c = C.circumstance(name, mine, asset)
    return c, visible_prefix(mine, link, asked[n], c.intervention, REGISTRY)


def test_an_outage_takes_the_feed_in_every_second_block_and_everything_made_from_it(tool, monkeypatch):
    monkeypatch.setattr(C.scenarios, "BLOCK", 3)
    _, whole = seen(tool, "natural")
    ends = np.array([q.exposure for q in tool[3]])
    for name, feeds in (("outage-signal", ("signal",)), ("outage-vision", ("vision",)), ("outage-everything", ("signal", "vision"))):
        _, left = seen(tool, name)
        of, there = {m for f in feeds for m in FEEDS[f]}, {r.event_id for r in left.records}
        gone = [r for r in whole.records if r.event_id not in there]
        assert gone
        block = lambda r: int(np.searchsorted(ends, r.acquisition.origin.end - 1e-6)) // 3
        lost = {r.event_id for r in gone if r.acquisition.modality in of}
        assert lost and all(block(r) % 2 == 1 for r in gone if r.event_id in lost) and all(block(r) % 2 == 0 for r in left.records if r.acquisition.modality in of)
        needs = {e: {k.parent for k in tool[2] if k.child == e and k.role in ("content", "condition")} for e in {r.event_id for r in whole.records}}  # a log is written only where the force was recorded
        assert all(r.event_id in lost or needs[r.event_id] & lost for r in gone)  # nothing else went
        assert not [r for r in left.records if set(r.acquisition.roots) & lost or needs[r.event_id] & lost]  # and no sentence tells what was lost, or that it was not


def test_a_corrupted_recording_takes_the_sentences_made_from_the_clean_one_with_it(tool):
    c, left = seen(tool, "noise-0")
    raw = {r.event_id for r in tool[1] if r.acquisition.modality in C.RAW}
    assert c.store == "noise-0" and not [r for r in left.records if r.event_id not in raw and raw & set(r.acquisition.roots)]
    clean = {r.event_id: r.acquisition.payload_digest for r in tool[1]}
    changed = [r for r in left.records if r.event_id in raw]
    assert changed and all(r.acquisition.payload_digest != clean[r.event_id] for r in changed)


def test_noise_has_the_ratio_that_its_name_says_and_is_the_same_every_time():
    x = np.stack([np.sin(np.arange(200_000) / 7), 30 * np.sin(np.arange(200_000) / 11)])
    for db in (20, 10, 0):
        y = C.corrupt_signal(x, f"noise-{db}", "e1")
        ratio = 10 * np.log10((x ** 2).mean(1) / ((y - x) ** 2).mean(1))
        assert np.allclose(ratio, db, atol=0.1) and np.array_equal(y, C.corrupt_signal(x, f"noise-{db}", "e1")) and not np.array_equal(y, C.corrupt_signal(x, f"noise-{db}", "e2"))
    assert np.allclose(C.corrupt_signal(x, "shift-10", "e1"), 1.1 * x)
    photo = np.random.default_rng(0).uniform(0.3, 0.6, (64, 64, 3))
    noisy = C.corrupt_photo(photo, "noise-10", "e1")
    assert noisy.min() >= 0 and noisy.max() <= 1 and 10 * np.log10(photo.var() / ((noisy - photo) ** 2).mean()) == pytest.approx(10, abs=0.3)


def test_names_that_nobody_defined_and_controls_without_a_counterpart_are_refused(small):
    for n in ("noise", "outage-text", "copies-twice", "late-2-arrival", "history-only", "independent-product", "exchanged-between"):
        with pytest.raises((ContractError, ValueError, KeyError)):
            C.check(n)
    for names in small.config.arms["interventions"].values():
        for n in names:
            assert C.check(n) == n


def test_a_jittered_clock_moves_the_present_by_the_same_factors_at_every_cutoff(tool, small):
    from wp12_research.observations import SOURCES, compile_events
    out = {}
    for n in (4, 6):
        c, prefix = seen(tool, "jitter-5", n)
        e = compile_events(prefix, SOURCES[small.up.data.dataset], small.store.quality)
        out[n] = C.altered(c, prefix, e, None)[0].s, e.s
    (a, a0), (b, b0) = out[4], out[6]
    k = int(np.argmin(np.abs(b0 - a0[-1])))
    assert not np.allclose(a, a0) and np.isclose(a[-1], b[k])  # what comes later changes no earlier clock
