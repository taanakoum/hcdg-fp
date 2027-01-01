"""What a query may see, the eight views of a reveal, and tensors that equal exact reruns."""

import dataclasses

import numpy as np
import pytest
import torch

from wp13_evidence import common, history, synthetic, views


def test_fast_sights_equal_the_event_tables(world):
    for a in world.cohort.assets:
        t = history.Timeline(world.cohort, a)
        for n in range(len(t.queries)):
            assert t.sight(n).events == t.exact(n).events


def test_the_order_of_questions_does_not_matter():
    """Regression (first pilot on real tools): asking for the last query first left a cut history behind, and the next question crashed"""
    c = synthetic.cohort("task", awkward=False, assets=2, passes=6)
    for a in c.assets:
        n = len(history.Timeline(c, a).queries)
        for order in ([n - 1, 0, n - 1, 2], [1, n - 1, 0], range(n)):
            t = history.Timeline(c, a)
            assert t._simple()
            for i in order:
                now, exact = t.sight(i), t.exact(i)
                assert now.events == exact.events and now.query_id == exact.query_id
                for e in t.sight(n - 1).events:
                    if e.group <= i:
                        assert now.prefix.payload(c.payloads, e.event_id) is c.payloads[e.event_id]
                    else:
                        with pytest.raises(common.contracts.HiddenAccess):
                            now.prefix.payload(c.payloads, e.event_id)


def test_a_clause_that_comes_before_its_late_photo(world):
    """Regression: the clause of the late photo speaks for it until the photo itself arrives; a prefix cut out of the last query would miss that"""
    found = False
    for a in world.cohort.assets:
        t = history.Timeline(world.cohort, a)
        for n in range(len(t.queries)):
            words = [e for e in t.sight(n).events if e.modality == "text"]
            found |= bool(words)
            for e in words:
                assert not any(set(e.roots) == {o.event_id} for o in t.sight(n).events)
    assert found, "the fixture has no late photo any more"
    assert not history.Timeline(world.cohort, world.cohort.assets[0])._simple()
    assert history.Timeline(synthetic.cohort("task", awkward=False, assets=2, passes=6), common.splits.asset("synthetic/W1"))._simple()


def test_eight_views_equal_a_replay_without_the_recordings(world):
    for a in world.cohort.assets[:3]:
        t = history.Timeline(world.cohort, a)
        for n in range(len(t.queries)):
            r = views.reveal(t, n)
            for s in range(views.MASKS):
                if r.valid(s):
                    e = views.exact(t, n, s)
                    assert tuple(x.event_id for x in e.fresh) == r.members[s]
                    assert tuple(x for x in e.events if x.group < n) == r.common


def test_removing_a_recording_removes_what_was_derived_from_it(world):
    a = world.cohort.assets[0]
    t = history.Timeline(world.cohort, a, derived="all")
    for n in range(len(t.queries)):
        r = views.reveal(t, n)
        roots = {e.event_id: set(e.roots) for e in r.fresh}
        for s in range(views.MASKS):
            if r.members[s] is not None:
                gone = {x for e in r.fresh if e.source is not None and not s >> e.source & 1 for x in e.roots}
                assert not any(roots[m] & gone for m in r.members[s])


def test_an_invalid_mask_never_gives_a_contrast(world):
    t = history.Timeline(world.cohort, world.cohort.assets[0])
    r = views.reveal(t, 0)  # the first force recording is missing
    assert not r.present & 1
    assert all(not r.edge(e) for e in views.EDGES if e[2] & 1)
    assert all(not r.face(f) for f in views.FACES if f[5] & 1)


def test_scenarios_do_what_their_names_say(world):
    c, a = world.cohort, world.cohort.assets[1]
    rng = np.random.default_rng(0)
    seen = {}
    for _ in range(200):
        name, i, variants, log = history.draw(c, a, rng)
        seen[name] = seen.get(name, 0) + 1
        t = history.Timeline(c, a, i, variants=variants)
        last = t.sight(len(t.queries) - 1)
        ids = {e.event_id for e in last.events}
        assert not ids & (set(i.never) | set(i.lost))
        if name == "corruption":
            assert all(e.variant == log["variant"] for e in last.events if e.event_id in variants)
    assert set(seen) == set(history.SCENARIOS) and abs(seen["natural"] / 200 - 0.5) < 0.12


def test_a_lost_feed_leaves_the_clause_and_a_missing_recording_does_not(world):
    c, a = world.cohort, world.cohort.assets[2]
    i, _ = history.tested(c, a, "feed_without_0")
    feed = history.Timeline(c, a, i)
    i, _ = history.tested(c, a, "history_without_0")
    never = history.Timeline(c, a, i)
    n = len(feed.queries) - 1
    speaks = [e for e in feed.sight(n).events if e.modality == "text" and any("/force" in r for r in e.roots)]
    assert speaks and not any("/force" in r for e in never.sight(n).events for r in e.roots)


def test_batched_views_equal_independent_passes(world, fitted_plain):
    """One packed batch with eight masks gives the numbers of a separate replay and forward pass for every query and mask"""
    model, study = fitted_plain, world.study
    a = world.cohort.assets[0]
    t = study.timeline(a)
    numbers = [1, 3, 5, 6]
    reveals = study.reveals(a, numbers)
    with torch.no_grad():
        batch = study.pack(reveals)
        out = model(batch, torch.arange(8).expand(len(batch), -1))
        for i, n in enumerate(numbers):
            for s in range(8):
                if not reveals[i].valid(s):
                    continue
                alone = views.exact(t, n, s)
                r = views.Reveal(alone, reveals[i].present & s, (tuple(e.event_id for e in alone.fresh),) + (None,) * 7, None, n)
                one = model(study.pack([r]))
                for k in out.params:
                    assert torch.allclose(out.params[k][i, s], one.params[k][0, 0], atol=2e-5), (n, s, k)


def test_the_first_reveal_does_not_set_the_clock_of_its_own_events():
    """Regression: elapsed time counted from the earliest delivery of the whole row, so at the first query a concealed source moved the clock of the others"""
    from b_small import World
    w = World("task", assets=2, passes=4, validation=0, awkward=False)
    a = w.cohort.assets[0]
    r, t = w.study.reveals(a, [0, 2]), w.study.timeline(a)
    batch, found = w.study.pack(r), 0
    for v, n in zip(r, (0, 2)):
        for s in range(1, 8):
            if v.valid(s):
                one = w.study.pack([views.Reveal(views.exact(t, n, s), s, (None,) * 8, None, n)])
                for i, ids in enumerate(one.event_ids):
                    j = batch.event_ids.index(ids)
                    assert torch.equal(one.ev_time[i], batch.ev_time[j]) and torch.equal(one.ev_known[i], batch.ev_known[j]) and torch.equal(one.ev_meta[i], batch.ev_meta[j])
                    found += 1
    assert found > 8 and batch.ev_known[:, 1].any() and len({e.wall[1] for e in r[0].fresh}) > 1


def test_what_the_utility_network_reads_equals_independent_passes(world, fitted_plain):
    """q, e and h(S) of every mask from one batch, against a replay in which the concealed recordings were never made"""
    from wp13_evidence import train
    model, study, a = train.arm(fitted_plain, 17, "v3").eval(), world.study, world.cohort.assets[0]
    t, numbers = study.timeline(a), [3, 5, 6]
    reveals = study.reveals(a, numbers)

    def inputs(batch):
        p = model.plan("synthetic")
        context = model.backbone(batch)
        return context, model.evidence(batch, context, model.queries(batch, context, p.asks), p)
    with torch.no_grad():
        batch = study.pack(reveals)
        assert batch.ev_known[:, 1:].any(), "the fixture lost its wall clock"
        _, x = inputs(batch)
        for i, n in enumerate(numbers):
            for s in range(7):
                if not reveals[i].valid(s):
                    continue
                alone = views.exact(t, n, s)
                r = views.Reveal(alone, reveals[i].present & s, (tuple(e.event_id for e in alone.fresh),) + (None,) * 7, None, n)
                one = study.pack([r])
                context, y = inputs(one)
                h = model.backbone.summary(context, one.q_row, one.q_group + 1)[0]
                assert torch.allclose(x.h[i, s], h, atol=2e-5), (n, s)
                assert torch.allclose(x.q[i], y.q[0], atol=2e-5) and torch.equal(batch.q_time[i], one.q_time[0]) and torch.equal(batch.q_context[i], one.q_context[0])
                for m in range(3):
                    if s >> m & 1:
                        assert torch.allclose(x.e[i, m], y.e[0, m], atol=2e-5)


def test_the_last_view_is_everything_that_arrived(world, fitted_plain):
    study, a = world.study, world.cohort.assets[3]
    batch = study.pack(study.reveals(a))
    with torch.no_grad():
        out = fitted_plain(batch, torch.tensor([[-1, *range(8)]]).expand(len(batch), -1))
    for i, r in enumerate(study.reveals(a)):
        for k in out.params:
            assert torch.allclose(out.params[k][i, 0], out.params[k][i, 1 + r.present], atol=1e-5)


@pytest.mark.parametrize("what", ["payloads", "labels"])
def test_the_future_cannot_change_an_earlier_forecast(world, fitted_plain, what):
    """Later recordings and every label are replaced by nonsense; forecasts up to the fourth query stay bit-identical"""
    from wp13_evidence import study as study_module
    c, a = world.cohort, world.cohort.assets[0]
    t = world.study.timeline(a)
    order, changed = t.queries[3].order, {}
    if what == "payloads":
        for r in c.by_asset[a]:
            if r.release.order > order and r.event_id in c.payloads:
                p = c.payloads[r.event_id]
                changed[r.event_id] = dataclasses.replace(p, values="Mutated 9.99 V." if p.kind == "text" else p.values[..., ::-1].copy())
        assert changed
        other = dataclasses.replace(c, payloads=c.payloads.with_changes(changed))
    else:
        def load(kind, definition):
            raise AssertionError("a forecast read a label")
        other = dataclasses.replace(c, load=load)
    s = study_module.Study({"synthetic": other}, world.scope, world.readers, validation=world.study.validation, fitted=world.study.fitted)
    with torch.no_grad(), common.labels.inference():
        x, y = (fitted_plain(v.pack(v.reveals(a, [0, 1, 2, 3]))) for v in (world.study, s))
    for k in x.params:
        assert torch.equal(x.params[k], y.params[k])


def test_an_unusable_channel_reaches_neither_the_values_nor_the_quality(tmp_path):
    """Regression: NASA stores up to 1e34 in channels marked unusable, and one dead MATWI channel made a whole recording look clipped"""
    from wp13_evidence import data
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1, 2, 2, 64)).astype(np.float32)
    x[0, :, 1] = 1e34
    row = lambda valid: data._row("signal", np.ones(8), np.ones(8, bool), file="signals", row=0, columns=[0, 1], rate=250.0, starts=[0.0, 1.0], channels=["current", "sound_level"], valid=valid)
    data._write(tmp_path / "d", dict(signals=x), dict(some=row([True, False]), none=row([False, False]), all=row([True, True])), {})
    s = data.Prepared(tmp_path / "d")
    alone = data.signal_quality(x[0][:, :1])
    assert (s["some"].values[:, 0] == x[0][:, 0]).all() and not s["some"].values[:, 1].any() and not s["none"].values.any() and (s["all"].values == x[0]).all()
    assert (s["some"].quality[1:] == alone[0][1:]).all() and (s["some"].known == alone[1]).all() and s["some"].quality[0] == 0.5
    assert s["none"].quality[0] == 0 and s["none"].known.sum() == 1 and s["all"].quality[1] == 1


def test_a_prepared_recording_is_opened_once_and_nobody_can_change_it(tmp_path, monkeypatch):
    """Every batch used to read, judge and fingerprint its recordings again. What is kept has to be safe: read-only, and a changed copy gets a fingerprint of its own"""
    from wp13_evidence import data, encoders
    x = np.random.default_rng(0).normal(size=(1, 2, 2, 64)).astype(np.float32)
    signal = data._row("signal", np.ones(8), np.ones(8, bool), file="signals", row=0, columns=[0, 1], rate=250.0, starts=[0.0, 1.0], channels=["current", "sound_level"], valid=[True, True])
    data._write(tmp_path / "d", dict(signals=x), dict(a=signal, b=data._row("text", np.ones(8), np.ones(8, bool), text="Feed 2 mm.")), {})
    s, opened = data.Prepared(tmp_path / "d"), []
    plain, digest = s._read, encoders._content_digest
    monkeypatch.setattr(s, "_read", lambda e: opened.append(e) or plain(e))
    monkeypatch.setattr(encoders, "_content_digest", lambda p: opened.append("digest") or digest(p))
    first = s["a"]
    assert s["a"] is first and s["b"] is s["b"] and opened == ["a", "b"]
    name = encoders.content_digest(first)
    assert encoders.content_digest(first) == name == digest(first) and opened == ["a", "b", "digest"]
    for v in (first.values, first.quality, first.known, first.starts, first.valid):
        with pytest.raises(ValueError, match="read-only"):
            v[0] = 0
    other = dataclasses.replace(first, values=first.values * 2)
    assert encoders.content_digest(other) == digest(other) != name
    changed = s.with_changes({"a": other})
    assert changed["a"] is other and changed["b"] is s["b"] and s["a"] is first


def test_a_batch_still_asks_the_prefix_for_what_a_query_may_not_see(world):
    """The recordings of a batch are looked up by the list of what each query sees; a later one is refused as before"""
    t = world.study.timeline(world.cohort.assets[0])
    early, late = t.sight(0), t.sight(len(t.queries) - 1)
    hidden = next(e for e in late.events if e.event_id not in early.prefix.event_ids)
    assert {e.event_id for e in early.events} <= early.prefix.event_ids < late.prefix.event_ids
    with pytest.raises(common.contracts.HiddenAccess):
        early.prefix.payload(world.cohort.payloads, hidden.event_id)
    from wp13_evidence import packing
    first = views.reveal(t, 0)
    wrong = dataclasses.replace(first, sight=dataclasses.replace(early, events=(*early.events, hidden)))
    with pytest.raises(common.contracts.HiddenAccess):
        packing.pack([wrong], {world.cohort.dataset: world.cohort}, world.readers, world.study.fitted)


def test_the_scales_ask_each_asset_once_and_learn_from_training_assets_only(world, monkeypatch):
    from wp13_evidence import packing
    c, asked = dataclasses.replace(world.cohort), []
    meta = packing.raw_meta
    monkeypatch.setattr(packing, "raw_meta", lambda e, p: asked.append(e.event_id) or meta(e, p))
    one = packing.fit_transform(world.scope, [c])
    once = len(asked)
    assert once == len(set(asked)) and set(c.raw_facts) == {a for a in world.scope.fit if a in c.by_asset}  # no test asset was opened
    two = packing.fit_transform(world.scope, [c])
    assert len(asked) == once and repr(one) == repr(two)
    smaller = dataclasses.replace(world.scope, fit=world.scope.fit[1:])
    fresh = packing.fit_transform(smaller, [dataclasses.replace(world.cohort)])
    assert repr(packing.fit_transform(smaller, [c])) == repr(fresh) != repr(one)  # what is kept says nothing about which assets were used


def test_outages_at_the_same_time_and_in_blocks(world):
    """`_01`: neither source has ever recorded. A block: n groups with the source, n without, and nothing else is touched"""
    c, a = world.cohort, world.cohort.assets[1]
    raw = [r for r in c.by_asset[a] if r.acquisition.view == "raw"]
    of = lambda r: history.registry.source_of(c.dataset, r.acquisition.modality)
    for name, gone in (("history_without_01", {0, 1}), ("history_without_12", {1, 2}), ("history_without_012", {0, 1, 2}), ("history_without_2", {2})):
        assert history.TESTED.fullmatch(name)
        i, _ = history.tested(c, a, name)
        assert i.never == {r.event_id for r in raw if of(r) in gone} and not i.lost and i.name == name
    i, _ = history.tested(c, a, "feed_without_02")
    assert i.lost == {r.event_id for r in raw if of(r) in (0, 2)} and not i.never
    whole, broken = history.Timeline(c, a), history.Timeline(c, a, history.tested(c, a, "block_0_2")[0])
    n = len(whole.queries) - 1
    left = {e.event_id for e in broken.sight(n).events}
    for e in whole.sight(n).events:
        assert (e.event_id in left) == (e.source != 0 or e.group // 2 % 2 == 0), e
    empty = history.Timeline(c, a, history.tested(c, a, "history_without_012")[0])
    assert not empty.sight(n).events
    for name in ("history_without_", "history_without_21", "history_without_3", "block_0", "block__2", "block_0_0", "jitter_0", "jitter_100"):
        assert not history.TESTED.fullmatch(name), name


def test_a_wrong_clock_changes_stamps_and_nothing_else(world):
    c, a = world.cohort, world.cohort.assets[1]
    assert history.TESTED.fullmatch("jitter_50")
    i, variants = history.tested(c, a, "jitter_50")
    right, wrong = history.Timeline(c, a), history.Timeline(c, a, i, variants=variants)
    n = len(right.queries) - 1
    at = [q.exposure * history.registry.SECONDS[q.unit] for q in right.queries]
    step = np.median(np.diff(at))
    x, y = ({e.event_id: e for e in t.sight(n).events} for t in (right, wrong))
    assert x.keys() == y.keys() and not variants
    moved = [y[k].exposure - x[k].exposure for k in x]
    assert max(abs(v) for v in moved) <= 0.5 * step + 1e-9 and sum(v != 0 for v in moved) > len(moved) / 4
    for k in x:
        assert dataclasses.replace(y[k], exposure=x[k].exposure, wall=x[k].wall) == x[k] and y[k].exposure <= y[k].released + 1e-9
    again = {e.event_id: e.exposure for e in history.Timeline(c, a, i).sight(n).events}
    assert again == {k: e.exposure for k, e in y.items()}  # the same error in every process
    assert [q.exposure for q in wrong.queries] == [q.exposure for q in right.queries]


def test_a_timeline_without_text_has_no_stand_in_for_a_lost_feed(world):
    c, a = world.cohort, world.cohort.assets[2]
    i, _ = history.tested(c, a, "feed_without_0")
    said, silent = history.Timeline(c, a, i), history.Timeline(c, a, i, derived="none")
    n = len(said.queries) - 1
    assert any(e.modality == "text" for e in said.sight(n).events)
    assert silent.sight(n).events == tuple(e for e in said.sight(n).events if e.modality != "text") == silent.exact(n).events
    for k in range(n + 1):
        r = views.reveal(silent, k)
        assert not r.present & 1 and all(e.source != 0 for e in r.fresh)
    whole = history.Timeline(c, a), history.Timeline(c, a, derived="none")
    assert whole[0].sight(n).events == whole[1].sight(n).events or any(e.modality == "text" for e in whole[0].sight(n).events)
    with pytest.raises(ValueError, match="derived"):
        history.Timeline(c, a, derived="some")
