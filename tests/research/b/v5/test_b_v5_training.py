"""Labels of single teachers, the stages of a fit, and what each of them may move."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, heads, optim, registry, views
from wp13_evidence.v5 import evidence_graph, model, objectives, teachers, train

TEST = ("test",)
ONE = lambda epochs=1, steps=1: optim.Schedule(epochs=epochs, steps=steps)


def built(small, facts, seed=17, **more):
    size = dict(arm="test", dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 1), experts=2, graph=1)
    return model.build_model(dict(size, **more), facts, TEST, facts.features, seed)


# labels

def test_labels_are_the_loss_differences_of_every_single_teacher(small, shards, facts, table):
    s = shards[0]
    row = s["rows"][0]
    q, asks = row["query"][3], table.reported["synthetic"]
    r = table.rows[q, row["replay"]]
    j = r.teachers.index((s["about"]["family"], 17, ",".join(sorted(s["about"]["excluded"]))))
    task, y = registry.task("wear.synthetic"), small.study.supervision.batch([q])["wear.synthetic"]
    l = heads.losses(task, s["fits"][task.name], torch.from_numpy(row["params/wear.synthetic"][3:4]), y)[0].numpy() / facts.fits[task.name].reference
    g = [a.task for a in asks].index(task.name)
    for e, (_, before, after) in enumerate(views.EDGES):
        want = l[before] - l[after] if row["edge_valid"][3, e] else math.nan
        assert np.isclose(r.gain[j, g, e], want, equal_nan=True, atol=1e-12)
    c = evidence_graph.coefficients(torch.from_numpy(l[None, 0] - l))
    ok = np.isfinite(r.effect[j, g])
    assert ok.any() and np.allclose(r.effect[j, g][ok], c.numpy()[ok])
    assert table.log["teachers"] == 2 and table.log["families"] == sorted(teachers.FAMILIES) and (r.inform[np.isfinite(r.inform)] >= -1e-9).all()


def test_informativeness_is_a_divergence_in_nats_and_a_tie_is_the_same_forecast(small, shards, facts, table):
    """KL(p with m || p without m) and nothing else: divided by the reference loss it would no longer be the expected gain in nats. A forecast that moves in the
    ninth digit is no tie: only identical numbers are."""
    s, task = shards[0], registry.task("wear.synthetic")
    row, g = s["rows"][0], [a.task for a in table.reported["synthetic"]].index("wear.synthetic")
    ids, p = row["query"], torch.from_numpy(row["params/wear.synthetic"])
    who = (s["about"]["family"], 17, ",".join(sorted(s["about"]["excluded"])))
    n = next(i for i, q in enumerate(ids) if (q, row["replay"]) in table.rows and np.isfinite(table.rows[q, row["replay"]].inform[:, g]).any())
    r = table.rows[ids[n], row["replay"]]
    j, found = r.teachers.index(who), 0
    for e, (_, before, after) in enumerate(views.EDGES):
        if np.isfinite(r.inform[j, g, e]):
            want = float(heads.divergence(task, s["fits"][task.name], p[n, after], p[n, before]))
            assert r.inform[j, g, e] == pytest.approx(want, abs=1e-12)
            found += 1
    assert found and facts.fits[task.name].reference != 1

    def changed(amount):
        rows = []
        for v in s["rows"]:
            x = v["params/wear.synthetic"].copy()
            x[:, 1:] = x[:, :1]
            x[:, 7, 0] += amount
            rows.append(dict(v, **{"params/wear.synthetic": x}))
        t = teachers.join([dict(s, rows=rows)], small.study.supervision, table.reported, facts, 17, small.world.scope.digest, drawn=3)
        ok = [(v.tie[:, g], np.isfinite(v.gain[:, g])) for v in t.rows.values()]
        into_seven = [e for e, (_, _, after) in enumerate(views.EDGES) if after == 7]
        return sum(int(t[:, into_seven].sum()) for t, _ in ok), sum(int(o[:, into_seven].sum()) for _, o in ok)
    ties, edges = changed(0.0)
    assert ties == edges > 0
    assert changed(1e-9)[0] == 0


def test_a_drawn_horizon_is_scored_only_where_its_answer_is_known(small, table, facts):
    lo, hi = facts.ranges["life.synthetic"]
    first, rows = len(table.reported["synthetic"]), small.study.supervision.rows["life.synthetic"]
    seen = unknown = 0
    for (q, _), r in table.rows.items():
        assert ((r.seconds >= lo) & (r.seconds <= hi)).all() and len(r.seconds) == 4
        for i, h in enumerate(r.seconds):
            _, _, _, lower, upper = rows.get(q, (None, 0, 0, math.nan, math.nan))
            told = upper <= h or lower >= h
            finite = np.isfinite(r.gain[:, first + i]).any()
            assert told or not finite
            seen, unknown = seen + finite, unknown + (not told)
    assert seen > 20 and unknown > 0
    again = table.floating("synthetic", [k[0] for k in table.rows][:2], 0)
    assert again["life.synthetic"].shape == (2, 4)
    reference = teachers.reference_at(facts.references["life.synthetic"], torch.tensor([1.0, 90.0, 1e6]))
    assert bool((reference > 0).all())


def test_a_horizon_score_is_the_one_of_the_common_scorer(small, shards):
    s = shards[0]
    row, t = s["rows"][0], registry.task("life.synthetic")
    y, p = small.study.supervision.batch(row["query"])[t.name], torch.from_numpy(row["params/life.synthetic"])
    a = teachers.horizon_losses(t, s["fits"][t.name], p, y, torch.full((len(p),), 300.0, dtype=torch.float64))
    b = heads.losses(t, s["fits"][t.name], p, y, 300.0)
    assert torch.equal(torch.isnan(a), torch.isnan(b)) and torch.allclose(torch.nan_to_num(a), torch.nan_to_num(b))
    k = teachers.horizon_divergence(t, s["fits"][t.name], p[:, 1:2], p[:, :1], torch.full((len(p),), 300.0, dtype=torch.float64))
    assert torch.allclose(k, heads.divergence(t, s["fits"][t.name], p[:, 1:2], p[:, :1], 300.0))


def test_teachers_that_knew_the_asset_or_miss_a_query_are_refused(small, shards, facts):
    asks = {"synthetic": small.net().plan("synthetic").asks}
    join = lambda s, parent=small.world.scope.digest: teachers.join(s, small.study.supervision, asks, facts, 17, parent, drawn=1)
    about = lambda s, **k: dict(s, about=dict(s["about"], **k))
    a = shards[0]
    short = [dict(r, query=r["query"][:-1]) for r in a["rows"]]
    paired = [{k: v[:-1] if k in ("query", "edge_valid", "mask_valid") or k.startswith("params/") else v for k, v in r.items()} for r in a["rows"]]
    torn, uneven = (dict(a, about=dict(a["about"], checkpoint="other"), rows=v) for v in (paired, short))
    for bad in ([about(a, excluded=["synthetic/none"])], [about(a, fit=a["about"]["excluded"])], [a, a], [about(a, parent="other")], [a, torn], [uneven]):
        with pytest.raises(common.contracts.ContractError):
            join(bad)


def test_censoring_weights_are_inverse_chances_and_capped():
    rows = [("a", 3, math.nan, 10.0, math.inf), ("b", 2, math.nan, 15.0, 20.0), ("c", 3, math.nan, 30.0, math.inf), ("d", 2, math.nan, 35.0, 40.0)]
    c = teachers.Censoring(rows)
    from wp13_evidence.targets import Target
    f = lambda *v: torch.tensor(v, dtype=torch.float64)
    y = Target(torch.tensor([2, 2, 3]), f(0, 0, 0), f(15, 35, 50), f(20, 40, math.inf), f(1, 1, 1))
    # still observed after 10 s: 3/4, after 30 s: 3/4 * 1/2
    assert torch.allclose(c.weight(y, f(100, 100, 25)), f(4 / 3, 8 / 3, 4 / 3))
    assert float(teachers.Censoring([("a", 3, 0, 1.0, math.inf)] * 50 + [("b", 2, 0, 1.0, 5.0)]).weight(Target(torch.tensor([2]), f(0), f(3), f(5), f(1)), f(9))[0]) == teachers.CAP


def test_disagreement_is_split_into_populations_and_seeds():
    r = teachers.Labels(np.array([[[1.0] * 12], [[3.0] * 12], [[11.0] * 12], [[13.0] * 12]]), np.zeros((4, 1, 8)), np.zeros((4, 1, 12)), np.zeros((4, 1, 12), bool), np.zeros(0), np.ones(1),
                        (("attention", 1, "a,b"), ("attention", 2, "a,b"), ("attention", 1, "a,c"), ("attention", 2, "a,c")))
    from wp13_evidence.queries import Ask
    t = teachers.Table(dict(synthetic=(Ask("wear", "wear.synthetic"),)), {}, {("synthetic/a/0", 0): r}, {})
    v = t.spread()["wear.synthetic@0"]
    assert v["between_seeds"] == pytest.approx(2) and v["between_populations"] == pytest.approx(50) and v["total"] == pytest.approx(np.var([1, 3, 11, 13], ddof=1))
    assert len(t.only(lambda family, seed, part: seed == 1).rows["synthetic/a/0", 0].gain) == 2


def test_shuffled_labels_keep_their_values_and_lose_their_queries(table):
    s = table.shuffled(17)
    a, b = (np.sort(np.concatenate([r.gain[:, 0].ravel() for r in t.rows.values()])) for t in (table, s))
    assert np.allclose(a, b, equal_nan=True) and any(not np.array_equal(table.rows[k].gain, s.rows[k].gain, equal_nan=True) for k in s.rows)


# stages

def moved(before, net):
    return {k.split(".")[0] for k, v in net.state_dict().items() if not torch.equal(v, before[k])}


def snapshot(net):
    return {k: v.clone() for k, v in net.state_dict().items()}


def test_every_stage_moves_its_own_parts_and_nothing_else(small, facts, table):
    s, net = small.study, built(small, facts)
    old = snapshot(net)
    train.task(net, s, ONE(), 17, assets=1, queries=4)
    assert moved(old, net) == {"ask", "graph", "experts", "heads", "memory"}
    old = snapshot(net)
    r, tally = train.utility(net, s, table, ONE(), 17, (0, 1), assets=1, queries=4)
    assert moved(old, net) == {"graph", "utility", "lift", "effects"} and {"gain", "info", "variance", "interaction", "reconstruction"} <= set(tally) and math.isfinite(r.best)
    old = snapshot(net)
    train.route(net, s, ONE(), 17, assets=1, queries=4)
    assert moved(old, net) == {"router", "experts", "heads", "memory"}, "the faithful study may not touch the utility"
    old = snapshot(net)
    _, note = train.domain(net, s, ONE(), 17, None, table, (0, 1), assets=2, queries=4)
    assert moved(old, net) == {"domain", "local"} and note["note"]["kind"] == "asset" and "gate" in note["note"]


def test_the_control_without_labels_learns_its_utility_from_the_task(small, facts):
    net = built(small, facts, faithful=False)
    old = snapshot(net)
    train.warm(net, small.study, ONE(), 17, assets=1, queries=4)
    assert {"utility", "lift", "effects"} <= moved(old, net) <= {"graph", "utility", "lift", "effects"}


def test_the_joint_stage_moves_everything_and_keeps_its_labels(small, facts, table):
    from wp13_evidence import pretrain
    net = built(small, facts)
    old, before, pre = snapshot(net), table.rows[next(iter(table.rows))].gain.copy(), pretrain.Pretext(net.backbone)
    hands = {k: v.clone() for k, v in pre.decode.state_dict().items()}
    r, tally = train.joint(net, small.study, table, ONE(), 17, (0, 1), assets=2, queries=4, pretext=pre)
    # the hypernetwork starts at zero and passes no gradient on yet; the code behind it follows from the second update on
    assert moved(old, net) >= {"backbone", "ask", "graph", "utility", "effects", "domain", "experts", "router", "heads"}
    assert np.array_equal(before, table.rows[next(iter(table.rows))].gain, equal_nan=True) and "mask" in tally and any(k.startswith("episodes") for k in tally)
    assert any(not torch.equal(v, hands[k]) for k, v in pre.decode.state_dict().items()) and pre.backbone is net.backbone


def test_a_joint_fit_that_was_interrupted_ends_like_one_that_was_not(small, facts, table, tmp_path):
    """Regression: the averaged teacher of the pretext losses moves with every update, but a stopped fit did not leave it behind. Sums in several threads are not
    the same to the last digit, so the difference is compared with the distance that the weights have moved."""
    from wp13_evidence import pretrain
    fast = tuple(dict(new=1e-2, adapter=1e-2, native=1e-2).items())
    flat = lambda m: torch.cat([p.detach().double().flatten() for p in m.parameters()])

    def fit(folder, stops):
        for stop in stops:
            net = built(small, facts)  # a new process starts from the step before
            torch.manual_seed(3)
            pre = pretrain.Pretext(net.backbone)
            start = flat(net), flat(pre.teacher)
            r, _ = train.joint(net, small.study, table, optim.Schedule(epochs=2, steps=1, fixed=2, rates=fast), 17, (0, 1), folder=folder, assets=2, queries=4, pretext=pre, stop_after=stop)
            assert (r is None) == (stop is not None)
        return start, (flat(net), flat(pre.teacher))
    start, whole = fit(tmp_path / "whole", [None])
    _, parts = fit(tmp_path / "parts", [1, None])
    for a, b, c in zip(start, whole, parts):
        assert float((b - a).norm()) > 0 and float((c - b).norm()) < 0.05 * float((b - a).norm())


def test_support_and_query_of_an_episode_are_different_assets(small, facts, monkeypatch):
    net, seen = built(small, facts), []
    real = train.support_code
    monkeypatch.setattr(train, "support_code", lambda m, s, assets, *a, **k: seen.append(tuple(assets)) or real(m, s, assets, *a, **k))
    rng, asked = np.random.default_rng(0), []
    pack = small.study.pack
    monkeypatch.setattr(small.study, "pack", lambda reveals, **k: asked.append({r.sight.asset for r in reveals}) or pack(reveals, **k))
    domains, _ = train.domains_of(small.study, None)
    for _ in range(4):
        asked.clear()
        train.episode(net, small.study, domains, rng, 17, sizes=(1, 2), queries=2)
        assert seen[-1] and not set(seen[-1]) & asked[-1]


def test_two_domains_rotate_and_a_single_one_is_no_domain(small):
    a = small.study.training
    two, note = train.domains_of(small.study, {v: "east" if i % 2 else "west" for i, v in enumerate(a)})
    assert set(two) == {"east", "west"} and note["kind"] == "domain"
    one, note = train.domains_of(small.study, {v: str(i) for i, v in enumerate(a)})
    assert note["kind"] == "asset" and "no claim about new domains" in note["gate"] and len(one["all"]) == len(a)


def test_v4_takes_the_weakest_of_equal_routers_and_only_changes_its_configuration(small, facts):
    net = built(small, facts, routing="attention", experts=1, decoder=2)
    old = snapshot(net)
    found = train.pick_modifier(net, small.study, grid=dict(beta=(0.0, 1.0), lam=(0.0, 1.0), tau=(1.0,)))
    assert len(found["losses"]) == 3 and found["beta"] == net.config.beta and not moved(old, net)
    assert found["losses"][0]["beta"] == 0 and min(r["validation"] for r in found["losses"]) == next(r["validation"] for r in found["losses"] if r["beta"] == found["beta"] and r["lam"] == found["lam"])


def test_a_saved_model_forecasts_the_same_and_a_partial_one_is_refused(small, facts, tmp_path):
    net = built(small, facts).eval()
    about = dict(track="b", stage="fixture", run_id="r", config_digest="c", code="x", seed=17)
    train.save_model(tmp_path / "m", net, small.study, about)
    again, scales, told, _ = train.load_model(tmp_path / "m", encoders=facts.features, arms=TEST)
    batch = small.pack([2, 5])
    with torch.no_grad():
        x, y = net(batch), again(batch)
    assert all(torch.equal(x.params[k], y.params[k]) for k in x.params) and scales.digest == small.study.fitted.digest and told["parameters"] == model.count(net)
    with pytest.raises(model.Refused):
        train.load_model(tmp_path / "m", encoders=dict(facts.features, image="another"), arms=TEST)
    blob = {k: v for k, v in net.state_dict().items() if not k.startswith("router")}
    fits = train._plain({k: dataclasses.asdict(v) for k, v in net.fits.items()})
    more = dict(about, version="b-v5/1", scope=small.study.scope.digest, schema=common.contracts.SCHEMA_VERSION, model=train._plain(net.config.record()), fits=fits, facts=train._plain(facts.record()),
                scales=train._plain(small.study.fitted.record()))
    common.checkpoint(tmp_path / "part", {"weights.pt": train.dump(blob)}, more)
    with pytest.raises(model.Refused):
        train.load_model(tmp_path / "part", encoders=facts.features, arms=TEST)


def test_the_objective_has_the_registered_weights():
    assert objectives.WEIGHTS == dict(tasks=1, gain=.5, interaction=.125, reconstruction=.1, info=.1, variance=.1, ssl=.2, episode=.2, latent=.001, balance=.01, diversity=.001)
    one = torch.ones(())
    assert float(objectives.total({k: one for k in objectives.WEIGHTS}, objectives.WEIGHTS)) == pytest.approx(sum(objectives.WEIGHTS.values()))
    assert float(objectives.total(dict(latent=one), objectives.WEIGHTS, epoch=5)) == pytest.approx(5e-4) and objectives.total({}, objectives.WEIGHTS) is None
    assert train.EPOCHS == dict(ssl=100, task=40, utility=30, route=20, joint=30, domain=20)


def test_a_query_counts_once_however_many_teachers_and_horizons_it_has(small, facts, table):
    """Twice the same teachers change no loss: a label is not more evidence because it was copied"""
    net = built(small, facts).eval()
    a = next(a for a in small.study.training if train.labelled(small.study, [a], table, (0,)))
    b = small.pack([2, 4], asset=small.cohort.assets.index(a))
    twice = teachers.Table(table.reported, table.drawn, {k: teachers.Labels(*(np.concatenate([getattr(r, n)] * 2) for n in ("gain", "effect", "inform", "tie")), r.seconds, r.weight, r.teachers * 2) for k, r in table.rows.items()}, table.log)
    w = train._gain_weights(small.study, [(a, [2, 4])], table, [0])
    with torch.no_grad():
        out = net(b, floating=table.floating("synthetic", b.query_ids, 0), decode=False)
        x, y = (objectives.utility_losses(net, out, b, t, 0, w) for t in (table, twice))
    assert all(float(x[k]) == pytest.approx(float(y[k])) for k in ("gain", "interaction", "info", "reconstruction"))
    assert float(objectives.ask_weights(w, b, table, table.batch("synthetic", b.query_ids, 0)[0]).sum()) == pytest.approx(1)
