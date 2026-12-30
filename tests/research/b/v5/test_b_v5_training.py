"""Labels of single teachers, the stages of a fit, and what each of them may move."""

import dataclasses
import itertools
import json
import math
import types
from collections import Counter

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


def test_a_label_keeps_its_raw_scores_and_adds_up_along_every_order(small, shards, facts, table, monkeypatch):
    """The score of every view and the divisor stay in the table, so a gain can be taken apart again, and a table whose gains do not add up is not written"""
    seen = 0
    for r in table.rows.values():
        assert r.loss.shape == (len(r.gain), r.gain.shape[1], 8) and r.scale.shape == r.gain.shape[1:2]
        for e, (_, before, after) in enumerate(views.EDGES):
            ok = np.isfinite(r.gain[:, :, e])
            assert np.allclose(((r.loss[..., before] - r.loss[..., after]) / r.scale)[ok], r.gain[:, :, e][ok], atol=1e-12)
            seen += int(ok.sum())
    assert seen == table.log["edges"] and table.log["complete"] > 0 and 0 <= table.log["identities"] < 1e-9
    f = -torch.randn(5, 8, dtype=torch.float64)
    f = f - f[:, :1]
    g, c = teachers.graphs.edges(f), teachers.graphs.coefficients(f)
    assert teachers.identities(f, g, c)[0] == 5 and teachers.identities(f, g, c)[1] < 1e-12
    for e, t in itertools.product(range(12), range(1, 8)):
        x, y = g.clone(), c.clone()
        x[2, e], y[3, t] = x[2, e] + 0.1, y[3, t] + 0.1
        assert teachers.identities(f, x, c)[1] > 1e-3 and teachers.identities(f, g, y)[1] > 1e-3
    g[0, 3] = math.nan
    assert teachers.identities(f, g, c)[0] == 4, "a query with a missing view has no whole identity"
    real = teachers.graphs.edges
    monkeypatch.setattr(teachers.graphs, "edges", lambda f: real(f) + 1e-6 * torch.eye(12, dtype=f.dtype)[4])
    with pytest.raises(common.contracts.ContractError, match="add up"):
        teachers.join(shards, small.study.supervision, table.reported, facts, 17, small.world.scope.digest, drawn=1)


def test_the_table_reports_its_integration_error_and_what_censoring_hides(small, shards, facts, table):
    """Both weightings are reported beside each other whichever one the training reads, and the curve behind them sees only the assets it is given"""
    join = lambda **k: teachers.join(shards, small.study.supervision, table.reported, facts, 17, small.world.scope.digest, drawn=3, **k)
    wear, seen = table.log["integration"]["wear.synthetic"], table.log["censoring"]
    assert 0 <= wear["mean"] <= wear["largest"] < 1e-3
    rows, own = small.study.supervision.rows["life.synthetic"], [r for (q, replay), r in table.rows.items() if replay == 0 and q in small.study.supervision.rows["life.synthetic"]]
    assert seen["life.synthetic@drawn"]["known"] + seen["life.synthetic@drawn"]["unknown"] == 4 * len(own) and seen["life.synthetic@drawn"]["unknown"] > 0
    assert {k for k in seen} == {"life.synthetic@300", "life.synthetic@600", "life.synthetic@drawn"} and all(math.isfinite(v["gain"]) and math.isfinite(v["gain_weighted"]) for v in seen.values())
    json.dumps(table.log)
    weighted = join(censoring=True)
    assert weighted.weighted and not table.weighted and weighted.log["censoring"] == seen and table.log["weighted"] is False
    ids = [k[0] for k in table.rows if k[1] == 0]
    plain, by = (t.batch("synthetic", ids, 0)[-1] for t in (table, weighted))
    assert bool((plain == 1).all()) and bool((by >= 1).all()) and bool((by > 1).any())
    a = min((v[0] for v in rows.values() if v[1] == teachers.CENSORED), key=lambda a: a.key)
    at = next(i for i, v in enumerate(table.reported["synthetic"]) if v.horizon == 600.0)
    part, y = join(training={a}), small.study.supervision.batch(ids)["life.synthetic"]
    want = teachers.Censoring([v for v in rows.values() if v[0] == a]).weight(y, torch.full((len(ids),), 600.0, dtype=torch.float64)).numpy()
    got, whole = (np.array([t.rows[q, 0].weight[at] for q in ids]) for t in (part, table))
    assert np.allclose(got, want) and not np.allclose(got, whole)


def test_the_control_with_one_teacher_has_one_per_query(table):
    who = [("attention", s, p) for p in ("a,c", "a,b") for s in (2, 1)] + [("concat", 1, "a,b")]
    r = teachers.Labels(np.arange(5.0)[:, None, None] * np.ones((5, 1, 12)), np.zeros((5, 1, 8)), np.zeros((5, 1, 12)), np.zeros((5, 1, 12), bool), np.zeros(0), np.ones(1), tuple(who))
    one = dataclasses.replace(table, rows={("synthetic/a/0", 0): r}).single().rows["synthetic/a/0", 0]
    assert one.teachers == (("attention", 1, "a,b"),) and float(one.gain[0, 0, 0]) == 3.0
    t = table.single()
    assert t.log["teachers"] == 1 and all(len(r.gain) == len(r.loss) == 1 and r.teachers[0][0] == "attention" for r in t.rows.values()) and len(t.rows) > 0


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


def test_equal_use_is_asked_of_an_update_and_not_of_every_asset():
    """Regression: the penalty was taken for every asset by itself, so an expert for one kind of machine was punished"""
    k, sizes = 3, (4, 2, 6)
    raw = [torch.randn(q, 2, k, dtype=torch.float64, requires_grad=True) for q in sizes]
    out = lambda x: types.SimpleNamespace(draws=[types.SimpleNamespace(log_weight=torch.log_softmax(x, -1))])
    p = sum(torch.exp(torch.log_softmax(x, -1)).mean(1).sum(0) for x in raw) / sum(sizes)
    want = k * ((p - 1 / k) ** 2).sum()
    exact = torch.autograd.grad(want, raw)
    mean = [torch.zeros_like(x) for x in raw]
    orders = list(itertools.permutations(range(len(raw))))
    for order in orders:
        f, value = objectives.Balance(sum(sizes)), 0.0
        for i in order:
            v = f(out(raw[i]))
            value += float(v)
            mean[i] += torch.autograd.grad(v, raw[i])[0] / len(orders)
        assert value == pytest.approx(float(want))
    assert all(torch.allclose(a, b, atol=1e-12) for a, b in zip(mean, exact))
    alone = [torch.log(torch.eye(2, dtype=torch.float64)[i] * (1 - 2e-9) + 1e-9).expand(4, 1, 2) for i in (0, 1)]
    f = objectives.Balance(8)
    assert sum(float(f(out(x))) for x in alone) == pytest.approx(0, abs=1e-8), "two assets with an expert each use both equally"


def test_equal_weights_keep_the_penalty_on_experts_that_are_alike(small, facts):
    """Regression: `v5-equal` lost the diversity term together with the balance of its router"""
    for more, want in ((dict(weights="equal"), {"diversity"}), (dict(), {"balance", "diversity"}), (dict(experts=1), set())):
        net = built(small, facts, **more)
        assert set(train.regular(net, net(small.pack([2, 4])), objectives.Balance(2), 1)) == want


def test_every_stage_keeps_the_loss_of_every_task_on_the_validation_assets(small, facts, tmp_path):
    """The average may fall while one task gets worse; a fit that goes on after a stop still knows its first epochs"""
    fit = lambda stop: train.route(built(small, facts), small.study, optim.Schedule(epochs=2, steps=1, fixed=2), 17, folder=tmp_path, assets=1, queries=4, stop_after=stop)
    assert fit(1)[0] is None
    r, said = fit(None)
    kept = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert list(kept) == ["1", "2"] and said["validation"] == kept and len(kept["1"]) >= 3 and all(math.isfinite(v) for row in kept.values() for v in row.values())


def test_the_divergence_of_the_evidence_is_paid_once_in_an_update(small, facts, table):
    """Regression: the episode charged it a second time beside the assets of the update"""
    net = built(small, facts, evidence=True)
    out = net(small.pack([2, 4]))
    code = out.code.kl() if out.code is not None and out.code.count else torch.zeros((), dtype=torch.float64)
    both, alone = objectives.latent_loss(out), objectives.latent_loss(out, evidence=False)
    assert float(alone.detach()) == pytest.approx(float(code)) and float(both.detach()) > float(alone.detach())
    asked, real = [], objectives.latent_loss
    domains, _ = train.domains_of(small.study, None)
    draws = train.Sampler(small.study.eligible(small.study.training), 1, 4).draw(np.random.default_rng(0))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(objectives, "latent_loss", lambda o, evidence=True: asked.append(evidence) or real(o, evidence))
        found = [k for k, _ in train.composite(net, small.study, draws, table, (0,), 17, np.random.default_rng(0), 0, domains=domains)]
    assert any(k.startswith("episode") for k in found) and asked == [True] * (len(found) - 1) + [False]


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


def test_the_control_without_pretraining_teaches_its_history_with_the_tasks(small, facts, monkeypatch):
    """A random encoder that stays frozen until the joint step would make the comparison with pretraining worthless"""
    net, rates, real = built(small, facts), [], optim.groups
    monkeypatch.setattr(optim, "groups", lambda trained, r, **k: rates.append({name for m, name in trained if any(p is q for p in m.parameters() for q in net.backbone.parameters())}) or real(trained, r, **k))
    old = snapshot(net)
    train.task(net, small.study, ONE(), 17, scratch=True, assets=1, queries=4)
    assert moved(old, net) == {"backbone", "ask", "graph", "experts", "heads", "memory"} and rates == [{"new"}]


def test_the_control_without_labels_learns_its_utility_from_the_task(small, facts):
    net = built(small, facts, faithful=False)
    old = snapshot(net)
    train.warm(net, small.study, ONE(), 17, assets=1, queries=4)
    assert {"utility", "lift", "effects"} <= moved(old, net) <= {"graph", "utility", "lift", "effects"}


def test_the_joint_stage_moves_everything_and_keeps_its_labels(small, facts, table):
    from wp13_evidence import pretrain
    net = built(small, facts)
    old, before, pre = snapshot(net), table.rows[next(iter(table.rows))].gain.copy(), pretrain.Pretext(net.backbone)
    hands, asks = {k: v.clone() for k, v in pre.decode.state_dict().items()}, pre.asks.detach().clone()
    r, tally = train.joint(net, small.study, table, ONE(), 17, (0, 1), assets=2, queries=4, pretext=pre)
    # the hypernetwork starts at zero and passes no gradient on yet; the code behind it follows from the second update on
    assert moved(old, net) >= {"backbone", "ask", "graph", "utility", "effects", "domain", "experts", "router", "heads"}
    assert np.array_equal(before, table.rows[next(iter(table.rows))].gain, equal_nan=True) and "mask" in tally and any(k.startswith("episodes") for k in tally)
    assert any(not torch.equal(v, hands[k]) for k, v in pre.decode.state_dict().items()) and pre.backbone is net.backbone
    assert not torch.equal(asks, pre.asks), "the questions of the pretext heads learn with their heads"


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


def test_v4_takes_the_weakest_of_equal_routers_and_only_changes_its_configuration(small, facts, tmp_path, monkeypatch):
    """Every cell is refined for two epochs from the same weights (B-021): before that, a decoder has never seen a modifier"""
    net, epochs, starts, real = built(small, facts, routing="attention", experts=1, decoder=2), [], [], train.route
    old = snapshot(net)
    monkeypatch.setattr(train, "route", lambda m, s, schedule, seed, **k: epochs.append(schedule.epochs) or starts.append(not moved(old, m)) or real(m, s, schedule, seed, **k))
    pick = lambda n: train.pick_modifier(n, small.study, grid=dict(beta=(0.0, 1.0), lam=(0.0, 1.0), tau=(1.0,)), schedule=ONE(20), folder=tmp_path, assets=1, queries=4)
    found = pick(net)
    assert epochs == [2, 2, 2] and all(starts) and all(r["epoch"] in (1, 2) for r in found["losses"])
    again = built(small, facts, routing="attention", experts=1, decoder=2)
    assert pick(again) == found and len(epochs) == 3 and again.config == net.config, "a job that goes on repeats no cell"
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


# who may teach whom, and what decays

def test_no_teacher_of_a_fold_knows_what_it_tests_or_selects_on():
    """Regression: the teachers of a fold had missed its test part, but most of them were trained on the assets that choose its epochs and settings"""
    from wp13_evidence.v5 import jobs
    b = jobs.blocks(10)
    assert len(set(b)) == 30 and all(len(set(v)) == 4 for v in b) and set(Counter(p for v in b for p in v).values()) == {12}
    folds = lambda **t: types.SimpleNamespace(split=dict(role="development", by="asset", folds=10, only=None, held=2, validation=1, strict=True), folds=dict(validation=1, teachers=t))
    config, sizes = folds(design="triples", parts=10), dict(large=17, ten=10, small=6, two=2)
    assets = tuple(common.splits.asset(f"{d}/{i}") for d, n in sizes.items() for i in range(n))
    for scope in jobs.old.scopes(config, assets):
        v = jobs.validation_of(config, assets, scope, 17)
        assert v == jobs.validation_of(config, assets, scope, 43) and {int(a.key.split("/")[1]) % 10 for a in v} == {scope.fold ^ 1}
        own, told = jobs.populations(config, assets, scope), Counter()
        for _, s in own:
            assert not {*v, *scope.predict} & set(s.fit) and not set(s.fit) & set(s.predict)
            told.update(s.predict)
        kept = {a: told[a] for a in scope.fit if a not in v}
        alone = {a for a in kept if int(a.key.split("/")[1]) % 10 == scope.fold ^ 1}  # a data set of two assets has none to spare for a validation
        assert len(own) == 8 and all(n == 2 for a, n in kept.items() if a not in alone) and {a.dataset for a in alone} <= {"two"} and all(kept[a] == 8 for a in alone)
        # a data set without the part of a fold is trained there with all it has, and is neither tested nor judged
        has = lambda who: {a.dataset for a in who}
        assert has(v) == {d for d, n in sizes.items() if n > scope.fold ^ 1 and d != "two"} and has(scope.predict) == {d for d, n in sizes.items() if n > scope.fold}
    config, scope = folds(design="nested", groups=4, held=2), common.splits.FitScope("development", assets[:27], assets[27:], (), 0)
    v, told = jobs.validation_of(config, assets, scope, 17), Counter()
    for _, s in jobs.populations(config, assets, scope):
        assert not {*v, *scope.predict} & set(s.fit) and set(v) <= set(s.predict)
        told.update(s.predict)
    assert len(v) == 2 and {told[a] for a in scope.fit if a not in v} == {3}


def test_a_teacher_that_knew_a_validation_asset_has_no_say(small, shards, facts, table):
    scope, held = small.world.scope, set(shards[0]["about"]["excluded"])
    knew, missed = (next(a for a in scope.fit if (a.key in held) == out) for out in (False, True))
    assert teachers.legal(shards[:1], scope, [missed])
    with pytest.raises(common.contracts.ContractError, match="validates this fold"):
        teachers.legal(shards[:1], scope, [knew])
    join = lambda least: teachers.join(shards, small.study.supervision, table.reported, facts, 17, scope.digest, drawn=1, least=least)
    with pytest.raises(common.contracts.ContractError, match="fewer than 2"):
        join(2)
    assert join(1).log["alone"]["wear.synthetic"] > 0, "a task whose labels rest on one population is counted"


def test_only_biases_and_normalization_are_spared_the_decay():
    net = torch.nn.ModuleDict(dict(line=torch.nn.Linear(3, 2), norm=torch.nn.LayerNorm(3), name=torch.nn.Embedding(2, 3)))
    net.start, net.cut = torch.nn.Parameter(torch.zeros(3)), torch.nn.Parameter(torch.zeros(2))
    names = {id(p): n for n, p in net.named_parameters()}
    decays = lambda **k: {names[id(p)] for g in optim.groups([(net, "new")], **k) if g["weight_decay"] for p in g["params"]}
    assert decays() == {"line.weight"} and decays(literal=True) == {"line.weight", "name.weight", "start"}


def test_a_gain_from_a_source_that_the_student_does_not_get_is_no_label(small, facts, table):
    """Without clauses the teachers have still read one. For every other arm teacher and student see the same reveal, so nothing changes there."""
    net = built(small, facts).eval()
    a = next(a for a in small.study.training if train.labelled(small.study, [a], table, (0,)))
    b = small.pack([2, 4], asset=small.cohort.assets.index(a))
    gain, effect, *_ = table.batch("synthetic", b.query_ids, 0)
    assert not bool((torch.isfinite(gain) & ~b.edge_valid[:, None]).any())
    e, t = [k for k, (_, _, after) in enumerate(views.EDGES) if after & 1], [k for k in range(8) if k & 1]
    assert bool(torch.isfinite(gain[..., e]).any()) and bool(torch.isfinite(effect[..., t]).any())
    less, rows = b.edge_valid.clone(), {}
    less[:, e] = False
    for k, r in table.rows.items():
        g, i, c = r.gain.copy(), r.inform.copy(), r.effect.copy()
        g[..., e], i[..., e], c[..., t] = math.nan, math.nan, math.nan
        rows[k] = dataclasses.replace(r, gain=g, inform=i, effect=c)
    w = train._gain_weights(small.study, [(a, [2, 4])], table, [0])
    with torch.no_grad():
        out = net(b, floating=table.floating("synthetic", b.query_ids, 0), decode=False)
        whole, x, y = (objectives.utility_losses(net, out, s, v, 0, w) for s, v in ((b, table), (dataclasses.replace(b, edge_valid=less), table), (b, dataclasses.replace(table, rows=rows))))
    assert set(x) == set(y) and all(float(x[k]) == pytest.approx(float(y[k])) for k in x) and float(x["gain"]) != pytest.approx(float(whole["gain"]))
