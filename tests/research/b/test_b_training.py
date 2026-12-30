"""Stages on small synthetic studies: what learns, what stays frozen, what resumes, and what a teacher may know."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from b_small import DIMS, SIZE, World

from wp13_evidence import common, encoders, evaluate, gains, model, optim, pretrain, study, teacher, train
from wp13_evidence.backbone import Backbone


def state(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def changed(a, b):
    return {k for k in a if not torch.equal(a[k], b[k])}


def backbone(world, size=SIZE):
    torch.manual_seed(0)
    return Backbone(DIMS, size["dim"], size["heads"], size["layers"], size["expansion"], 4, 0.0, {"signal": encoders.MultiScale(size["dim"])})


# sampling and averaging

def test_ledger_is_the_hierarchical_mean(world):
    """Queries in an asset, assets in a data set, tasks in a family, families: each level has equal weight"""
    from wp13_evidence import registry
    a, b = world.cohort.assets[:2]
    w, l, g = (registry.task(f"{n}.synthetic") for n in ("wear", "life", "grade"))
    draws = [(a, ["a1", "a2", "a3"]), (b, ["b1"])]
    known = lambda t, q: t is w or t is l and q.startswith("a") or t is g and q == "b1"
    c = study.ledger(draws, (w, l, g), known)
    assert c["wear.synthetic", a] == pytest.approx(1 / 3 / 2 / 1 / 2 / 2) and c["wear.synthetic", b] == pytest.approx(1 / 1 / 2 / 1 / 2 / 2)
    assert c["life.synthetic", a] == pytest.approx(1 / 3 / 1 / 1 / 1 / 2) and ("life.synthetic", b) not in c
    total = sum(v * len([q for q in ids if known(next(t for t in (w, l, g) if t.name == n), q)]) for (n, x), v in c.items() for y, ids in draws if x == y)
    assert total == pytest.approx(1)


def test_sampler_draws_every_query_once_per_epoch_in_expectation(world):
    s = study.Sampler({a: range(10 + i) for i, a in enumerate(world.cohort.assets[:4])}, 2, 4)
    n = sum(len(q) for i in range(300) for _ in range(s.steps) for _, q in s.draw(np.random.default_rng([i, _])))
    assert n / 300 == pytest.approx(46, rel=0.08)


def test_labels_of_other_assets_never_enter_a_fit(world):
    s = world.study
    held = {a.key for a in world.scope.predict}
    assert not any(v[0].key in held for r in s.supervision.rows.values() for v in r.values())
    fit = {a.key for a in s.training}
    assert s.fitted.scope == s.train_scope.digest and len(fit) == s.supervision.fits["wear.synthetic"].assets
    with pytest.raises(common.contracts.ContractError):
        study.Study({"synthetic": world.cohort}, world.scope, world.readers, validation=world.scope.predict)


# plain model

def test_every_trained_part_moves_and_every_head_gets_a_gradient(world):
    m = world.plain(epochs=1)
    before, w = state(m), world.study
    m.requires_grad_(True)
    a = w.training[0]
    b = w.pack(w.reveals(a))
    weights = study.ledger([(a, b.query_ids)], w.supervision.tasks, lambda t, q: q in w.supervision.rows[t.name])
    study.supervised_loss(m, m(b, torch.tensor([[-1, 1, 0]]).expand(len(b), -1)), b, w.supervision, weights).backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or not bool(p.grad.abs().sum() > 0)]
    # maps of channels and rates that this world does not have, and embeddings of absent kinds, have nothing to learn from
    allowed = ("backbone.local.native.signal.maps", "heads.net.life_synthetic_tail", "backbone.local.pool.image.numbers", "queries.settings",
               "backbone.empty", "backbone.local.native.signal.missing")  # the last two stand for unreadable recordings and channels: next test
    assert not [n for n in dead if not n.startswith(allowed)], dead
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert before.keys() == m.state_dict().keys()


def test_a_missing_channel_is_marked_and_its_content_is_never_read(world):
    """Regression: a channel without a sensor went through attention like a silent one"""
    from wp13_evidence import packing, registry
    net, k = backbone(world).eval(), torch.Generator().manual_seed(0)
    x = torch.randn(1, 2, 2, 128, generator=k)
    p = encoders.MultiScale.layout(type("P", (), dict(values=x[0].numpy(), rate=500.0, starts=np.arange(2.0), channels=("synthetic_a", "synthetic_b"), valid=np.array([True, False]))), None)
    valid, place, channel, hidden = (torch.from_numpy(np.array(v))[None] for v in p)
    g = lambda x: packing.Items("signal", torch.tensor([0]), torch.tensor([0]), x, valid, place, channel, hidden, True, 500.0, torch.tensor([registry.CHANNELS.index(f"synthetic_{c}") for c in "ab"]))
    other = x.clone()
    other[:, :, 1] = 7.0
    a, b = net.local.values(g(x)), net.local.values(g(other))
    assert valid.any() and not valid.all() and torch.equal(a, b)
    a.sum().backward()
    assert net.local.native["signal"].missing.grad.abs().sum() > 0


def test_an_unreadable_event_keeps_a_learned_content(world):
    net = backbone(world)
    batch = world.study.pack(world.study.reveals(world.cohort.assets[0], [3]))
    local = net.local(batch)
    local.mask[0] = False
    x = net.event_tokens(batch, local)
    assert torch.isfinite(x).all()
    x[0].sum().backward()
    assert net.empty.grad.abs().sum() > 0


def test_a_frozen_backbone_stays_bit_identical(world):
    s = _cpu(backbone(world).state_dict())
    m, r, _ = train.plain(world.study, DIMS, optim.Schedule(epochs=1), 17, s, size=SIZE)
    assert all(torch.equal(v, s[k]) for k, v in m.backbone.state_dict().items()) and r.ran == 1


def _cpu(s):
    return {k: v.detach().cpu() for k, v in s.items()}


def test_the_network_can_overfit_a_few_queries():
    w = World("task", assets=2, passes=6, validation=0, awkward=False, tasks=["wear.synthetic", "damage.synthetic", "life.synthetic"])
    m, r, _ = train.plain(w.study, DIMS, optim.Schedule(epochs=20, steps=2, rates=(("new", 2e-3), ("adapter", 2e-3), ("native", 1e-5))), 17, size=SIZE, mix=dict(natural=1.0), masks=0)
    assert np.mean([h["train"] for h in r.history[-5:]]) < 0.3 * r.history[0]["train"]


def test_a_stopped_job_goes_on_bit_by_bit(world, tmp_path):
    run = lambda folder, **more: train.plain(world.study, DIMS, optim.Schedule(epochs=3, steps=1), 17, size=dict(SIZE, dropout=0.1), folder=folder, **more)
    whole, r, _ = run(tmp_path / "a")
    assert run(tmp_path / "b", stop_after=1)[1] is None
    assert run(tmp_path / "b", stop_after=1)[1] is None
    parts, q, _ = run(tmp_path / "b")
    assert not changed(state(whole), state(parts)) and r.epoch == q.epoch and [h["train"] for h in r.history] == [h["train"] for h in q.history]
    assert run(tmp_path / "c", stop_after=1)[1] is None
    with pytest.raises(common.contracts.ContractError):  # another schedule is another job
        train.plain(world.study, DIMS, optim.Schedule(epochs=4, steps=1), 17, size=dict(SIZE, dropout=0.1), folder=tmp_path / "c")


def test_the_best_epoch_is_restored_and_ties_go_to_the_earlier_one():
    net = torch.nn.Linear(1, 1, bias=False)
    scores = iter([3.0, 1.0, 1.0, 2.0, 5.0, 6.0])
    seen = []

    def validate(epoch):
        seen.append(net.weight.detach().clone())
        return next(scores)
    r = optim.loop(net, optim.groups([(net, "new")]), lambda e, i, g: iter([net(torch.ones(1, 1)).sum()]), validate, optim.Schedule(epochs=6, patience=3), 1, 0, "x")
    assert (r.epoch, r.best, r.ran) == (2, 1.0, 5) and torch.equal(net.weight, seen[1])


def test_a_fit_without_a_validation_asset_says_so():
    """Regression (second pilot on real tools): teachers that leave out many tools have none left to judge them; the last epoch counts and the record says
    that nobody judged, in a form that can be written to a file"""
    net = torch.nn.Linear(1, 1, bias=False)
    r = optim.loop(net, optim.groups([(net, "new")]), lambda e, i, g: iter([net(torch.ones(1, 1)).sum()]), None, optim.Schedule(epochs=3), 1, 0, "x")
    assert (r.epoch, r.ran, r.best) == (3, 3, None) and json.loads(json.dumps(dataclasses.asdict(r), allow_nan=False))["best"] is None


def test_the_learning_rate_follows_the_registered_schedule():
    f = [optim.factor(i, 200) for i in range(200)]
    assert f[0] == pytest.approx(0.1) and max(f) == pytest.approx(1) and f.index(max(f)) in (9, 10) and f[-1] == pytest.approx(0.01, abs=2e-3)
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4), torch.nn.Embedding(5, 4))
    g = optim.groups([(m, "adapter")])
    assert sorted((len(v["params"]), v["weight_decay"], v["lr"]) for v in g) == [(1, 0.01, 3e-5), (4, 0.0, 3e-5)]


def test_no_gpu_is_an_error_and_not_a_slower_job():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            optim.device_of("cuda", True)
    with pytest.raises(RuntimeError):
        optim.device_of("cpu", True)


# number formats

def test_mixed_precision_changes_little_and_leaves_the_sensitive_parts_alone(world, fitted_plain):
    m = train.arm(fitted_plain, 17, "field").eval()
    b, seen = world.study.pack(world.study.reveals(world.cohort.assets[0])), {}
    hooks = [part.register_forward_pre_hook(lambda _, x, name=name: seen.setdefault(name, x)) for name, part in (("gain", m.gain), ("heads", m.heads))]
    with torch.no_grad():
        full = m(b).params
        seen.clear()
        with torch.autocast("cpu", torch.bfloat16):
            assert m.backbone(b).tokens.dtype in (torch.bfloat16, torch.float32) and m.queries.kind.weight.dtype == torch.float32
            half = m(b).params
    for h in hooks:
        h.remove()
    assert seen["gain"][0].q.dtype == torch.float32 and seen["heads"][1].dtype == torch.float32 and all(v.dtype == torch.float32 for v in half.values())
    assert all(torch.allclose(half[k], full[k], atol=0.1) for k in full) and any(not torch.equal(half[k], full[k]) for k in full)
    r = train.plain(world.study, DIMS, optim.Schedule(epochs=1, steps=2, amp="bf16"), 17, size=SIZE)
    q = train.plain(world.study, DIMS, optim.Schedule(epochs=1, steps=2), 17, size=SIZE)
    assert np.isfinite(r[1].best) and r[1].history[0]["train"] != q[1].history[0]["train"] and r[1].history[0]["train"] == pytest.approx(q[1].history[0]["train"], rel=0.05)


def test_the_network_runs_in_double_precision(world, fitted_plain):
    """The reference of the comparison between CPU and GPU"""
    import copy
    b = world.study.pack(world.study.reveals(world.cohort.assets[0]))
    for u in ("v3", "field"):
        m = train.arm(fitted_plain, 17, u).eval()
        with torch.no_grad():
            single, old = m(b).params, torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                double = copy.deepcopy(m).double()(b.to("cpu", torch.float64)).params
            finally:
                torch.set_default_dtype(old)
        assert all(v.dtype == torch.float64 and torch.allclose(v.float(), single[k], atol=1e-4) for k, v in double.items())


# pretraining

def test_pretraining_uses_no_label_and_hides_what_it_asks_for(world):
    def load(kind, definition):
        raise AssertionError("pretraining read a label")
    w = dataclasses.replace(world.cohort, load=load)
    s = study.Study({"synthetic": w}, world.scope, world.readers, validation=world.study.validation)
    net, r, support = pretrain.fit(s, backbone(world), optim.Schedule(epochs=2, steps=2), 17)
    assert {"mask", "next", "retrieval", "retrieval.top1"} <= set(support) and all(np.isfinite(h["train"]) and np.isfinite(h["validation"]) for h in r.history)
    assert not net.teacher.training and not any(p.requires_grad for p in net.teacher.parameters())


def test_every_source_can_learn_for_itself(world, monkeypatch):
    """apart: a history that is read holds the recordings of one source group; every group has its turn, and without the switch nothing changes"""
    s, read, pack = world.study, [], study.Study.pack
    monkeypatch.setattr(study.Study, "pack", lambda self, reveals, **more: read.append([{e.source for e in r.sight.events} for r in reveals]) or pack(self, reveals, **more))
    draws = [(a, [5]) for a in world.cohort.assets[:3]]
    whole, apart = (pretrain.Pretext(backbone(world), terms=("mask",), apart=v) for v in (False, True))
    for k in range(6):
        assert float(pretrain.pretext_loss(apart, s, draws, np.random.default_rng(k), study.Tally()).detach()) > 0
    assert all(len(v) == 1 for b in read for v in b) and set().union(*(v for b in read for v in b)) == {0, 1, 2} and read[::2] == read[1::2]  # hidden and clean alike
    read.clear()
    rng, same = np.random.default_rng(3), np.random.default_rng(3)
    pretrain.pretext_loss(whole, s, draws, rng, study.Tally())
    assert all(len(v) > 1 for b in read for v in b)
    same.integers(4), [same.random() for _ in {r for a, _ in draws for e in s.reveals(a, [5])[0].sight.events for r in e.roots}]
    assert rng.random() == same.random()  # the other fits draw what they always drew
    # a control stays one in the joint step, which knows only the heads
    read.clear()
    one, permuted, given = pretrain.Pretext(backbone(world), terms=("mask",), sources=[0]), pretrain.Pretext(backbone(world), terms=("retrieval",), shuffled=True), []
    permuted.retrieval = lambda pairs, local, shuffle=None: given.append(shuffle)
    for net in (one, permuted):
        pretrain.pretext_loss(net, s, draws, np.random.default_rng(0), study.Tally())
    assert [set().union(*b) for b in read[:2]] == [{0}, {0}] and set().union(*read[2]) == {0, 1, 2} and given[0] is not None


def test_hidden_content_cannot_reach_the_prediction_of_itself(world):
    """Changing only what is hidden changes the target, never the network's answer"""
    s = world.study
    r = s.reveals(world.cohort.assets[0], [5])
    hidden, clean = s.pack(r, variant_of=lambda e: "hide1"), s.pack(r)
    g = next(i for i in hidden.items if i.kind == "image")
    c = next(i for i in clean.items if i.kind == "image")
    assert g.hidden.any() and not (g.valid & g.hidden).any() and torch.equal(g.valid | g.hidden, c.valid)
    assert (g.values[g.hidden] == 0).all() and (c.values[g.hidden] != 0).any()


def test_pairs_come_from_one_pass_and_negatives_from_other_tools(world):
    s = world.study
    b = s.pack([s.reveals(a, [6])[0] for a in world.cohort.assets[:4]])
    p = pretrain.pairs(b, s, hardest=5)
    about = [s.acquisition(i[0]) for i in b.event_ids]
    assert len(p.a) > 10
    for a, c, neg in zip(p.a.tolist(), p.b.tolist(), p.negatives):
        assert about[a].asset == about[c].asset and about[a].pass_id == about[c].pass_id and about[a].modality != about[c].modality
        others = [about[i] for i in neg.nonzero()[:, 0].tolist()]
        assert 0 < len(others) <= 5 and all(o.asset != about[a].asset and b.ev_modality[c] == b.ev_modality[i] for o, i in zip(others, neg.nonzero()[:, 0].tolist()))


def test_the_teacher_is_a_slow_average(world):
    net = pretrain.Pretext(backbone(world))
    k = "pool.image.project.1.weight"
    old = dict(net.teacher.named_parameters())[k].clone()
    with torch.no_grad():
        dict(net.backbone.local.named_parameters())[k].add_(1.0)
    net.average()
    assert torch.allclose(dict(net.teacher.named_parameters())[k] - old, torch.full_like(old, 0.004), atol=1e-5)


# teachers and labels

@pytest.fixture(scope="module")
def cross_fitted(world, tmp_path_factory):
    """One teacher per training asset, its sealed shard, and the joined labels"""
    folder, shards = tmp_path_factory.mktemp("shards"), []
    for i, scope in enumerate(teacher.folds(world.scope)):
        s = study.Study({"synthetic": world.cohort}, scope, world.readers)
        m, *_ = train.plain(s, DIMS, optim.Schedule(epochs=1, steps=2), 17, size=SIZE)
        found = teacher.forecast(m, s, scope.predict[0], 17, (0, 1))
        about = dict(parent=world.scope.digest, fit=[a.key for a in scope.fit], excluded=[a.key for a in scope.predict], checkpoint=f"c{i}", seed=17, code="x", config="y")
        shards.append(teacher.read_shard(teacher.write_shard(folder / str(i), found, about, m.fits)))
    return shards


@pytest.fixture(scope="module")
def table(world, fitted_plain, cross_fitted):
    asks = {"synthetic": train.asks_of(train.arm(fitted_plain, 17, "field"), "synthetic")}
    return teacher.join(cross_fitted, world.study.supervision, asks, world.study.supervision.fits, dict(parent=world.scope.digest))


def test_folds_leave_out_what_they_forecast(world):
    one, two = teacher.folds(world.scope), teacher.folds(world.scope, 2)
    n = len(world.scope.fit)
    three, pairs = teacher.folds(world.scope, 1, 3), teacher.folds(world.scope, 2, 3)
    assert len(one) == n and len(two) == n * (n - 1) // 2 and len(three) == 3 and len(pairs) == 3
    assert all(not set(f.fit) & (set(f.predict) | set(f.sealed)) and set(world.scope.predict) <= set(f.sealed) and {*f.fit, *f.predict} == {*world.scope.fit} for f in (*one, *two, *three, *pairs))
    assert sorted(a.key for f in three for a in f.predict) == sorted(a.key for a in world.scope.fit)
    count = [sum(a in f.predict for f in pairs) for a in world.scope.fit]
    assert set(count) == {2}  # every asset is forecast by the same number of teachers, each trained on other assets
    with pytest.raises(ValueError):
        teacher.folds(world.scope, 2, 2)


def test_labels_are_the_loss_differences_of_the_stored_forecasts(world, cross_fitted, table):
    from wp13_evidence import heads, registry, views
    shard, t = cross_fitted[2], registry.task("wear.synthetic")
    row = shard["rows"][0]
    asks = [a.task for a in table.asks["synthetic"]]
    i = next(n for n, q in enumerate(row["query"]) if (q, 0) in table.rows and row["edge_valid"][n].any())
    y = world.study.supervision.batch([row["query"][i]])[t.name]
    l = heads.losses(t, shard["fits"][t.name], torch.from_numpy(row["params/wear.synthetic"][i:i + 1]), y)[0] / world.study.supervision.fits[t.name].reference
    got = table.rows[row["query"][i], 0].gain[asks.index(t.name)]
    for e, (_, s, a) in enumerate(views.EDGES):
        assert np.isnan(got[e]) if not row["edge_valid"][i, e] else got[e] == pytest.approx(float(l[s] - l[a]), rel=1e-9)


def test_a_teacher_that_knew_the_asset_is_refused(world, cross_fitted, table):
    asks, fits, s = table.asks, world.study.supervision.fits, world.study.supervision
    bad = dict(cross_fitted[0], about=dict(cross_fitted[0]["about"], fit=cross_fitted[0]["about"]["fit"] + cross_fitted[0]["about"]["excluded"]))
    for shards, expected in (([bad], None), ([cross_fitted[0]] * 2, None), (cross_fitted, dict(parent="other")), ([dict(cross_fitted[0], about=dict(cross_fitted[0]["about"], excluded=["synthetic/W3"]))], None)):
        with pytest.raises(common.contracts.ContractError):
            teacher.join(shards, s, asks, fits, expected)


def test_a_changed_shard_is_refused(world, cross_fitted, fitted_plain, tmp_path):
    a = world.scope.predict[0]
    f = teacher.write_shard(tmp_path / "s", teacher.forecast(fitted_plain, world.study, a, 17), dict(parent="p", fit=[], excluded=[a.key], checkpoint="c"), fitted_plain.fits)
    teacher.read_shard(f)
    with pytest.raises(PermissionError):
        teacher.write_shard(f, [], {}, {})
    d = json.loads((f / "about.json").read_text())
    d["about"]["parent"] = "q"
    (f / "about.json").write_text(json.dumps(d))
    with pytest.raises(common.contracts.ContractError):
        teacher.read_shard(f)


def test_a_teacher_forecast_reads_no_label(world, fitted_plain):
    def load(kind, definition):
        raise AssertionError("a teacher read a label")
    s = study.Study({"synthetic": dataclasses.replace(world.cohort, load=load)}, world.scope, world.readers, validation=world.study.validation, fitted=world.study.fitted)
    assert teacher.forecast(fitted_plain, s, world.scope.predict[0], 17)[0]["mask_valid"].any()


# utility and arms

@pytest.mark.parametrize("utility", ["v3", "field"])
def test_gain_fitting_moves_only_the_utility_network(world, fitted_plain, table, utility):
    m = train.arm(fitted_plain, 17, utility)
    t = table if utility == "field" else teacher.GainTable({"synthetic": train.asks_of(m, "synthetic")}, _cut(table, train.asks_of(m, "synthetic")), {})
    before = state(m)
    r, support = train.gain(m, world.study, t, optim.Schedule(epochs=2, steps=2), 17, (0, 1))
    moved = changed(before, state(m))
    assert moved and all(k.startswith(("gain.", "pair.")) for k in moved) and support["gain"]["support"] > 0 and np.isfinite(r.best)
    if utility == "field":
        assert "inform" in support and "transfer" not in support  # one teacher per asset has no spread


def _cut(table, asks):
    at = [table.asks["synthetic"].index(a) for a in asks]
    return {k: teacher.Row(v.gain[at], v.pair[at], v.inform[at], v.spread[at], v.df) for k, v in table.rows.items()}


def test_refining_keeps_the_utility_and_the_extractor(world, fitted_plain):
    m = train.arm(fitted_plain, 17, "v3")
    before = state(m)
    train.supervised(m, world.study, optim.Schedule(epochs=1, steps=2), 17, "refine", [(m.router, "new"), (m.heads, "new")])
    assert all(k.startswith(("router.", "heads.")) for k in changed(before, state(m)))


def test_the_control_learns_its_utility_from_the_task_loss_alone(world, fitted_plain):
    m = train.arm(fitted_plain, 17, "field", modifier_grad=True)
    before = state(m)
    train.supervised(m, world.study, optim.Schedule(epochs=1, steps=2), 17, "warm", [(m.utility(), "new")])
    moved = changed(before, state(m))
    assert moved and all(k.startswith("gain.") for k in moved)
    assert model.count(m) == model.count(train.arm(fitted_plain, 17, "field"))  # the compared networks have the same size


def test_arms_start_from_the_same_weights_and_beta_zero_is_the_plain_model(world, fitted_plain):
    b = world.study.pack(world.study.reveals(world.cohort.assets[0]))
    with torch.no_grad():
        plain = fitted_plain(b).params
        for u in ("quality", "v3", "field"):
            m = train.arm(fitted_plain, 17, u).eval()
            off, on = m(b, beta=0.0).params, m(b).params
            assert all(torch.allclose(off[k], plain[k], atol=1e-5) for k in plain if k != "life.synthetic" or off[k].shape == plain[k].shape)
            assert any(not torch.allclose(on[k], plain[k], atol=1e-5) for k in plain if on[k].shape == plain[k].shape)


def test_joint_adaptation_replays_the_labels_through_a_trainable_student(world, fitted_plain, table):
    m = train.arm(fitted_plain, 17, "field", inputs_grad=True)
    before = state(m)
    r, support = train.joint(m, world.study, table, optim.Schedule(epochs=1, steps=2), 17)
    moved = changed(before, state(m))
    assert any(k.startswith("backbone.") for k in moved) and any(k.startswith("gain.") for k in moved) and "pair" in support


def test_the_router_takes_the_best_pair_of_the_grid_and_keeps_its_weights(world, fitted_plain):
    m = train.arm(fitted_plain, 17, "v3")
    before = state(m)
    found = train.select_routing(m, world.study, optim.Schedule(epochs=1, steps=1), 17, [(m.router, "new"), (m.heads, "new")], [0, 0.5, 2], [0.25, 1])
    assert not changed(before, state(m)) and (m.config.beta, m.config.tau) == (found["beta"], found["tau"])
    rows = found["losses"]
    assert [(r["beta"], r["tau"]) for r in rows] == [(0.0, 1.0), (0.5, 1.0), (0.5, 0.25), (2.0, 1.0), (2.0, 0.25)]  # the weaker router first: it wins ties
    assert min(r["validation"] for r in rows) == next(r for r in rows if (r["beta"], r["tau"]) == (found["beta"], found["tau"]))["validation"]
    alone = study.Study({"synthetic": world.cohort}, world.scope, world.readers)
    assert "no validation" in train.select_routing(m, alone, optim.Schedule(epochs=1), 17, [(m.heads, "new")], [0, 1], [1])["reason"]


def test_a_correction_that_hurts_the_student_is_not_used(world, fitted_plain):
    """Regression: numbers fitted on weak teachers multiplied the logits of a student by ten and doubled its loss"""
    from wp13_evidence import calibration
    names = [t.name for t in world.study.supervision.tasks]
    size = {t.name: calibration.SIZE[t.head] for t in world.study.supervision.tasks}
    got, log = calibration.accept(fitted_plain, world.study, {n: [-4.0] * size[n] for n in names})
    judged = [n for n in names if log[n]["assets"]]
    assert len(judged) >= 4 and all(log[n]["curve"][str(log[n]["share"])] <= log[n]["curve"]["0.0"] for n in judged)
    assert any(log[n]["share"] == 0 for n in judged) and all(got[n] == [log[n]["share"] * -4.0] * size[n] for n in names)
    alone = study.Study({"synthetic": world.cohort}, world.scope, world.readers)
    assert all(not any(v) for v in calibration.accept(fitted_plain, alone, {n: [-4.0] * size[n] for n in names})[0].values())


def test_a_checkpoint_gives_the_same_forecast(world, fitted_plain, tmp_path):
    d = train.save_model(tmp_path / "m", fitted_plain, world.study, dict(config_digest="c", code="x"))
    m, scales, about, digest = train.load_model(tmp_path / "m", dict(scope=world.scope.digest))
    assert d == digest and scales == world.study.fitted and m.fits == fitted_plain.fits
    b = world.study.pack(world.study.reveals(world.scope.predict[0]))
    with torch.no_grad():
        x, y = fitted_plain(b).params, m(b).params
    assert all(torch.equal(x[k], y[k]) for k in x)
    with pytest.raises(PermissionError):
        train.save_model(tmp_path / "m", fitted_plain, world.study, dict(config_digest="c", code="x"))


# worlds with a known answer

def test_xor_labels_show_complementarity():
    """A forecaster that knows the mechanism: each source alone is worth nothing, the second one everything"""
    from wp13_evidence import registry, views
    w = World("xor", assets=3, passes=8, validation=0, awkward=False, tasks=["damage.synthetic"])
    t = registry.task("damage.synthetic")
    rows = []
    for a in w.scope.fit:
        for n, r in enumerate(w.study.reveals(a)):
            y = w.study.supervision.rows[t.name].get(r.sight.query_id)
            if y is None or not r.valid(6):
                continue
            both, alone = torch.full((3,), -9.0), torch.tensor([2.0, 2.0, -9.0])
            both[int(y[2])] = 9.0
            p = torch.stack([both if s & 6 == 6 else alone for s in range(8)]).double()[None]
            from wp13_evidence import heads, targets
            target = targets.Target(torch.tensor([1]), *(torch.tensor([float(y[2])], dtype=torch.float64),) * 3, torch.tensor([60.0], dtype=torch.float64))
            g, i = gains.contrasts(heads.losses(t, targets.TaskFit(), p, target), 1.0, torch.tensor([[r.edge(e) for e in views.EDGES]]), torch.tensor([[r.face(f) for f in views.FACES]]))
            rows.append((g[0], i[0]))
    g = torch.stack([v[0] for v in rows]).nanmean(0)
    assert abs(float(g[views.EDGES.index((1, 0, 2))])) < 1e-3 and float(g[views.EDGES.index((1, 4, 6))]) == pytest.approx(np.log(2), abs=0.01)
    i = torch.stack([v[1] for v in rows]).nanmean(0)
    assert float(i[next(k for k, f in enumerate(views.FACES) if f[:3] == (1, 2, 0))]) == pytest.approx(np.log(2), abs=0.01)


def test_pair_and_field_can_express_a_complementarity_that_singletons_cannot():
    """Gains made by a sign product of two source vectors. The pair network and the field fit them; the first gains stay at zero"""
    from b_small import evidence
    from wp13_evidence import views
    x = evidence(q=128, g=1, d=32, seed=3)
    x.q[..., 0] = 1.0  # a query carries the learned vector of its type; the pair network has no bias of its own
    x.e[:, :2] = torch.sign(x.e[:, :2, :1]).expand(-1, -1, 32) + 0.1 * x.e[:, :2]
    s = torch.sign(x.e[:, 0].mean(-1)) * torch.sign(x.e[:, 1].mean(-1))
    d = torch.zeros(128, 1, 7, dtype=torch.float64)
    d[:, 0, views.SUBSETS.index(3)] = s.double()
    v = gains.EvidenceField.value(d)
    g, i = gains.EvidenceField.gain(v), gains.EvidenceField.pairs(v)
    torch.manual_seed(0)
    errors = {}
    for name, net, rate, steps in (("pair", gains.PairNet(32), 1e-2, 300), ("field", gains.EvidenceField(32), 3e-3, 40)):
        opt = torch.optim.Adam(net.parameters(), lr=rate)
        for _ in range(steps):
            opt.zero_grad()
            y = net(x)
            y = y if name == "pair" else y.interaction
            ((y - i) ** 2).mean().backward()
            opt.step()
        errors[name] = float(((y - i) ** 2).mean() / (i ** 2).mean())
    assert max(errors.values()) < 0.1 and float(g[:, 0, views.EDGES.index((0, 0, 1))].abs().max()) == 0


# evaluation

def test_forecasts_pass_the_wall_and_are_scored_after_sealing(world, fitted_plain, tmp_path):
    from wp13_evidence import jobs, registry
    a, m = world.scope.predict[0], train.arm(fitted_plain, 17, "field")
    f = evaluate.Frozen(m, world.study, world.scope, 17, "model", "config", a)
    many = evaluate.forecast_asset(f)
    one = [evaluate.forecast_asset(f, numbers=[n])[0] for n in (0, 4)]
    for p, q in zip(one, (many[0], many[4])):  # a batch of queries answers exactly as one query at a time
        assert p.query_id == q.query_id and all(np.allclose(p.arrays[k], q.arrays[k], atol=2e-5) for k in p.arrays)
    row = common.manifests.RunRow("b", "predict", "config", common.contracts.plain(world.scope), 17, code="x")
    path = common.seal(many, row, tmp_path / "seal")
    sealed = common.artifacts.open_seal(path)
    found = jobs.score_seal(type("W", (), dict(cohorts={"synthetic": world.cohort})), sealed, path, world.scope)
    assert {"wear.synthetic", "life.synthetic", "damage.synthetic", "onset.synthetic"} <= set(found)
    rows = evaluate.utility_rows(found["wear.synthetic"])
    assert rows and all(r["gain"] is not None for r in rows)
    r = next(r for r in found["wear.synthetic"]["rows"] if r["scores"] is not None)
    s, e = r["scores"], next(k for k in r["scores"] if k.startswith("gain/0/"))
    from wp13_evidence.views import EDGES
    _, before, after = EDGES[int(e.split("/")[2])]
    assert s[e] == pytest.approx((s[f"loss_view{before}"] - s[f"loss_view{after}"]) / m.fits["wear.synthetic"].reference, rel=1e-6)
    with pytest.raises(common.contracts.ContractError):  # a training asset is never forecast
        evaluate.forecast_asset(evaluate.Frozen(m, world.study, world.scope, 17, "model", "config", world.scope.fit[0]), numbers=[0])
    assert registry.task("onset.synthetic").head == "onset" and found["onset.synthetic"]["summary"]["loss"]["assets"] <= 1


def test_no_evidence_gives_an_abstention_with_a_clock_forecast(world, fitted_plain):
    a = world.scope.predict[0]
    everything = frozenset(r.event_id for r in world.cohort.by_asset[a] if r.acquisition.view == "raw")
    i = common.replay.Intervention("nothing", never=everything)
    p, q = evaluate.forecast_asset(evaluate.Frozen(fitted_plain, world.study, world.scope, 17, "m", "c", a, ("nothing", i, {}, {})), numbers=[3, 5])
    reasons = {s.task: s.reason for s in p.support if not s.supported}
    assert "life" not in reasons and reasons["crossed"] == "no_label_on_this_data_set"  # this cohort has a lifetime: the list, and with it the digest of its seals, is what it was
    assert reasons["evidence"] == "insufficient_evidence" and p.point["damage.synthetic"] is None and p.point["wear.synthetic/mean"] is not None
    assert p.point["wear.synthetic/mean"] != q.point["wear.synthetic/mean"]  # the clock still counts


def test_controls_answer_in_the_same_format(world, tmp_path):
    from wp13_evidence import controls, history, jobs
    s = world.study
    exposure = {q.query_id: history._exposure(q)[0] for a in world.scope.fit for q in s.timeline(a).queries}
    for kind in controls.KINDS:
        p = controls.predictions(controls.Control(kind, s.supervision, exposure), s, world.scope.predict[0], world.scope, kind, "c")
        path = common.seal(p, common.manifests.RunRow("b", "predict", "c", common.contracts.plain(world.scope), 0, candidate=kind, code="x"), tmp_path / kind)
        found = jobs.score_seal(type("W", (), dict(cohorts={"synthetic": world.cohort})), common.artifacts.open_seal(path), path, world.scope)
        assert all(np.isfinite(r["summary"]["loss"]["mean"]) for r in found.values())


def test_alarm_budget_and_signed_delay():
    cases = [(np.arange(1, 6) * 3600.0, [0.1, 0.2, 0.9, 0.3, 0.1], None), (np.arange(1, 6) * 3600.0, [0.1, 0.1, 0.4, 0.95, 0.9], (2 * 3600.0, 3 * 3600.0))]
    c, curve = evaluate.threshold_for(cases, budget=0.1)
    assert c == 0.95 and curve[-1]["missed"] == 1 and curve[0]["false_per_hour"] == pytest.approx(2 / 7)
    r = evaluate.alarms(cases[1][0], cases[1][1], 0.4, cases[1][2])
    assert r["delay"] == (0.0, 3600.0) and not r["false"]


def test_utility_quality_rewards_the_truth_and_not_a_shuffle():
    rng = np.random.default_rng(0)
    rows = [dict(asset=f"a{i % 5}", realized=g, gain=g + e, logvar=np.log(0.01), horizon=0.0) for i, (g, e) in enumerate(zip(rng.normal(size=400), rng.normal(size=400) * 0.1))]
    q = evaluate.utility_quality(rows)
    wrong = evaluate.utility_quality([dict(r, gain=s["gain"]) for r, s in zip(rows, rows[7:] + rows[:7])])
    assert q["explained"] > 0.95 and q["z2"] == pytest.approx(1, abs=0.2) and q["rank"] > 0.95 and wrong["explained"] < 0
