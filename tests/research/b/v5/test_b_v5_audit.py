"""The gradient audit: every loss moves what it should and nothing else, and the audit itself notices a network that is broken on purpose."""

import dataclasses
import math

import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, pretrain, study
from wp13_evidence.v5 import audit, design, model, teachers, train


def stirred(facts, **more):
    """Noise on every tensor: at the very start some parts are zero and pass nothing on, which says nothing about a network that learns"""
    size = dict(arm="test", dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 1), experts=2, graph=1)
    net, g = model.build_model(dict(size, **more), facts, ("test",), facts.features, 17), torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in net.parameters():
            p += 0.05 * torch.randn(p.shape, generator=g)
    return net


@pytest.fixture(scope="module")
def fixture(small, table):
    return audit.Fixture.of(small.study, table)


def verdicts(rows, **where):
    return {r["module"]: r["verdict"] for r in rows if all(r[k] == v for k, v in where.items())}


def test_every_loss_moves_what_it_should_and_leaves_no_trace(facts, fixture, tmp_path):
    net = stirred(facts)
    before, flags = {k: v.clone() for k, v in net.state_dict().items()}, {k: p.requires_grad for k, p in net.named_parameters()}
    some = ("graph.layers", "utility.trunk", "experts.0", "router.net", "domain.posterior", "effects.net")
    rows, note = audit.audit(net, fixture, pretext=pretrain.Pretext(net.backbone), only=some)
    assert note["problems"] == [] and note["absent"] == []
    assert set(r["loss"] for r in rows) >= {*audit.LOSSES, "total", "disturbed", "forecast"}
    # the network, its flags and its configuration are what they were
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items()) and flags == {k: p.requires_grad for k, p in net.named_parameters()} and net.config.draws == (1, 1)
    # nothing about the utility comes from the labels of the tasks, and every zero has a reason
    assert set(v for k, v in verdicts(rows, loss="tasks").items() if k.startswith("utility.")) == {"expected zero"}
    assert all(r["reason"] for r in rows if r["verdict"] == "expected zero")
    assert {r["module"] for r in rows if r["loss"] == "disturbed" and r["output_perturbation"] > 0} == set(some)
    # a step of the optimizer is more than its decay
    assert all(r["relative_update"] > 0 for r in rows if r["loss"] == "total" and r["verdict"] == "learns")
    path = audit.write(tmp_path / "audit", rows, note)
    import pandas
    assert list(pandas.read_parquet(path).columns) == list(audit.COLUMNS)
    with pytest.raises(PermissionError):
        audit.write(tmp_path / "audit", rows, note)


def test_a_broken_gradient_is_noticed(facts, fixture, monkeypatch):
    net = stirred(facts)
    cut = lambda name, loss, g: None if name.startswith("graph.layers") and loss == "gain" else g
    leak = lambda name, loss, g: torch.ones(15, 128) if name == "utility.head.weight" and loss == "tasks" else g
    burst = lambda name, loss, g: g * float("nan") if name == "ask.time.unit" and loss == "tasks" and g is not None else g
    found = {k: {(r["verdict"], r["loss"], r["module"].split(".")[0]) for r in audit.audit(net, fixture, tamper=t, perturb=False)[1]["problems"]} for k, t in dict(cut=cut, leak=leak, burst=burst).items()}
    assert found["cut"] == {("missing", "gain", "graph")} and found["leak"] == {("leak", "tasks", "utility")} and ("not finite", "tasks", "ask") in found["burst"]
    # a mistake inside the network rather than in the numbers: the graph no longer hears the losses
    real = model.graphs.Graph.forward

    def deaf(self, *args, **more):
        m = real(self, *args, **more)
        m.summary, m.source, m.new, m.old = m.summary.detach(), m.source.detach(), m.new.detach(), m.old.detach()
        return m
    monkeypatch.setattr(model.graphs.Graph, "forward", deaf)
    _, note = audit.audit(net, fixture, perturb=False)
    assert {"graph", "lift"} >= {r["part"] for r in note["problems"] if r["verdict"] == "missing"} - {"domain", "utility", "queries", "backbone"} and any(r["module"].startswith("graph.layers") for r in note["problems"])


def test_a_leak_from_a_withheld_recording_is_a_failure(small, facts, fixture, monkeypatch):
    net = stirred(facts, graph=0, decoder=2, domain=False, local=False)
    assert audit.concealed(net, fixture.batch, small.study)[0] == 0.0
    real = model.Model.encode

    def careless(self, batch, context=None, local=None):
        s = real(self, batch, context, local)
        s.history = s.history + 1e-3 * s.context.local.tokens.mean()  # a summary that was computed before the source was removed
        return s
    monkeypatch.setattr(model.Model, "encode", careless)
    assert audit.concealed(net, fixture.batch, small.study)[0] > 0


def test_a_frozen_part_neither_learns_nor_moves(facts, fixture):
    net = stirred(facts)
    rows, note = audit.audit(net, fixture, frozen=("backbone", "queries", "graph", "utility", "effects", "domain", "latent"), perturb=False)
    assert note["problems"] == []
    total = {r["module"]: r for r in rows if r["loss"] == "total"}
    assert all(not r["optimizer"] and r["reason"] == "frozen in this stage" for k, r in total.items() if k.split(".")[0] in ("backbone", "ask", "graph", "utility"))
    assert any(r["verdict"] == "learns" for k, r in total.items() if k.startswith("router"))
    idle = {r["loss"]: r for r in rows if r["module"] == r["loss"] != "ssl"}  # this step has no pretext losses, which is another reason
    assert {"gain", "info", "variance"} <= set(idle) and all((r["reason"], r["verdict"]) == ("every part that it moves is frozen in this stage", "expected zero") for r in idle.values())


def test_a_loss_that_lost_its_gradient_is_an_error_though_it_was_computed(facts, fixture, monkeypatch):
    """Nothing is frozen, and still the loss of the gains is cut off from the network: this is no expected zero"""
    whole = audit.losses

    def cut(*args, **more):
        found, about = whole(*args, **more)
        return {k: None if k == "gain" else v for k, v in found.items()}, about
    monkeypatch.setattr(audit, "losses", cut)
    _, note = audit.audit(stirred(facts), fixture, perturb=False)
    assert ("gain", "never computed") in {(p["loss"], p["verdict"]) for p in note["problems"]}


def test_no_graph_outlives_its_microbatch_and_the_sums_are_right(facts, fixture, monkeypatch):
    """All losses of an update at once need the memory of many fits: with the long histories of XJTU-SY the audit of the smallest network took 16 GB and died"""
    net = stirred(facts)
    net.config = audit.quiet(net)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(True)
    learn, want, whole = [(n, p) for n, p in net.named_parameters()], {}, train.composite
    tensors = [p for _, p in learn]

    def watched(*args, **more):
        for name, parts in whole(*args, **more):
            kept = {k: v for k, v in parts.items() if v is not None and v.requires_grad}
            for k, v in kept.items():
                g = torch.autograd.grad(v, tensors, retain_graph=True, allow_unused=True)
                want[k] = [a if b is None else b if a is None else a + b for a, b in zip(want.get(k, [None] * len(g)), g)]
            yield name, parts
            with pytest.raises(RuntimeError, match="second time"):  # its memory is free again
                torch.autograd.grad(sum(kept.values()), tensors, allow_unused=True)
    monkeypatch.setattr(train, "composite", watched)
    got, _ = audit.losses(net, fixture, learn)
    assert {"tasks", "gain", "interaction", "balance"} <= set(want) <= set(got) and {"episode", "latent"} <= set(got)
    for k in set(want) - {"latent"}:  # the episode adds to that one
        for (n, _), a, b in zip(learn, got[k], want[k]):
            assert (a is None) == (b is None) and (a is None or torch.allclose(a, b, rtol=1e-5, atol=1e-7)), (k, n)


def test_a_new_process_repeats_the_forecast_of_the_saved_weights(small, facts, tmp_path):
    same, told = audit.reproduce(stirred(facts), small.study, small.pack([2, 5]), tmp_path, dict(track="b", stage="fixture", run_id="r", config_digest="c", code="x", seed=17), facts.features)
    assert same and set(told["distance"]) >= {"life.synthetic", "wear.synthetic"} and not any(told["distance"].values())


def test_a_forecast_that_is_lost_is_no_repetition():
    """Regression: the largest of 0 and NaN was 0, so a task whose forecast had become NaN could count as repeated"""
    nan = math.nan
    assert common.largest([0.0, nan]) == common.largest([nan, 0.0]) == math.inf and common.largest([0.5, 2, 1]) == 2 and common.largest([]) == 0
    assert audit.repeated({"a": 0.0, "b": 0.0}, "cpu") and audit.repeated({"a": 1e-7}, "cuda")
    assert not any(audit.repeated(d, w) for d in ({"a": 0.0, "b": nan}, {"a": nan, "b": 0.0}, {}) for w in ("cpu", "cuda")) and not audit.repeated({"a": 1e-7}, "cpu")


def test_the_table_of_intentions_names_real_parts(facts):
    for more in (dict(), dict(routing="attention", experts=1, decoder=2), dict(signal="quality", local=False), dict(evidence=True), dict(faithful=False), dict(graph=0, decoder=2), dict(effects="rank16"), dict(weights="equal")):
        net = stirred(facts, **more)
        names = [n for n, _ in net.named_parameters()]
        for loss, prefixes in audit.reach(net.config).items():
            assert all(any(audit._within(n, (p,)) for n in names) for p in prefixes), (more, loss, prefixes)
    assert train.NEW[-1] == "heads"


def test_no_arm_holds_a_number_that_no_loss_can_move(facts):
    """Regression: arms without a learned router (v4, v5-equal, v5-one-expert) held the scale of the code that only a router reads, and v5-nograph the modulation of a graph that it does not have"""
    arms = [n for n, a in design.ARMS.items() if not a.legacy and not a.after]
    base = dict(dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0)
    for arm in arms:
        net = model.build_model({**design.NEUTRAL, **base, **design.ARMS[arm].model, "arm": arm, "native": "frozen", "dim": 32, "heads": 4, "layers": 1, "expansion": 64}, facts, encoders=facts.features, seed=1)
        aims = {p for prefixes in audit.reach(net.config).values() for p in prefixes}
        assert [n for n, _ in net.named_parameters() if not audit._within(n, aims)] == [], arm
        c = net.config
        assert net.domain is None or (net.domain.enter is not None, net.domain.hyper is not None) == (c.chooses, bool(c.graph)), arm
    assert len(arms) > 30


@pytest.mark.parametrize("inputs", ["clock", "metadata"])
def test_a_control_of_the_inputs_is_silent_for_a_reason_that_was_tried(facts, fixture, inputs):
    """What it withholds cannot teach. A tensor counts as silenced only if a twin that is told everything learns there; one that is broken in both stays a problem"""
    cut = lambda name, loss, g: None if name.startswith("graph.layers") and loss == "gain" else g
    rows, note = audit.audit(stirred(facts, inputs=inputs), fixture, tamper=cut if inputs == "clock" else None, perturb=False)
    assert {(r["verdict"], r["loss"]) for r in note["problems"]} == ({("missing", "gain")} if inputs == "clock" else set())
    assert any(r["module"].startswith("backbone.local") and "withholds" in (r["reason"] or "") for r in rows)


def test_the_history_of_a_joint_arm_is_asked_as_it_is_trained(facts):
    """Maps of low rank are there while the audit lasts, not at zero, and gone afterwards"""
    net = stirred(facts)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    with audit.tuned(net, "lora8"):
        ups = [m.up for m in net.modules() if isinstance(m, audit.LoRA)]
        assert ups and all(float(u.abs().max()) > 0 for u in ups)
    after = net.state_dict()
    assert after.keys() == before.keys() and all(torch.equal(v, before[k]) for k, v in after.items())


def test_a_loss_that_was_never_computed_is_a_problem():
    """Unless the data or the stage give a reason, a missing loss is a failure and not an empty line"""
    f = dict(composite=dict(faces=True))
    assert [audit.silent(k, True, True, f) for k in ("gain", "interaction", "ssl", "tasks")] == ["", "", "", ""]
    assert audit.silent("gain", False, True, f) and audit.silent("ssl", True, False, f) and audit.silent("interaction", True, True, dict(composite=dict(faces=False)))
    row = dict(module="gain", loss="gain", verdict="never computed", reason="")
    assert audit.problems([row, dict(row, verdict="expected zero")]) == [row]


def test_every_data_set_is_asked_and_the_richest_first():
    """A data set with one source and no lifetime says nothing about pairs, bins or seven of the eight views. Until 31 December the audit asked the first data set of the alphabet alone"""
    from collections import namedtuple
    from types import SimpleNamespace as Bag

    def pack(reveals):
        d, views = reveals[0]
        return Bag(dataset=d, mask_valid=torch.arange(8)[None] < views, assets=(f"{d}/a",))
    views = dict(cwru=2, matwi=4, nonastreda=8, xjtu=2)
    assets = [namedtuple("Asset", "dataset key")(d, f"{d}/{i}") for d in sorted(views) for i in range(3)]
    study = Bag(training=tuple(assets), validation=tuple(a for a in assets if a.key.endswith("/2")), eligible=lambda own: {a: [0, 1, 2] for a in own}, timeline=lambda a: Bag(queries=[0, 1, 2]),
                reveals=lambda a, numbers: [(a.dataset, views[a.dataset])], pack=pack, cohorts={})
    f = audit.Fixture.of(study)
    assert [b.dataset for b in f.batches] == ["nonastreda", "matwi", "xjtu", "cwru"] == [b.dataset for b in f.helds]  # among equals a lifetime counts, then the name
    assert f.batch is f.batches[0] and f.held is f.helds[0]


def test_a_leak_on_the_last_data_set_counts():
    from types import SimpleNamespace as Bag
    leaks = dict(a=(0.0, 0.3, 8), b=(2.0, float("inf"), 1), c=(float("nan"), 0.1, 2))
    look = lambda b: leaks[b]
    assert audit.everywhere(look, Bag(batches="ab")) == (2.0, 0.3, 9) and audit.everywhere(look, Bag(batches="a")) == (0.0, 0.3, 8)
    assert audit.everywhere(look, Bag(batches="acb"))[0] != 0, "a number that is none is no zero"


def test_a_part_has_to_matter_on_one_data_set_and_not_on_all():
    from types import SimpleNamespace as Bag
    net = torch.nn.ModuleDict({k: torch.nn.Linear(2, 2) for k in ("both", "second", "dormant")})
    net.fits, net.config, net.backbone = {}, Bag(latest=None), Bag(local=Bag(native={}))
    x = torch.ones(1, 2)

    def says(batch):
        with torch.no_grad():
            return dict(y=(net["both"](x) + (net["second"](x) if batch.dataset == "b" else 0)).double())
    batches = tuple(Bag(dataset=d) for d in "ab")
    reasons = lambda net, batch: lambda piece: "nothing to read here" if batch.dataset == "a" and piece.startswith("second") else ""
    kept, audit._reads = audit._reads, reasons
    try:
        rows = audit._disturb(net, Bag(batches=batches, helds=batches[:1], seed=17, study=None), {}, dict.fromkeys(map(id, net.parameters()), ""), "cpu", says=says)
    finally:
        audit._reads = kept
    found = {(r["fixture"], r["module"].split(".")[0]): (r["verdict"], r["reason"]) for r in rows}
    assert found["training", "both"][0] == found["training", "second"][0] == "learns" and found["training", "dormant"] == ("no effect", "")
    assert found["held out", "second"] == ("expected zero", "nothing to read here") and found["held out", "dormant"][0] == "no effect"


def test_labels_of_the_support_are_no_labels_of_an_episode(small, facts, fixture, monkeypatch):
    """The loss of an episode belongs to the queries that are asked. A lifetime that is known for the support alone teaches no head, and that is no fault"""
    from wp13_evidence import registry
    net, asked, rows = stirred(facts), [], small.study.supervision.rows
    hook = net.register_forward_hook(lambda module, args, result: asked.append(args[0]))
    before = audit.losses(net, fixture, [])[1]["episode"]
    hook.remove()
    batch = asked[-1]  # the episode comes last
    task = next(t for t in sorted(before["tasks"]) if registry.task(t).head == "survival")
    name = f"heads.0.{task.replace('.', '_')}.body.weight"
    assert before["lifetimes"] and audit.excuse(net, name, "episode", dict(episode=before)) is None
    own = next(rows[task][q][0] for q in batch.query_ids if q in rows[task])
    for t in list(rows):
        if registry.task(t).head == "survival":
            monkeypatch.setitem(rows, t, {q: r for q, r in rows[t].items() if r[0] != own})
    after = audit.losses(net, fixture, [])[1]["episode"]
    assert rows[task] and task not in after["tasks"] and not after["lifetimes"]
    assert audit.excuse(net, name, "episode", dict(episode=after)).startswith("no labelled query of") and audit.excuse(net, "router.horizon.weight", "episode", dict(episode=after)) == "no lifetime in this update"


def test_a_lifetime_that_starts_before_every_event_has_no_mass_at_zero_to_learn(small, monkeypatch):
    """V3 builds that head for every lifetime; where the endpoint promises queries before the event it is fixed at zero, and the audit says so. On another lifetime the same silence is an error"""
    import dataclasses

    from b_small import SIZE

    from wp13_evidence import optim
    from wp13_evidence import train as plain
    net = plain.plain(small.study, DIMS, optim.Schedule(epochs=1, steps=1), 17, size=SIZE)[0]
    crossed = lambda rows: {(r["verdict"], r["reason"][:28]) for r in rows if r["loss"] == "tasks" and "_crossed." in r["module"]}
    assert crossed(audit.old(net, audit.Fixture.of(small.study, None), only=("router",))[0]) == {("learns", "")}
    mute = lambda name, loss, g: torch.zeros_like(g) if "_crossed." in name and g is not None else g
    assert crossed(audit.old(net, audit.Fixture.of(small.study, None), only=("router",), tamper=mute)[0]) == {("missing", "")}
    rows = small.study.supervision.rows
    for k, v in net.fits.items():
        if v.bins:
            net.fits[k] = dataclasses.replace(v, landmarks_free=True)
            monkeypatch.setitem(rows, k, {q: r for q, r in rows[k].items() if r[4] > 0})  # an event before the query cannot occur in such an endpoint
            assert rows[k]
    assert crossed(audit.old(net, audit.Fixture.of(small.study, None), only=("router",))[0]) == {("expected zero", "every query of this lifetime")}


def test_the_networks_of_v3_are_asked_too(small):
    """The task losses train router and heads and never the utility. Labels of gains that are missing are no empty line but a failure"""
    from b_small import SIZE

    from wp13_evidence import optim
    from wp13_evidence import train as plain
    net = plain.plain(small.study, DIMS, optim.Schedule(epochs=1, steps=1), 17, size=SIZE)[0]
    rows, note = audit.old(net, audit.Fixture.of(small.study, None), only=("router",))
    assert note["problems"] == [] and {r["module"].split(".")[0] for r in rows if r["loss"] == "tasks" and r["verdict"] == "learns"} >= {"router", "heads"}
    field = plain.arm(net, 17, "field")
    size = {n: p.shape for n, p in field.named_parameters()}
    leak = lambda name, loss, g: torch.ones(size[name]) if name.startswith("gain.") and loss == "tasks" else g
    found = [{(r["verdict"], r["loss"]) for r in audit.old(field, audit.Fixture.of(small.study, None), only=("router",), tamper=t)[1]["problems"]} for t in (None, leak)]
    assert found == [{("never computed", "gain")}, {("never computed", "gain"), ("leak", "tasks")}]


@pytest.fixture(scope="module")
def silent(small, shards):
    """The same assets, but nobody wrote down the operating conditions, and no lifetime is forecast: what CWRU looks like. (facts, fixture)"""
    w = small.world
    s = study.Study({"synthetic": dataclasses.replace(w.cohort, context={})}, w.scope, w.readers, ("wear.synthetic",), validation=w.study.validation)
    facts = train.facts_of(s, w.readers)
    return facts, audit.Fixture.of(s, teachers.join(shards, s.supervision, {"synthetic": model.asked(facts.fits, "synthetic")}, facts, 17, w.scope.digest, drawn=3))


def test_what_the_data_do_not_say_is_no_fault_of_the_network(small, facts, silent, fixture):
    """Regression: on recordings without published settings the weight of the settings gets nothing, and without a lifetime the router reads no horizon. Both were reported as broken"""
    some = ("backbone.settings.weight", "router.horizon", "router.net")
    rows, note = audit.audit(stirred(silent[0]), silent[1], only=some)
    assert note["problems"] == []
    said = {r["module"]: r["reason"] for r in rows if r["verdict"] == "expected zero" and r["loss"] != "total"}
    assert "no operating condition" in said["backbone.settings.weight"] and "no operating condition" in said["ask.settings.weight"] and "no lifetime" in said["router.horizon"]
    # where settings and lifetimes exist nothing is excused
    f = audit.seen_in([(fixture.batch, False)], stirred(facts), small.study.supervision)
    assert f["recorded"] and f["queried"] and all(audit.unknown(n, f) is None for n in audit.SETTINGS)
    assert all(audit._reads(stirred(facts), fixture.batch)(n) == "" for n in some)


def test_only_the_reader_of_this_package_has_maps_to_look_for(small, facts, fixture):
    """Regression: a pretrained reader cuts its windows into eight patches; asking it for the patches of the multiscale reader ended in an IndexError"""
    net = stirred(facts)
    assert audit.seen_in([(fixture.batch, False)], net, small.study.supervision)["maps"]
    net.backbone.local.native["signal"] = torch.nn.Identity()
    assert audit.seen_in([(fixture.batch, False)], net, small.study.supervision)["maps"] == set()
