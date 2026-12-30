"""A network on assets of a machine that it never saw: how much of it may change, what each way of using a support changes, and who may see which label.
The numbers of these tiny networks mean nothing."""

import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, study
from wp13_evidence.v5 import config, design, farm, jobs, model, report, train, transfer, tuning

FILES = Path(__file__).resolve().parents[4] / "configs" / "research" / "b" / "v5"
SIZE = dict(arm=design.SHARED, dims=DIMS, dim=32, heads=4, layers=2, expansion=64, native_signal="multiscale", dropout=0.0, expert_dropout=0.0, draws=(1, 1), experts=2, graph=1)


def stirred(net, seed, by=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in net.parameters():
            p += by * torch.randn(p.shape, generator=g)
    return net


@pytest.fixture(scope="module")
def source(small, facts):
    """(network that stands for a trained one, its scales, its scope). It knows the first three assets; the others are the target."""
    return stirred(model.build_model(SIZE, facts, encoders=facts.features, seed=17), 5).eval(), small.study.fitted, small.world.scope.digest


# how much of the history may change

@pytest.mark.parametrize("how", ["lora8", "lora16", "lora"])
def test_maps_of_low_rank_start_at_zero_and_end_in_the_weights(small, source, how):
    net, b = copy.deepcopy(source[0]), small.pack([2, 5])
    names, before = list(net.state_dict()), {k: v.clone() for k, v in net.state_dict().items()}
    with torch.no_grad():
        want = net(b).params
        rank = tuning.prepare(net, how, 5000)
        assert all(torch.equal(v, want[k]) for k, v in net(b).params.items())  # nothing has changed yet
    maps = [m for _, _, m in tuning.maps(net) if isinstance(m, tuning.LoRA)]
    assert maps and rank == {"lora8": 8, "lora16": 16}.get(how, rank)
    if how == "lora":  # as many new numbers as asked for, up to half a rank
        per = sum(m.base.in_features + m.base.out_features for m in maps)
        assert abs(sum(m.down.numel() + m.up.numel() for m in maps) - 5000) <= per / 2
    trained = train.freeze(net, ("backbone",), how)
    learns = {n for n, p in net.named_parameters() if p.requires_grad}
    assert learns and all(n.rsplit(".", 1)[1] in ("down", "up") for n in learns) and len(trained) == len(maps)
    with torch.no_grad():
        for m in maps:
            m.up += 0.01
        want = net(b).params
        assert tuning.merge(net) == len(maps)
        assert list(net.state_dict()) == names and all(torch.allclose(v, want[k], atol=1e-4, rtol=1e-4) for k, v in net(b).params.items())
    moved = {n for n, v in net.state_dict().items() if not torch.equal(v, before[n])}
    assert moved and all(n.startswith("backbone.blocks.") and n.endswith(".weight") for n in moved)


def test_a_matched_rank_never_exceeds_the_layer(source):
    assert tuning.matched(source[0], 10 ** 9) == 32


def test_what_learns_under_every_tuning(source):
    net = copy.deepcopy(source[0])
    learns = lambda how: (train.freeze(net, ("backbone",), how), {n for n, p in net.named_parameters() if p.requires_grad})[1]
    last = f"backbone.blocks.{len(net.backbone.blocks) - 1}."
    with pytest.raises(ValueError, match="backbone"):  # a fit in which nothing learns is a mistake
        learns("frozen")
    assert all(n.startswith((last, "backbone.norm.")) for n in learns("final")) and any(n.startswith(last) for n in learns("final"))
    assert learns("full") == {f"backbone.{n}" for n, _ in net.backbone.named_parameters()}
    with pytest.raises(ValueError, match="unknown tuning"):
        tuning.prepare(net, "lora9000x")
    with pytest.raises(ValueError, match="number of parameters"):
        tuning.prepare(net, "lora")


# one way after the other

class Pretended:
    """What `transfer.adapt` asks of a job"""

    def __init__(self, folder, small, options=None):
        self.small, self.folder = small, folder
        self.row = SimpleNamespace(budget=dict(epochs=2, steps=1) | (options or {}), seed=17)
        self.world, self.source = SimpleNamespace(readers=small.world.readers, cohorts={"synthetic": small.cohort}), small.world.scope
        self.config = SimpleNamespace(hardware=dict(amp="off"), losses=dict(rates=dict(new=1e-2, adapter=1e-2, native=1e-2)), batch=dict(assets=2, queries=3))
        self.scope, self.device, self.stop_after, self.studies = SimpleNamespace(fold=0), "cpu", None, []

    def study(self, scope, fitted=None, validation=()):
        s = study.Study({"synthetic": self.small.cohort}, scope, self.small.world.readers, None, validation, fitted)
        self.studies.append(s)
        return s

    def step_folder(self):
        return self.folder


@pytest.mark.parametrize("way", [w for w in transfer.WAYS])
def test_every_way_changes_what_it_says_and_nothing_else(tmp_path, small, source, way):
    net, scales, said = source
    before, w = {k: v.clone() for k, v in net.state_dict().items()}, transfer.WAYS[way]
    support, evaluation = small.cohort.assets[3:5], small.cohort.assets[5:]
    job = Pretended(tmp_path, small)
    out, s, code, log = transfer.adapt(job, net, scales, w, support, evaluation, said)
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())  # the network of the source stays as it was
    for used in job.studies:  # no asset that will be judged is ever a training or a validation asset
        assert {*used.training, *used.validation} <= set(support)
    now = out.state_dict()
    same = {k for k in now if k in before and now[k].shape == before[k].shape and torch.equal(now[k], before[k])}
    group = lambda *names: {k for k in now if k.split(".")[0] in names}
    history = group("backbone")
    if w.start == "fresh":
        assert len(same & history) < len(history) / 2, "the source is still in it"
        assert set(log["support"]) and log["chosen"]
        return
    moved = {k for k in now if k not in same and not k.startswith("heads.")}
    parts = {n for n, ms in out.groups().items() for m in ms for p in m.parameters() for k, q in out.named_parameters() if q is p and k in moved}
    allowed = {"queries", "heads"} | set(w.learns) | ({"backbone"} if w.tune != "frozen" else set())
    assert parts <= allowed, parts - allowed
    assert any(k in moved for k in history) == (w.tune != "frozen")
    assert (code is not None and code.count == 2) if w.code else code is None
    assert log["trained"] == log["epoch"] and set(log["support"]) <= set(log["tasks"]) and (log["rank"] is None) == (not w.tune.startswith("lora"))


def test_an_asset_does_not_describe_itself(tmp_path, small, source, monkeypatch):
    """The code in training comes from the other support assets, as it will for an asset of the evaluation"""
    seen, real = [], transfer.Memory.__call__

    def spy(self, assets):
        seen.append(tuple(assets))
        return real(self, assets)
    monkeypatch.setattr(transfer.Memory, "__call__", spy)
    net, scales, said = source
    support = small.cohort.assets[2:5]
    s = transfer.study_on(Pretended(tmp_path, small), scales, common.splits.FitScope("transfer", support, small.cohort.assets[5:], (), 0))
    made = transfer.network(net, s, small.world.readers, transfer.WAYS["code"], 17, "synthetic", small.world.scope.digest, said)
    transfer.fit(made, s, transfer.WAYS["code"], dict(epochs=1, steps=4), 17, fixed=1, folder=tmp_path / "one", assets=2, queries=2)
    assert seen and all(len(v) == 2 for v in seen)


def test_the_same_support_twice_gives_the_same_network(tmp_path, small, source):
    net, scales, said = source
    one, two = (transfer.adapt(Pretended(tmp_path / n, small), net, scales, transfer.WAYS["adapter"], small.cohort.assets[4:5], small.cohort.assets[5:], said)[0].state_dict() for n in "ab")
    assert all(torch.equal(one[k], two[k]) for k in one)


def test_an_arm_without_a_code_says_so(tmp_path, small, facts):
    plain = model.build_model(dict(SIZE, **design.BARE, domain=False, local=False) if "domain" not in design.BARE else dict(SIZE, **design.BARE), facts, encoders=facts.features, seed=17)
    assert plain.domain is None
    with pytest.raises(common.contracts.Unsupported, match="domain code"):
        transfer.adapt(Pretended(tmp_path, small), plain, small.study.fitted, transfer.WAYS["code"], small.cohort.assets[4:5], small.cohort.assets[5:], small.world.scope.digest)


# the list

@pytest.fixture(scope="module")
def planned():
    c = config.load(FILES / "transfer.yaml").fixture(["v5"])
    w = jobs.world_of(c)
    return c, w, jobs.plan(c, w, "code:x")


def test_support_sets_are_shared_and_never_judged(planned):
    c, w, p = planned
    rows = {r.run_id: r for r in p.rows}
    some = [r for r in p.rows if r.stage in ("adapt", "embed")]
    assert {r.budget["way"] for r in some} == set(transfer.NAMES)
    by = {}
    for r in some:
        base = rows[r.depends_on[0]]
        fit, judged, seen = ({a["name"] for a in v} for v in (r.scope["fit"], r.scope["predict"], base.scope["fit"]))
        assert not judged & seen
        if r.budget["support"]:
            assert len(fit) == r.budget["support"] and not fit & seen and not fit & judged
            by.setdefault((r.scope["fold"], r.budget["draw"]), []).append((r.budget["support"], r.budget["way"], frozenset(fit), frozenset(judged)))
    for v in by.values():
        assert len({judged for *_, judged in v}) == 1  # one draw: one evaluation for all budgets and ways
        assert len({(n, fit) for n, _, fit, _ in v}) == len({n for n, *_ in v})
        sets = [next(fit for k, _, fit, _ in v if k == n) for n in sorted({n for n, *_ in v})]
        assert all(a < b for a, b in zip(sets, sets[1:]))  # a larger support contains the smaller one
    seal = next(r for r in p.rows if r.stage == "seal")
    assert {r.run_id for r in some} <= set(seal.depends_on)


def test_every_target_is_a_whole_group(planned):
    c, w, p = planned
    device = w.cohorts["synthetic"].device
    joint = next(r for r in p.rows if r.stage == "joint")
    known = lambda rows: {device[a] for a in w.cohorts["synthetic"].assets if a.key in {r["name"] for r in rows}}
    assert known(joint.scope["fit"]) and known(joint.scope["predict"])
    assert not known(joint.scope["fit"]) & known(joint.scope["predict"])


def test_the_transfer_section_is_checked():
    import yaml
    main = yaml.safe_load((FILES / "transfer.yaml").read_text(encoding="utf-8"))
    parts = {k: yaml.safe_load((FILES / main["include"][k]).read_text(encoding="utf-8")) for k in config.PARTS}
    fine = config.Config(main, parts)
    assert fine.arms["transfer"]["draws"] == 10 and fine.arms["transfer"]["budgets"] == [0, 1, 2, 4, 8]
    change = lambda **more: config.Config(main, dict(parts, arms=dict(parts["arms"], transfer=dict(parts["arms"]["transfer"], **more))))
    for more, message in ((dict(ways=["zero", "magic"]), "magic"), (dict(arms=["v3"]), "v3"), (dict(ways=["zero", "adapter"]), "both of"), (dict(shots=3), "unknown")):
        with pytest.raises(ValueError, match=message):
            change(**more)
    with pytest.raises(ValueError, match="whole data set"):
        full = config.load(FILES / "full.yaml")
        config.Config({k: v for k, v in full.raw.items() if k not in config.PARTS}, dict({k: full.raw[k] for k in config.PARTS}, arms=dict(full.raw["arms"], transfer=dict(parts["arms"]["transfer"]))))


# tables

def row(way, draw, support, loss, asset="synthetic/a", seed=17, budget=2, task="wear.synthetic"):
    return dict(task=task, dataset="synthetic", arm="v5", seed=seed, fold=0, draw=draw, budget=budget, way=way, support={} if support is None else {task: support}, per_asset={asset: loss})


def test_to_borrow_or_not_is_decided_inside_the_support():
    rows = [row("adapter", 0, 0.5, 9.0), row("twin", 0, 0.7, 1.0), row("adapter", 1, 0.9, 3.0), row("twin", 1, 0.4, 2.0), row("adapter", 2, 0.5, 4.0), row("twin", 2, 0.5, 5.0), row("adapter", 3, None, 6.0), row("twin", 3, None, 1.0)]
    found = {r["draw"]: r for r in transfer.choices(rows)}
    assert [found[d]["borrowed"] for d in range(4)] == [True, False, True, True]  # ties and an unknown loss stay with the shared network
    assert [next(iter(found[d]["per_asset"].values())) for d in range(4)] == [9.0, 2.0, 4.0, 6.0]  # even where the evaluation says otherwise
    t = {r["way"]: r for r in transfer.table(rows)}
    assert t["choice"]["loss"] == pytest.approx(21 / 4) and t["choice"]["borrowed"] == 0.75 and t["adapter"]["regret"] == pytest.approx((8 + 1 - 1 + 5) / 4) and "regret" not in t["twin"]


def test_regret_compares_the_same_draws_only():
    rows = [row("adapter", 0, 0.5, 2.0), row("adapter", 1, 0.5, 100.0), row("twin", 0, 0.5, 1.5)]
    t = {r["way"]: r for r in transfer.table(rows)}
    assert t["adapter"]["regret"] == pytest.approx(0.5) and t["adapter"]["worse"] == 1 and t["adapter"]["compared"] == 1
    assert transfer.paired(rows, "twin", "adapter") == [("synthetic", "wear.synthetic", "v5", 2, {"synthetic/a": pytest.approx(-0.5)})]


def test_borrowing_is_reported_with_its_sign():
    many = [r for i in range(8) for r in (row("shared", 0, 0.5, 2.0 + 0.01 * i, f"synthetic/{i}"), row("code", 0, 0.5, 1.0, f"synthetic/{i}"), row("adapter", 0, 0.9, 3.0, f"synthetic/{i}"), row("twin", 0, 0.5, 1.0, f"synthetic/{i}"))]
    by = {}
    for r in many:
        k = r["way"]
        by.setdefault(k, dict(r, per_asset={}))["per_asset"].update(r["per_asset"])
    said = {(r["control"], r["candidate"]): r for r in report.borrowing([*by.values()])}
    assert said["v5/shared", "v5/code"]["verdict"] == "holds" and said["v5/shared", "v5/adapter"]["verdict"] == "refuted in sign" and said["v5/twin", "v5/choice"]["verdict"] == "not shown to be worse"


# what the data cannot answer

def test_no_answer_is_no_failure(tmp_path):
    """BLOCKED with its reason, no second try, and what stands on it is not called a failure either"""
    one, two, three, four = (SimpleNamespace(run_id=i, stage="x", output=f"x/{i}", depends_on=d) for i, d in (("one", ()), ("two", ("one",)), ("three", ()), ("four", ("one", "three"))))
    board = farm.Board(tmp_path / "farm", "test")
    assert farm.AGAIN["unsupported"] == 0
    board.fail("one", "unsupported", "no complete life")
    board.fail("three", "code", "Traceback")
    found = farm.states([one, two, three, four], board, tmp_path)
    assert found["one"] == found["two"] == "unsupported" and found["three"] == "failed" and found["four"] == "blocked"


def test_a_job_without_an_answer_writes_the_reason(planned, tmp_path, monkeypatch):
    c, w, p = planned
    c.values["output"] = str(tmp_path)
    row_ = next(r for r in p.rows if r.stage == "ssl")
    j = jobs.Job(c, p.rows, row_, w)

    def no(self):
        raise common.contracts.Unsupported("no_complete_life", "nobody died")
    monkeypatch.setattr(jobs.Job, "run_ssl", no)
    s = j.run()
    assert s["status"] == "BLOCKED" and "no_complete_life" in s["reason"] and json.loads((tmp_path / row_.output / "status.json").read_text(encoding="utf-8"))["status"] == "BLOCKED"


def test_a_target_that_the_network_knows_is_refused(planned):
    c, w, p = planned
    a = next(r for r in p.rows if r.stage == "adapt" and r.budget["support"])
    base = next(r for r in p.rows if r.run_id == a.depends_on[0])
    leak = dataclasses.replace(a, scope=dict(a.scope, fit=[base.scope["fit"][0], *a.scope["fit"][1:]]))
    j = jobs.Job(c, p.rows, jobs.Row.of(leak), w)
    j.needs = lambda *_: None
    with pytest.raises(common.contracts.ContractError, match="has seen it"):
        j.below()


def test_a_forecast_without_an_output_is_no_forecast(planned):
    """A network or a control that learned on other data sets has nothing to say about a new one"""
    c, w, p = planned
    j = jobs.Job(c, p.rows, next(r for r in p.rows if r.stage == "predict"), w)
    assert j.compatible(["wear.synthetic", "wear.matwi"]) == list(j.scope.predict)
    with pytest.raises(common.contracts.Unsupported, match="no_label_compatible_output"):
        j.compatible(["wear.matwi", "fault.bearing"])


def test_every_clock_of_a_log_reaches_the_network(small, facts):
    """Regression: NASA counts minutes. The history turns them into seconds, but the network was built for the clock of the log and refused it"""
    class Minutes:
        def __init__(self, unit, dataset):
            self.unit, self.dataset = unit, dataset

        def __getattr__(self, name):
            return getattr(small.study, name)

        def timeline(self, asset):
            return SimpleNamespace(queries=[SimpleNamespace(unit=self.unit, exposure=2.0, asset=SimpleNamespace(dataset=self.dataset))])
    said = {(u, d): train.facts_of(Minutes(u, d), small.world.readers).units for u, d in (("cutting_min", "nasa"), ("cutting_ks", "nonastreda"), ("cutting_s", "xjtu"), ("sensor_megasamples", "matwi"))}
    assert list(said.values()) == [("cutting_s",), ("cutting_s",), ("operating_s",), ("sensor_megasamples",)]
    for units in said.values():
        model.build_model(dict(SIZE, arm="v5"), dataclasses.replace(facts, units=units), encoders=facts.features, seed=17)
    with pytest.raises(model.Refused, match="unknown clocks"):
        model.build_model(dict(SIZE, arm="v5"), dataclasses.replace(facts, units=("cutting_min",)), encoders=facts.features, seed=17)


def test_a_target_without_a_shared_task_stops_no_label(facts):
    """Regression: the gains of teachers on milling were to be labelled, and the bearings that were held out share no task with them: every later stage failed instead of saying so"""
    job = SimpleNamespace(world=SimpleNamespace(cohorts={"cwru": None, "nasa": None}))
    asks = jobs.Job.asks(job, SimpleNamespace(fits={"life.nasa": facts.fits["life.synthetic"]}))
    assert set(asks) == {"nasa"} and {a.task for a in asks["nasa"]} == {"life.nasa"}


def test_the_support_of_every_class_is_counted_in_assets():
    """Faults that can coexist: bits of what was found, and marks for what nobody judged. An asset outside the support set counts for nothing."""
    from wp13_evidence import registry
    fault, life = registry.task("fault.bearing"), registry.task("life.xjtu")
    coded = lambda found, unjudged=0: float(found + (unjudged << len(fault.classes)))
    rows = {fault.name: {f"q{i}": (a, None, v) for i, (a, v) in enumerate((("a", coded(1)), ("a", coded(3)), ("b", coded(1, unjudged=2)), ("c", coded(8))))}, life.name: {"q": ("a", None, 60.0)}}
    s = SimpleNamespace(supervision=SimpleNamespace(tasks=(fault, life), rows=rows))
    assert transfer.shown(s, {"a", "b"}) == {fault.name: dict(inner_race=2, outer_race=1, ball=0, cage=0)}  # a lifetime has no classes


def test_a_budget_that_the_target_cannot_give_is_named():
    held = [common.splits.asset(f"cwru/b{i}") for i in range(10)]
    options = dict(budgets=[0, 1, 2, 4, 8], draws=10)
    assert transfer.refused(options, held) == [] and transfer.refused(options, held[:5]) == [8]
