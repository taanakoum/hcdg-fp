"""The gradient audit: every loss moves what it should and nothing else, and the audit itself notices a network that is broken on purpose."""

import math

import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, pretrain
from wp13_evidence.v5 import audit, model, train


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
    net = stirred(facts, graph=0, domain=False, local=False)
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
    for more in (dict(), dict(routing="attention", experts=1, decoder=2), dict(signal="quality", local=False), dict(evidence=True), dict(faithful=False), dict(graph=0), dict(effects="rank16"), dict(weights="equal")):
        net = stirred(facts, **more)
        names = [n for n, _ in net.named_parameters()]
        for loss, prefixes in audit.reach(net.config).items():
            assert all(any(audit._within(n, (p,)) for n in names) for p in prefixes), (more, loss, prefixes)
    assert train.NEW[-1] == "heads"
