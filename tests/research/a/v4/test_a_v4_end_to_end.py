"""The arm whose future scores reach the encoders (II.6), on SYNTHETIC tools with a tiny vision network in the place of the pretrained one."""

import copy
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from p14_common import api
from p14_common.contracts import ContractError
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from test_a_joint import Store, network, tiny  # noqa: F401  (network puts the tiny encoder in the place of the real one)
from wp12_research import encoders as en
from wp12_research import fixture, joint, run
from wp12_research import train as tr
from wp12_research.v4 import audit, config, end_to_end, pipeline, training


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setattr(tr, "exact_static", lambda data, c, individual=True, error=0.0: dict(kappa=0.05, sigma=4.0, mu=4.2, sigma_u=0.4, w0_mean=12.0, w0_sd=4.0, log_evidence=0.0))
    patch.setattr(en, "load", lambda name, device="cpu", dtype=None: tiny())
    records, scope, _, labels, _ = fixture.setting("positive", tools=10)
    store, c = Store(records), config.fixture(config.read("configs/research/a/v4/full.yaml"))
    c.losses.update(updates=1, adapters=dict(c.losses["adapters"], groups=3), stages={k: dict(v, epochs=1) for k, v in c.losses["stages"].items()})
    v31 = run.settings(run.read_config("configs/research/a/fixture.yaml"))
    v31["reader"].update(kind="neural", pretrain_epochs=1, epochs=1, warmup=1, groups=1)
    stages, known = tr.Stages(tmp_path_factory.mktemp("copies"), "x"), {}
    fit = lambda arm, until=None, **more: pipeline.fit_arm(c, arm, scope, 17, stages, v31, "synthetic", store, labels, records.records, records.links, log=lambda m: None, until=until, known=known, **more)
    fit("end_to_end", "copy:watched-0")
    up = next(iter(known.values()))
    before = {k: v.clone() for k, v in up.data.fitted_reader["reader"].describer.state_dict().items()}, {k: v.copy() for k, v in up.data.fitted_reader["z"].items()}
    out = fit("end_to_end")
    yield SimpleNamespace(records=records, scope=scope, store=store, out=out, up=up, before=before, stages=stages, fit=fit, config=c)
    patch.undo()


def test_every_part_is_read_by_a_copy_that_never_saw_it(tuned):
    joint_ = tuned.out.up.data.fitted_reader["report"]["joint"]
    held = [t for c in joint_["copies"] for t in c["held"]]
    assert sorted(held) == list(range(len(tuned.scope.fit))) and len(joint_["copies"]) >= 3 and joint_["native_parameters"] > 0
    c = end_to_end.Copies(tuned.config, "end_to_end", tuned.config.arm("end_to_end"), tuned.up, tuned.scope, 17, tuned.stages, tuned.store, "cpu", lambda m: None)
    for k, part in enumerate(c.parts):
        assert c.needs(f"applied-{k}", len(c.parts)) == [f"inner-{k}"]
        for name in (f"applied-{k}", f"inner-{k}"):  # the copy that reads the part, and the one that says how long it trains: neither its weights nor its stopping
            b = pipeline.basis(name, c.settings, c.up, 17, c.store, c.hardware, *c.without(name, c.parts))
            assert not {tuned.scope.fit[int(v)].key for v in part} & {a.key for a in b.up.data.scope.fit} and not set(map(int, part)) & {*b.round.train, *b.round.left}
            assert bool(b.round.left) == name.startswith("inner")
    assert [c["used"] for c in joint_["copies"]] == [c.one(f"inner-{k}")["epochs"] for k in range(len(c.parts))]


def test_adapters_move_first_native_blocks_last_and_nothing_else_of_the_encoder(tuned):
    """Early stopping may choose no epoch at all on tools this small, so one epoch of each stage is asked for here."""
    c = end_to_end.Copies(tuned.config, "end_to_end", tuned.config.arm("end_to_end"), tuned.up, tuned.scope, 17, tuned.stages, tuned.store, "cpu", lambda m: None)
    t = c.one("applied-0")["make"]()
    tail, heads = t.tails["tool_photo"], t.encoder
    train = [i for i in range(len(tuned.scope.fit)) if i not in set(map(int, c.parts[0]))]
    now = lambda m: {k: v.detach().clone() for k, v in m.state_dict().items()}
    changed = lambda a, m: {k for k, v in m.state_dict().items() if not torch.equal(v, a[k])}
    a, h, w = now(tail), now(heads), now(t.model)
    t.run("joint", train, (), 1, None)
    moved = changed(a, tail)
    assert moved and all(k.endswith((".up", ".down")) for k in moved) and changed(h, heads) and changed(w, t.model)
    assert not [k for k in changed(h, heads) if k.startswith(end_to_end.FROZEN)]
    a = now(tail)
    t.run("final", train, (), 1, None)
    assert any(not k.endswith((".up", ".down")) for k in changed(a, tail))


def test_the_other_arms_keep_their_reader(tuned):
    r = tuned.out.up.data.fitted_reader["reader"]
    assert isinstance(r, joint.JointReader) and set(r.tails) == {"tool_photo"}
    state, z = tuned.before
    old = tuned.up.data.fitted_reader
    assert all(torch.equal(v, state[k]) for k, v in old["reader"].describer.state_dict().items()) and all(np.array_equal(old["z"][k], v, equal_nan=True) for k, v in z.items())
    assert any(not np.array_equal(tuned.out.up.data.fitted_reader["z"][k], v, equal_nan=True) for k, v in z.items()) and tuned.out.up.data.reader_digest != tuned.up.data.reader_digest


def test_it_forecasts_and_names_every_copy_it_was_made_from(tuned):
    asset = tuned.scope.predict[0]
    mine = [r for r in tuned.records.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    q = queries(mine, asset)[3]
    p = api.predict(visible_prefix(mine, [k for k in tuned.records.links if k.child in own], q, None, REGISTRY), tuned.out.forecaster(tuned.store, draws=32), "natural", None)
    assert not p.failed
    made = tuned.out.report["checkpoints"]
    there = {p.parent.parent.name + "/" + d for p in tuned.stages.root.rglob("CHECKPOINT.json") for d in [__import__("json").loads(p.read_text(encoding="utf-8"))["digest"]]}
    assert {f"{k}/{d}" for k, v in made.items() for d in v} <= there and len(made["v4-copies"]) == 2 * (3 * len(tuned.out.up.data.fitted_reader["report"]["joint"]["copies"]) + 1) and len(made["v4-encoders"]) == 1


def test_training_and_forecast_describe_a_recording_alike(tuned):
    """The copies that read the parts are pretrained apart, each in a basis of its own; the history network must see that of the packaged reader."""
    d = tuned.out.up.data
    reader = copy.copy(d.fitted_reader["reader"])
    reader.scaler = d.scaler
    for e in d.events[:3]:
        here = d.fitted_reader["vector"][e.asset]
        assert np.std(here) > 0.01 and np.allclose(here, reader(e, {i: tuned.store[i] for i in e.ids})[1], atol=1e-4)


def test_a_stopped_copy_goes_on_from_what_is_stored(tuned):
    n = len(list(tuned.stages.root.rglob("CHECKPOINT.json")))
    again = tuned.fit("end_to_end", "encoders")
    assert again["joint"]["copies"] == copy.deepcopy(tuned.out.up.data.fitted_reader["report"]["joint"]["copies"]) and len(list(tuned.stages.root.rglob("CHECKPOINT.json"))) == n


def test_a_store_without_activations_is_refused(tuned):
    plain = fixture.FixtureStore(tuned.records)
    with pytest.raises(ContractError, match="cache stage"):
        end_to_end.fit_end_to_end(tuned.config, "end_to_end", tuned.config.arm("end_to_end"), tuned.up, tuned.scope, 17, tuned.stages, plain, "cpu", lambda m: None)


def test_the_audit_reaches_heads_maps_and_native_blocks(tuned, tmp_path, monkeypatch):
    """The copy that tunes the encoders is audited in the stages that do it: everything that may learn does, and the density of the readings reaches none of it."""
    monkeypatch.setattr(audit, "SIZES", (32, 16))
    monkeypatch.setattr(audit, "worth", lambda trainer, tl: {})
    trainer = tuned.fit("end_to_end", "copies")["copies"].ready("all")
    r = audit.examine(trainer, dict(arm="end_to_end", fold=0, seed=17), tmp_path, lambda m: None, ["joint", "final"], ["encoder.level", "encoder.pool", "tails.tool_photo.maps", "tails.tool_photo.native"])
    assert r["passed"], r["problems"]
    rows = pq.read_table(tmp_path / "gradient_audit.parquet").to_pylist()
    of = lambda stage, module, loss: next(x for x in rows if (x["stage"], x["module"], x["loss"]) == (stage, module, loss))
    heads = {x["module"] for x in rows if x["module"].startswith("encoder.")} - {f"encoder.{n}" for n in end_to_end.FROZEN}
    assert heads and all(of(s, m, "total")["trainable"] and of(s, m, "total")["gradient_norm"] > 0 and of(s, m, "total")["relative_update"] > 0 for s in ("joint", "final") for m in heads | {"tails.tool_photo.maps"})
    assert not of("joint", "tails.tool_photo.native", "total")["trainable"] and of("final", "tails.tool_photo.native", "total")["gradient_norm"] > 0
    assert all(x["gradient_norm"] == 0 and x["reason"] for x in rows if x["loss"] == "gen" and x["module"].startswith(audit.ENCODERS))
    assert r["new_process"]["code"] == 0 and r["new_process"]["largest_difference"]["readings"] <= audit.READINGS and all(max(v.values()) > 0 for v in r["perturbation"].values())

    trainer = tuned.fit("end_to_end", "copies")["copies"].ready("all")  # a head whose gradient is cut stays a finding, however many batches are tried
    one = dict(x=torch.ones(1))
    for m in trainer.encoder.level.values():
        monkeypatch.setattr(m, "forward", lambda x, first=m.forward: first(x).detach())
    for p in trainer.whole.parameters():
        p.requires_grad_(True)
    found = audit.audited_step(trainer, "joint", 17, {k: v.clone() for k, v in trainer.whole.state_dict().items()}, one, lambda: one)[2]
    assert "encoder.level" in found["dormant"] and "encoder.level under total" in found["zero_without_reason"]

    first = training.Trainer.terms  # the mistake that the objective is written against: the density trains what makes the readings

    def leaky(self, plan, T, picked, rng, noise, tau, particles, marks=None, robust=True, live=None, record=False, lent=None):
        parts, facts = first(self, plan, T, picked, rng, noise, tau, particles, marks, robust, live, record, lent)
        if live is not None and "gen" in parts and any(z.requires_grad for z in live):
            parts["gen"] = parts["gen"] + 1e-3 * sum((z ** 2).mean() for z in live)
        return parts, facts
    monkeypatch.setattr(training.Trainer, "terms", leaky)
    r = audit.examine(tuned.fit("end_to_end", "copies")["copies"].ready("all"), dict(arm="end_to_end", fold=0, seed=17), tmp_path, lambda m: None, ["joint"], [])
    assert any("reaches what is closed to it" in p and "encoder.level under gen" in p for p in r["problems"]) and any("a gradient reaches what it may not" in p for p in r["problems"])
