"""The arm whose future scores reach the encoders (II.6), on SYNTHETIC tools with a tiny vision network in the place of the pretrained one."""

import copy
from types import SimpleNamespace

import numpy as np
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
from wp12_research.v4 import config, end_to_end, pipeline



@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    patch.setattr(tr, "exact_static", lambda data, c, individual=True, error=0.0: dict(kappa=0.05, sigma=4.0, mu=4.2, sigma_u=0.4, w0_mean=12.0, w0_sd=4.0, log_evidence=0.0))
    patch.setattr(en, "load", lambda name, device="cpu", dtype=None: tiny())
    records, scope, _, labels, _ = fixture.setting("positive", tools=8)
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
        assert f"watched-{k}" not in c.before(f"applied-{k}") and len(c.before(f"applied-{k}")) == len(c.parts) - 1  # nor did its own stopping time help
        b = pipeline.basis(f"applied-{k}", c.settings, c.up, 17, c.store, c.hardware, [int(v) for v in part], False)
        assert not {tuned.scope.fit[int(v)].key for v in part} & {a.key for a in b.up.data.scope.fit} and not set(map(int, part)) & set(b.round.train)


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
    assert {f"{k}/{d}" for k, v in made.items() for d in v} <= there and len(made["v4-copies"]) == 2 * (2 * len(tuned.out.up.data.fitted_reader["report"]["joint"]["copies"]) + 1) and len(made["v4-encoders"]) == 1


def test_a_stopped_copy_goes_on_from_what_is_stored(tuned):
    n = len(list(tuned.stages.root.rglob("CHECKPOINT.json")))
    again = tuned.fit("end_to_end", "encoders")
    assert again["joint"]["copies"] == copy.deepcopy(tuned.out.up.data.fitted_reader["report"]["joint"]["copies"]) and len(list(tuned.stages.root.rglob("CHECKPOINT.json"))) == n


def test_a_store_without_activations_is_refused(tuned):
    plain = fixture.FixtureStore(tuned.records)
    with pytest.raises(ContractError, match="cache stage"):
        end_to_end.fit_end_to_end(tuned.config, "end_to_end", tuned.config.arm("end_to_end"), tuned.up, tuned.scope, 17, tuned.stages, plain, "cpu", lambda m: None)
