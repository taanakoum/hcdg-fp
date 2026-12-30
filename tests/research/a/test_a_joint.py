"""End-to-end tuning on SYNTHETIC tools: a tiny vision network stands for the pretrained one, everything else is the real code."""

import copy

import numpy as np
import pytest
import torch

from p14_common.synthetic import REGISTRY
from test_a_train import forecasts, quick_grid  # noqa: F401  (quick_grid replaces the slow exact fit)
from wp12_research import encoders as en
from wp12_research import fixture, joint, readers
from wp12_research import train as tr

torch.set_num_threads(2)


def tiny():
    from transformers import Dinov2Config, Dinov2Model
    torch.manual_seed(3)
    return Dinov2Model(Dinov2Config(hidden_size=24, num_hidden_layers=12, num_attention_heads=2, mlp_ratio=2, image_size=56, patch_size=14)).eval().requires_grad_(False)


class Store(fixture.FixtureStore):
    """The synthetic store, with photos seen by the tiny network and its activations in front of the last two blocks."""
    image_grid, keys, quality = 16, {"tool_photo": "tiny"}, None

    def __init__(self, c):
        super().__init__(c)
        m = tiny()
        for k, v in c.payloads.items():
            if not isinstance(v, str) and np.shape(v)[0] != 3:
                x = torch.as_tensor(np.asarray(v, np.float32)).permute(2, 0, 1)[None]
                self.items[k] = dict(tokens=en.dino_tokens(m, x)[0].numpy(), valid=np.ones(16, bool), trunk=joint.trunk("dinov2", m, x)[0].numpy(), patches=np.ones(16, bool))
        self.digest += "-tiny"

    def widths(self):
        return fixture.WIDTHS | dict(tool_photo=("image", 24))


@pytest.fixture(autouse=True)
def network(monkeypatch):
    monkeypatch.setattr(en, "load", lambda name, device="cpu", dtype=None: tiny())


@pytest.mark.parametrize("mode", ["frozen", "lora", "blocks"])
def test_the_tail_continues_the_trunk_and_moves_only_what_it_may(mode):
    m, x = tiny(), torch.rand(3, 3, 56, 56)
    h, whole = joint.trunk("dinov2", m, x), en.dino_tokens(m, x)
    t = joint.Tail("dinov2", mode, 4)
    assert torch.allclose(t(h), whole, atol=1e-6) and len(t.blocks) == 2
    before = {k: v.clone() for k, v in t.state_dict().items()}
    if mode == "frozen":
        assert t.trained() == []
        return
    opt = torch.optim.SGD(t.trained(), lr=0.1)
    for _ in range(2):  # the second low-rank factor starts at zero, so the first one moves from the second step on
        opt.zero_grad()
        t(h).pow(2).mean().backward()
        opt.step()
    moved = {k for k, v in t.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and (mode == "blocks" or all(k.endswith((".up", ".down")) for k in moved))


@pytest.fixture(scope="module")
def started(tmp_path_factory):
    """A neural reader and the law on top of it, for the end-to-end stage to start from."""
    patch = pytest.MonkeyPatch()
    patch.setattr(tr, "exact_static", lambda data, c, individual=True, error=0.0: dict(kappa=0.05, sigma=4.0, mu=4.2, sigma_u=0.4, w0_mean=12.0, w0_sd=4.0, log_evidence=0.0))
    patch.setattr(en, "load", lambda name, device="cpu", dtype=None: tiny())
    c, scope, _, labels, out = fixture.setting("positive", 1)
    small = tr.configure(dict(reader=dict(kind="neural", pretrain_epochs=1, epochs=2, warmup=1), process=dict(kind="ou", steps=0), law=dict(steps=10, paths=4, history="graph", window=8),
                              forecast=dict(steps=0, bridge=False), filter=dict(particles=32, nodes=5),
                              joint=dict(mode="lora", rank=2, steps=4, every=2, live=3, paths=8, particles=8, nodes=3, landmarks=3)))
    stages = tr.Stages(tmp_path_factory.mktemp("stages"), "test")
    world = (c, scope, Store(c), labels, out, stages)
    m = tr.fit(scope, small, 17, stages, "synthetic", world[2], labels, c.records, c.links, log=lambda _: None)
    first = tr.fit(scope, tr.configure(small, dict(joint=dict(mode="off"))), 17, stages, "synthetic", world[2], labels, c.records, c.links, log=lambda _: None)
    yield world, small, m, first
    patch.undo()


def test_the_joint_stage_gives_a_tuned_reader_and_a_law_fitted_again(started):
    world, small, m, first = started
    r, info = m.parts.reader, m.report["joint_fit"]["joint"]
    assert isinstance(r, joint.JointReader) and set(r.tails) == {"tool_photo"} and info["mode"] == "lora" and info["native_parameters_trained"] == 2 * 2 * 2 * 2 * 24
    assert len(info["folds"]) == 3 and all(len(f["watch"]) == 3 for f in info["folds"]) and info["steps"] % 2 == 0
    assert all(f["used"] % 2 == 0 and not set(f["held"]) & set(f["stopped_by"]) for f in info["folds"])  # a group does not say how long its own reader trains
    z = [np.concatenate([v[a.key] for a in m.data.assets]) for v in (m.data.fitted_reader["z"], first.data.fitted_reader["z"])]
    assert np.array_equal(np.isfinite(z[0]), np.isfinite(z[1])) and m.parts.digest != first.parts.digest
    assert not any(p.failed for p in forecasts(world, m))


def test_registered_joint_exports_are_from_complete_disjoint_fits(started):
    (cohort, scope, store, labels, _, stages), settings, _, _ = started
    strict = tr.configure(settings, dict(reader=dict(strict_exports=True, epochs=1), joint=dict(steps=1, every=1)))
    fitted = tr.fit(scope, strict, 17, stages, "synthetic", store, labels, cohort.records, cohort.links, log=lambda _: None)
    folds = fitted.report["joint_fit"]["isolated_exports"]
    assert {v for group in folds for v in group["held"]} == {a.key for a in scope.fit}
    assert all(set(g["fit"]).isdisjoint(g["held"]) and g["reader"] for g in folds)


def test_a_stage_that_is_off_changes_no_identity():
    c = tr.configure()
    assert "joint" not in tr.identity(c) and tr.identity(tr.configure(dict(joint=dict(mode="off", rank=16)))) == tr.identity(c)
    assert tr.identity(tr.configure(dict(joint=dict(mode="lora", rank=16)))) != tr.identity(tr.configure(dict(joint=dict(mode="lora", rank=8))))


def step(started, **weights):
    """Parameter changes of one plain gradient step: (tails, encoder, law), and the terms."""
    world, small, m, first = started
    d, s = first.data, small["joint"] | dict(landmarks=12) | weights
    rows, _, _, baseline, _ = tr.prepared(d, small["reader"])
    names = readers.NeuralSettings.__dataclass_fields__
    losses = readers.Losses(rows, readers.NeuralSettings(**{k: v for k, v in small["reader"].items() if k in names}), 40.0, 20.0, np.full(3, 8.0), "cpu", np.zeros(3))
    torch.manual_seed(0)
    tails = {"tool_photo": joint.Tail("dinov2", "lora", 2)}
    with torch.no_grad():
        tails["tool_photo"].trained()[1].normal_(0, 0.01)
    enc = copy.deepcopy(first.parts.reader.encoder).requires_grad_(True)
    prox = [tr.Proxies(*(d.fitted_reader[k][a.key] for k in ("z", "sd", "vector"))) for a in d.assets]
    o = joint.Objective(d, prox, first.parts, rows, losses, joint.Batches(rows, d.store, d.sources, "cpu", tails), d.fitted_reader["calibrator"], s, 5)
    law = tuple(copy.deepcopy(v).requires_grad_(True) for v in (first.parts.process, first.parts.observation, first.parts.graph))
    groups = [[p for t in tails.values() for p in t.trained()], list(enc.parameters()), [p for v in law for p in v.parameters()]]
    before = [[p.detach().clone() for p in g] for g in groups]
    lives = [t for t, v in enumerate(d.remaining()) if len(v) > 2]
    pick = sorted((lives + [t for t in range(len(d.assets)) if t not in lives])[:2])
    terms, norms = joint.update(o, law, enc, tails, pick, torch.optim.SGD([p for g in groups for p in g], lr=1.0), np.random.default_rng(1), 0, {}, clip=1e9)
    return [torch.cat([(p.detach() - b).flatten().double() for p, b in zip(g, old)]) for g, old in zip(groups, before)], terms


def test_all_five_terms_reach_their_part_and_the_density_only_the_law(started):
    (tail, encoder, law), terms = step(started)
    assert set(terms) == {"energy", "event", "proxy", "rank", "align"} and all(np.isfinite(v) for v in terms.values())
    sizes = [float(v.abs().max()) for v in (tail, encoder, law)]
    assert min(sizes) > 0, sizes
    (tail2, encoder2, law2), _ = step(started, proxy=50.0)
    assert torch.equal(tail, tail2) and torch.equal(encoder, encoder2) and not torch.allclose(law, law2)
    (tail3, *_), _ = step(started, rank_weight=0.0, align_weight=0.0)
    assert float(tail3.abs().max()) > 0  # future wear alone reaches the last blocks, through the filter
