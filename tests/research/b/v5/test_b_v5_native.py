"""The last block of a pretrained encoder, or maps of low rank in it, as a part of the network: same forecasts at the start, only the chosen part learns, small
checkpoints, no token from the cache behind its back. With the registered weights from the local cache; without them these tests are skipped."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from wp13_evidence import common, encoders, optim, pretrain, registry, study
from wp13_evidence.data import Payload
from wp13_evidence.v5 import config, design, jobs, model, native, train

FILES = Path(__file__).resolve().parents[4] / "configs" / "research" / "b" / "v5"
SPECS = registry.encoder_registry(native.FILE)


def pretrained(name):
    try:
        return native.PRETRAINED[name](SPECS[name])
    except encoders.EncoderUnavailable as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def photos(small):
    """The synthetic study with DINOv2 for its photos: (study on tokens, study on pixels, facts, builder of networks)"""
    pretrained("dinov2")
    w, kept = small.world, {}
    given = dict(w.readers, image=encoders.Reader(SPECS["dinov2"]))
    read = given["image"].read

    def once(payload, variant="clean", hidden=None):  # what the cache on disk does
        key = encoders.content_digest(payload), variant
        return read(payload, variant, hidden) if hidden is not None else kept.setdefault(key, None) or kept.__setitem__(key, read(payload, variant)) or kept[key]
    given["image"].read = once
    of = lambda readers: study.Study({"synthetic": w.cohort}, w.scope, readers, validation=w.study.validation)
    tokens, pixels = of(given), of(native.readers(given, "final"))
    facts = train.facts_of(tokens, given)

    def net(how="frozen", seed=17):
        size = dict(arm="test", dims=dict(signal=32, image=384, text=64), dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 1), experts=2, graph=1)
        out = model.build_model(size, facts, ("test",), facts.features, seed)
        return out if how == "frozen" else native.attach(out, how, seed)
    return tokens, pixels, facts, net


def last(s):
    a = s.training[0]
    return s.pack(s.reveals(a, [len(s.timeline(a).queries) - 1]))


@pytest.mark.parametrize("name,how", [("mantis", "final"), ("mantis", "lora8"), ("dinov2", "final"), ("dinov2", "lora16")])
def test_an_encoder_inside_the_network_gives_the_tokens_of_the_cache(name, how):
    rng, spec = np.random.default_rng(0), SPECS[name]
    if name == "mantis":
        p = Payload("signal", rng.normal(size=(2, 2, 512)).astype(np.float32), *np.zeros((2, 8), np.float32), rate=1000.0, channels=("force_x", "force_y"), starts=np.arange(2.0), valid=np.ones(2, bool))
        kind, x = "signal", encoders.Mantis.input
    else:
        p = Payload("image", rng.integers(0, 255, (3, 56, 56)).astype(np.uint8), *np.zeros((2, 8), np.float32), valid=np.ones((4, 4), bool))
        kind, x = "image", encoders.Dino.input
    pretrained(name)
    want = encoders.Reader(spec).read(p)
    inside, live = native.Native(pretrained(name), how), native.readers({kind: encoders.Reader(spec)}, how)[kind].read(p)
    assert live.raw and not want.raw and np.array_equal(live.values, x(p, None)) and all(np.array_equal(getattr(live, k), getattr(want, k)) for k in ("valid", "place", "channel", "hidden"))
    given = (torch.from_numpy(live.values)[None],) + ((torch.from_numpy(live.hidden)[None],) if kind == "image" else ())
    inside.train()
    with torch.no_grad():
        assert np.allclose(inside(*given)[0].numpy(), want.values, atol=1e-5)
    # only what was chosen can learn, and only that is saved
    assert inside.open() == ("native" if how == "final" else "adapter")
    learns = {n for n, v in inside.named_parameters() if v.requires_grad}
    total = sum(v.numel() for v in inside.parameters())
    assert learns == set(inside.learns) == set(inside.state_dict()) and 0 < sum(v.numel() for v in inside.state_dict().values()) < 0.2 * total
    if how != "final":  # every block of the encoder has its maps, on the way in and on the way out
        assert len(learns) == 2 * dict(mantis=6 * 2, dinov2=12 * 4)[name] and all(n.endswith((".down", ".up")) for n in learns)
    inside(*given).square().sum().backward()
    assert all((v.grad is not None) == (n in learns) for n, v in inside.named_parameters())


def test_a_state_fills_in_the_registered_rest_and_nothing_that_was_learned():
    one, two = (native.Native(pretrained("dinov2"), "final") for _ in range(2))
    with torch.no_grad():
        for n, p in one.named_parameters():
            if n in one.learns:
                p += 0.01
    state = one.state_dict()
    two.load_state_dict(state)
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), two.parameters()))
    with pytest.raises(RuntimeError, match="Missing key"):
        two.load_state_dict({k: v for k, v in list(state.items())[1:]})


def test_the_forecast_starts_where_the_frozen_network_was(photos):
    tokens, pixels, facts, net = photos
    with torch.no_grad():
        want = net().eval()(last(tokens)).params
        for how in ("final", "lora8"):
            tuned = net(how).eval()
            got = tuned(last(pixels)).params
            assert all(torch.allclose(got[k], want[k], atol=1e-4, rtol=1e-4) for k in want) and tuned.config.native == how
    with pytest.raises(ValueError, match="tokens from the cache"):
        tuned(last(tokens))


@pytest.mark.parametrize("how", ["final", "lora8"])
def test_the_joint_step_moves_the_chosen_part_and_a_checkpoint_brings_it_back(photos, how, tmp_path):
    tokens, pixels, facts, net = photos
    net = net(how)
    inside = native.inside(net)["image"]
    before, small = {n: p.detach().clone() for n, p in inside.named_parameters()}, dict(net.state_dict())
    assert sum(k.startswith("backbone.local.native.image.") for k in small) == len(inside.learns)
    pre = pretrain.Pretext(train.new_history(dataclasses.replace(net.config, native="frozen"), 17))
    rates = tuple(dict(new=1e-3, adapter=1e-3, native=1e-3).items())
    r, _ = train.joint(net, pixels, None, optim.Schedule(epochs=1, steps=2, fixed=1, rates=rates), 17, assets=1, queries=2, pretext=pre, weights=dict(train.objectives.WEIGHTS, episode=0.0))
    assert r is not None and {n for n, p in inside.named_parameters() if not torch.equal(p, before[n])} == set(inside.learns)
    copied = pre.teacher.native["image"]  # the averaged teacher reads the same pixels through a copy that follows
    assert copied is not inside and any(not torch.equal(p, before[n]) for n, p in copied.named_parameters() if n in inside.learns) and not any(p.requires_grad for p in copied.parameters())
    about = dict(track="b-v5", stage="joint", config_digest="c", code="x")
    train.save_model(tmp_path / "net", net, pixels, about)
    again, *_ = train.load_model(tmp_path / "net", encoders=facts.features, arms=("test",))
    with torch.no_grad():
        a, b = net.eval()(last(pixels)).params, again(last(pixels)).params
    assert all(torch.allclose(a[k], b[k], atol=1e-6, rtol=1e-6) for k in a) and again.config.native == how


# plan II.9: "1e-5 native final blocks", "independent fits for frozen, LoRA rank 8/16, and final-block training"; the encoder of the clauses is one of the native ones

@pytest.fixture
def clauses(small, monkeypatch):
    """The synthetic study with a small network of the kind of Qwen3 for its clauses: (study on tokens, study on words, facts, builder)"""
    from b_words import TinyQwen, TinyTokens
    monkeypatch.setitem(native.PRETRAINED, "qwen3", TinyQwen)
    monkeypatch.setattr(encoders, "Qwen", TinyQwen)
    monkeypatch.setattr(encoders, "Tokens", TinyTokens)
    w = small.world
    given = dict(w.readers, text=encoders.Reader(SPECS["qwen3"]))
    of = lambda readers: study.Study({"synthetic": w.cohort}, w.scope, readers, validation=w.study.validation)
    tokens, words = of(given), of(native.readers(given, "final"))
    facts = train.facts_of(tokens, given)

    def net(how="frozen", seed=17):
        size = dict(arm="test", dims=dict(signal=32, image=588, text=1024), dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 1), experts=2, graph=1)
        out = model.build_model(size, facts, ("test",), facts.features, seed)
        return out if how == "frozen" else native.attach(out, how, seed)
    return tokens, words, facts, net


@pytest.mark.parametrize("how", ["final", "lora8", "lora16"])
def test_the_encoder_of_the_clauses_learns_like_the_other_two(clauses, how, monkeypatch):
    tokens, words, facts, build = clauses
    a, b = last(tokens), last(words)
    assert any(g.kind == "text" for g in a.items) and all(g.raw == (g.kind != "image") for g in b.items) and next(g for g in b.items if g.kind == "text").values.shape[-1] == 1
    net = build(how).eval()
    inside = native.inside(net)["text"]
    with torch.no_grad():
        want, got = build().eval()(a).params, net(b).params
    assert all(torch.allclose(got[k], want[k], atol=1e-5, rtol=1e-5) for k in want) and set(native.inside(net)) == {"text"}
    assert inside.open() == ("native" if how == "final" else "adapter")
    if how == "final":  # its last block and the normalization behind it, nothing below
        assert all(n.startswith(("net.net.layers.1.", "net.net.norm.")) for n in inside.learns) and any(n.endswith("mlp.down_proj.weight") for n in inside.learns)
    else:  # both blocks, the four maps of their attention
        assert len(inside.learns) == 2 * 2 * 4
    g = next(g for g in b.items if g.kind == "text")
    grads = []
    for piece in (1000, 1):  # in pieces that are computed again: the same numbers and the same gradient
        monkeypatch.setattr(native, "PIECE", piece)
        y = inside(g.values, g.valid)
        grads.append((y.detach(), *torch.autograd.grad((y * g.valid[..., None]).square().sum(), [p for p in inside.parameters() if p.requires_grad])))
    assert all(torch.allclose(x, y, rtol=1e-5, atol=1e-5) for x, y in zip(*grads))
    hidden = g.valid.clone()
    at = int(hidden[0].nonzero()[1])
    hidden[0, at] = False
    other = g.values.clone()
    other[0, at] = 7
    assert torch.equal(inside(g.values, hidden)[hidden], inside(other, hidden)[hidden]), "a hidden word cannot be read"


def test_the_joint_step_reaches_the_words(clauses, tmp_path):
    _, words, facts, build = clauses
    net = build("final")
    inside = native.inside(net)["text"]
    before = {n: p.detach().clone() for n, p in inside.named_parameters()}
    rates = tuple(dict(new=1e-3, adapter=1e-3, native=1e-3).items())
    train.joint(net, words, None, optim.Schedule(epochs=1, steps=2, fixed=1, rates=rates), 17, assets=1, queries=2, weights=dict(train.objectives.WEIGHTS, episode=0.0, ssl=0.0))
    assert {n for n, p in inside.named_parameters() if not torch.equal(p, before[n])} == set(inside.learns)


def test_the_registered_encoder_of_the_clauses(small):
    """The real weights, where there is memory for them: on the cluster always"""
    import os
    if not torch.cuda.is_available() and not os.environ.get("SLURM_JOB_ID"):
        pytest.skip("1.2 GB of weights twice: this runs in the first job on the cluster")
    p = Payload("text", "Spindle speed 1200 rpm; mean force 210 N over the last pass.")
    spec = SPECS["qwen3"]
    want, inside = encoders.Reader(spec).read(p), native.Native(pretrained("qwen3"), "final")
    live = encoders.Reader(spec, live=True).read(p)
    with torch.no_grad():
        got = inside(torch.from_numpy(live.values)[None], torch.from_numpy(live.valid)[None])[0].numpy()
    a, b = got[want.valid], want.values[want.valid]
    assert np.abs(a - b).max() < 0.05 * np.abs(b).max() and sum(v.numel() for v in inside.state_dict().values()) == pytest.approx(15.7e6, rel=0.02)


def test_encoders_that_were_trained_here_are_no_pretrained_ones(small, facts):
    from b_small import DIMS
    net = model.build_model(dict(arm="test", dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale"), facts, ("test",), facts.features, 17)
    with pytest.raises(common.contracts.Unsupported, match="no_pretrained_encoder"):
        native.attach(net, "final")


def test_the_arms_share_everything_but_the_joint_step_with_v5():
    c = config.load(FILES / "full.yaml")
    small = c.fixture(["v5", "v5-native-final", "v5-native-lora8", "v5-native-lora16"])
    book = jobs.plan(small, jobs.world_of(small), "code:x").book
    steps = {a["arm"]: a["steps"] for a in book["arms"]}
    assert all(steps[n][:-1] == steps["v5"][:-1] and steps[n][-1] != steps["v5"][-1] for n in steps if n != "v5") and len({v[-1] for v in steps.values()}) == 4
    for n in ("final", "lora8", "lora16"):
        chain = design.chain(f"v5-native-{n}", c.base(dict(signal=256, image=384, text=1024), None))
        assert [s.model["native"] for s in chain] == ["frozen"] * (len(chain) - 1) + [n] if "native" in chain[0].model else chain[-1].model["native"] == n
