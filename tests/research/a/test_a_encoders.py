"""The networks run forward and backward on small inputs. The pretrained ones are tested where their files are present; in between, a tiny
random network of the same class stands in, here and nowhere else."""

import copy

import numpy as np
import pytest
import torch

from wp12_research import encoders as en


def test_every_registered_encoder_states_what_it_is():
    r = en.registry()
    assert set(r) == {"mantis", "dinov2", "qwen3-embedding"}
    for e in r.values():
        assert {"repo", "revision", "width", "parameters", "licence", "licence_basis", "files", "input"} <= set(e) and len(e["revision"]) == 40
        assert all(len(d) == 64 for d in e["files"].values())


def test_missing_or_changed_weights_stop_the_run(tmp_path):
    good = en.registry()["dinov2"]
    with pytest.raises(en.EncoderUnavailable, match="not_registered"):
        en.files("resnet")
    with pytest.raises(en.EncoderUnavailable, match="weights_missing"):
        en.files("x", {"x": good | dict(revision="0" * 40)})
    try:
        en.files("dinov2")
    except en.EncoderUnavailable:
        pytest.skip("the weights are not on this machine")
    with pytest.raises(en.EncoderUnavailable, match="weights_differ"):
        en.files("dinov2", {"dinov2": good | dict(files={"config.json": "0" * 64})})


def test_letterbox_keeps_the_shape_and_marks_the_border():
    x, ok = en.letterbox(np.full((100, 200, 3), 0.5, np.float32))
    grid = ok.reshape(16, 16)
    assert x.shape == (3, 224, 224) and grid[8].all() and not grid[0].any() and int(grid.any(1).sum()) == 8
    assert float(x[:, 0, 0].abs().sum()) == 0


def test_dino_output_has_only_patch_tokens():
    from transformers import Dinov2Config, Dinov2Model
    m = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, image_size=224, patch_size=14)).eval()
    x = torch.randn(1, 3, 224, 224)
    out = en.dino_tokens(m, x)
    assert out.shape == (1, 256, 16) and torch.equal(out[0, 0], m(pixel_values=x).last_hidden_state[0, 1])


def test_low_rank_tuning_starts_at_the_original_and_moves_only_the_new_parts():
    from transformers import Dinov2Config, Dinov2Model
    m = Dinov2Model(Dinov2Config(hidden_size=16, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14)).eval().requires_grad_(False)
    x = torch.randn(2, 3, 28, 28)
    before, frozen = en.dino_tokens(m, x), {k: v.clone() for k, v in m.state_dict().items()}
    train, total = en.add_lora(m, "dinov2", 4, (("encoder.layer.0.attention", "encoder.layer.1.attention"), ("q_proj", "v_proj")))
    assert train == 4 * 4 * 32 and total > train and torch.allclose(en.dino_tokens(m, x), before)
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1.0)
    for _ in range(2):
        opt.zero_grad()
        en.dino_tokens(m, x).pow(2).sum().backward()
        opt.step()
    after = m.state_dict()
    assert not torch.allclose(en.dino_tokens(m, x), before)
    assert all(torch.equal(v, after[k.replace("q_proj.", "q_proj.base.").replace("v_proj.", "v_proj.base.")]) for k, v in frozen.items())


def test_signal_encoder_patches_validity_and_gradients():
    torch.manual_seed(0)
    e = en.SignalEncoder(blocks=1)
    x = torch.randn(2, 3, 3, 1024)
    h, ok = e(x)
    per = 3 * (63 + 15 + 3)  # every channel has its own patches
    assert h.shape == (2, 3 * per, 128) and ok.all()
    y = x.clone()
    y[0, 1] = float("nan")
    h2, ok2 = e(y)
    assert not ok2[0, per:2 * per].any() and ok2[0, :per].all() and torch.isfinite(h2).all() and torch.allclose(h2[1], h[1])
    h.sum().backward()
    assert all(p.grad is not None for p in e.parameters())
    assert not torch.allclose(e(2 * x)[0], h)  # amplitude is kept
    hide = torch.zeros(2, 3 * per, dtype=torch.bool)
    hide[:, :5] = True
    other = x.clone()
    other[:, 0, 0, :32] += 9.0  # inside the hidden patches 0 and 1 of 32 samples, and in the first of 128 and 512
    hide[:, [63 * 3, 63 * 3 + 15 * 3]] = True
    assert torch.equal(e(x, None, hide)[0], e(other, None, hide)[0]) and not torch.equal(e(x)[0], e(other)[0])  # what is hidden reaches nobody


def test_pooling_ignores_padding_and_survives_an_empty_row():
    torch.manual_seed(0)
    p = en.Pool(10, 4)
    x, ok = torch.randn(2, 5, 10), torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]).bool()
    y = x.clone()
    y[0, 3:] = 99
    y[1] = -99
    a, b = p(x, ok), p(y, ok)
    assert a.shape == (2, 4, 128) and torch.allclose(a, b) and torch.isfinite(a).all()


def test_numbers_keep_sign_and_unit():
    n = en.numbers("Chips: brightness -35%, dark 61% of the image (+28 points), Fx below 1000 N in 2 s")
    assert np.allclose(n[:5, 0], np.sign([-35, 61, 28, 1000, 2]) * np.log1p([35, 61, 28, 1000, 2])) and (n[5:] == 0).all()
    assert [en.UNITS[int(r[1:].argmax())] for r in n[:5]] == ["%", "%", "points", "n", "s"]


def test_quality_figures_point_the_right_way():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 1000))
    y = x.clip(-0.5, 0.5)
    y[0, :100] = np.nan
    assert en.signal_quality(x)[0] < 0.01 and en.signal_quality(y)[0] > 0.2 and abs(en.signal_quality(y)[1] - 1 / 30) < 1e-9
    sharp = rng.random((40, 40, 3))
    assert en.image_quality(np.full((40, 40, 3), 1.0)) > en.image_quality(sharp)


def batch(n=6):
    torch.manual_seed(1)
    return dict(force=(torch.randn(n, 12, 20), torch.ones(n, 12).bool(), None), photo=(torch.randn(n, 16, 30), torch.ones(n, 16).bool(), None),
                note=(torch.randn(n, 9, 40), torch.ones(n, 9).bool(), torch.tensor(np.stack([en.numbers("up 3 %")] * n))))


def test_event_encoder_has_the_registered_widths_and_every_loss_reaches_its_part():
    torch.manual_seed(0)
    e = en.EventEncoder(dict(force=("signal", 20), photo=("image", 30), note=("text", 40)))
    assert [e.pool[s].q.shape[0] for s in e.sources] == [8, 8, 4]
    meta = torch.randn(6, 16)
    for s, (x, ok, num) in batch().items():
        h = e.project(s, x, num)
        ok = ok if num is None else torch.cat([ok, num.abs().sum(-1) > 0], 1)
        v = e.vector(s, h, ok, meta)
        assert v.shape == (6, 96)
        out = e.heads(s, v)
        assert out["damage"].shape == (6, 32) and out["rate"].shape == (6, 32) and out["nuisance"].shape == (6, 16) and out["change"].shape == (6, 3)
        torch.nn.init.normal_(e.level[s].weight)
        out = e(s, x, batch()[s][1], meta, num)
        e.zero_grad()
        out["level"].pow(2).sum().backward()
        touched = {n.split(".")[0] for n, p in e.named_parameters() if p.grad is not None and bool(p.grad.abs().sum() > 0)}
        assert {"pool", "merge", "shared", "private", "damage", "level"} <= touched and not touched & {"progression", "nuisance", "change", "block"}


def test_self_supervision_learns_and_the_teacher_only_follows():
    torch.manual_seed(0)
    e = en.EventEncoder(dict(force=("signal", 20), photo=("image", 30)))
    t, rng = en.Teacher(e), np.random.default_rng(0)
    x, ok, _ = batch()["force"]
    x = x + torch.linspace(-3, 3, 12)[None, :, None]  # something to guess
    meta = torch.zeros(6, 16)
    opt, losses = torch.optim.Adam(e.parameters(), 3e-3), []
    start = copy.deepcopy(t.net.state_dict())
    for _ in range(40):
        m = en.hide_blocks("signal", ok, rng)
        loss = en.masked_loss(e, t, "force", x, ok, meta, None, m)
        opt.zero_grad()
        loss.backward()
        assert all(p.grad is None for p in t.net.parameters())
        opt.step()
        t.follow(e)
        losses.append(float(loss.detach()))
    assert np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5])
    assert 0 < sum(float((a - b).abs().sum()) for a, b in zip(start.values(), t.net.state_dict().values()))


def test_hidden_blocks_are_contiguous_and_of_the_registered_size():
    rng = np.random.default_rng(0)
    m = en.hide_blocks("signal", torch.ones(50, 100).bool(), rng)
    assert (m.sum(1) == 30).all() and ((m[:, 1:] != m[:, :-1]).sum(1) <= 2).all()
    g = en.hide_blocks("image", torch.ones(50, 256).bool(), rng, (16, 16)).float().mean()
    s = en.hide_blocks("text", torch.ones(500, 40).bool(), rng).float().mean()
    assert 0.25 < float(g) < 0.35 and 0.18 < float(s) < 0.22
    part = torch.zeros(3, 10).bool()
    assert not en.hide_blocks("signal", part, rng).any()


def test_pairs_of_the_same_moment_attract():
    a = torch.eye(5)
    assert en.pair_loss(a, a) < 0.01 < en.pair_loss(a, a.roll(1, 0)) and float(en.pair_loss(a[:1], a[:1])) == 0
