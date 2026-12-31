"""The figures of the engineering specification against the modules as they are built, so that no later change dilutes them unseen.

Every test names its section. A deviation that was decided on purpose is written here with the number of its decision."""

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from wp12_research import conditional_innovations as ci
from wp12_research import encoders as en
from wp12_research import availability, histories, readers, run, smc
from wp12_research import train as tr
from wp12_research.process import ProcessSpec, WearProcess

ROOT = Path(__file__).resolve().parents[3]
FULL = run.settings(run.read_config(ROOT / "configs/research/a/full.yaml"))
KINDS = dict(force=("signal", 256), tool_photo=("image", 384), chip_photo=("image", 384), text=("text", 1024))


def widths(module):
    return [(m.in_features, m.out_features) for m in module.modules() if type(m) is nn.Linear]


@pytest.fixture(scope="module")
def reader():
    torch.manual_seed(0)
    return en.EventEncoder(KINDS)


def test_1_3_tokens_are_projected_squeezed_and_asked(reader):
    p = reader.pool["force"]
    assert p.norm.normalized_shape == (256,) and widths(p.enter) == [(256, 128)]
    assert p.narrow.normalized_shape == (128,) and widths(p.down) == [(128, 32)] and widths(p.up) == [(32, 128)]
    x = torch.randn(2, 5, 256)
    h = p.enter(p.norm(x))
    assert torch.allclose(p.tokens(x), h + p.up(nn.functional.gelu(p.down(p.narrow(h)))))
    assert {k: len(reader.pool[k].q) for k in KINDS} == dict(force=8, tool_photo=8, chip_photo=8, text=4) and p.heads == 4
    assert p.null_key.shape == (1, 1, 128)
    assert torch.isfinite(p(x, torch.zeros(2, 5, dtype=torch.bool))).all()  # a reading without a valid token


def test_2_1_one_event_becomes_96_numbers_and_three_heads(reader):
    assert widths(reader.meta) == [(16, 32)] and widths(reader.merge) == [(160, 128)]
    assert [type(m) for m in reader.merge] == [nn.Linear, nn.GELU, nn.LayerNorm]
    assert widths(reader.shared) == [(128, 64)] and all(widths(m) == [(128, 32)] for m in reader.private.values())
    assert widths(reader.damage) == widths(reader.progression) == [(96, 64), (64, 32)] and widths(reader.nuisance) == [(96, 32), (32, 16)]
    assert all(widths(m) == [(32, 2)] for m in reader.level.values()) and all(widths(m) == [(32, 6)] for m in reader.change.values())


def test_1_3_the_encoder_from_scratch_has_three_scales_and_four_blocks():
    e = en.SignalEncoder()
    assert e.patches == (32, 128, 512) and [[m.in_features for m in maps] for maps in e.enter] == [[64] * 3, [256] * 3, [1024] * 3] and len(e.blocks) == 4
    b = e.blocks[0]
    assert b.att.num_heads == 4 and widths(b.ffn) == [(128, 512), (512, 128)] and type(b.ffn[1]) is nn.GELU
    # only a patch without a single sample is left out; the last incomplete one is filled up and stays
    ok = torch.zeros(1, 1, 3, 512, dtype=torch.bool)
    ok[..., :5] = True
    assert en.SignalEncoder.seen(ok).reshape(3 * (31 + 7 + 1)).sum() == 3 * 3
    x = torch.randn(1, 1, 3, 100)
    tokens, seen = e(x)
    assert tokens.shape[1] == 3 * (6 + 1 + 1) and seen.all()


def test_1_3_self_supervision(monkeypatch):
    s, f = readers.NeuralSettings(), FULL["reader"]
    assert (f["pretrain_epochs"], f["stop"], f["patience"], f["warmup"], f["lr"], f["weight_decay"], f["clip"]) == (60, True, 10, 5, 3e-4, 1e-3, 1.0)
    assert inspect.signature(en.Teacher).parameters["decay"].default == 0.996 and inspect.signature(en.pair_loss).parameters["tau"].default == 0.1
    ok, rng = torch.ones(200, 256, dtype=torch.bool), np.random.default_rng(0)
    share = {k: float(en.hide_blocks(k, ok, rng, (16, 16) if k == "image" else None).float().mean()) for k in ("signal", "image", "text")}
    assert share["signal"] == pytest.approx(0.3, abs=0.01) and share["image"] == pytest.approx(0.3, abs=0.03) and share["text"] == pytest.approx(0.2, abs=0.01)
    text = inspect.getsource(readers.pretext) + inspect.getsource(readers.pretrain)
    assert "rng.random(len(i)) < 0.2" in text and "(1.0, 0.5, 0.5)" in text and s.pairs


def test_1_3_the_goal_of_the_next_reading_is_normalised():
    """A teacher that shrinks its answers must not make the next reading easier to guess."""
    seen = []

    keep = readers.F.mse_loss
    try:
        readers.F.mse_loss = lambda a, b: seen.append(b) or keep(a, b)
        torch.manual_seed(0)
        e = en.EventEncoder(dict(a=("signal", 8)))
        rows = readers.Rows([str(i) for i in range(4)], np.zeros(4, int), np.zeros(4, int), np.arange(4), np.arange(4) / 10, np.zeros((4, 16), np.float32), *[np.zeros(4)] * 2, np.zeros((4, 3)),
                            np.zeros(4), np.zeros(4), 1.0)
        data = readers.Tensors(rows, {str(i): dict(tokens=np.random.default_rng(i).normal(size=(6, 8)), valid=np.ones(6, bool)) for i in range(4)}, type("S", (), dict(names=("a",), index=lambda self, n: 0))(), "cpu")
        for size in (1.0, 1e-3):
            teacher = en.Teacher(e)
            teacher.net.shared.weight.data *= size
            teacher.net.shared.bias.data *= size
            readers.pretext(e, teacher, data, np.arange(3), readers.NeuralSettings(), np.random.default_rng(0))
    finally:
        readers.F.mse_loss = keep
    assert len(seen) == 2 and torch.allclose(seen[0], seen[1], atol=0.02) and seen[1].std(-1).mean() == pytest.approx(1.0, abs=0.02)


def test_2_1_the_graph():
    law = FULL["law"]
    assert (law["window"], law["history"]) == (16, "graph")
    g = histories.make("graph", 4, 124, window=16)
    assert g.window == 16 and len(g.layers) == 2 and g.enter[-1].out_features == 128
    assert all(m.p == 0.1 for m in g.modules() if isinstance(m, nn.Dropout)) and any(isinstance(m, nn.Dropout) for m in g.modules())
    assert histories.HEADS == 4


def test_2_2_the_process():
    p = WearProcess(ProcessSpec())
    assert [m[0:2] for m in widths(p.drift)] == [(1, 32), (32, 32), (32, 1)] and sum(type(m) is nn.SiLU for m in p.drift) == 2
    assert p.spec.max_step == 0.05 and p.spec.relaxation == 1.0 and float(p.sigma_v.detach()) == pytest.approx(0.1, abs=1e-5) and p.spec.clock == 1.0 and p.spec.dispersion == "rate"
    x = torch.linspace(0, 300, 50, dtype=torch.float64)[None]
    assert p.equilibrium(x).abs().max() < 1 and p.equilibrium(torch.full((1, 1), p.spec.reference_wear, dtype=torch.float64)) == 0


def test_c1_the_relaxation_is_profiled_over_plausible_lengths():
    s = FULL["process"]
    assert min(s["profile"]) <= 0.25 and max(s["profile"]) >= 4 and s["relaxation"] == 1.0  # from a whole life to about two inspections


def test_2_2_the_reading_law():
    m, law = ci.ObservationModel(("force", "text"), (0, 0)), FULL["law"]
    assert (law["nu"], law["rank"], law["progression"]) == (5.0, 4, True) and ci.JITTER == 1e-8
    assert (m.w1.shape[-1], m.w2.shape, m.w3.shape) == (64, (2, 64, 64), (2, 64, 4)) and m.w1.shape[0] == 2  # one small network per source
    assert m.down.shape == (2, 128, 4) and m.factor.shape == (2, 4, 2)  # history of rank four, scale of rank two beside the diagonal


def test_2_3_the_proposal():
    q = smc.Proposal()
    assert widths(q.net) == [(133, 128), (128, 64), (64, 2)] and q.safe == 0.1
    x = smc.State(*(torch.zeros(1, 3, dtype=torch.float64) for _ in range(3)))
    shift, scale = q(torch.randn(1, 128, dtype=torch.float64), x, torch.ones(1, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    assert (shift == 0).all() and torch.allclose(scale, torch.ones_like(scale))
    q.net[-1].bias.data[:] = torch.tensor([1e3, 1e3])
    shift, scale = q(torch.randn(1, 128, dtype=torch.float64), x, torch.ones(1, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64))
    assert float(shift.detach().max()) == pytest.approx(3) and float(scale.detach().max()) == pytest.approx(2.0)
    assert FULL["filter"]["threshold"] == 0.5


def test_2_4_and_4_1_the_forecast_stage():
    f = FULL["forecast"]
    assert (f["paths"], f["tools"], f["landmarks"], f["event"], f["energy"], f["proxy"], f["lr"], f["stop"]) == (64, 4, 8, 1.0, 1.0, 0.5, 3e-4, True)
    assert f["steps"] == 60 * round(8 / f["tools"])  # 60 rounds of the eight training tools
    r = FULL["reader"]
    assert (r["align_weight"], r["rank_weight"], r["nuisance_weight"], r["proxy_weight"], r["epochs"], r["tolerance"]) == (0.1, 0.1, 0.01, 0.5, 60, 10.0)
    assert "p=(0.4, 0.3, 0.2, 0.1)" in inspect.getsource(availability.disturbed)  # of the half that is disturbed: 0.2, 0.15, 0.1 and 0.05 of all views
    assert FULL["proposal"]["steps"] == 60 and r["band"] == 1.0
    assert run.read_config(ROOT / "configs/research/a/full.yaml")["draws"] == 1024


def test_4_1_the_rate_warms_up_and_falls_along_a_cosine():
    r = [readers._lr(k, 60, 5) for k in range(60)]
    assert r[0] == pytest.approx(0.2) and r[4] == 1.0 and r[5] == 1.0 and r[59] < 0.01 and all(a >= b for a, b in zip(r[5:], r[6:]))


def test_4_1_the_coarse_operator():
    from wp12_research.memory import Residual
    from wp12_research.resolution import CoarseOperator
    o = CoarseOperator()
    assert o.enter.out_features == 128 and [type(b) for b in o.blocks] == [Residual] * 4
    p, x = WearProcess(ProcessSpec()), smc.State(*(torch.full((1, 5), v, dtype=torch.float64) for v in (30.0, 0.1, 0.2)))
    from wp12_research.process import Noise
    y = o(p, x, 1.0, 0.0, Noise(0))
    assert torch.equal(y.W, x.W) and torch.equal(y.v, x.v) and (o(p, x, 1.0, 0.4, Noise(0)).W > x.W).all()


def test_every_comparison_that_the_text_names_is_registered():
    c, _ = run.read_candidates(ROOT / "configs/research/a/candidates.yaml")
    named = dict(E1=["ridge", "clock_only", "described", "from_scratch", "numbers_only", "no_ssl", "source_ssl", "reader_lr_low"],
                 E2=["damage_only", "align_off", "align_unconditional", "tolerance_5", "tolerance_20", "soft_matching", "align_weight_1", "rank_weight_0", "rank_weight_1", "nuisance_weight_0", "nuisance_weight_01"],
                 E3=["no_history", "graph_shuffled", "gru_d", "transformer", "late_fusion", "window_8", "window_all", "rank_0", "rank_8", "gaussian", "bias_none", "bias_source", "bias_all", "foreign_force", "graph_agreement",
                     "no_proposal", "proposal_gamma", "no_proposal_rank_0"],
                 E4=["static", "ou", "relaxation_fixed", "slow_transient", "fast_transient", "clock_125", "clock_150", "clock_200", "clock_150_neural", "fleet_rate", "dispersion_mean", "block_offsets"],
                 D1=["likelihood_only", "natural_views", "energy_only", "event_only", "proxy_0", "worst_tools", "wear_error_4", "wear_error_12"], E5=["direct", "ratio", "mixture"],
                 E9=["synthetic_tools", "broken_tools", "repeated_tools"], E1b=["joint_frozen", "joint_lora_4", "joint_lora_8", "joint_lora_16", "joint_blocks"])
    missing = [n for v in named.values() for n in v if n not in c]
    assert not missing, missing


def test_training_statistics_are_medians_and_ranges():
    from wp12_research.observations import META, Scaler
    x = np.random.default_rng(0).normal(size=(400, 16)) * 3 + 2
    x[0] = 1e6  # one broken reading
    z = Scaler().fit(x)(x[1:])[:, [not m.endswith("_known") for m in META]]  # the flags stay as they are
    assert np.abs(np.median(z, 0)).max() < 0.05 and np.allclose(np.subtract(*np.percentile(z, [75, 25], axis=0)), 1, atol=0.02)
    assert math.isfinite(z.sum())
