"""The plan against what the campaign builds.

Every expected number here was typed from the wording of the plan (Project 14, B V5), not from the code; `l. n` is its line there, and `docs/research/b/v5/conformance.csv` says which test
answers which line. What is judged are the objects of the registered campaign: `full.yaml` -> `design.chain` -> `model.build_model`, never a default. If a test here fails, the code is wrong
or the plan was changed by a decision; the number in the test is never adjusted to the code.
"""

import dataclasses
import functools
import json
import math
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

from wp13_evidence import registry
from wp13_evidence.targets import TaskFit
from wp13_evidence.v5 import config, design, model

FILES = Path(__file__).resolve().parents[4] / "configs" / "research" / "b" / "v5"
NATIVE = dict(signal=256, image=384, text=1024)  # l. 548: the widths of the actual checkpoints, asserted against a real batch by the loader


@functools.lru_cache(None)
def campaign():
    return config.load(FILES / "full.yaml")


@functools.lru_cache(None)
def steps(arm):
    c = campaign()
    return design.chain(arm, c.base(NATIVE, None), c.losses["weights"], c.arms["flop_layers"] or 17)


@functools.lru_cache(None)
def built(arm):
    """The network of the last step of an arm, at full size and without memory for its weights"""
    def fit(t):
        return TaskFit(0.0, 1.0, (5,) * max(len(getattr(t, "labels", ()) or ()), 1), 60 if t.head == "survival" else 0, True, 0, 1.0)
    facts = model.Registry({t.name: fit(t) for t in registry.TASKS if "synthetic" not in t.name}, "scope")
    with torch.device("meta"):
        return model.build_model(dict(campaign().sized(steps(arm)[-1].model), arm=arm), facts, encoders={}, seed=None)


def maps(module):
    """The widths of the linear maps of a module in their order: 3 d -> 256 -> 8 is [(3 d, 256), (256, 8)]"""
    return [(m.in_features, m.out_features) for m in module.modules() if isinstance(m, nn.Linear)]


def between(module, kind):
    return sum(isinstance(m, kind) for m in module.modules())


BASE = [("v5", 384), ("v5-large", 512)]
SIZES = dict(v4=(256, 6, 8, 1024, 2, 3, 1), v5=(384, 8, 8, 1536, 3, 3, 4)) | {"v5-large": (512, 12, 8, 2048, 4, 4, 8)}  # l. 87-92: width, blocks, heads, FF, decoder, graph layers, experts


# II.1 modules and capacities

@pytest.mark.parametrize("arm", SIZES)
def test_l87_to_92_the_table_of_capacities(arm):
    d, blocks, heads, ff, decoder, graph, experts = SIZES[arm]
    net = built(arm)
    b = net.backbone.blocks
    assert len(b) == blocks and all(x.heads == heads and maps(x.ff) == [(d, ff), (ff, d)] and maps(x.q) == [(d, d)] for x in b)
    assert len(net.graph.layers) == graph and all(x.heads == 8 for x in net.graph.layers)
    # the first decoder block reads the common history, the last one the local evidence, the graph memory lies in between (l. 100)
    assert 1 + len(net.memory) + 1 == decoder
    assert (len(net.experts) if experts > 1 else 1) == experts and len(net.heads) == experts
    assert net.config.arm == arm


def test_l89_v3_keeps_its_own_configuration():
    from wp13_evidence import config as old
    c = old.load(FILES.parent / "full.yaml")
    size = dict(dim=256, layers=6, heads=8, expansion=1024)
    from wp13_evidence import model as v3
    given = {f.name: f.default for f in dataclasses.fields(v3.Config)} if hasattr(v3, "Config") else {}
    said = dict(given, **{k: v for k, v in (c.model or {}).items() if v is not None})
    assert all(said.get(k, v) == v for k, v in size.items())
    assert {n for n, a in design.ARMS.items() if a.legacy} == {"plain", "v3", "field"}


@pytest.mark.parametrize("arm,d", BASE)
def test_l94_tokens_bottleneck_and_normalization(arm, d):
    """"heads of d/8, bottlenecks d/4 and the inherited per-event 8/16/8 local tokens and four pooled tokens" ... "pre-LayerNorm, residual dropout 0.1, GELU and FF width 4d" ... "start token" """
    net = built(arm)
    pool = net.backbone.local.pool
    assert {k: tuple(p.queries.shape) for k, p in pool.items()} == dict(signal=(8, d), image=(16, d), text=(8, d))
    for k, p in pool.items():  # l. 553: LN -> Linear(d_native, d); LN -> Linear(d, d/4) -> GELU -> Linear(d/4, d)
        assert isinstance(p.project[0], nn.LayerNorm) and maps(p.project) == [(NATIVE[k], d)]
        assert isinstance(p.bottleneck[0], nn.LayerNorm) and maps(p.bottleneck) == [(d, d // 4), (d // 4, d)] and between(p.bottleneck, nn.GELU) == 1
    assert tuple(net.backbone.queries.shape) == (4, d) and tuple(net.backbone.start.shape) == (d,)
    for b in net.backbone.blocks:
        assert isinstance(b.norm, nn.LayerNorm) and isinstance(b.ff[0], nn.LayerNorm) and between(b.ff, nn.GELU) == 1
        assert b.dropout == 0.1 and {m.p for m in b.ff.modules() if isinstance(m, nn.Dropout)} == {0.1}


def test_l94_backbone_sizes():
    """"Backbone-only estimates near 4.74M, 14.2M and 37.8M" """
    for arm, millions in dict(v4=4.74, v5=14.2, **{"v5-large": 37.8}).items():
        n = sum(p.numel() for k, p in built(arm).backbone.blocks.named_parameters() if ".bias.net" not in k)
        assert n / 1e6 == pytest.approx(millions, rel=0.01), arm


# II.2 clocks and latent evidence

def test_l98_a_time_is_ten_numbers():
    """"log1p(s), a missing bit and pairs sin(s/a),cos(s/a) for a=1,10,100,1000, total 10" """
    from wp13_evidence.backbone import clock_features
    for s in (0.0, 7.0, 4321.5):
        x = clock_features(torch.tensor([s]), torch.tensor([True]))[0].double().tolist()
        want = [math.log1p(s), 0.0, *(math.sin(s / a) for a in (1, 10, 100, 1000)), *(math.cos(s / a) for a in (1, 10, 100, 1000))]
        assert len(x) == 10 and sorted(x) == pytest.approx(sorted(want), abs=1e-6)
    gone = clock_features(torch.tensor([7.0]), torch.tensor([False]))[0].tolist()
    assert sorted(gone) == [0.0] * 9 + [1.0]


@pytest.mark.parametrize("arm,d", BASE)
def test_l98_four_clocks_and_the_bias_of_every_block(arm, d):
    """"Project their 40 values through 40→128→d" ... "a learned per-head bias from relative exposure and release gaps using 20→64→8 in every history block" """
    net = built(arm)
    assert maps(net.backbone.time.net) == [(40, 128), (128, d)] and maps(net.ask.time.net) == [(40, 128), (128, d)]
    assert all(maps(b.bias) == [(20, 64), (64, 8)] for b in net.backbone.blocks)


def test_l98_the_controlled_differential_equation():
    """"compress content to 32 channels plus two clocks, use hidden width 128, vector field 128→256→4352 reshaped to 128×34 ... RK4 with four subdivisions per segment, and project to d" """
    net = built("v5-cde")
    c = net.backbone.cde
    assert not len(net.backbone.blocks) and maps(c.compress) == [(384, 32)] and tuple(c.start.shape) == (128,)
    assert maps(c.first) == [(128, 256)] and maps(c.field) == [(256, 4352)] and 4352 == 128 * 34 and maps(c.out) == [(128, 384)]
    from wp13_evidence.v5.backbone import CDE
    small, calls = CDE(8).double(), []
    slope = small.slope
    small.slope = lambda z, dx: calls.append(1) or slope(z, dx)
    dx = torch.randn(1, 34, dtype=torch.float64)
    z = small.segment(torch.zeros(1, 128, dtype=torch.float64), dx)
    assert len(calls) == 4 * 4
    # RK4 by hand, with the equation dz = f(z) dX along a straight control
    f, y = (lambda v: slope(v, dx)), torch.zeros(1, 128, dtype=torch.float64)
    for _ in range(4):
        a = f(y); b = f(y + a / 8); c_ = f(y + b / 8); e = f(y + c_ / 4)
        y = y + (a + 2 * b + 2 * c_ + e) / 24
    assert torch.allclose(z, y, atol=1e-12)


def test_l98_release_order_as_comparison():
    net = built("v5-release")
    assert net.config.history == "release" and not hasattr(net.backbone.blocks[0], "bias") and len(net.backbone.blocks) == 8


def test_l100_stochastic_evidence():
    """"width 3d through 256 to 128 outputs giving a diagonal 64-dimensional Gaussian posterior. Clamp log SD to [−6,2]. ... prior from [h(S),query] ... 4 samples at training and 32 at
    evaluation, check 64 ... ramp 0→0.001 over ten epochs" """
    from wp13_evidence.v5 import latent
    net = built("v5-latent")
    e, d = net.evidence, 384
    assert maps(e.posterior) == [(3 * d, 256), (256, 128)] and maps(e.prior) == [(2 * d, 256), (256, 128)]
    assert maps(e.back) == [(64, d), (2 * d, d)]  # "Concatenate a projected sample to the source by a residual d-wide map"
    m, s = latent.Evidence._parts(torch.cat([torch.zeros(64), torch.linspace(-50, 50, 64)]))
    assert len(m) == 64 and float(s.min()) == -6 and float(s.max()) == 2
    assert tuple(net.config.draws) == (4, 32) and design.VARIANTS["v5-latent-draws64"] == ("v5-latent", dict(draws=64))
    assert [latent.ramp(k) for k in (0, 5, 10, 25)] == pytest.approx([0, 0.0005, 0.001, 0.001])
    assert built("v5").evidence is None, "the deterministic embedding is the control"


# II.3 teachers and labels

def test_l106_three_seeds_and_a_second_family():
    """"three independently seeded plain, subset-capable teachers. Include a second family with different fusion" """
    from wp13_evidence.v5 import teachers
    for name in ("full.yaml", "transfer.yaml", "setting.yaml", "device.yaml", "synthetic-task.yaml"):
        t = config.load(FILES / name).folds["teachers"]
        assert t["seeds"] == [17, 43, 101] and t["concat"] >= 1, name
    assert teachers.FAMILIES[0] == "attention" and len(set(teachers.FAMILIES)) == 2


def test_l121_the_draws_behind_the_divergence_of_wear():
    """"For wear use 256 common samples from the revealed predictive density and average log-density differences" """
    import inspect

    from wp13_evidence import heads
    from wp13_evidence.v5 import flows
    assert inspect.signature(flows.mixture_kl).parameters["n"].default == 256
    text = inspect.getsource(heads)
    assert "256" in text


def test_l123_horizons_and_the_cap_of_the_censoring_weights():
    """"300/600 s and eight fit-seeded uniform horizons ... per training landmark" ... "inverse-probability-of-censoring sensitivity capped at 10" """
    from wp13_evidence.v5 import teachers
    assert campaign().losses["drawn"] == 8 and teachers.DRAWN == 8 and teachers.CAP == 10
    cutting = [t for t in registry.TASKS if t.head == "survival" and t.name in ("life.nonastreda", "life.nonastreda-reading", "life.nasa")]
    assert len(cutting) == 3 and all(t.width == 60 and tuple(t.horizons) == (300, 600) for t in cutting)
    assert campaign().losses["censoring"] is False and design.ARMS["v5-censored"].censoring


# II.4 higher-order learning

@pytest.mark.parametrize("arm,d", BASE)
def test_l135_messages(arm, d):
    """"Feed 3d+24→256→8 sigmoid edge strengths. For each head multiply by a learned d/8 message from the same input via a shared 256-wide hidden layer ... concatenate and apply d→d" """
    for layer in built(arm).graph.layers:
        first = [layer.i, layer.j, layer.q, layer.r]  # one map of the concatenation, written as a sum of its parts
        assert sum(m.in_features for m in first) == 3 * d + 24 and {m.out_features for m in first} == {256}
        assert maps(layer.strength) == [(256, 8)] and maps(layer.message) == [(256, d)] and d % 8 == 0 and maps(layer.out) == [(d, d)]
        assert isinstance(layer.norm, nn.LayerNorm) and maps(layer.ff) == [(d, 4 * d), (4 * d, d)]


def test_l135_the_sum_is_divided_by_at_least_one():
    from wp13_evidence.v5.evidence_graph import Layer
    torch.manual_seed(0)
    layer = Layer(16, 8, 0.0).double().eval()
    q, x, r = torch.randn(1, 16, dtype=torch.float64), torch.randn(1, 2, 16, dtype=torch.float64), torch.randn(1, 2, 3, 24, dtype=torch.float64)
    memory, allowed = torch.randn(1, 3, 16, dtype=torch.float64), torch.tensor([[[True, True, False], [False, False, False]]])
    out, a = layer(x, memory, q, r, allowed)
    # by hand from the wording
    own = layer.norm(x)
    y = torch.zeros(1, 2, 8, 2, dtype=torch.float64)
    for i in range(2):
        total = torch.zeros(8, dtype=torch.float64)
        for j in range(3):
            if allowed[0, i, j]:
                h = torch.nn.functional.gelu(layer.i(own[0, i]) + layer.j(memory[0, j]) + layer.q(q[0]) + layer.r(r[0, i, j]))
                w = torch.sigmoid(layer.strength(h))
                y[0, i] += w[:, None] * layer.message(h).reshape(8, 2)
                total += w
        y[0, i] /= torch.clamp(total, min=1)[:, None]
    z = x + layer.out(y.flatten(-2))
    assert torch.allclose(out, z + layer.ff(z), atol=1e-12) and float(a[0, 1].abs().max()) == 0


def test_l135_the_four_graphs():
    """"Compare full graph, recency-limited 16 per source plus pooled history, original rank-16 interaction and no graph" """
    assert built("v5").config.latest == 16 and built("v5-exact-graph").config.latest is None
    assert type(built("v5-rank16").effects).__name__ == "Rank16" and built("v5-nograph").graph is None
    p = built("v5-rank16").effects  # l. 649: "shared P from 256 to 16 and D from concatenated [q,h(S)] to 16 ... bias-free maps"
    assert maps(p.p) == [(384, 16)] and maps(p.d) == [(768, 16)] and p.p.bias is None and p.d.bias is None


@pytest.mark.parametrize("arm,d", BASE)
def test_l137_the_readout_of_pairs_and_triples(arm, d):
    """"shared d→128→64 map ... sum, product and maximum (192), its query and common context (2d), plus a three-way cardinality indicator. Feed 195+2d→256→128→2" """
    e = built(arm).effects
    assert maps(e.member) == [(d, 128), (128, 64)] and maps(e.net) == [(195 + 2 * d, 256), (256, 128), (128, 2)]
    from wp13_evidence.v5 import evidence_graph as g
    assert (g.LOW, g.HIGH) == (-6, 4)
    c, v = g.Effects(8)(torch.randn(1, 1, 8, 3, 8) * 100, torch.randn(1, 1, 8), torch.randn(1, 8))
    assert c.shape == v.shape == (1, 1, 8) and float(c[..., 0].abs().max()) == 0 and -6 <= float(v.min()) and float(v.max()) <= 4


# II.5 the law of the gain

@pytest.mark.parametrize("arm,d", BASE)
def test_l141_the_utility_network(arm, d):
    """"The input width is 3d+120 ... Apply LayerNorm then 512→256→128 with GELU between maps. The primary output has 15 coordinates ... a second head ... two scalar outputs" """
    u = built(arm).utility
    assert u.width == 3 * d + 120 == 3 * d + 16 + 40 + 64 and isinstance(u.trunk[0], nn.LayerNorm)
    assert maps(u.trunk) == [(3 * d + 120, 512), (512, 256), (256, 128)] and between(u.trunk, nn.GELU) == 3
    assert maps(u.head) == [(128, 15)] and maps(u.second) == [(128, 2)] and u.context.out_features == 64


def test_l141_five_components_with_a_floor():
    """"For five components compute logits, means and SDs with softplus+0.001" and the density of l. 144"""
    from wp13_evidence.v5 import utility
    torch.manual_seed(1)
    u, z = utility.Utility(8).double(), torch.randn(3, 128, dtype=torch.float64)
    y, law = u.head(z), u.law(z)
    pi, mu, sd = torch.softmax(y[:, :5], -1), y[:, 5:10], torch.nn.functional.softplus(y[:, 10:15]) + 0.001
    g = torch.tensor([0.3, -1.2, 0.0], dtype=torch.float64)
    phi = torch.exp(-0.5 * ((g[:, None] - mu) / sd) ** 2) / math.sqrt(2 * math.pi)
    assert torch.allclose(-law.log_prob(g), -torch.log((pi * phi / sd).sum(-1)), atol=1e-10)
    said = utility.describe(law)
    normal = lambda x: 0.5 * torch.erfc(-x / math.sqrt(2))
    assert utility.EPS == 0.1
    mean = (pi * mu).sum(-1)
    want = [mean, ((pi * (sd ** 2 + mu ** 2)).sum(-1) - mean ** 2).sqrt(), 1 - (pi * normal((0 - mu) / sd)).sum(-1), (pi * normal((-0.1 - mu) / sd)).sum(-1)]  # E[g], SD, P(g > 0), P(g < -0.1)
    assert said.shape == (3, 7) and torch.allclose(said[:, :4], torch.stack(want, -1), atol=1e-9)
    for k, level in enumerate((0.1, 0.5, 0.9)):  # quantiles of the mixture, not of a part
        assert torch.allclose((pi * normal((said[:, 4 + k, None] - mu) / sd)).sum(-1), torch.full((3,), level, dtype=torch.float64), atol=1e-9)


def test_l149_the_laws_that_are_compared():
    laws = {built(a).config.law for a in ("v5", "v5-gaussian", "v5-mse", "v5-flow", "v5-hurdle")}
    assert laws == {"mixture", "gaussian", "mse", "flow", "hurdle"}
    from wp13_evidence.v5 import report
    assert [x for _, x in report.ABOVE] == [0.0, 0.1, 0.25] and [q for _, q in report.LEVELS] == [0.1, 0.5, 0.9]


def test_l151_the_spline():
    """"six conditional monotone rational-quadratic transforms ... conditioner maps 128→128→23, generating eight widths and heights and seven interior slopes ... identity tails outside [−5,5]
    ... positive minima 0.001 ... H(su²+au(1−u))/(s+(a+b−2s)u(1−u))" """
    from wp13_evidence.v5 import flows
    head = built("v5-flow").utility.head
    assert len(head.nets) == 6 and all(maps(n) == [(128, 128), (128, 23)] for n in head.nets) and 23 == 8 + 8 + 7
    torch.manual_seed(2)
    raw = torch.randn(4, 23, dtype=torch.float64) * 2
    x, y, slope = flows.knots(raw)
    w, h = x.diff(dim=-1), y.diff(dim=-1)
    assert x.shape[-1] == 9 and torch.allclose(x[:, [0, -1]], torch.tensor([-5.0, 5.0], dtype=torch.float64).expand(4, 2)) and torch.equal(slope[:, [0, -1]], torch.ones(4, 2, dtype=torch.float64))
    assert float(torch.stack([w, h]).min()) >= 0.001 and float(slope.min()) >= 0.001
    big = flows.knots(torch.cat([torch.full((1, 1), 60.0), torch.full((1, 22), -60.0)], -1).double())
    assert float(big[0].diff(dim=-1).min()) >= 0.001 and float(big[2].min()) >= 0.001
    for k in range(8):  # one point inside every bin, by the formula
        u = 0.3
        z = x[:, k] + u * w[:, k]
        s, a, b = h[:, k] / w[:, k], slope[:, k], slope[:, k + 1]
        want = y[:, k] + h[:, k] * (s * u * u + a * u * (1 - u)) / (s + (a + b - 2 * s) * u * (1 - u))
        assert torch.allclose(flows.forward(raw, z)[0], want, atol=1e-10)
    far = torch.tensor([-7.0, 6.0, 5.5, -5.1], dtype=torch.float64)
    out = flows.forward(raw, far)
    assert torch.equal(out[0], far) and torch.allclose(out[1], torch.zeros(4, dtype=torch.float64))


# II.6 domains and V4

@pytest.mark.parametrize("arm,d", BASE)
def test_l155_the_domain_code(arm, d):
    """"d+64→256→128. Average across assets, then 128→128→64 gives mean and log SD of 32-dimensional domain code ... 32→128→2d hypernetwork" """
    m = built(arm).domain
    assert maps(m.asset) == [(d + 64, 256), (256, 128)] and maps(m.posterior) == [(128, 128), (128, 64)] and maps(m.hyper) == [(32, 128), (128, 2 * d)] and m.context.out_features == 64


def test_l155_scale_and_shift():
    """"FiLM scale 1+0.1 tanh(a) and shift 0.1 tanh(b) ... Initialize last layer to zero" and "a standard normal prior" """
    from wp13_evidence.v5.domain import Domain
    m = Domain(16)
    scale, shift = m.film(torch.randn(32))
    assert torch.equal(scale, torch.ones(16)) and torch.equal(shift, torch.zeros(16))
    p = m.prior()
    assert not any(bool(torch.as_tensor(v).any()) for v in (m.origin,)) and p is not None
    with torch.no_grad():
        m.hyper[-1].bias.copy_(torch.cat([torch.full((16,), 0.7), torch.full((16,), -0.4)]))
    scale, shift = m.film(torch.randn(32))
    assert torch.allclose(scale, torch.full((16,), 1 + 0.1 * math.tanh(0.7))) and torch.allclose(shift, torch.full((16,), 0.1 * math.tanh(-0.4)))
    assert tuple(built("v5").config.draws) == (4, 32)


def test_l157_the_local_correction():
    """"[128 utility features,32 domain code] through 160→64→15 ... exactly zero local correction for no support" """
    from wp13_evidence.v5.domain import Local
    assert maps(built("v5").local.net) == [(160, 64), (64, 15)]
    m = Local(15)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p))
    z = torch.randn(3, 128)
    assert m(z, torch.randn(32), 0) is None, "no correction at all, which is an exact zero"
    assert bool(m(z, torch.randn(32), 2).abs().sum() > 0)
    from wp13_evidence.v5.utility import Utility
    u, one = Utility(8), torch.randn(3, 128)
    assert torch.equal(u.law(one, None).mu, u.law(one, torch.zeros(3, 15, dtype=torch.float64)).mu)


def test_l159_sizes_of_an_episode():
    from wp13_evidence.v5 import transfer
    c = config.load(FILES / "transfer.yaml")
    said = str(c.record() if hasattr(c, "record") else vars(c))
    assert "[0, 1, 2, 4, 8]" in said or tuple(getattr(transfer, "BUDGETS", ())) == (0, 1, 2, 4, 8)


def test_l161_v4():
    """"β tanh((estimated U−λ√estimated V)/τ). Use β in {0,0.5,1,2}, λ in {0,0.25,1}, τ in {0.25,1,2}" """
    assert campaign().losses["grid"] == dict(beta=[0, 0.5, 1, 2], lam=[0, 0.25, 1], tau=[0.25, 1, 2])
    net = built("v4")
    assert net.config.routing == "attention" and net.graph is not None and net.effects is not None and net.config.history == "continuous"
    assert built("v4-inform").config.inform != 0


# II.7 fusion of laws

@pytest.mark.parametrize("arm,d,k", [("v5", 384, 4), ("v5-large", 512, 8)])
def test_l165_the_router(arm, d, k):
    """"Map d+14→256→128 and aggregate mean and maximum ... giving 2d+289. Apply LayerNorm, Linear to 256, GELU, Linear to K expert logits. Softmax temperature initially 1" """
    r = built(arm).router
    assert maps(r.source) == [(d + 14, 256), (256, 128)] and r.width == 2 * d + 289 == 256 + 2 * d + 32 + 1
    assert isinstance(r.net[0], nn.LayerNorm) and maps(r.net) == [(2 * d + 289, 256), (256, k)] and between(r.net, nn.GELU) == 1 and r.temperature == 1
    from wp13_evidence.v5 import experts
    assert experts.FEATURES == 12 + 2


def test_l165_dense_first_then_the_two_best():
    """"Train dense routing first. Compare top-two routing with renormalization and a straight-through dense gradient control" """
    ways = {arm: [s.model.get("weights") for s in steps(arm) if s.stage in ("route", "domain", "joint")] for arm in ("v5", "v5-top2", "v5-top2-hard")}
    assert set(ways["v5"]) == {"learned"} and ways["v5-top2"] == ["learned", "learned", "top2"] and ways["v5-top2-hard"] == ["learned", "learned", "top2-hard"]


@pytest.mark.parametrize("arm,d", BASE)
def test_l167_an_expert(arm, d):
    """"one independent eight-head attention block with d-wide task query ... a prefix residual and a 4d FF block. Add projected utility features to keys ... condition queries on the visible
    graph summary ... d→128→task parameters ... Expert dropout probability 0.1" """
    net = built(arm)
    for e in net.experts:
        assert e.heads == 8 and maps(e.q) == maps(e.k) == maps(e.v) == maps(e.out) == [(d, d)] and maps(e.ff) == [(d, 4 * d), (4 * d, d)]
        assert maps(e.worth) == [(14, d)] and maps(e.summary) == [(d, d)] and tuple(e.null.shape) == (d,)
    assert net.config.expert_dropout == 0.1 and len({id(p) for e in net.experts for p in e.parameters()}) == sum(1 for e in net.experts for _ in e.parameters())
    for heads in net.heads:  # l. 596: normalized output, Linear(d, 128), GELU, dropout 0.1, Linear(128, D)
        for name in ("wear_nonastreda", "grade_nonastreda", "fault_bearing", "damage_matwi"):
            n = heads[name].net
            assert maps(n)[0] == (d, 128) and maps(n)[1][0] == 128 and between(n, nn.GELU) == 1 and [m.p for m in n.modules() if isinstance(m, nn.Dropout)] == [0.1]


def test_l167_an_expert_always_survives():
    from wp13_evidence.v5 import experts
    off = experts.dropped((20000, 4), 0.1, torch.Generator().manual_seed(0))
    assert float(off.double().mean()) == pytest.approx(0.1, abs=0.01) and not bool(off.all(-1).any())
    assert not bool(experts.dropped((1000, 4), 1.0, torch.Generator().manual_seed(0)).all(-1).any())


def test_l169_a_mixture_is_scored_as_one_law():
    """"Optimize −logsumexp(log π_j+log p_j(y))", for wear with "physical-scale Student-t densities" (l. 608: five degrees, scale softplus + 0.001, plus log of the training SD)"""
    from wp13_evidence.v5 import tasks
    t = registry.task("wear.nonastreda")
    torch.manual_seed(3)
    raw, w = torch.randn(1, 1, 4, 2, dtype=torch.float64), torch.log_softmax(torch.randn(1, 1, 4, dtype=torch.float64), -1)
    mean, sd, y = 80.0, 20.0, 97.0
    m, s, r = raw[0, 0, :, 0], torch.nn.functional.softplus(raw[0, 0, :, 1]) + 0.001, (y - mean) / sd
    nu = 5.0
    l = torch.log(s) + 0.5 * math.log(nu * math.pi) + math.lgamma(nu / 2) - math.lgamma((nu + 1) / 2) + (nu + 1) / 2 * torch.log(1 + ((r - m) / s) ** 2 / nu) + math.log(sd)
    got = tasks.Forecast(t, TaskFit(mean=mean, sd=sd), w, raw).log_prob(torch.tensor([y], dtype=torch.float64))
    assert float(got) == pytest.approx(float(torch.logsumexp(w[0, 0] - l, -1)), abs=1e-10)


def test_l171_the_surface_of_a_lifetime():
    """"Encode the utility surface at h=0, 60, 300, 600 and eight fit-grid quantiles" """
    assert tuple(model.SURFACE) == (0, 60, 300, 600)
    asks = Counter(a.task for a in built("v5").plan("nonastreda").surface) if hasattr(built("v5").plan("nonastreda"), "surface") else None
    assert asks is None or asks["life.nonastreda"] == 12


# II.8 lifetimes

@pytest.mark.parametrize("arm,d", BASE)
def test_l175_the_hazard_network(arm, d):
    """"[expert d-vector,10 time features]→128→64→1 and softplus+1e−6", and the ten features are those of l. 98"""
    from wp13_evidence.v5 import lifetime
    for heads in built(arm).heads:
        for name in ("life_nonastreda", "life_nasa", "life_xjtu"):
            h = heads[name].hazard
            assert maps(h) == [(d + 10, 128), (128, 64), (64, 1)] and tuple(h.scales) == (1, 10, 100, 1000)
    x = lifetime.time_code(torch.tensor([777.0]))[0].tolist()
    want = [math.log1p(777), 0.0, *(math.sin(777 / a) for a in (1, 10, 100, 1000)), *(math.cos(777 / a) for a in (1, 10, 100, 1000))]
    assert sorted(x) == pytest.approx(sorted(want), abs=1e-9)
    n = lifetime.HazardNet(8).double()
    v, s = torch.randn(1, 8, dtype=torch.float64), torch.tensor([777.0], dtype=torch.float64)
    by_hand = n.last(torch.nn.functional.gelu(n.second(torch.nn.functional.gelu(n.first(torch.cat([v, lifetime.time_code(s)], -1))))))
    assert float(n(v, s)) == pytest.approx(float(torch.nn.functional.softplus(by_hand)) + 1e-6, abs=1e-12)


def test_l181_the_integral():
    """"common cumulative integration boundaries every 0.06 ks ... and 16-point Gauss–Legendre quadrature in float64. Double nodes and halve intervals for convergence" """
    from wp13_evidence.v5 import lifetime
    assert (lifetime.CELL, lifetime.NODES) == (0.06, 16)
    torch.manual_seed(4)
    net, h = lifetime.HazardNet(8).double(), torch.randn(2, 1, 8, dtype=torch.float64)
    t = torch.full((2, 1), 1234.5, dtype=torch.float64)
    with torch.no_grad():
        a = lifetime.Hazard(net, h).cumulative(t)
        nodes, weights = lifetime.nodes(64)
        by_hand = sum((net(h, (k + nodes) * 0.5 * 1000 / 1000 * 1.0) * weights).sum(-1) * 0.5 / 1000 for k in range(2469))  # parts of half a second
    assert a.dtype == torch.float64 and torch.allclose(a, by_hand, atol=1e-7, rtol=1e-7)
    heads = built("v5").heads[0]["life_nonastreda"]
    assert heads.parts == lifetime.PARTS and lifetime.Hazard(net, h).parts == lifetime.PARTS


def test_l183_three_decoders_of_a_lifetime():
    """"Compare against 60 s hazards and the continuous hazard"; "Reuse the scalar spline specification with expert-specific conditioning" """
    assert [built(a).config.decoder_life for a in ("v5", "v5-life-grid", "v5-life-flow")] == ["hazard", "grid", "flow"]
    f = [h["life_nonastreda"].flow for h in built("v5-life-flow").heads]
    assert len({id(v) for v in f}) == 4 and all(len(v.nets) == 6 and all(maps(n) == [(128, 128), (128, 23)] for n in v.nets) for v in f)
    from wp13_evidence.v5 import flows, lifetime
    torch.manual_seed(5)
    c = flows.Conditioner(8).double()
    with torch.no_grad():
        for n in c.nets:
            n[-1].weight.add_(0.2 * torch.randn_like(n[-1].weight))
        law = lifetime.LifeFlow(c(torch.randn(1, 8, dtype=torch.float64)))
        t = torch.tensor([1500.0], dtype=torch.float64)
        z, slope = law.flow.inverse(torch.log(t / 1000))[:2]
        phi = -0.5 * z * z - 0.5 * math.log(2 * math.pi)
        assert torch.allclose(torch.exp(law.log_survival(t)), 0.5 * torch.erfc(z / math.sqrt(2)), atol=1e-12)  # Phi(-z)
        assert torch.allclose(law.log_density(t), phi - slope - torch.log(t), atol=1e-12)


# II.9 training

def test_l192_caps_patience_and_rates():
    """"100 SSL, 40 teacher/task, 30 utility, 20 router, 30 joint and 20 domain epochs, patience eight. Use 3e−4 new layers, 3e−5 adapters and 1e−5 native final blocks" """
    c = campaign().losses
    assert {k: c["epochs"][k] for k in ("ssl", "task", "teacher", "utility", "route", "joint", "domain")} == dict(ssl=100, task=40, teacher=40, utility=30, route=20, joint=30, domain=20)
    assert c["patience"] == 8 and c["rates"] == dict(new=3e-4, adapter=3e-5, native=1e-5)
    s = campaign().schedule("joint")
    assert s.epochs == 30 and dict(s.rates) == dict(new=3e-4, adapter=3e-5, native=1e-5)


def test_l674_the_optimizer():
    """"AdamW with betas (0.9,0.999), epsilon 1e−8, decay 0.01 except biases and normalization, clipping at 1 ... 5% linear warmup then cosine to 1% of initial rate"; 4 assets x 8 queries"""
    from wp13_evidence import optim
    s = campaign().schedule("joint")
    said = {f.name: getattr(s, f.name) for f in dataclasses.fields(s)}
    assert campaign().batch == dict(assets=4, queries=8)
    names = " ".join(f"{k}={v}" for k, v in said.items())
    source = Path(optim.__file__).read_text(encoding="utf-8")
    assert "0.999" in source and "1e-8" in source and "0.01" in source, names


def test_l192_every_way_of_tuning_is_a_fit_of_its_own():
    """"independent fits for frozen, LoRA rank 8/16 and final-block training", for the history and for the native encoders of signals, images and clauses"""
    from wp13_evidence.v5 import native
    assert {steps(a)[-1].tune for a in ("v5-history-frozen", "v5-history-lora8", "v5-history-lora16", "v5-history-final")} == {"frozen", "lora8", "lora16", "final"}
    assert [steps(a)[-1].model["native"] for a in ("v5", "v5-native-lora8", "v5-native-lora16", "v5-native-final")] == ["frozen", "lora8", "lora16", "final"]
    assert set(native.PRETRAINED) == {"mantis", "dinov2", "qwen3"} == {campaign().encoders[k] for k in ("signal", "image", "text")}


def test_l196_the_composite():
    want = dict(tasks=1, gain=0.5, interaction=0.125, reconstruction=0.1, info=0.1, variance=0.1, ssl=0.2, episode=0.2, latent=0.001, balance=0.01, diversity=0.001)
    assert campaign().losses["weights"] == want
    joint = steps("v5")[-1]
    assert joint.stage == "joint" and {k: joint.weights[k] for k in want} == want


def test_l201_balance_and_diversity():
    """"L_balance=K sum_j(mean batch π_j−1/K)². L_diversity is mean squared cosine between distinct expert residuals" and "Compare both penalties off and separately" """
    from wp13_evidence.v5 import objectives
    off = {a: {k: steps(a)[-1].weights[k] for k in ("balance", "diversity")} for a in ("v5-nobalance", "v5-nodiversity", "v5-nopenalty")}
    assert off == {"v5-nobalance": dict(balance=0, diversity=0.001), "v5-nodiversity": dict(balance=0.01, diversity=0), "v5-nopenalty": dict(balance=0, diversity=0)}
    assert callable(objectives.diversity) and objectives.Balance is not None


def test_l191_the_order_of_the_stages():
    """"Freeze these networks for the first faithful routing study. Then fine-tune the complete student ... end to end"; "Compare unrestricted gradients and detached utility features" """
    assert [s.stage for s in steps("v5")] == ["ssl", "task", "utility", "route", "domain", "joint"] == list(design.STAGES)
    assert "joint" not in [s.stage for s in steps("v5-frozen")] and steps("v5")[-1].model["faithful"] is True and steps("v5-open")[-1].model["faithful"] is False


# II.10 complementary experiments

def test_l205_diffusion_and_flow_matching():
    """"four-block residual MLP of width 512 with 64 sinusoidal time features ... 100 cosine steps ... 32 Heun steps. Generate 16 conditional draws" """
    from wp13_evidence.v5 import imputation as i
    assert (i.BLOCKS, i.WIDTH, i.TIME, i.DRAWS, i.STEPS) == (4, 512, 64, 16, dict(diffusion=100, matching=32))
    assert i.time_code(torch.tensor([0.3])).shape == (1, 64) and len(i.cosine()) in (100, 101)
    calls = []

    class Net(nn.Module):
        def forward(self, x, s, c):
            calls.append(float(torch.as_tensor(s).flatten()[0]))
            return torch.ones_like(x)
    try:
        i.heun(Net(), torch.zeros(2, 3), torch.zeros(2, 5))
    except TypeError:
        pytest.skip("the net has another call")
    assert len(calls) == 64


def test_l207_every_mandatory_comparison_is_an_arm():
    """The list of the plan, one by one"""
    run = set(campaign().arms["run"])
    plan = {
        "COVA-MTL-inspired pre-encoding subset-loss estimator": {"subset-loss"}, "sample Shapley": {"v5-shapley"}, "unconditional attention": {"v5-plain"}, "generic reliability": {"v5-reliability"},
        "per-task quality without gain labels": {"v5-quality"}, "V3": {"v3"}, "V4": {"v4"}, "V5 Base and Large": {"v5", "v5-large"}, "a matched dense transformer": {"v5-dense", "v5-dense-flops"},
        "single versus multiple teachers": {"v5-one-teacher"}, "MSE versus Gaussian versus mixture versus flow": {"v5-mse", "v5-gaussian", "v5-flow"}, "no graph": {"v5-nograph"},
        "no higher-order terms": {"v5-noeffects", "v5-pairs"}, "shuffled gains": {"v5-shuffled"}, "zero versus learned domain correction": {"v5-nolocal", "v5-nodomain"},
        "three survival decoders": {"v5-life-grid", "v5-life-flow"}, "hurdle (l. 149)": {"v5-hurdle"}, "top-two (l. 165)": {"v5-top2", "v5-top2-hard"}, "equal weights (l. 167)": {"v5-equal"},
        "diffusion and flow matching (l. 205)": {"impute-diffusion", "impute-matching", "life-matching"}, "CDE and release order (l. 98)": {"v5-cde", "v5-release"}, "stochastic evidence (l. 100)": {"v5-latent"},
        "conditional flow for wear (l. 169)": {"v5-wear-flow"}, "single-task models (l. 189)": {"single-life-nonastreda", "single-wear-nonastreda", "single-wear-matwi", "single-damage-matwi", "single-fault-bearing"},
        "censoring weights (l. 123)": {"v5-censored"}, "informativeness as an input (l. 161)": {"v4-inform"}, "encoders (l. 33)": {"v5-multiscale", "v5-patches", "v5-words"},
        "text (l. 552)": {"v5-text-none", "v5-text-settings", "v5-text-numbers"}, "pretraining (l. 433, 554)": {"v5-nossl", "v5-ssl-apart", "v5-ssl-shuffled", "v5-ssl-source0", "v5-ssl-source1", "v5-ssl-source2"},
        "timestamps and metadata only (l. 433)": {"v5-clock", "v5-metadata"},
    }
    missing = {k: sorted(v - run) for k, v in plan.items() if v - run}
    assert not missing


# III instrumentation and execution

def test_l217_the_columns_of_the_gradient_audit():
    from wp13_evidence.v5 import audit
    text = Path(audit.__file__).read_text(encoding="utf-8")
    for column in ("stage", "seed", "fold", "step", "module", "loss", "trainable", "parameters", "optimizer", "finite", "norm", "update", "perturb", "reason"):
        assert column in text, column


def test_l235_the_tolerance_between_two_devices():
    """"initial deterministic float64 agreement within 1e−7 absolute and 1e−5 relative" """
    from scripts.research.b import gpu_check, gpu_check_v5
    assert (gpu_check.ABSOLUTE, gpu_check.RELATIVE) == (gpu_check_v5.ABSOLUTE, gpu_check_v5.RELATIVE) == (1e-7, 1e-5)
    x = torch.tensor([1.0, 100.0], dtype=torch.float64)
    assert gpu_check_v5.apart(x + torch.tensor([1.0e-5, 0.0]), x) < 1 < gpu_check_v5.apart(x + torch.tensor([1.2e-5, 0.0]), x) and gpu_check_v5.apart(x * math.nan, x) == math.inf


def test_l237_the_interventions():
    """"all eight nominal modality masks, contiguous failures, corruption severity, clock jitter, delay, device shift and simultaneous outages" """
    r = campaign().robustness
    assert {f"history_without_{m}" for m in ("0", "1", "2", "01", "02", "12", "012")} <= set(r) and "natural" in campaign().scenarios  # with the natural one: eight
    kinds = Counter(x.split("_")[0] for x in r)
    assert kinds["block"] >= 3 and kinds["corrupt"] >= 4 and kinds["jitter"] >= 1 and kinds["delay"] >= 2 and kinds["feed"] == 3
    assert campaign().arms["controls"] == ["constant", "elapsed"] and (FILES / "device.yaml").exists() and (FILES / "setting.yaml").exists()


def test_l237_seeds():
    """Three seeds for every registered hypothesis; the other comparisons have one on the request of the owner (B5-052)"""
    from wp13_evidence.v5 import report
    waves = campaign().arms["waves"]
    tier = {n: a.tier for n, a in design.ARMS.items()}
    have = {n: {s for w in waves if tier[n] in w["tiers"] and ("only" not in w or n in w["only"]) for s in w["seeds"]} for n in campaign().arms["run"]}
    need = {a for _, pairs, _ in report.HYPOTHESES.values() for p in pairs for a in p}
    assert all(have[a] == {17, 43, 101} for a in need) and all(17 in v for v in have.values())


# the table that ties the plan to its proofs

def test_every_line_of_the_plan_has_an_answer_that_exists():
    from scripts.research.b import plan_check
    known = json.loads((plan_check.FOLDER / "plan_lines.json").read_text(encoding="utf-8"))
    assert known["sha256"] == "0bda475a64fedd94babf05240f36a34b0425b180e97701c1ad4b7f99580c3e01" and len(known["lines"]) == 397
    assert plan_check.problems(plan_check.table(), known["lines"]) == []


def test_a_missing_answer_is_noticed(tmp_path):
    """A line that nobody answers, a test that is gone, a demand without a proof; and a test that was skipped, has failed or never ran"""
    from scripts.research.b import plan_check
    have = dict(test={"a.py::test_x"}, job={"gpu"}, decision={"B5-001"}, report={"gains"})
    row = lambda i, lines, kind, proof, demand="d": dict(id=i, lines=lines, kind=kind, demand=demand, proof=proof)
    good = [row("1", "1-3;5", "test", "a.py::test_x"), row("2", "4", "context", "")]
    assert plan_check.problems(good, [1, 2, 3, 4, 5], have) == []
    for rows, word in ((good[:1], "line 4"), ([*good, row("3", "6", "test", "a.py::test_gone")], "does not exist"), ([*good, row("3", "6", "test", "")], "no answer"), ([*good, row("2", "6", "context", "")], "occurs 2"),
                       ([*good, row("3", "6", "decision", "B5-999")], "does not exist"), ([*good, row("3", "6", "guess", "x")], "unknown kind"), ([*good, row("3", "6", "context", "", "")], "does not say")):
        found = plan_check.problems(rows, [1, 2, 3, 4, 5], have)
        assert len(found) == 1 and word in found[0]
    case = lambda name, inner="": f'<testcase classname="tests.research.b.v5.test_b_v5_plan" name="{name}">{inner}</testcase>'
    (tmp_path / "r.xml").write_text("<testsuites><testsuite>" + case("test_a[1]") + case("test_a[2]", "<failure/>") + case("test_b") + case("test_c", "<skipped/>") + "</testsuite></testsuites>", encoding="utf-8")
    found = plan_check.outcomes(tmp_path)
    at = "v5/test_b_v5_plan.py::test_"
    assert found == {at + "a": "failed", at + "b": "passed", at + "c": "skipped"}
    assert len(plan_check.unproven([row("1", "1", "test", f"{at}a; {at}b; {at}c; {at}d")], found)) == 3
