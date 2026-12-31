"""The inherited plan (V3, Part A of B V5) against the code.

As in `v5/test_b_v5_plan.py`, every expected number was typed from the wording of the plan and never from the code; `l. n` is its line there. `docs/research/b/v5/conformance.csv` says which
test answers which line. If a test here fails, the code is wrong or a decision changed the plan; the number in the test is never adjusted to the code.
"""

import inspect
import math
from collections import Counter

import numpy as np
import pytest
import torch
from b_small import World
from torch import nn

from wp13_evidence import adaptation, backbone, data, encoders, explanations, gains, heads, history, model, optim, packing, pretrain, registry, router, scores, study, targets, train

WIDTHS = dict(signal=256, image=384, text=1024)


def maps(module):
    return [(m.in_features, m.out_features) for m in module.modules() if isinstance(m, nn.Linear)]


@pytest.fixture(scope="module")
def net():
    fits = {t.name: targets.TaskFit(0.0, 1.0, (5,) * max(len(getattr(t, "labels", ()) or ()), 1), 60 if t.head == "survival" else 0, True, 0, 1.0) for t in registry.TASKS if "synthetic" not in t.name}
    with torch.device("meta"):
        return model.Model(model.ModelConfig(WIDTHS, utility="v3"), fits)


@pytest.fixture(scope="module")
def world():
    return World(assets=3, passes=12, awkward=False)


# 1.2 records and scaling

def test_l539_metadata_are_sixteen_numbers():
    """"log1p duration, age in cutting seconds, wall age, delay, four known flags, clipping, missing fraction, blur, saturation, four quality-known flags" """
    assert packing.META == 16 == 4 + 4 + 4 + 4


def test_l544_median_and_quartiles():
    """"median and IQR on distinct valid training records, divide by max(IQR,1e−6)"; a field without any spread is divided by 1 (B5-059)"""
    x = np.array([[1.0, 5.0, 0.0], [2.0, 5.0, 9.0], [4.0, 5.0, 1e-5], [8.0, 5.0, 9.0], [100.0, 5.0, 2e-5]])
    known = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 1]], bool)
    middle, spread = packing._robust(x, known)
    assert middle == [4.0, 5.0, 1e-5] and spread == pytest.approx([6.0, 1.0, 1e-5])


# 1.3 encoders

def test_l550_patches_of_a_signal():
    """"At 1 kHz use patch lengths 32/128/512 with half-overlap ... linear map from twice patch length to model width ... four pre-LN attention blocks with four heads, hidden expansion four and GELU" """
    m = encoders.MultiScale(64)
    assert m.lengths(1000.0) == (32, 128, 512)
    starts = {n: [s for _, s, k in m.grid(1000.0, 512) if k == n] for n in (32, 128, 512)}
    assert starts[32][:3] == [0, 16, 32] and starts[128][:3] == [0, 64, 128] and starts[512] == [0]
    assert (m.maps["force_x-1000-128"].in_features, m.maps["force_x-1000-128"].out_features) == (256, 64)
    assert len(m.blocks) == 4 and all(b.heads == 4 and (64, 256) in maps(b) and (256, 64) in maps(b) and any(isinstance(x, nn.GELU) for x in b.modules()) for b in m.blocks)


def test_l551_images():
    """"For a patch-14 visual backbone use 224×224 aspect-preserving letterboxing with padding mask" """
    from PIL import Image
    wide = Image.fromarray(np.full((100, 400, 3), 200, np.uint8))
    pixels, valid = data.letterbox(wide)
    assert pixels.shape == (3, 224, 224) and valid.shape == (16, 16) and 16 * 14 == 224, "patches of 14 pixels"
    rows = np.flatnonzero((np.abs(pixels.astype(int) - 200) < 3).all((0, 2)))
    assert len(rows) == 56 == 224 * 100 // 400, "the shape of the photo is kept"
    assert valid.any(1).sum() in (4, 5, 6) and valid[:, :].any(0).all() and not valid[0].any() and not valid[-1].any(), "patches that show only padding are masked"


def test_l552_chunks_of_a_clause():
    assert encoders.Qwen.LENGTH == 128


def test_l553_pooling_of_a_source(net):
    """"LN→Linear(d_native,d) ... LN→Linear(d,d/4)→GELU→Linear(d/4,d) ... B width 256 uses 8, 16 and 8 ... Do not execute attention over an all-masked row" """
    pool = net.backbone.local.pool
    for k, n in dict(signal=8, image=16, text=8).items():
        assert maps(pool[k].project) == [(WIDTHS[k], 256)] and maps(pool[k].bottleneck) == [(256, 64), (64, 256)] and tuple(pool[k].queries.shape) == (n, 256)
        assert isinstance(pool[k].project[0], nn.LayerNorm) and isinstance(pool[k].bottleneck[0], nn.LayerNorm)
    p = encoders.SourcePool(6, 16, 8, 4, 0.0)
    out, some = p(torch.randn(2, 3, 6), torch.tensor([[True, True, False], [False] * 3]), torch.zeros(2, 3, encoders.PLACE), torch.zeros(2, 3, dtype=torch.long))
    assert some.tolist() == [True, False] and float(out[1].abs().max()) == 0 and bool(torch.isfinite(out).all())


def test_l554_what_pretraining_hides():
    """"30% of valid force patches in contiguous spans, 30% of valid image patches in blocks and 20% of text tokens, with an additional 20% full-root hide" """
    rng = np.random.default_rng(0)
    steps = encoders.hide_spans(np.ones(1000, bool), 0.3, rng)
    assert steps.sum() == 300 and (np.diff(np.flatnonzero(steps)) == 1).mean() > 0.9
    blocks = encoders.hide_blocks(np.ones((40, 25), bool), 0.3, rng)
    assert blocks.sum() == 300
    assert inspect.getsource(encoders.Reader.hide).count("0.3, rng") == 2 and "0.2 * valid.sum()" in inspect.getsource(encoders.Reader._text) and pretrain.ROOT == 0.2
    assert encoders.hide_spans(np.ones(1, bool), 0.3, rng).sum() == 0  # "Always retain a legal input"


def test_l554_constants_of_pretraining():
    """"EMA coefficient 0.996 ... temperature 0.1 ... Total initial weights 1, 0.5 and 0.5" """
    assert pretrain.EMA == 0.996 and pretrain.HEAT == 0.1 and pretrain.WEIGHTS == dict(mask=1, retrieval=0.5, next=0.5)
    b = backbone.Backbone(dict(signal=8, image=8, text=8), 16, 4, 1, 32)
    p = pretrain.Pretext(b)
    with torch.no_grad():
        for v in b.local.parameters():
            v.add_(1.0)
    before = {k: v.clone() for k, v in p.teacher.named_parameters()}
    p.average()
    assert all(torch.allclose(v, before[k] + 0.004, atol=1e-6) for k, v in p.teacher.named_parameters()) and not any(v.requires_grad for v in p.teacher.parameters())


# 3.1 history

def test_l580_three_clocks_of_ten_numbers():
    """"log1p of nonnegative seconds, a missing bit, and sine and cosine of seconds divided by each of 1, 10, 100, 1000. Map the resulting 30 values linearly to 256" """
    c = backbone.Clocks(256)
    assert tuple(backbone.PERIODS) == (1, 10, 100, 1000) and backbone.CLOCK == 10 and c.exposure.shape[1:] == (10, 256) and maps(c) == [(20, 256)]
    x = backbone.clock_features(torch.tensor([37.0]), torch.tensor([True]))[0].tolist()
    want = [math.log1p(37), 0.0, *(math.sin(37 / a) for a in (1, 10, 100, 1000)), *(math.cos(37 / a) for a in (1, 10, 100, 1000))]
    assert sorted(x) == pytest.approx(sorted(want), abs=1e-6)


def test_l580_to_582_the_backbone(net):
    """"eight heads of 32 channels, pre-LayerNorm, residual connections, GELU, dropout 0.1 and hidden width 1024"; "[N,E,4,256]"; "a learned start token. Six self-attention blocks" """
    b = net.backbone
    assert (net.config.dim, net.config.heads, net.config.expansion, net.config.layers, net.config.slots, net.config.dropout) == (256, 8, 1024, 6, 4, 0.1) and 256 / 8 == 32
    assert len(b.blocks) == 6 and all(x.heads == 8 and (256, 1024) in maps(x) and (1024, 256) in maps(x) for x in b.blocks) and tuple(b.queries.shape) == (4, 256) and tuple(b.start.shape) == (256,)


def test_l584_the_pretext_heads():
    """"one decoder cross-attention block ... a learned mask query plus its position"; "256→512→256 with GELU"; "project 256→256, normalize" """
    p = pretrain.Pretext(backbone.Backbone(dict(signal=8, image=8, text=8), 256, 8, 1, 64))
    assert maps(p.next) == [(256, 512), (512, 256)] and isinstance(p.next[1], nn.GELU) and maps(p.project) == [(256, 256)] and maps(p.out) == [(256, 256)]
    assert isinstance(p.decode, encoders.CrossBlock) and tuple(p.asks.shape) == (3, 256)


# 3.3 heads and scores

def test_l596_heads(net):
    """"Linear(256,128), GELU, dropout 0.1, then Linear(128,D)" """
    found = [m for m in net.heads.modules() if isinstance(m, nn.Sequential) and maps(m) and maps(m)[0] == (256, 128)]
    assert found and all(isinstance(m[2], nn.GELU) and m[3].p == 0.1 and maps(m)[1][0] == 128 and len(maps(m)) == 2 for m in found)


def test_l606_status_and_onset():
    """"score softplus(z)−yz"; "a=1−exp(−softplus(z)d/60)"; "−logdiffexp(A(l),A(u)), for right censoring −A(c), for left censoring −log(1−exp A(u)) ... subtracting A(entry)" """
    z, y = torch.tensor([0.7, -1.3], dtype=torch.float64), torch.tensor([1.0, 0.0], dtype=torch.float64)
    p = torch.sigmoid(z)
    assert torch.allclose(scores.binary_nll(z, y), -(y * p.log() + (1 - y) * (1 - p).log()))
    z, d = torch.tensor([0.3, -0.8, 1.1, 0.2], dtype=torch.float64), torch.tensor([60.0, 90.0, 30.0, 200.0], dtype=torch.float64)
    a = 1 - torch.exp(-torch.log(1 + torch.exp(z)) * d / 60)
    alive = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - a, 0)])
    A = scores.onset_log_survival(z, d)
    assert torch.allclose(A.exp(), alive)
    assert float(scores.onset_nll(A, "interval", 1, 3)) == pytest.approx(-math.log(float(alive[1] - alive[3])))
    assert float(scores.onset_nll(A, "right", 4)) == pytest.approx(-math.log(float(alive[4])))
    assert float(scores.onset_nll(A, "left", None, 2)) == pytest.approx(-math.log(float(1 - alive[2])))
    assert float(scores.onset_nll(A, "interval", 2, 3, entry=1)) == pytest.approx(-math.log(float((alive[2] - alive[3]) / alive[1])))


def test_l608_to_614_wear():
    """"s=softplus(z₂)+0.001. With ν=5 and r=(y−m)/s" and the density of l. 611, plus "log(training SD)" """
    from scipy import stats
    raw = torch.tensor([-0.4], dtype=torch.float64)
    s = scores.student_scale(raw)
    assert float(s) == pytest.approx(math.log(1 + math.exp(-0.4)) + 0.001, abs=1e-12)
    m, y, sd = torch.tensor([0.2], dtype=torch.float64), torch.tensor([1.9], dtype=torch.float64), 17.0
    assert float(scores.student_nll(m, s, y, sd)) == pytest.approx(-stats.t(5, 0.2, float(s)).logpdf(1.9) + math.log(17), abs=1e-10)


def test_l616_ordered_grades():
    """"b₁ free and b_j=b_{j−1}+softplus(d_j)+0.001 ... q_j=sigmoid(z−b_j) ... −log(q_j−q_{j+1}). Initialize cutpoints from smoothed training frequencies" """
    raw = torch.tensor([-0.5, 0.3, -2.0], dtype=torch.float64)
    b = [-0.5]
    for v in (0.3, -2.0):
        b.append(b[-1] + math.log(1 + math.exp(v)) + 0.001)
    assert scores.cutpoints(raw).tolist() == pytest.approx(b, abs=1e-12)
    q = [1.0, *(1 / (1 + math.exp(-(0.4 - v))) for v in b), 0.0]
    got = scores.ordinal_log_probs(torch.tensor(0.4, dtype=torch.float64), scores.cutpoints(raw))
    assert got.tolist() == pytest.approx([math.log(q[j] - q[j + 1]) for j in range(4)], abs=1e-10)
    assert heads._ordinal(torch.tensor([0.4, *raw.tolist()], dtype=torch.float64)).tolist() == pytest.approx(got.tolist(), abs=1e-12), "what the heads say is the same law"
    start = scores.ordinal_log_probs(torch.tensor(0.0), scores.cutpoints(scores.cutpoints_from([10, 5, 1]))).exp()
    assert start.tolist() == pytest.approx([11 / 19, 6 / 19, 2 / 19], abs=1e-3)


def test_l618_faults_and_unknown_classes():
    """"logsumexp(z)−z_y"; "average binary log scores over known entries only"; "Use cosine similarity divided by 0.1"; "one minus maximum similarity, reject above the validation known-score
    95th percentile"; "average within asset and class, then normalize the equal-asset class mean" """
    z = torch.tensor([[0.2, 1.5, -0.3]], dtype=torch.float64)
    assert float(scores.categorical_nll(z, torch.tensor([1]))) == pytest.approx(math.log(sum(math.exp(v) for v in (0.2, 1.5, -0.3))) - 1.5)
    one = scores.multilabel_nll(z, torch.tensor([[1, 0, 1]]), torch.tensor([[True, True, False]]))
    assert float(one) == pytest.approx((math.log(1 + math.exp(-0.2)) + math.log(1 + math.exp(1.5))) / 2)
    ids = lambda n: tuple(str(i) for i in range(n))
    X = {"a": (ids(3), torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])), "b": (ids(1), torch.tensor([[0.0, 1.0]]))}
    rule = adaptation.Prototypes(X, {"a": {"0": 0, "1": 0, "2": 1}, "b": {"0": 0}}, ["a", "b"])
    assert torch.allclose(rule.means[0], torch.tensor([1.0, 1.0]) / math.sqrt(2)), "two assets weigh the same, though one has two recordings"
    x = torch.tensor([[1.0, 0.0]])
    assert torch.allclose(rule.log_probs(x), torch.log_softmax(torch.tensor([[1 / math.sqrt(2), 0.0]], dtype=torch.float64) / 0.1, -1), atol=1e-6)
    assert float(rule.unknown_score(x)) == pytest.approx(1 - 1 / math.sqrt(2), abs=1e-6) and inspect.signature(adaptation.rejection).parameters["share"].default == 0.95


def test_l620_to_628_lifetime_on_bins():
    """"Δ=60 cutting seconds and K=max(10,ceil(maximum training follow-up/Δ))"; l. 623; "For positive event bin j the mass is S((j−1)Δ)h_j. At zero use p₀"; "interpolate log survival linearly
    within each bin"; "S(t)=S(KΔ)exp(−rate(t−KΔ))"; "S(left) times −expm1(−rate·duration)/rate" """
    t = registry.task("life.nonastreda")
    row = lambda s: ("a", targets.OBSERVED, s, s, s)
    assert t.width == 60 and targets.bins_of(t, {"q": row(130.0)}) == 10 and targets.bins_of(t, {"q": row(60.0 * 41 + 1)}) == 42
    z, p0, tail = [0.1, -1.0, 0.7, -0.2], 0.2, -0.5
    law = scores.SurvivalLaw(torch.tensor(z, dtype=torch.float64), 60, crossed=torch.tensor(math.log(p0 / (1 - p0)), dtype=torch.float64), tail=torch.tensor(tail, dtype=torch.float64))
    h, S = [1 / (1 + math.exp(-v)) for v in z], [1 - p0]
    for v in h:
        S.append(S[-1] * (1 - v))
    soft = lambda v: math.log(1 + math.exp(v))
    alive = lambda s: float(law.log_survival(torch.tensor([float(s)], dtype=torch.float64)).exp())
    assert [alive(60 * j) for j in range(5)] == pytest.approx(S)
    assert float(law.nll("observed", torch.tensor(130.0))) == pytest.approx(-math.log(S[2] * h[2])) and float(law.nll("observed", torch.tensor(0.0))) == pytest.approx(-math.log(p0))
    assert alive(75) == pytest.approx(S[1] * math.exp(-soft(z[1]) / 60 * 15)) and alive(300) == pytest.approx(S[4] * math.exp(-soft(tail) / 60 * 60))
    assert float(law.nll("interval", torch.tensor(60.0), torch.tensor(180.0))) == pytest.approx(-math.log(S[1] - S[3])) and float(law.nll("right_censored", torch.tensor(120.0))) == pytest.approx(-math.log(S[2]))
    assert float(law.nll("interval", torch.tensor(-1.0), torch.tensor(60.0))) == pytest.approx(-math.log(1 - S[1])), "an interval with zero starts before the mass at zero"
    mean = sum(S[j] * (1 - math.exp(-soft(z[j]))) / (soft(z[j]) / 60) for j in range(4))
    assert float(law.restricted_mean()) == pytest.approx(mean) and float(law.risk(180)) == pytest.approx(1 - S[3]) and float(law.tail_mass()) == pytest.approx(S[4])
    half = float(law.quantile(0.5))
    assert alive(half) == pytest.approx(0.5) and alive(half - 1) > 0.5


# 3.4 gains

def test_l632_the_scale_of_a_gain():
    assert targets.FLOOR == 0.0001


def test_l635_to_639_gains_and_interactions():
    """The two formulas; "eight losses, twelve directed addition edges and six square faces"; "Never assign a zero target to an invalid edge" """
    from wp13_evidence.views import EDGES, FACES
    assert (len(EDGES), len(FACES), len({(m, s) for m, s, _ in EDGES})) == (12, 6, 12)
    l = torch.arange(8, dtype=torch.float64) ** 1.5
    R, valid = 2.0, torch.ones(1, 12, dtype=torch.bool)
    valid[0, 3] = False
    out = gains.contrasts(l[None], torch.tensor([R], dtype=torch.float64), valid, torch.ones(1, 6, dtype=torch.bool))
    gain, pair = out[0], out[1]
    for k, (m, s, with_m) in enumerate(EDGES):
        assert with_m == s | 1 << m
        assert math.isnan(float(gain[0, k])) if k == 3 else float(gain[0, k]) == pytest.approx(float(l[s] - l[s | 1 << m]) / R)
    for k, (m, n, s, *_) in enumerate(FACES):
        want = float(l[s | 1 << m] + l[s | 1 << n] - l[s | 1 << m | 1 << n] - l[s]) / R
        assert float(pair[0, k]) == pytest.approx(want)


def test_l641_to_644_the_network_of_the_gain():
    """"[q,e_m,h(S),quality,offsets] of size 786. Apply LayerNorm, Linear(786,256), GELU, Linear(256,128), GELU, Linear(128,2). Emit mean u and v=clamp(raw,−6,4)" and its loss"""
    n = gains.GainNet().net
    assert [type(m) for m in n] == [nn.LayerNorm, nn.Linear, nn.GELU, nn.Linear, nn.GELU, nn.Linear] and maps(n) == [(786, 256), (256, 128), (128, 2)] and (gains.LOW, gains.HIGH) == (-6, 4)
    g, u, v = (torch.tensor([x], dtype=torch.float64) for x in (0.7, -0.2, 0.5))
    assert float(scores.normal_quasi_nll(g, u, v)) == pytest.approx(0.5 * (math.exp(-0.5) * 0.81 + 0.5))


def test_l649_the_network_of_the_pairs():
    """"sum(P(e_m)⊙P(e_n)⊙D([q,h(S)]))/4 with bias-free maps"; "u_m(empty)+0.5 sum over other present n of Î_mn(empty)" """
    p = gains.PairNet()
    assert maps(p) == [(256, 16), (512, 16)] and p.p.bias is None and p.d.bias is None
    from b_small import evidence
    from wp13_evidence.views import EDGES, FACES
    small, x = gains.PairNet(32), evidence()
    got = small(x)
    for k, (m, n, s, *_) in enumerate(FACES):
        want = (small.p(x.e[0, m]) * small.p(x.e[0, n]) * small.d(torch.cat([x.q[0, 0], x.h[0, s]]))).sum() / 4
        assert float(got[0, 0, k].detach()) == pytest.approx(float(want.detach()), rel=1e-4, abs=1e-6)
    u, i = torch.randn(1, 1, 12), torch.randn(1, 1, 6)
    out = gains.modifier("expansion", gains.Predicted(u, torch.zeros_like(u)), i)
    alone = {m: float(u[0, 0, k]) for k, (m, s, _) in enumerate(EDGES) if s == 0}
    two = {frozenset((m, n)): float(i[0, 0, k]) for k, (m, n, s, *_) in enumerate(FACES) if s == 0}
    assert float(out[0, 7, 0, 1]) == pytest.approx(alone[1] + 0.5 * (two[frozenset((0, 1))] + two[frozenset((1, 2))]), abs=1e-6)
    assert float(out[0, 3, 0, 1]) == pytest.approx(alone[1] + 0.5 * two[frozenset((0, 1))], abs=1e-6)


def test_l651_to_657_the_router():
    """"a_mt=Q(q)ᵀK(x_mt)/√32−log n_m+β tanh(u_m/τ)"; "Softmax over valid tokens and null"; "The null value is zero and its logit is zero"; "β∈{0,0.5,1,2} and τ∈{0.25,1,2}" """
    assert router.BETA == (0, 0.5, 1, 2) and router.TAU == (0.25, 1, 2)
    torch.manual_seed(0)
    r = router.Router(256, 8, 1024, 0.1).double().eval()
    q, x = torch.randn(1, 1, 256, dtype=torch.float64), torch.randn(1, 2, 3, 256, dtype=torch.float64)
    seen = torch.tensor([[[True, True, False], [True, True, True]]])
    u = torch.tensor([[[[0.8, -1.5, 0.0]]]], dtype=torch.float64)
    out, mass = r(q, x, seen, torch.tensor([[0, 1]]), torch.ones(1, 1, 2, dtype=torch.bool), u, beta=0.5, tau=0.25)
    Q, tokens = r.q(r.norm(q[0, 0])).reshape(8, 32), [(m, x[0, m, t]) for m in range(2) for t in range(3) if seen[0, m, t]]
    y, share = [], torch.zeros(2, dtype=torch.float64)
    for h in range(8):
        a = [float(Q[h] @ r.k(r.memory_norm(v)).reshape(8, 32)[h]) / math.sqrt(32) - math.log((2, 3)[m]) + 0.5 * math.tanh(float(u[0, 0, 0, m]) / 0.25) for m, v in tokens]
        w = torch.softmax(torch.tensor([*a, 0.0], dtype=torch.float64), 0)
        y.append(sum(w[k] * r.v(r.memory_norm(v)).reshape(8, 32)[h] for k, (_, v) in enumerate(tokens)))
        for k, (m, _) in enumerate(tokens):
            share[m] += w[k].detach() / 8
    z = q[0, 0] + r.out(torch.cat(y))
    assert torch.allclose(out[0, 0, 0], z + r.ff(z), atol=1e-10) and torch.allclose(mass[0, 0, 0, :2], share, atol=1e-10)


def test_l661_random_deletions_to_compare_with():
    assert explanations.RANDOM == 32


# part 4 training

def test_l674_the_optimizer_and_its_schedule():
    """"4 assets × 8 queries ... AdamW with betas (0.9,0.999), epsilon 1e−8, decay 0.01 except biases and normalization, clipping at 1, LR 0.0003 ... 0.00003 ... 0.00001 ... 5% linear warmup then
    cosine to 1% of initial rate ... patience 8" and l. 235 "seeds 17, 43, 101" """
    assert (optim.BETAS, optim.EPS, optim.DECAY, optim.CLIP) == ((0.9, 0.999), 1e-8, 0.01, 1) and optim.RATES == dict(new=3e-4, adapter=3e-5, native=1e-5) and optim.SEEDS == (17, 43, 101)
    f = [optim.factor(k, 200) for k in range(201)]
    assert f[:10] == pytest.approx([(k + 1) / 10 for k in range(10)]) and f[10] == pytest.approx(1) and f[105] == pytest.approx(0.505, abs=0.001) and f[200] == pytest.approx(0.01) and max(f) <= 1
    p = inspect.signature(study.Sampler).parameters
    assert (p["assets"].default, p["queries"].default, optim.Schedule(epochs=1).patience) == (4, 8, 8)
    net = nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3))
    decays = {id(v): g["weight_decay"] for g in optim.groups([(net, "new")]) for v in g["params"]}
    assert [decays[id(v)] for v in (net[0].weight, net[0].bias, net[1].weight, net[1].bias)] == [0.01, 0, 0, 0]


def test_l676_support_draws():
    """"target support draws of 0,1,2,4,8 assets, ten seeded draws without replacement" """
    assert adaptation.BUDGETS == (0, 1, 2, 4, 8) and adaptation.DRAWS == 10
    assets = tuple(World(assets=18, passes=2, awkward=False).cohort.assets)
    rows = [r for r in adaptation.draws(assets, 17) if r["assets"] is not None]
    assert rows == [r for r in adaptation.draws(assets, 17) if r["assets"] is not None], "seeded"
    assert {(r["draw"], r["size"]) for r in rows} == {(d, b) for d in range(10) for b in (0, 1, 2, 4, 8)}
    assert all(len(set(r["assets"])) == len(r["assets"]) == r["size"] and not set(r["assets"]) & set(r["evaluation"]) for r in rows)
    assert all(len({r["evaluation"] for r in rows if r["draw"] == d}) == 1 for d in range(10)), "identical evaluation assets across compared methods"


def test_l684_weights_of_the_losses():
    """"Train L_gain + 0.25 L_pair in utility fitting. In joint adaptation use L_supervised + 0.5 L_gain + 0.125 L_pair" """
    k = torch.Generator().manual_seed(0)
    g, u, v, i, j = (torch.randn(2, 1, n, generator=k).double() for n in (12, 12, 12, 6, 6))
    p = gains.Predicted(u, v, i)
    quasi = lambda: (0.5 * (torch.exp(-v) * (g - u) ** 2 + v)).mean()
    for want in ((1, 0.25), (0.5, 0.125)):
        total, _ = gains.utility_loss(p, g, j, gain_weight=want[0], pair_weight=want[1])
        assert float(total) == pytest.approx(float(want[0] * quasi() + want[1] * ((i - j) ** 2).mean()))
    assert float(gains.utility_loss(p, g, j)[0]) == pytest.approx(float(quasi() + 0.25 * ((i - j) ** 2).mean()))
    assert "share=(0.5, 0.125)" in inspect.getsource(train)


def test_l685_scenarios_of_training(world):
    """"natural, deletion, contiguous block outage, delay and corruption probabilities 0.50, 0.20, 0.15, 0.10, 0.05 ... blocks of 1, 3 or 5 releases, delay by 1 or 3 release positions, Gaussian
    signal noise at 10 or 20 dB, image blur at 1 or 3 native pixels" """
    assert history.SCENARIOS == dict(natural=0.5, deletion=0.2, block=0.15, delay=0.1, corruption=0.05)
    rng, found, sizes = np.random.default_rng(0), Counter(), {"block": set(), "delay": set(), "corruption": set()}
    for _ in range(1500):
        name, _, _, log = history.draw(world.cohort, world.scope.fit[0], rng)
        found[name] += 1
        if name in sizes:
            sizes[name].add(log.get("length", log.get("positions", log.get("variant"))))
    assert all(found[k] / 1500 == pytest.approx(v, abs=0.04) for k, v in history.SCENARIOS.items())
    assert sizes == dict(block={1, 3, 5}, delay={1, 3}, corruption=sizes["corruption"]) and sizes["corruption"] <= {"noise10", "noise20", "blur1", "blur3"} and len(sizes["corruption"]) >= 2


def test_l685_the_strength_of_a_corruption():
    """"Gaussian signal noise at 10 or 20 dB, image blur at 1 or 3 native pixels" """
    from scipy.ndimage import gaussian_filter
    x = np.sin(np.linspace(0, 400, 16 * 512)).reshape(16, 1, 512).astype(np.float32)
    signal = data.Payload("signal", x, rate=1000.0)
    for name, db in (("noise10", 10), ("noise20", 20)):
        extra = encoders.corrupt(signal, name, "a").values - x
        assert 10 * math.log10(float((x - x.mean()).var() / extra.var())) == pytest.approx(db, abs=0.3)
    y = np.random.default_rng(0).integers(0, 256, (3, 40, 40)).astype(np.uint8)
    for name, pixels in (("blur1", 1), ("blur3", 3)):
        want = np.stack([gaussian_filter(c.astype(np.float32), pixels) for c in y])
        assert np.abs(encoders.corrupt(data.Payload("image", y), name, "a").values - want).max() <= 0.51
