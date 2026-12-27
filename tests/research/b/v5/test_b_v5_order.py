"""What single sources, pairs and triples are worth, in worlds where the right answer is known. SYNTHETIC: ideal forecasters of binary outcomes, no machine."""

import math
from itertools import product

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from wp13_evidence.v5 import evidence_graph as graphs, utility
from wp13_evidence.views import EDGES, MASKS

LOG2, D = math.log(2), 16
BEFORE, AFTER = ([e[i] for e in EDGES] for i in (1, 2))


def expected_losses(outcome, see):
    """Mean log loss of the ideal forecaster under every view. outcome(bits) -> 0 or 1; see(bits, S) -> what view S shows"""
    worlds = list(product((0, 1), repeat=3))
    out = []
    for s in range(MASKS):
        by = {}
        for w in worlds:
            by.setdefault(see(w, s), []).append(outcome(w))
        out.append(-sum(sum(v) / len(v) * math.log(max(sum(v) / len(v), 1e-300)) * len(v) + (1 - sum(v) / len(v)) * math.log(max(1 - sum(v) / len(v), 1e-300)) * len(v) for v in by.values()) / len(worlds))
    return torch.tensor(out, dtype=torch.float64)


shown = lambda w, s: tuple(w[m] if s >> m & 1 else None for m in range(3))


def test_ideal_forecasts_have_the_stated_effects():
    c = lambda outcome, see=shown: graphs.coefficients(graphs.benefit(expected_losses(outcome, see)))
    want = lambda **k: torch.tensor([k.get(f"c{t}", 0.0) for t in range(MASKS)], dtype=torch.float64)
    # two sources whose answer needs both; three whose answer needs all; one source that repeats another; a source that says nothing
    assert torch.allclose(c(lambda w: w[0] ^ w[1]), want(c3=LOG2), atol=1e-12)
    parity = c(lambda w: w[0] ^ w[1] ^ w[2])
    assert torch.allclose(parity, want(c7=LOG2), atol=1e-12)
    f = graphs.rebuild(parity)
    assert bool((f[:7].abs() < 1e-12).all()) and float(f[7]) == pytest.approx(LOG2)
    assert torch.allclose(c(lambda w: w[0], lambda w, s: w[0] if s & 3 else None), want(c1=LOG2, c2=LOG2, c3=-LOG2), atol=1e-12)
    assert torch.allclose(c(lambda w: w[0]), want(c1=LOG2), atol=1e-12)
    # a fair division: parity in thirds, a duplicate in halves, nothing for noise
    assert torch.allclose(graphs.shapley(f), torch.full((3,), LOG2 / 3, dtype=torch.float64))
    assert torch.allclose(graphs.shapley(graphs.rebuild(want(c1=LOG2, c2=LOG2, c3=-LOG2))), torch.tensor([LOG2 / 2, LOG2 / 2, 0.0], dtype=torch.float64))
    # a pair effect that is there only beside the third source
    assert torch.allclose(graphs.faces(f), graphs.faces_of(parity)) and int((graphs.faces(f).abs() > 1e-9).sum()) == 3


# readouts that learn these effects from contents. A source is clean or blurred, and only the encoder can tell; blurred sources are worth nothing.

class World:
    """kinds: 0 pair needed (a, b), 1 all three needed, 2 b repeats a, 3 only a speaks"""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)
        self.mix = torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(5)))[0]  # contents are rotated: no single coordinate is the answer
        self.names = torch.randn(4, D, generator=torch.Generator().manual_seed(6))

    def draw(self, n):
        g = self.g
        kind, clean = torch.randint(0, 4, (n,), generator=g), torch.rand(n, 3, generator=g) < 0.75
        x = 0.3 * torch.randn(n, 3, D, generator=g)
        x[..., 0] += torch.where(clean, 1.0, -1.0) * torch.where(torch.rand(n, 3, generator=g) < 0.5, 1.0, -1.0)
        x[..., 1] = x[..., 0].sign() * torch.where(clean, 1.0, -1.0)  # clean is the agreement of two signs: linear encoders are blind to it
        x[..., 2:5] += torch.eye(3)
        c = torch.zeros(n, MASKS, dtype=torch.float64)
        a, b, third = clean.unbind(-1)
        c[:, 3] += LOG2 * ((kind == 0) & a & b)
        c[:, 7] += LOG2 * ((kind == 1) & a & b & third)
        c[:, 1] += LOG2 * ((kind >= 2) & a)
        c[:, 2] += LOG2 * ((kind == 2) & b)
        c[:, 3] -= LOG2 * ((kind == 2) & a & b)
        return x @ self.mix, self.names[kind], kind, c


class Reader(nn.Module):
    """The effect readout behind a nonlinear encoder with intercepts; the source embeddings of every view are the same because the sources do not interact"""

    def __init__(self, highest=3, linear=False):
        super().__init__()
        self.encode = nn.Linear(D, D) if linear else nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, D))
        self.effects = graphs.Effects(D, highest)

    def forward(self, x, q):
        e = self.encode(x)
        c, v = self.effects(e[:, None, None].expand(-1, 1, MASKS, -1, -1), q[:, None], torch.zeros_like(q))
        return c[:, 0], v[:, 0]


def learn(net, loss, steps, rate=3e-3):
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps)
    for _ in range(steps):
        opt.zero_grad()
        loss().backward()
        opt.step(), plan.step()
    return net.eval()


@pytest.fixture(scope="module")
def readers():
    out = {}
    for highest in (3, 2):
        torch.manual_seed(17)
        w, net = World(1), Reader(highest)

        def loss():
            x, q, _, c = w.draw(256)
            mu, v = net(x, q)
            return (0.5 * ((c - mu) ** 2 * torch.exp(-v) + v) + 0.1 * (c - mu) ** 2)[:, 1:].mean() + ((graphs.rebuild(mu) - graphs.rebuild(c)) ** 2).mean()
        out[highest] = learn(net, loss, 700)
    return out


def test_the_readout_learns_pairs_triples_duplicates_and_noise(readers):
    x, q, kind, c = World(2).draw(2000)
    with torch.no_grad():
        mu, _ = readers[3](x, q)
    error = (mu - c).abs().mean(0)
    assert float(error.max()) < 0.08, error
    whole = lambda k, t: float(mu[(kind == k) & (c[:, t].abs() > 0.1), t].mean())
    assert whole(0, 3) == pytest.approx(LOG2, abs=0.1) and whole(1, 7) == pytest.approx(LOG2, abs=0.1) and whole(2, 3) == pytest.approx(-LOG2, abs=0.1)
    assert float(mu[kind == 1][:, 1:7].abs().mean()) < 0.05, "parity has no effect below the triple"
    assert float(mu[kind == 3][:, [2, 4, 6]].abs().mean()) < 0.05, "noise is worth nothing"


def test_without_a_triple_the_benefit_of_parity_is_out_of_reach(readers):
    """The control with pairs only: it cannot say that three are worth something while every two are worth nothing"""
    x, q, kind, c = World(3).draw(2000)
    on = (kind == 1) & (c[:, 7] > 0)
    with torch.no_grad():
        f = {h: graphs.rebuild(net(x, q)[0])[on] for h, net in readers.items()}
    miss = {h: float((v - graphs.rebuild(c)[on]).abs().sum(-1).mean()) for h, v in f.items()}
    assert float(f[3][:, 7].mean()) == pytest.approx(LOG2, abs=0.1) and miss[2] > 3 * miss[3], miss


# the law of a gain: one source, right nine times in ten at home, wrong nine times in ten after a change of its mounting

@pytest.fixture(scope="module")
def laws():
    out = {}
    for kind in ("mixture", "gaussian"):
        torch.manual_seed(17)
        g = torch.Generator().manual_seed(4)

        def draw(n):
            moved = torch.rand(n, generator=g) < 0.4
            quality = 0.2 * torch.randn(n, 16, generator=g)
            quality[:, 3] += moved.float()
            right = torch.rand(n, generator=g) < torch.where(moved, 0.1, 0.9)
            p = 0.9 + 0.03 * (torch.rand(4, n, generator=g) - 0.5)  # four teachers that all trust it
            return moved, quality, torch.log(torch.where(right, p, 1 - p) / 0.5)
        net, blank = utility.Utility(D, kind), lambda n: [torch.zeros(n, D), torch.ones(n, D), torch.zeros(n, D)]
        of = lambda quality: net.law(net.features(*blank(len(quality)), quality, torch.zeros(len(quality), 40), torch.zeros(len(quality), 24)))

        def loss():
            _, quality, gains = draw(256)
            return utility.nll(of(quality), kind, gains).mean()
        learn(net, loss, 500)
        moved, quality, gains = draw(4000)
        with torch.no_grad():
            law = of(quality)
            out[kind] = dict(moved=moved, mean=law.mean(), harm=law.below(-utility.EPS), good=law.above(0.0), gains=gains, nll=float(utility.nll(law, kind, gains).mean()))
    return out


def test_a_harmful_change_is_seen_before_the_outcome(laws):
    r = laws["mixture"]
    home, away = ~r["moved"], r["moved"]
    truth = lambda p: p * math.log(1.8) + (1 - p) * math.log(0.2)
    assert float(r["mean"][home].mean()) == pytest.approx(truth(0.9), abs=0.1) and float(r["mean"][away].mean()) == pytest.approx(truth(0.1), abs=0.1)
    assert float(r["harm"][home].mean()) == pytest.approx(0.1, abs=0.05) and float(r["harm"][away].mean()) == pytest.approx(0.9, abs=0.05)
    # the same chance over all queries, bin by bin; four teachers of one query are one outcome
    gap = utility.calibration(r["good"], r["gains"][0] > 0)[1]
    assert gap < 0.05, gap


def test_a_mixture_describes_two_outcomes_better_than_one_normal_law(laws):
    assert laws["mixture"]["nll"] < laws["gaussian"]["nll"] - 0.5
    gap = {k: utility.calibration(v["good"], v["gains"][0] > 0)[1] for k, v in laws.items()}
    assert gap["mixture"] < gap["gaussian"]
