"""Part IV of the V5 document: its reference checks, copied, and the same conventions asked of the code."""

from math import comb, erfc, exp, isclose, log, sqrt

import pytest
import torch

from wp13_evidence.v5 import evidence_graph, experts, lifetime, utility

D = torch.float64


def test_the_checks_of_the_document():
    def check(a, b):
        assert isclose(a, b, abs_tol=1e-8, rel_tol=1e-7), (a, b)

    def subsets(s):
        return [a for a in range(8) if a & s == a]
    bits = int.bit_count
    for F in [[0, 1, -1, 2, 3, .5, -2, 4], [0] * 7 + [log(2)]]:
        c = [sum((-1) ** (bits(s) - bits(a)) * F[a] for a in subsets(s)) for s in range(8)]
        for s in range(8):
            check(sum(c[a] for a in subsets(s)), F[s])
    check(c[7], log(2))
    assert sum(3 - bits(s) for s in range(8)) == 12
    assert sum(comb(3 - bits(s), 2) for s in range(8)) == 6
    Phi = lambda z: .5 * erfc(-z / sqrt(2))
    check(sum(.5 * Phi(m) for m in (-1., 1.)), .5)
    S = lambda t: .3 * .8 * exp(-2 * t / 1000) + .7 * .9 * exp(-t / 1000)
    check(.3 * .2 + .7 * .1 + S(0), 1)
    check(S(0) - S(300) + S(300) - S(600) + S(600), S(0))
    assert S(0) > S(300) > S(600) > 0
    check((S(300 - .001) - S(300 + .001)) / .002, (.3 * .8 * 2 * exp(-.6) + .7 * .9 * exp(-.3)) / 1000)
    assert exp(-.1 * 2) > exp(-3 * 1)  # switching experts can increase survival
    for d in (384, 512):
        assert 3 * d + 16 + 40 + 64 == 3 * d + 120
        assert 256 + 2 * d + 32 + 1 == 2 * d + 289
        assert 3 * 64 + 2 * d + 3 == 195 + 2 * d


def test_the_code_has_these_conventions():
    F = torch.tensor([[0, 1, -1, 2, 3, .5, -2, 4], [0] * 7 + [log(2)]], dtype=D)
    c = evidence_graph.coefficients(F)
    assert torch.allclose(evidence_graph.rebuild(c), F) and float(c[1, 7]) == pytest.approx(log(2))
    law = utility.Law(torch.log(torch.tensor([.5, .5], dtype=D)), torch.tensor([-1., 1.], dtype=D), torch.ones(2, dtype=D))
    assert float(law.above(0.0)) == pytest.approx(.5, abs=1e-12)

    class Constant:
        """Two experts with hazards 2 and 1 per ks"""
        def __call__(self, h, seconds):
            rate = torch.tensor([2., 1.], dtype=D)[:, None]
            return rate.expand(*h.shape[:-1], seconds.shape[-1])
    h = lifetime.Hazard(Constant(), torch.zeros(2, 4, dtype=D), torch.logit(torch.tensor([.2, .1], dtype=D)))
    m = lifetime.Mixture(h, torch.log(torch.tensor([.3, .7], dtype=D)))
    S = lambda t: .3 * .8 * exp(-2 * t / 1000) + .7 * .9 * exp(-t / 1000)
    for t in (0., 300., 600., 1234.5):
        assert float(torch.exp(m.log_survival(t))) == pytest.approx(S(t), abs=1e-12)
    assert float(torch.exp(m.log_zero())) == pytest.approx(.13, abs=1e-12)
    assert float(torch.exp(m.log_density(300.))) == pytest.approx((.3 * .8 * 2 * exp(-.6) + .7 * .9 * exp(-.3)) / 1000, abs=1e-14)
    for d in (384, 512):
        assert utility.Utility(d).width == 3 * d + 120 and experts.Router(d, 4).width == 2 * d + 289
        assert evidence_graph.Effects(d).net[0].normalized_shape == (195 + 2 * d,)
