"""Comparators on a finished network: generative imputation, lifetimes by flow matching, and the choice of a cheap subset.
Where a law has an exact solution, the exact solution stands in for the network."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, optim, registry, study, targets, views
from wp13_evidence.v5 import comparators, imputation, model

MEAN, SD = 0.7, 0.4


class Noise(torch.nn.Module):
    """The best possible guess of the noise in x = sqrt(a) x0 + sqrt(1 - a) e for x0 ~ N(MEAN, SD^2)"""

    def forward(self, x, s, condition):
        a = imputation.cosine()[(s * imputation.STEPS["diffusion"]).round().long()][:, None].to(x)
        return torch.sqrt(1 - a) * (x - torch.sqrt(a) * MEAN) / (a * SD ** 2 + 1 - a)


class Field(torch.nn.Module):
    """The marginal field between N(0, 1) and N(MEAN, SD^2) for straight lines"""

    def forward(self, x, s, condition):
        s = s[:, None]
        return MEAN + (s * SD ** 2 - (1 - s)) / (s ** 2 * SD ** 2 + (1 - s) ** 2) * (x - s * MEAN)


def test_schedule_and_time_code():
    a = imputation.cosine()
    assert len(a) == 101 and a[0] == 1 and bool((a[1:] < a[:-1]).all()) and a[-1] < 1e-3
    c = imputation.time_code(torch.linspace(0, 1, 101, dtype=torch.float64))
    assert c.shape == (101, 64) and torch.cdist(c, c).fill_diagonal_(1).min() > 1e-2  # every step has its own code


def test_diffusion_and_flow_recover_a_normal_law():
    g = torch.Generator().manual_seed(0)
    n, c = 20000, torch.zeros(20000, 0, dtype=torch.float64)
    x = imputation.diffusion_sample(Noise(), torch.randn(101, n, 1, generator=g, dtype=torch.float64), c)
    assert float(x.mean()) == pytest.approx(MEAN, abs=0.015) and float(x.std()) == pytest.approx(SD, abs=0.015)
    e = torch.randn(n, 1, generator=g, dtype=torch.float64)
    y = imputation.heun(Field(), e, c)
    assert torch.allclose(y, MEAN + SD * e, atol=2e-3)  # the exact transport of a line onto a line
    assert torch.allclose(imputation.heun(Field(), y, c, backward=True), e, atol=2e-3)
    fine = (imputation.heun(Field(), e, c, steps=64) - MEAN - SD * e).abs().max()
    assert fine < 0.35 * (y - MEAN - SD * e).abs().max()  # second order: a quarter of the error with half the step


def test_the_losses_are_lowest_at_the_exact_solution():
    x, c = MEAN + SD * torch.randn(40000, 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64), torch.zeros(40000, 0, dtype=torch.float64)

    def score(loss, net):
        return float(loss(net, x, c, torch.Generator().manual_seed(2)).mean())

    class Off(torch.nn.Module):
        def __init__(self, net, by):
            super().__init__()
            self.net, self.by = net, by

        def forward(self, *a):
            return self.net(*a) + self.by
    for loss, net in ((imputation.diffusion_loss, Noise()), (imputation.matching_loss, Field())):
        best = score(loss, net)
        assert best < min(score(loss, Off(net, 0.1)), score(loss, Off(net, -0.1)))


def test_the_survival_of_a_matched_life_is_exact_for_a_lognormal_one():
    life = imputation.LifeMatching(4, ["life.synthetic"])
    life.net = torch.nn.ModuleDict({k: Field() for k in life.net})
    life.mean[0], life.sd[0] = 0.3, 0.8
    t = torch.tensor([0.0, 200.0, 900.0, 2500.0, 6000.0, 20000.0], dtype=torch.float64)
    s = life.log_survival("life.synthetic", torch.zeros(3, 4), t)
    z = (torch.log(t[1:] / 1000) - 0.3 - 0.8 * MEAN) / (0.8 * SD)
    want = torch.special.log_ndtr(-z)
    assert bool((s[:, 0] == 0).all()) and torch.allclose(torch.exp(s[:, 1:]), torch.exp(want).expand(3, -1), atol=2e-3)
    assert bool((s[:, 1:] <= s[:, :-1]).all())


# on a small network

@pytest.fixture(scope="module")
def finished(small, facts):
    size = dict(arm="test", dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 2), experts=2, graph=1)
    net = model.build_model(size, facts, ("test",), facts.features, 17)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in net.parameters():
            p += 0.05 * torch.randn(p.shape, generator=g)
    return net.eval()


def test_a_draw_changes_the_forecast_and_is_no_observation(small, finished):
    b, masks = small.pack(), torch.arange(views.MASKS)
    masks = masks.expand(len(b), -1)
    imputer = imputation.Imputer(32, "matching")
    with torch.no_grad():
        for p in imputer.net.leave[-1].parameters():
            p.fill_(0.1)
        plain, full = model.sparing(finished, b, masks, draws=2), imputation.Filled(finished, imputer, 2)(b, masks)
    n = "wear.synthetic"
    have = [m for m, v in enumerate(registry.SOURCES["synthetic"]) if v]
    everything = sum(1 << m for m in have)
    assert len(have) >= 2
    for s in range(views.MASKS):
        whole = (finished.present(b) & s) == everything  # nothing is missing, so nothing is drawn
        for q in range(len(b)):
            assert torch.allclose(plain.params[n][q, s], full.params[n][q, s], atol=1e-5) == bool(whole[q])
    for k in ("gain", "logvar", "positive"):
        assert torch.equal(getattr(plain.predicted, k), getattr(full.predicted, k))  # the utility knows of no draw
    for d, e in zip(plain.draws, full.draws):
        assert torch.equal(d.log_weight, e.log_weight)  # nor does the router
    with torch.no_grad():
        again = imputation.Filled(finished, imputer, 2)(b, masks)
    assert torch.equal(again.params[n], full.params[n])


def test_a_draw_in_one_view_is_not_seen_by_another(small, finished):
    b = small.pack()
    imputer = imputation.Imputer(32, "matching")
    with torch.no_grad():
        for p in imputer.net.leave[-1].parameters():
            p.fill_(0.1)
        both = imputation.Filled(finished, imputer, 1)(b, torch.tensor([[0, 1]]).expand(len(b), -1))
        one = imputation.Filled(finished, imputer, 1)(b, torch.tensor([[0]]).expand(len(b), -1))
    assert torch.allclose(both.params["wear.synthetic"][:, :1], one.params["wear.synthetic"], atol=1e-5)


def test_imputers_learn_from_pairs_that_were_there(small, finished):
    data = imputation.paired(finished, small.study, small.study.training[:2])
    q, m, s = imputation.examples(data)
    assert len(q) and bool(data["there"][q, m].all()) and bool(data["valid"][q, s].all()) and not bool((s >> m & 1).any())
    for kind in imputation.STEPS:
        made, log = imputation.fit_imputer(finished, small.study, kind, optim.Schedule(epochs=2, steps=2), 17, size=32)
        assert log["pairs"] and np.isfinite(log["validation"] if log["validation"] is not None else 0) and bool((made.sd > 0).all())
        assert any(float(p.detach().abs().sum()) > 0 for p in made.net.leave[-1].parameters())  # it has moved from zero


def test_the_comparator_of_lives_keeps_everything_but_the_lives(small, finished, monkeypatch):
    with pytest.raises(common.contracts.Unsupported, match="no life"):  # every end lies between two looks: this comparator has nothing to learn from
        imputation.fit_life(finished, small.study, optim.Schedule(epochs=1, steps=1), 17)
    batch = small.study.supervision.batch

    def ended(*a, **k):
        return {n: dataclasses.replace(t, code=torch.where(t.code == targets.INTERVAL, targets.OBSERVED, t.code), value=t.upper) if n == "life.synthetic" else t for n, t in batch(*a, **k).items()}
    monkeypatch.setattr(small.study.supervision, "batch", ended)
    made, log = imputation.fit_life(finished, small.study, optim.Schedule(epochs=1, steps=2), 17, size=32)
    b, n = small.pack(), "life.synthetic"
    whole = torch.full((len(b), 1), views.MASKS - 1)
    with torch.no_grad():
        y, z, direct = model.sparing(finished, b, whole), imputation.LifeMatched(finished, made)(b), finished(b)
    valid = study.view_valid(b, whole)[:, 0]
    assert valid.any() and torch.equal(y.params[n][valid], direct.params[n][valid])  # where a source never came, only `sparing` has an answer
    assert log["lives"][n] and y.params[n].shape == z.params[n].shape and torch.equal(y.params["wear.synthetic"], z.params["wear.synthetic"])
    assert not torch.allclose(y.params[n], z.params[n]) and torch.equal(y.params[n][..., 0], z.params[n][..., 0]) and bool(torch.isfinite(z.params[n]).all())


# subsets

def test_excess_loss_is_that_of_the_views():
    f = torch.rand(5, 2, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(0))  # benefit of every view
    gain = torch.stack([f[..., a] - f[..., b] for _, b, a in views.EDGES], -1)
    present = torch.tensor([7, 3, 5, 0, 7])
    gain[4, 0, [k for k, (_, b, a) in enumerate(views.EDGES) if (b, a) == (3, 7)][0]] = math.nan
    y = comparators.excess(gain, present)
    for q, p in enumerate(present.tolist()):
        for s in range(8):
            if s & ~p:
                assert bool(torch.isnan(y[q, :, s]).all())
            elif q < 4:
                assert torch.allclose(y[q, :, s], f[q, :, p] - f[q, :, s])
    assert math.isnan(y[4, 0, 3]) and y[4, 0, 7] == 0 and torch.isfinite(y[4, 1, 3])


def test_the_smallest_subset_within_the_tolerance_is_chosen():
    g = torch.Generator().manual_seed(4)
    p, view = torch.rand(40, 3, 8, generator=g), torch.randint(8, (40, 4), generator=g)
    valid = torch.rand(40, 8, generator=g) < 0.8
    for tolerance in (0.0, 0.1, 0.4):
        got = comparators.choose(p, view, tolerance, valid)
        for q in range(40):
            for s in range(4):
                v = int(view[q, s])
                for t in range(3):
                    ok = [k for k in range(8) if not k & ~v and (k == v or bool(valid[q, k]) and float(p[q, t, k] - p[q, t, v]) <= tolerance)]
                    assert int(got[q, s, t]) == min(ok, key=lambda k: (bin(k).count("1"), float(p[q, t, k])))


def test_the_selector_reads_only_what_it_chose(small, facts, table):
    net = model.build_model(dict(arm="test", dims=DIMS, dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", dropout=0.0, draws=(1, 1), routing="none", signal="none", graph=0, decoder=2, effects="none", domain=False,
                                 local=False, experts=1), facts, ("test",), facts.features, 17).eval()
    made, log = comparators.fit_subset(net, small.study, table, optim.Schedule(epochs=1, steps=2), 17, (0, 1), size=32)
    assert log["labels"] and "not reproduced" in log["note"]
    b = small.pack()
    masks = torch.tensor([model.FULL, *range(8)]).expand(len(b), -1)
    with torch.no_grad():
        made.tolerance.fill_(1e9)  # anything goes: the smallest set is the empty one wherever it can occur
        y, z = net(b, masks), comparators.Chosen(net, made)(b, masks)
    for n in z.params:
        at = z.extra[f"chosen/{n}"]
        assert bool((at[:, 0][b.mask_valid[:, 0]] == 0).all())
        assert torch.allclose(z.params[n], y.params[n][:, 1:].gather(1, at[..., None].expand(-1, -1, y.params[n].shape[-1])), atol=1e-5)
        assert bool(((at & ~torch.where(masks < 0, net.present(b)[:, None], masks)) == 0).all())
    s = net.encode(b)
    x = comparators.preview(b, s.evidence, s.history[:, 0])
    s.evidence.e = s.evidence.e + 1  # what a source says is not known before it is read
    assert torch.equal(x, comparators.preview(b, s.evidence, s.history[:, 0]))
