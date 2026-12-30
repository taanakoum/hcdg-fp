"""The learned degradation memory (extension of C1 and 2.2): V3.1 is nested exactly, the rate stays bounded, the past matters where it should,
and every reading counts once."""

import dataclasses
import math

import numpy as np
import pytest
import torch

from wp12_research import memory
from wp12_research import train as tr
from wp12_research.conditional_innovations import ObservationModel, no_baseline
from wp12_research.observations import Timeline
from wp12_research.process import HostNoise, Noise, ProcessSpec, State, WearProcess, rollout
from wp12_research.replay import Session
from wp12_research.smc import Filter, Settings
from wp12_research.survival import crossings

from test_a_train import SMALL, fitted, forecasts, quick_grid, world  # noqa: F401  (fixtures)

torch.set_num_threads(2)
D = torch.float64
ALL = [dict(memory=32), dict(memory=8), dict(memory=32, memory_noise=False), dict(memory=32, memory_kind="forgetful"), dict(memory=32, memory_kind="cde", sources=3)]


def process(seed=0, awake=False, **how):
    """awake: with a readout that is not zero, as after a fit."""
    torch.manual_seed(seed)
    p = WearProcess(ProcessSpec("neural", kappa=0.1, **how), mu=math.log(40.0), w0_mean=15.0, w0_sd=3.0).requires_grad_(False)
    if awake:
        p.memory.double()
        torch.nn.init.normal_(p.memory.gain.weight, 0, 1.0)
    return p


def begin(p, n=500, rows=2, seed=1):
    noise = Noise(seed)
    return p.initial(noise.at(k="w").uniform((rows, n)), p.sigma_u * noise.at(k="u").normal((rows, n)))


ZERO = torch.zeros(2, 1, dtype=D)


@pytest.mark.parametrize("how", ALL)
def test_before_any_fit_it_is_the_process_without_memory_to_the_last_bit(how):
    a, b = process(), process(**how)
    x, y = begin(a), begin(b)
    for (p, _), (q, _) in zip(rollout(a, x, ZERO, [ZERO + 0.13, ZERO + 1.0], Noise(3)), rollout(b, y, ZERO, [ZERO + 0.13, ZERO + 1.0], Noise(3))):
        assert torch.equal(p.W, q.W) and torch.equal(p.v, q.v) and not q.m.any()
        assert how.get("memory_kind") == "cde" or q.M.abs().max() > 0.05  # it is there, but says nothing yet


@pytest.mark.parametrize("how", ALL)
def test_without_cutting_nothing_is_forgotten_or_learned(how):
    p = process(awake=True, **how)
    x = rollout(p, begin(p), ZERO, [ZERO + 0.5], Noise(3))[0][0]
    y = p.step(x, ZERO + 0.5, ZERO, Noise(4))
    assert y is x
    d = torch.tensor([[0.0], [0.1]], dtype=D)
    z = p.step(x, ZERO + 0.5, d, Noise(4))
    assert all(torch.equal(getattr(z, k)[0], getattr(x, k)[0]) for k in ("W", "v", "M", "m")) and not torch.equal(z.W[1], x.W[1])


@pytest.mark.parametrize("how", ALL)
def test_the_rate_is_changed_within_bounds_and_wear_never_falls(how):
    p = process(awake=True, **how)
    torch.nn.init.normal_(p.memory.gain.weight, 0, 50.0)
    x = begin(p)
    for k, (y, _) in enumerate(rollout(p, x, ZERO, [ZERO + 0.3 * j for j in range(1, 12)], Noise(5))):
        assert (y.W >= x.W).all() and y.m.abs().max() <= float(torch.sigmoid(p.memory.raw_alpha)) + 1e-9 and torch.isfinite(y.M).all()
        x = y
    assert how.get("memory_kind") == "cde" or x.m.abs().max() > 0.49  # the bound is reached, so the test can tell


def test_two_tools_with_equal_wear_and_equal_present_rate_have_different_futures():
    """The claim behind the extension. A memory that cannot remember gives both tools one future."""
    n, noise = 6000, Noise(8)
    for kind, differs in (("sde", True), ("forgetful", False)):
        p = process(awake=True, memory=32, memory_kind=kind, memory_noise=False)
        M = torch.zeros(2, n, 32, dtype=D)
        M[1] = torch.sign(torch.linspace(-1, 1, 32, dtype=D)) * 0.9
        m = p.memory.modulation(M)
        same = torch.full((2, n), 60.0, dtype=D)
        x = State(same, torch.zeros_like(same), -m, None, M, m)  # v makes up for m: log rate mu in both
        assert torch.allclose(p.rate(x.u, x.drive), torch.full_like(same, 40.0))
        if kind == "forgetful":
            x = dataclasses.replace(x, v=torch.zeros_like(m), m=torch.zeros_like(m))
        # common numbers for both rows, so that a difference is not chance
        one = [rollout(p, x.map(lambda t: t[r:r + 1]), ZERO[:1], [ZERO[:1] + 1.5], noise)[0][0].W.mean() for r in (0, 1)]
        assert (abs(float(one[0] - one[1])) > 1.0) == differs, (kind, one)


def test_smaller_steps_lead_to_the_same_law():
    """The networks are frozen at the left end of a step (C1). Mean and spread of wear, rate and memory settle as steps get smaller."""
    p = process(awake=True, memory=32)
    x = begin(p, 20000, 1)
    out = {h: rollout(p, x, ZERO[:1], [ZERO[:1] + 1.0], Noise(6, k=int(1000 * h)), longest=h)[0][0] for h in (0.1, 0.05, 0.0125)}
    fine, tell = out[0.0125], lambda y: torch.stack([y.W.mean(), y.W.std(), y.m.mean() * 20, y.m.std() * 20])
    gap = {h: (tell(out[h]) - tell(fine)).abs().max() for h in (0.1, 0.05)}
    assert gap[0.05] < 0.6 and gap[0.1] < 1.2, gap
    assert (out[0.05].M.mean((0, 1)) - fine.M.mean((0, 1))).abs().max() < 0.03 and (out[0.05].M.std(1) - fine.M.std(1)).abs().max() < 0.03


def life(rows=2, G=7, seed=0, sources=3, holes=True):
    rng = np.random.default_rng(seed)
    s = torch.as_tensor(np.concatenate([np.zeros((rows, 1)), np.cumsum(rng.uniform(0.08, 0.2, (rows, G - 1)), 1)], 1))
    z = torch.as_tensor(rng.normal([40, 0, 0, 0], [15, 4, 6, 9], (rows, G, 2, 4)))
    ok = torch.as_tensor(rng.random((rows, G, 2)) < (0.7 if holes else 1.1))[..., None].expand(-1, -1, -1, 4).clone()
    src = torch.as_tensor(np.tile([[0, 1]], (rows, G, 1)))
    begin_ = torch.arange(G)[None, :, None].expand(rows, G, 2).clone()
    f = torch.zeros(rows, G, dtype=D)
    return Timeline(s, torch.zeros(rows, G, 0, dtype=D), src, z, ok, begin_, torch.ones(rows, G, 2, dtype=torch.bool), None, None, f, f.bool(),
                    tuple(str(k) for k in range(G)) if rows == 1 else ())


def sensors(size=32, seed=3):
    torch.manual_seed(seed)
    o = ObservationModel(("a", "b", "c"), (0, 1, 2), rank=0, memory=size).requires_grad_(False)
    torch.nn.init.normal_(o.recall, 0, 0.2)
    return o


def test_a_reading_counts_once_and_only_for_itself():
    """The evidence of the filter with many particles agrees with plain importance sampling of whole paths, where every reading enters
    exactly one factor. A reading that would also drive the memory, or be read out twice, could not agree."""
    p, o, tl = process(awake=True, memory=8, memory_noise=False), sensors(8), life(1, 4)
    big = Filter(p, o, settings=Settings(3000, 9, tries=1), baseline=no_baseline)
    z = torch.cat([big.run(tl, Noise(11, k=k)).log_z for k in range(4)])
    # paths of the process without any reading, weighted by the product of the densities
    plain = Filter(p, o, settings=Settings(3000, 9, threshold=0.0), baseline=no_baseline)
    y = torch.cat([plain.run(tl, Noise(12, k=k)).log_z for k in range(4)])
    assert abs(float(z.mean() - y.mean())) < 4 * float(torch.cat([z - z.mean(), y - y.mean()]).std()) + 0.02
    twice = dataclasses.replace(tl, z=torch.cat([tl.z, tl.z], 2), valid=torch.cat([tl.valid, tl.valid], 2), src=torch.cat([tl.src, tl.src], 2), begin=torch.cat([tl.begin, tl.begin], 2),
                                early=torch.cat([tl.early, tl.early], 2))
    assert abs(float(big.run(twice, Noise(11, k=0)).log_z - z.mean())) > 0.5  # the check can tell


@pytest.mark.parametrize("how", ALL)
def test_going_back_equals_a_run_from_the_beginning(how):
    p, o = process(awake=True, **how), sensors(how["memory"])
    tl = life(1, 7)
    f = Filter(p, o, settings=Settings(32, 5, tries=4), baseline=no_baseline)
    s = Session(f, Noise(2))
    s.advance(tl)
    z = tl.z.clone()
    z[0, 4] += 5
    late = dataclasses.replace(tl, z=z, valid=torch.where(torch.arange(7)[None, :, None, None] == 4, torch.ones_like(tl.valid), tl.valid), keys=(*tl.keys[:4], "late", *tl.keys[5:]))
    again, fresh = s.advance(late), f.run(late, Noise(2))
    assert again.recomputed == 3 and torch.equal(again.last.x.M, fresh.last.x.M) and torch.equal(again.last.x.W, fresh.last.x.W) and torch.equal(again.log_z, fresh.log_z)


def test_a_present_reading_never_drives_the_interval_it_is_evidence_for():
    """The rival is driven by readings. What arrives at a position moves the memory only from there on, and a forecast made before a late
    reading arrives does not know it."""
    p, tl = process(awake=True, memory=32, memory_kind="cde", sources=3), life(1, 6, holes=False)
    torch.nn.init.normal_(p.memory.field.weight, 0, 0.3)
    f = Filter(p, None, settings=Settings(16, 3, trace=True), baseline=no_baseline)
    a = f.run(tl, Noise(2)).last
    z = tl.z.clone()
    z[0, 3] += 10
    b = f.run(dataclasses.replace(tl, z=z), Noise(2)).last
    W, M = (torch.stack([getattr(x, "moves")[g][k] for g in range(6)]) for x, k in ((a, 1), (a, 3)))
    W2, M2 = (torch.stack([getattr(x, "moves")[g][k] for g in range(6)]) for x, k in ((b, 1), (b, 3)))
    assert torch.equal(W[:4], W2[:4]) and not torch.equal(W[4:], W2[4:])  # position 3 itself was reached before the reading
    assert torch.equal(M[:3], M2[:3]) and not torch.equal(M[3], M2[3])
    early = torch.ones(1, 6, 2, dtype=torch.bool)
    early[0, 3] = False
    r, q = (f.run(dataclasses.replace(tl, z=v, early=early), Noise(2)) for v in (tl.z, z))
    assert torch.equal(r.early[3][0].M, q.early[3][0].M) and not torch.equal(r.early[4][0].M, q.early[4][0].M)
    assert (M[:, :, :1] == M).all()  # all particles of a tool share it


def test_an_awake_memory_gives_the_same_numbers_on_the_gpu():
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    p = process(awake=True, memory=32)
    x = begin(p)
    a = crossings(p, x, ZERO, 1.0, HostNoise(4), (60.0,))[0]
    b = crossings(p.cuda(), x.map(torch.Tensor.cuda), ZERO.cuda(), 1.0, HostNoise(4, "cuda"), (60.0,))[0].cpu()
    assert torch.equal(torch.isinf(a), torch.isinf(b)) and torch.allclose(a[~torch.isinf(a)], b[~torch.isinf(b)], atol=1e-6)


def test_gradients_reach_every_part_through_filter_and_forecast():
    p, o, tl = process(memory=32).requires_grad_(True), sensors().requires_grad_(True), life()
    with torch.no_grad():
        torch.nn.init.normal_(p.memory.gain.weight, 0, 0.5)
    out = Filter(p, o, settings=Settings(24, 5, max_step=0.1), baseline=no_baseline).run(tl, Noise(1))
    out.log_z.sum().backward()
    for n, q in p.memory.named_parameters():
        assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0, n
    assert o.recall.grad.abs().sum() > 0


@pytest.mark.parametrize("how", [dict(), dict(memory_kind="cde"), dict(memory_kind="forgetful")])
def test_all_stages_run_with_a_memory_on_top_of_the_unchanged_process(world, how):
    plain = fitted(world, process=dict(kind="neural"))
    m = fitted(world, process=dict(kind="neural", memory=16, memory_steps=10, **how))
    assert m.report["dynamics"]["digest"] == plain.report["dynamics"]["digest"] and m.parts.config_digest != plain.parts.config_digest
    assert m.parts.process.memory.size == 16 and m.parts.observation.recall.shape[1] == 16
    P = forecasts(world, m, n=2)
    assert not any(q.failed for q in P), [q.failed for q in P]
    assert all(abs(q.point["memory"]) <= 1 for q in P)


def test_a_model_without_a_memory_keeps_its_name_and_refuses_one_elsewhere(world):
    from p14_common.contracts import ContractError
    c = tr.configure(SMALL)
    assert not any(k.startswith("memory") for k in tr.identity(c)["process"])
    with pytest.raises(ContractError, match="physical"):
        fitted(world, mechanism=dict(kind="clock_only"), process=dict(kind="neural", memory=8))
    with pytest.raises(ValueError):
        memory.make(ProcessSpec(memory=8, memory_kind="other"))


def test_a_tool_that_does_not_move_leaves_the_gradient_finite():
    """Tools of different length are padded: some rows of a step have length zero. The root of zero has no derivative, and zero times infinity was NaN."""
    p = process(memory=16).requires_grad_(True)
    x = begin(p, 8)
    M = p.memory.move(x, torch.tensor([[0.0], [0.05]], dtype=D), Noise(3))
    M.sum().backward()
    assert torch.equal(M[0].detach(), x.M[0]) and not torch.equal(M[1].detach(), x.M[1])
    assert all(torch.isfinite(q.grad).all() for q in p.memory.parameters() if q.grad is not None) and p.memory.across.grad.abs().sum() > 0


def test_a_gradient_that_is_not_finite_stops_the_fit_before_the_step():
    from wp12_research.process import NumericsError, clipped
    w = torch.nn.Parameter(torch.ones(2))
    w.grad = torch.tensor([1.0, float("nan")])
    with pytest.raises(NumericsError, match="update 3: the gradient is not finite"):
        clipped([w], 1.0, "update 3")
    w.grad = torch.tensor([3.0, 4.0])
    assert clipped([w], 1.0, "update 4") == pytest.approx(5.0) and w.grad.norm() == pytest.approx(1.0)
