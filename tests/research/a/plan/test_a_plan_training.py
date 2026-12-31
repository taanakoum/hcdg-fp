"""Parts II.6, II.7 and III.2 of the V4 plan: losses, stages, rivals, and what the campaign really runs. Numbers and formulas come from the wording of the
plan (line numbers of Project14_A_V4_Neural_Generative_Degradation_Dynamics.md), and are written out here a second time."""

import collections
import math

import pytest
import torch
from plan_kit import SCALES, D, campaign, proves, widths
from torch import nn
from p14_common.contracts import Asset
from p14_common.splits import FitScope
from wp12_research.process import Noise
from wp12_research.v4 import alternatives, jobs, objectives, refine, studies, training


@pytest.fixture(scope="module")
def main():
    return campaign().arm("a43")


@pytest.fixture(scope="module")
def rows():
    """The job lists of the real configuration for two splits: {wave: rows}."""
    a = [Asset("nonastreda", f"nonastreda/T{i}") for i in range(1, 11)]
    scopes = [FitScope("development", tuple(v for v in a if v not in (a[k], a[k + 1])), (a[k],), (a[k + 1],), k) for k in range(2)]
    return jobs.manifest(campaign(), "f" * 64, "0" * 40, scopes)


def disguised(events, proxies, seed=5):
    """The same wear levels; every predicted change, its spread and the description of every recording replaced by something else."""
    import numpy as np
    from dataclasses import replace
    rng, out = np.random.default_rng(seed), []
    for p in proxies:
        z, sd = p.z.copy(), p.sd.copy()
        z[:, 1:] += rng.normal(0, 40, z[:, 1:].shape)
        sd[:, 1:] *= rng.uniform(0.2, 5, sd[:, 1:].shape)
        out.append(replace(p, z=z, sd=sd, vector=p.vector + rng.normal(0, 3, p.vector.shape).astype(p.vector.dtype)))
    return out


def requalified(events, seed=6):
    """The same deliveries, but blur, saturation, clipping and missing samples of every recording are something else. They too are measured on its content."""
    import numpy as np
    from dataclasses import replace
    from wp12_research.observations import META
    rng, at = np.random.default_rng(seed), [META.index(m) for m in ("clipping", "missing", "blur", "saturation")]
    out = []
    for e in events:
        meta = e.meta.copy()
        meta[:, at] = rng.normal(0, 3, (len(meta), 4))
        meta[:, [META.index(f"{META[i]}_known") for i in at]] = rng.integers(0, 2, (len(meta), 4))
        out.append(replace(e, meta=meta))
    return out


@proves("V-181", "V-201", "II7-07")
def test_the_control_without_rate_evidence_gets_none_by_any_route(small):
    """Line 738: both share the damage and only P1 has the residual progression channel and a learned history representation of it. Lines 811 and 200: with and without
    rate evidence. So whatever a recording says beyond the present wear may be anything: no term, no forecast and no pretext of the control moves."""
    from dataclasses import replace
    import numpy as np
    assert jobs.MATCHED == "no_rate_evidence" and jobs.EARLY and campaign().arm("no_rate_evidence")["emission"]["rate_evidence"] is False
    picked = [0, 1]

    def terms(arm, tools):
        t = small.trainer(arm)
        with torch.no_grad():  # weights that listen: at the start many of them are close to zero
            for n, p in t.model.named_parameters():
                p.add_(0.05 * torch.randn(p.shape, dtype=p.dtype, generator=torch.Generator().manual_seed(len(n))))
        t.tools = tools
        t.model.eval()
        with torch.no_grad():
            parts, _ = t.terms(training.PLANS["joint"], tools, picked, np.random.default_rng(3), Noise(1, stage="x"), 1.0, 8)
        return {k: float(v) for k, v in parts.items()}
    said, quality = replace(small.tools, proxies=disguised(small.tools.events, small.tools.proxies)), replace(small.tools, events=requalified(small.tools.events))
    a, first = terms("no_rate_evidence", small.tools), terms("a43", small.tools)
    assert {"gen", "energy"} <= set(a)
    for other in (said, quality):
        assert a == terms("no_rate_evidence", other)
        b = terms("a43", other)
        assert abs(first["gen"] - b["gen"]) > 1e-4 and abs(first["energy"] - b["energy"]) > 1e-6  # the main arm does listen to each of the two, so the test can see a leak


@proves("V-181", "V-182", "V-201")
def test_neither_does_the_control_of_v31(small):
    """The same for `level_only` against `full` of V3.1, with the settings that the campaign gives them."""
    from wp12_research import run, train
    from wp12_research.evaluate import contexts
    from wp12_research.observations import build_timeline
    from wp12_research.smc import Filter, Settings
    base, (names, _) = jobs.v31_of(campaign())
    data, up = small.up.data, small.up
    prox = small.tools.proxies

    def evidence(name, prox, events=data.events):
        torch.manual_seed(1)
        s = run.settings(base, names[name])["law"]
        law, graph = train.make_law(data, small.tools.proxies, s, 1)
        with torch.no_grad():
            for m in (law, graph):
                for n, p in m.named_parameters():
                    p.add_(0.05 * torch.randn(p.shape, dtype=p.dtype, generator=torch.Generator().manual_seed(len(n))))
            lo, hi = contexts(graph.eval(), events, prox, data.scaler, law.scale.numpy())
            out = Filter(up.process, law, settings=Settings(16, 5), baseline=data.baseline).run(build_timeline(events, prox, lo), Noise(1))
        return lo, hi, out.log_z
    for other in ((disguised(data.events, prox),), (prox, requalified(data.events))):
        assert all(torch.equal(x, y) for x, y in zip(evidence("level_only", prox), evidence("level_only", *other)))
        assert not any(torch.allclose(x, y, atol=1e-6) for x, y in zip(evidence("full", prox), evidence("full", *other)))


# II.6

@proves("II6-05", "II6-14")
def test_the_objective_has_the_coefficients_of_the_plan(main):
    w = main["losses"]["weights"]
    assert {k: v for k, v in w.items() if k != "resolution"} == dict(gen=1, energy=1, event=1, resid=0.5, rank=0.1, align=0.1, ssl=0.2, cross_tool=0.1)  # 182
    assert w["resolution"] == 0 and campaign().arm("long_step")["losses"]["weights"]["resolution"] == 0.1  # 189: a further joint arm with 0.1
    v = {k: torch.tensor(float(i + 1)) for i, k in enumerate(w)}
    assert abs(float(objectives.total(v, w)) - sum(w[k] * (i + 1) for i, k in enumerate(w))) < 1e-5


@proves("II6-15", "II6-16", "II6-17", "II6-08")
def test_stages_rates_and_budgets_are_those_of_the_plan(main):
    s = main["losses"]
    assert {k: v["epochs"] for k, v in s["stages"].items()} == dict(synthetic=20, observation=40, proposal=30, joint=60, final=20)  # 191
    assert s["lr_adapter"] == 3e-5 and s["lr_native"] == 1e-5 and all(v["lr"] == 1e-4 for v in s["stages"].values())
    assert (s["warmup"], s["clip"], s["patience"]) == (5, 1.0, 10) and s["particles"] == dict(first=32, last=128)
    assert s["paths"] == 64 and campaign().full["draws"] == 2048  # 186
    warm, total = 40, 480
    up = [training.rate_at(k, warm, total) for k in range(total + 1)]
    assert abs(up[0] - 1 / warm) < 1e-12 and up[warm - 1] == up[warm] == 1.0 and abs(up[warm + 220] - 0.5) < 1e-9 and up[total] < 1e-9  # up in a line, down as a cosine
    assert campaign().full["seeds"] == [17, 43, 101]  # 226


@proves("II6-05")
def test_every_term_is_divided_by_its_mean_absolute_size_on_training_tools_before_the_stage(small):
    """Line 629: a fixed positive mean absolute reference magnitude from training only, floored at 0.0001; numerators, denominators, support and effective
    coefficients are kept. Line 182: the coefficients multiply the terms after that."""
    t = small.trainer()
    t.s = dict(t.s, reference_batches=3)
    assert campaign().losses["reference_batches"] > 1 and campaign().losses["normalise"]
    seen, terms = [], t.terms

    def watch(plan, T, picked, *a, **k):
        assert set(picked) <= {0, 1, 2}  # never a tool that is left out
        got = terms(plan, T, picked, *a, **k)
        seen.append({n: abs(float(v)) for n, v in got[0].items()})
        return got
    t.terms = watch
    size = t.magnitudes("observation", training.PLANS["observation"], 1, [0, 1, 2])
    assert len(seen) == 3
    for n, v in size.items():
        x = [s[n] for s in seen if n in s]
        assert abs(v - max(sum(x) / len(x), 1e-4)) < 1e-9 * max(v, 1), n
    t.terms = lambda *a, **k: ({"gen": torch.tensor(0.0)}, {})
    assert t.magnitudes("observation", training.PLANS["observation"], 1, [0, 1, 2]) == {"gen": 1e-4}
    t.terms = terms
    t.stage = "observation"
    got = t.run("observation", [0, 1, 2], [3, 4])
    w = campaign().losses["weights"]
    assert {n: w[n] / v for n, v in got["reference"].items() if w[n]} == got["coefficients"] and all(got["support"][n] for n in got["reference"])


@proves("II6-15")
def test_no_stage_ends_before_its_warm_up_and_the_report_says_where_that_did_not_help(small, monkeypatch):
    """Line 192: caps of 20, 40, 30 and 60 epochs, five warm-up epochs or a tenth of a shorter stage, patience ten, best validation trajectory score."""
    t, looks = small.trainer(), []
    monkeypatch.setattr(t, "validate", lambda *a, **k: looks.append(1) or dict(energy=float(len(looks))))  # the longer, the worse
    t.s = dict(t.s, updates=1, stages=dict(t.s["stages"], observation=dict(epochs=40, lr=1e-4)))
    monkeypatch.setattr(t, "update", lambda *a, **k: dict(gen=1.0))
    got = t.run("observation", [0, 1, 2], [3, 4])
    assert (got["epochs"], got["least"], got["most"], got["better_at_start"]) == (4, 4, 40, True) and len(got["watch"]) == 4 + 10 + 1


@proves("II6-15", "II6-13")
def test_the_third_stage_teaches_the_proposal_and_warms_the_latent_process_up(small):
    """Line 192: 30 proposal and latent warm-up. Line 173 keeps both proposals on one target, so the arm without a learned one is warmed up too."""
    for arm in ("a43", "baseline_posterior"):
        t = small.trainer(arm)
        before = {n: p.detach().clone() for n, p in t.model.named_parameters()}
        got = t.run("proposal", [0, 1, 2], epochs=1)
        moved = {n.split(".")[0] for n, p in t.model.named_parameters() if not torch.equal(p, before[n])}
        assert {"dynamics", "emission"} <= moved and ("proposal" in moved) == (arm == "a43") and not {"history", "branches"} & moved, (arm, moved)
        assert all("gen" in h and ("proposal" in h) == (arm == "a43") for h in got["history"])


@proves("II6-15", "II6-17", "II3-09")
def test_a_batch_has_four_tools_with_eight_landmarks_and_the_solver_is_nowhere_coarser_than_its_start(small, monkeypatch):
    s = campaign().losses
    assert (s["tools"], s["landmarks"]) == (4, 8)  # 621
    assert campaign().arm("a43")["model"]["max_step"] == 0.05  # 115
    t, asked, steps = small.trainer(), [], []
    t.s = dict(t.s, particles=dict(first=32, last=128))
    whole, roll = t.filter, training.rollout
    monkeypatch.setattr(t, "filter", lambda guided, particles, **k: asked.append((particles, k.get("resample", True))) or whole(guided, 8, **k))
    monkeypatch.setattr(training, "rollout", lambda *a, longest=None, **k: steps.append(longest) or roll(*a, longest=longest, **k))
    for epoch in (0, 20, 40):  # 192: increasing training particles from 32 to 128, for the bound as for the filter
        asked.clear()
        rng, picked = t.drawn("joint", [0, 1, 2, 3, 4], epoch)
        t.scheduled("joint", training.PLANS["joint"], small.tools, picked, rng, Noise(1, stage="x"), epoch, 60)
        assert {p for p, _ in asked} == {{0: 32, 20: 64, 40: 128}[epoch]} and {again for _, again in asked} == {True, False}
    assert steps and set(steps) == {None}  # the declared step of the model


@proves("II6-17")
def test_the_pilot_measures_the_memory_of_the_joint_stage_at_its_last_number_of_particles(small, monkeypatch):
    """Line 192: increasing training particles from 32 to 128. Profile memory before scaling."""
    from wp12_research.v4 import pilot
    t, asked = small.trainer(), []
    t.s = dict(t.s, particles=dict(first=32, last=128))
    t.__class__ = pilot.paced(type(t), 8)
    whole = t.filter
    monkeypatch.setattr(t, "filter", lambda guided, particles, **k: asked.append(particles) or whole(guided, 8, **k))
    for t.grown, want in ((False, 32), (True, 128)):
        asked.clear()
        rng, picked = t.drawn("joint", [0, 1, 2, 3, 4], 0)
        t.scheduled("joint", training.PLANS["joint"], small.tools, picked, rng, Noise(1, stage="x"), 0, 10 ** 6)  # the first update, however long the pilot may run
        assert set(asked) == {want}
    assert pilot.PHASES[-2:] == (pilot.GROWN, "forecast") and pilot.GROWN.split("-")[0] == "joint"


@proves("II6-15")
def test_the_self_supervised_stage_of_sixty_epochs_belongs_to_the_readers():
    from wp12_research.v4.config import upstream
    up = upstream(campaign())
    assert up["settings"]["reader"]["pretrain_epochs"] == 60  # 191: 60 SSL


@proves("II6-09")
def test_the_temperature_falls_from_two_to_a_quarter_in_twenty_epochs():
    t = [objectives.temperature(e) for e in range(30)]
    assert t[0] == 2.0 and abs(t[20] - 0.25) < 1e-12 and t[29] == t[20] and all(a > b for a, b in zip(t[:20], t[1:21]))  # 187


@proves("II6-08")
def test_the_energy_score_is_that_of_the_plan_and_is_never_clipped():
    g = torch.Generator().manual_seed(1)
    paths, y = 10 * torch.randn(3, 64, 3, dtype=D, generator=g), 5 * torch.randn(3, 3, dtype=D, generator=g)
    ok, scale = torch.tensor([[True, True, True], [True, False, True], [False, False, False]]), torch.tensor([10.0, 15.0, 25.0], dtype=D)
    each = []
    for r in range(2):
        x, t = (paths[r][:, ok[r]] / scale[ok[r]], y[r, ok[r]] / scale[ok[r]])
        J, M = int(ok[r].sum()), 64
        far = torch.cdist(x, x).sum() / (M * (M - 1)) / 2
        each.append((torch.linalg.vector_norm(x - t, dim=-1).mean() - far) / math.sqrt(J))  # 186: divided by scale and sqrt J, no trajectory if J = 0
    got = objectives.energy(paths, y, ok, scale, torch.tensor([0, 1, 2]))
    assert abs(float(got) - float(sum(each) / 2)) < 1e-6
    same = torch.randn(400, 2, 1, dtype=D, generator=g).expand(400, 2, 3).clone()
    values = [float(objectives.energy(same[i:i + 1], same[i:i + 1, 0], torch.ones(1, 3, dtype=torch.bool), scale, torch.tensor([0]))) for i in range(50)]
    assert min(values) <= 0  # left as it is


@proves("II6-08")
def test_the_error_of_an_observed_anchor_is_not_drawn_again():
    start, future = torch.full((1, 50_000), 50.0, dtype=D), torch.full((1, 50_000, 3), 60.0, dtype=D)
    free = objectives.graded(start, future, 8.0, 1e6, Noise(1))
    known = objectives.graded(start, future, 8.0, 1e6, Noise(1), torch.tensor([47.0], dtype=D))
    assert abs(float(known.mean()) - 13.0) < 0.2 and abs(float(known[0, :, 0].std()) - 8.0) < 0.2  # the fixed observed anchor is subtracted
    assert abs(float(free[0, :, 0].std()) - 8.0 * math.sqrt(2)) < 0.2 and abs(float(torch.corrcoef(free[0].T)[0, 1]) - 0.5) < 0.02
    assert abs(float(torch.corrcoef(known[0].T)[0, 1])) < 0.02


@proves("II6-09", "II6-10")
def test_the_event_term_is_a_sigmoid_on_shared_paths_and_keeps_the_crossed_mass():
    g = torch.Generator().manual_seed(1)
    start = 80 + 40 * torch.rand(2, 64, dtype=D, generator=g)
    low, tau = start + 10 * torch.rand(2, 64, dtype=D, generator=g), 0.7
    high = low + 10 * torch.rand(2, 64, dtype=D, generator=g)
    S = lambda W: torch.sigmoid((110 - W) / tau).mean(-1)  # 187
    got = objectives.event(low, high, start, 110.0, torch.tensor([1.0, 0.0], dtype=D), torch.tensor([0, 1]), tau)
    want = -(torch.log(S(low) - S(high))[0] - torch.log(S(start))[0] + torch.log(S(low))[1] - torch.log(S(start))[1]) / 2
    assert abs(float(got - want)) < 1e-9
    far = objectives.event(low[:1] + 400, high[:1] + 401, start[:1], 110.0, torch.tensor([1.0], dtype=D), torch.tensor([0]), 0.25)
    assert math.isfinite(float(far))  # stable log differences


@proves("II6-10")
def test_the_exact_gamma_integral_is_there_for_a41():
    from scipy import stats
    W, r, kappa, d = 100.0, 60.0, 3.0, 0.1
    one = lambda v: torch.tensor([v], dtype=D)
    got = objectives.exact_gamma_survival(one(W), one(r), one(kappa), one(d), 110.0)
    assert abs(float(got) - stats.gamma(a=r * d / kappa, scale=kappa).cdf(10.0)) < 1e-10


@proves("II6-03")
def test_the_term_of_a_discrete_draw_is_unbiased_and_has_no_value():
    """Against enumeration on a tiny case: E over k of cost(k) under a softmax."""
    raw, cost = torch.tensor([0.3, -0.5, 0.2, 0.9], dtype=D, requires_grad=True), torch.tensor([1.0, 4.0, -2.0, 0.5], dtype=D)
    exact = torch.autograd.grad((torch.softmax(raw, 0) * cost).sum(), raw)[0]
    p = torch.softmax(raw, 0)
    got = 0
    for k in range(4):
        term = objectives.score_function(cost[k], torch.log_softmax(raw, 0)[k], torch.tensor(0.7, dtype=D))
        assert float(term) == 0  # excluded from reported scores
        got = got + p[k].detach() * torch.autograd.grad(term, raw)[0]
    assert torch.allclose(got, exact, atol=1e-12)


@proves("II6-13")
def test_the_coarse_step_is_judged_by_energy_distance_and_squared_crossing_probability():
    g = torch.Generator().manual_seed(3)
    x, y = torch.randn(1, 40, 5, dtype=D, generator=g), 1 + torch.randn(1, 30, 5, dtype=D, generator=g)
    want = 2 * torch.cdist(x[0], y[0]).mean() - torch.cdist(x[0], x[0]).sum() / (40 * 39) - torch.cdist(y[0], y[0]).sum() / (30 * 29)  # 189
    assert abs(float(objectives.energy_distance(x, y)) - float(want)) < 1e-6
    blocks = [m for m in objectives.LongStep().modules() if type(m).__name__ == "Residual"]
    assert len(blocks) == 4 and all(isinstance(m.a, nn.Linear) and m.a.out_features == 128 for m in blocks)  # the operator of 791: four 128-wide residual blocks


# II.7

@proves("II6-13")
def test_the_long_step_is_judged_by_energy_distance_plus_squared_difference_of_crossing_probabilities():
    g = torch.Generator().manual_seed(3)
    draw = lambda at: (at + 3 * torch.randn(2, 40, dtype=D, generator=g), torch.randn(2, 40, 64, dtype=D, generator=g), torch.randn(2, 40, 32, dtype=D, generator=g))
    coarse, fine, limits = draw(101.0), draw(107.0), (90.0, 110.0)
    p = lambda W: torch.stack([torch.sigmoid(c - W).mean(-1) for c in limits], -1)
    whole, one = objectives.discrepancy(coarse, fine, limits, SCALES), objectives.discrepancy(coarse, fine, limits[:1], SCALES)
    alone = ((p(coarse[0]) - p(fine[0])) ** 2)[:, 1].mean()
    assert float(whole - one) == pytest.approx(float(alone), rel=1e-9)  # 189: the plain sum, without a factor


@proves("II6-11", "II2-10")
def test_an_episode_adapts_the_calibration_and_the_support_adapter_on_its_support_tools_alone(small):
    """Line 188: the loss of a held-out tool after adapting only the observation calibration and the declared support adapter on support assets."""
    import numpy as np
    t = small.trainer("support_adapter")
    before = {n: p.detach().clone() for n, p in t.model.named_parameters()}
    told, own = [], t.terms
    t.terms = lambda plan, T, picked, *a, **k: (told.append((tuple(picked), k.get("lent"), {n for n, p in t.model.named_parameters() if not torch.equal(p, before[n])})), own(plan, T, picked, *a, **k))[1]
    got = t.episode(t.tools, [0, 1, 2], np.random.default_rng(1), t.noise("test"))
    *inner, (asked, lent, changed) = told
    assert got is not None and len(asked) == 1 and not set(asked) & set(lent) and {v for p, _, _ in inner for v in p} == set(lent)
    assert all(not v for _, v, _ in inner)  # nobody is lent while the calibration is fitted
    assert changed and changed <= set(training.CALIBRATION)  # nothing else has moved when the query is asked
    assert all(torch.equal(p, before[n]) for n, p in t.model.named_parameters())


@proves("II7-01", "II7-02", "II7-03", "II1-12")
def test_the_two_trajectory_rivals_are_those_of_the_plan():
    assert (alternatives.STEPS, alternatives.LENGTH) == (32, 0.05)  # 196
    for kind in (alternatives.FlowMatching, alternatives.Diffusion):
        net = kind().net
        convs = [m for m in net.modules() if isinstance(m, nn.Conv1d) and m.kernel_size == (3,)]
        assert len(net.blocks) == len(convs) == 6 and [c.dilation[0] for c in convs] == [1, 2, 4, 8, 4, 2] and all(c.in_channels == 128 for c in convs)
        x, c = torch.randn(4, 32), torch.randn(4, kind.CONDITION)
        out = net(x, torch.rand(4), c)
        assert out.shape == x.shape and not torch.allclose(out, net(x, torch.rand(4), c)) and not torch.allclose(out, net(x, torch.zeros(4), torch.randn(4, kind.CONDITION)))
    f = alternatives.FlowMatching()
    seen = []
    f.net.forward = lambda x, t, c: (seen.append((x, t)), torch.zeros_like(x))[1]
    x, noise = torch.randn(5, 32), Noise(4)
    e, s = noise.normal(x.shape).float(), noise.uniform((5,)).float()
    assert abs(float(f.loss(x, torch.zeros(5, f.CONDITION), Noise(4))) - float(((x - e) ** 2).mean())) < 1e-5  # target x - eps
    assert torch.allclose(seen[0][0], (1 - s[:, None]) * e + s[:, None] * x, atol=1e-6)
    seen.clear()
    f.sample(torch.zeros(2, f.CONDITION), Noise(1))
    assert len(seen) == 2 * 32  # Heun reads the field twice per step
    d = alternatives.Diffusion()
    assert d.TIMES == 100 and len(d.keep) == 101
    calls = []
    d.net.forward = lambda x, t, c: (calls.append(1), torch.zeros_like(x))[1]
    for n in (25, 100):
        calls.clear()
        d.sample(torch.zeros(2, d.CONDITION), Noise(1), n)
        assert len(calls) == n
    r = campaign().arm("diffusion")["losses"]["rival"]["reverse"]
    assert sorted(r.values()) == [25, 100]


# what the plan asks to be compared, in its order, and the arms or studies that answer it. (line, what the plan says, arms)
COMPARISONS = ((57, "V3.1, V3.2, A4.1, A4.2, A4.3 and its continuous-only restriction", ("a41", "a42", "a43", "a43_continuous")),
               (95, "support-conditioned hypernetwork", ("support_adapter",)),
               (101, "deterministic memory with bounded rank-four stochastic memory", ("steady_memory",)),
               (101, "neural CDE inference alternative, compare with a GRU-D encoder", ("cde_guide", "grud_guide")),
               (105, "compare twice the bounds", ("wide_bounds",)),
               (111, "four independently parameterized rate experts against one shared head", ("rate_experts",)),
               (139, "compare separately trained meshes", ("coarse_mesh", "fine_mesh")),
               (153, "in a second arm tilt their conditional laws", ("tilted_increments",)),
               (155, "inherited Student-t, five-component mixture and autoregressive spline emissions", ("student_observation", "flow_observation")),
               (173, "sequential variational inference, corrected particle inference and a fixed-prior proposal", ("a43", "particle_training", "baseline_posterior")),
               (189, "a joint resolution-regularized arm", ("long_step",)),
               (191, "a joint path with gradients from future scores into graph, adapter", ("end_to_end",)),
               (196, "report dependence on the imputer", ("flow_matching_a41", "flow_matching_none")),
               (200, "no memory, constant diffusion, one regime, no individual effect, no graph", ("no_memory", "constant_diffusion", "one_regime", "no_individual", "no_graph")),
               (200, "no rate evidence, shuffled rate", ("no_rate_evidence", "shuffled_rate")),
               (200, "Gaussian versus mixture versus flow observation", ("gaussian_observation", "flow_observation")),
               (200, "direct survival, flow matching, diffusion", ("direct_survival", "flow_matching", "diffusion")),
               (210, "separately retrain a removal control", ("no_branches", "no_ssl", "no_lasting_error")),
               (200, "zero versus local versus shared calibration", ("zero_calibration", "shared_calibration")))


@proves("II7-07", "II-02", "II-03", "II2-19", "II2-22", "II3-06", "II4-07", "II5-04", "II5-07", "II5-13", "II6-14", "II6-18", "II7-04")
@pytest.mark.parametrize("line, words, arms", COMPARISONS, ids=[f"{c[0]}-{c[2][0]}" for c in COMPARISONS])
def test_every_comparison_that_the_plan_names_is_run_before_the_optional_wave(rows, line, words, arms):
    asked = [r for w in jobs.PLANNED for r in rows[w]]
    for arm in arms:
        kinds = collections.Counter(r.stage for r in asked if r.candidate == arm)
        assert kinds["forecast"] >= 2 and kinds["audit"], (line, words, arm)  # its own forecasts and the matched ones, and its gradient audit


@proves("II5-13", "II3-10", "II7-03", "II6-14")
def test_the_grids_of_the_plan_are_run(rows):
    asked = [r for w in jobs.PLANNED for r in rows[w]]
    assert tuple(studies.PARTICLES) == (256, 512, 1024, 2048) and tuple(refine.STEPS) == (0.1, 0.05, 0.025, 0.0125)  # 173, 115
    have = {(r.stage, r.candidate) for r in asked}
    assert {("converge", "a43"), ("converge", "particle_training"), ("converge", "baseline_posterior"), ("refine", "a43"), ("coarse", "a43")} <= have
    assert {("refine", "a43_continuous"), ("refine", "a41"), ("converge", "a41")} <= have  # 115: the continuous candidates; 188: against the exact Gamma integral of A4.1
    assert any(r.candidate == "diffusion" and "reverse-25" in r.scenario for r in asked)  # 196: compare 25 and 100 reverse steps


@proves("II2-13", "II2-14", "II2-15")
def test_matched_damage_is_asked_with_both_strata_and_with_equal_rate(rows):
    main = {r.scenario for r in rows["wave1"] if r.candidate == "a43" and r.stage == "forecast"}
    assert any({"matched", "matched-fine", "matched-rate"} <= set(s.split("+")) for s in main)  # 97


@proves("III2-04", "III2-05")
def test_every_circumstance_of_the_plan_is_run(rows):
    seen = {n for w in jobs.PLANNED for r in rows[w] if r.stage == "forecast" and r.candidate == "a43" for n in r.scenario.split("+")}
    assert {f"feeds-{a}{b}{c}" for a in (0, 1) for b in (0, 1) for c in (0, 1)} <= seen  # 228: all eight modality masks
    for start in ("outage", "noise", "jitter", "late", "shift"):  # contiguous failures, corruption severity, clock jitter, delay, device shift
        assert any(n.startswith(start) for n in seen), start
    assert "outage-everything" in seen and len([n for n in seen if n.startswith("noise")]) >= 2
    control = {n for w in jobs.PLANNED for r in rows[w] if r.stage == "forecast" and r.candidate == "no_rate_evidence" for n in r.scenario.split("+")}
    seen -= {"natural", "anchored"} | {n for n in seen if n.startswith("matched")}
    assert seen and seen <= control  # 228: identical query support and masks between comparisons


@proves("II4-13", "II7-08", "II-04")
def test_the_simulations_of_the_plan_are_in_the_campaign(rows):
    asked = [r for w in jobs.PLANNED for r in rows[w]]
    worlds = {r.scenario.rsplit("-", 1)[0] for r in asked if r.stage == "sudden"}
    assert len(worlds) >= 5  # 147: rare jumps, noise spikes, plateaus, fast smooth wear and no jumps
    assert {r.candidate for r in asked if r.stage == "sudden"} == {"a43", "a43_continuous"}
    known = {r.scenario.rsplit("-", 1)[0] for r in asked if r.stage == "recovery"}
    assert any(s.endswith("-with") for s in known) and any(s.endswith("-without") for s in known) and any("null" in s for s in known)  # 200


@proves("I-15", "II6-07", "III2-04")
def test_the_control_v31_is_asked_its_own_question_in_the_campaign():
    """Lines 441 and 811: the same damage information with and without rate evidence, paired. 762: rate evidence permuted between tools at matched damage and
    rotated within a tool. 584: its learned proposal. 33: its encoders against patches and numbers. 186: exposure alone."""
    from wp12_research import run
    from wp12_research.v4.config import upstream
    base, (names, extra) = jobs.v31_of(campaign())
    assert upstream(campaign())["settings"]["proposal"]["steps"] > 0
    a = [Asset("nonastreda", f"nonastreda/T{i}") for i in range(1, 11)]
    scopes = [FitScope("development", tuple(v for v in a if v not in (a[k], a[k + 1])), (a[k],), (a[k + 1],), k) for k in range(2)]
    import unittest.mock
    with unittest.mock.patch.object(run, "splits", lambda c: scopes), unittest.mock.patch.object(run, "long_lived_splits", lambda c: {}):
        lists = run.job_lists(base, names, extra, "f" * 64, "0" * 40)
    asked = {(r.candidate, r.seed, n, tuple(r.scope["predict"][0])) for v in lists.values() for r in v if r.stage == "forecast" and r.budget.get("wave", 9) <= 4 for n in r.scenario.split("+")}
    tools = {tuple(s) for r in lists["primary"] for s in r.scope["predict"]}
    every = lambda arm, scenario, *seeds: all((arm, k, scenario, t) in asked for k in seeds for t in tools)
    for arm in ("full", "level_only", "memory_bridge"):
        assert every(arm, "natural", 17, 43, 101) and every(arm, "anchored", 17, 43, 101)
    assert every("full", "matched", 17, 43, 101)
    for name in ("exchanged-between", "exchanged-within", "outage-signal", "outage-vision", "outage-everything", "late-2", "late-8", "copied-80", "copied-120", *(f"feeds-{x}{y}{z}" for x in (0, 1) for y in (0, 1) for z in (0, 1))):
        assert every("full", name, 17), name
    for arm in ("no_proposal", "clock_only", "numbers_only", "from_scratch"):
        assert every(arm, "natural", 17), arm


@proves("II6-10")
def test_the_smooth_survival_is_checked_against_quadrature_in_one_dimension():
    """Line 188: check the surrogate bias against hard first hits and a low-dimensional quadrature reference. One Gamma step from a normal start, once more by
    a plain double sum."""
    import numpy as np
    from scipy import stats
    from wp12_research.process import LIMIT
    got = studies.quadrature([95.0], [4.0], [60.0], 3.0, (0.2,), (2.0, 0.25))
    w, step = np.linspace(95 - 32, 95 + 32, 4001), np.linspace(1e-6, 80, 8001)
    pw, pg = stats.norm.pdf(w, 95, 4), stats.gamma.pdf(step, 60 * 0.2 / 3, scale=3)
    pw, pg = pw / pw.sum(), pg / pg.sum()
    hard = sum(p * pg[step < LIMIT - v].sum() for p, v in zip(pw, w))
    for tau in (2.0, 0.25):
        smooth = sum(p * (pg / (1 + np.exp(-np.clip((LIMIT - v - step) / tau, -500, 500)))).sum() for p, v in zip(pw, w))
        assert abs(got[f"bias_{tau:g}"] - abs(smooth - hard)) < 2e-3, tau
    assert got["sampling"] < 5 * got["sampling_error"] and got["bias_0.25"] < got["bias_2"]
