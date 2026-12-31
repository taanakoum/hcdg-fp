"""Studies around the fitted arms (V4, II.3, II.6 and II.7). None of them opens an outcome of a real tool.

    converge   how the forecasts move with the number of particles (256 to 2048) and of simulated futures, with repeated runs against one large
               reference; whether the same fitted model says the same with the transition in the place of its learned proposal, once there are many
               particles; what the smooth training form of the event term costs against hard first hits, against quadrature, and against the exact
               Gamma integral in A4.1;
               the gradient of the filter with and without resampling on short histories
    refine     the error of the solver alone, on states of the fitted model
    coarse     one long step in place of many short ones: a network of its own, trained after the fit with its own optimiser on fine steps that carry
               no gradient, judged by its errors of probability and quantile against a converged solution, and by its speed
    recovery   SYNTHETIC cohorts of known truth. Pairs of cohorts share every tool and every wear path; in one the recordings show the tool, in the
               other they show a random other state. Forecasts of both start from the true present wear. If damage is all there is (null) the
               first must not win; if the past matters (positive) it should
    sudden     SYNTHETIC cohorts with rare jumps, and four without any in which something else may be taken for one: readings that are far off, standstills,
               spells of fast smooth wear, and plain wear (V4, II.4). How often does the model see a jump that was not there, does it see those that
               were, and do its intervals hold the truth? The arm without jumps is fitted to the same cohorts
"""

import copy
import math
import shutil
import time
from dataclasses import replace

import numpy as np
import torch

from p14_common.contracts import Asset
from p14_common.replay import queries, visible_prefix
from p14_common.splits import FitScope

from .. import worlds
from ..evaluate import GRID, LIMITS
from ..path_scores import student
from ..process import LIMIT, Noise, NumericsError, clipped
from ..survival import EDGES, survival_from_hits
from .emissions import SCALE
from .filter import sizes
from .history import Inputs, group
from .objectives import LongStep, discrepancy, exact_gamma_survival
from .paths import draws, rollout
from .posterior import How
from .state import Latent

PARTICLES, REFERENCE, RUNS = (256, 512, 1024, 2048), 4096, 4
DRAWS = (512, 1024, 2048, 4096)
INTERVAL = (0.05, 0.95)  # of a reading of the present wear, whose coverage scoring.py counts
TARGET = dict(risk=0.01, median_s=5.0)  # accepted change under doubling, for 95 % of the queries (V3.1, F2)
CHANGES = (200.0, 400.0, 800.0)  # s


# where a study looks

def timeline(row, world, fitted, many=8):
    """(released groups of the whole forecast tool, positions of `many` passes spread over its life, their queries). No outcome is read."""
    from .. import run
    asset, w = run.scope_of(row.scope).predict[0], world.w
    mine = [r for r in w.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    asked = queries(mine, asset)
    store = world.input(row)
    prefix = visible_prefix(mine, [k for k in w.links if k.child in own], asked[-1], None, w.registry)
    f = fitted.forecaster(store, quality=getattr(store, "quality", None))
    events, _, tl = f.timeline(prefix)
    f.model.dynamics.adapt(fitted.support)
    chosen = np.unique(np.linspace(2, len(events.passes) - 2, many).round().astype(int))
    return tl, [int(events.passes[k]) for k in chosen], [asked[k].query_id for k in chosen]


def numbers(curves):
    """[n, 5]: risk within 300 s and 600 s, median, life restricted to 15 ks and its spread, from survival [n, edges]."""
    S, t = np.asarray(curves), np.asarray(EDGES, float)
    at = lambda v: np.array([np.interp(v, t, s) for s in S])
    median = np.array([np.interp(0.5, s[::-1], t[::-1]) if s[-1] < 0.5 else np.nan for s in S])
    mean = np.trapezoid(S, t, axis=1)
    return np.stack([1 - at(300.0), 1 - at(600.0), median, mean, np.sqrt(np.maximum(np.trapezoid(2 * t * S, t, axis=1) - mean ** 2, 0))], 1)


def lives(dyn, y, ctx, s, noise, chunk=4096):
    """Survival [n, edges] at the physical limit of n states with M draws each."""
    low, high = [], []
    for c in range(0, y.shape[1], chunk):
        u = rollout(dyn, y.map(lambda t: t[:, c:c + chunk]), ctx, s, [15.0], noise.at(chunk=c), (LIMIT,), until_passed=True)
        low.append(u.low[0])
        high.append(u.high[0])
    return survival_from_hits(torch.cat(low, 1), torch.cat(high, 1)).cpu().numpy()


@torch.no_grad()
def converge(row, world, device, log, wait, where):
    fitted = world.fit(row, row.candidate, device, log, wait)
    model, dyn = fitted.model, fitted.model.dynamics
    tl, at, names = timeline(row, world, fitted)
    s, ctx = tl.s[0, at][:, None], dyn.context(tl.C[0, at].to(dyn.dtype))

    def one(P, r, M=2048, **how):
        """(numbers of the forecasts, mean present wear, log normaliser, least effective share, seconds, fewest ancestors, interval of a reading of the present
        wear) of one independent run. how: another proposal than the learned one."""
        noise, t = Noise(row.seed, tl.s.device, stage="v4-converge", task=f"{P}/{r}"), time.perf_counter()
        out = model.final(P, **how).run(tl, noise, wanted=at)
        y = Latent.cat([draws(replace(out.early[g][0], bias=None), out.early[g][1], M, noise.at(use="pick", position=g))[0] for g in at])
        wear = np.array([float((torch.exp(out.early[g][1]) * out.early[g][0].W[..., 0]).sum()) for g in at])
        read = y.W[..., 0].double() + student(noise.at(use="reading"), y.W.shape[:2], fitted.parts.grade_nu).to(y.W.device) * fitted.parts.grade_sigma
        inside = torch.quantile(read, torch.tensor(INTERVAL, dtype=read.dtype, device=read.device), dim=1).T.cpu().numpy()
        return numbers(lives(dyn, y, ctx, s, noise.at(use="life"))), wear, float(out.log_z[0]), float(torch.stack(out.ess).min()), time.perf_counter() - t, sizes(out)["ancestors_last"], inside
    truth = [one(REFERENCE, r) for r in range(RUNS)]
    best, sure = np.mean([v[0] for v in truth], 0), np.mean([v[1] for v in truth], 0)
    table = []
    for P in PARTICLES:
        got = [one(P, r) for r in range(RUNS)]
        x = np.stack([v[0] for v in got])
        off = np.abs(x - best)
        table.append(dict(particles=P, seconds=float(np.mean([v[4] for v in got])), least_effective_share=float(min(v[3] for v in got)), fewest_ancestors=min(v[5] for v in got), intervals=np.round([v[6] for v in got], 2).tolist(), log_normaliser=float(np.mean([v[2] for v in got])), spread_of_it=float(np.std([v[2] for v in got], ddof=1)),
                          risk_p95=float(np.quantile(off[..., :2], 0.95)), median_p95_s=float(np.nanquantile(off[..., 2], 0.95)), mean_p95_s=float(np.quantile(off[..., 3], 0.95)), wear_p95_um=float(np.quantile([np.abs(v[1] - sure) for v in got], 0.95)),
                          bias_of_risk=float(np.abs(x.mean(0) - best)[:, :2].max()), spread_of_risk=float(x.std(0, ddof=1)[:, :2].max()), share_risk_within=float((off[..., :2].max(-1) < TARGET["risk"]).mean()),
                          share_median_within=float(np.nanmean(off[..., 2] < TARGET["median_s"]))))
        log(f"particles {P}: {table[-1]}")
    noise = Noise(row.seed, tl.s.device, stage="v4-converge", task="draws")
    out, futures = model.final(1024).run(tl, noise, wanted=at), []
    pick = lambda M, r: Latent.cat([draws(replace(out.early[g][0], bias=None), out.early[g][1], M, noise.at(use="pick", position=g, repeat=f"{M}/{r}"))[0] for g in at])
    full = numbers(lives(dyn, pick(4 * DRAWS[-1], 0), ctx, s, noise.at(use="life", repeat="reference")))
    for M in DRAWS:
        off = np.abs(np.stack([numbers(lives(dyn, pick(M, r + 1), ctx, s, noise.at(use="life", repeat=f"{M}/{r}"))) for r in range(RUNS)]) - full)
        futures.append(dict(draws=M, risk_p95=float(np.quantile(off[..., :2], 0.95)), median_p95_s=float(np.nanquantile(off[..., 2], 0.95)), mean_p95_s=float(np.quantile(off[..., 3], 0.95))))
        log(f"draws {M}: {futures[-1]}")
    other = None if model.proposal is None else agreement(truth, [one(REFERENCE, f"transition/{r}", how=How(guided=False)) for r in range(RUNS)])
    return dict(positions=at, queries=names, reference=dict(particles=REFERENCE, runs=RUNS), transition=other, target=TARGET, particles=table, draws=futures, surrogate=surrogate(dyn, pick(2048, 0), ctx, s, noise.at(use="surrogate")), short=short(model, tl, row.seed))


def agreement(a, b):
    """Independent runs of one fitted model with two proposals. With the same target law the forecasts have to agree up to the chance of the runs, however
    different the way there (II.5); what does not is an error in the weights and no property of a model."""
    x, y = (np.stack([v[0] for v in runs]) for runs in (a, b))
    gap, chance = np.abs(x.mean(0) - y.mean(0)), np.sqrt((x.var(0, ddof=1) + y.var(0, ddof=1)) / len(x))
    wear = np.abs(np.mean([v[1] for v in a], 0) - np.mean([v[1] for v in b], 0))
    top = lambda v: float(np.nanmax(v)) if np.isfinite(v).any() else None
    return dict(risk=top(gap[:, :2]), risk_by_chance=top(chance[:, :2]), median_s=top(gap[:, 2]), median_s_by_chance=top(chance[:, 2]), mean_s=top(gap[:, 3]), mean_s_by_chance=top(chance[:, 3]), wear_um=float(wear.max()),
                log_normaliser=float(np.mean([v[2] for v in a]) - np.mean([v[2] for v in b])), agrees=bool((gap[:, :2] <= np.maximum(TARGET["risk"], 4 * chance[:, :2])).all() and not (gap[:, 2] > np.maximum(TARGET["median_s"], 4 * chance[:, 2])).any()))


def quadrature(mean, sd, rate, kappa, horizons, widths, nodes=(80, 200), draws_=200000, seed=0):
    """The smooth survival of the training against the hard one where both can be integrated: one Gamma step at a constant rate from a normal wear, by 80
    Gauss-Hermite nodes of the start and 200 Gauss-Legendre nodes of the increment's quantile. mean, sd, rate [n]; kappa [n] or one number. Returns the
    largest bias per width, and how far the average over drawn paths, which is what the training has, lies from the integral, beside its Monte Carlo error."""
    from scipy import special
    x, wx = np.polynomial.hermite_e.hermegauss(nodes[0])
    u, wu = np.polynomial.legendre.leggauss(nodes[1])
    x, wx, u, wu = x, wx / wx.sum(), (u + 1) / 2, wu / 2
    mean, sd, rate, kappa = (np.broadcast_to(np.asarray(v, float), np.shape(mean)) for v in (mean, sd, rate, kappa))
    rng, out = np.random.default_rng(seed), dict(nodes=list(nodes), sampling=0.0, sampling_error=0.0, **{f"bias_{w:g}": 0.0 for w in widths})
    for h in horizons:
        for m, s, r, k in zip(mean, sd, rate, kappa):
            a, start = max(r * h / k, 1e-6), m + s * x
            step = k * special.gammaincinv(a, u)
            hard = float(wx @ np.where(start < LIMIT, special.gammainc(a, np.maximum(LIMIT - start, 0) / k), 0.0))
            for w in widths:
                smooth = float(wx @ special.expit((LIMIT - start[:, None] - step) / w) @ wu)
                out[f"bias_{w:g}"] = max(out[f"bias_{w:g}"], abs(smooth - hard))
            path = special.expit((LIMIT - (m + s * rng.standard_normal(draws_)) - k * rng.standard_gamma(a, draws_)) / widths[-1])
            if abs(path.mean() - smooth) > out["sampling"]:
                out["sampling"], out["sampling_error"] = float(abs(path.mean() - smooth)), float(path.std() / math.sqrt(draws_))
    return out


@torch.no_grad()
def surrogate(dyn, x, ctx, s, noise, horizons=(0.2, 0.4, 0.8, 1.6), widths=(2.0, 1.0, 0.25)):
    """Largest distance, over states and horizons, between the smooth survival that training uses and the share of paths below the limit; for A4.1
    also between that share and the exact Gamma integral of the last step on the same paths."""
    u = rollout(dyn, x, ctx, s, horizons, noise)
    hard = (u.wear < LIMIT).double().mean(1)
    out = dict(monte_carlo=float(torch.sqrt(hard * (1 - hard) / x.shape[1]).max()), **{f"smooth_{w:g}": float((torch.sigmoid((LIMIT - u.wear) / w).mean(1) - hard).abs().max()) for w in widths})
    if dyn.design.law == "gamma":
        d, worst = dyn.design.max_step, 0.0
        for h in horizons:
            before = rollout(dyn, x, ctx, s, [h - d], noise.at(horizon=f"{h:g}"))
            heads = dyn.heads(before.end, ctx)
            exact = exact_gamma_survival(before.wear[..., 0], heads.scalar_rate, heads.kappa, d, LIMIT).mean(1)
            step = rollout(dyn, before.end, ctx, s + h - d, [d], noise.at(horizon=f"{h:g}", last=1))
            worst = max(worst, float((exact - (step.wear[..., 0] < LIMIT).double().mean(1)).abs().max()))
        out["exact_last_step"] = worst
    W, h = x.W[..., 0].double(), dyn.heads(x, ctx)
    exact = quadrature(W.mean(1).cpu().numpy(), W.std(1).clamp_min(0.1).cpu().numpy(), h.scalar_rate.double().mean(1).cpu().numpy(), dyn.scales.kappa, horizons, widths, draws_=20000)
    return out | {f"quadrature_{k}": v for k, v in exact.items() if k != "nodes"}


def short(model, tl, seed, groups=3, runs=24, P=256):
    """Gradient of the log normaliser over a short history, with resampling and its detached indices, and without any resampling, where it is
    unbiased up to the logarithm. Compared for the numbers that every step uses: the last layers of drift and rate."""
    from .filter import Settings
    model = copy.deepcopy(model).requires_grad_(False)
    fresh = torch.nonzero(tl.fresh[0])[:, 0].tolist()
    if len(fresh) < groups:
        return None
    stop, dyn = int(fresh[groups - 1]), model.dynamics
    watched = [p for n, p in dyn.named_parameters() if n in ("drift.4.weight", "drift.6.weight", "rate.2.weight", "rate.2.bias")] or [p for p in dyn.rate.parameters()]
    [p.requires_grad_(True) for p in watched]
    out = {}
    for name, again in (("resampled", 1.0), ("never", 0.0)):  # 1.0: after every reading, the largest bias there can be
        g, z = [], []
        for r in range(runs):
            with torch.enable_grad():
                got = model.filter(Settings(P, again, resample=again > 0, how=How(model.proposal is not None))).run(tl, Noise(seed, tl.s.device, stage="v4-short", task=f"{name}/{r}"), stop=stop)
                g.append(torch.cat([v.flatten().double() for v in torch.autograd.grad(got.log_z.sum(), watched)]))
            z.append(float(got.log_z.detach()[0]))
        g = torch.stack(g)
        out[name] = dict(log_normaliser=float(np.mean(z)), spread=float(np.std(z, ddof=1)), size=float(g.mean(0).norm()), error=float((g.var(0) / runs).sum().sqrt()), mean=g.mean(0))
    a, b = out["resampled"].pop("mean"), out["never"].pop("mean")
    return dict(out, positions=stop, particles=P, runs=runs, cosine=float(a @ b / (a.norm() * b.norm()).clamp_min(1e-300)), difference=float((a - b).norm()), expected_from_chance=math.hypot(out["resampled"]["error"], out["never"]["error"]))


# the solver

@torch.no_grad()
def refine(row, world, device, log, wait, where, particles=512, duration=0.8):
    from .refine import refine as study
    fitted = world.fit(row, row.candidate, device, log, wait)
    model = fitted.model
    if model.dynamics.design.law == "flow":
        return dict(refined=None, note="A4.2 is defined on its mesh; the arms coarse_mesh and fine_mesh are trained on others")
    tl, at, _ = timeline(row, world, fitted, 5)
    noise = Noise(row.seed, tl.s.device, stage="v4-refine")
    out = model.final().run(tl, noise, wanted=at)
    dyn, table = copy.deepcopy(model.dynamics).cpu().double(), []
    for g, r in ((g, r) for g in at for r in range(RUNS)):  # starts and coupled random numbers anew in every repeat; `worst` covers them all
        y, _ = draws(replace(out.early[g][0], bias=None), out.early[g][1], particles, noise.at(use="pick", position=g, repeat=r))
        y = replace(y, z=y.z.double(), m=y.m.double(), e=y.e.double()).map(lambda t: t.cpu())
        ctx, s = dyn.context(tl.C[:, g].cpu().double()), tl.s[:, g:g + 1].cpu()
        for bound in (30.0, 120.0, 480.0):
            try:
                got = study(dyn, y, ctx, s, duration, Noise(row.seed, stage="v4-refine", position=g, repeat=r), jump_bound=bound, regime_bound=bound, resolution=float(model.fit_registry.grade[0]))
                break
            except NumericsError as e:
                got = dict(failed=str(e))
        table.append(dict(position=g, repeat=r, bound=bound, steps={f"{k:g}" if isinstance(k, float) else k: v for k, v in got.items()}))
        log(f"position {g}, repeat {r}: {table[-1]}")
    worst = {}
    for t in table:
        for k, v in t["steps"].items():
            if isinstance(v, dict):
                worst[k] = {n: max(worst.get(k, {}).get(n, 0.0), v[n]) for n in ("wear_rms_um", "wear_mean_um", "crossing_error", "monte_carlo_um", "monte_carlo_risk", "reading_error_um")}
    pairs = [v["usual"] for t in table for v in t["steps"].values() if isinstance(v, dict)]
    return dict(refined=table, worst=worst, used=model.dynamics.design.max_step, same_law_as_the_forecasts=dict(compared=len(pairs), disagree=sum(not p["agrees"] for p in pairs)))


# one long step

GAPS, UNSEEN = (0.1, 0.2, 0.4, 0.8, 1.6), (0.15, 0.3, 0.6, 1.2)  # ks; the second ones are never trained on
PIECES = (1, 2, 4, 8, 16)  # coarse steps over one gap
BAR = dict(risk=0.02, wear_um=1.0)  # declared: the coarse operator is accepted if its errors stay below both at 95 % of the states


@torch.no_grad()
def starts(fitted, noise, device, moments=16, each=8):
    """(states [n, 1], exposure [n, 1], context [n, 64], tool [n]) from the posterior of the training tools at moments spread over their lives."""
    model, T, dyn = fitted.model, fitted.tools, fitted.model.dynamics
    dyn.adapt(fitted.support)
    x = Inputs.of(T.events, T.proxies, fitted.up.data.scaler, SCALE, device, dyn.dtype)
    lo, hi = model.history(x)
    tl = group(T.events, T.proxies, lo, model.history.guided(x, hi), model.sources, device=device)
    at = [[int(e.passes[k]) for k in np.unique(np.linspace(0, len(e.passes) - 1, moments).round().astype(int))] for e in T.events]
    out, x, s, c, tool = model.final(256).run(tl, noise, wanted=sorted({g for v in at for g in v})), [], [], [], []
    for t, own in enumerate(at):
        for g in own:
            y, lw = out.early[g]
            y, _ = draws(replace(y, bias=None).rows(slice(t, t + 1)), lw[t:t + 1], each, noise.at(use="pick", tool=t, position=g))
            state = y.map(lambda v: v[0][:, None])
            if state.cell is not None:
                state = replace(state, cell=replace(state.cell, index=y.cell.index.reshape(1).expand(each)))
            x.append(state)
            s.append(tl.s[t, g].expand(each, 1))
            c.append(dyn.context(tl.C[t:t + 1, g].to(dyn.dtype)).expand(each, -1))
            tool += [t] * each
    return Latent.cat(x), torch.cat(s), torch.cat(c), np.array(tool)


def copies(x, i, M):
    return x.rows(i).map(lambda v: v.expand(-1, M, *v.shape[2:]).clone())


def coarse_train(dyn, states, use, noise, device, updates, rows, M, lr):
    """A LongStep for fixed physics: every update asks for one step from `rows` single states over gaps of their own, against fine steps from the same
    states. Nothing of the physics can change: it has no gradient and is not in the optimiser."""
    x, s, ctx, _ = states
    torch.manual_seed(noise.seed)
    net = LongStep().to(device).to(dyn.dtype)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    history, rng = [], np.random.default_rng([noise.seed, 71])
    for k in range(updates):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (k + 1) / 30) * 0.5 * (1 + math.cos(math.pi * k / updates))
        i = torch.as_tensor(rng.choice(use, min(rows, len(use)), replace=False), device=device)
        d = torch.as_tensor(rng.choice(GAPS, len(i)), device=device)[:, None]
        y, n = copies(x, i, M), noise.at(update=k)
        with torch.no_grad():
            u = rollout(dyn, y, ctx[i], s[i], d, n.at(use="fine"))
        loss = discrepancy(net(dyn, y, ctx[i], d, n.at(use="coarse"), s[i]), (u.end.W[..., 0], u.end.z, u.end.m), (90.0, 110.0, 130.0), dyn.scales)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clipped(net.parameters(), 1.0, f"long step, update {k}")
        opt.step()
        history.append(float(loss.detach()))
    return net.requires_grad_(False), history


@torch.no_grad()
def pieces(net, dyn, x, ctx, start, d, n, noise):
    """Wear after d [N, 1] ks in n coarse steps. The regime changes by its own law between them."""
    for j in range(n):
        k = dyn.draw_regime(dyn.log_regimes(x, ctx, d / n), noise.at(piece=j, what="regime"))
        W, z, m = net(dyn, x, ctx, d / n, noise.at(piece=j), start + j * d / n)
        x = replace(x, W=W[..., None], z=z, m=m, k=k)
    return x.W[..., 0]


@torch.no_grad()
def coarse_judge(net, dyn, states, use, noise, device, M=1024, most=48):
    """Errors of 1 to 16 coarse steps and of the usual fine steps against steps of a quarter of the length, per gap; seconds for the same paths."""
    x, s, ctx, _ = states
    i = torch.as_tensor(use[np.unique(np.linspace(0, len(use) - 1, most).round().astype(int))], device=device)
    y, table, step, q = copies(x, i, M), [], dyn.design.max_step, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64, device=device)

    def timed(f):
        wait = lambda: torch.cuda.synchronize() if str(device).startswith("cuda") else None
        wait()
        t = time.perf_counter()
        out = f()
        wait()
        return out, time.perf_counter() - t
    for gap in sorted(GAPS + UNSEEN):
        d = torch.full((len(i), 1), gap, dtype=torch.float64, device=device)
        n = noise.at(gap=f"{gap:g}")
        fine = lambda longest, name: rollout(dyn, y, ctx[i], s[i], [gap], n.at(use=name), longest=longest).wear[..., 0]
        best = torch.cat([fine(step / 4, "best"), fine(step / 4, "again")], 1)
        limits = torch.cat([torch.quantile(best, q[1:2], dim=1).T, torch.tensor([[90.0, 110.0, 130.0]], dtype=torch.float64, device=device).expand(len(i), 3)], 1)
        risk = lambda W: torch.stack([(W >= limits[:, j:j + 1]).double().mean(1) for j in range(4)], 1)
        off = lambda W: ((risk(W) - risk(best)).abs().amax(1), (torch.quantile(W, q, dim=1) - torch.quantile(best, q, dim=1)).abs().amax(0))

        def line(name, W, seconds):
            r, w = (v.cpu().numpy() for v in off(W))
            table.append(dict(gap=gap, trained_on=gap in GAPS, by=name, risk_p95=float(np.quantile(r, 0.95)), wear_p95_um=float(np.quantile(w, 0.95)), bias_um=float((W.mean(1) - best.mean(1)).abs().max()), seconds=seconds))
        line("chance", fine(step / 4, "chance"), None)
        line("fine", *timed(lambda: fine(step, "fine")))
        for k in PIECES:
            line(f"coarse-{k}", *timed(lambda: pieces(net, dyn, y, ctx[i], s[i], d, k, n.at(use="coarse", pieces=k))))
    ok = lambda r, c: r["risk_p95"] <= BAR["risk"] + c["risk_p95"] and r["wear_p95_um"] <= BAR["wear_um"] + c["wear_p95_um"]
    chance = {r["gap"]: r for r in table if r["by"] == "chance"}
    return dict(table=table, bar=BAR, accepted={f"coarse-{k}": all(ok(r, chance[r["gap"]]) for r in table if r["by"] == f"coarse-{k}") for k in PIECES}, solver_converged=all(ok(r, chance[r["gap"]]) for r in table if r["by"] == "fine"))


def coarse(row, world, device, log, wait, where, **sizes):
    """The network never stands in for the physics in any forecast; what is reported is how far it could."""
    fitted = world.fit(row, row.candidate, device, log, wait)
    dyn, noise = copy.deepcopy(fitted.model.dynamics).requires_grad_(False), Noise(row.seed, device, stage="v4-coarse")
    states = starts(fitted, noise.at(task="states"), device)
    unseen = states[3] >= len(fitted.tools.events) - 2  # states of two tools are kept for the judgement
    how = world.config.losses["long_step"]
    more = dict(lr=how["lr"], updates=sizes.get("updates", how["updates"]), rows=sizes.get("rows", how["states"]), M=sizes.get("paths", how["paths"]))
    net, history = coarse_train(dyn, states, np.flatnonzero(~unseen), noise.at(task="train"), device, **more)
    judge = lambda n: coarse_judge(n, dyn, states, np.flatnonzero(unseen), noise.at(task="judge"), device, **{k: sizes[k] for k in ("M", "most") if k in sizes})
    out = dict(own=judge(net), loss=[round(v, 5) for v in history[::10]], parameters=sum(p.numel() for p in net.parameters()))
    if fitted.model.long_step is not None:  # trained together with the physics: is it better, and has it bent the physics to suit itself?
        out["joint"] = judge(fitted.model.long_step)
    log(f"accepted {out['own']['accepted']}")
    return out


# known truth

TOOLS, ASKED, EVERY = 10, 8, 4
WORLDS = dict(null=worlds.World("one-speed", speed=0.0), positive=worlds.World("past", history=0.8))
BLIND = ("force", "tool_photo")  # their sentences are written from the same state


def cohort_scope():
    a = [Asset(worlds.DATASET, f"{worlds.DATASET}/S{i + 1:02d}") for i in range(TOOLS + ASKED)]
    return FitScope("development", tuple(a[:TOOLS]), tuple(a[TOOLS:]))


def settings_on(world, device):
    """The settings of V3.1 with its networks on the device of this row; the configuration names a GPU."""
    from ..train import configure
    return configure(world.settings, {k: dict(device=device) for k in ("reader", "law", "joint")})


def cohort(name, history, k):
    """The same seed gives the same tools, wear paths and wear readings with and without a history that shows them."""
    w = WORLDS[name]
    return worlds.build(w if history == "with" else replace(w, silent=BLIND), 100 + k, TOOLS, ASKED)


def recovery(row, world, device, log, wait, where, epochs=None):
    from .. import train
    from ..fixture import FixtureStore
    from .pipeline import fit_arm
    from p14_common.labels import LabelRegistry
    name, history, k = row.scenario.rsplit("-", 2)
    c, scope = cohort(name, history, int(k)), cohort_scope()
    store, rooms = FixtureStore(c), where / "checkpoints"
    fitted = fit_arm(world.config, row.candidate, scope, row.seed, train.Stages(rooms, row.code), settings_on(world, device), worlds.DATASET, store, LabelRegistry(c.load), c.records, c.links, device, log, epochs)
    report = dict(synthetic=True, reader=world.settings["reader"]["kind"], world=name, history=history, cohort=int(k), epochs=fitted.report["v4"]["epochs"], **truth_known(fitted, c, scope, store, world.config.full["draws"]))
    if rooms.exists():
        shutil.rmtree(rooms)  # the stages of this row; it is finished and nobody else can use them
    return report


@torch.no_grad()
def truth_known(fitted, c, scope, store, M):
    """Forecasts from the true present wear. {scores: {tool: mean energy score of the true wear changes}, dynamic: ..., latent: ...}. Whether the
    future is forecast well and whether the hidden numbers are found are two questions and get two answers."""
    from ..path_scores import energy
    f, dyn, scale = fitted.forecaster(store, draws=M // 2), fitted.model.dynamics, torch.tensor(fitted.up.data.scale, dtype=torch.float64)
    scores, crossing, floored, inside, speeds, memory, past, tool = {}, {}, [], {h: [] for h in CHANGES}, [], [], [], []
    for asset in scope.predict:
        t, mine = c.truth[asset.key], [r for r in c.records if r.acquisition.asset == asset]
        own = {r.event_id for r in mine}
        at = lambda s, what="wear", t=t: np.interp(s, t["exposure"], t[what])
        for q in queries(mine, asset)[2:-1:EVERY]:
            now = float(at(q.exposure))
            x, lw, _, _, (_, tl, *_) = f.present(visible_prefix(mine, [k for k in c.links if k.child in own], q, None, worlds.REGISTRY))
            noise = Noise(f.seed, tl.s.device, query=q.query_id, stage="v4-recovery")
            near = torch.log_softmax(lw - 0.5 * ((x.W[..., 0] - now) / 2.0) ** 2, -1)  # the state that goes with this damage
            y, _ = draws(x, near, M, noise.at(use="pick"))
            y = y.at_wear(torch.full_like(y.W, now))
            path, low, high = f.future(y, tl, noise)
            change = torch.stack([path[:, int(np.flatnonzero(GRID == h)[0]) - 1] - now for h in CHANGES], -1).cpu()
            ok = np.array([q.exposure + h <= t["exposure"][-1] for h in CHANGES])
            real = np.array([float(at(q.exposure + h)) - now for h in CHANGES])
            if ok.any():
                scores.setdefault(asset.key, []).append(float(energy(change[None], torch.as_tensor(real)[None], torch.as_tensor(ok)[None], scale)[0]))
                for j, h in enumerate(CHANGES):
                    if ok[j]:
                        lo, hi = torch.quantile(change[:, j], torch.tensor([0.05, 0.95], dtype=change.dtype))
                        inside[h].append(float(lo <= real[j] <= hi))
            hit = np.flatnonzero(np.array(t["wear"]) >= LIMIT)
            if now < LIMIT and len(hit):
                S = survival_from_hits(low, high)[LIMITS.index(LIMIT)].cpu().numpy()
                a, b = (np.interp(t["exposure"][i] - q.exposure, EDGES, S) if i >= 0 else 1.0 for i in (hit[0] - 1, hit[0]))
                crossing.setdefault(asset.key, []).append(-math.log(max(a - b, 0.5 / M)))  # finite draws cannot show less than one path
                floored.append(a - b < 0.5 / M)
            w = torch.exp(near)
            speeds.append((math.log(float((w * dyn.speed(dyn.heads(x, dyn.context(tl.C[:, -1].to(dyn.dtype))))).sum())), float(at(q.exposure, "log_speed"))))
            memory.append((w[..., None] * torch.cat([x.m, x.z], -1).double()).sum(1)[0].cpu().numpy())
            past.append(float(at(q.exposure, "past")))
            tool.append(asset.key)
    mean = lambda d: {k: float(np.mean(v)) for k, v in d.items()}
    v = np.array(speeds)
    return dict(scores=mean(scores), crossing=mean(crossing), crossing_floored=float(np.mean(floored)) if floored else None, dynamic={f"covered_{h:g}": float(np.mean(x)) if x else None for h, x in inside.items()},
                latent=dict(speed_correlation=float(np.corrcoef(v.T)[0, 1]) if v.std(0).min() > 1e-9 else None, past_from_state=probe(np.array(memory), np.array(past), np.array(tool))))


SUDDEN = {"rare-jumps": worlds.World("rare-jumps", jumps=0.5), "noise-spikes": worlds.World("noise-spikes", spikes=0.08), "standstills": worlds.World("standstills", spells=((2, 0.35, 0.0),)),
          "fast-smooth": worlds.World("fast-smooth", smooth=True, spells=((2, 0.2, 3.0),)), "no-jumps": worlds.World("no-jumps")}
SEEN = dict(um=5.0, share=0.5, later=3)  # a jump is reported where at least half of the belief puts 5 um of jumps, half of the smallest true one, into the interval between two passes;
# and once more after three further passes, when the readings behind it have been seen
PATHS = 1024


def sudden(row, world, device, log, wait, where, epochs=None):
    from .. import train
    from ..fixture import FixtureStore
    from .pipeline import fit_arm
    from p14_common.labels import LabelRegistry
    name, k = row.scenario.rsplit("-", 1)
    c, scope = worlds.build(SUDDEN[name], 300 + int(k), TOOLS, ASKED, truth_horizons=CHANGES), cohort_scope()
    store, rooms = FixtureStore(c), where / "checkpoints"
    fitted = fit_arm(world.config, row.candidate, scope, row.seed, train.Stages(rooms, row.code), settings_on(world, device), worlds.DATASET, store, LabelRegistry(c.load), c.records, c.links, device, log, epochs)
    report = dict(synthetic=True, reader=world.settings["reader"]["kind"], world=name, cohort=int(k), epochs=fitted.report["v4"]["epochs"], rule=SEEN, tools=jumps_known(fitted, c, scope, store))
    if rooms.exists():
        shutil.rmtree(rooms)
    return report


@torch.no_grad()
def jumps_known(fitted, c, scope, store):
    """{tool: what the model believes about sudden wear against the truth}. Evidence is that of a forecast, the recordings; no wear reading of the tool is
    used. Probabilities stand for the intervals between passes, `online` from what was known at their end and `later` after three more passes."""
    from ..path_scores import energy
    f, scale, out = fitted.forecaster(store, draws=PATHS // 2), torch.tensor(fitted.up.data.scale, dtype=torch.float64), {}
    share = lambda w, v: float((w * v).sum())
    band = lambda v, w=None: torch.quantile(v, torch.tensor([0.05, 0.95], dtype=v.dtype, device=v.device)) if w is None else quantiles(v, w, (0.05, 0.95))
    for asset in scope.predict:
        t, mine = c.truth[asset.key], [r for r in c.records if r.acquisition.asset == asset]
        own = {r.event_id for r in mine}
        links, asked, at = [k for k in c.links if k.child in own], queries(mine, asset), lambda s, t=t: np.interp(s, t.get("path_times", t["exposure"]), t.get("path_wear", t["wear"]))
        ev, _, tl = f.timeline(visible_prefix(mine, links, asked[-1], None, worlds.REGISTRY))
        f.model.dynamics.adapt(fitted.support)
        run = f.model.final(keep="all", jumps=True).run(tl, Noise(f.seed, tl.s.device, stage="v4-sudden", tool=asset.key))
        places, rows = [int(g) for g in ev.passes], []
        for j, (a, b) in enumerate(zip(places, places[1:])):
            s0, s1 = 1000 * float(ev.s[a]), 1000 * float(ev.s[b])
            true = sum(v for s, v in t["jumps"] if s0 < s <= s1)
            row = dict(from_s=s0, to_s=s1, true_um=float(true))
            for word, e in (("online", b), ("later", places[min(j + 1 + SEEN["later"], len(places) - 1)])):
                v = run.checkpoints[e]
                w, own_jumps = torch.exp(v.logw[0]), sum(v.jumped[g][0] for g in range(a + 1, b + 1))
                row[word] = dict(probability=share(w, (own_jumps >= SEEN["um"]).double()), um=share(w, own_jumps))
            v = run.checkpoints[b]
            low, high = band(v.x.W[0, :, 0], torch.exp(v.logw[0]))
            real = float(at(s1))
            rows.append(dict(row, wear=real, low=float(low), high=float(high), covered=bool(low <= real <= high)))
        futures = []
        for q in asked[2:-1:EVERY]:
            x, lw, y, _, (_, told, *_) = f.present(visible_prefix(mine, links, q, None, worlds.REGISTRY))
            path, *_ = f.future(y, told, Noise(f.seed, told.s.device, query=q.query_id, stage="v4-sudden"))
            change = torch.stack([path[:, int(np.flatnonzero(GRID == h)[0]) - 1] - y.W[0, :, 0] for h in CHANGES], -1).cpu()
            ok, real = np.array([q.exposure + h <= t["exposure"][-1] for h in CHANGES]), np.array([float(at(q.exposure + h) - at(q.exposure)) for h in CHANGES])
            for j in np.flatnonzero(ok):
                low, high = band(change[:, j])
                futures.append(dict(horizon=CHANGES[j], jump=any(q.exposure < s <= q.exposure + CHANGES[j] for s, _ in t["jumps"]), covered=bool(low <= real[j] <= high), width=float(high - low)))
            if ok.any():
                futures.append(dict(horizon=None, energy=float(energy(change[None], torch.as_tensor(real)[None], torch.as_tensor(ok)[None], scale)[0])))
        out[asset.key] = dict(tally(rows, futures), true_jumps=len(t["jumps"]), intervals=rows)
    return out


def quantiles(v, w, levels):
    """Quantiles of weighted draws: the smallest value that has at least this share of the weight at or below it."""
    order = torch.argsort(v)
    total = torch.cumsum(w[order], 0)
    return v[order][torch.searchsorted(total, torch.tensor(levels, dtype=total.dtype, device=v.device) * total[-1]).clamp_max(len(v) - 1)]


def tally(rows, futures):
    """Counts of one tool, kept as counts so that tools and cohorts can be put together afterwards."""
    clean, hit = [r for r in rows if not r["true_um"]], [r for r in rows if r["true_um"]]
    near = lambda i, word: any(rows[j][word]["probability"] >= SEEN["share"] for j in range(max(i - 1, 0), min(i + 2, len(rows))))
    out = dict(clean_intervals=len(clean), clean_ks=sum(r["to_s"] - r["from_s"] for r in clean) / 1000, jump_intervals=len(hit), covered_present=sum(r["covered"] for r in rows), present=len(rows))
    for word in ("online", "later"):
        out[word] = dict(false=sum(r[word]["probability"] >= SEEN["share"] for r in clean), found=sum(r[word]["probability"] >= SEEN["share"] for r in hit), found_nearby=sum(near(i, word) for i, r in enumerate(rows) if r["true_um"]),
                         probability_where_none=float(np.mean([r[word]["probability"] for r in clean])) if clean else None, probability_where_one=float(np.mean([r[word]["probability"] for r in hit])) if hit else None,
                         um_where_none=sum(r[word]["um"] for r in clean), um_where_one=sum(r[word]["um"] for r in hit), true_um=sum(r["true_um"] for r in hit))
    out["futures"] = {f"{h:g}{' with a jump' if jump else ''}": dict(covered=sum(v["covered"] for v in x), asked=len(x), width=float(np.mean([v["width"] for v in x])))
                      for h in CHANGES for jump in (False, True) for x in [[v for v in futures if v["horizon"] == h and v["jump"] == jump]] if x}
    e = [v["energy"] for v in futures if v["horizon"] is None]
    return dict(out, energy=float(np.mean(e)) if e else None)


def probe(X, y, tool, ridge=10.0):
    """Share of the variance of a hidden number that a ridge on the mean state explains, always on tools that it did not see. The coordinates of the
    memory have no meaning of their own, so nothing but such a readout can be asked of them."""
    if y.std() < 1e-9:
        return None
    left = np.zeros_like(y)
    for t in np.unique(tool):
        a, b = tool != t, tool == t
        m, s = X[a].mean(0), X[a].std(0) + 1e-9
        Z = (X[a] - m) / s
        left[b] = y[a].mean() + (X[b] - m) / s @ np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (y[a] - y[a].mean()))
    return float(1 - ((y - left) ** 2).sum() / ((y - y.mean()) ** 2).sum())
