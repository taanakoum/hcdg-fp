"""The error of the solver alone (V4, II.3): the same made-up world at 0.1, 0.05, 0.025 and 0.0125 ks.

Every source of chance is fixed on the finest mesh and shared by all steps, so that two solutions differ by the step and by nothing else:

    innovations   normal numbers of the finest cells; a longer step takes their scaled sum
    Gamma         one uniform number per finest cell, turned into an increment by the quantile function of that cell's share of the shape
    jumps         points (time, height) of a Poisson measure under a declared bound; a point is a jump if its height is below the intensity
    regimes       points (time, target, height) in the same way; a point is a change if its height is below that entry of the generator. Points come at the
                  declared bound for every one of the four targets, the present regime among them, whose points change nothing

Steps that agree with each other could still share one error. So every step is also compared with the code that makes the forecasts (`usual`), which draws
regimes from the matrix exponential, Gamma increments from their sampler and jumps from Poisson counts, with random numbers of its own.

A4.2 lives on its mesh and has no finer solution; its meshes are compared as separately trained models.
"""

import math
from dataclasses import replace

import numpy as np
import torch
from scipy.special import gammaincinv
from torch.nn import functional as F

from ..process import NumericsError
from .dynamics import Choice
from .splines import spline
from .state import REGIMES

STEPS = (0.1, 0.05, 0.025, 0.0125)


def world(shape, cells, h, innovations, noise, jump_bound, regime_bound):
    """All chance of `cells` finest cells of length h for particles of the given shape."""
    N, P = shape
    n = lambda what: noise.at(refine=what)
    points = lambda what, rate: torch.poisson(torch.full((cells, N, P), rate * h, dtype=torch.float64), generator=n(what)._generator()).long()
    jumps, turns = points("jumps", jump_bound), points("turns", regime_bound * REGIMES)
    J, R = max(1, int(jumps.max())), max(1, int(turns.max()))
    there = lambda count, M: torch.arange(M) < count[..., None]
    return dict(xi=n("xi").normal((cells, N, P, innovations)), gamma=n("gamma").uniform((cells, N, P)),
                jump=dict(on=there(jumps, J), at=n("at").uniform((cells, N, P, J)), height=jump_bound * n("height").uniform((cells, N, P, J)), size=n("size").normal((cells, N, P, J))),
                turn=dict(on=there(turns, R), at=n("turn at").uniform((cells, N, P, R)), height=regime_bound * n("turn height").uniform((cells, N, P, R)),
                          to=(REGIMES * n("to").uniform((cells, N, P, R))).long()))


def solve(dyn, x, ctx, s, w, cells, group, h, noise, bounds):
    """The state after all cells with steps of `group` cells."""
    law = dyn.design.law
    here = s.clone()
    for a in range(0, cells, group):
        cut = slice(a, a + group)
        heads, d = dyn.heads(x, ctx), group * h
        k = x.k
        if dyn.design.regimes > 1:
            Q, t = dyn.generator_matrix(x, ctx), w["turn"]
            if float(Q.amax()) > bounds[1]:
                raise NumericsError("a regime changes faster than the declared bound of the study")
            for i in range(a, a + group):
                order = torch.argsort(torch.where(t["on"][i], t["at"][i], torch.full_like(t["at"][i], 2.0)), -1)
                for j in range(order.shape[-1]):
                    get = lambda v: torch.gather(v[i], -1, order[..., j:j + 1])[..., 0]
                    row = torch.gather(Q, -2, k[..., None, None].expand(*k.shape, 1, REGIMES))[..., 0, :]
                    ok = get(t["on"]) & (get(t["to"]) != k) & (get(t["height"]) < torch.gather(row, -1, get(t["to"])[..., None])[..., 0])
                    k = torch.where(ok, get(t["to"]), k)
        xi = w["xi"][cut].sum(0) / math.sqrt(group)
        step = dyn.step(x, ctx, here, torch.full_like(here, d), noise.at(unused=a), Choice(k, xi))
        if law == "gamma":
            shape = (heads.scalar_rate * h / heads.kappa).numpy()
            dW = heads.kappa * torch.as_tensor(sum(gammaincinv(shape, u.numpy()) for u in w["gamma"][cut]))
        else:
            p, dW = w["jump"], heads.scalar_rate * d
            if dyn.design.jumps:
                if float(heads.intensity.max()) > bounds[0]:
                    raise NumericsError("the intensity exceeds the declared bound of the study")
                on = p["on"][cut] & (p["height"][cut] < heads.intensity[None, ..., None])
                raw = heads.raw[None, ..., None, :].expand(*p["size"][cut].shape, heads.raw.shape[-1])
                dW = dW + (dyn.scales.jump * F.softplus(spline(p["size"][cut], raw)[0]) * on).sum((0, -1))
        x = replace(step.x, W=x.W + dW[..., None])
        here = here + d
    return x


def usual(dyn, x, ctx, s, duration, step, noise):
    """The state after the duration by the code of the forecasts."""
    for j in range(round(duration / step)):
        x = dyn.step(x, ctx, s + j * step, torch.full_like(s, step), noise.at(usual=j)).x
    return x


def against(y, u):
    """Two samples of the same law? Difference of the mean wear and of the share of every regime, each beside its Monte Carlo error."""
    P = y.k.numel()
    a, b = y.W.double(), u.W.double()
    share = lambda v: torch.stack([(v.k == j).double().mean() for j in range(REGIMES)])
    p, q = share(y), share(u)
    wear, error = abs(float(a.mean() - b.mean())), math.sqrt(float(a.var() + b.var()) / P)
    away, noise = (p - q).abs(), torch.sqrt((p * (1 - p) + q * (1 - q)) / P).clamp_min(1 / P)
    return dict(wear_mean_um=wear, wear_error_um=error, regime=float(away.max()), regime_error=float(noise[away.argmax()]), agrees=bool(wear <= 4 * error + 1e-9 and (away <= 4 * noise).all()))


@torch.no_grad()
def refine(dyn, x, ctx, s, duration, noise, steps=STEPS, limits=(90.0, 110.0), jump_bound=30.0, regime_bound=30.0, resolution=8.0):
    """Per step size the distance from the finest solution, beside the Monte Carlo error and the error of a wear reading."""
    if dyn.design.law == "flow":
        raise ValueError("A4.2 is defined on its mesh; compare separately trained meshes instead")
    h = min(steps)
    cells = round(duration / h)
    groups = {v: round(v / h) for v in steps}
    if abs(cells * h - duration) > 1e-9 or any(abs(g * h - v) > 1e-9 or cells % g for v, g in groups.items()):
        raise ValueError("every step has to be a multiple of the finest one and to divide the duration")
    w = world(x.shape, cells, h, dyn.innovations, noise, jump_bound, regime_bound)
    end = {v: solve(dyn, x, ctx, s, w, cells, g, h, noise, (jump_bound, regime_bound)) for v, g in groups.items()}
    best, out = end[h], {}
    P = x.shape[1]
    for v, y in end.items():
        dW = y.W - best.W
        cross = {f"{b:g}": [float((e.W >= b).double().mean()) for e in (y, best)] for b in limits}
        out[v] = dict(state_rms=float(torch.sqrt(((torch.cat([y.z, y.m], -1) - torch.cat([best.z, best.m], -1)) ** 2).mean())),
                      wear_mean_um=abs(float(dW.mean())), wear_rms_um=float(torch.sqrt((dW ** 2).mean())), crossing=cross,
                      crossing_error=max(abs(p - q) for p, q in cross.values()), same_regime=float((y.k == best.k).double().mean()),
                      monte_carlo_um=float(best.W.std() / math.sqrt(P)), monte_carlo_risk=max(float(np.sqrt(q * (1 - q) / P)) for _, q in cross.values()),
                      reading_error_um=resolution, usual=against(y, usual(dyn, x, ctx, s, duration, v, noise.at(refine="usual", of=f"{v:g}"))))
    return out
