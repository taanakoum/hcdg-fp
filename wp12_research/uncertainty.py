"""Where the width of a forecast comes from, part by part (V3.1, C3): the particles of the filter, the number of simulated paths, the fitted
parameters, the few tools behind them, and what cannot be known about a new tool and its future.

The first two are numerical and shrink with more computing; the third is the spread between fits with other random starts; the fourth is what eight
tools leave open about the average wear rate; the rest is the forecast itself, split by what is already fixed at the time of the query.
"""

import copy
import math
from dataclasses import replace

import numpy as np
import torch

from .evaluate import GRID, LIMITS, Forecaster
from .process import LIMIT, Noise
from .replay import Session
from .survival import EDGES

FIGURES = ("risk_300", "risk_600", "life_s", "change_400_um")
TOP = float(EDGES[-1])  # s; longer lives count as this long, so that every mean exists


def explained(y, *given, bins=16):
    """Share of the variance of y [n] that is fixed once the columns are known: between cells of equally many draws, corrected for the number of
    cells, so that a column without content gives zero."""
    y, n = np.asarray(y, float), len(y)
    if y.std() < 1e-9:
        return 0.0
    cell = np.zeros(n, int)
    for g in given:
        rank = np.argsort(np.argsort(np.asarray(g, float), kind="stable"), kind="stable")
        cell = cell * bins + rank * bins // n
    _, cell, count = np.unique(cell, return_inverse=True, return_counts=True)
    if len(count) < 2:
        return 0.0
    mean = np.bincount(cell, y) / count
    within = ((y - mean[cell]) ** 2).sum() / max(n - len(count), 1)
    return float(np.clip(1 - within / y.var(ddof=1), 0, 1))


def split(y, wear, rate):
    """{part: share of the variance of y}, adding up to one. The posterior ties wear and rate to each other, so what one of them explains depends on
    whether the other is known already; both orders count half (Shapley)."""
    w, r, both = explained(y, wear), explained(y, rate), explained(y, wear, rate)
    both = max(both, w, r)
    return dict(present_wear=(w + both - r) / 2, lasting_rate=(r + both - w) / 2, future=1 - both)


def nested(v):
    """(sd between filters, sd between path streams) of v [filters, paths], unbiased in the variances."""
    v = np.asarray(v, float)
    path = v.var(axis=1, ddof=1).mean() if v.shape[1] > 1 else 0.0
    between = max(v.mean(1).var(ddof=1) - path / v.shape[1], 0.0) if len(v) > 1 else 0.0
    return math.sqrt(between), math.sqrt(path)


@torch.no_grad()
def once(f, prefix, seed):
    """(the figures of one forecast, life [paths], change after 400 s, wear and lasting rate of its paths) with the path stream `seed`."""
    f.parts = replace(f.parts, seed=seed)
    y, (_, tl, *_) = (lambda r: (r[2], r[4]))(f.present(prefix))
    y, path, low, high = f.future(y, tl, Noise(seed, f.device, query=prefix.query.query_id, stage="forecast"))
    lo, hi = (1000 * v[LIMITS.index(LIMIT), 0] for v in (low, high))
    life = torch.where(torch.isinf(lo), torch.full_like(lo, TOP), (lo + hi) / 2).clamp_max(TOP)
    change = path[:, int(np.flatnonzero(GRID == 400)[0]) - 1] - y.W[0]
    some = [float((life <= 300).double().mean()), float((life <= 600).double().mean()), float(life.mean()), float(change.mean())]
    return np.array(some), *(v.cpu().numpy() for v in (life, change, y.W[0], y.u[0]))


def forecaster(parts, store, draws, quality, asset, stream, shift=0.0):
    """A forecaster whose filter runs on its own stream. shift: added to the average log rate of the process."""
    if shift:
        process = copy.deepcopy(parts.process)
        process.mu.data += shift
        parts = replace(parts, process=process)
    f = Forecaster(parts, store, draws=draws, quality=quality)
    f.sessions[asset.key] = Session(f.filter(), Noise(parts.seed + 7919 * stream, f.device, asset=asset.key, stage="filter"))
    return f


def study(models, store, prefixes, quality=None, draws=1024, filters=4, paths=4):
    """One row per prefix (all of one tool, in time order). models: fits of the same candidate with other random starts, first the one that is asked about."""
    asset, rows = prefixes[0].query.asset, []
    n = len(models[0].parts.scope.fit)
    miss = float(models[0].parts.process.sigma_u) / math.sqrt(n)  # standard error of the average log rate of n tools
    run = [[forecaster(m.parts, store, draws, quality, asset, a) for a in range(filters)] for m in models]
    moved = [forecaster(models[0].parts, store, draws, quality, asset, 0, d) for d in (-miss, miss)]
    for prefix in prefixes:
        v, first = np.zeros((len(models), filters, paths, len(FIGURES))), None
        for k, (m, fs) in enumerate(zip(models, run)):
            for a, f in enumerate(fs):
                for b in range(paths):
                    v[k, a, b], *rest = once(f, prefix, m.parts.seed + 104729 * b)
                    first = first or rest
        low, high = (once(f, prefix, models[0].parts.seed)[0] for f in moved)
        life, change, wear, rate = first
        parts = {}
        for j, name in enumerate(FIGURES):
            particles, stream = nested(v[0, :, :, j])
            left = (particles ** 2 + stream ** 2 / paths) / filters
            parts[name] = dict(value=float(v[0, :, :, j].mean()), particles=particles, paths=stream, few_tools=float(abs(high[j] - low[j]) / 2),
                               parameters=math.sqrt(max(v[:, :, :, j].mean((1, 2)).var(ddof=1) - left, 0.0)) if len(models) > 1 else None)
        rows.append(dict(query=prefix.query.query_id, exposure=prefix.query.exposure, error_of=parts, life_sd=float(life.std()), life=split(life, wear, rate), change_sd=float(change.std()), change=split(change, wear, rate)))
    return rows


def summary(rows):
    """Means over the queries, for the early, the middle and the late third of the recorded life."""
    out, thirds = {}, np.array_split(np.arange(len(rows)), min(3, len(rows)))
    for name, some in zip(("early", "middle", "late"), thirds):
        pick = [rows[i] for i in some]
        mean = lambda f: (lambda v: float(np.mean(v)) if v else None)([x for x in map(f, pick) if x is not None])
        out[name] = dict(queries=len(pick), life_sd=mean(lambda r: r["life_sd"]), change_sd=mean(lambda r: r["change_sd"]),
                         **{k: {p: mean(lambda r: r[k][p]) for p in pick[0][k]} for k in ("life", "change")},
                         error_of={n: {p: mean(lambda r: r["error_of"][n][p]) for p in pick[0]["error_of"][n]} for n in FIGURES})
    return out
