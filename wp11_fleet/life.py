"""Remaining life of a new tool from sensor readings of its wear (D-105).

The wear model and its reference tools are those of step 11. Measured wear of the new tool is replaced by what the
sensors say:

    log z = level + slope log W + (persistent error of this tool) + error,   error ~ Student-t(5)

The error law comes from tools that the reader had not seen. Levels belong to a dataset; slope, scale, spread between
tools and repetition are pooled over all tools, because a new dataset has too few.
"""

from dataclasses import asdict, dataclass

import numpy as np

from wp10_hcdg.calibration import NODES, SCALES, WEIGHTS
from wp10_hcdg.numerics import NumericsError, student_t
from wp10_hcdg.survival import summary

from . import model
from .data import LIMIT_UM, UNIT

LOWEST = 1.0  # percent of the limit; the logarithm needs a floor


@dataclass(frozen=True)
class ReadingError:
    level: float
    slope: float
    scale: float  # Student-t scale within a tool, log units
    shift_sd: float  # persistent error of a new tool, with the uncertainty of the level
    repeat: float
    tools: int  # labelled tools of the target dataset

    def record(self):
        return asdict(self)


def calibrate(z, y, tool, dataset, target, foreign=None):
    """z: left-out readings in log um, y: graded wear in um; rows in the order of the passes within each tool.

    foreign: weight of all tools of the other datasets together, in tools of the target dataset (D-120). None: every tool weighs one.
    """
    z, x, names = np.asarray(z), np.log(np.asarray(y)), list(dict.fromkeys(tool))
    index = [np.flatnonzero(tool == t) for t in names]
    group = np.array([dataset[i[0]] for i in index])
    others = max(int((group != target).sum()), 1)
    v = np.where(group == target, 1.0, 1.0 if foreign is None else foreign / others)
    dz, dx = np.concatenate([z[i] - z[i].mean() for i in index]), np.concatenate([x[i] - x[i].mean() for i in index])
    w = np.concatenate([np.full(len(i), u / len(i)) for i, u in zip(index, v)])
    slope = float((w * dz * dx).sum() / max((w * dx * dx).sum(), 1e-12))
    level = np.array([(z[i] - slope * x[i]).mean() for i in index])
    centre = {g: level[group == g].mean() for g in set(group)}
    free = sum(v[group == g].sum() - v[group == g][0] for g in centre)
    spread = sum((v * (level - centre[g]) ** 2)[group == g].sum() for g in centre) / max(free, 1e-12 if foreign else 1)
    k = int((group == target).sum())
    e = dz - slope * dx
    scales = SCALES / 100
    scale = float(scales[np.argmax([(w * student_t(e, s)).sum() for s in scales])])
    parts = np.split(e, np.cumsum([len(i) for i in index])[:-1])
    r = [((q[1:] * q[:-1]).sum() / (q ** 2).sum(), u) for q, u in zip(parts, v) if len(q) > 3 and q.std() > 0]
    repeat = sum(q * u for q, u in r) / sum(u for _, u in r) if r else 0.0
    return ReadingError(float(centre[target]), slope, scale, float(np.sqrt(spread * (1 + 1 / k))), float(np.clip(repeat, 0, 0.95)), k)


def evidence(err, z, dataset, wear):
    """log p(reading | wear) as [persistent error, reading, wear]. NaN readings say nothing. wear: percent of the limit."""
    x = np.log(np.maximum(wear, LOWEST) * LIMIT_UM[dataset] / 100)
    mean = err.level + err.slope * x + (NODES * err.shift_sd)[:, None]
    z = np.asarray(z, float)
    power = (1 - err.repeat) / (1 + err.repeat)
    out = power * student_t(np.nan_to_num(z)[None, :, None] - mean[:, None], err.scale)
    out[:, np.isnan(z)] = 0
    return out


def forecast(tool, fits, exposure, evidences, spacing=2.0, particles=250):
    """One list of forecasts per (fit, evidence) pair, after each reading. evidences: arrays from `evidence`, or None."""
    g = model.grid(spacing)
    unit, s = UNIT[tool.dataset], np.asarray(exposure, float) / UNIT[tool.dataset]
    start, n0 = {}, len(model._start_nodes(g))
    for f, r in enumerate(fits):
        theta = r["theta"][np.linspace(0, len(r["theta"]) - 1, min(particles, len(r["theta"]))).astype(int)]
        cell, rate = model._to_grid(theta, tool.dataset, r["life"])
        a, b = model._densities(theta, rate, np.array(tool.x) - r["z_ref"], g)
        process = cell // len(model.NOISES)  # the error of measured wear plays no part here
        for k in np.unique(process):
            i = process == k
            p = np.zeros((len(g.rate), len(g.wear)))
            p[:, :n0] = np.einsum("nr,nw->rw", b[i], a[i], dtype=float) / len(theta)
            start.setdefault(int(k), {})[f] = p
    scenarios = [(f, q) for f, e in enumerate(evidences) for q in range(1 if e is None else len(NODES))]
    prior = np.array([1.0 if evidences[f] is None else WEIGHTS[q] for f, q in scenarios])
    like = np.stack([np.zeros((len(s), len(g.wear))) if evidences[f] is None else evidences[f][q] for f, q in scenarios])  # [scenario, reading, wear]
    owner = np.array([f for f, _ in scenarios])
    horizons = np.outer([r["life"] / unit for r in fits], model.HORIZONS)
    shape = (len(start), len(fits), len(s))
    total, scale, log = np.zeros((*shape, len(model.HORIZONS))), np.zeros(shape), np.full(shape, -np.inf)
    for i, (process, own) in enumerate(start.items()):
        c, kappa = model.CS[process // len(model.KAPPAS)], model.KAPPAS[process % len(model.KAPPAS)]
        n, knots, f = model._alive(c, kappa, spacing)
        alive = n, knots, np.array(f, float)  # converted once instead of at every step
        use = np.isin(owner, list(own))
        who, l = owner[use], like[use]
        p, lg = np.stack([own[f] for f in who]) * prior[use][:, None, None], np.zeros(len(fits))
        for j, step in enumerate(model._steps(s, c, kappa, g)):
            p = step.forward(p)
            for f in np.unique(who):  # one scale per fit
                m = who == f
                t = l[m, j].max()
                p[m] *= np.exp(l[m, j] - t)[:, None]
                peak = p[m].max()
                if not peak > 0:
                    raise NumericsError("the readings have no support under the model")
                p[m] /= peak
                lg[f] += t + np.log(peak)
                q = p[m].sum(axis=0)
                scale[i, f, j], log[i, f, j] = q.sum(), lg[f] + np.log(q.sum())
                total[i, f, j] = model.survival(q, c, kappa, s[j], horizons[f], spacing, alive) / q.sum()
    weight = np.exp(log - log.max(axis=0))
    left = (weight[..., None] * total).sum(axis=0) / weight.sum(axis=0)[..., None]
    return [[summary(horizons[f] * unit, np.minimum.accumulate(np.clip(left[f, j], 0, 1))) for j in range(len(s))] for f in range(len(fits))]
