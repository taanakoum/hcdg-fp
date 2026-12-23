"""Wear of tools within one dataset, and the forecast for a new tool (D-084).

    x_ij  = W_i(s_j) + error,  Student-t, scale noise              percent of the limit
    dW_i  ~ Gamma(da / kappa, kappa r_i),  da = d(s^c)             s in units of the reference life
    W_i(0) ~ N(start, start_sd^2), truncated to [0, START_TOP]
    log r_i ~ N(rate + (z_i - z_ref) beta, rate_sd^2)              z: cutting conditions

The 11 parameters of a dataset are handled on the log scale (NAMES). Each tool contributes one table: the likelihood of
its readings for every starting wear and rate on a grid of (c, kappa, noise). Sums over wear, rate and start are exact
on that grid; the parameters are sampled.
"""

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import gammainc

from wp10_hcdg.numerics import Grid, NumericsError, Transition, student_t
from wp10_hcdg.survival import _below, summary

from .data import CONDITIONS, UNIT

NAMES = ("log c", "log kappa", "log noise", "log start", "log start_sd", "log rate", "log rate_sd", *CONDITIONS)
D = len(NAMES)
C, KAPPA, NOISE, START, START_SD, RATE, RATE_SD = range(7)
BETA = slice(7, D)

# Wide starting prior: about a factor of two either way for c and rate, more for the error scales. It is all that the
# comparator "own" knows and the centre of the population of datasets.
PRIOR_MEAN = np.array([0.0, np.log(0.1), np.log(10), np.log(20), np.log(8), np.log(75), np.log(0.4), 0, 0, 0, 0])
PRIOR_SD = np.array([0.35, 1.0, 0.7, 0.7, 0.7, 0.4, 0.6, 0.7, 0.7, 0.7, 1.0])

NU, LIMIT, START_TOP = 5.0, 100.0, 98.0
CS = np.geomspace(0.5, 2.6, 9)
KAPPAS = np.geomspace(0.004, 1.6, 7)
NOISES = np.geomspace(2, 45, 8)
RATES = np.geomspace(4, 4000, 48)
KNOTS = np.concatenate([[0], np.geomspace(1e-4, 1, 240)])  # of the longest transformed exposure
HORIZONS = np.concatenate([[0], np.geomspace(0.005, 20, 160)])  # in units of the reference life


CACHE = Path(__file__).resolve().parents[1] / "artifacts/cache/fleet"


def _stored(key, make):
    """Array from disk, shared read-only between processes. key: everything the array depends on."""
    grids = [x.tobytes() for x in (CS, KAPPAS, NOISES, RATES, KNOTS)]
    name = hashlib.sha256(repr((1, key, NU, LIMIT, START_TOP, grids)).encode()).hexdigest()[:24]
    path = CACHE / f"{name}.npy"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        own = path.with_suffix(f".{os.getpid()}.npy")
        np.save(own, make())
        try:
            os.replace(own, path)
        except PermissionError:  # another process has just stored the same array and holds it open
            own.unlink()
    return np.load(path, mmap_mode="r")


def grid(spacing=2.0):
    return Grid(spacing, 260.0, tuple(RATES))


def _start_nodes(g):
    return g.wear[g.wear <= START_TOP]


def _steps(exposure, c, kappa, g):
    a = np.concatenate([[0.0], np.asarray(exposure, float)]) ** c
    return [Transition(d / kappa, kappa, g) for d in np.diff(a)]


@dataclass(frozen=True)
class Table:
    """Likelihood of one tool's readings: like[cell, start, rate] times exp(log[cell])."""
    tool: object
    like: np.ndarray
    log: np.ndarray


def _make_table(s, y, spacing):
    g = grid(spacing)
    n = len(_start_nodes(g))
    error = np.stack([[np.exp(student_t(w - g.wear, q, NU)) for w in y] for q in NOISES])  # [noise, reading, wear]
    out = np.zeros((len(CS) * len(KAPPAS) * len(NOISES), n + 1, len(RATES)), np.float32)  # last start row: the log scale
    for i, (c, kappa) in enumerate((c, k) for c in CS for k in KAPPAS):
        b, lg = np.ones((len(NOISES), len(g.rate), len(g.wear))), np.zeros(len(NOISES))
        for j, step in reversed(list(enumerate(_steps(s, c, kappa, g)))):
            b = step.backward(b * error[:, j, None])
            top = b.max(axis=(1, 2))
            b, lg = b / top[:, None, None], lg + np.log(top)
        cells = slice(i * len(NOISES), (i + 1) * len(NOISES))
        out[cells, :n] = b[:, :, :n].transpose(0, 2, 1)
        out[cells, n] = lg[:, None]
    return out


@lru_cache(maxsize=64)
def _load_table(dataset, exposure, wear, spacing):
    s = np.array(exposure) / UNIT[dataset]
    a = _stored(("table", exposure, wear, UNIT[dataset], spacing), lambda: _make_table(s, wear, spacing))
    return a[:, :-1], np.array(a[:, -1, 0], float)


def table(tool, spacing=2.0):
    """Table over readings up to the endpoint."""
    t = tool.until_endpoint()
    return Table(t, *_load_table(t.dataset, t.exposure, t.wear, spacing))


def _to_grid(theta, dataset, life):
    """Parameters in units of the reference life -> (cell, log rate) in the table's exposure unit."""
    ratio = np.log(life / UNIT[dataset])
    c = np.exp(theta[:, C])
    kappa, rate = theta[:, KAPPA] + c * ratio, theta[:, RATE] - c * ratio
    near = lambda x, nodes: np.abs(x[:, None] - np.log(nodes)).argmin(axis=1)
    cell = (near(theta[:, C], CS) * len(KAPPAS) + near(kappa, KAPPAS)) * len(NOISES) + near(theta[:, NOISE], NOISES)
    return cell, rate


def _densities(theta, rate, shift, g):
    """Starting wear [particle, start] and rate [particle, rate] probabilities of a new tool."""
    w = _start_nodes(g)
    a = -0.5 * ((w - np.exp(theta[:, START, None])) / np.exp(theta[:, START_SD, None])) ** 2
    b = -0.5 * ((np.log(g.rate) - (rate + theta[:, BETA] @ shift)[:, None]) / np.exp(theta[:, RATE_SD, None])) ** 2
    out = []
    for v in (a, b):
        v = np.exp(v - v.max(axis=1, keepdims=True))
        out.append((v / v.sum(axis=1, keepdims=True)).astype(np.float32))
    return out


def log_likelihood(theta, tables, life, z_ref, spacing=2.0):
    """log p(readings of all tools | parameters) for each row of theta."""
    g, total = grid(spacing), np.zeros(len(theta))
    cell, rate = _to_grid(theta, tables[0].tool.dataset, life)
    for t in tables:
        a, b = _densities(theta, rate, np.array(t.tool.x) - z_ref, g)
        v = np.matmul(np.matmul(a[:, None], t.like[cell]), b[:, :, None])[:, 0, 0]
        total += np.log(np.maximum(v, 1e-30)) + t.log[cell]
    return total


class Wide:
    """The starting prior."""

    def sample(self, rng, n):
        return PRIOR_MEAN + PRIOR_SD * rng.standard_normal((n, D))

    def log(self, theta):
        return -0.5 * (((theta - PRIOR_MEAN) / PRIOR_SD) ** 2).sum(axis=1)


def reference(tools):
    """Unit of exposure and centre of the conditions, from the reference tools only."""
    lives = [t.endpoint for t in tools if t.endpoint is not None]
    return float(np.median(lives)), np.mean([t.x for t in tools], axis=0)


def fit(tools, prior, rng, n=1000, moves=4, spacing=2.0):
    """Particles from p(parameters | tools): tempered from the prior, resampled, moved by random-walk steps."""
    life, z_ref = reference(tools)
    tables = [table(t, spacing) for t in tools]
    theta = prior.sample(rng, n)
    like, lp, power, log = log_likelihood(theta, tables, life, z_ref, spacing), prior.log(theta), 0.0, []
    while power < 1:
        def size(p):
            w = np.exp((p - power) * (like - like.max()))
            return w.sum() ** 2 / (w ** 2).sum()
        low, high = power, 1.0
        if size(1.0) < 0.5 * n:
            for _ in range(30):
                mid = (low + high) / 2
                low, high = (mid, high) if size(mid) > 0.5 * n else (low, mid)
            high = max(low, power + 1e-6)
        w = np.exp((high - power) * (like - like.max()))
        power = high
        i = np.searchsorted(np.cumsum(w) / w.sum(), (rng.random() + np.arange(n)) / n).clip(max=n - 1)
        theta, like, lp = theta[i], like[i], lp[i]
        root = np.linalg.cholesky(np.cov(theta.T) + 1e-6 * np.eye(D))
        for m in range(moves):
            step = (2.38 / np.sqrt(D)) * (1.0 if m % 2 else 0.4)
            new = theta + step * rng.standard_normal((n, D)) @ root.T
            new_like, new_lp = log_likelihood(new, tables, life, z_ref, spacing), prior.log(new)
            ok = np.log(rng.random(n)) < power * (new_like - like) + new_lp - lp
            theta[ok], like[ok], lp[ok] = new[ok], new_like[ok], new_lp[ok]
            log.append(ok.mean())
    return dict(theta=theta, life=life, z_ref=z_ref, accepted=float(np.mean(log)), stages=len(log) // moves)


@lru_cache(maxsize=len(CS) * len(KAPPAS))
def _alive(c, kappa, spacing):
    """Probability of still being below the limit after further transformed exposure, for each [knot, rate, wear]."""
    g = grid(spacing)
    n, room, share = _below(g, LIMIT)
    d = KNOTS * 60 ** c

    def make():
        x = room / (kappa * g.rate[:, None])
        f = np.stack([share * (np.ones_like(x) if v == 0 else gammainc(v / kappa, x)) for v in d])
        return f.reshape(len(d), -1).astype(np.float32)
    return n, d, _stored(("alive", c, kappa, spacing), make)


def survival(p, c, kappa, s0, horizons, spacing=2.0, alive=None):
    """P(limit not reached by s0 + h) for the unnormalised belief p[rate, wear]. alive: the table of this process, if at hand."""
    n, d, f = _alive(c, kappa, spacing) if alive is None else alive
    curve = np.minimum.accumulate(f @ p[:, :n].ravel())
    a = np.minimum((s0 + horizons) ** c - s0 ** c, d[-1])
    x = np.log(np.maximum(d, d[1] / 10))
    return np.interp(np.log(np.maximum(a, d[1] / 10)), x, curve)


def forecast(tool, fits, exposure=None, wear=None, spacing=2.0, particles=250):
    """Forecasts for a new tool after each of its readings, one list per fit.

    Each fit gives a mixture of starting beliefs over (cell, start, rate). A cell's belief is filtered once, unnormalised,
    so that its evidence weighs it against the other cells.
    """
    g = grid(spacing)
    unit = UNIT[tool.dataset]
    s = np.asarray(tool.exposure if exposure is None else exposure, float) / unit
    y = tool.wear if wear is None else wear
    n0, active = len(_start_nodes(g)), {}
    for f, r in enumerate(fits):
        theta = r["theta"][np.linspace(0, len(r["theta"]) - 1, min(particles, len(r["theta"]))).astype(int)]
        cell, rate = _to_grid(theta, tool.dataset, r["life"])
        a, b = _densities(theta, rate, np.array(tool.x) - r["z_ref"], g)
        for k in np.unique(cell):
            i = cell == k
            p = np.zeros((len(g.rate), len(g.wear)))
            p[:, :n0] = np.einsum("nr,nw->rw", b[i], a[i], dtype=float) / len(theta)
            active.setdefault(divmod(int(k), len(NOISES)), []).append((f, p))
    horizons = np.outer([r["life"] / unit for r in fits], HORIZONS)  # each fit in its own unit
    by_process = {}
    for (process, noise), v in active.items():
        by_process.setdefault(process, []).extend((noise, f, p) for f, p in v)
    total = np.zeros((len(by_process), len(fits), len(s), len(HORIZONS)))
    scale = np.zeros((len(by_process), len(fits), len(s)))
    log = np.zeros((len(by_process), len(s)))  # each process keeps its own scale, so long histories stay within float range
    for i, (process, v) in enumerate(by_process.items()):
        c, kappa = CS[process // len(KAPPAS)], KAPPAS[process % len(KAPPAS)]
        p, noise, owner = np.stack([x[2] for x in v]), np.array([x[0] for x in v]), np.array([x[1] for x in v])
        for j, step in enumerate(_steps(s, c, kappa, g)):
            p = step.forward(p)
            p = p * np.exp(student_t(y[j] - g.wear, NOISES[noise][:, None], NU))[:, None]
            top = p.max()
            if not top > 0:
                raise NumericsError("a reading has no support under the model")
            p, log[i, j:] = p / top, log[i, j:] + np.log(top)
            for f in np.unique(owner):
                q = p[owner == f].sum(axis=0)
                scale[i, f, j] = q.sum()
                total[i, f, j] = survival(q, c, kappa, s[j], horizons[f], spacing)
    with np.errstate(divide="ignore"):
        log = np.log(scale) + log[:, None]  # [process, fit, reading]
    weight = np.exp(log - log.max(axis=0))
    total = (weight[..., None] * total / np.maximum(scale, 1e-300)[..., None]).sum(axis=0)
    scale = weight.sum(axis=0)
    out = []
    for f in range(len(fits)):
        rows = [summary(horizons[f] * unit, np.minimum.accumulate(np.clip(total[f, j] / scale[f, j], 0, 1)))
                for j in range(len(s))]
        out.append(rows)
    return out
