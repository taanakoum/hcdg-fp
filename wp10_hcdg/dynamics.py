"""Wear as a Gamma process with a tool-specific rate, and its prior fitted on raw training grades (section 4).

    log r_i ~ N(mu, sigma^2)            one static rate per tool
    dW      ~ Gamma(da / kappa, kappa r_i),  da = s_k^c - s_(k-1)^c,  s in kiloseconds
    y_k     = W_k + error                    Student-t

Given c, kappa and the grade noise, each training tool contributes one table: the likelihood of its grades for every
initial wear and rate. The prior is then an exact sum over a hyperparameter grid. A fold adds up the tables of its own
fit tools, so no table mixes tools and nothing is fitted twice.
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .numerics import Grid, Transition, student_t

S_REF = 2.5  # ks; only places the rate grid, which spans 8 to 512 um of expected wear by then
NU = 5.0
W0_TOP = 120.0  # um; an unused tool cannot start higher, at least 6 SD above every prior mean


@dataclass(frozen=True)
class Process:
    c: float = 1.0  # exponent of the exposure clock
    kappa: float = 0.1  # process dispersion
    noise: float = 8.0  # scale of the raw grade error, um


def clock(s, c):
    """Transformed exposure. s in kiloseconds."""
    return np.asarray(s, float) ** c


def grid(c, spacing=0.5, top=400.0, rates=49):
    return Grid(spacing, top, tuple(np.geomspace(8, 512, rates) / clock(S_REF, c)))


def transitions(exposure_s, process, g):
    """Steps between consecutive exposures, starting from an unused tool. exposure_s: increasing seconds."""
    a = clock(np.concatenate([[0.0], np.asarray(exposure_s, float)]) / 1000, process.c)
    return [Transition(d / process.kappa, process.kappa, g) for d in np.diff(a)]


def grade_table(grades, steps, process, g):
    """log p(all grades | initial wear, rate) as [wear, rate]. grades: raw um, None where absent."""
    b = np.ones((len(g.rate), len(g.wear)))
    log = 0.0
    for y, step in zip(reversed(grades), reversed(steps)):
        if y is not None:
            b = b * np.exp(student_t(y - g.wear, process.noise, NU))
        b = step.backward(b)
        top = b.max()
        b, log = b / top, log + np.log(top)
    with np.errstate(divide="ignore"):
        return np.log(b.T) + log


def grade_tables(grades, exposure_s, c, kappas, noises, g):
    """{(kappa, noise): grade_table}, sharing the transitions between noise values."""
    out = {}
    for kappa in kappas:
        steps = transitions(exposure_s, Process(c, kappa), g)
        out |= {(kappa, n): grade_table(grades, steps, Process(c, kappa, n), g) for n in noises}
    return out


@dataclass(frozen=True)
class Hyper:
    """Hyperparameter grid with weakly informative half-normal priors on the two spreads."""
    w0_mean: tuple = tuple(np.arange(0.0, 41.0, 4.0))
    w0_sd: tuple = (2.0, 4.0, 8.0, 12.0)
    rate_median: tuple = tuple(np.geomspace(20, 320, 33))  # expected wear by S_REF
    rate_sd: tuple = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.55, 0.75, 1.0)
    w0_sd_scale: float = 8.0
    rate_sd_scale: float = 0.5


@dataclass
class Prior:
    """Joint prior of initial wear and rate for a tool that has not been seen."""
    p: np.ndarray  # [rate, wear]
    log_evidence: float
    summary: dict = field(default_factory=dict)


def _normal(x, mean, sd):
    d = np.exp(-0.5 * ((x[:, None] - mean) / sd) ** 2)
    return d / d.sum(axis=0)


@lru_cache(maxsize=4)
def _populations(c, g, hyper):
    """Initial-wear and log-rate densities on the grid for every hyperparameter, with their log prior weights."""
    m, s = (x.ravel() for x in np.meshgrid(hyper.w0_mean, hyper.w0_sd, indexing="ij"))
    start = g.wear[g.wear <= W0_TOP]
    pw = _normal(start, m, s)  # [wear, h]; support starts at zero, so this is the truncated normal
    lw = -0.5 * (s / hyper.w0_sd_scale) ** 2 + np.log(np.gradient(np.array(hyper.w0_sd)))[
        np.searchsorted(hyper.w0_sd, s)]
    r, t = (x.ravel() for x in np.meshgrid(np.log(hyper.rate_median), hyper.rate_sd, indexing="ij"))
    pr = _normal(np.log(g.rate * clock(S_REF, c)), r, t)  # [rate, h]
    lr = -0.5 * (t / hyper.rate_sd_scale) ** 2 + np.log(np.gradient(np.array(hyper.rate_sd)))[
        np.searchsorted(hyper.rate_sd, t)]
    return (m, s, pw, lw - np.logaddexp.reduce(lw)), (r, t, pr, lr - np.logaddexp.reduce(lr))


def fit_prior(tables, process, g, hyper=Hyper()):
    """Average the population prior over its hyperparameters given the fit tools' tables ([wear, rate] logs)."""
    (m, s, pw, lw), (r, t, pr, lr) = _populations(process.c, g, hyper)
    n = len(pw)
    total = lw[:, None] + lr[None, :]
    for table in tables:
        table = table[:n]
        top = table.max()
        with np.errstate(divide="ignore"):
            total = total + np.log(pw.T @ np.exp(table - top) @ pr) + top
    evidence = np.logaddexp.reduce(total, axis=None)
    post = np.exp(total - evidence)
    p = np.zeros((len(g.rate), len(g.wear)))
    p[:, :n] = pr @ post.T @ pw.T
    return Prior(p / p.sum(), float(evidence), dict(
        w0_mean=float(post.sum(1) @ m), w0_sd=float(post.sum(1) @ s),
        rate_median=float(np.exp(post.sum(0) @ r)), rate_sd=float(post.sum(0) @ t)))


def simulate(rng, exposure_s, process, w0, rate):
    """Latent wear at each exposure for one tool."""
    a = clock(np.concatenate([[0.0], np.asarray(exposure_s, float)]) / 1000, process.c)
    return w0 + np.cumsum(rng.gamma(np.diff(a) / process.kappa, process.kappa * rate))
