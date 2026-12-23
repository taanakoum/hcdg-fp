"""Probability that the wear limit has not been reached after a further exposure (handbook section 8)."""

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import gammainc

from .dynamics import clock


def _below(g, threshold):
    """Nodes that can still be below the limit, their room to it, and the share of each node that is below.

    A node stands for the wear within half a spacing of it. A node exactly at the limit is therefore half below, with
    a mean room of a quarter spacing; counting it as crossed makes survival converge only linearly in the spacing.
    """
    n = int(np.searchsorted(g.wear, threshold + 1e-9 * g.spacing))
    room, share = threshold - g.wear[:n], np.ones(n)
    if n and room[-1] <= 1e-9 * g.spacing:
        room[-1], share[-1] = g.spacing / 4, 0.5
    return n, room, share


def survival(p, g, process, threshold, s0, horizons):
    """P(remaining life > h) for each h (seconds) from exposure s0 (seconds), given p[rate, wear]. Direct sum."""
    n, room, share = _below(g, threshold)
    da = clock((s0 + np.asarray(horizons, float)) / 1000, process.c) - clock(s0 / 1000, process.c)
    out = []
    for d in da:
        f = np.ones((len(g.rate), len(room))) if d == 0 else gammainc(
            d / process.kappa, room / (process.kappa * g.rate[:, None]))
        out.append(np.sum(p[:, :n] * share * f))
    return np.array(out)


class SurvivalTable:
    """The same quantity by interpolation in transformed exposure, for many queries with one threshold.

    `knots` are square-root spaced, because survival changes fastest just after the query.
    """

    def __init__(self, g, process, threshold, longest_s, knots=120):
        self.process, self.grid = process, g
        self.n, room, share = _below(g, threshold)
        self.d = np.linspace(0, np.sqrt(clock(longest_s / 1000, process.c)), knots) ** 2
        x = room / (process.kappa * g.rate[:, None])
        self.f = np.stack([share * (np.ones_like(x) if d == 0 else gammainc(d / process.kappa, x)) for d in self.d])
        self.f = self.f.reshape(knots, -1)

    def __call__(self, p, s0, horizons):
        d = clock((s0 + np.asarray(horizons, float)) / 1000, self.process.c) - clock(s0 / 1000, self.process.c)
        if d[-1] > self.d[-1]:
            raise ValueError("horizon beyond the table")
        s = np.minimum.accumulate(self.f @ p[:, :self.n].ravel())
        with np.errstate(over="ignore"):  # slopes of probabilities near 1e-300
            return PchipInterpolator(np.sqrt(self.d), s)(np.sqrt(d))

    def with_life(self, p, s0, horizons, log, log_crossed):
        """Belief p[rate, wear] after the evidence on the crossing time that `reweight` applies to the curve.

        That evidence is a factor on the path: L(T) with T the time of crossing. Given wear and rate now, its expected
        value is E[L] = sum over intervals of P(crossing there | wear, rate) L, which is linear in survival. Both
        updates therefore belong to one joint posterior. log, log_crossed: as in `reweight`.
        """
        d = clock((s0 + np.asarray(horizons, float)) / 1000, self.process.c) - clock(s0 / 1000, self.process.c)
        log = np.append(log, log[-1])
        top = max(log.max(), log_crossed)
        step = np.diff(np.exp(log - top), prepend=0.0)  # summation by parts: E[L] = sum of S(h_j) (L_j - L_(j-1))
        knots, at = np.sqrt(self.d), np.sqrt(d)
        i = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
        t = (at - knots[i]) / (knots[i + 1] - knots[i])
        weight = np.bincount(i, step * (1 - t), len(knots)) + np.bincount(i + 1, step * t, len(knots))
        crossed = np.exp(log_crossed - top)
        alive = np.zeros(p.shape[-1])
        alive[:self.n] = self.f[0].reshape(-1, self.n)[0]  # share of a node that is below the limit
        out = p * (1 - alive) * crossed
        out[:, :self.n] += p[:, :self.n] * np.maximum(weight @ self.f, 0).reshape(-1, self.n)
        return out / out.sum()


def summary(horizons, s, quantiles=(0.05, 0.1, 0.5, 0.9, 0.95)):
    """Mean up to the last horizon, quantiles of remaining life, and the mass not resolved by then."""
    h = np.asarray(horizons, float)
    # Survival never rises; an atom at zero is the probability that the limit is already reached.
    crossed = np.maximum.accumulate(1 - s)
    q = [0.0 if u <= crossed[0] else float(np.interp(u, crossed, h)) for u in quantiles]
    return dict(mean=float(np.trapezoid(s, h)), quantiles=dict(zip(quantiles, q)), tail_mass=float(s[-1]),
                crossed_mass=float(crossed[0]))


def reweight(s, log, log_crossed):
    """Survival curve after evidence on the crossing time. log: its log likelihood in each interval between the
    horizons; log_crossed: the same if the limit is already reached. The unresolved tail is treated as the last
    interval."""
    mass = np.maximum(np.append(-np.diff(s), s[-1]), 0)
    log = np.append(log, log[-1])
    top = max(log.max(), log_crossed)
    mass, crossed = mass * np.exp(log - top), max(1 - s[0], 0) * np.exp(log_crossed - top)
    total = mass.sum() + crossed
    return np.cumsum(mass[::-1])[::-1] / total


def log_interval(s_lower, s_upper):
    """log[S(L) - S(U)], the likelihood of a crossing between L and U."""
    with np.errstate(divide="ignore"):
        a, b = np.log(s_lower), np.log(s_upper)
        return a + np.log1p(-np.exp(np.minimum(b - a, 0)))


def log_censored(s_at_censoring):
    """log S(C): no crossing was seen before the record ended."""
    with np.errstate(divide="ignore"):
        return np.log(s_at_censoring)
