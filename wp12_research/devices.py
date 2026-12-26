"""Calibration of a photo reading on a device that was never seen (E2, MATWI and Nonastreda).

    log wear = (a + a_device) + (b + b_device) x + t_tool + error
    a_device ~ N(0, shift^2), b_device ~ N(0, scale^2), t_tool ~ N(0, tool^2), error ~ N(0, noise^2 + b^2 var(x))

x: one feature of a photo; var(x): how uncertain that feature is itself, from its roughness along a tool. Everything is linear and normal, so
the reading of a new device with any number of labelled reference tools is one exact conditional distribution. With no reference tool the law of
the devices says how far off a new one may be; every labelled tool narrows it. The spreads are fitted on the source devices by marginal
likelihood under weak priors: three devices say little about how much devices differ, and the priors are part of the answer."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

PRIOR = dict(shift=0.5, scale=0.3, tool=0.25, noise=0.25)  # medians of the spreads before any data, in log wear (scale: per unit of slope)
WIDTH = 0.7  # sd of the logarithm of each spread under its prior
LEVEL, SLOPE = 2.0, 1.0  # sd of the common intercept and slope


@dataclass(frozen=True)
class Photos:
    """Readings of any number of tools and devices."""
    x: np.ndarray  # [n]
    y: np.ndarray  # [n] log wear, nan where unknown
    tool: np.ndarray  # [n]
    device: np.ndarray  # [n]
    var: np.ndarray  # [n] variance of x itself

    def take(self, i):
        return Photos(self.x[i], self.y[i], self.tool[i], self.device[i], self.var[i])


def roughness(x, tool, floor=1e-4):
    """[n] variance of a feature that changes slowly along a tool: half the mean squared step, beyond the steps that wear itself makes, one number per tool.
    x in the order of the photos."""
    out = np.full(len(x), floor)
    for t in np.unique(tool):
        i = np.flatnonzero(tool == t)
        if len(i) > 3:
            second = x[i][2:] - 2 * x[i][1:-1] + x[i][:-2]  # a steady change drops out
            out[i] = max(np.mean(second ** 2) / 6, floor)
    return out


@dataclass(frozen=True)
class Law:
    """Spreads of the hidden effects, around wear in proportion to the feature: start + slope (x - centre)."""
    shift: float
    scale: float
    tool: float
    noise: float
    slope: float = 1.0
    centre: float = 0.0
    start: float = 0.0

    def error(self, var):
        return self.noise ** 2 + self.slope ** 2 * var

    def usual(self, x):
        return self.start + self.slope * (x - self.centre)

    def cov(self, a, b, same=False):
        """Covariance of the readings of photos a and b, written out in full. The code below gives the same numbers from sums per tool."""
        one = np.multiply.outer(a.x - self.centre, b.x - self.centre)
        K = LEVEL ** 2 + SLOPE ** 2 * one + (a.device[:, None] == b.device[None]) * (self.shift ** 2 + self.scale ** 2 * one) + (a.tool[:, None] == b.tool[None]) * self.tool ** 2
        return K + np.diag(self.error(a.var)) if same else K

    def hidden(self, known, devices, tools):
        """(precision, weighted sum, log determinant and square of what is left) of the hidden effects (a, b, shift and scale per device, level
        per tool) given labelled photos."""
        D, T = len(devices), len(tools)
        sd = np.concatenate([[LEVEL, SLOPE], np.full(D, self.shift), np.full(D, self.scale), np.full(T, self.tool)])
        A, g, logs, square = np.diag(1 / np.maximum(sd, 1e-6) ** 2), np.zeros(len(sd)), 2 * np.log(np.maximum(sd, 1e-6)).sum(), 0.0
        for k, t in enumerate(tools):
            i = known.tool == t
            if i.any():
                X, r, e = np.column_stack([np.ones(i.sum()), known.x[i] - self.centre]), known.y[i] - self.usual(known.x[i]), self.error(known.var[i])
                M = self.picks(devices.index(known.device[i][0]), k, D, T)
                A += M.T @ ((X / e[:, None]).T @ X) @ M
                g += M.T @ (X.T @ (r / e))
                logs, square = logs + np.log(e).sum(), square + np.sum(r ** 2 / e)
        return A, g, logs, square

    @staticmethod
    def picks(d, t, D, T):
        """[2, effects] which hidden effects make up the intercept and the slope of one tool on one device."""
        M = np.zeros((2, 2 + 2 * D + T))
        M[0, [0, 2 + d, 2 + 2 * D + t]] = 1
        M[1, [1, 2 + D + d]] = 1
        return M

    def predict(self, known, new):
        """(mean, sd) of the readings of `new` given the labelled photos `known`."""
        devices, tools = sorted({*known.device, *new.device}), sorted({*known.tool, *new.tool})
        A, g, _, _ = self.hidden(known, devices, tools)
        V = np.linalg.inv(A)
        m, mean, var = V @ g, np.zeros(len(new.x)), np.zeros(len(new.x))
        for t in dict.fromkeys(new.tool.tolist()):
            i = new.tool == t
            Z = np.column_stack([np.ones(i.sum()), new.x[i] - self.centre]) @ self.picks(devices.index(new.device[i][0]), tools.index(t), len(devices), len(tools))
            mean[i], var[i] = Z @ m, np.einsum("ij,jk,ik->i", Z, V, Z)
        return self.usual(new.x) + mean, np.sqrt(var + self.error(new.var))


def log_likelihood(law, p):
    A, g, logs, square = law.hidden(p, sorted(set(p.device)), sorted(set(p.tool)))
    return float(-0.5 * (square - g @ np.linalg.solve(A, g) + logs + np.linalg.slogdet(A)[1] + len(p.x) * np.log(2 * np.pi)))


def fit(p, kind="shift and scale", spreads=None):
    """Law from labelled photos of the source devices. kind: none, shift, or shift and scale. spreads: hold these fixed instead."""
    centre, start = float(np.mean(p.x)), float(np.mean(p.y))
    slope = float(np.clip(np.cov(p.x, p.y)[0, 1] / max(np.var(p.x), 1e-6), 0.2, 3.0))
    names = ("shift", "scale", "tool", "noise")
    zero = dict(none=("shift", "scale"), shift=("scale",)).get(kind, ())
    make = lambda v: Law(**{n: 0.0 if n in zero else float(np.exp(a)) for n, a in zip(names, v)}, slope=slope, centre=centre, start=start)
    if spreads is not None:
        return make(np.log([spreads[n] for n in names]))
    prior = np.log([PRIOR[n] for n in names])

    def loss(v):
        try:
            return -log_likelihood(make(v), p) + 0.5 * np.sum(((v - prior) / WIDTH) ** 2)
        except np.linalg.LinAlgError:
            return 1e10
    best = minimize(loss, prior, method="Nelder-Mead", options=dict(maxiter=160, xatol=0.02, fatol=0.05))
    return make(best.x)


def local(p, law):
    """What the reference tools alone say: no source device, a shift and a scale as free as the common ones, spreads of tools and errors from the prior."""
    return replace(law, shift=0.0, scale=0.0, tool=PRIOR["tool"], noise=PRIOR["noise"], start=float(np.mean(p.y)) if len(p.y) else law.start, centre=float(np.mean(p.x)) if len(p.x) else law.centre, slope=1.0)


def scores(mean, sd, p):
    """{tool: (mean log density, mean absolute error, coverage of the 90% interval)} of log wear."""
    z, out = (p.y - mean) / sd, {}
    for t in dict.fromkeys(p.tool.tolist()):
        i = p.tool == t
        out[t] = float(np.mean(-0.5 * z[i] ** 2 - np.log(sd[i]) - 0.5 * np.log(2 * np.pi))), float(np.abs(p.y - mean)[i].mean()), float((np.abs(z[i]) < 1.6449).mean())
    return out


def study(p, source, target, sizes=(0, 1, 2, 4), draws=10, seed=17):
    """Rows of (references, draw, treatment, tool, scores). source, target: tools. The reference sets of a draw are nested; every treatment gets the same ones."""
    at = lambda tools: p.take(np.isin(p.tool, list(tools)))
    laws, base, rows = {k: fit(at(source), k) for k in ("none", "shift", "shift and scale")}, at(source), []
    for k in sizes:
        if len(target) - k < 2:
            continue
        for d in range(1 if k == 0 else draws):
            order = np.random.default_rng([seed, d]).permutation(len(target))
            ref, rest = [target[i] for i in order[:k]], [t for i, t in enumerate(target) if i not in order[:k]]
            new, mine = at(rest), at(ref)
            both = p.take(np.isin(p.tool, [*source, *ref]))
            made = {n: law.predict(both, new) for n, law in laws.items()}
            if k:
                made["local"] = local(mine, laws["none"]).predict(mine, new)
            for n, (m, s) in made.items():
                rows += [dict(references=k, draw=d, treatment=n, tool=t, log_density=a, error=b, covered=c) for t, (a, b, c) in scores(m, s, new).items()]
    return rows, {n: {f: getattr(v, f) for f in ("shift", "scale", "tool", "noise", "slope")} for n, v in laws.items()}


__all__ = ["Law", "Photos", "fit", "local", "log_likelihood", "roughness", "scores", "study"]
