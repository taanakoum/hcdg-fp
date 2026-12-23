"""Synthetic tools made from a few real ones (D-122).

A synthetic tool is
    1. a wear curve and a life, drawn from the wear model fitted on the real training tools;
    2. features of all three modalities at every pass: what they are on average at this wear and exposure, plus the
       deviations of one real training tool, used as a whole. Links between modalities and between passes, and passes
       without a recording, therefore stay as they were recorded.
The generator receives nothing but the training tools. Synthetic tools may train a model; they never score one.
"""

from dataclasses import dataclass

import numpy as np

from . import model
from .sensors import tool_weights

FLOOR = 1.0  # percent of the limit, for logarithms
RIDGE = 0.1  # of the average feature curve, in tools


@dataclass(frozen=True)
class Passes:
    """The passes of one tool before the limit."""
    name: str
    exposure: np.ndarray  # in units of the reference life of the fit
    wear: np.ndarray  # percent of the limit
    blocks: tuple  # features, one array [pass, column] per block
    present: tuple  # [pass] per block: the recording exists
    life: float


def wear_curve(rng, theta, intervals, life_limit=20.0):
    """(exposure, wear, life) of a tool drawn from the wear model; None if it outlives life_limit."""
    p = dict(zip(model.NAMES, theta))
    c, kappa = np.exp(p["log c"]), np.exp(p["log kappa"])
    rate = np.exp(p["log rate"] + np.exp(p["log rate_sd"]) * rng.standard_normal())
    start = -1.0
    while not 0 <= start <= model.START_TOP:
        start = np.exp(p["log start"]) + np.exp(p["log start_sd"]) * rng.standard_normal()
    s = np.cumsum(np.tile(intervals, int(np.ceil(life_limit / intervals.sum()))))
    w = start + np.cumsum(rng.gamma(np.diff(np.append(0, s ** c)) / kappa, kappa * rate))
    if w[-1] < model.LIMIT:
        return None
    k = int(np.argmax(w >= model.LIMIT))
    low, before = (w[k - 1], s[k - 1]) if k else (start, 0.0)
    return s[:k], w[:k], float(before + (model.LIMIT - low) / (w[k] - low) * (s[k] - before))


def _basis(exposure, wear):
    x, s = np.log(np.maximum(wear, FLOOR) / 100), np.log(np.maximum(exposure, 1e-3))
    return np.stack([np.ones_like(x), x, s, x ** 2], axis=1)


class Generator:
    def __init__(self, tools, theta):
        """tools: Passes of the training tools. theta: parameters of the wear model fitted on them, [sample, parameter]."""
        self.tools, self.theta, self.curves = tools, theta, []
        for b in range(len(tools[0].blocks)):
            x, z, w = [], [], []
            for t in tools:
                i = t.present[b]
                if i.any():
                    x.append(_basis(t.exposure[i], t.wear[i])), z.append(t.blocks[b][i]), w.append(np.full(i.sum(), 1 / i.sum()))
            if not x:
                self.curves.append(np.zeros((4, tools[0].blocks[b].shape[1])))
                continue
            x, z, w = np.concatenate(x), np.concatenate(z), np.concatenate(w)[:, None]
            self.curves.append(np.linalg.solve((x * w).T @ x + np.diag([1e-9, RIDGE, RIDGE, RIDGE]), (x * w).T @ z))

    def draw(self, rng, name, broken=False):
        """One synthetic tool. broken: features belong to the wear of another moment (negative control)."""
        made = None
        while made is None or len(made[0]) < 3:
            donor = self.tools[rng.integers(len(self.tools))]
            made = wear_curve(rng, self.theta[rng.integers(len(self.theta))], np.diff(np.append(0, donor.exposure)))
        s, w, life = made
        shown = w[rng.permutation(len(w))] if broken else w
        at = np.round((np.arange(len(s)) + 0.5) / len(s) * len(donor.exposure) - 0.5).astype(int)  # the donor's pass at the same share of its record
        blocks, present = [], []
        for z, ok, curve in zip(donor.blocks, donor.present, self.curves):
            v = z[at] + (_basis(s, shown) - _basis(donor.exposure[at], donor.wear[at])) @ curve
            blocks.append(np.where(ok[at][:, None], v, z[at])), present.append(ok[at])
        return Passes(name, s, w, tuple(blocks), tuple(present), life)


def rows(tools, target):
    """(features, target, weight, exposure) of all passes; every tool weighs one. target: "life" or "wear", as logarithm."""
    x = np.concatenate([np.concatenate(t.blocks, axis=1) for t in tools])
    s = np.concatenate([t.exposure for t in tools])
    e = np.log(np.maximum(s, 1e-3))
    y = np.concatenate([np.full(len(t.exposure), np.log(t.life)) if target == "life" else np.log(np.maximum(t.wear, FLOOR)) for t in tools])
    return np.concatenate([x, e[:, None], e[:, None] ** 2], axis=1), y, tool_weights(np.concatenate([np.full(len(t.exposure), i) for i, t in enumerate(tools)])), s


def mixed(rng, tools, target, times=4):
    """C-Mixup (Yao et al., 2022): real passes are blended with partners whose target is similar."""
    x, y, w, s = rows(tools, target)
    i = rng.choice(len(x), times * len(x), p=w / w.sum())
    width = max(0.5 * np.sqrt(np.average((y - np.average(y, weights=w)) ** 2, weights=w)), 1e-3)
    p = w * np.exp(-0.5 * ((y[i, None] - y) / width) ** 2)
    j = (np.cumsum(p / p.sum(axis=1, keepdims=True), axis=1) > rng.random((len(i), 1))).argmax(axis=1)
    a = rng.beta(2, 2, len(i))[:, None]
    return a * x[i] + (1 - a) * x[j], a[:, 0] * y[i] + (1 - a[:, 0]) * y[j], np.full(len(i), 1 / len(i))


def ridge(parts, alphas):
    """Weighted ridge without penalty on the level. parts: [(features, target, weight)]. Returns a function of features -> [penalty, row]."""
    x, y, w = (np.concatenate([p[i] for p in parts]) for i in range(3))
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    mean = np.average(x, axis=0, weights=w)
    sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    sd = np.where(sd > 1e-6, sd, np.inf)
    a, level = (x - mean) / sd, np.average(y, weights=w)
    value, vector = np.linalg.eigh((a * w[:, None]).T @ a)
    beta = vector @ ((vector.T @ (a.T @ (w * (y - level))))[:, None] / (np.maximum(value, 0)[:, None] + alphas))
    return lambda q: (np.clip((q - mean) / sd, -8, 8) @ beta + level).T
