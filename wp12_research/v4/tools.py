"""The training side of a set of tools: releases and readings beside the targets that only the trainer sees (V4, I.1 and II.6).

    real       the training tools of one scope, with the cross-fitted readings of the frozen reader
    imagined   made-up lives for the recovery stage: wear from the fitted physical process of V3.1, on the clock of a training tool, read with
               the errors that the reader makes on tools it has not seen. Their paths are known; they are never called measured.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy import stats

from .. import progression_targets as pt

HORIZONS = np.array([0.2, 0.4, 0.8])  # ks


@dataclass
class Tools:
    names: list
    events: list
    proxies: list
    wear: list  # um at every pass, as graded
    targets: list  # progression_targets.Targets
    passage: np.ndarray  # [T, 3]: (earliest, latest) ks at which the wear can have reached the limit, and 1; or (last ks clearly below it, same, 0)
    imagined: bool = False
    paths: list = None  # imagined tools only: true wear at every position
    states: list = None  # imagined tools only: the state of the physical process at every position, one row per tool

    def grades(self, t):
        return {int(g): float(v) for g, v in zip(self.events[t].passes, self.wear[t]) if np.isfinite(v)}

    def supported(self, t):
        """Passes from which at least one horizon can be judged."""
        return np.flatnonzero((self.targets[t].index >= 0).any(1))


def select(e, p, i):
    """The readings i of one tool, in the order that the compiler gives them."""
    i = np.asarray(i, int)
    i = i[np.lexsort((e.src[i], e.release[i], e.at[i]))]
    cut = {k: tuple(getattr(e, k)[j] for j in i) for k in ("ids", "digests")}
    return replace(e, **cut, **{k: getattr(e, k)[i] for k in ("src", "begin", "at", "release", "place", "wall", "meta")}), p.take(i), i


def waiting(e, g):
    """Whether a reading made before position g has not arrived when the forecast of g is made."""
    return bool(((e.at < g) & (e.release > e.end_release[g])).any())


def disturbed(e, p, rng, share):
    """One view of a tool for training (V3.1, 4.2): as it is, or with readings deleted, a source out for a while, late, or with a wrong level.
    The history encoder sees the same view, so nothing that was taken away can come back through it. Returns (events, proxies, kept rows)."""
    every = np.arange(len(e.ids))
    if not len(every) or rng.random() >= share:
        return e, p, every
    kind, k = rng.choice(4, p=(0.4, 0.3, 0.2, 0.1)), rng.choice(np.unique(e.src))
    a, n = int(rng.integers(1, len(e.s))), int(rng.choice((1, 3, 5)))
    block = (e.src == k) & (e.at >= a) & (e.at < a + n)
    if kind == 0:
        return select(e, p, every[rng.random(len(every)) > 0.3])
    if kind == 1:
        return select(e, p, every[~block])
    if kind == 2:  # these recordings reach the forecaster n passes later and stay dated where they were made
        due = np.minimum(np.searchsorted(e.passes, e.at) + n, len(e.passes) - 1)
        return select(replace(e, release=np.where(block, np.maximum(e.release, e.end_release[e.passes[due]]), e.release)), p, every)
    z = p.z.copy()
    z[int(rng.choice(every)), 0] += rng.normal(0, 15)
    return e, replace(p, z=z), every


def brackets(events, wear, limit, sigma, nu=5.0, sure=0.9):
    """[T, 3]: where the readings themselves put the first passage. Wear never falls, so a reading clearly below the limit says that the passage came
    later, one clearly above it that it came before. Clearly: by more than the `sure` quantile of the reading error. No model of the wear takes
    part. A tool without a reading clearly above is censored at its last one clearly below; what the readings leave open stays open."""
    q, out = stats.t.ppf(sure, nu) * sigma, np.zeros((len(events), 3))
    for t, (e, w) in enumerate(zip(events, wear)):
        s, w = e.s[e.passes], np.asarray(w, float)
        with np.errstate(invalid="ignore"):
            below, above = np.flatnonzero(w <= limit - q), np.flatnonzero(w >= limit + q)
        above = above[above > below[-1]] if len(below) else above  # a reading above with one below behind it was an error of the reading
        low = s[below[-1]] if len(below) else e.s[0]
        out[t] = (low, max(s[above[0]], low + 0.01), 1) if len(above) else (low, low, 0)
    return out


def passages(events, W, limit):
    """[T, 3] from reference trajectories W[t] [M, position]: the middle 80 % of the first passage under the process of V3.1. IMPUTED by a model, never
    observed: the arm `imputed_event` learns from it to show what the choice of the target does. The registered smoothed endpoint is another
    quantity and takes no part (V4, II.6)."""
    out = np.zeros((len(events), 3))
    for t, e in enumerate(events):
        w = np.asarray(W[t])[:, :len(e.s)]
        hit = w >= limit
        at = np.full(len(w), np.inf)
        for m in np.flatnonzero(hit.any(1)):
            g = int(hit[m].argmax())
            at[m] = e.s[0] if g == 0 else np.interp(limit, w[m, g - 1:g + 1], e.s[g - 1:g + 1])
        low, high = np.quantile(at, 0.1, method="lower"), np.quantile(at, 0.9, method="higher")
        low = min(low, e.s[-1])
        out[t] = (low, max(high, low + 0.01), 1) if np.isfinite(high) else (low, low, 0)
    return out


def real(data, process, seed, target="readings"):
    """Tools of a TrainingData whose reader is fitted. target: `readings` takes the interval of the passage from the wear readings, `imputed` from the
    physical process of V3.1."""
    from ..observations import Proxies
    from ..train import reference_paths
    rd = data.fitted_reader
    prox = [Proxies(rd["z"][e.asset], rd["sd"][e.asset], rd["vector"][e.asset]) for e in data.events]
    if target == "readings":
        passage = brackets(data.events, data.wear, data.limit, data.sigma)
    elif target == "imputed":
        passage = passages(data.events, [w.numpy() for w in reference_paths(data, process, data.sigma, seed, 256)[0]], data.limit)
    else:
        raise ValueError(f"unknown target of the event term: {target!r}")
    return Tools([a.key for a in data.assets], list(data.events), prox, [np.asarray(w, float) for w in data.wear], list(data.targets), passage)


def residuals(tools, t, baseline):
    """[E, 3] um: what every reading of tool t should say of the changes to come beyond what any tool shows at this wear and exposure, given
    the reader's own level and never the graded one; nan where no later reading is in the window."""
    e, p, T = tools.events[t], tools.proxies[t], tools.targets[t]
    k = np.searchsorted(e.passes, e.at)
    usual = baseline(p.z[:, 0], e.s[e.at])
    return T.change[k] - usual * T.gap[k] / 1000 / HORIZONS


@dataclass
class Errors:
    """z = a + b * truth + error, per source and number, on readings of tools that the reader had not seen; the errors stay with their tool."""
    line: dict  # (source, number) -> (a, b)
    left: list  # per tool [E, 4]

    @staticmethod
    def of(tools, baseline, fit_on=None):
        """fit_on: numbers of the tools that the lines may be fitted on; the others keep their distance from these lines."""
        truth, use = [], range(len(tools.events)) if fit_on is None else fit_on
        for t, e in enumerate(tools.events):
            r = residuals(tools, t, baseline) / (tools.targets[t].gap[np.searchsorted(e.passes, e.at)] / 1000 / HORIZONS)
            truth.append(np.concatenate([tools.wear[t][np.searchsorted(e.passes, e.at)][:, None], r], 1))
        line, left = {}, [np.full_like(p.z, np.nan) for p in tools.proxies]
        for k in np.unique(np.concatenate([e.src for e in tools.events])):
            for j in range(4):
                x, z = (np.concatenate([a[t][tools.events[t].src == k, j] for t in use]) for a in (truth, [p.z for p in tools.proxies]))
                ok = np.isfinite(x) & np.isfinite(z)
                b, a = np.polyfit(x[ok], z[ok], 1) if ok.sum() > 10 and np.ptp(x[ok]) > 0 else (0.0, float(np.nanmean(z)) if np.isfinite(z).any() else 0.0)
                line[int(k), j] = float(a), float(b)
                for t, e in enumerate(tools.events):
                    i = np.flatnonzero(e.src == k)
                    left[t][i, j] = tools.proxies[t].z[i, j] - a - b * truth[t][i, j]
                    known = i[np.isfinite(left[t][i, j])]
                    gone = i[~np.isfinite(left[t][i, j]) & np.isfinite(tools.proxies[t].z[i, j])]
                    left[t][gone, j] = left[t][known[np.arange(len(gone)) % len(known)], j] if len(known) else 0.0
        return Errors(line, left)


@torch.no_grad()
def imagined(tools, errors, process, baseline, sigma, limit, noise, longest=0.05):
    """As many made-up tools as there are, one on the clock of each. noise names the draw; another name gives other lives."""
    T, G = len(tools.events), max(len(e.s) for e in tools.events)
    s = torch.as_tensor(np.stack([np.concatenate([e.s, np.full(G - len(e.s), e.s[-1])]) for e in tools.events]))
    x = process.initial(noise.at(what="w0").uniform((T, 1)), process.sigma_u * noise.at(what="u").normal((T, 1)))
    W, R, states = [x.W[:, 0]], [process.rate(x.u, x.drive)[:, 0]], [x]
    for g in range(1, G):
        d = (s[:, g] - s[:, g - 1])[:, None]
        n = max(1, int(np.ceil(float(d.max()) / longest - 1e-9)))
        for j in range(n):
            x = process.step(x, s[:, g - 1:g] + j * d / n, d / n, noise.at(position=g, step=j))
        W.append(x.W[:, 0])
        R.append(process.rate(x.u, x.drive)[:, 0])
        states.append(x)
    W, R = torch.stack(W, 1).numpy(), torch.stack(R, 1).numpy()
    grade = noise.at(what="grade")
    e5 = (grade.normal((T, G)) / torch.sqrt(grade.gamma(torch.full((T, G), 2.5, dtype=torch.float64)) / 2.5)).numpy()
    out = Tools([f"imagined/{t}" for t in range(T)], tools.events, [], [], [], np.zeros((T, 3)), True, [W[t, :len(e.s)] for t, e in enumerate(tools.events)], states)
    for t, e in enumerate(tools.events):
        w = W[t, :len(e.s)]
        truth = np.concatenate([w[e.at][:, None], R[t, e.at][:, None] * HORIZONS - baseline(w[e.at], e.s[e.at])], 1)
        line = np.array([[errors.line[int(k), j] for j in range(4)] for k in e.src]).reshape(-1, 4, 2)
        out.proxies.append(replace(tools.proxies[t], z=np.where(np.isfinite(tools.proxies[t].z), line[..., 0] + line[..., 1] * truth + errors.left[t], np.nan)))
        out.wear.append(w[e.passes] + sigma * e5[t, e.passes])
        out.targets.append(pt.make(1000 * e.s[e.passes], out.wear[-1]))
        hit = np.flatnonzero(w >= limit)
        out.passage[t] = (e.s[-1], e.s[-1], 0) if not len(hit) else (e.s[max(hit[0] - 1, 0)], e.s[hit[0]] + 1e-6, 1)
    return out
