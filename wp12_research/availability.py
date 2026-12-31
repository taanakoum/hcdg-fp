"""Whether a recording was made can itself say something about the tool (B2).

An auxiliary discrete-time model of the eligible opportunities: at every pass end, did the machine deliver its signal?

    logit P(delivered at pass k) = a + b s_k + c delivered_{k-1} + delta (W_k - 60) / 100

Without delta the mask depends on nothing hidden and drops out of the posterior; that is what every ordinary forecast assumes. With delta it is
evidence on the wear. delta is either fitted on training tools, whose wear is known, or set to declared values to see how far the risks move.
A mechanism that depends on what is not seen cannot be identified from these data; the sweep bounds it and proves nothing. Nothing is weighted
by an inverse probability, and no schedule of the forecast tool beyond its present pass is used."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F

REFERENCE = 60.0  # um
SEVERITIES = (-2.0, -1.0, 0.0, 1.0, 2.0)  # odds of a delivery fall or rise by up to e^2 per 100 um


@dataclass(frozen=True)
class Release:
    plain: tuple  # a, b, c without the wear
    full: tuple  # a, b, c, delta
    passes: int = 0
    missing: int = 0

    def logits(self, s, came, severity=None):
        """[pass] log odds without the wear term, at exposures s [ks], given which earlier passes delivered."""
        a, b, c = self.plain if severity is not None else self.full[:3]
        before = np.concatenate([[1.0], np.asarray(came, float)[:-1]])
        return a + b * np.asarray(s, float) + c * before


def deliveries(records, signals):
    """(exposure [ks], delivered) at every pass end among `records`, in order. A delivery that failed its quality check is none."""
    records = list(records)
    clocks = sorted((r for r in records if r.acquisition.modality == "clock"), key=lambda r: r.order_key)
    ends = {round(r.acquisition.origin.end, 6) for r in records if r.acquisition.modality in signals and r.acquisition.quality.usable}
    e = [c.acquisition.origin.end for c in clocks]
    return np.array(e, float) / 1000, np.array([round(v, 6) in ends for v in e])


def logistic(X, y, w, ridge):
    """Weighted logistic regression with a penalty on all but the constant, by Newton steps."""
    beta, P = np.zeros(X.shape[1]), np.diag([1e-6] + [ridge] * (X.shape[1] - 1))
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        step = np.linalg.solve((X * (w * p * (1 - p))[:, None]).T @ X + P, X.T @ (w * (y - p)) - P @ beta)
        beta = beta + np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-9:
            break
    return beta


def fit_release(s, came, wear, ridge=0.5):
    """s, came, wear [um]: one array per training tool. Tools have equal weight."""
    n = sum(map(len, s))
    rows = [(np.ones(len(a)), a, np.concatenate([[1.0], b[:-1].astype(float)]), (w - REFERENCE) / 100) for a, b, w in zip(s, came, wear)]
    X, y = np.concatenate([np.stack(r, 1) for r in rows]), np.concatenate([np.asarray(b, float) for b in came])
    w = np.concatenate([np.full(len(a), n / len(s) / len(a)) for a in s])
    ok = np.isfinite(X).all(1)
    if y[ok].min() == y[ok].max():  # every opportunity ended the same way: nothing can be learned and nothing is claimed
        return Release((np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)), 0.0, 0.0), (np.log((y.sum() + 0.5) / (n - y.sum() + 0.5)), 0.0, 0.0, 0.0), n, int(n - y.sum()))
    return Release(tuple(map(float, logistic(X[ok, :3], y[ok], w[ok], ridge))), tuple(map(float, logistic(X[ok], y[ok], w[ok], ridge))), n, int(n - y.sum()))


def told(tl, events, release, came, severity=None):
    """The timeline of one tool with the log odds and the outcome of every opportunity up to its cutoff."""
    chance, done = torch.full_like(tl.s, torch.nan), torch.zeros_like(tl.s, dtype=torch.bool)
    at = torch.as_tensor(events.passes, device=tl.s.device)
    chance[0, at] = torch.as_tensor(release.logits(events.s[events.passes], came, severity), dtype=tl.s.dtype, device=tl.s.device)
    done[0, at] = torch.as_tensor(np.asarray(came, bool), device=tl.s.device)
    return replace(tl, chance=chance, came=done)


def log_mask(chance, came, W, severity):
    """log P(delivered or not | wear) [N, K]; exactly zero where there was no opportunity."""
    logit = chance + severity * (W - REFERENCE) / 100
    return torch.where(torch.isfinite(chance), F.logsigmoid(torch.where(came, logit, -logit)), torch.zeros_like(W))


# views of a training tool with less than there was

def select(e, p, i):
    """The readings i of one tool, in the order that the compiler gives them."""
    i = np.asarray(i, int)
    i = i[np.lexsort((e.src[i], e.release[i], e.at[i]))]
    cut = {k: tuple(getattr(e, k)[j] for j in i) for k in ("ids", "digests")}
    return replace(e, **cut, **{k: getattr(e, k)[i] for k in ("src", "begin", "at", "release", "place", "wall", "meta")}), p.take(i), i


def waiting(e, g):
    """Whether a reading made before position g has not arrived when the forecast of g is made."""
    return bool(((e.at < g) & (e.release > e.end_release[g])).any())


def disturbed(e, p, rng, share, told=None):
    """One view of a tool for training (V3.1, 4.2): as it is, or with readings deleted, a source out for a while, late, or with a wrong level; of all
    views 20, 15, 10 and 5 % at a share of one half. The history encoder sees the same view, so nothing that was taken away can come back through it.
    told: a dictionary that counts the views and the late readings with their delays. Returns (events, proxies, kept rows)."""
    every = np.arange(len(e.ids))
    if not len(every) or rng.random() >= share:
        return e, p, every
    kind, k = rng.choice(4, p=(0.4, 0.3, 0.2, 0.1)), rng.choice(np.unique(e.src))
    if told is not None:
        name = ("deleted", "outage", "late", "corrupted")[kind]
        told[name] = told.get(name, 0) + 1
    a, n = int(rng.integers(1, len(e.s))), int(rng.choice((1, 3, 5)))
    block = (e.src == k) & (e.at >= a) & (e.at < a + n)
    if kind == 0:
        return select(e, p, every[rng.random(len(every)) > 0.3])
    if kind == 1:
        return select(e, p, every[~block])
    if kind == 2:  # these recordings reach the forecaster n passes later and stay dated where they were made
        due = np.searchsorted(e.passes, e.at) + n
        never, due = block & (due >= len(e.passes)), np.minimum(due, len(e.passes) - 1)  # after the last pass nobody waits for them
        late = block & ~never
        if told is not None:
            told["late_readings"], told["came_too_late"] = told.get("late_readings", 0) + int(late.sum()), told.get("came_too_late", 0) + int(never.sum())
            told["delay_ks"] = told.get("delay_ks", 0.0) + float((e.s[e.passes[due]] - e.s[e.at])[late].sum())
        return select(replace(e, release=np.where(late, np.maximum(e.release, e.end_release[e.passes[due]]), e.release)), p, every[~never])
    z = p.z.copy()
    z[int(rng.choice(every)), 0] += rng.normal(0, 15)
    return e, replace(p, z=z), every
