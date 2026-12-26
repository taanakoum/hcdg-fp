"""Targets for training and scoring: how much more wear was read later on, at the gaps that really occurred (V3.1, 3.1).

Everything here is label side. Four outcomes stay apart: raw readings and their changes, the registered smoothed endpoint, the latent crossing
of the limit, and an independently annotated onset (which no data set here has).
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from p14_common.contracts import ContractError, Outcome

HORIZONS = (200.0, 400.0, 800.0)
NAMES = ("200s", "400s", "800s")
TOLERANCE = 75.0  # s
AHEAD, SAME = ("8 passes", "16 passes"), ("400s, same block", "800s, same block")  # diagnostics; the blocks of a run are too far apart for 200 s


@dataclass(frozen=True, eq=False)
class Targets:
    """Of one tool, per reading time k: the later reading chosen for each horizon."""
    s: np.ndarray  # [n] s
    wear: np.ndarray  # [n] um
    index: np.ndarray  # [n, J], -1 where there is none
    gap: np.ndarray  # [n, J] s, the real one
    change: np.ndarray  # [n, J] um, later reading minus the one at k
    reason: np.ndarray  # [n, J]: "", "record_ends" or "no_reading_in_window"


def tolerance(h):
    return min(0.20 * h, TOLERANCE)


def windows(horizons=HORIZONS):
    """The allowed gaps of each horizon. They must not overlap."""
    w = [(h - tolerance(h), h + tolerance(h)) for h in horizons]
    if any(a[1] >= b[0] for a, b in zip(w, w[1:])):
        raise ContractError("the horizon windows overlap")
    return w


def choose(s, horizons=HORIZONS, allowed=None):
    """[n, J] index of the nearest later reading inside each window, the earlier one on a tie; -1 where there is none.

    allowed [n, n]: optional restriction of the pairs, for example the same block only.
    """
    s = np.asarray(s, float)
    if (np.diff(s) < 0).any():
        raise ContractError("reading times are not in order")
    gap = s[None] - s[:, None]
    out = np.full((len(s), len(horizons)), -1)
    for j, h in enumerate(horizons):
        off = np.abs(gap - h)
        off = np.where((off <= tolerance(h) + 1e-9) & (gap > 0) & (True if allowed is None else allowed), np.round(off, 6), np.inf)
        k = np.argmin(off, axis=1)  # the first minimum is the earlier reading
        out[:, j] = np.where(np.isfinite(off[np.arange(len(s)), k]), k, -1)
    return out


def make(s, wear, blocks=None, horizons=HORIZONS):
    s, wear = np.asarray(s, float), np.asarray(wear, float)
    allowed = None if blocks is None else np.asarray(blocks)[None] == np.asarray(blocks)[:, None]
    k = choose(s, horizons, allowed)
    ok = k >= 0
    gap, change = np.where(ok, s[k] - s[:, None], np.nan), np.where(ok, wear[k] - wear[:, None], np.nan)
    ends = s[:, None] + np.array([h - tolerance(h) for h in horizons]) > s[-1]
    return Targets(s, wear, k, gap, change, np.where(ok, "", np.where(ends, "record_ends", "no_reading_in_window")))


def passes_ahead(s, wear, steps=(8, 16)):
    """The older diagnostic: exactly 8 and 16 passes later."""
    n = len(s)
    k = np.arange(n)[:, None] + np.array(steps)
    ok = k < n
    k = np.where(ok, k, 0)
    s, wear = np.asarray(s, float), np.asarray(wear, float)
    return np.where(ok, k, -1), np.where(ok, s[k] - s[:, None], np.nan), np.where(ok, wear[k] - wear[:, None], np.nan)


def support(targets, limit=110.0):
    """Which horizons can be judged, and whether losing them has to do with wear: {tool: Targets} -> table."""
    out = {}
    for j, name in enumerate(NAMES):
        rows = [(t.wear[i], t.index[i, j] >= 0, t.reason[i, j]) for t in targets.values() for i in range(len(t.s))]
        wear, ok, why = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
        out[name] = dict(pairs=int(ok.sum()), readings=len(ok), tools=int(sum((t.index[:, j] >= 0).any() for t in targets.values())),
                         record_ends=int((why == "record_ends").sum()), no_reading_in_window=int((why == "no_reading_in_window").sum()),
                         wear_supported=round(float(wear[ok].mean()), 2), wear_lost=round(float(wear[~ok].mean()), 2) if (~ok).any() else None,
                         supported_above_limit=round(float(ok[wear >= limit].mean()), 3) if (wear >= limit).any() else None,
                         supported_below_limit=round(float(ok[wear < limit].mean()), 3))
    return out


def covariance(present, sigma):
    """[J, J] covariance of the reading errors of the changes from one start; the start's error is shared. nan where a horizon is missing."""
    J = len(present)
    out = np.diag(np.full(J, sigma ** 2)) + sigma ** 2
    out[~np.asarray(present)] = np.nan
    out[:, ~np.asarray(present)] = np.nan
    return out


def outcomes(raw, blocks=None):
    """Outcomes `wear_change` for the scorer from raw readings. raw: Outcomes of kind raw_wear with `at` in seconds; blocks: {query: block}."""
    by = {}
    for o in raw:
        by.setdefault(o.asset, []).append(o)
    every = tuple(f"{k} passes" for k in range(1, 25))  # the evaluation at all supported gaps (3.1); AHEAD are two of them
    out = {n: [] for n in (*NAMES, *every, *(SAME if blocks else ()))}
    for rows in by.values():
        rows = sorted(rows, key=lambda o: o.at)
        s, wear = np.array([o.at for o in rows]), np.array([o.value for o in rows], float)
        index = dict(zip(NAMES, make(s, wear).index.T)) | dict(zip(every, passes_ahead(s, wear, range(1, 25))[0].T))
        if blocks and all(o.query_id in blocks for o in rows):  # known for the tool that is scored, not for all
            index |= dict(zip(SAME, make(s, wear, [blocks[o.query_id] for o in rows]).index[:, 1:].T))
        for n, k in index.items():
            out[n] += [Outcome(o.query_id, o.asset, "wear_change", wear[k[i]] - wear[i], "um", definition=n, at=s[k[i]]) for i, o in enumerate(rows) if k[i] >= 0]
    return out


def loader(load, blocks=None):
    """An outcome loader that also knows `wear_change`, made from the loader of the raw readings."""
    kept = {}

    def get(kind, definition):
        if kind != "wear_change":
            return load(kind, definition)
        if not kept:
            kept.update(outcomes(load("raw_wear", ""), blocks))
        return kept[definition]
    return get


def repeatability(s, wear, blocks):
    """Spread of a reading, estimated from neighbouring passes: second differences of a curve that is straight over three passes.

    There are no repeated readings of one state in these data. The value contains block effects and process noise and is an upper bound.
    """
    s, wear = np.asarray(s, float), np.asarray(wear, float)
    a, b = np.diff(s)[:-1], np.diff(s)[1:]
    w0, w2 = b / (a + b), a / (a + b)
    d = wear[1:-1] - w0 * wear[:-2] - w2 * wear[2:]
    return float(1.4826 * np.median(np.abs(d)) / np.sqrt(1 + np.median(w0 ** 2 + w2 ** 2)))


def scale(targets, tools):
    """Spread of the changes on the training tools, equal weight per tool: the fixed divisor of the path score."""
    out = []
    for j in range(len(HORIZONS)):
        v = [np.nanstd(targets[t].change[:, j]) for t in tools if np.isfinite(targets[t].change[:, j]).sum() > 1]
        out.append(max(1.0, float(np.mean(v))))
    return tuple(out)


MIDDLE = 1.0  # ks, where the constant part of an offset is taken


@dataclass(frozen=True, eq=False)
class Offsets:
    """What a reading of the wear shows at each place more than the tool as a whole (C1): a + g (s - 1 ks), summing to zero over the places.

    Partially pooled: `mean` belongs to every tool, `spread` is how much tools differ from it, `own` are the values of the training tools
    between their own estimate and the mean. A new tool gets the mean, and the spread as uncertainty. The places are the registered blocks;
    what they are on the tool is not verified."""
    names: tuple
    mean: np.ndarray  # [B, 2] um, um per ks
    spread: np.ndarray  # [2] standard deviation between tools
    own: np.ndarray  # [T, B, 2]

    def of(self, block, s, tool=None):
        """um at block (name or None) and exposure s [ks]."""
        if block is None or str(block) not in self.names:
            return 0.0
        a, g = (self.mean if tool is None else self.own[tool])[self.names.index(str(block))]
        return float(a + g * (s - MIDDLE))

    def draw(self, normals):
        """[n, B, 2] deviations of n new tools from the mean, summing to zero over the places. normals [n, B, 2]."""
        B = len(self.names)
        return (normals - normals.mean(1, keepdims=True)) * np.sqrt(B / max(B - 1, 1)) * self.spread


def fit_offsets(s, wear, blocks, growth=False):
    """Offsets from the readings of the training tools. s [ks], wear [um], blocks: one array per tool.

    Per tool a least squares fit of a cubic course plus one constant (with `growth` also one slope) per place, by contrasts that sum to zero.
    Between tools the method of moments: the spread is what the estimates differ by beyond their own error, and the mean is shrunk by its error."""
    names = tuple(sorted({str(b) for v in blocks for b in v if b is not None}))
    B, T = len(names), len(s)
    if B < 2:
        return Offsets(names, np.zeros((B, 2)), np.zeros(2), np.zeros((T, B, 2)))
    contrast = np.linalg.svd(np.eye(B) - 1 / B)[0][:, :B - 1]
    est, var = np.full((T, B, 2), np.nan), np.full((T, B, 2), np.nan)
    for t, (x, y, b) in enumerate(zip(s, wear, blocks)):
        ok = np.isfinite(y) & np.array([v is not None for v in b])
        x, y, k = np.asarray(x)[ok], np.asarray(y)[ok], np.array([names.index(str(v)) for v, o in zip(b, ok) if o], int)
        A = [x[:, None] ** np.arange(4), contrast[k]] + ([contrast[k] * (x - MIDDLE)[:, None]] if growth else [])
        A = np.concatenate(A, 1)
        if len(x) < A.shape[1] + 3 or len(np.unique(k)) < B:
            continue
        coef, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
        if rank < A.shape[1]:
            continue
        cov = np.linalg.inv(A.T @ A) * ((y - A @ coef) ** 2).sum() / (len(x) - A.shape[1])
        for j in range(1 + growth):
            i = slice(4 + j * (B - 1), 4 + (j + 1) * (B - 1))
            est[t, :, j], var[t, :, j] = contrast @ coef[i], np.einsum("bi,ij,bj->b", contrast, cov[i, i], contrast)
    mean, spread, own = np.zeros((B, 2)), np.zeros(2), np.zeros((T, B, 2))
    for j in range(1 + growth):
        have = np.isfinite(est[:, 0, j])
        if have.sum() < 3:
            continue
        e, v = est[have, :, j], var[have, :, j]
        m = e.mean(0)
        between = max(0.0, float(((e - m) ** 2).sum() / (len(e) - 1) / (B - 1) - v.mean() * B / (B - 1)))  # of one place, before the sum to zero
        error = (between * (B - 1) / B + v.mean()) / len(e)
        mean[:, j] = m * max(0.0, 1 - error * (B - 1) / max(float((m ** 2).sum()), 1e-12) * B / (B - 1))
        spread[j] = np.sqrt(between * (B - 1) / B)
        own[:, :, j] = mean[:, j]
        trust = spread[j] ** 2 / np.maximum(spread[j] ** 2 + v, 1e-12)
        d = trust * (e - mean[:, j])
        own[have, :, j] += d - d.mean(1, keepdims=True)
    return Offsets(names, mean, spread, own)


def places_ahead(names, s, horizons=HORIZONS):
    """The block that is due after each horizon if the machine goes on in the order seen so far; None before a whole round has been seen.

    names, s: block and exposure of every pass up to now. Uses the plan of the passes, never a later record."""
    now, before = names[-1], [i for i in range(len(names) - 1) if names[i] == names[-1]]
    if now is None or not before:
        return [None] * len(horizons)
    period, step = len(names) - 1 - before[-1], float(np.median(np.diff(s)))
    return [names[len(names) - 1 + k - period * math.ceil(k / period)] for k in (max(1, round(h / step)) for h in horizons)]


def shift_by_block(t, blocks):
    """Readings with each block's own mean offset removed, for the sensitivity analysis: offsets against a line through all passes."""
    fit = np.polynomial.Polynomial.fit(t.s, t.wear, 3)
    r, b = t.wear - fit(t.s), np.asarray(blocks)
    off = {k: r[b == k].mean() for k in np.unique(b)}
    m = np.mean(list(off.values()))
    return replace(t, wear=t.wear - np.array([off[k] - m for k in b]))
