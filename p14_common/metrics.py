"""Scores and paired comparisons. Lower is better for every score; an improvement is control minus candidate."""

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .contracts import ContractError, Unsupported

FLOOR = 1e-12  # smallest probability in a log score; every use is counted
DRAWS = 10_000


# distributions given by samples

def energy_score(samples, y, valid=None, scale=None, chunk=512):
    """Energy score of joint samples [draw, coordinate] against y, on the supported coordinates only.

    Distances are Euclidean after division by `scale`, divided by the square root of the number of supported coordinates. The second
    term averages over pairs of different draws, so it is unbiased for the score of the distribution behind the draws.
    """
    x, y = np.asarray(samples, float), np.asarray(y, float)
    valid = np.isfinite(y) if valid is None else np.asarray(valid, bool)
    if x.ndim != 2 or x.shape[1] != len(y) or len(x) < 2:
        raise ContractError(f"samples {x.shape} do not fit {len(y)} coordinates")
    if not valid.any():
        raise Unsupported("no_supported_coordinate")
    scale = np.ones(len(y)) if scale is None else np.asarray(scale, float)
    if not (scale[valid] > 0).all():
        raise ContractError("a scale must be positive")
    x, y = x[:, valid] / scale[valid], y[valid] / scale[valid]
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ContractError("a sample is not finite")
    m, root = len(x), math.sqrt(valid.sum())
    near = np.linalg.norm(x - y, axis=1).mean() / root
    pairs = 0.0
    for i in range(0, m, chunk):  # the denominator does not depend on the chunks
        pairs += np.sqrt(np.maximum(((x[i:i + chunk, None] - x[None]) ** 2).sum(axis=2), 0)).sum()
    return float(near - pairs / (2 * m * (m - 1)) / root)


def variogram_score(samples, y, valid=None, scale=None, power=0.5):
    """Mean squared error of |difference|^power between coordinates; None with fewer than two. Sees wrong dependence between horizons."""
    x, y = np.asarray(samples, float), np.asarray(y, float)
    valid = np.isfinite(y) if valid is None else np.asarray(valid, bool)
    j = np.flatnonzero(valid)
    if len(j) < 2:
        return None
    scale = np.ones(len(y)) if scale is None else np.asarray(scale, float)
    x, y = x / scale, y / scale
    return float(np.mean([(abs(y[a] - y[b]) ** power - np.mean(np.abs(x[:, a] - x[:, b]) ** power)) ** 2 for a, b in itertools.combinations(j, 2)]))


def crps(samples, y):
    """Continuous ranked probability score of one number from draws, with the unbiased pair term."""
    x = np.sort(np.asarray(samples, float))
    m = len(x)
    return float(np.abs(x - y).mean() - (x * (2 * np.arange(m) - m + 1)).sum() / (m * (m - 1)))


# intervals and events

def interval_score(lo, hi, y, level=0.9):
    a = 1 - level
    return (hi - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)


def at(survival, edges, t):
    """Survival at t, linear between the edges. Beyond the last edge it is unknown."""
    if t > edges[-1]:
        raise Unsupported("beyond_horizon", f"{t} > {edges[-1]}")
    return float(np.interp(t, edges, survival))


def event_log_score(survival, edges, status, lower, upper=None, floor=FLOOR):
    """Negative log probability of what is known about the event, and whether the floor was used.

    status observed: the grid interval that contains `lower`; interval: (lower, upper]; right_censored: survival past `lower`.
    """
    s = np.asarray(survival, float)
    if np.any(np.diff(s) > 1e-9) or s.min() < -1e-9 or s.max() > 1 + 1e-9:
        raise ContractError("a survival curve lies between 0 and 1 and never rises")
    if status == "right_censored":
        p = at(s, edges, lower)
    elif status == "interval":
        p = at(s, edges, lower) - at(s, edges, upper)
    elif status == "observed":
        j = int(np.searchsorted(edges, lower, side="right")) - 1
        if j < 0 or j >= len(edges) - 1:
            raise Unsupported("beyond_horizon")
        p = s[j] - s[j + 1]
    else:
        raise Unsupported("event_status", status)
    return float(-math.log(max(p, floor))), bool(p < floor)


def brier(survival, edges, horizon, status, lower, upper=None):
    """Squared error of P(event by horizon). None where the record does not tell whether the event had happened by then."""
    p = 1 - at(np.asarray(survival, float), edges, horizon)
    if status == "right_censored":
        return p ** 2 if lower >= horizon else None
    upper = lower if status == "observed" else upper
    if upper <= horizon:
        return (1 - p) ** 2
    return p ** 2 if lower >= horizon else None


# joining and averaging

def join(predictions, outcomes, eligible=None):
    """[(prediction, outcome)] for the eligible queries, by ID. A missing or repeated forecast is an error; a failed one stays in."""
    by_id = {}
    for p in predictions:
        q = p["query_id"]
        if q in by_id:
            raise ContractError(f"two forecasts for {q}")
        by_id[q] = p
    wanted = list(outcomes) if eligible is None else list(eligible)
    for name, have in (("outcome", outcomes), ("forecast", by_id)):
        missing = [q for q in wanted if q not in have]
        if missing:
            raise ContractError(f"{len(missing)} eligible queries have no {name}, e.g. {missing[0]}")
    for q in wanted:
        if by_id[q]["asset"] != outcomes[q].asset.key:
            raise ContractError(f"{q}: the forecast is for {by_id[q]['asset']}, the outcome for {outcomes[q].asset.key}")
    return [(by_id[q], outcomes[q]) for q in wanted]


def average(rows):
    """Mean over assets of each asset's mean over seeds of its mean over queries.

    rows: dicts with asset, seed, query_id and a value or None. None from a failed forecast makes the average None; the mean of the rest is
    given beside it and must never be quoted alone.
    """
    cells, failed = {}, 0
    for r in rows:
        failed += r["value"] is None
        cells.setdefault(r["asset"], {}).setdefault(r.get("seed", 0), []).append(r["value"])
    per, rest = {}, {}
    for a, seeds in sorted(cells.items()):
        clean = [[v for v in vs if v is not None] for vs in seeds.values()]
        per[a] = None if any(v is None for vs in seeds.values() for v in vs) else float(np.mean([np.mean(vs) for vs in seeds.values()]))
        if any(clean):
            rest[a] = float(np.mean([np.mean(vs) for vs in clean if vs]))
    whole = None if any(v is None for v in per.values()) or not per else float(np.mean(list(per.values())))
    return dict(mean=whole, per_asset=per, assets=len(per), failed=failed, mean_of_succeeded=float(np.mean(list(rest.values()))) if rest else None)


# paired comparisons

@dataclass(frozen=True)
class Paired:
    improvement: float  # control minus candidate, mean over assets
    interval: tuple  # 95% percentile bootstrap over assets
    improved: int
    assets: int
    per_asset: dict
    without: dict  # mean improvement when one asset is left out
    sign_flip_p: float | None  # two-sided, exact under exchangeable signs
    draws: int


def paired(control, candidate, seed=0, draws=DRAWS, clusters=None):
    """control, candidate: {asset: score}. The same assets must be in both. clusters: {asset: group} resamples whole groups."""
    if set(control) != set(candidate):
        raise ContractError("the two methods cover different assets")
    names = sorted(control)
    if not names:
        raise Unsupported("no_assets")
    d = np.array([control[a] - candidate[a] for a in names], float)
    rng = np.random.default_rng(seed)
    if clusters:
        parts = [np.flatnonzero([clusters[a] == g for a in names]) for g in sorted({clusters[a] for a in names})]
        pick = rng.integers(len(parts), size=(draws, len(parts)))
        total, count = np.array([d[p].sum() for p in parts]), np.array([len(p) for p in parts])
        means = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    else:
        means = d[rng.integers(len(d), size=(draws, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return Paired(float(d.mean()), (float(lo), float(hi)), int((d > 0).sum()), len(d), dict(zip(names, d.tolist())),
                  {a: float(np.delete(d, i).mean()) for i, a in enumerate(names)} if len(d) > 1 else {}, sign_flip(d), draws)


def sign_flip(d):
    """Share of all sign patterns whose mean is at least as far from zero. Assumes that the signs are exchangeable without an effect."""
    n = len(d)
    if n > 20:
        return None
    signs = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    return float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12 * np.abs(d).sum()))


def holm(p):
    """{name: adjusted p-value}, controlling the familywise error."""
    out, top = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        top = max(top, min(1.0, v * (len(p) - i)))
        out[k] = top
    return out
