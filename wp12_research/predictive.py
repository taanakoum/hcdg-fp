"""Three questions to finished forecasts that the energy score alone leaves open (V3.1, 3, 3.1, 3.3 and 4.2).

    log density    log p1(D | a, x, H) - log p0(D | a, x) of the observed later changes D: the paired predictive contrast of chapter 3
    every gap      the forecast at every later reading, whatever its distance, not only near 200, 400 and 800 s
    trade-off      which training objectives are beaten both on future wear and on life by another one

Nothing here changes a forecast. The density uses the paths that were sealed: for a path the observed changes follow from the reading errors
alone, so their density is an average over paths of a product of Student-t densities; no kernel and no bandwidth is chosen.
"""

import math

import numpy as np
from scipy import stats

from p14_common import metrics
from p14_common.artifacts import Protocol, open_seal

from .progression_targets import NAMES

MOST = 24  # passes ahead
GAPS = (0.0, 150.0, 300.0, 600.0, 1200.0, 2400.0, 3200.0)  # s
START = 64  # points for the error of the reading at the start


def at_gap(arrays, gap):
    """[M] latent change after `gap` seconds on every path."""
    grid, change = np.asarray(arrays["grid"], float), np.asarray(arrays["change"], float)
    i = int(np.clip(np.searchsorted(grid, gap, side="right") - 1, 0, len(grid) - 2))
    w = (gap - grid[i]) / (grid[i + 1] - grid[i])
    return (1 - w) * change[:, i] + w * change[:, i + 1]


def log_density(arrays, y, gap):
    """Natural log of the joint density of the changes y [J] um observed after gap [J] s, or None for a forecast that does not state its error.

    With a known reading at the start its error is no part of the change any more. Without one it is shared by all changes and integrated out."""
    if "reading_error" not in arrays:
        return None
    sigma, nu, known = (float(v) for v in arrays["reading_error"])
    law = stats.t(nu, scale=sigma) if nu > 0 else stats.norm(scale=sigma)
    start = np.zeros(1) if known else law.ppf((np.arange(START) + 0.5) / START)
    total = np.zeros((len(arrays["change"]), len(start)))
    for v, g in zip(y, gap):
        total += law.logpdf(v - at_gap(arrays, g)[:, None] + start[None])
    top = total.max()
    return float(top + np.log(np.exp(total - top).mean()))


def metric(later):
    """later: {query: {definition: (gap s, change um)}}, filled by `protocol` after the seal was opened."""
    def one(p, arrays, outcome, protocol):
        mine, noise = later.get(p["query_id"], {}), np.asarray(arrays["noise"], float)[:, 0]
        near = [mine[n] for n in NAMES if n in mine]
        out = dict(log_density=None, log_density_per_change=None)
        if near:
            v = log_density(arrays, [c for _, c in near], [g for g, _ in near])
            if v is not None:  # minus, so that lower is better as everywhere
                out = dict(log_density=-v, log_density_per_change=-v / len(near))
        bins = {(a, b): [] for a, b in zip(GAPS, GAPS[1:])}
        for n, (g, c) in mine.items():
            if n not in NAMES and 0 < g <= arrays["grid"][-1]:
                x = at_gap(arrays, g) + noise
                lo, hi = np.quantile(x, [0.05, 0.95])
                bins[next(k for k in bins if k[0] < g <= k[1])].append((metrics.crps(x, c), float(lo <= c <= hi)))
        for (a, b), v in bins.items():
            name = f"{a:g}-{b:g}s"
            out[f"crps_{name}"], out[f"covered_{name}"] = (float(np.mean([r[i] for r in v])) if v else None for i in (0, 1))
        full = [out[k] for k in out if k.startswith("crps_") and out[k] is not None]
        out["crps_every_gap"] = float(np.mean(full)) if full else None  # every range of gaps counts once
        return out
    return one


def protocol(seal_path, store, eligible=None):
    """The protocol of one seal. Outcomes are read through the store that opens them for a verified seal only."""
    s, later = open_seal(seal_path), {}
    start = {p["query_id"]: p["exposure"] for p in s.predictions}
    for name in (*NAMES, *(f"{k} passes" for k in range(1, MOST + 1))):
        for q, o in store.open(s, "wear_change", name).items():
            if q in start and o.status == "observed":
                later.setdefault(q, {})[name] = (o.at - start[q], o.value)
    return Protocol("density of the changes at 200, 400 and 800 s, and the forecast at every later reading", "wear_change", ("1 passes",), metric(later), eligible)


def frontier(points):
    """{name: whether no other point is at least as good on every score and better on one}. points: {name: tuple of scores, lower is better}."""
    good = {n: v for n, v in points.items() if all(x is not None for x in v)}
    return {n: not any(all(a <= b for a, b in zip(w, v)) and w != v for m, w in good.items() if m != n) for n, v in good.items()}


# what history alone already says (3.3)

def history_share(features, z, tool, others):
    """Share of the variance of a proxy, over tools left out, that a ridge explains: on the wear and exposure `others` [n, k], on what was known
    before its release, and on both. A proxy that history rebuilds exactly must not count as a new reading."""
    from .readers import Ridge
    ok = np.isfinite(z)
    if ok.sum() < 30 or len(np.unique(tool[ok])) < 4:
        return None
    X, y, t, A = features[ok].astype(float), z[ok], tool[ok], others[ok].astype(float)
    inputs, out = dict(wear_and_exposure=A, history=X, both=np.column_stack([X, A])), {}
    for name, v in inputs.items():
        p = np.zeros(len(y))
        for k in np.unique(t):
            i = t != k
            p[~i] = Ridge().fit(v[i], y[i, None], t[i])(v[~i])[:, 0]
        out[name] = p
    w = 1 / np.bincount(np.unique(t, return_inverse=True)[1])[np.unique(t, return_inverse=True)[1]]
    spread = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    share = {n: float(1 - np.average((y - p) ** 2, weights=w) / spread) for n, p in out.items()}
    return dict(share, readings=int(ok.sum()), rebuilt=share["history"] > 0.99)


def dependence(e, tool, src, at, names):
    """Correlation of standardised errors e [n]: of one source from reading to reading, and of two sources at the same pass. Tools count
    equally; `tools` is the number behind each figure."""
    def mean(pairs):
        v = [(np.mean(a * b), np.mean(a ** 2), np.mean(b ** 2)) for a, b in pairs if len(a) > 4]
        if len(v) < 3:
            return None
        m = np.mean(v, 0)
        return dict(correlation=float(m[0] / math.sqrt(m[1] * m[2])), tools=len(v))
    out = dict(following={}, together={})
    of = lambda t, k: (lambda i: i[np.argsort(at[i], kind="stable")])(np.flatnonzero((tool == t) & (src == k) & np.isfinite(e)))
    kinds = np.unique(src)
    for n, k in enumerate(kinds):
        rows = [e[of(t, k)] for t in np.unique(tool)]
        v = mean([(r[:-1], r[1:]) for r in rows])
        if v:
            out["following"][names[k]] = v
        for m in kinds[n + 1:]:
            pairs = []
            for t in np.unique(tool):
                i, j = of(t, k), of(t, m)
                _, a, b = np.intersect1d(at[i], at[j], return_indices=True)
                pairs.append((e[i][a], e[j][b]))
            v = mean(pairs)
            if v:
                out["together"][f"{names[k]} and {names[m]}"] = v
    return out
