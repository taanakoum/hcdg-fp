"""What a source was worth: descriptions of realized gains, on the arrays of `scoring`. Every asset has the same weight inside its data set, and so has every data set.

    regimes     what a forecast believed that a source would bring, against what it brought: is it told too little or too much?
    ages        what the latest release is worth when it is some looks old, from the scenarios with silent stretches
    conflicts   is one observation useful for one task and not for another? Read against two seeds of the same task
    recoveries  SYNTHETIC worlds only: the gain that a reader who knows the rules would have, beside the realized and the predicted one
"""

import math
from collections import defaultdict

import numpy as np

from .. import registry
from ..views import EDGES
from . import scoring
from .scoring import interval


def per_asset(asset, value):
    """{asset: mean of its finite values}"""
    ok = np.isfinite(value)
    names, at = np.unique(asset[ok], return_inverse=True)
    return dict(zip(names.tolist(), (np.bincount(at, value[ok]) / np.bincount(at)).tolist())) if len(names) else {}


def average(values):
    return float(np.mean(values)) if len(values) else None


def regimes(t, **about):
    """One row per source. gap = realized gain minus the gain that the forecast itself expects (KL of its own laws), zero for a forecaster that is calibrated for
    this source. tempering: what damping the source by the exponent of the teachers brings (loss as it is minus loss damped)."""
    e, out = scoring.edges(t, 0.0) if "gain/0" in t else None, []
    if e is None or "belief" not in e:
        return out
    for m in np.unique(e["source"]):
        at = (e["source"] == m) & np.isfinite(e["belief"])
        got, said = per_asset(e["asset"][at], e["realized"][at]), per_asset(e["asset"][at], e["belief"][at])
        if not got:
            continue
        gap = interval({a: got[a] - said[a] for a in got})
        row = dict(about, source=int(m), assets=len(got), utility=scoring.even(got), believed=scoring.even(said), gap=gap["improvement"], gap_low=gap["low"], gap_high=gap["high"])
        damped = per_asset(t["asset"], t[f"error/temper/{m}"]) if f"error/temper/{m}" in t else {}
        if damped:
            h = interval(damped)
            row |= dict(tempering=h["improvement"], tempering_low=h["low"], tempering_high=h["high"], tempering_better=h["better"])
        out.append(row)
    return out


def ages(t, **about):
    """One row per age in looks"""
    if "gain/0" not in t or "age" not in t:
        return []
    e, out = scoring.edges(t, 0.0), []
    for looks in np.unique(e["looks"][np.isfinite(e["looks"])]):
        at = e["looks"] == looks
        a, g, mean = e["asset"][at], e["realized"][at], lambda v: scoring.by_asset(a, v)
        row = dict(about, looks=int(looks), seconds=mean(e["seconds"][at]), assets=len(np.unique(a)), realized=mean(g))
        if "gain" in e:
            u, c = e["gain"][at], np.nan_to_num(e["constant"][at]) if "constant" in e else 0 * g
            error, simple = mean((g - u) ** 2), mean((g - c) ** 2)
            row |= dict(predicted=mean(u), explained=1 - error / simple if simple else None)
        out.append(row)
    return out


def conflicts(results):
    """Rank correlation, within an asset, of the realized gains of two tasks on the same queries, sources and contexts, and how often they have opposite signs. The
    row of a task with itself compares two seeds: agreement between tasks can only be read against that."""
    by, out = defaultdict(dict), []
    for (task, arm, scenario), r in results.items():
        t = registry.task(task)
        for d in (t.dataset, *t.datasets) if scenario == "natural" else ():  # a task that several data sets share meets the other tasks of each of them
            if d is not None:
                by[d, arm][task] = r
    for (d, arm), tasks in sorted(by.items(), key=str):
        have = {}
        for name, r in sorted(tasks.items()):
            t = r.arrays()
            if t is None or "gain/0" not in t:
                continue
            mine = np.array([scoring.dataset_of(a) in (d, "") for a in t["asset"].tolist()], bool)
            if mine.any():
                have[name] = by_query({k: t[k][mine] for k in ("query", "seed", "asset", "gain/0")})
        for a in have:
            for b in have:
                if a > b:
                    continue
                (qa, sa, owner, x), (qb, sb, _, y) = have[a], have[b]
                if a == b:
                    first = np.argsort(~np.isfinite(x), axis=1, kind="stable")[:, :2]  # the first two seeds that have this gain
                    if first.shape[1] < 2:
                        continue
                    u, v = np.moveaxis(np.take_along_axis(x, first, 1), 1, 0)
                else:
                    q, i, j = np.intersect1d(qa, qb, return_indices=True)
                    s, k, l = np.intersect1d(sa, sb, return_indices=True)
                    if not len(q) or not len(s):
                        continue
                    u, v, owner = x[i][:, k], y[j][:, l], owner[i]
                    both = np.isfinite(u) & np.isfinite(v)
                    n = both.sum(1)
                    u, v = (np.where(n, np.where(both, w, 0).sum(1) / np.maximum(n, 1), np.nan) for w in (u, v))
                rho, opposite, asset = [], [], np.repeat(owner[:, None], len(EDGES), 1)
                for k in np.unique(owner):
                    at = (asset == k) & np.isfinite(u) & np.isfinite(v)
                    found = scoring.ranked(asset[at], u[at], v[at])
                    if found:
                        rho += found
                        opposite.append(float((u[at] * v[at] < 0).mean()))
                if rho:
                    out.append(dict(arm=arm, dataset=d, task_a=a, task_b=b, assets=len(rho), rank=average(rho), opposite=average(opposite)))
    return out


def by_query(t):
    """(queries, seeds, asset of every query, gains [queries, seeds, 12])"""
    q, i = np.unique(t["query"], return_inverse=True)
    s, j = np.unique(t["seed"], return_inverse=True)
    x, owner = np.full((len(q), len(s), len(EDGES)), np.nan), np.empty(len(q), t["asset"].dtype)
    x[i, j], owner[i] = t["gain/0"], t["asset"]
    return q, s, owner, x


def recoveries(t, known, **about):
    """What each source is worth to a reader who knows the rules, to the student, and according to the prediction of the student. The row of source `all` says how
    closely the predictions follow the truth from query to query (rank, explained), and how near the loss comes to the least possible one."""
    ok = np.isfinite(t["normalized"]) & (t["normalized"] != 0)
    t = {k: v[ok] for k, v in t.items()}
    if not ok.any():
        return []
    unit = t["loss"] / t["normalized"]
    out, e = [], scoring.edges(t, 0.0) if "gain/0" in t else dict(edge=np.zeros(0, int))
    if len(e["edge"]):
        at = {q: i for i, q in enumerate(t["query"].tolist())}
        e["truth"] = np.array([known[q][0][k] / unit[at[q]] for q, k in zip(e["query"].tolist(), e["edge"].tolist())], float)
        use = np.isfinite(e["truth"])
        e = {k: v[use] for k, v in e.items()}
        mean = lambda k, at: scoring.by_asset(e["asset"][at], e[k][at]) if k in e else None
        for m, before in sorted(set(zip(e["source"].tolist(), e["before"].tolist()))):
            at = (e["source"] == m) & (e["before"] == before)
            out.append(dict(about, source=m, given=before, assets=len(np.unique(e["asset"][at])), truth=mean("truth", at), realized=mean("realized", at), predicted=mean("gain", at)))
    least = np.array([known[q][1] for q in t["query"].tolist()], float) / unit
    row = dict(about, source="all", assets=len(np.unique(t["asset"])), loss=scoring.by_asset(t["asset"], t["normalized"]), least_loss=scoring.by_asset(t["asset"], least))
    if len(e["edge"]):
        every = np.ones(len(e["edge"]), bool)
        row |= dict(truth=mean("truth", every), realized=mean("realized", every), predicted=mean("gain", every))
        if "gain" in e:
            c = np.nan_to_num(e["constant"]) if "constant" in e else 0.0
            simple = scoring.by_asset(e["asset"], (e["truth"] - c) ** 2)
            row |= dict(rank=average(scoring.ranked(e["asset"], e["truth"], e["gain"])), explained=1 - scoring.by_asset(e["asset"], (e["truth"] - e["gain"]) ** 2) / simple if simple else math.nan)
    return [*out, row]
