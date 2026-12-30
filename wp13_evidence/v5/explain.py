"""What a V5 forecast stood on: records per recording, deletions of single regions, and whether two seeds say the same.

Nothing here reads an outcome. A record says how the forecast of this network changes without a recording, under the same random numbers; whether the change was for
the better is in the tables of the scorer. The parts that V3 has are used as they are: the whole network is asked again for every deletion, weights are never shown.
"""

import json
from collections import defaultdict

import numpy as np

from .. import common, evaluate, explanations, registry
from ..report import interval

OPTIONS = dict(arms=["v5"], queries=4, older=2, regions=1, random=32)  # arms: those of them that a list runs


def places(n, k):
    """k numbers of queries spread over a history, the last one included"""
    k = min(k, n)
    return [-(-(i + 1) * n // k) - 1 for i in range(k)]


def explain(frozen, row, lam, o, chunk=16):
    """(records, regions) of one asset. The queries depend on nothing but the length of the history, so that all seeds and arms explain the same ones."""
    asset, t = frozen.timeline.asset, frozen.timeline
    who, found, regions = dict(arm=row.candidate, seed=row.seed), [], []
    picked = places(len(t.queries), o["queries"])
    for n in picked:
        found += [dict(r, **who) for r in explanations.records(frozen, n, lam=lam)]
        found += [dict(r, **who) for r in explanations.older(frozen, n, common.manifests.stream(0, what="older recordings", asset=asset.key, number=n), o["older"])]
    names = [k for k in frozen.model.fits if registry.task(k).covers(asset.dataset)]
    for n in picked[-o["regions"]:] if o["regions"] else ():
        rng = common.manifests.stream(0, what="matched deletions", asset=asset.key, number=n)
        for e in t.sight(n).fresh:
            if e.modality != "text":  # a sentence more or less is a deletion of a whole source here
                regions += [dict(r, **who, asset=asset.key, query_id=t.queries[n].query_id) for r in explanations.localize(frozen, n, e.event_id, names, rng, o["random"])]
    return found, regions


def read(l):
    """(records, regions) of all finished rows of a list"""
    out = {n: [] for n in ("records", "regions")}
    for r in l.rows:
        if r.stage == "explain" and common.manifests.get_status(l.root / r.output)["status"] == "SUCCEEDED":
            for n, rows in out.items():
                rows += [json.loads(line) for line in (l.root / r.output / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    return out["records"], out["regions"]


def agreement(records):
    """Do two seeds of the same arm name the same source, and do they agree when it matters more?

    same: share of pairs of seeds with the same strongest source, against `chance` = 1 / number of sources; differences are averaged within an asset and the interval
    is over assets. ranks: Spearman correlation between two seeds of the informativeness of a source over the queries of an asset, where there are three queries or more.
    """
    from scipy.stats import spearmanr

    from .scoring import dataset_of
    of, course = defaultdict(lambda: defaultdict(dict)), defaultdict(lambda: defaultdict(dict))
    for r in records:
        if r["status"] == "supported" and "age" not in r:  # fresh recordings only
            key = r["arm"], r["task"], dataset_of(r["asset"])
            of[key][r["asset"], r["query_id"]].setdefault(r["seed"], {})["+".join(r["source"])] = r["informativeness"]
            course[key][r["asset"], "+".join(r["source"])].setdefault(r["seed"], {})[r["query_id"]] = r["informativeness"]
    out = []
    for key in sorted(of):
        same, ranks = defaultdict(list), defaultdict(list)
        for (asset, _), seeds in of[key].items():
            v = [s for _, s in sorted(seeds.items())]
            for i, a in enumerate(v):
                for b in v[i + 1:]:
                    if set(a) == set(b) and len(a) > 1:
                        same[asset].append((max(a, key=a.get) == max(b, key=b.get), 1 / len(a)))
        for (asset, _), seeds in course[key].items():
            v = [s for _, s in sorted(seeds.items())]
            for i, a in enumerate(v):
                for b in v[i + 1:]:
                    x = np.array([(a[q], b[q]) for q in sorted(set(a) & set(b))])
                    if len(x) > 2 and (np.ptp(x, 0) > 0).all():
                        ranks[asset].append(float(spearmanr(x[:, 0], x[:, 1]).statistic))
        if same or ranks:
            m = {a: np.mean(v, 0) for a, v in same.items()}
            out.append(dict(arm=key[0], task=key[1], dataset=key[2], assets=len({*same, *ranks}), same=float(np.mean([v[0] for v in m.values()])) if m else None, chance=float(np.mean([v[1] for v in m.values()])) if m else None,
                            **(interval({a: float(v[0] - v[1]) for a, v in m.items()}) if m else {}), ranks=float(np.mean([np.mean(v) for v in ranks.values()])) if ranks else None))
    return out
