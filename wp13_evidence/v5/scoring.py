"""Outcomes meet sealed forecasts, and what is kept of it.

The numbers are those of `evaluate.metric_of`, computed for many forecasts at once. Per seal and task two files are written:

    <task>.json    who and what, and the mean of every readable score per asset; enough for all comparisons
    <task>.npz     for natural forecasts: losses of all views, realized and predicted gains of all edges, one row per query

A campaign has about a million forecasts, so a report never holds more than the arrays of one task and arm.
"""

import io
import json
import math
from collections import defaultdict
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from .. import common, evaluate, registry
from ..gains import third_order
from ..views import EDGES, FACES

EXACT = ("loss", "loss_view")  # in float64; everything else in float32
SOURCE, GIVEN = np.array([e[0] for e in EDGES]), np.array([e[1] for e in EDGES])


def joined(sealed, outcomes):
    """[(prediction, arrays, outcome)] of the queries that have an outcome. A missing or a repeated forecast is an error, a failed one stays in, as in the foundation"""
    wanted = tuple(q for q, o in outcomes.items() if o.status != "unsupported")
    return [(p, sealed.arrays(p), o) for p, o in common.metrics.join(sealed.predictions, outcomes, wanted)] if wanted else []


def table(task, rows, gains=True):
    """{"asset", "query", "seed", "failed", block: array} of joined rows, in their order. NaN: no such number"""
    n, out, errors = len(rows), {}, {}
    alive = [i for i, (p, *_) in enumerate(rows) if not p["failed"]]
    items = [rows[i][1:] for i in alive]
    for at, blocks, found in evaluate.measure(task, items, gains):
        at = [alive[i] for i in at]
        for k, v in blocks.items():
            if k not in out:
                out[k] = np.full((n, *v.shape[1:]), np.nan)
            out[k][at] = v
        for i, e in zip(at, found):
            for k, v in e.items():
                errors.setdefault(k, np.full(n, np.nan))[i] = math.nan if v is None else v
    return dict(asset=np.array([p["asset"] for p, *_ in rows]), query=np.array([p["query_id"] for p, *_ in rows]), seed=np.array([p["seed"] for p, *_ in rows]), failed=np.array([bool(p["failed"]) for p, *_ in rows]),
                **out, **{f"error/{k}": v for k, v in errors.items()})


def means(t):
    """{score: {asset: [mean, number of queries]}} of the scores with a name of their own. A failed forecast makes the mean of its asset None."""
    out = {}
    for k, v in t.items():
        name = k[6:] if k.startswith("error/") else k if k in ("loss", "normalized") else None
        if name is None:
            continue
        per = {}
        for a in dict.fromkeys(t["asset"].tolist()):
            mine = t["asset"] == a
            x = v[mine & np.isfinite(v)]
            if t["failed"][mine].any():
                per[a] = [None, int(t["failed"][mine].sum()) + len(x)]
            elif len(x):
                per[a] = [float(np.mean(x)), len(x)]
        out[name] = per
    return out


def score_seal(world, sealed, scope, gains=True):
    """{task: (summary, table or None)} for the tasks that both the forecasts and the outcomes support"""
    names, out = set(), {}
    for p in sealed.predictions:
        names |= {n[2:] for n in sealed.arrays(p) if n.startswith("p/")}
    for name in sorted(names):
        t, rows, onset = registry.task(name), [], {}
        for d, c in world.cohorts.items():
            if not t.covers(d) or not any(a.dataset == d for a in scope.predict):
                continue
            have = c.outcomes(scope.predict).open(sealed, t.kind, t.definition)
            if t.head == "onset":
                onset |= evaluate.onset_scores(sealed, have, t)
            else:
                rows += joined(sealed, have)
        if onset:
            out[name] = dict(means=dict(loss={a: [v, 1] for a, v in onset.items()}), queries=len(onset), failed=0), None
        elif rows:
            found = table(t, rows, gains)
            out[name] = dict(means=means(found), queries=len(rows), failed=int(found["failed"].sum())), found if gains else None
    return out


def save(folder, name, summary, arrays, **about):
    """The two files of one task; the table first, so that a summary never names a table that is not there"""
    if arrays is not None:
        f = io.BytesIO()
        np.savez_compressed(f, **{k: v if k in EXACT or v.dtype.kind != "f" else v.astype(np.float32) for k, v in arrays.items()})
        common.patient(lambda: _put(Path(folder) / f"{name}.npz", f.getvalue()))
    common.write(Path(folder) / f"{name}.json", json.dumps(dict(about, task=name, arrays=arrays is not None, **summary)))


def _put(path, blob):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(blob)
    part.replace(path)


class Scored:
    """All scores of one task, arm and scenario: folds and seeds together. `summary`, `queries` and `failed` as the reports of V3 read them"""

    def __init__(self, parts, tables=None):
        """parts: contents of the json files; tables: their arrays, or functions that read them"""
        self.parts, self.tables = parts, tables or []

    def __getitem__(self, k):
        return getattr(self, k)

    @property
    def queries(self):
        return sum(p["queries"] for p in self.parts)

    @property
    def failed(self):
        return sum(p["failed"] for p in self.parts)

    @cached_property
    def summary(self):
        """{score: mean over assets of the mean over seeds}, by the rule of the foundation"""
        by = defaultdict(lambda: defaultdict(dict))
        for p in self.parts:
            for name, per in p["means"].items():
                for a, (v, n) in per.items():
                    if p["seed"] in by[name][a]:
                        raise common.contracts.ContractError([f"{a} was scored twice for seed {p['seed']} of {p['arm']}"])
                    by[name][a][p["seed"]] = v, n
        out = {}
        for name, per in by.items():
            mean = {a: None if any(v is None for v, _ in s.values()) else float(np.mean([v for v, _ in s.values()])) for a, s in sorted(per.items())}
            rest = {a: [v for v, _ in s.values() if v is not None] for a, s in per.items()}
            rest = [float(np.mean(v)) for v in rest.values() if v]
            out[name] = dict(mean=None if None in mean.values() or not mean else float(np.mean(list(mean.values()))), per_asset=mean, assets=len(mean), failed=sum(v is None for s in per.values() for v, _ in s.values()),
                             mean_of_succeeded=float(np.mean(rest)) if rest else None, queries=sum(n for s in per.values() for _, n in s.values()))
        return out

    def arrays(self):
        """The tables below one another, without failed forecasts; None if the scenario has none"""
        found = [t() if callable(t) else t for t in self.tables]
        if not found:
            return None
        out = {}
        for k in dict.fromkeys(k for t in found for k in t):
            shape = next(t[k].shape[1:] for t in found if k in t)
            out[k] = np.concatenate([t[k] if k in t else np.full((len(t["asset"]), *shape), np.nan) for t in found])
        keep = ~out["failed"]
        return {k: v[keep] for k, v in out.items()}


def collect(folder):
    """{(task, arm, scenario): Scored} of all seals below a folder, without the forecasts after a transfer"""
    by = defaultdict(list)
    for p in sorted(Path(folder).glob("*/*.json")):
        if p.name in ("done.json", "probes.json"):
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if not r.get("adapt"):
            by[r["task"], r["arm"], r["scenario"]].append((r, p.with_suffix(".npz")))
    if not by:
        raise SystemExit(f"no scores below {folder}: first --stage seal, then --stage score")
    return {k: Scored([r for r, _ in v], [_reader(q) for r, q in v if r["arrays"]]) for k, v in sorted(by.items())}


def _reader(path):
    def read():
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    return read


# what a report asks

def by_asset(asset, value):
    """Mean over the assets, each with the same weight, of the mean of its finite values; None without any"""
    ok = np.isfinite(value)
    if not ok.any():
        return None
    _, at = np.unique(asset[ok], return_inverse=True)
    return float(np.mean(np.bincount(at, value[ok]) / np.bincount(at)))


SAME = 1e-6  # differences below this share of the largest value are rounding, and count as ties


def ranked(asset, x, y, least=3):
    """[rank correlation of x and y inside an asset], where both vary by more than rounding"""
    from scipy.stats import rankdata
    out = []
    for a in np.unique(asset):
        at = (asset == a) & np.isfinite(x) & np.isfinite(y)
        if at.sum() < least:
            continue
        u, v = (rankdata(np.round(w / max(np.abs(w).max(), 1e-300) / SAME)) for w in (x[at], y[at]))
        if np.ptp(u) > 0 and np.ptp(v) > 0:
            out.append(float(np.corrcoef(u, v)[0, 1]))
    return out


def horizons(t):
    """Asks with a realized gain, 0 for the task itself"""
    return sorted(float(k.split("/")[1]) for k in t if k.startswith("gain/"))


def edges(t, h):
    """Every realized gain of one ask as a row: {"asset", "query", "seed", "source", "before", "realized", "gain", "logvar", ..., "constant", "cells", "belief"}"""
    tag = f"/{h:g}"
    g = t["gain" + tag]
    row, e = np.nonzero(np.isfinite(g))
    out = dict({k: t[k][row] for k in ("asset", "query", "seed")}, source=SOURCE[e], before=GIVEN[e], edge=e, realized=g[row, e])
    if "age" in t:  # of the latest release at this look
        out |= dict(looks=t["age"][row, 0], seconds=t["age"][row, 1])
    return out | {k[: -len(tag)].removesuffix("_hat"): v[row, e] for k, v in t.items() if k.endswith(tag) and v.ndim == 2 and v.shape[1] == len(EDGES) and k != "gain" + tag}


def faces(t, h):
    """Realized and predicted interactions of two sources, once per query what is left for all three, and how much the predicted gains of a pair depend on the order
    in which the two are added (0 for any network that predicts one value per view)"""
    tag = f"/{h:g}"
    if "pair" + tag not in t:
        return None
    i, j = t["pair" + tag], t.get("pair_hat" + tag, np.full_like(t["pair" + tag], np.nan))
    row, f = np.nonzero(np.isfinite(i))
    u, at = t.get("gain_hat" + tag, np.full((len(i), len(EDGES)), np.nan)), {e: k for k, e in enumerate(EDGES)}
    gap = np.stack([u[:, at[m, s, sm]] + u[:, at[n, sm, smn]] - u[:, at[n, s, sn]] - u[:, at[m, sn, smn]] for m, n, s, sm, sn, smn in FACES], 1)
    last = lambda v: np.where(f == 0, third_order(torch.from_numpy(v.astype(float))).numpy()[row], np.nan)
    return dict(asset=t["asset"][row], face=f, realized=i[row, f], predicted=j[row, f], third=last(i), third_hat=last(j), order_gap=gap[row, f])
