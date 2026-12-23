"""Wear histories of any dataset in one form (D-083). Labels only: used for fitting and by the evaluator."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

RAW = Path("D:/Project14/data/extracted")
PASSES = Path(__file__).resolve().parents[1] / "docs/hcdg/results/step-11-matwi-passes.json"
LIMIT_UM = dict(nonastreda=110.0, nasa=300.0, matwi=150.0)
UNIT = dict(nonastreda=2500.0, nasa=30.0, matwi=6.0)  # rough life; only places the numerical grid
CONDITIONS = ("log2 depth", "log2 feed", "log2 speed", "stainless")
MATWI_LEFT_OUT = {1: "settings unknown", 6: "two feed speeds and another coating", 17: "two inserts"}
MATWI_BLOCK = 5  # passes per reading
MIN_READINGS = 3  # before the endpoint, for a tool to be forecast


@dataclass(frozen=True)
class Tool:
    dataset: str
    name: str
    exposure: tuple  # increasing, in the dataset's own unit
    wear: tuple  # percent of the limit
    endpoint: float | None  # exposure at the limit; None if the record ends earlier
    x: tuple = (0.0,) * len(CONDITIONS)

    @property
    def testable(self):
        return self.endpoint is not None and sum(s < self.endpoint for s in self.exposure) >= MIN_READINGS

    def until_endpoint(self):
        """Readings up to the first one at or after the endpoint."""
        if self.endpoint is None:
            return self
        n = min(int(np.searchsorted(self.exposure, self.endpoint)) + 1, len(self.exposure))
        return Tool(self.dataset, self.name, self.exposure[:n], self.wear[:n], self.endpoint, self.x)


def isotonic(y):
    """Least-squares nondecreasing curve."""
    blocks = []
    for v in y:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            (a, n), (b, k) = blocks[-2], blocks[-1]
            blocks[-2:] = [[(a * n + b * k) / (n + k), n + k]]
    return np.concatenate([[v] * n for v, n in blocks])


def crossing(exposure, wear, limit=100.0):
    """First exposure at which the isotonic curve reaches the limit, linear between readings."""
    y = isotonic(wear)
    if not (y >= limit).any():
        return None
    k = int(np.argmax(y >= limit))
    if k == 0:
        return float(exposure[0])
    return float(exposure[k - 1] + (limit - y[k - 1]) / (y[k] - y[k - 1]) * (exposure[k] - exposure[k - 1]))


def _tool(dataset, name, points, x=(0.0,) * len(CONDITIONS), endpoint=None):
    points = sorted(points)
    s, w = [p[0] for p in points], [100 * p[1] / LIMIT_UM[dataset] for p in points]
    return Tool(dataset, name, tuple(s), tuple(w), endpoint if endpoint is not None else crossing(s, w), tuple(x))


def nonastreda():
    from wp10_hcdg import train
    names = sorted({s.predict for s in train.splits("inner")}, key=lambda t: int(t.split("T")[1]))
    out = []
    for t in names:
        r = train.series(t)
        out.append(_tool("nonastreda", t, [(s, y) for s, y in zip(r["exposure_s"], r["grade"]) if y is not None],
                         endpoint=r["endpoint_s"]))
    return out


def nasa():
    from scipy.io import loadmat
    get = lambda r, k: float(r[k].squeeze()) if r[k].size else np.nan
    cases = defaultdict(list)
    for r in loadmat(RAW / "nasa_milling/3. Milling/mill.mat")["mill"][0]:
        cases[int(get(r, "case"))].append(r)
    out = []
    for case, rows in sorted(cases.items()):
        points = [(get(r, "time"), 1000 * get(r, "VB")) for r in rows]
        points = [p for p in points if p[1] > 0]  # also drops missing values
        if points:
            x = (np.log2(get(rows[0], "DOC")), np.log2(get(rows[0], "feed")), np.log2(200), float(get(rows[0], "material") == 2))
            out.append(_tool("nasa", f"case{case}", points, x))
    return out


def matwi():
    with open(RAW / "matwi/sets.csv", encoding="utf-8-sig") as f:
        settings = {int(r[""].split()[1]): r for r in csv.DictReader(f)}
    samples = {int(k): v["samples"] / 1e6 for k, v in json.loads(PASSES.read_text(encoding="utf-8")).items()}
    rows = defaultdict(list)
    with open(RAW / "matwi/labels.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["wear"] and r["SensorID"] and "flank_wear" in r["type"]:
                rows[int(r["Set"])].append((int(float(r["SensorID"])), float(r["wear"])))
    out = []
    for k, v in sorted(rows.items()):
        if k in MATWI_LEFT_OUT:
            continue
        c, blocks = settings[k], defaultdict(list)
        for n, w in v:
            blocks[n // MATWI_BLOCK].append((n + 1, w))
        # a reading is dated at the last pass of its block, when all its grades are known
        points = [(max(n for n, _ in b) * samples[k], float(np.median([w for _, w in b]))) for b in blocks.values()]
        x = (np.log2(float(c["Ap"])), np.log2(float(c["fz"])), np.log2(float(c["Vc"])), float("304" in c["material"]))
        out.append(_tool("matwi", f"set{k}", points, x))
    return out


@lru_cache(maxsize=None)
def load(dataset):
    return tuple(dict(nonastreda=nonastreda, nasa=nasa, matwi=matwi)[dataset]())


DATASETS = tuple(LIMIT_UM)
