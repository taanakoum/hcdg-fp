"""Trust in readings, measured wear bands and synthetic tools (D-119 to D-122).

    .venv/Scripts/python.exe -B -m scripts.run_step15 [trust ...]

Writes docs/hcdg/results/step-15-<part>.json.
"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import run_fleet
from scripts.run_heads import RESULTS
from scripts.run_step13 import MARGIN, MOST, between, compare, full_name, life_by_tool, reference_fit, source_errors, source_tools
from wp11_fleet import data, life, model, sensors
from wp11_fleet.data import DATASETS

WORKERS = 3
KS = (2, 4, 8)
FOREIGN = 2.0  # weight of all tools of other datasets in the error law, in tools (D-120)
READERS = {"three": ("three", FOREIGN), "three, old law": ("three", None), "all + look": ("all + look", FOREIGN)}


def write(part, r):
    (RESULTS / f"step-15-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


def error_law(pairs, target, foreign):
    """pairs: (tool, left-out readings)."""
    z, y, tool, dataset = [], [], [], []
    for t, v in pairs:
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            z.append(v[ok])
            y.append(np.array(t.wear)[ok] * data.LIMIT_UM[t.dataset] / 100)
            tool += [full_name(t)] * ok.sum()
            dataset += [t.dataset] * ok.sum()
    return life.calibrate(np.concatenate(z), np.concatenate(y), np.array(tool), np.array(dataset), target, foreign)


def references(dataset, index, k):
    """The reference tools of steps 11 and 13 with their fitted wear model, one draw at a time."""
    everything = data.load(dataset)
    pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
    for d in range(run_fleet.DRAWS[k]):
        pick = np.random.default_rng([13, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)
        chosen = [pool[i] for i in pick]
        yield d, chosen, reference_fit(dataset, index, k, d, chosen)


def trust_tool(job):
    dataset, index, errors = job
    rows, y = sensors.load()
    t, g = data.load(dataset)[index], model.grid()
    n = sum(s < t.endpoint for s in t.exposure)
    s, fits, evidences, keys, laws = t.exposure[:n], [], [], [], []
    for k in KS:
        for d, chosen, fit in references(dataset, index, k):
            fits.append(fit), evidences.append(None), keys.append((k, d, "none"))
            readings = {}
            for arm, (inputs, foreign) in READERS.items():
                if inputs not in readings:
                    readings[inputs] = sensors.read(rows, y, inputs, "own", dataset, [full_name(c) for c in chosen], ())
                r = readings[inputs]
                law = error_law([(c, between(rows, c, r.left_out)) for c in chosen] + errors[inputs], dataset, foreign)
                laws.append(dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **law.record()))
                fits.append(fit), evidences.append(life.evidence(law, between(rows, t, r.log_wear, n), dataset, g.wear)), keys.append((k, d, arm))
    hidden = dataclasses.replace(t, exposure=(), wear=(), endpoint=None)
    out = [dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **run_fleet.scores(v, s, t.endpoint))
           for (k, d, arm), v in zip(keys, life.forecast(hidden, fits, s, evidences))]
    return out, laws


def source_alpha(job):
    rows, y = sensors.load()
    return sensors.choose_source_alpha(rows, y, job[1], source_tools(job[0]))


def trust():
    """Gate N: life forecasts with an error law that listens to the dataset's own tools."""
    pairs = [(d, i) for d in DATASETS for i in dict.fromkeys(v[0] for v in READERS.values())]
    with ProcessPoolExecutor(WORKERS) as pool:
        alphas = dict(zip(pairs, pool.map(source_alpha, pairs)))
        errors = dict(zip(pairs, (v for _, v in pool.map(source_errors, [(d, alphas[d, i], i) for d, i in pairs]))))
        jobs = [(d, i, {k[1]: v for k, v in errors.items() if k[0] == d}) for d in DATASETS for i, t in enumerate(data.load(d)) if t.testable]
        done = list(pool.map(trust_tool, jobs, chunksize=1))
    rows, s = [r for v, _ in done for r in v], {}
    for d in DATASETS:
        for k in KS:
            b = s[f"{d}, {k}"] = {}
            for arm in ("none", *READERS):
                cover = life_by_tool(rows, d, k, arm, "coverage")
                b[arm] = {w: float(np.mean(list(life_by_tool(rows, d, k, arm, w).values()))) for w in ("error", "bias", "coverage", "width", "interval_score")}
                b[arm] |= dict(worst_coverage=min(cover.values()), worst_tool=min(cover, key=cover.get))
            for arm in READERS:
                b[f"{arm} against none"] = compare(life_by_tool(rows, d, k, arm), life_by_tool(rows, d, k, "none"))
            b["three against three, old law"] = compare(life_by_tool(rows, d, k, "three"), life_by_tool(rows, d, k, "three, old law"))
            b["three against all + look"] = compare(life_by_tool(rows, d, k, "three"), life_by_tool(rows, d, k, "all + look"))
    checks = {}
    for key, b in s.items():
        c = b["three against none"]
        checks[key] = bool(c["ratio"] <= 1 - MARGIN and c["better"] >= MOST and b["three"]["worst_coverage"] >= 0.5) if key.startswith("nonastreda") else bool(c["ratio"] <= 1.02)
    return dict(gate=dict(N=all(checks.values()), checks=checks), summary=s, rows=rows, error_laws=[v for _, u in done for v in u])


def show(part, r):
    print(json.dumps(r["gate"]))
    for key, b in r["summary"].items():
        print(key, {a: (round(v["error"], 3), round(v["coverage"], 2), round(v["worst_coverage"], 2)) for a, v in b.items() if "against" not in a})
        print("   ", {a: (round(v["ratio"], 2), [round(x, 2) for x in v["interval"]], round(v["better"], 2)) for a, v in b.items() if "against" in a})


if __name__ == "__main__":
    for part in sys.argv[1:]:
        r = globals()[part.replace("-", "_")]()
        write(part, r)
        show(part, r)
