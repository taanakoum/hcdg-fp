"""Three modalities across datasets (D-101 to D-105).

    .venv/Scripts/python.exe -B -m scripts.run_step13 [audit|read|gate|forecast ...]

Writes docs/hcdg/results/step-13-<part>.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.stats import spearmanr

from scripts.run_heads import RESULTS
from wp11_fleet import sensors, signals
from wp11_fleet.data import DATASETS

WORKERS = 3
DRAWS = {1: 4, 2: 4, 4: 4, 8: 2}  # labelled tools of the target dataset: draws
ARMS = ("own", "zero", "pooled", "shared")
EVIDENCE = [k for k in sensors.INPUTS if k != "exposure"]
VISUAL = ("nonastreda", "matwi")  # datasets with all three modalities
MARGIN, MOST = 0.05, 0.6


def write(part, r):
    (RESULTS / f"step-13-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


def tools_of(dataset):
    """Tools with at least three grades after their first passes."""
    rows, y = sensors.load()
    names = list(dict.fromkeys(rows.tool[rows.dataset == dataset]))
    return [t for t in names if len(sensors.labelled(rows, y, [t])) >= 3]


def audit():
    """What each dataset offers. Counts only."""
    rows, y = sensors.load()
    out = {}
    for d in DATASETS:
        i = rows.dataset == d
        s = rows.plain["series"][i].reshape(i.sum(), len(signals.ROLES), -1)
        names = [t for t in dict.fromkeys(rows.tool[i])]
        out[d] = dict(tools=len(names), passes=int(i.sum()), graded=int(np.isfinite(y[i]).sum()), scored=int((rows.use[i] & np.isfinite(y[i])).sum()),
                      tools_scored=len(tools_of(d)), text=float(rows.has["text"][i].mean()), tool_photo=float(rows.has["vision"][i].mean()),
                      surfaces=float(np.isfinite(rows.plain["surfaces"][i]).all(axis=1).mean()), mantis=float(rows.has["mantis"][i].mean()),
                      series={r: float(np.isfinite(s[:, k, 0]).mean()) for k, r in enumerate(signals.ROLES)},
                      no_load=[t for t in names if not np.isfinite(s[rows.tool[i] == t, 0, 0]).any()],
                      no_thrust=[t for t in names if not np.isfinite(s[rows.tool[i] == t, 1, 0]).any()],
                      wear_um=[float(v) for v in np.nanquantile(y[i], [0, 0.5, 1])])
    limit = {}
    for k in dict.fromkeys(rows.tool[rows.dataset == "matwi"]):
        v = y[(rows.tool == k) & np.isfinite(y)]
        limit[k] = [bool(v.max() >= q) for q in (150, 200)]
    out["matwi_reaching"] = {"150 um": sum(v[0] for v in limit.values()), "200 um": sum(v[1] for v in limit.values()), "tools": len(limit)}
    return out


def scores(log_wear, y, i):
    e = log_wear[i] - np.log(y[i])
    rank = spearmanr(log_wear[i], y[i])[0] if np.std(log_wear[i]) > 1e-9 and np.std(y[i]) > 0 else np.nan
    return dict(error=float(np.abs(e).mean()), bias=float(e.mean()), um=float(np.abs(np.exp(log_wear[i]) - y[i]).mean()),
                rank=None if np.isnan(rank) else float(rank))


def source_tools(target):
    return tuple(t for d in DATASETS if d != target for t in tools_of(d))


def source_alpha(job):
    target, inputs = job
    rows, y = sensors.load()
    return job, sensors.choose_source_alpha(rows, y, inputs, source_tools(target))


def swapped(rows, y, inputs, tools, test, donor):
    """The *own* head of these tools, fed with the donor's evidence at the same pass."""
    rest = np.flatnonzero(rows.tool == donor)
    r = sensors.read(rows, y, inputs, "own", test.split("/")[0], tools, ())
    i = np.flatnonzero(rows.tool == test)
    out = np.full(len(rows.tool), np.nan)
    out[i] = r.log_wear[rest[np.minimum(np.arange(len(i)), len(rest) - 1)]]
    return out


def one_tool(job):
    dataset, test, alphas = job
    rows, y = sensors.load()
    names = tools_of(dataset)
    pool, sources, index = [t for t in names if t != test], source_tools(dataset), names.index(test)
    i, out = sensors.labelled(rows, y, [test]), []
    add = lambda k, d, inputs, arm, log_wear, **more: out.append(dict(dataset=dataset, tool=test, k=k, draw=d, inputs=inputs, arm=arm, **scores(log_wear, y, i), **more))
    for inputs in EVIDENCE:
        add(0, 0, inputs, "zero", sensors.read(rows, y, inputs, "zero", dataset, (), sources, alphas[dataset, inputs]).log_wear)
    for k, draws in DRAWS.items():
        for d in range(draws):
            chosen = [pool[j] for j in np.random.default_rng([16, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)]
            level = np.mean([np.log(y[sensors.labelled(rows, y, [t])]).mean() for t in chosen])
            add(k, d, "constant", "own", np.full(len(y), level))
            add(k, d, "exposure", "own", sensors.read(rows, y, "exposure", "own", dataset, chosen, ()).log_wear)
            for inputs in EVIDENCE:
                for arm in ("own", "pooled", "shared"):
                    r = sensors.read(rows, y, inputs, arm, dataset, chosen, sources, alphas[dataset, inputs])
                    add(k, d, inputs, arm, r.log_wear, alpha=r.alpha)
            if k == 8:
                donor = pool[index % len(pool)]
                add(k, d, "all, swapped", "own", swapped(rows, y, "all", chosen, test, donor), donor=donor)
    return out


def read():
    with ProcessPoolExecutor(WORKERS) as pool:
        alphas = dict(pool.map(source_alpha, [(d, i) for d in DATASETS for i in EVIDENCE]))
        jobs = [(d, t, alphas) for d in DATASETS for t in tools_of(d)]
        rows = [r for v in pool.map(one_tool, jobs, chunksize=1) for r in v]
    return dict(source_alpha={f"{d}, {i}": a for (d, i), a in alphas.items()}, summary=summarise(rows), rows=rows)


def by_tool(rows, dataset, k, inputs, arm, what="error"):
    out = {}
    for r in rows:
        if (r["dataset"], r["k"], r["inputs"], r["arm"]) == (dataset, k, inputs, arm) and r[what] is not None:
            out.setdefault(r["tool"], []).append(r[what])
    return {t: float(np.mean(v)) for t, v in out.items()}


def summarise(rows):
    """Mean over draws, then over tools."""
    out = {}
    for key in dict.fromkeys((r["dataset"], r["k"], r["inputs"], r["arm"]) for r in rows):
        out[", ".join(map(str, key))] = {w: float(np.mean(list(v.values()))) if (v := by_tool(rows, *key, w)) else None for w in ("error", "bias", "um", "rank")}
    return out


def compare(a, b):
    """a against b, both {tool: error}: ratio of means, share of tools improved, bootstrap interval of the ratio."""
    names = sorted(a)
    x, y = np.array([a[t] for t in names]), np.array([b[t] for t in names])
    i = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
    return dict(ratio=float(x.mean() / y.mean()), better=float((x < y).mean()), tools=len(x),
                interval=np.quantile(x[i].mean(axis=1) / y[i].mean(axis=1), [0.05, 0.95]).tolist())


@lru_cache(maxsize=1)
def stored():
    return json.loads((RESULTS / "step-13-read.json").read_text(encoding="utf-8"))["rows"]


def gate():
    rows, out = stored(), {}
    e = lambda *key: by_tool(rows, *key)
    good = lambda c: c["ratio"] <= 1 - MARGIN and c["better"] >= MOST
    for d in DATASETS:
        a = compare(e(d, 8, "all", "own"), e(d, 8, "exposure", "own"))
        swap = compare(e(d, 8, "all", "own"), e(d, 8, "all, swapped", "own"))
        out[d] = dict(information=a, against_swapped=swap, H3a=good(a), transfer={})
        for k in (1, 2, 4, 8):
            own, erm = (compare(e(d, k, "all", "shared"), e(d, k, "all", arm)) for arm in ("own", "pooled"))
            clock = compare(e(d, k, "all", "shared"), e(d, k, "exposure", "own"))
            out[d]["transfer"][k] = dict(against_own=own, against_pooled=erm, against_exposure=clock, passed=good(own) and erm["ratio"] <= 1)
        out[d]["H3b"] = all(out[d]["transfer"][k]["passed"] for k in (2, 4))
    return dict(H3a=all(out[d]["H3a"] for d in VISUAL), H3b=all(out[d]["H3b"] for d in VISUAL), datasets=out)


def show(part, r):
    if part == "read":
        for d in DATASETS:
            print(d)
            for k in (0, *DRAWS):
                print("  k", k, {f"{key.split(', ', 2)[2]}": round(v["error"], 3) for key, v in r["summary"].items() if key.startswith(f"{d}, {k}, ")})
    else:
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("audit", "read", "gate"):
        r = globals()[part]()
        write(part, r)
        show(part, r)
