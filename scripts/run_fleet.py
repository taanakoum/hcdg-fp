"""Hierarchical wear model: leave one dataset out, few reference tools (D-085), and a check on simulated datasets.

    .venv/Scripts/python.exe -B -m scripts.run_fleet [tables|sources|score|no-conditions|simulation ...]

Writes docs/hcdg/results/step-11-<part>.json. All forecasts use measured wear only.
"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from scripts.run_heads import RESULTS
from wp11_fleet import data, model
from wp11_fleet.population import Population, message

WORKERS = 4
DRAWS = {2: 4, 4: 4, 8: 2}  # reference tools: draws
LEVEL = 0.1
NAMES = ("own", "fleet", "lives")


def write(part, r):
    (RESULTS / f"step-11-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


def tools(dataset, conditions=True):
    v = data.load(dataset)
    return v if conditions else tuple(dataclasses.replace(t, x=(0.0,) * len(data.CONDITIONS)) for t in v)


def build_table(job):
    model.table(data.load(job[0])[job[1]])


def tables():
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(build_table, [(d, i) for d in data.DATASETS for i in range(len(data.load(d)))]))


def source(job):
    dataset, conditions, seed = job
    r = model.fit(tools(dataset, conditions), model.Wide(), np.random.default_rng([11, seed, conditions]), n=4000, moves=6)
    a, b = message(r["theta"])
    return dict(dataset=dataset, tools=len(data.load(dataset)), conditions=conditions, accepted=r["accepted"], stages=r["stages"],
                life=r["life"], mean=dict(zip(model.NAMES, r["theta"].mean(axis=0).tolist())),
                sd=dict(zip(model.NAMES, r["theta"].std(axis=0).tolist())), precision=a.tolist(), shift=b.tolist())


def sources():
    jobs = [(d, c, i) for i, d in enumerate(data.DATASETS) for c in (True, False)]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(source, jobs))


@lru_cache(maxsize=None)
def population(target, conditions):
    """Prior from the datasets other than the target."""
    r = json.loads((RESULTS / "step-11-sources.json").read_text(encoding="utf-8"))
    v = [(np.array(x["precision"]), np.array(x["shift"])) for x in r if x["dataset"] != target and x["conditions"] == conditions]
    assert len(v) == len(data.DATASETS) - 1
    return Population(v, np.random.default_rng([12, data.DATASETS.index(target)]))


def lives_forecast(references, s):
    """Median residual life of the reference tools that lived longer than s."""
    left = [t.endpoint - s for t in references if t.endpoint > s]
    return float(np.median(left)) if left else 0.0


def scores(rows, exposure, life):
    """Means over the forecasts of one tool, in units of its life."""
    left = life - np.asarray(exposure)
    mid, lo, hi = (np.array([r["quantiles"][q] for r in rows]) for q in (0.5, 0.05, 0.95))
    width = hi - lo
    miss = np.maximum(lo - left, 0) + np.maximum(left - hi, 0)
    return dict(error=float(np.abs(mid - left).mean() / life), bias=float((mid - left).mean() / life),
                coverage=float(((lo <= left) & (left <= hi)).mean()), width=float(width.mean() / life),
                interval_score=float((width + 2 / LEVEL * miss).mean() / life), n=len(rows))


def one_tool(job):
    """All draws of reference tools for one test tool."""
    dataset, index, conditions = job
    everything = tools(dataset, conditions)
    t = everything[index]
    pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
    n = sum(s < t.endpoint for s in t.exposure)
    s, y = t.exposure[:n], t.wear[:n]
    hidden = dataclasses.replace(t, exposure=(), wear=(), endpoint=None)
    fits, keys = [], []
    for m, draws in DRAWS.items():
        for d in range(draws):
            seed = [13, data.DATASETS.index(dataset), index, m, d]
            chosen = [pool[i] for i in np.random.default_rng(seed).choice(len(pool), min(m, len(pool)), replace=False)]
            for name, prior in (("own", model.Wide()), ("fleet", population(dataset, conditions))):
                fits.append(model.fit(chosen, prior, np.random.default_rng(seed)))
                keys.append((m, d, name, [r.name for r in chosen]))
            keys.append((m, d, "lives", [r.name for r in chosen]))
    forecasts = iter(model.forecast(hidden, fits, s, y))
    out = []
    for m, d, name, chosen in keys:
        if name == "lives":
            left = [lives_forecast([r for r in pool if r.name in chosen], v) for v in s]
            e = np.array(left) - (t.endpoint - np.array(s))
            r = dict(error=float(np.abs(e).mean() / t.endpoint), bias=float(e.mean() / t.endpoint), n=n)
        else:
            r = scores(next(forecasts), s, t.endpoint)
        out.append(dict(dataset=dataset, tool=t.name, references=m, draw=d, model=name, chosen=chosen, **r))
    return out


def summarise(rows):
    """Mean over draws, then over tools; paired tool bootstrap for fleet minus own."""
    out, rng = {}, np.random.default_rng(14)
    for d in dict.fromkeys(r["dataset"] for r in rows):
        names = list(dict.fromkeys(r["tool"] for r in rows if r["dataset"] == d))
        for m in DRAWS:
            table = {k: {q: np.array([np.mean([r[q] for r in rows if (r["dataset"], r["tool"], r["references"], r["model"]) == (d, t, m, k)])
                                      for t in names]) for q in (("error", "bias") if k == "lives" else
                                                                 ("error", "bias", "coverage", "width", "interval_score"))} for k in NAMES}
            block = {k: {q: float(v.mean()) for q, v in table[k].items()} for k in NAMES}
            for k in ("own", "fleet"):
                i = int(table[k]["coverage"].argmin())
                block[k] |= dict(worst_coverage=float(table[k]["coverage"][i]), worst_tool=names[i])
            i = rng.integers(len(names), size=(10000, len(names)))
            for q in ("error", "interval_score"):
                diff = table["fleet"][q] - table["own"][q]
                block[f"fleet minus own, {q}"] = dict(mean=float(diff.mean()), better=int((diff < 0).sum()), tools=len(names),
                                                      interval=np.quantile(diff[i].mean(axis=1), (0.025, 0.975)).tolist())
            diff = table["fleet"]["error"] - table["lives"]["error"]
            block["fleet minus lives, error"] = dict(mean=float(diff.mean()), better=int((diff < 0).sum()), tools=len(names),
                                                     interval=np.quantile(diff[i].mean(axis=1), (0.025, 0.975)).tolist())
            out[f"{d}, {m}"] = block
    return out


def gate(summary):
    """H1 of D-085."""
    out = {}
    for key, b in summary.items():
        if int(key.split(", ")[1]) in (2, 4):
            out[key] = dict(beats_own=b["fleet"]["error"] < b["own"]["error"], beats_lives=b["fleet"]["error"] < b["lives"]["error"],
                            worst_coverage_ok=b["fleet"]["worst_coverage"] >= 0.5)
    return dict(passed=all(all(v.values()) for v in out.values()), checks=out)


def score(conditions=True):
    jobs = [(d, i, conditions) for d in data.DATASETS for i, t in enumerate(data.load(d)) if t.testable
            and (conditions or any(len({u.x[j] for u in data.load(d)}) > 1 for j in range(len(data.CONDITIONS))))]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [r for v in pool.map(one_tool, jobs, chunksize=1) for r in v]
    s = summarise(rows)
    return dict(summary=s, gate=gate(s) if conditions else None, rows=rows)


def simulate(rng, theta, n, name, readings=12):
    """Tools of one dataset drawn from the model itself."""
    out = []
    p = dict(zip(model.NAMES, theta))
    c, kappa, noise = np.exp(p["log c"]), np.exp(p["log kappa"]), np.exp(p["log noise"])
    while len(out) < n:
        r = np.exp(p["log rate"] + np.exp(p["log rate_sd"]) * rng.standard_normal())
        w0 = -1.0
        while not 0 <= w0 <= model.START_TOP:
            w0 = np.exp(p["log start"]) + np.exp(p["log start_sd"]) * rng.standard_normal()
        s = np.linspace(0, 1.6 * (80 / r) ** (1 / c), 4 * readings + 1)[1:]
        w = w0 + np.cumsum(rng.gamma(np.diff(np.append(0, s ** c)) / kappa, kappa * r))
        if w[-1] < 100:
            continue
        k = int(np.argmax(w >= 100))
        end = s[k]
        seen = slice(1, None, 2)
        out.append(data.Tool("sim", f"{name}/{len(out)}", tuple(s[seen]), tuple(w[seen] + noise * rng.standard_t(5, len(s[seen]))), float(end)))
    return out


def one_population(seed):
    """Three source datasets of eight tools and eight new datasets, all from one population."""
    data.UNIT["sim"] = 1.0
    rng = np.random.default_rng([15, seed])
    m = model.PRIOR_MEAN + 0.5 * model.PRIOR_SD * rng.standard_normal(model.D)
    draw = lambda: np.clip(m + 0.35 * model.PRIOR_SD * rng.standard_normal(model.D), model.PRIOR_MEAN - 1.8 * model.PRIOR_SD,
                           model.PRIOR_MEAN + 1.5 * model.PRIOR_SD)
    v = [message(model.fit(simulate(rng, draw(), 8, f"{seed}/s{k}"), model.Wide(), rng, n=1500)["theta"]) for k in range(3)]
    prior, out = Population(v, rng), []
    for k in range(8):
        w = simulate(rng, draw(), 4, f"{seed}/t{k}")
        new = w[3]
        n = sum(s < new.endpoint for s in new.exposure)
        if n < 2:
            continue
        fits = [model.fit(w[:2], p, rng) for p in (model.Wide(), prior)]
        for name, rows in zip(("own", "fleet"), model.forecast(new, fits, new.exposure[:n], new.wear[:n])):
            out.append(dict(population=seed, dataset=k, model=name, **scores(rows, new.exposure[:n], new.endpoint)))
    return out


def simulation():
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [r for v in pool.map(one_population, range(8), chunksize=1) for r in v]
    out = {}
    for k in ("own", "fleet"):
        r = [x for x in rows if x["model"] == k]
        out[k] = {q: float(np.mean([x[q] for x in r])) for q in ("error", "bias", "coverage", "width", "interval_score")}
        out[k]["coverage_se"] = float(np.std([x["coverage"] for x in r]) / np.sqrt(len(r)))
    return dict(new_datasets=len(rows) // 2, references=2, summary=out, rows=rows)


def show(part, r):
    if part == "sources":
        for x in r:
            print(x["dataset"], x["conditions"], x["stages"], round(x["accepted"], 2), {k: f"{x['mean'][k]:.2f}+-{x['sd'][k]:.2f}" for k in model.NAMES})
    elif part == "simulation":
        print(r["new_datasets"], json.dumps(r["summary"]))
    else:
        for k, b in r["summary"].items():
            print(k, {n: {q: v if isinstance(v, str) else round(v, 3) for q, v in b[n].items()} for n in NAMES})
            print("   ", {q: (round(b[q]["mean"], 3), np.round(b[q]["interval"], 3).tolist(), f"{b[q]['better']}/{b[q]['tools']}")
                          for q in b if " minus " in q})
        print("gate", json.dumps(r["gate"]))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("tables", "sources", "score", "no-conditions", "simulation"):
        r = dict(tables=tables, sources=sources, score=score, simulation=simulation)[part]() if part != "no-conditions" else score(False)
        if r is not None:
            write(part, r)
            show(part, r)
