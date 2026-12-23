"""Causes learned where settings vary, used where they do not (D-109, D-110).

    .venv/Scripts/python.exe -B -m scripts.run_step14 [effects|transport|screen|graph ...]

Writes docs/hcdg/results/step-14-<part>.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from scripts import extract_common, run_discovery, run_fleet
from scripts.run_heads import RESULTS
from scripts.run_step13 import MARGIN, MOST, compare, full_name
from wp10_hcdg import discovery
from wp11_fleet import causes, data
from wp11_fleet.data import DATASETS

WORKERS = 3
METHODS = ("pcmci_plus", "j_pcmci_plus", "lpcmci", "invariant_prediction", "dynotears")
REPLICATES = 40
LIFE_RUNS = 12.5  # runs over which the generator of D-054 spreads a tool's life (Nonastreda has 10 to 15)
KIENZLE = dict(depth=float(np.log(2)), feed=float(0.75 * np.log(2)))  # force ~ depth x feed^0.75, per doubling


def write(part, r):
    (RESULTS / f"step-14-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


@lru_cache(maxsize=None)
def table(dataset):
    """One row per tool: name, settings, log load at the start, log wear rate, log life (NaN if unknown)."""
    s = extract_common.load(dataset, "series")
    out = []
    for t in data.load(dataset):
        v = s["values"][s["tool"] == full_name(t).split("/")[1]][:, 0, 0]
        v = v[np.isfinite(v)]
        rate = causes.wear_rate(t)
        if rate is not None:
            out.append((t.name, *t.x, np.median(v[:extract_common.FIRST[dataset]]) if len(v) else np.nan, rate, np.log(t.endpoint) if t.endpoint else np.nan))
    names = [r[0] for r in out]
    a = np.array([r[1:] for r in out], float)
    return dict(names=names, x=a[:, :4], load=a[:, 4], rate=a[:, 5], log_life=a[:, 6])


def settings_effects(dataset):
    """{setting: (effect on log wear rate, variance, degrees of freedom)} for the settings that vary."""
    t = table(dataset)
    use = [j for j in range(4) if np.ptp(t["x"][:, j]) > 0]
    b, cov, sd, df = causes.regress(t["rate"], [t["x"][:, j] for j in use])
    return {causes.SETTINGS[j]: (float(b[i]), float(cov[i, i]), df) for i, j in enumerate(use)}


def load_effect(dataset):
    """Effect of log load on log wear rate with steel as covariate where it varies."""
    t = table(dataset)
    ok = np.isfinite(t["load"])
    columns = [t["load"][ok]] + ([t["x"][ok, 3]] if np.ptp(t["x"][ok, 3]) > 0 else [])
    b, cov, sd, df = causes.regress(t["rate"][ok], columns)
    return float(b[0]), float(cov[0, 0]), df


def effects():
    t, out = table("nasa"), dict(tools=len(table("nasa")["names"]))
    f = t["x"][:, [0, 1, 3]]
    names = ("depth", "feed", "steel")
    nasa, matwi = settings_effects("nasa"), settings_effects("matwi")
    for j, n in enumerate(names):
        d, p, count = causes.permutation_test(t["rate"], f, j)
        b, v, df = nasa[n]
        m, mv, mdf = matwi[n]
        low, high = causes.interval(b, v, df)
        out[n] = dict(difference=d, p=p, permutations=count, cause=p < 0.05, nasa=b, nasa_interval=[low, high], matwi=m, matwi_interval=causes.interval(m, mv, mdf),
                      replicated=bool(m * b > 0 and low <= m <= high))
    out["speed"] = dict(matwi=matwi["speed"][0], matwi_interval=causes.interval(*matwi["speed"]), note="constant in NASA, no planned test")
    out["settings_on_load"] = {}
    for d, use in (("nasa", (0, 1, 3)), ("matwi", (0, 1, 2, 3))):
        t = table(d)
        ok = np.isfinite(t["load"])
        b, cov, _, df = causes.regress(t["load"][ok], [t["x"][ok, j] for j in use])
        out["settings_on_load"][d] = {causes.SETTINGS[j]: dict(effect=float(b[i]), interval=causes.interval(b[i], cov[i, i], df)) for i, j in enumerate(use)}
    out["kienzle"] = KIENZLE
    out["load_on_rate"] = {d: dict(effect=(e := load_effect(d))[0], interval=causes.interval(*e), tools=int(np.isfinite(table(d)["load"]).sum()),
                                   load_spread=float(np.nanstd(table(d)["load"], ddof=1)), rate_spread=float(np.std(table(d)["rate"], ddof=1))) for d in DATASETS}
    return out


def draws(dataset):
    """(tool index, k, draw, reference indices) with the reference tools of step 11."""
    everything, names = data.load(dataset), table(dataset)["names"]
    for index, t in enumerate(everything):
        if not t.testable or t.name not in names:
            continue
        pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
        for k in (2, 4):
            for d in range(run_fleet.DRAWS[k]):
                pick = np.random.default_rng([13, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)
                yield names.index(t.name), k, d, [names.index(pool[i].name) for i in pick if pool[i].name in names]


def transport():
    out = {}
    for target in DATASETS:
        t, others = table(target), [d for d in DATASETS if d != target]
        forms = {}
        varied = [d for d in others if d != "nonastreda"]  # the load effect of Nonastreda itself may serve the others
        e = {d: load_effect(d) for d in (varied if target == "nonastreda" else others)}
        b, v = causes.average([x[0] for x in e.values()], [x[1] for x in e.values()])
        forms["load"] = dict(columns=t["load"][:, None], effect=[b], variance=[v], sources=list(e))
        if target != "nonastreda":
            s = settings_effects(varied[0])
            shared = [n for n in ("depth", "feed", "steel") if n in s]
            forms["settings"] = dict(columns=t["x"][:, [causes.SETTINGS.index(n) for n in shared]], effect=[s[n][0] for n in shared],
                                     variance=[s[n][1] for n in shared], sources=varied)
        for form, f in forms.items():
            rows = []
            for i, k, d, refs in draws(target):
                refs = [r for r in refs if np.isfinite(f["columns"][r]).all()]
                if not refs or not np.isfinite(f["columns"][i]).all():
                    continue
                base, moved = causes.transport(t["log_life"], f["columns"], f["effect"], refs, i)
                rows.append(dict(tool=t["names"][i], k=k, draw=d, without=abs(base - t["log_life"][i]), borrowed=abs(moved - t["log_life"][i])))
            mean = lambda k, w: {n: float(np.mean([r[w] for r in rows if r["tool"] == n and r["k"] == k])) for n in {r["tool"] for r in rows}}
            c = {k: compare(mean(k, "borrowed"), mean(k, "without")) | dict(without=float(np.mean(list(mean(k, "without").values())))) for k in (2, 4)}
            out[f"{target}, {form}"] = dict(effect=f["effect"], variance=f["variance"], sources=f["sources"], scores=c,
                                            passed=all(v["ratio"] <= 1 - MARGIN and v["better"] >= MOST for v in c.values()), rows=rows)
    return out


@lru_cache(maxsize=1)
def reading_tables():
    """{tool: [reading, node]} for MATWI and NASA: wear, load, its share at 50-100 Hz, vibration, sound."""
    from wp11_fleet.sensors import grades
    out = {}
    for d in ("nasa", "matwi"):
        s = extract_common.load(d, "series")
        exposure = grades(d, s["name"])[1]
        v = s["values"]
        x = np.column_stack([v[:, 0, 0], v[:, 0, 2] - v[:, 0, 0], v[:, 2, 0], v[:, 3, 0]])
        for t in (u.until_endpoint() for u in data.load(d)):  # as in D-053: up to the first reading after the limit
            i = np.flatnonzero(s["tool"] == full_name(t).split("/")[1])
            slot = np.searchsorted(np.array(t.exposure), exposure[i] - 1e-9 * t.exposure[-1])
            with np.errstate(all="ignore"):
                a = np.array([np.nanmedian(x[i[slot == j]], axis=0) if (slot == j).any() else np.full(4, np.nan) for j in range(len(t.exposure))])
            a = np.column_stack([t.wear, a])
            a = a[np.isfinite(a).all(axis=1)]
            if len(a) >= 5:
                out[full_name(t)] = a - np.r_[0, a[0, 1:]]  # sensors relative to the tool's first reading
    return out


def screen():
    """The simulation screen of D-054 with the number of tools and readings available here."""
    runs = [len(a) for a in reading_tables().values()]
    jobs = [(i, m, k, v, g, runs, LIFE_RUNS) for m in METHODS for k in ("G1", "G2", "G3") for v in run_discovery.VERSIONS for g in ("gamma", "lognormal") for i in range(REPLICATES)]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(run_discovery.one_simulation, jobs, chunksize=10))
    out = {}
    for m in METHODS:
        for v in run_discovery.VERSIONS:
            block = {}
            for g in ("gamma", "lognormal"):
                r = [x for x in rows if (x["method"], x["version"], x["generator"]) == (m, v, g)]
                share = {k: float(np.mean([x["load_edge"] for x in r if x["kind"] == k])) for k in ("G1", "G2", "G3")}
                block[g] = dict(precision=float(np.median([x["precision"] for x in r])), recall=float(np.median([x["recall"] for x in r])), load_edge_share=share)
            block["passes"] = all(b["precision"] >= 0.8 and b["recall"] >= 0.5 and b["load_edge_share"]["G1"] <= 0.1 for b in (block["gamma"], block["lognormal"]))
            out[f"{m}, {v}"] = block
    return dict(runs_per_tool=runs, replicates=REPLICATES, methods=out)


def one_graph(job):
    method, version, out = job
    return run_discovery.quietly(method, discovery.prepare([a for t, a in reading_tables().items() if t != out], version))


def graph():
    """Real readings, for the methods that passed the screen; an edge counts if it appears in 80% of the leave-one-tool-out runs."""
    passed = [tuple(k.split(", ")) for k, b in json.loads((RESULTS / "step-14-screen.json").read_text(encoding="utf-8"))["methods"].items() if b["passes"]]
    names, nodes, out = list(reading_tables()), ("wear", "load", "share 50-100 Hz", "vibration", "sound"), {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for m, v in passed:
            share = np.mean(list(pool.map(one_graph, [(m, v, n) for n in names])), axis=0)
            out[f"{m}, {v}"] = {f"{nodes[i]}{'(t-1)' if lag else ''} -> {nodes[j]}": float(share[i, j, lag]) for i, j, lag in zip(*np.nonzero(share >= 0.8))}
            out[f"{m}, {v}"]["share of runs with load(t-1) -> wear"] = float(share[discovery.LOAD_EDGE])
    return dict(tools=len(names), passed_screen=[", ".join(p) for p in passed], edges=out)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("effects", "transport", "screen", "graph"):
        r = globals()[part]()
        write(part, r)
        print(part, json.dumps({k: {a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v for k, v in r.items()}, indent=1), flush=True)
