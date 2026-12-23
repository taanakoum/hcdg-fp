"""Causal discovery at run level: simulation screen, then the real tools (D-053 to D-055; MATWI and NASA: D-109 to D-112).

    .venv/Scripts/python.exe -B -m scripts.run_discovery [simulation|real|screen|graph ...]

Writes docs/hcdg/results/step-09-discovery-<part>.json for Nonastreda and step-14-<part>.json for MATWI and NASA. Exploratory: no forecast uses these graphs unless the forecast
comparison admits their inputs.
"""

import contextlib
import io
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from scripts.run_heads import RESULTS
from wp10_hcdg import discovery, features, train

VERSIONS = ("levels", "changes")
REPLICATES = {"rhino": 30}  # the others: 100
WORKERS = 4
FLEET_METHODS = ("pcmci_plus", "j_pcmci_plus", "lpcmci", "invariant_prediction", "dynotears")
FLEET_REPLICATES = 40
LIFE_RUNS = 12.5  # runs over which the generator of D-054 spreads a tool's life (Nonastreda has 10 to 15)


def run_table(tool):
    """[run, node] of one tool up to the first run that ends after its limit."""
    names, exposure = train.pass_ends(tool)
    passes, s = [e.rsplit("/", 1)[0] for e in names], train.series(tool)
    force, numbers = features.rows("force_abs", passes)[0], features.rows("chip_work", passes)[0]
    rms = force[:, :24].reshape(-1, 3, 8)[:, :, 1]
    grade = np.array([np.nan if v is None else v for v in s["grade"]])
    x = np.column_stack([grade, rms.mean(axis=1), rms[:, 0] - rms[:, 2], numbers[:, 0], numbers[:, 4]])
    runs = np.array([p.rsplit("B", 1)[0] for p in passes])
    order = list(dict.fromkeys(runs.tolist()))
    end = np.array([max(np.array(exposure)[runs == r]) for r in order])
    keep = min(int(np.searchsorted(end, s["endpoint_s"])) + 1, len(order))
    return np.array([np.nanmean(x[runs == r], axis=0) for r in order[:keep]])


def quietly(method, tools):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return discovery.METHODS[method](tools)


def one_simulation(job):
    seed, method, kind, version, generator, runs, *life = job
    tools = discovery.prepare(discovery.simulate(np.random.default_rng([seed, len(kind + version)]), kind, runs, generator, *life), version)
    return dict(method=method, kind=kind, version=version, generator=generator,
                **discovery.compare(quietly(method, tools), discovery.expected(kind)))


def simulation():
    runs = [len(run_table(t)) for t in tools_()]
    jobs = [(i, m, k, v, g, runs) for m in discovery.METHODS for k in ("G1", "G2", "G3") for v in VERSIONS
            for g in ("gamma", "lognormal") for i in range(REPLICATES.get(m, 100))]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one_simulation, jobs, chunksize=20))
    out = {}
    for m in discovery.METHODS:
        for v in VERSIONS:
            block = {}
            for g in ("gamma", "lognormal"):
                r = [x for x in rows if (x["method"], x["version"], x["generator"]) == (m, v, g)]
                share = {k: float(np.mean([x["load_edge"] for x in r if x["kind"] == k])) for k in ("G1", "G2", "G3")}
                block[g] = dict(precision=float(np.median([x["precision"] for x in r])), recall=float(np.median([x["recall"] for x in r])),
                                distance=float(np.mean([x["distance"] for x in r])), load_edge_share=share)
            block["passes"] = all(b["precision"] >= 0.8 and b["recall"] >= 0.5 and b["load_edge_share"]["G1"] <= 0.1
                                  for b in (block["gamma"], block["lognormal"]))
            block["power_for_load"] = min(block[g]["load_edge_share"]["G2"] for g in ("gamma", "lognormal"))
            out[f"{m}, {v}"] = block
    return dict(runs_per_tool=runs, replicates=100, replicates_rhino=REPLICATES["rhino"], methods=out)


def tools_():
    return sorted({s.predict for s in train.splits("inner")}, key=lambda t: int(t.split("T")[1]))


def one_real(job):
    method, version, out = job
    tools = [run_table(t) for t in tools_() if t != out]
    return quietly(method, discovery.prepare(tools, version))


def real():
    names, done = tools_(), {}
    jobs = [(m, v, t) for m in discovery.METHODS for v in VERSIONS for t in names]
    with ProcessPoolExecutor(WORKERS) as pool:
        for job, a in zip(jobs, pool.map(one_real, jobs)):
            done.setdefault(f"{job[0]}, {job[1]}", []).append(a)
    label = [[[f"{p}(t-{lag}) -> {c}(t)" if lag else f"{p}(t) -> {c}(t)" for lag in (0, 1)] for c in discovery.OBSERVED]
             for p in discovery.OBSERVED]
    share = {n: np.mean(a, axis=0) for n, a in done.items()}
    return dict(left_out=names, edges={n: {label[i][j][k]: float(s[i, j, k]) for i, j, k in zip(*np.nonzero(s))} for n, s in share.items()},
                stable={n: [label[i][j][k] for i, j, k in zip(*np.nonzero(s >= 0.8))] for n, s in share.items()})


@lru_cache(maxsize=1)
def reading_tables():
    """{tool: [reading, node]} for MATWI and NASA: wear, load, its share at 50-100 Hz, vibration, sound."""
    from scripts import extract_common
    from scripts.run_step13 import full_name
    from wp11_fleet import data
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


def fleet_simulation():
    """The simulation screen of D-054 with the number of tools and readings available here."""
    runs = [len(a) for a in reading_tables().values()]
    jobs = [(i, m, k, v, g, runs, LIFE_RUNS) for m in FLEET_METHODS for k in ("G1", "G2", "G3") for v in VERSIONS for g in ("gamma", "lognormal") for i in range(FLEET_REPLICATES)]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(one_simulation, jobs, chunksize=10))
    out = {}
    for m in FLEET_METHODS:
        for v in VERSIONS:
            block = {}
            for g in ("gamma", "lognormal"):
                r = [x for x in rows if (x["method"], x["version"], x["generator"]) == (m, v, g)]
                share = {k: float(np.mean([x["load_edge"] for x in r if x["kind"] == k])) for k in ("G1", "G2", "G3")}
                block[g] = dict(precision=float(np.median([x["precision"] for x in r])), recall=float(np.median([x["recall"] for x in r])), load_edge_share=share)
            block["passes"] = all(b["precision"] >= 0.8 and b["recall"] >= 0.5 and b["load_edge_share"]["G1"] <= 0.1 for b in (block["gamma"], block["lognormal"]))
            out[f"{m}, {v}"] = block
    return dict(runs_per_tool=runs, replicates=FLEET_REPLICATES, methods=out)


def one_fleet(job):
    method, version, out = job
    return quietly(method, discovery.prepare([a for t, a in reading_tables().items() if t != out], version))


def fleet_real():
    """Real readings, for the methods that passed the screen; an edge counts if it appears in 80% of the leave-one-tool-out runs."""
    passed = [tuple(k.split(", ")) for k, b in json.loads((RESULTS / "step-14-screen.json").read_text(encoding="utf-8"))["methods"].items() if b["passes"]]
    names, nodes, out = list(reading_tables()), ("wear", "load", "share 50-100 Hz", "vibration", "sound"), {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for m, v in passed:
            share = np.mean(list(pool.map(one_fleet, [(m, v, n) for n in names])), axis=0)
            out[f"{m}, {v}"] = {f"{nodes[i]}{'(t-1)' if lag else ''} -> {nodes[j]}": float(share[i, j, lag]) for i, j, lag in zip(*np.nonzero(share >= 0.8))}
            out[f"{m}, {v}"]["share of runs with load(t-1) -> wear"] = float(share[discovery.LOAD_EDGE])
    return dict(tools=len(names), passed_screen=[", ".join(p) for p in passed], edges=out)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("simulation", "real"):
        r = dict(simulation=simulation, real=real, screen=fleet_simulation, graph=fleet_real)[part]()
        name = f"step-14-{part}" if part in ("screen", "graph") else f"step-09-discovery-{part}"
        (RESULTS / f"{name}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        for n, v in r[dict(simulation="methods", real="stable", screen="methods", graph="edges")[part]].items():
            print(n, json.dumps(v), flush=True)
