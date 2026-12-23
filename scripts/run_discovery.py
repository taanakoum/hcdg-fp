"""Causal discovery at run level: simulation screen, then the real tools (D-053 to D-055).

    .venv/Scripts/python.exe -B -m scripts.run_discovery [simulation|real ...]

Writes docs/hcdg/results/step-09-discovery-<part>.json. Exploratory: no forecast uses these graphs unless the forecast
comparison admits their inputs.
"""

import contextlib
import io
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.run_heads import RESULTS
from wp10_hcdg import discovery, features, train

VERSIONS = ("levels", "changes")
REPLICATES = {"rhino": 30}  # the others: 100
WORKERS = 4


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


if __name__ == "__main__":
    for part in sys.argv[1:] or ("simulation", "real"):
        r = dict(simulation=simulation, real=real)[part]()
        (RESULTS / f"step-09-discovery-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        for n, v in (r["methods"] if part == "simulation" else r["stable"]).items():
            print(n, json.dumps(v), flush=True)
