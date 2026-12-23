"""Additions to the step 8 model, one at a time, on clean inner splits (step 9).

    .venv/Scripts/python.exe -B -m scripts.run_combinations [sensors|network|adapter ...]

An addition is kept only under D-034. Writes docs/hcdg/results/step-09-<group>.json.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from scripts.run_heads import CHIP_PHOTO, CHIP_WORK, RESULTS, wear_error
from scripts.run_robustness import chosen
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.heads import Spec

EXTRA = {"tool photo": Spec("tool photo", (("photo", 16),), 2.0), "force": Spec("force", (("force_abs", 0),), 2.0)}
WORKERS = 5
GROUPS = ("sensors", "network", "adapter")
INPUTS = Spec("ridge, same inputs", (CHIP_WORK, CHIP_PHOTO), 2.0)  # of the neural heads, D-038


def axis(tables, first):
    """Give each of two independent sources its own persistent-error axis."""
    return {k: t[:, None] if first else t[None] for k, t in tables.items()}


def add(a, b):
    return {k: a[k] + b[k] if k in a and k in b else a.get(k, b.get(k)) for k in {*a, *b}}


def one_tool(job):
    tool, group = job
    truth, pick, engines, out = ev.truth()[tool], chosen(), {}, []
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine = engines.setdefault(process, train.Forecaster(process))
        core = train.fit_head(spec, s.fit)
        main, w = train.evidence(core, tool, engine.grid.wear), core.calibration.weights
        out.append(("core", s.fold, ev.tool_scores(engine(prior, tool, after=main, scenarios=w), truth), {}))
        if group == "sensors":
            for name, extra in EXTRA.items():
                head = train.fit_head(extra, s.fit)
                more = axis(train.evidence(head, tool, engine.grid.wear), first=False)
                before, after = (more, axis(main, True)) if name == "force" else (None, add(axis(main, True), more))
                f = flat(engine, prior, tool, before, after, np.multiply.outer(w, head.calibration.weights))
                out.append((f"core + {name}", s.fold, ev.tool_scores(f, truth), {}))
            continue
        for other in (INPUTS, *neural(group)):
            head = train.fit_head(other, s.fit)
            f = engine(prior, tool, after=train.evidence(head, tool, engine.grid.wear), scenarios=head.calibration.weights)
            score = ev.tool_scores(f, truth) | wear_error(head.proxies(train.head_rows(other, tool)[0]), tool, other)
            out.append((other.name, s.fold, score, dict(
                parameters=getattr(head.ridge, "parameters", None), setting=head.alpha, rows=head.rows,
                calibration=head.calibration.record())))
    return tool, out


def neural(group):
    return [replace(INPUTS, name=f"{group}, seed {i}", model=group, seed=i) for i in range(3)]


def prefit(job):
    """One regression of the shared cache; the 90 splits need each of them up to six times."""
    start = time.perf_counter()
    train._ridge(*job)
    return time.perf_counter() - start


def flat(engine, prior, tool, before, after, w):
    """Forecaster with two error axes."""
    from wp10_hcdg import filter as flt
    events, exposure = train.pass_ends(tool)
    rows = flt.forecast(prior.p * w[:, :, None, None], engine.steps(tool), exposure, engine.table, before, after,
                        ev.BIN_EDGES)
    return train._collect(events, rows)


def run(group):
    tools = sorted({s.predict for s in train.splits("inner")})
    with ProcessPoolExecutor(WORKERS) as pool:
        if group != "sensors":
            full = {s.fit for s in train.splits("inner")}
            sets = sorted(full | {tuple(u for u in f if u != t) for f in full for t in f})
            jobs = [(spec, f, scope) for spec in neural(group) for f in sets for scope in train.ROW_SCOPES]
            took = list(pool.map(prefit, jobs, chunksize=4))
            print(f"{len(jobs)} fits, {np.median(took):.1f} s each", flush=True)
        done = list(pool.map(one_tool, [(t, group) for t in tools]))
    scores, notes = {}, {}
    for tool, rows in done:
        for name, fold, score, note in rows:
            scores.setdefault(name, {})[fold, tool] = score
            if note:
                notes.setdefault(name, []).append(dict(fold=fold, tool=tool, **note))
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    if group != "sensors":  # three seeds count as one model: average the scores, never pick a seed
        seeds = [v for n, v in scores.items() if "seed" in n]
        models[f"{group}, mean of 3 seeds"] = ev.equal_tool({k: {m: float(np.mean([s[k][m] for s in seeds]))
                                                                 for m in seeds[0][k]} for k in seeds[0]})
    base = models["core"]
    return dict(scope="all 90 inner splits, clean", models=models, fits=notes,
                minus_core={n: {m: ev.paired(v, base, m) for m in ("log_score", "mae")} for n, v in models.items() if n != "core"},
                admitted={n: v["log_score"] < base["log_score"] - train.TOLERANCE for n, v in models.items() if n != "core"})


if __name__ == "__main__":
    for group in sys.argv[1:] or GROUPS:
        r = run(group)
        (RESULTS / f"step-09-{group}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        for n, v in r["models"].items():
            print(f"{n:28s}", {k: round(v[k], 3) for k in ("log_score", "mae", "mae_median", "bias", "near_end_mae", "coverage90",
                               "width", "interval_score", "wear_mae") if v.get(k) is not None}, r["admitted"].get(n), flush=True)
