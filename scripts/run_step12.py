"""Repair of the life evidence and force in the wear rate, on the inner splits (D-088, D-089, D-096).

    .venv/Scripts/python.exe -B -m scripts.run_step12 [wear|score|diagnose]

wear stores, per split, the frozen wear side's survival split by rate. score writes docs/hcdg/results/step-12-force-2.json (the first
round is in step-12-force.json).
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.interpolate import PchipInterpolator

from scripts.run_combinations import EXTRA, add, axis
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE
from scripts.run_robustness import chosen
from wp10_hcdg import eval as ev
from wp10_hcdg import filter as flt
from wp10_hcdg import rate, train
from wp10_hcdg.adapters import baselines, source
from wp10_hcdg.dynamics import clock
from wp10_hcdg.survival import reweight, summary

CACHE = source.ROOT / "artifacts/cache/step12"
XY = replace(FORCE, sources=(("force_xy", 0),))
# name: (force acts on, form of the likelihood, inputs)
CANDIDATES = {"frozen": ("life", None, FORCE), "F4": ("life", "flat", FORCE), "F3": ("life", "relative", FORCE),
              "F5": ("life", "relative mixed", FORCE), "F1": ("life", "variance", FORCE), "F2": ("life", "mixed", FORCE),
              "R1": ("rate", None, FORCE), "R2": ("rate", "mixed", FORCE)}
CHECKS = {"F4 without Fz": ("life", "flat", XY), "F2 without Fz": ("life", "mixed", XY), "R2 without Fz": ("rate", "mixed", XY), "no force": (None, None, None)}
WORKERS = 3


def with_photo():
    """Outer folds whose frozen model also reads the tool photo."""
    r = json.loads((RESULTS / "step-09-final.json").read_text(encoding="utf-8"))["chosen_by_fold"]
    return {int(f) for f, m in r.items() if m == "final"}


def path(s):
    return CACHE / f"{s.fold}-{s.predict.split('/')[1]}.npz"


def by_rate(table, q):
    """Survival at the table's knots for each rate node: [rate, knot]."""
    n = len(table.grid.rate)
    return np.einsum("krw,rw->rk", table.f.reshape(len(table.d), n, -1), q[:, :table.n])


def wear(tool):
    pick, photo, engine = chosen(), with_photo(), None
    for s in sorted((s for s in train.splits("inner") if s.predict == tool), key=lambda s: pick[s.fold][1]):
        if path(s).exists():
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        if engine is None or engine.process != process:
            engine = train.Forecaster(process)
        a = train.fit_head(spec, s.fit)
        after, weights = train.evidence(a, tool, engine.grid.wear), a.calibration.weights
        if s.fold in photo:
            b = train.fit_head(EXTRA["tool photo"], s.fit)
            after = add(axis(after, True), axis(train.evidence(b, tool, engine.grid.wear), False))
            weights = np.multiply.outer(weights, b.calibration.weights)
        start = prior.p * np.asarray(weights)[..., None, None]
        x, belief = zip(*((by_rate(engine.table, q), q.sum(axis=1)) for q in flt.marginals(start, engine.steps(tool), after)))
        CACHE.mkdir(parents=True, exist_ok=True)
        part = path(s).with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(part, x=np.stack(x).astype(np.float32), belief=np.stack(belief), knots=engine.table.d, rates=engine.grid.rate, c=c)
        os.replace(part, path(s))
    return tool


def curve(x, knots, c, s0):
    """Survival at the scored horizons from its values at the knots, as in SurvivalTable."""
    d = clock((s0 + ev.BIN_EDGES) / 1000, c) - clock(s0 / 1000, c)
    with np.errstate(over="ignore"):
        return PchipInterpolator(np.sqrt(knots), np.minimum.accumulate(x))(np.sqrt(d))


def forecast(s, acts_on, form, spec):
    f = dict(np.load(path(s)))
    x, knots, c = f["x"].astype(float), f["knots"], float(f["c"])
    events, exposure = train.pass_ends(s.predict)
    if acts_on == "life":
        fitted = train.fit_life(spec, s.fit)
        m, at, new = fitted.readings(s.predict)
        far = train._life_ridge(spec, s.fit, s.predict)[fitted.alpha][1]
    elif acts_on == "rate":
        fitted = rate.fit_rate(spec, s.fit, c)
        m, at, far, new = fitted.readings(s.predict)
    if acts_on and not fitted.calibration.usable:
        acts_on = None
    rows = []
    for k, now in enumerate(exposure):
        weight, total = np.ones(x.shape[1]), 1.0
        i = np.flatnonzero(new[:k + 1]) if acts_on else []
        if acts_on == "rate" and len(i):
            log = fitted.loglik(m[i], at[i], far[i], f["rates"], form)
            weight = np.exp(log - log.max())
            total = weight @ f["belief"][k]
        v = curve(weight @ x[k] / total, knots, c, now)
        if acts_on == "life" and len(i):
            ends = now / 1000 + (ev.BIN_EDGES[:-1] + ev.BIN_EDGES[1:]) / 2000
            log = lambda t: rate.life_loglik(fitted, m[i], at[i], far[i], t, form)
            v = reweight(v, log(ends), float(log(now / 1000)))
        rows.append(dict(survival=v, **summary(ev.BIN_EDGES, v), overflow=0.0, wear=0.0, wear_sd=0.0, rate=0.0))
    return train._collect(events, rows)


def one(job):
    s, name = job
    return name, (s.fold, s.predict), forecast(s, *(CANDIDATES | CHECKS)[name])


def gate(models):
    """H2 of D-088, and the choice among the candidates that pass."""
    base, out = models["frozen"], {}
    for n in CANDIDATES:
        cover = {t: v["coverage90"] for t, v in models[n]["per_tool"].items()}
        worst = min(cover, key=cover.get)
        out[n] = dict(worst_tool=worst, worst_coverage=cover[worst], error_change_s=models[n]["mae"] - base["mae"],
                      log_score_change=models[n]["log_score"] - base["log_score"])
        out[n]["passed"] = bool(cover[worst] >= 0.6 and out[n]["error_change_s"] <= 10 and out[n]["log_score_change"] <= 0.05)
    ok = [n for n in CANDIDATES if out[n]["passed"]]
    return dict(checks=out, chosen=train.select({n: models[n]["log_score"] for n in ok}, ok) if ok else None)


def score():
    y, stored = ev.truth(), baselines.stored("A1rwWF")
    jobs = [(s, n) for s in train.splits("inner") for n in CANDIDATES | CHECKS]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(one, jobs, chunksize=7))
    scores = {n: {k: ev.tool_scores(f, y[k[1]]) for m, k, f in done if m == n} for n in CANDIDATES | CHECKS}
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    near = {n: ev.equal_tool({k: v for k, v in d.items() if k in stored}) for n, d in scores.items()}
    a = ev.evaluate(stored)
    return dict(scope="90 inner splits, after the outer test (D-087)", models=models, gate=gate(models), on_40_pairs=near | {"A1rwWF": a},
                minus_frozen={n: {m: ev.paired(v, models["frozen"], m) for m in ("mae", "log_score", "interval_score")}
                              for n, v in models.items() if n != "frozen"},
                minus_A1rwWF={n: ev.paired(v, a, "mae") for n, v in near.items()})


def diagnose():
    """Why the candidates failed: leverage already in the calibration, and what force predicts about left-out tools."""
    splits, lever = train.splits("inner"), {}
    for s in splits:
        life = train.fit_life(FORCE, s.fit)
        far = train._life_ridge(FORCE, s.fit, s.predict)[life.alpha][1][life.readings(s.predict)[2]].mean()
        lever.setdefault(s.predict, []).append((far, rate.usual_leverage(FORCE, s.fit)))
    lever = {t: dict(zip(("forecast_tool", "in_calibration"), np.mean(v, axis=0).tolist())) for t, v in lever.items()}
    tools = tuple(sorted(ev.truth()))
    values = {"total life": {t: train._end(FORCE, t) for t in tools}, "log total life": {t: float(np.log(train._end(FORCE, t))) for t in tools},
              "log wear rate": rate.targets(tools, 1.0)}
    inputs, out = {t: rate._inputs(FORCE, t)[1:] for t in tools}, {}
    for name, y in values.items():
        fits, v = {t: rate._ridge(FORCE, tuple(u for u in tools if u != t), y, t) for t in tools}, np.array([y[t] for t in tools])
        keep = {t: inputs[t][1] & (inputs[t][0] < train._end(FORCE, t)) for t in tools}
        level = {a: np.array([fits[t][a][0][keep[t]].mean() for t in tools]) for a in train.LIFE_ALPHAS}
        a = min(level, key=lambda a: abs(level[a] - v).mean())
        out[name] = dict(penalty=a, correlation=float(np.corrcoef(level[a], v)[0, 1]), error_in_sd=float(abs(level[a] - v).mean() / v.std()),
                         predicted=dict(zip(tools, level[a].tolist())), truth=dict(zip(tools, v.tolist())))
    pair = [np.array([values[k][t] for t in tools]) for k in ("log total life", "log wear rate")]
    return dict(leverage=lever, force_on_left_out_tools=out, life_against_rate=float(np.corrcoef(*pair)[0, 1]))


def show(r):
    keys = ("mae", "bias", "near_end_mae", "coverage90", "width", "interval_score", "log_score")
    for n, v in r["models"].items():
        print(f"{n:14s}", {k: round(v[k], 2) for k in keys}, "40 pairs", round(r["on_40_pairs"][n]["mae"]))
        print(" " * 14, {t.split("/")[1]: (round(m["mae"]), round(m["coverage90"], 2)) for t, m in v["per_tool"].items()})
        if n in r["minus_frozen"]:
            print(" " * 14, {m: (round(q["mean_s"], 2), [round(x, 2) for x in q["ci95_s"]], q["improved"]) for m, q in r["minus_frozen"][n].items()})
    print(json.dumps(r["gate"], indent=1))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("wear", "score"):
        if part == "wear":
            with ProcessPoolExecutor(WORKERS) as pool:
                for t in pool.map(wear, sorted(ev.truth())):
                    print(t, flush=True)
        elif part == "diagnose":
            r = diagnose()
            (RESULTS / "step-12-diagnosis.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
            print({k: (round(v["correlation"], 2), round(v["error_in_sd"], 2)) for k, v in r["force_on_left_out_tools"].items()}, round(r["life_against_rate"], 2))
        else:
            r = score()
            (RESULTS / "step-12-force-2.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
            show(r)
