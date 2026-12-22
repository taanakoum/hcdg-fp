"""Exposure-only forecasts, forecasts from past inspections, and WP09's inspection baseline, on all inner splits.

    .venv/Scripts/python.exe -B -m scripts.run_no_sensor

Writes docs/hcdg/results/step-06-no-sensor.json. A grade is used only by forecasts made after its photo was taken.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import hmm, source
from wp10_hcdg.numerics import student_t

OUT = source.ROOT / "docs/hcdg/results/step-06-no-sensor.json"
CANDIDATES = [f"c={c:g}, {s}" for s, c in product(train.GRADE_SCOPES, train.CLOCKS)]


def candidate(job):
    """All inner splits for one clock and grade scope."""
    scope, c = job
    splits = train.splits("inner")
    truth, engines, rows = ev.truth(), {}, []
    for s in sorted(splits, key=lambda s: s.predict):
        process, prior = train.fit_process(s.fit, c, scope)
        engine = engines.setdefault(process.kappa, train.Forecaster(process))
        own = train.series(s.predict)["grade"]
        grades = {k: student_t(y - engine.grid.wear, process.noise)[None] for k, y in enumerate(own) if y is not None}
        row = dict(fold=s.fold, tool=s.predict, kappa=process.kappa, noise=process.noise, prior=prior.summary)
        for name, after in (("exposure", None), ("inspection", grades)):
            f = engine(prior, s.predict, after=after)
            row[name] = ev.tool_scores(f, truth[s.predict]) | dict(
                worst_tail=max(f["tail_mass"]), worst_overflow=max(f["overflow"][:len(truth[s.predict])]))
        rows.append(row)
    return rows


def wp09_inspection():
    """WP09's own inspection model, called unchanged. It gives a median and an 80% interval."""
    m, truth, out = hmm.module("wp09.inspection"), ev.truth(), {}
    for s in train.splits("inner"):
        fit = {}
        for t in s.fit:
            r = train.series(t)
            pts = [(a, y) for a, y in zip(r["exposure_s"], r["grade"]) if y is not None and a <= r["endpoint_s"]]
            fit[t] = tuple(map(np.array, zip(*pts)))
        prior = m.fit_prior(fit, 3 * max(train.series(t)["endpoint_s"] for t in s.fit))
        r = train.series(s.predict)
        events, readings = [], {}
        for e, a, y in zip(r["events"], r["exposure_s"], r["grade"]):
            name = e.split("/")[1]
            events += [dict(event_id=f"{name}/end", kind="pass_end", tau_s=a),
                       dict(event_id=f"{name}/image", kind="inspection", tau_s=a)]
            if y is not None:
                readings[f"{name}/end"] = y
        rows = m.forecast_tool(prior, events, readings, 110.0, seed=s.fold)
        f = dict(events=[f"nonastreda/{x[0]}" for x in rows], mean=[x[2] for x in rows], median=[x[2] for x in rows],
                 lo=[x[3] for x in rows], hi=[x[4] for x in rows])
        score = ev.tool_scores(f, truth[s.predict])
        out[s.fold, s.predict] = {k: score[k] for k in ("n", "mae", "mae_median", "bias", "near_end_mae")}
    return ev.equal_tool(out)


def run():
    jobs = list(product(train.GRADE_SCOPES, train.CLOCKS))
    with ProcessPoolExecutor(5) as pool:
        wp09 = pool.submit(wp09_inspection)
        rows = dict(zip(CANDIDATES, pool.map(candidate, jobs)))
        wp09 = wp09.result()
    out = dict(scope="all 90 inner splits", wp09_inspection=wp09)
    for kind in ("exposure", "inspection"):
        scores = {n: {(r["fold"], r["tool"]): r[kind] for r in v} for n, v in rows.items()}
        chosen = {}
        for fold in range(10):
            mean = {n: float(np.mean([m["log_score"] for (f, _), m in v.items() if f == fold])) for n, v in scores.items()}
            chosen[fold] = train.select(mean, CANDIDATES)
        picked = {k: scores[chosen[k[0]]][k] for k in next(iter(scores.values()))}
        registered = {(s.fold, s.predict) for s in train.splits("inner", registered_only=True)}
        out[kind] = dict(chosen_by_fold=chosen, selected=ev.equal_tool(picked),
                         selected_on_40_registered=ev.equal_tool({k: v for k, v in picked.items() if k in registered}),
                         candidates={n: ev.equal_tool(v) for n, v in scores.items()})
    out["fits"] = {n: [{k: r[k] for k in ("fold", "tool", "kappa", "noise", "prior")} for r in v]
                   for n, v in rows.items()}
    return out


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")

    def show(name, v):
        print(f"{name:42s}", {k: round(x, 3) for k, x in v.items() if isinstance(x, (int, float))})
    show("WP09 inspection", r["wp09_inspection"])
    for kind in ("exposure", "inspection"):
        for n, v in r[kind]["candidates"].items():
            show(f"{kind}: {n}", v)
        show(f"{kind}: selected", r[kind]["selected"])
        show(f"{kind}: selected, 40 pairs", r[kind]["selected_on_40_registered"])
        print(r[kind]["chosen_by_fold"])
    for n, v in r["fits"].items():
        print(n, sorted({(x["kappa"], x["noise"]) for x in v}), v[0]["prior"])
