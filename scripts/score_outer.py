"""Outer-test scores of the sealed forecasts (step 10). Refuses to run before the seal exists or if a file changed.

    .venv/Scripts/python.exe -B -m scripts.score_outer

Writes docs/hcdg/results/step-10-outer.json. scripts/recompute_outer.py repeats every number without this package.
"""

import json

import numpy as np

from scripts.predict_outer import CONFIG, OUT, model
from scripts.run_heads import RESULTS
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines

INCOMPLETE = {"nonastreda/T1", "nonastreda/T2", "nonastreda/T4"}  # D-014
RISKS, POINTS = np.round(np.arange(0.05, 1.0, 0.05), 2), np.arange(0, 1501, 100.0)


def gate(models, near_bias):
    """The G3 criteria of the handbook on the outer tests, reported as an engineering screen."""
    f, a = models["final"], models["A1rwWF"]
    d, e = ev.paired(f, a, "mae"), ev.paired(f, models["elapsed life"], "mae")
    r = dict(difference_to_A1rwWF_s=d["mean_s"], interval_s=d["ci95_s"], noninferior_25s=d["mean_s"] <= 25,
             improvement_10_percent=d["mean_s"] <= -0.1 * a["mae"], tools_better_than_elapsed=int(sum(v < 0 for v in e["per_tool"].values())),
             near_end_bias_s=near_bias, coverage90=f["coverage90"], width_s=f["width"],
             better_log_score_than_exposure_only=f["log_score"] < models["exposure-only"]["log_score"])
    r["passed"] = bool(r["noninferior_25s"] and r["tools_better_than_elapsed"] >= 6 and near_bias < 150
                       and abs(f["coverage90"] - 0.9) <= 0.05 and r["better_log_score_than_exposure_only"])
    return r


def reliability(forecasts, y):
    """Equal-tool share of queries whose true remaining life lies below each forecast quantile, and the probability
    each forecast gave to the times before the true one (within its 60 s bin: linear)."""
    pit = {}
    for (_, tool), f in forecasts.items():
        s = np.asarray(f["survival"], float)
        at = [(k, y[tool][e]) for k, e in enumerate(f["events"]) if e in y[tool]]
        pit[tool] = [float(1 - np.interp(t, ev.BIN_EDGES, s[k])) for k, t in at]
    levels = np.round(np.arange(0.05, 1.0, 0.05), 2)
    return dict(levels=levels.tolist(), observed=[float(np.mean([np.mean(np.array(v) <= p) for v in pit.values()])) for p in levels], pit=pit)


def scales(files):
    """Left-out error of each kind of evidence with 8 fit tools (inner splits) and 9 (outer), as section 22 asks."""
    config, out = json.loads(CONFIG.read_text(encoding="utf-8")), {}
    for role in ("inner", "outer"):
        for s in train.splits(role):
            _, heads, life = model(config, s.fold)
            c = train.fit_head(heads[0], s.fit).calibration
            out.setdefault(f"surface head, scale / slope (um), {len(s.fit)} tools", []).append(c.scale / c.slope)
            c = train.fit_life(life, s.fit).calibration
            for k, v in vars(c).items():
                if isinstance(v, float):
                    out.setdefault(f"life evidence, {k}, {len(s.fit)} tools", []).append(v)
    return {k: dict(median=float(np.median(v)), lowest=float(min(v)), highest=float(max(v))) for k, v in sorted(out.items())}


def run():
    files = {(d["fold"], d["tool"]): d for d in ev.sealed(OUT).values()}
    splits, y = train.splits("outer"), ev.truth()
    if set(files) != {(s.fold, s.predict) for s in splits} or any(list(s.fit) != files[s.fold, s.predict]["fit"] for s in splits):
        raise ValueError("the sealed forecasts do not cover the ten outer folds")
    f = {n: {k: d["models"][n] for k, d in files.items()} for n in ("final", "without force", "exposure-only", "direct regression")}
    f |= {n: baselines.stored(n, "outer") for n in ("A1rwWF", "A1rwWF+M3")}
    control = {(s.fold, s.predict): ev.controls(s) for s in splits}
    f |= {n: {k: c[key] for k, c in control.items()} for n, key in (("elapsed life", "elapsed"), ("constant", "constant"))}
    scores = {n: {k: ev.tool_scores(v, y[k[1]]) for k, v in d.items()} for n, d in f.items()}
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    others = [n for n in models if n != "final"]
    minus = {n: {m: ev.paired(models["final"], models[n], m) for m in ("mae", "interval_score", "log_score") if models[n].get(m) is not None} for n in others}
    late = {n: float(np.mean([np.mean([m - y[t][q] for q, m in zip(v["events"], v["mean"]) if q in y[t] and y[t][q] <= 600]) for (_, t), v in d.items()]))
            for n, d in f.items()}
    other = {}
    for p, name in (("power-90", "final, 90 um"), ("power-130", "final, 130 um"), ("isotonic-110", "final")):
        t = ev.truth(p)
        other[p] = dict(final=ev.equal_tool({k: ev.tool_scores(d["models"][name], t[k[1]]) for k, d in files.items()}),
                        elapsed=ev.equal_tool({(s.fold, s.predict): ev.tool_scores(ev.controls(s, p)["elapsed"], t[s.predict]) for s in splits}))
    alarms = {f"risk within {h} s": ev.alarm_curve({k: (v["events"], ev.risk(v, h)) for k, v in f["final"].items()}, y, RISKS) for h in (300, 600)}
    alarms |= {f"mean, {n}": ev.alarm_curve({k: (v["events"], -np.array(v["mean"])) for k, v in f[n].items()}, y, -POINTS[::-1])
               for n in ("final", "A1rwWF", "elapsed life")}
    complete = {n: ev.equal_tool({k: v for k, v in d.items() if k[1] not in INCOMPLETE}) for n, d in scores.items()}
    views = {v: ev.equal_tool({k: ev.tool_scores(dict(d["views"][v], events=d["models"]["final"]["events"]), y[k[1]]) for k, d in files.items()}) for v in next(iter(files.values()))["views"]}
    excluded = [q for d in files.values() for q in d["models"]["final"]["events"] if q not in y[d["tool"]]]
    return dict(scope="10 outer tests, 357 queries", models=models, minus=minus, near_end_bias_s=late, G3=gate(models, late["final"]),
                without_T1_T2_T4=complete, other_protocols=other, alarms=alarms, views=views,
                views_minus_elapsed={v: ev.paired(m, models["elapsed life"], "mae") for v, m in views.items()},
                reliability={n: reliability(f[n], y) for n in ("final", "exposure-only")}, error_scales=scales(files), forecasts_not_scored=excluded,
                query_ms={k[1]: d["query_ms"] for k, d in files.items()}, peak_memory_mb=max(d["peak_memory_mb"] for d in files.values()))


if __name__ == "__main__":
    r = run()
    (RESULTS / "step-10-outer.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    keys = ("log_score", "mae", "mae_median", "bias", "near_end_mae", "coverage90", "width", "interval_score")
    for label in ("models", "without_T1_T2_T4"):
        for n, v in r[label].items():
            print(f"{label:17s} {n:18s}", {k: round(v[k], 2) for k in keys if v.get(k) is not None})
    for n, d in r["minus"].items():
        print("final -", n, {m: (round(q["mean_s"], 2), [round(x, 2) for x in q["ci95_s"]], q["improved"]) for m, q in d.items()})
    print("per tool", {t: {n: round(r["models"][n]["per_tool"][t]["mae"]) for n in ("final", "A1rwWF", "elapsed life")} for t in r["models"]["final"]["per_tool"]})
    print("G3", json.dumps(r["G3"]))
    for v, m in r["views"].items():
        print(f"{v:42s}", {k: round(m[k], 2) for k in ("mae", "bias", "near_end_mae", "coverage90", "width")})
    print("reliability", list(zip(r["reliability"]["final"]["levels"], np.round(r["reliability"]["final"]["observed"], 2).tolist()))[1::2])
    for n, v in r["error_scales"].items():
        print(n, {k: round(x, 3) for k, x in v.items()})
    for p, d in r["other_protocols"].items():
        print(p, {n: (round(v["mae"]), round(v["coverage90"], 2)) for n, v in d.items()})
