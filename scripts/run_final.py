"""The model of step 9 on the inner splits: nested choice, gates, comparators, alarms and other limits.

    .venv/Scripts/python.exe -B -m scripts.run_final

Readings outside the training range are masked (D-070, D-076). Writes docs/hcdg/results/step-09-final.json.
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from scripts.diagnose_gate import one_tool
from scripts.run_combinations import EXTRA, add, axis
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE, KEYS
from scripts.run_robustness import chosen
from scripts.run_structure import slim
from wp10_hcdg import eval as ev
from wp10_hcdg import filter as flt
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines, source
from wp10_hcdg.heads import Spec
from wp10_hcdg.survival import SurvivalTable, summary

DIRECT = Spec("direct", (("force_abs", 0), ("chip_work", 0)))
LADDER = ("main", "main + life", "final")  # final: surface head + tool-photo head + force on total life
LIMITS = {"power-110": 110.0, "power-90": 90.0, "power-130": 130.0}
WEAR = {"main": "surface", "main + life": "surface", "final": "surface + tool photo"}
CACHE = source.ROOT / "artifacts/cache/final"
RISKS, POINTS = np.round(np.arange(0.05, 1.0, 0.05), 2), np.arange(0, 1501, 100.0)


def wear_side(tool):
    """{(wear model, protocol, fold): forecast} without force: surface head, with and without the tool photo."""
    path = CACHE / f"{tool.split('/')[1]}.pkl"
    if path.exists():
        return tool, pickle.loads(path.read_bytes())
    pick, engines, out = chosen(), {}, {}
    events, exposure = train.pass_ends(tool)
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        if process not in engines:
            engine = train.Forecaster(process)
            engines[process] = engine, {n: SurvivalTable(engine.grid, process, v, train.LONGEST_S) for n, v in LIMITS.items()}
        engine, tables = engines[process]
        a, b = train.fit_head(spec, s.fit), train.fit_head(EXTRA["tool photo"], s.fit)
        first = train.evidence(a, tool, engine.grid.wear)
        both = add(axis(first, True), axis(train.evidence(b, tool, engine.grid.wear), False))
        w = a.calibration.weights
        for model, after, weights in (("surface", first, w), ("surface + tool photo", both, np.multiply.outer(w, b.calibration.weights))):
            rows = {n: [] for n in LIMITS}
            start = prior.p * np.asarray(weights)[..., None, None]
            for k, q in enumerate(flt.marginals(start, engine.steps(tool), after)):
                for n, table in tables.items():
                    curve = table(q, exposure[k], ev.BIN_EDGES)
                    rows[n].append(dict(survival=curve, **summary(ev.BIN_EDGES, curve), **flt.moments(q, engine.grid)))
            for n in LIMITS:
                out[model, n, s.fold] = slim(train._collect(events, rows[n]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return tool, out


def ladder(scores):
    """{outer fold: model} by the rule of D-074 on that fold's own inner splits."""
    out = {}
    for fold in range(10):
        keep = LADDER[0]
        for new in LADDER[1:]:
            a, b = ({t: m for (f, t), m in scores[n].items() if f == fold} for n in (new, keep))
            d = [a[t]["mae"] - b[t]["mae"] for t in a]
            worse = np.mean([a[t]["log_score"] - b[t]["log_score"] for t in a])
            if np.mean(d) <= -10 and np.mean(np.array(d) < 0) > 0.5 and worse <= 0.05:
                keep = new
        out[fold] = keep
    return out


def run():
    splits, y, stored = train.splits("inner"), ev.truth(), baselines.stored("A1rwWF")
    f = {n: {} for n in (*LADDER, "exposure-only", "direct regression", "elapsed life")}
    with ProcessPoolExecutor(3) as pool:
        wear = dict(pool.map(wear_side, sorted(y)))
    for s in splits:
        k = s.fold, s.predict
        f["exposure-only"][k] = one_tool(s.predict)[1][s.fold]["exposure_only"]
        for n in LADDER:
            base = wear[s.predict][WEAR[n], "power-110", s.fold]
            f[n][k] = base if n == "main" else train.add_life(base, s.fit, s.predict, FORCE)
        f["direct regression"][k] = train.direct(s, DIRECT)
        f["elapsed life"][k] = ev.controls(s)["elapsed"]
    scores = {n: {k: ev.tool_scores(v, y[k[1]]) for k, v in d.items()} for n, d in f.items()}
    picks = ladder(scores)
    scores["chosen per fold"] = {k: scores[picks[k[0]]][k] for k in scores["main"]}
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    near = {n: ev.equal_tool({k: v for k, v in d.items() if k in stored}) for n, d in scores.items()}
    a = ev.evaluate(stored)
    name = "chosen per fold"
    minus = {o: {m: ev.paired(models[name], models[o], m) for m in ("mae", "log_score") if models[o].get(m) is not None}
             for o in ("main", "exposure-only", "direct regression", "elapsed life")}
    against = {m: ev.paired(near[name], a, m) for m in ("mae", "interval_score")}
    beats = sum(v < 0 for v in minus["elapsed life"]["mae"]["per_tool"].values())
    late = near_end_bias(f, picks, y)
    gate = dict(
        difference_to_A1rwWF_s=against["mae"]["mean_s"], interval_s=against["mae"]["ci95_s"],
        noninferior_25s=against["mae"]["mean_s"] <= 25, improvement_10_percent=against["mae"]["mean_s"] <= -0.1 * a["mae"],
        tools_better_than_elapsed=int(beats), near_end_bias_s=late, coverage90=models[name]["coverage90"], width_s=models[name]["width"],
        better_log_score_than_exposure_only=minus["exposure-only"]["log_score"]["mean_s"] < 0)
    gate["passed"] = bool(gate["noninferior_25s"] and beats >= 6 and late < 150 and abs(gate["coverage90"] - 0.9) <= 0.05
                          and gate["better_log_score_than_exposure_only"])
    incomplete = {"nonastreda/T1", "nonastreda/T2", "nonastreda/T4"}  # D-014
    complete = {n: ev.equal_tool({k: v for k, v in scores[n].items() if k[1] not in incomplete}) for n in (name, "elapsed life", "main")}
    complete["A1rwWF, 40 pairs"] = ev.equal_tool({k: ev.tool_scores(v, y[k[1]]) for k, v in stored.items() if k[1] not in incomplete})
    complete[f"{name}, 40 pairs"] = ev.equal_tool({k: v for k, v in scores[name].items() if k in stored and k[1] not in incomplete})
    curves = {}
    for label, pairs in (("all", set(scores["main"])), ("40 pairs", set(stored))):
        own = {k: f[picks[k[0]]][k] for k in pairs}
        for h in (300, 600):
            curves[f"risk within {h} s, {label}"] = ev.alarm_curve({k: (v["events"], ev.risk(v, h)) for k, v in own.items()}, y, RISKS)
        curves[f"mean, {label}"] = ev.alarm_curve({k: (v["events"], -np.array(v["mean"])) for k, v in own.items()}, y, -POINTS[::-1])
        curves[f"elapsed life, {label}"] = ev.alarm_curve({k: (f["elapsed life"][k]["events"], -np.array(f["elapsed life"][k]["mean"])) for k in pairs}, y, -POINTS[::-1])
    curves["A1rwWF mean, 40 pairs"] = ev.alarm_curve({k: (v["events"], -np.array(v["mean"])) for k, v in stored.items()}, y, -POINTS[::-1])
    other = {}
    for protocol in ("power-90", "power-130", "isotonic-110"):
        t = ev.truth(protocol)
        limit = LIMITS.get(protocol, train.LIMIT)
        own = {}
        for s in splits:
            base = wear[s.predict][WEAR[picks[s.fold]], protocol if protocol in LIMITS else "power-110", s.fold]
            own[s.fold, s.predict] = base if picks[s.fold] == "main" else train.add_life(base, s.fit, s.predict, replace(FORCE, limit=limit))
        other[protocol] = dict(chosen=ev.equal_tool({k: ev.tool_scores(v, t[k[1]]) for k, v in own.items()}),
                               elapsed=ev.equal_tool({(s.fold, s.predict): ev.tool_scores(ev.controls(s, protocol)["elapsed"], t[s.predict]) for s in splits}))
    return dict(scope="90 inner splits; 40 pairs where stored WP09 forecasts exist", chosen_by_fold=picks, models=models, on_40_pairs=near | {"A1rwWF": a},
                minus=minus, minus_A1rwWF=against, G3=gate, without_T1_T2_T4=complete, alarms=curves, other_protocols=other)


def near_end_bias(f, picks, y):
    """Equal-tool signed error of the mean in the last 600 s."""
    tools = {}
    for k in f["main"]:
        v = f[picks[k[0]]][k]
        e = [m - y[k[1]][n] for n, m in zip(v["events"], v["mean"]) if n in y[k[1]] and y[k[1]][n] <= 600]
        tools.setdefault(k[1], []).append(np.mean(e))
    return float(np.mean([np.mean(v) for v in tools.values()]))


if __name__ == "__main__":
    r = run()
    (RESULTS / "step-09-final.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("chosen per fold", r["chosen_by_fold"])
    for label in ("models", "on_40_pairs", "without_T1_T2_T4"):
        for n, v in r[label].items():
            print(f"{label:18s} {n:26s}", {k: round(v[k], 2) for k in KEYS if v.get(k) is not None})
    for n, d in r["minus"].items():
        print("chosen -", n, {m: (round(q["mean_s"], 3), [round(x, 2) for x in q["ci95_s"]], q["improved"]) for m, q in d.items()})
    print("chosen - A1rwWF", {m: (round(q["mean_s"], 1), [round(x) for x in q["ci95_s"]], q["improved"]) for m, q in r["minus_A1rwWF"].items()})
    print("G3", json.dumps(r["G3"]))
    for p, d in r["other_protocols"].items():
        print(p, {n: (round(v["mae"]), round(v["coverage90"], 2)) for n, v in d.items()})
    for n, c in r["alarms"].items():
        print(n, [(x["level"], round(x["missed"], 2), round(x["premature"], 2), x["mean_lead_s"] and round(x["mean_lead_s"])) for x in c[1::3]])
