"""Candidate G2: force as evidence on total life, on top of stored forecasts of the inner splits (D-051, D-058).

    .venv/Scripts/python.exe -B -m scripts.run_life

Bases: exposure-only and the main model (from scripts.diagnose_gate). Writes docs/hcdg/results/step-09-life.json.
"""

import json

from scripts.diagnose_gate import collect
from scripts.run_heads import RESULTS
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines
from wp10_hcdg.heads import Spec

FORCE = Spec("force", (("force_abs", 0),))
VARIANTS = {"level and ratio": Spec("force", (("force_level", 0),)), "axis RMS": Spec("force", (("force_rms", 0),)),
            "all descriptors": FORCE, "all, averaged over a run": Spec("force", (("force_run", 0),)),
            "G_NN": Spec("force", (("force_abs", 0),), model="graph")}
KEYS = ("log_score", "mae", "mae_median", "bias", "near_end_mae", "coverage90", "width", "interval_score")


def compare(forecasts, base):
    """forecasts: {name: {(fold, tool): forecast}}. Scores, differences to `base`, and the 40 pairs with WP09."""
    y, stored = ev.truth(), baselines.stored("A1rwWF")
    scores = {n: {k: ev.tool_scores(f, y[k[1]]) for k, f in v.items()} for n, v in forecasts.items()}
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    near = {n: ev.equal_tool({k: v for k, v in s.items() if k in stored}) for n, s in scores.items()}
    reference = ev.evaluate(stored)
    return dict(models=models, on_40_pairs=near,
                minus_base={n: {m: ev.paired(v, models[base], m) for m in ("mae", "log_score")} for n, v in models.items() if n != base},
                minus_A1rwWF={n: ev.paired(v, reference, "mae") for n, v in near.items()})


def show(r):
    for n, v in r["models"].items():
        a = r["minus_A1rwWF"][n]
        print(f"{n:34s}", {k: round(v[k], 2) for k in KEYS}, f"| 40: {r['on_40_pairs'][n]['mae']:.0f}, - A1rwWF {a['mean_s']:.0f} {[round(x) for x in a['ci95_s']]} {a['improved']}")
        if n in r["minus_base"]:
            d = r["minus_base"][n]
            print(" " * 34, {m: (round(q["mean_s"], 3), [round(x, 2) for x in q["ci95_s"]], q["improved"]) for m, q in d.items()})


if __name__ == "__main__":
    done = collect()
    splits = {(s.fold, s.predict): s for s in train.splits("inner")}
    base = {n: {k: done[k[1]][k[0]][key] for k in splits} for n, key in (("exposure-only", "exposure_only"), ("main", "model"))}
    out = dict(base)
    for n, block in base.items():
        for v, spec in VARIANTS.items():
            if n == "main" or spec is FORCE:
                out[f"{n} + life: {v}"] = {k: train.add_life(f, splits[k].fit, k[1], spec) for k, f in block.items()}
    r = compare(out, "main")
    r["calibration"] = {f"{k[0]}/{k[1]}": dict(penalty=train.fit_life(FORCE, s.fit).alpha, **vars(train.fit_life(FORCE, s.fit).calibration))
                        for k, s in splits.items()}
    (RESULTS / "step-09-life.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    show(r)
    c = list(r["calibration"].values())
    print({k: [round(x, 3) for x in sorted(v[k] for v in c)[::22]] for k in c[0]})
