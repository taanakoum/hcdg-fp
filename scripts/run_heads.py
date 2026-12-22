"""One observation head at a time on all inner splits (step 7).

    .venv/Scripts/python.exe -B -m scripts.run_heads [group ...]

Writes docs/hcdg/results/step-07-<group>.json. The clock of each outer fold is the one the exposure-only model chose,
so every difference to exposure-only comes from the sensor.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import source
from wp10_hcdg.heads import Spec

RESULTS = source.ROOT / "docs/hcdg/results"
BASE = Spec("chip+work+photo", (("chip_work", 0), ("photo", 16)))
GROUPS = {
    "sources": [Spec("chip", (("chip", 0),)), Spec("work", (("work", 0),)), Spec("chip+work", (("chip_work", 0),)),
                Spec("force", (("force", 0),)), Spec("photo", (("photo", 16),)), Spec("photo, 32", (("photo", 32),)),
                Spec("force+photo", (("photo", 16), ("force", 0))), BASE,
                Spec("chip+work+force", (("chip_work", 0), ("force", 0))),
                Spec("chip+work+photo+force", (("chip_work", 0), ("photo", 16), ("force", 0)))],
}
BEST = Spec("chip+work", (("chip_work", 0),))
GROUPS["variants"] = [
    BEST, *(replace(s, name=f"{s.name}: {label}", **change) for s in (BEST, BASE) for label, change in {
        "errors independent": dict(discount=False), "gaussian errors": dict(nu=200.0),
        "same-unit differences x0.5": dict(difference=0.5), "same-unit differences x2": dict(difference=2.0)}.items()),
    *(replace(s, name=f"{s.name}: {k}", structure=k) for s in (BEST, BASE) for k in ("unit_offset", "unit_rate")),
    replace(BEST, name="control: another tool's chip+work", swap=True),
    Spec("control: block and exposure", (("clock", 0),))]
GROUPS["surfaces"] = [Spec(f"{n} photo, {k}", ((f"{n}_photo", k),)) for n in ("work", "chip") for k in (8, 16, 32)] + [
    Spec("work photo, 16 + numbers", (("chip_work", 0), ("work_photo", 16))),
    Spec("chip+work + chip photo, 8", (("chip_work", 0), ("chip_photo", 8))),
    Spec("chip+work + both photos, 8", (("chip_work", 0), ("chip_photo", 8), ("work_photo", 8))),
    Spec("all photos", (("chip_work", 0), ("chip_photo", 8), ("work_photo", 8), ("photo", 16))),
    Spec("all photos + force", (("chip_work", 0), ("chip_photo", 8), ("work_photo", 8), ("photo", 16), ("force", 0)))]
GROUPS["differences"] = [Spec(f"{n}, differences x{d:g}", src, d) for d in (2.0, 8.0, 32.0) for n, src in {
    "chip+work": (("chip_work", 0),), "chip+work + chip photo": (("chip_work", 0), ("chip_photo", 8))}.items()]
GROUPS["text"] = [Spec(f"{kind} {part}", ((f"{kind}_{part}", k),)) for kind, k in (("log", 0), ("text", 8))
                  for part in ("work", "chip", "force")] + [
    Spec("log work+chip", (("log_work", 0), ("log_chip", 0))), Spec("text work+chip", (("text_work", 8), ("text_chip", 8)))]


CHIP_WORK, CHIP_PHOTO = ("chip_work", 0), ("chip_photo", 8)
SHORTLIST = [Spec("chip+work", (CHIP_WORK,)), Spec("chip+work, differences x2", (CHIP_WORK,), 2.0),
             Spec("chip+work + chip photo, differences x2", (CHIP_WORK, CHIP_PHOTO), 2.0),
             Spec("all photos, differences x2", (CHIP_WORK, CHIP_PHOTO, ("work_photo", 8), ("photo", 16)), 2.0)]
ORDER = [f"{n}, c={c:g}" for n in ("exposure-only", *(s.name for s in SHORTLIST)) for c in train.CLOCKS]  # D-032


def clocks():
    chosen = json.loads((RESULTS / "step-06-no-sensor.json").read_text(encoding="utf-8"))["exposure"]["chosen_by_fold"]
    return {int(k): (float(v.split(",")[0][2:]), v.split(", ")[1]) for k, v in chosen.items()}


def wear_error(z, tool, spec):
    _, valid, y, early, _ = train.head_rows(spec, tool)
    use = valid & np.isfinite(y) & early
    e = z[use] - y[use]
    return dict(wear_mae=float(abs(e).mean()), wear_bias=float(e.mean()), wear_sd=float(e.std()))


def one_tool(job):
    """Every requested head on the inner splits that predict one tool (its transitions are then built once)."""
    tool, specs, fixed = job
    clock = clocks() if fixed is None else dict.fromkeys(range(10), (fixed, "all passes"))
    label = "" if fixed is None else f", c={fixed:g}"
    truth, engines, out = ev.truth()[tool], {}, []
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        process, prior = train.fit_process(s.fit, *clock[s.fold])
        engine = engines.setdefault(process, train.Forecaster(process))
        out.append(("exposure-only" + label, s.fold, ev.tool_scores(engine(prior, tool), truth), None))
        for spec in specs:
            head = train.fit_head(spec, s.fit)
            f = engine(prior, tool, after=train.evidence(head, tool, engine.grid.wear),
                       scenarios=head.calibration.weights)
            score = ev.tool_scores(f, truth) | wear_error(head.proxies(train.head_rows(spec, tool)[0]), tool, spec)
            out.append((spec.name + label, s.fold, score, dict(alpha=head.alpha, rows=head.rows, oof_error=head.error,
                                                       calibration=head.calibration.record())))
    return tool, out


def run(specs, clock=(None,), base="exposure-only"):
    tools = sorted({s.predict for s in train.splits("inner")})
    with ProcessPoolExecutor(5) as pool:
        done = list(pool.map(one_tool, [(t, specs, c) for c in clock for t in tools]))
    scores, fits = {}, {}
    for tool, rows in done:
        for name, fold, score, fit in rows:
            scores.setdefault(name, {})[fold, tool] = score
            if fit:
                fits.setdefault(name, []).append(dict(fold=fold, tool=tool, **fit))
    summary = {n: ev.equal_tool(v) for n, v in scores.items()}
    if base != "exposure-only":
        by_fold = {f: {n: float(np.mean([m["log_score"] for (g, _), m in v.items() if g == f])) for n, v in scores.items()}
                   for f in range(10)}
        chosen = {f: train.select(v, base) for f, v in by_fold.items()}
        picked = {k: scores[chosen[k[0]]][k] for k in scores[base[0]]}
        near = {(s.fold, s.predict) for s in train.splits("inner", registered_only=True)}
        return dict(scope="all 90 inner splits", order=base, chosen_by_fold=chosen, selected=ev.equal_tool(picked),
                    selected_on_40_registered=ev.equal_tool({k: v for k, v in picked.items() if k in near}),
                    without_incomplete_clocks=ev.equal_tool({k: v for k, v in picked.items()
                                                             if k[1].split("/")[1] not in ("T1", "T2", "T4")}),
                    by_fold=by_fold, models=summary, fits=fits)
    base = summary["exposure-only"]
    return dict(scope="all 90 inner splits", models=summary, fits=fits,
                against_exposure_only={n: {m: ev.paired(v, base, m) for m in ("log_score", "mae", "interval_score")}
                                       for n, v in summary.items() if n != "exposure-only"},
                by_fold={n: {f: float(np.mean([m["log_score"] for (g, _), m in v.items() if g == f])) for f in range(10)}
                         for n, v in scores.items()})


def show(r):
    for n, v in sorted(r["models"].items(), key=lambda kv: kv[1]["log_score"]):
        print(f"{n:34s}", {k: round(v[k], 3) for k in ("log_score", "mae", "mae_median", "bias", "near_end_mae", "coverage90",
                                                      "width", "interval_score", "wear_mae", "wear_bias") if v.get(k) is not None},
              r.get("against_exposure_only", {}).get(n, {}).get("log_score", {}).get("improved"))


if __name__ == "__main__":
    for group in sys.argv[1:] or [*GROUPS, "shortlist"]:
        r = run(SHORTLIST, train.CLOCKS, ORDER) if group == "shortlist" else run(GROUPS[group])
        (RESULTS / f"step-07-{group}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        show(r)
        if "selected" in r:
            for k in ("selected", "selected_on_40_registered", "without_incomplete_clocks"):
                print(k, {m: round(v, 3) for m, v in r[k].items() if isinstance(v, float)})
            print(r["chosen_by_fold"])
