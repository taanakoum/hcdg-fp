"""The final model on one tool: every forecast with its full record (handbook sections 8 and 20).

    .venv/Scripts/python.exe -B -m scripts.forecast T3 --pass 20          one forecast, in words
    .venv/Scripts/python.exe -B -m scripts.forecast T3 --out T3.json      all forecasts of the tool, as records
    .venv/Scripts/python.exe -B -m scripts.forecast --check               all ten tools against the sealed forecasts

The model comes from configs/wp10_hcdg.json. A tool is forecast by the model of the outer fold that never saw it, and
its grades and endpoint are hidden before anything is fitted. --check reads no outcome of a forecast tool either. It
writes docs/hcdg/results/step-16-reproduced.json.
"""

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.predict_outer import CONFIG, OUT, model
from wp10_hcdg import eval as ev
from wp10_hcdg import record, train
from wp10_hcdg.adapters import source

RESULT = source.ROOT / "docs/hcdg/results/step-16-reproduced.json"


def final(tool):
    """(forecast dict, records) of the final model for one tool, which this process then knows no label of."""
    split = next(s for s in train.splits("outer") if s.predict == tool)
    train.hide(tool)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    clock, specs, life = model(config, split.fold)
    process, prior = train.fit_process(split.fit, clock, config["process"]["grade_rows"])
    fitted = [train.fit_head(h, split.fit) for h in specs]
    seal = json.loads((OUT / "SEAL.json").read_text(encoding="utf-8"))
    about = dict(name=config["model"], config_sha256=ev.digest(CONFIG), sealed_commit=seal["commit"], fold=split.fold,
                 trained_on=list(split.fit), clock=process.c, dispersion=process.kappa, grade_noise_um=process.noise)
    run = record.Recorded(train.Forecaster(process), prior, fitted, tool, life=train.fit_life(life, split.fit) if life else None, about=about)
    return run.run(), run.records


def compare(tool):
    """Largest difference between a fresh run and the sealed forecast of one tool."""
    f, records = final(tool)
    fold = records[0]["model"]["fold"]
    old = json.loads((OUT / f"fold-{fold}.json").read_text(encoding="utf-8"))
    sealed, out = old["models"]["final"], {}
    if old["tool"] != tool or sealed["events"] != f["events"]:
        raise SystemExit(f"{tool}: not the sealed queries")
    for k in ("mean", "median", "lo", "hi", "survival", "wear", "wear_sd", "rate"):
        out[k] = float(np.max(np.abs(np.asarray(f[k], float) - np.asarray(sealed[k], float))))
    used = [[[e["source"], *e["events"]] for e in r["evidence"]] for r in records]
    same = used == [t["used"] for t in old["trace"]] and [r["not_used"] for r in records] == [t["excluded"] for t in old["trace"]]
    return tool, dict(fold=fold, queries=len(records), largest_difference=out, same_evidence=same,
                      ms_per_forecast=float(np.median([r["compute_ms"] for r in records])),
                      flags=Counter(x for r in records for x in r["flags"]))


def words(r):
    """One record for a reader."""
    life, built, w, v = r["remaining_life_s"], r["built_up_from"], r["state"]["wear_um"], r["state"]["speed_um_per_ks"]
    reasons = Counter(r["not_used"].values())
    lines = [f"{r['query_id'].rsplit('/', 1)[0]}: {r['cutoff']['passes']} passes, {r['cutoff']['current_s']:.0f} s of cutting. "
             f"Model of fold {r['model']['fold']}, trained on the other {len(r['model']['trained_on'])} tools.",
             f"Remaining life to {r['limit_um']:g} um: {life['mean']:.0f} s (90% interval {life['q05']:.0f} to {life['q95']:.0f} s, median {life['q50']:.0f} s)",
             f"Limit reached within 300 s: {r['limit_reached_within'][300]:.0%}; within 600 s: {r['limit_reached_within'][600]:.0%}; "
             f"already reached: {r['alive']['probability_already_at_limit']:.0%}",
             f"Wear now {w['mean']:.0f} um ({w['q05']:.0f} to {w['q95']:.0f}); speed {v['mean']:.0f} um per 1,000 s ({v['q05']:.0f} to {v['q95']:.0f})",
             "Built up from: " + "; ".join(f"{k.replace('_', ' ')} {x['mean']:.0f} s ({x['q05']:.0f} to {x['q95']:.0f})" for k, x in built.items()),
             "Readings used: " + ", ".join(f"{n} x {s}" for s, n in Counter(e["source"] for e in r["evidence"]).items()),
             "Not used: " + (", ".join(f"{n} x {s}" for s, n in reasons.items()) or "none"),
             "Warnings: " + ("; ".join(r["flags"]) or "none")]
    return "\n".join(lines)


def main():
    a = argparse.ArgumentParser(description="Forecasts of the final model")
    a.add_argument("tool", nargs="?", help="T1 to T10")
    a.add_argument("--pass", dest="number", type=int, help="after how many passes; default: the last one")
    a.add_argument("--out", type=Path, help="write all records of the tool to this file")
    a.add_argument("--check", action="store_true", help="compare all ten tools with the sealed forecasts")
    a = a.parse_args()
    if a.check:
        ev.sealed(OUT)  # refuses if a sealed file changed
        with ProcessPoolExecutor(3, max_tasks_per_child=1) as pool:
            tools = dict(pool.map(compare, sorted(s.predict for s in train.splits("outer"))))
        worst = max(max(t["largest_difference"].values()) for t in tools.values())
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source.ROOT, capture_output=True, text=True, check=True).stdout.strip()
        RESULT.write_text(json.dumps(dict(commit=commit, config_sha256=ev.digest(CONFIG), largest_difference=worst,
                                          same_evidence=all(t["same_evidence"] for t in tools.values()), tools=tools), indent=1) + "\n",
                          encoding="utf-8", newline="\n")
        for t, r in tools.items():
            print(t, r["queries"], r["largest_difference"], r["same_evidence"], f"{r['ms_per_forecast']:.0f} ms", dict(r["flags"]))
        print("largest difference", worst)
        return
    if not a.tool:
        raise SystemExit("name a tool, for example T3")
    records = final(f"nonastreda/{a.tool}")[1]
    if a.out:
        a.out.write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"{len(records)} records written to {a.out}")
    else:
        if a.number is not None and not 1 <= a.number <= len(records):
            raise SystemExit(f"{a.tool} has passes 1 to {len(records)}")
        print(words(records[(a.number or len(records)) - 1]))


if __name__ == "__main__":
    main()
