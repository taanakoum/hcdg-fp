"""Score the stored WP09 forecasts and the simple controls on inner splits.

    .venv/Scripts/python.exe -B -m scripts.run_baselines

Writes docs/hcdg/results/step-04-baselines.json. Outer-test forecasts are not opened.
"""

import json
from collections import Counter

from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines, outcomes, source

OUT = source.ROOT / "docs/hcdg/results/step-04-baselines.json"
PUBLISHED = source.HMM / "docs/v8/A1rwWF/metrics.json"


def excluded():
    """Every pass end that is not scored in the primary protocol, by reason."""
    scored = {q["event_id"] for q in outcomes.read_store("queries") if q["protocol"] == ev.PRIMARY}
    ends = {r["tool_id"]: r["endpoint_s"] for r in outcomes.read_store("endpoints") if r["registered"]}
    return dict(Counter("at or after the 110 um endpoint" if r["exposure_s"] >= ends[r["tool_id"]] else "other"
                        for r in outcomes.read_store("targets") if r["event_id"] not in scored))


def run():
    stored = {m: baselines.stored(m) for m in baselines.METHODS}
    registered = {(s.fold, s.predict): s for s in train.splits("inner", registered_only=True)}
    every = {(s.fold, s.predict): s for s in train.splits("inner")}
    assert all(set(f) == set(registered) for f in stored.values())
    results = {m: ev.evaluate(f) for m, f in stored.items()}
    for m, f in stored.items():
        results[m + " (recalibrated)"] = ev.evaluate({k: v | dict(lo=v["lo_cal"], hi=v["hi_cal"]) for k, v in f.items()})
    wide = {}
    for scope, target in ((registered, results), (every, wide)):
        made = {k: ev.controls(s) for k, s in scope.items()}
        for c in ("elapsed", "constant"):
            target[c] = ev.evaluate({k: v[c] for k, v in made.items()})
    published = json.loads(PUBLISHED.read_bytes())["inner"]["point"]["overall"]
    return dict(
        scope="inner validation tools; 40 registered fold-tool pairs unless named otherwise",
        reproduction={m: dict(published_mae=published[m]["mae_s"], recomputed_mae=results[m]["mae"])
                      for m in baselines.METHODS},
        results=results, results_all_90_inner_splits=wide,
        paired={"A1rwWF - elapsed": ev.paired(results["A1rwWF"], results["elapsed"])},
        queries=dict(scored=357, excluded=excluded(),
                     stored_forecasts_missing="50 of 90 inner splits have no stored WP09 forecast"))


if __name__ == "__main__":
    r = run()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(r["reproduction"]), r["queries"])
    for block in ("results", "results_all_90_inner_splits"):
        for m, v in r[block].items():
            print(f"{block[:12]:12s} {m:28s}", {k: round(x, 3) for k, x in v.items() if isinstance(x, float)})
    print("A1rwWF - elapsed", {k: v for k, v in r["paired"]["A1rwWF - elapsed"].items() if k in ("mean_s", "ci95_s", "improved")})
