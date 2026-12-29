"""E0: the forecasts of steps 6 and 9 on registered historical fold/tool pairs.

    python -B -m scripts.research.a.compare_earlier --cache <folder with the caches `final` and `diagnosis` of step 9>

The models are those of the frozen code, fitted on the same eight tools; nothing is refitted here with other settings. First the published
averages over all 90 inner splits are rebuilt; a difference stops the script. A pair and a query are the same as in the tables of track A,
and so are the definitions: error of the mean, 90% interval, 60 s bins. Writes docs/research/a/results/earlier-models.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]

from p14_common import manifests
from scripts import diagnose_gate, run_final
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines

NAMES = dict(mae="absolute_error", log_score="log_score", coverage90="coverage", width="width", interval_score="interval_score", bias="bias")
CONTENT = {"elapsed life": "mean life of the training tools minus the time cut", "exposure-only": "wear process without any reading (step 6)",
           "direct regression": "ridge on force and photo summaries (step 9)", "step 9": "wear process with photos and force on total life, choice per fold (step 9)",
           "WP09 A1rwWF": "stored forecasts of the earlier project; 4 of 9 inner tools per fold"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    for m, name, key in ((run_final, "final", "CACHE"), (diagnose_gate, "diagnosis", "KEEP")):
        if len(list((a.cache / name).glob("T*.pkl"))) != 10:
            raise SystemExit(f"{a.cache / name}: ten files expected")
        setattr(m, key, a.cache / name)
    published = json.loads((ROOT / "docs/hcdg/results/step-09-final.json").read_text(encoding="utf-8"))
    y, stored, pick = ev.truth(), baselines.stored("A1rwWF"), {int(k): v for k, v in published["chosen_by_fold"].items()}
    scores = {n: {} for n in CONTENT}
    for s in train.splits("inner"):
        k, name = (s.fold, s.predict), pick[s.fold]
        base = run_final.wear_side(s.predict)[1][run_final.WEAR[name], "power-110", s.fold]
        f = {"elapsed life": ev.controls(s)["elapsed"], "exposure-only": diagnose_gate.one_tool(s.predict)[1][s.fold]["exposure_only"], "direct regression": train.direct(s, run_final.DIRECT),
             "step 9": base if name == "main" else train.add_life(base, s.fit, s.predict, run_final.FORCE)}
        if k in stored:
            f["WP09 A1rwWF"] = stored[k]
        for n, v in f.items():
            scores[n][k] = ev.tool_scores(v, y[s.predict])
    check = {}
    for n, old in (("elapsed life", "elapsed life"), ("exposure-only", "exposure-only"), ("direct regression", "direct regression"), ("step 9", "chosen per fold")):
        new = ev.equal_tool(scores[n])["mae"]
        check[n] = dict(published=published["models"][old]["mae"], rebuilt=new)
        if abs(new - published["models"][old]["mae"]) > 1e-6 * new:
            raise SystemExit(f"{n}: rebuilt {new}, published {published['models'][old]['mae']}")
    pairs = [(s.fold, s.predict) for s in train.splits("inner", registered_only=True)]
    table = {}
    for n in CONTENT:
        table[n] = {}
        for t in sorted({tool for _, tool in pairs}):
            values = [scores[n][f, t] for f, tool in pairs if tool == t and (f, t) in scores[n]]
            if values:
                table[n][t.split("/")[-1]] = {new: float(np.mean([v[old] for v in values])) if all(v.get(old) is not None for v in values) else None for old, new in NAMES.items()}
                table[n][t.split("/")[-1]]["queries"] = sum(v["n"] for v in values)
    mean = {n: {m: float(np.mean([v[m] for v in t.values()])) for m in NAMES.values() if all(v[m] is not None for v in t.values())} | dict(tools=len(t)) for n, t in table.items() if t}
    body = dict(scope="40 registered historical inner pairs; exploratory", pairs=[[f, t] for f, t in pairs], content=CONTENT, check_all_90_splits_mae=check, mean=mean, per_tool=table, code=manifests.code_state(ROOT))
    where = ROOT / "docs/research/a/results/earlier-models.json"
    manifests.write_atomic(where, json.dumps(manifests.plain(body) if hasattr(manifests, "plain") else body, indent=1, default=float) + "\n")
    for n, m in mean.items():
        print(f"{n:20}", {k: round(v, 2) for k, v in m.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
