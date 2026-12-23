"""Independent recomputation of the outer scores: no project code, only the sealed files and the stored labels.

    .venv/Scripts/python.exe -B scripts/recompute_outer.py

Checks every digest of the seal, scores all forecasts with its own formulas and compares them with
docs/hcdg/results/step-10-outer.json. Exits with an error on any difference. Writes step-10-recomputed.json.
"""

import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import fmean

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS, RESULTS = ROOT / "data/predictions", ROOT / "docs/hcdg/results"
WP09 = ROOT / "external/HMM-model/docs/v8/A1rwWF/posthoc_forecasts.json"
WP09_SHA256 = "17b000d87f4c660ee267720c2652c16f92994224777966c6da5d481b660c2c73"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tool_scores(f, y):
    """f: forecast lists; y: {event: true remaining seconds}."""
    rows = []
    for k, e in enumerate(f["events"]):
        if e in y:
            rows.append((f["mean"][k], f["lo"][k], f["hi"][k], y[e], f["survival"][k] if "survival" in f else None))
    if len(rows) != len(y):
        raise ValueError(f"{len(rows)} forecasts for {len(y)} queries")
    out = dict(mae=fmean(abs(m - t) for m, _, _, t, _ in rows), bias=fmean(m - t for m, _, _, t, _ in rows),
               near_end_mae=fmean(abs(m - t) for m, _, _, t, _ in rows if t <= 600),
               coverage90=fmean(float(a <= t <= b) for _, a, b, t, _ in rows), width=fmean(b - a for _, a, b, _, _ in rows),
               interval_score=fmean(b - a + 20 * max(a - t, 0) + 20 * max(t - b, 0) for _, a, b, t, _ in rows))
    if "survival" in f:
        out["log_score"] = fmean(-math.log(max(s[int(t // 60)] - s[int(t // 60) + 1], 1e-12)) for *_, t, s in rows)
    return out


def main():
    seal = json.loads((PREDICTIONS / "SEAL.json").read_text(encoding="utf-8"))
    wrong = [n for n, d in seal["files"].items() if sha(PREDICTIONS / n) != d]
    if wrong or sha(ROOT / "configs/wp10_hcdg.json") != seal["config_sha256"] or sha(ROOT / "data/folds.json") != seal["folds_sha256"]:
        raise SystemExit(f"changed since the seal: {wrong or 'configuration or folds'}")
    y, order = {}, {}
    for q in pq.read_table(ROOT / "data/outcomes/queries.parquet").to_pylist():
        if q["protocol"] == "power-110":
            y.setdefault(q["tool_id"], {})[q["event_id"]] = q["rul_s"]
            order.setdefault(q["tool_id"], []).append((q["event_id"], q["exposure_s"]))
    ends = {r["tool_id"]: r["endpoint_s"] for r in pq.read_table(ROOT / "data/outcomes/endpoints.parquet").to_pylist()
            if r["rule"] == "power" and r["threshold_um"] == 110.0}
    models, folds = {}, {}
    for name in seal["files"]:
        d = json.loads((PREDICTIONS / name).read_text(encoding="utf-8"))
        tool = d["tool"]
        if tool in d["fit"] or tool in folds.values():
            raise SystemExit(f"{name}: {tool} was used twice")
        folds[d["fold"]] = tool
        for m in ("final", "without force", "exposure-only", "direct regression"):
            models.setdefault(m, {})[tool] = tool_scores(d["models"][m], y[tool])
        life, left = fmean(ends[t] for t in d["fit"]), fmean(fmean(y[t].values()) for t in d["fit"])
        for m, v in (("elapsed life", [max(0.0, life - s) for _, s in order[tool]]), ("constant", [left] * len(order[tool]))):
            models.setdefault(m, {})[tool] = tool_scores(dict(events=[e for e, _ in order[tool]], mean=v, lo=v, hi=v), y[tool])
    if sha(WP09) != WP09_SHA256:
        raise SystemExit("the stored WP09 forecasts changed")
    stored = json.loads(WP09.read_text(encoding="utf-8"))
    for m, key in (("A1rwWF", "M0 raw"), ("A1rwWF+M3", "M3 constant-gain RUL-clock filter")):
        for name, f in stored[key]["outer"].items():
            fold, tool = name.split("|")
            tool = f"nonastreda/{tool}"
            if folds[int(fold)] != tool:
                raise SystemExit(f"{name} is not our fold")
            models.setdefault(m, {})[tool] = tool_scores(dict(events=[e for e, _ in order[tool]], mean=f["x"], lo=f["lo"], hi=f["hi"]), y[tool])
    published = json.loads((RESULTS / "step-10-outer.json").read_text(encoding="utf-8"))["models"]
    out, compared, worst = {}, 0, 0.0
    for m, tools in models.items():
        if len(tools) != 10:
            raise SystemExit(f"{m} covers {len(tools)} tools")
        out[m] = {k: fmean(v[k] for v in tools.values()) for k in next(iter(tools.values()))}
        for theirs, mine in [(published[m], out[m]), *((published[m]["per_tool"][t], v) for t, v in tools.items())]:
            for k, v in mine.items():
                compared, worst = compared + 1, max(worst, abs(theirs[k] - v) / max(1.0, abs(v)))
    (RESULTS / "step-10-recomputed.json").write_text(json.dumps(dict(numbers_compared=compared, largest_relative_difference=worst, models=out), indent=1)
                                                     + "\n", encoding="utf-8", newline="\n")
    print(f"{compared} numbers compared, largest relative difference {worst:.1e}")
    return worst > 1e-9


if __name__ == "__main__":
    sys.exit(main())
