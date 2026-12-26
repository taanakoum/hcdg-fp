"""Tables from stored scores. Reads no model, no label and no forecast; every number points to the job it comes from."""

import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import common, evaluate, registry


def collect(folder):
    """{(task, arm, scenario): merged result over folds and seeds}"""
    by = defaultdict(list)
    for p in sorted(Path(folder).glob("scores/*/*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        by[r["task"], r["arm"], r["scenario"]].append(r)
    if not by:
        raise FileNotFoundError(f"no scores below {folder}; run --stage score first")
    return {k: evaluate.merge(v) if v[0]["rows"] else _episodes(v) for k, v in sorted(by.items())}


def _episodes(parts):
    per = defaultdict(list)
    for r in parts:
        for a, v in r["summary"]["loss"]["per_asset"].items():
            per[a].append(v)
    per = {a: float(np.mean(v)) for a, v in per.items()}
    return dict(rows=[], queries=len(per), failed=0, summary=dict(loss=dict(per_asset=per, assets=len(per), mean=float(np.mean(list(per.values()))) if per else None)))


def comparisons(results, pairs, primary, seed=0):
    """Paired improvement (control minus candidate) per task. Holm over the primary tasks of each pair; the other tasks are secondary and unadjusted."""
    out = []
    for control, candidate in pairs:
        family = {}
        for (task, arm, scenario), r in results.items():
            if arm != candidate or scenario != "natural" or (task, control, scenario) not in results:
                continue
            c = evaluate.compare(results[task, control, scenario], r, seed)
            row = dict(control=control, candidate=candidate, task=task, primary=task in primary, improvement=c["improvement"], low=c["interval"][0], high=c["interval"][1], better=c["improved"], assets=c["assets"],
                       sign_flip=c["sign_flip_p"], per_asset=c["per_asset"], without=c["without"])
            row["influence"] = max((abs(v - c["improvement"]) for v in c["without"].values()), default=None)
            row["changes_sign_without_one"] = any(v * c["improvement"] < 0 for v in c["without"].values())
            if row["primary"] and row["sign_flip"] is not None:
                family[task] = row["sign_flip"]
            out.append(row)
        adjusted = common.metrics.holm(family) if family else {}
        for r in out:
            if (r["control"], r["candidate"]) == (control, candidate):
                r["holm"] = adjusted.get(r["task"])
    return out


def overview(results):
    """One row per task, arm and scenario with every readable error"""
    rows = []
    for (task, arm, scenario), r in results.items():
        row = dict(task=task, arm=arm, scenario=scenario, queries=r["queries"], failed=r["failed"])
        for k, v in r["summary"].items():
            row[k] = v["mean"]
        row["assets"] = r["summary"]["loss"]["assets"] if "loss" in r["summary"] else 0
        rows.append(row)
    return rows


def utilities(results, reference=None):
    """Predicted against realized gains of the student itself on assets it never saw"""
    out = {}
    for (task, arm, scenario), r in results.items():
        rows = [v for v in evaluate.utility_rows(r) if v["gain"] is not None]
        if rows and scenario == "natural":
            ref = (reference or {}).get((task, arm), 0.0)
            whole = evaluate.utility_quality([v for v in rows if v["horizon"] == 0], ref)
            by_source = {str(m): evaluate.utility_quality([v for v in rows if v["horizon"] == 0 and v["source"] == m], ref) for m in range(3)}
            strip = lambda q: None if q is None else {k: v for k, v in q.items() if k != "per_asset"}
            out[f"{task}|{arm}"] = dict(all=strip(whole), sources={k: strip(v) for k, v in by_source.items()}, horizons={f"{h:g}": strip(evaluate.utility_quality([v for v in rows if v["horizon"] == h], ref))
                                                                                                                     for h in sorted({v["horizon"] for v in rows} - {0.0})})
    return out


def realized(results):
    """Mean realized gain of each source per task (given what else arrived): is the same source useful for one task and not for another?"""
    out = []
    for (task, arm, scenario), r in results.items():
        if scenario != "natural":
            continue
        by = defaultdict(lambda: defaultdict(list))
        for v in evaluate.utility_rows(r):
            if v["horizon"] == 0:
                by[v["source"], v["before"]][v["asset"]].append(v["realized"])
        for (m, before), assets in sorted(by.items()):
            means = [float(np.mean(v)) for v in assets.values()]
            out.append(dict(task=task, arm=arm, source=m, given=before, assets=len(means), mean=float(np.mean(means)), positive=sum(v > 0 for v in means)))
    return out


def table(rows, columns=None):
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))
    f = io.StringIO()
    w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: "" if r.get(k) is None else f"{r[k]:.6g}" if isinstance(r[k], float) else r[k] for k in columns})
    return f.getvalue()


def statuses(rows, root):
    out = defaultdict(lambda: defaultdict(int))
    failures, seconds = [], defaultdict(float)
    for r in rows:
        s = common.manifests.get_status(Path(root) / r.output)
        out[r.stage][s["status"]] += 1
        seconds[r.stage] += s.get("seconds") or 0
        if s["status"] in ("FAILED", "BLOCKED"):
            failures.append(dict(run_id=r.run_id, stage=r.stage, reason=s["reason"]))
    return dict(jobs={k: dict(v) for k, v in out.items()}, seconds=dict(seconds), failures=failures)


def write(config, rows, root, destination):
    """All tables of a campaign into one folder: overview, comparisons, per asset, utilities, failures"""
    destination = Path(destination)
    score = next(r for r in rows if r.stage == "score")
    results = collect(Path(root) / score.output)
    c = comparisons(results, config.comparisons, set(config.primary))
    put = lambda name, text: common.manifests.write_atomic(destination / name, text)
    put("overview.csv", table(overview(results)))
    put("comparisons.csv", table(c, ["control", "candidate", "task", "primary", "improvement", "low", "high", "better", "assets", "sign_flip", "holm", "influence", "changes_sign_without_one"]))
    put("per_asset.csv", table([dict(task=t, arm=a, scenario=s, asset=k, loss=v) for (t, a, s), r in results.items() for k, v in r["summary"].get("loss", dict(per_asset={}))["per_asset"].items()]))
    put("sources.csv", table(realized(results)))
    put("utility.json", json.dumps(utilities(results), indent=1, default=_plain) + "\n")
    put("comparisons.json", json.dumps(c, indent=1) + "\n")
    s = statuses(rows, root)
    synthetic = all(registry.task(t).covers("synthetic") for t, *_ in results)
    put("summary.json", json.dumps(dict(name=config.name, config=config.digest, code=rows[0].code, synthetic=synthetic, **s), indent=1) + "\n")
    return destination


def _plain(v):
    return None if isinstance(v, float) and not math.isfinite(v) else float(v)
