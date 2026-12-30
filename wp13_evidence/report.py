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
    """One row per task, arm and scenario with every readable error. A task that several data sets share has one more row for each of them (`dataset`): their assets are not one sample."""
    rows = []
    for (task, arm, scenario), r in results.items():
        row = dict(task=task, arm=arm, scenario=scenario, queries=r["queries"], failed=r["failed"])
        for k, v in r["summary"].items():
            row[k] = v["mean"]
        row["assets"] = r["summary"]["loss"]["assets"] if "loss" in r["summary"] else 0
        rows.append(row)
        sets = {k: defaultdict(list) for k in r["summary"]}
        for k, v in r["summary"].items():
            for a, x in v["per_asset"].items():
                sets[k][a.split("/")[0]].append(x)
        for d in sorted(sets.get("loss", ())) if len(sets.get("loss", ())) > 1 else ():
            rows.append(dict(task=task, arm=arm, scenario=scenario, dataset=d, assets=len(sets["loss"][d]), **{k: None if None in v[d] else float(np.mean(v[d])) for k, v in sets.items() if v[d]}))
    return rows


def interval(per_asset, seed=0):
    """Mean over assets with a bootstrap interval over assets: {improvement, low, high, better}"""
    c = common.metrics.paired(per_asset, {a: 0.0 for a in per_asset}, seed)
    return dict(improvement=c.improvement, low=c.interval[0], high=c.interval[1], better=c.improved)


def utilities(results):
    """Predicted against realized gains of the student itself on assets it never saw"""
    out = {}
    for (task, arm, scenario), r in results.items():
        rows = [v for v in evaluate.utility_rows(r) if v["gain"] is not None]
        if rows and scenario == "natural":
            whole = evaluate.utility_quality([v for v in rows if v["horizon"] == 0])
            by_source = {str(m): evaluate.utility_quality([v for v in rows if v["horizon"] == 0 and v["source"] == m]) for m in range(3)}
            strip = lambda q: None if q is None else {k: v for k, v in q.items() if k != "per_asset"}
            out[f"{task}|{arm}"] = dict(all=strip(whole), sources={k: strip(v) for k, v in by_source.items()}, horizons={f"{h:g}": strip(evaluate.utility_quality([v for v in rows if v["horizon"] == h]))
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


def recoveries(results, known):
    """SYNTHETIC worlds only: what each source is worth to a reader who knows the rules, to the student, and according to the student's own prediction. Rows with
    source `all` say how closely the predictions follow the truth from query to query (rank, explained), and how near the loss comes to the least possible one."""
    out = []
    for (task, arm, scenario), r in results.items():
        if scenario != "natural" or task not in known:
            continue
        scale = {v["query_id"]: v["scores"]["loss"] / v["scores"]["normalized"] for v in r["rows"] if v["scores"] and v["scores"].get("normalized")}
        rows = [dict(v, truth=float(known[task][v["query"]][0][v["edge"]]) / scale[v["query"]]) for v in evaluate.utility_rows(r) if v["horizon"] == 0 and v["query"] in scale]
        rows = [v for v in rows if math.isfinite(v["truth"])]
        by = lambda k, use: {a: float(np.mean([v[k] for v in use if v["asset"] == a])) for a in dict.fromkeys(v["asset"] for v in use)}
        mean = lambda k, use: None if any(v[k] is None for v in use) else float(np.mean(list(by(k, use).values())))
        for m, before in sorted({(v["source"], v["before"]) for v in rows}):
            use = [v for v in rows if (v["source"], v["before"]) == (m, before)]
            out.append(dict(task=task, arm=arm, source=m, given=before, assets=len(by("truth", use)), truth=mean("truth", use), realized=mean("realized", use), predicted=mean("gain", use)))
        q, floor, loss = evaluate.utility_quality([dict(v, realized=v["truth"]) for v in rows]) if rows else None, defaultdict(list), defaultdict(list)
        for v in r["rows"]:
            if v["query_id"] in scale:
                floor[v["asset"]].append(known[task][v["query_id"]][1] / scale[v["query_id"]])
                loss[v["asset"]].append(v["scores"]["normalized"])
        flat = lambda x: float(np.mean([np.mean(v) for v in x.values()]))
        out.append(dict(task=task, arm=arm, source="all", assets=len(loss), loss=flat(loss), least_loss=flat(floor),
                        **({} if not rows else dict(truth=mean("truth", rows), realized=mean("realized", rows), predicted=mean("gain", rows))), **({} if q is None else dict(rank=q["rank"], explained=q["explained"]))))
    return out


def regimes(results):
    """What the forecaster believes a source is worth against what it got, and whether damping it by the teachers' exponent helps. gap = U - I, zero for a
    forecaster that is calibrated for this source (amendment, section 2)."""
    out = []
    for (task, arm, scenario), r in results.items():
        if scenario != "natural":
            continue
        u, t = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        for v in evaluate.utility_rows(r):
            if v["horizon"] == 0 and v["belief"] is not None:
                u[v["source"]][v["asset"]].append((v["realized"], v["belief"]))
        for v in r["rows"]:
            for m in range(3):
                if (v["scores"] or {}).get(f"temper/{m}") is not None:
                    t[m][v["asset"]].append(v["scores"][f"temper/{m}"])
        for m, assets in sorted(u.items()):
            mean = {a: np.mean(v, 0) for a, v in assets.items()}
            gap = interval({a: float(v[0] - v[1]) for a, v in mean.items()})
            row = dict(task=task, arm=arm, source=m, assets=len(mean), utility=float(np.mean([v[0] for v in mean.values()])), believed=float(np.mean([v[1] for v in mean.values()])), gap=gap["improvement"],
                       gap_low=gap["low"], gap_high=gap["high"])
            if t[m]:
                h = interval({a: float(np.mean(v)) for a, v in t[m].items()})
                row |= dict(tempering=h["improvement"], tempering_low=h["low"], tempering_high=h["high"], tempering_better=h["better"])
            out.append(row)
    return out


def ages(results):
    """What the latest release is worth when it is already some looks old, from the scenarios with silent stretches"""
    out = []
    for (task, arm, scenario), r in results.items():
        if not scenario.startswith("silent"):
            continue
        by = defaultdict(list)
        for v in evaluate.utility_rows(r):
            if v["horizon"] == 0 and v["looks"] is not None:
                by[int(v["looks"])].append(v)
        for looks, rows in sorted(by.items()):
            q, per = evaluate.utility_quality(rows), defaultdict(list)
            for v in rows:
                per[v["asset"]].append((v["realized"], v["age"]))
            mean = np.mean([np.mean(v, 0) for v in per.values()], 0)
            out.append(dict(task=task, arm=arm, scenario=scenario, looks=looks, seconds=float(mean[1]), assets=len(per), realized=float(mean[0]), **({} if q is None else dict(predicted=q["mean_predicted"], explained=q["explained"]))))
    return out


def local_utility(rows):
    """Error of the predicted gains on the target assets per data set, budget, way of borrowing and strength of the local correction, draws and seeds averaged inside an asset first.
    `against_shared`: what the correction saves against the shared field alone. The learned strength comes from a field that has seen the source assets, and may be too weak."""
    cell, about = defaultdict(lambda: defaultdict(list)), {}
    for r in rows:
        if r["status"] == "scored":
            about.setdefault((r["dataset"], r["strength"]), []).append((r["value"], r["target_seen"]))
            for way, per in (*r["errors"].items(), ("chosen", r["errors"][r["chosen"]])):
                for a, v in per.items():
                    cell[r["dataset"], r["budget"], r["strength"], way][a].append(v)
    mean = {k: float(np.mean([np.mean(v) for v in per.values()])) for k, per in cell.items()}
    out = [dict(dataset=d, budget=n, strength=s, value=float(np.mean([v for v, _ in about[d, s]])), way=way, assets=len(cell[d, n, s, way]), error=v, against_shared=mean[d, n, s, "shared"] - v,
                target_seen=any(seen for _, seen in about[d, s])) for (d, n, s, way), v in sorted(mean.items())]
    return out + [dict(dataset=r["dataset"], budget=r.get("budget"), reason=r["reason"]) for r in rows if r["status"] != "scored"]


def rejections(rows):
    """Recall of a fault class that was never shown, at the realized false rejection of known ones; mean over draws and seeds"""
    by = defaultdict(list)
    for r in rows:
        if r["status"] == "rejection":
            by[r["dataset"], r["task"], r["features"], r["unknown"]].append(r)
    mean = lambda v, k: float(np.mean([r[k] for r in v if r[k] is not None])) if any(r[k] is not None for r in v) else None
    return [dict(dataset=d, task=t, features=f, unknown=c, draws=len(v), recall=mean(v, "unknown_recall"), false_rejection=mean(v, "false_rejection"), ties=mean(v, "ties")) for (d, t, f, c), v in sorted(by.items())]


def transfers(rows):
    """Mean loss per data set, task, budget and method (draws and seeds averaged within an asset first), and what the source brought: loss of learning from
    the same support assets alone minus loss of the method. `worse` counts the assets on which the source did harm."""
    by, scored = defaultdict(lambda: defaultdict(list)), [r for r in rows if r["status"] == "scored"]
    for r in scored:
        for a, v in r["per_asset"].items():
            if v["loss"] is not None:
                by[r["dataset"], r["task"], r["budget"], r["method"] + ("" if "features" not in r else f" on {r['features']} features")][a].append(v["loss"])
    mean, out = {k: {a: float(np.mean(v)) for a, v in per.items()} for k, per in by.items()}, []
    for (d, task, budget, method), per in sorted(mean.items()):
        row = dict(dataset=d, task=task, budget=budget, method=method, assets=len(per), loss=float(np.mean(list(per.values()))))
        control = mean.get((d, task, budget, method.replace("pretrained", "random") if "features" in method else "local"), {})
        both = {a: control[a] - v for a, v in per.items() if a in control}
        if both and control is not per:
            row |= interval(both) | dict(worse=sum(v < 0 for v in both.values()))
        out.append(row)
    return out


def interactions(results):
    """Predicted against realized interactions of two sources, what a pair model must leave out, and whether predicted gains depend on the order of addition"""
    out, mean = [], lambda x: float(np.mean(x)) if len(x) else None
    for (task, arm, scenario), r in results.items():
        rows = [v for v in evaluate.face_rows(r) if v["horizon"] == 0] if scenario == "natural" else []
        by = defaultdict(list)
        for v in rows:
            by[v["asset"]].append(v)
        if not by:
            continue
        col = lambda v, k: np.array([x[k] for x in v], float)
        third = [t for v in by.values() for t in [col(v, "third")] if np.isfinite(t).any()]
        row = dict(task=task, arm=arm, assets=len(by), squares=len(rows), size=mean([np.sqrt((col(v, "realized") ** 2).mean()) for v in by.values()]), third=mean([np.sqrt(np.nanmean(t ** 2)) for t in third]))
        if np.isfinite(col(rows, "predicted")).all():
            error, size = (mean([f(v) for v in by.values()]) for f in (lambda v: ((col(v, "realized") - col(v, "predicted")) ** 2).mean(), lambda v: (col(v, "realized") ** 2).mean()))
            hat = [t for v in by.values() for t in [col(v, "third_hat")] if np.isfinite(t).any()]
            row |= dict(explained=1 - error / size if size else None, third_predicted=mean([np.sqrt(np.nanmean(t ** 2)) for t in hat]))
        if np.isfinite(col(rows, "order_gap")).all():
            row["order_gap"] = mean([np.sqrt((col(v, "order_gap") ** 2).mean()) for v in by.values()])
        out.append(row)
    return out


def conflicts(results):
    """Is one observation useful for one task and not for another? Rank correlation, within an asset, of the realized gains of two tasks on the same queries, sources
    and contexts. The row of a task with itself compares two seeds: agreement between tasks can only be read against that."""
    from scipy.stats import spearmanr
    gains, out = defaultdict(dict), []
    for (task, arm, scenario), r in results.items():
        if scenario == "natural":
            for v in evaluate.utility_rows(r):
                if v["horizon"] == 0:
                    gains[registry.task(task).dataset, arm].setdefault(task, defaultdict(dict))[v["asset"], v["query"], v["edge"]][v["seed"]] = v["realized"]
    for (d, arm), tasks in sorted(gains.items(), key=str):
        for a in sorted(tasks):
            for b in sorted(tasks):
                if a > b:
                    continue
                by = defaultdict(list)
                for k in set(tasks[a]) & set(tasks[b]):
                    x, y = tasks[a][k], tasks[b][k]
                    s = sorted(set(x) & set(y))
                    if a != b and s:
                        by[k[0]].append((np.mean([x[i] for i in s]), np.mean([y[i] for i in s])))
                    elif a == b and len(s) > 1:
                        by[k[0]].append((x[s[0]], x[s[1]]))
                rho, opposite = [], []
                for v in by.values():
                    v = np.array(sorted(v))
                    if len(v) > 2 and v.std(0).min() > 0:
                        rho.append(float(spearmanr(v[:, 0], v[:, 1]).statistic)), opposite.append(float((v[:, 0] * v[:, 1] < 0).mean()))
                if rho:
                    out.append(dict(arm=arm, task_a=a, task_b=b, assets=len(rho), rank=float(np.mean(rho)), opposite=float(np.mean(opposite))))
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


def pretraining(rows, root):
    """What every pretraining ended with, the registered one (no `control`) beside the controls: clocks, settings or contents alone, permuted pairs, one source. A control answers an easier or
    a poorer question, so its losses are read term by term against the registered ones; whether pretraining helps a forecast is a question for the arms."""
    out = []
    for r in rows:
        if r.stage == "pretrain" and common.manifests.get_status(Path(root) / r.output)["status"] == "SUCCEEDED":
            h = json.loads((Path(root) / r.output / "history.json").read_text(encoding="utf-8"))
            out.append(dict(control=r.candidate, fold=r.scope["fold"], seed=r.seed, epoch=h["result"]["epoch"], validation=h["result"]["best"], **{k: v["mean"] for k, v in h["support"].items()},
                            **{f"support/{k}": v["support"] for k, v in h["support"].items()}))
    return out


def write(config, rows, root, destination):
    """All tables of a campaign into one folder: overview, comparisons, per asset, utilities, failures"""
    destination = Path(destination)
    score = next(r for r in rows if r.stage == "score")
    results = collect(Path(root) / score.output)
    c = comparisons(results, config.comparisons, set(config.primary))
    put = lambda name, text: common.write(destination / name, text)
    put("overview.csv", table(overview(results)))
    put("comparisons.csv", table(c, ["control", "candidate", "task", "primary", "improvement", "low", "high", "better", "assets", "sign_flip", "holm", "influence", "changes_sign_without_one"]))
    put("per_asset.csv", table([dict(task=t, arm=a, scenario=s, asset=k, loss=v) for (t, a, s), r in results.items() for k, v in r["summary"].get("loss", dict(per_asset={}))["per_asset"].items()]))
    put("sources.csv", table(realized(results)))
    put("interactions.csv", table(interactions(results)))
    put("regimes.csv", table(regimes(results)))
    put("ages.csv", table(ages(results)))
    put("conflicts.csv", table(conflicts(results)))
    put("pretraining.csv", table(pretraining(rows, root)))
    put("utility.json", json.dumps(utilities(results), indent=1, default=_plain) + "\n")
    put("comparisons.json", json.dumps(c, indent=1) + "\n")
    s = statuses(rows, root)
    synthetic = all(registry.task(t).covers("synthetic") for t, *_ in results)
    if config.data["datasets"] == ["synthetic"]:
        from . import synthetic as worlds
        d = config.data
        c = worlds.cohort(d["world"], d["world_seed"], d["assets"], d["passes"], d["awkward"])
        assets = {a for (_, _, scenario), r in results.items() if scenario == "natural" for a in (v["asset"] for v in r["rows"])}
        put("recovery.csv", table(recoveries(results, worlds.known(d["world"], d["world_seed"], d["passes"], c, [a for a in c.assets if a.key in assets])),
                                  ["task", "arm", "source", "given", "assets", "truth", "realized", "predicted", "rank", "explained", "loss", "least_loss"]))
    put("summary.json", json.dumps(dict(name=config.name, config=config.digest, code=rows[0].code, synthetic=synthetic, **s), indent=1) + "\n")
    return destination


def _plain(v):
    return None if isinstance(v, float) and not math.isfinite(v) else float(v)
