"""Studies around the fitted models: numerical convergence, synthetic cohorts, transfer, explanation, one rollout, and the report tables.

Everything is written to $P14_STATE/studies as JSON with the code and the settings that made it. `report` also writes the tables of
docs/research/a, and only from finished, scored rows.
"""

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from p14_common import manifests, metrics
from p14_common.contracts import ContractError, digest, plain


def save(name, body):
    from .run import ROOT, state
    where = state() / "studies" / f"{name}.json"
    manifests.write_atomic(where, json.dumps(plain(dict(body, code=manifests.code_state(ROOT), written_by=f"wp12_research.studies {name}")), indent=1, default=float) + "\n")
    print(where)
    return where


def read(name):
    from .run import state
    where = state() / "studies" / f"{name}.json"
    return json.loads(where.read_text(encoding="utf-8")) if where.exists() else None


def one_row(args):
    from .run import rows_of
    rows = rows_of(args)
    if len(rows) != 1:
        raise ContractError("this stage needs one row: --row N")
    return rows[0]


def tool_of(row, config):
    """(records, links, queries, registry, store) of the tool that a row forecasts."""
    from p14_common.replay import queries

    from .run import scope_of, world
    w, asset = world(config["dataset"]), scope_of(row.scope).predict[0]
    mine = [r for r in w.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    return mine, [k for k in w.links if k.child in own], queries(mine, asset), w.registry


# numerical convergence (F2)

LADDER = dict(
    particles=[dict(particles=p) for p in (256, 512, 1024, 2048)],
    cells=[dict(nodes=q) for q in (15, 30, 60)],
    nodes=[dict(nodes=q, bank="nodes") for q in (9, 15, 25, 61)],
    tries=[dict(tries=m) for m in (1, 4, 8, 16)],
    draws=[dict(draws=n) for n in (512, 1024, 2048, 4096)],
    substeps=[dict(max_step=h) for h in (0.1, 0.05, 0.025)],
    seeds=[dict(noise=s) for s in (0, 1, 2)])


def forecast_points(model, store, row, config, every=6, **change):
    """[query, (risk 300, risk 600, median, restricted mean, wear, energy-free spread at 400 s)] under changed numerics."""
    from p14_common.replay import visible_prefix

    from .evaluate import Forecaster
    mine, link, asked, registry = tool_of(row, config)
    p = model.parts
    s = dataclasses.replace(p.settings, **{k: v for k, v in change.items() if k in ("particles", "nodes", "max_step", "bank", "tries")})
    p = dataclasses.replace(p, settings=s, seed=p.seed + 1000 * change.get("noise", 0))
    f = Forecaster(p, store, draws=change.get("draws", config["draws"]), quality=store.quality)
    out, info = [], []
    for q in asked[2::every]:
        with torch.no_grad():
            a = f.forecast(visible_prefix(mine, link, q, None, registry), "natural", None)
        out.append([a.point["risk_300"], a.point["risk_600"], a.point["median"] if a.point["median"] is not None else np.nan, a.point["restricted_mean"], a.point["wear"], np.std(a.arrays["change"][:, 6])])
        info.append([a.numerics["min_ess"], a.numerics["distinct_ancestors"], a.numerics["nodes_in_use"], a.numerics["log_evidence"][0]])
    return np.array(out, float), np.array(info, float)


def convergence(args, config):
    """Change of the forecasts when one numerical setting at a time is refined. The finest setting of each ladder is its reference."""
    from .run import beside, device_of, fitted
    row = one_row(args)
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    body = dict(row=row.run_id, asset=row.scope["predict"][0][1], used=dataclasses.asdict(model.parts.settings), draws=config["draws"], ladders={})
    for name, steps in LADDER.items():
        runs = []
        for change in steps:
            t = time.perf_counter()
            points, info = forecast_points(model, store, row, config, **change)
            runs.append((change, points, info, time.perf_counter() - t))
        reference, table = runs[-1][1], []
        for change, points, info, seconds in runs:
            d = np.abs(points - reference)
            table.append(dict(change, seconds=round(seconds, 1), queries=len(points), risk_change_p95=float(np.nanquantile(d[:, :2].max(1), 0.95)), median_shift_p95_s=float(np.nanquantile(d[:, 2], 0.95)),
                              mean_shift_p95_s=float(np.nanquantile(d[:, 3], 0.95)), wear_shift_p95_um=float(np.nanquantile(d[:, 4], 0.95)), share_risk_below_001=float(np.mean(d[:, :2].max(1) < 0.01)),
                              share_median_below_5s=float(np.nanmean(d[:, 2] < 5)), min_ess=float(info[:, 0].min()), distinct_ancestors=float(info[:, 1].min()), nodes_in_use=float(info[:, 2].min()),
                              log_evidence_last=float(info[-1, 3])))
            print(name, table[-1], flush=True)
        body["ladders"][name] = table
    save(f"convergence-{row.run_id}", body)
    return 0


# synthetic cohorts (E0, D2)

def synthetic_cohort(effect, k, small, where):
    """Scores of `full` and `level_only` on the tool left out of one cohort of ten SYNTHETIC tools, both told the measured wear."""
    from p14_common import api
    from p14_common.artifacts import score
    from p14_common.replay import queries, visible_prefix
    from p14_common.synthetic import REGISTRY

    from . import fixture, scenarios
    from . import progression_targets as pt
    from . import train as tr
    from .evaluate import path_protocol
    c, scope, store, labels, out = fixture.setting(effect, k % 6, tools=10, seed=100 + k)
    out._load = pt.loader(out._load)
    stages, got = tr.Stages(where / "checkpoints", "synthetic"), {}  # a folder of its own: tools of different cohorts have the same names
    for name, change in (("full", {}), ("level_only", dict(law=dict(progression=False)))):
        m = tr.fit(scope, tr.configure(small, change), 17, stages, "synthetic", store, labels, c.records, c.links, log=lambda _: None)
        a, asked = scope.predict[0], queries(c.records, scope.predict[0])
        mine = [r for r in c.records if r.acquisition.asset == a]
        f = scenarios.forecaster(m.parts, store, "anchored", labels, asked, draws=512)
        with torch.no_grad():
            P = [api.predict(visible_prefix(mine, c.links, q, None, REGISTRY), f, "anchored", None) for q in asked]
        goal = where / "sealed" / digest([name, m.parts.digest])[:16]
        if not goal.exists():
            goal.parent.mkdir(parents=True, exist_ok=True)
            api.seal(P, manifests.RunRow("a", "synthetic", m.parts.config_digest, dict(effect=effect, cohort=k), 17, "anchored", name), goal)
        got[name] = score(goal, out, path_protocol(m.report["path_scale"]))["summary"]["energy"]["mean"]
    return dict(effect=effect, cohort=k, gain=got["level_only"] - got["full"], **got)


def simulate(args, config):
    """The whole pipeline on replicated cohorts of SYNTHETIC tools, with a rate effect and without: does the primary contrast find it, and
    how often does it find one that is not there. --row: cohorts per effect; --tool positive or null: only that effect. Every cohort is stored when
    it is done, so several processes can share the work."""
    from . import train as tr
    from .run import settings, state
    n = args.row or 5
    small = settings(config, None, "cpu")
    small = tr.configure({k: v for k, v in small.items() if k not in ("reader",)}, dict(reader=dict(kind="ridge", device="cpu"), law=dict(steps=60), forecast=dict(steps=10, bridge=False)))
    key, rows = digest(plain([tr.identity(small), tr.VERSION]))[:8], []
    for effect in ("positive", "null"):
        for k in range(n):
            name = f"synthetic/{key}/{effect}-{k}"
            if not read(name) and args.tool in (None, effect):
                save(name, synthetic_cohort(effect, k, small, state() / "studies" / name))
            if read(name):
                rows.append({v: read(name)[v] for v in ("effect", "cohort", "gain", "full", "level_only")})
                print(rows[-1], flush=True)
    some = {e: [r["gain"] for r in rows if r["effect"] == e] for e in ("positive", "null")}
    save("synthetic", dict(synthetic=True, rows=rows, settings=tr.identity(small), key=key,
                           summary={e: dict(mean_gain=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, better=int(np.sum(np.array(v) > 0)), cohorts=len(v)) for e, v in some.items() if v}))
    return 0


# transfer (E8)

def transfer(args, config):
    """One file per target cohort, written as soon as that cohort is done; a cohort that is stored is not computed again."""
    from . import domains as D
    from .run import state
    from .train import SCHEMA, Stages
    stages, tables = Stages(state() / "checkpoints", "transfer"), D.Tables()
    s = dict(SCHEMA["process"], steps=60, particles=32)
    for target in ("nonastreda", "matwi", "nasa"):
        if args.tool and target not in args.tool.split(","):
            continue
        key = digest(["transfer-neural", 1, target, s])
        how = dict(process=s, between=D.BETWEEN, spread=D.SPREAD, draws=D.DRAWS, sizes=D.SIZES, version=D.VERSION)
        name = f"transfer-{target}-{digest(plain(how))[:8]}"
        if read(name):
            print(name, "finished before")
            continue
        (p, sigma, info), _, seconds = stages.get("transfer", key, dict(scope=digest(["all but", target]), config_digest=digest(s)), lambda t=target: D.neural_source(t, tables, s))
        fit = dict(info, seconds=seconds, sigma=sigma)
        print(target, "learned drift from the other cohorts:", fit, flush=True)
        rows = D.study(target, (p, sigma), tables, log=lambda m: print(m, flush=True))
        save(name, dict(target=target, settings=how, fit=fit, summary=D.summarise(rows), rows=rows))
    return 0


# what the rate readings do (3.2, E2)

def explain(args, config):
    """Forecasts of one row with the rate readings exchanged for those of other tools at the same damage, with the damage readings, the context
    and everything else held fixed; with them rotated within the tool; and without each source. A diagnostic of the model, not of tools."""
    from p14_common.replay import visible_prefix

    from .evaluate import Forecaster
    from .run import beside, device_of, fitted, settings
    row = one_row(args)
    near = settings(config)["reader"]["tolerance"]
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    mine, link, asked, registry = tool_of(row, config)
    pool = model.data  # donors: training tools, with their out-of-tool readings
    z = [p for p in pool.fitted_reader["z"].values()]
    level = np.concatenate([p[:, 0] for p in z])
    rate = np.concatenate([p[:, 1:] for p in z])
    src = np.concatenate([e.src for e in pool.events])

    class Exchanged(Forecaster):
        def __init__(self, how, **k):
            super().__init__(model.parts, store, fresh=True, quality=store.quality, draws=config["draws"], **k)
            self.how = how

        def adjust(self, events, prox):
            new = prox.z.copy()
            for i in range(len(new)):
                if not np.isfinite(new[i, 1:]).any():
                    continue
                if self.how == "between":  # nearest damage readings of the same source among training tools
                    j = np.flatnonzero((src == events.src[i]) & np.isfinite(rate).all(1) & (np.abs(level - new[i, 0]) < near))
                    if len(j):  # the same donor for the same reading in every forecast
                        new[i, 1:] = rate[j[manifests.stream_seed(row.seed, reading=events.ids[i]) % len(j)]]
                elif self.how == "within":
                    j = np.flatnonzero((events.src == events.src[i]) & (events.place == events.place[i]))
                    new[i, 1:] = prox.z[j[(np.flatnonzero(j == i)[0] + max(1, len(j) // 2)) % len(j)], 1:]
                elif self.how == "none":
                    new[i, 1:] = np.nan
            return events, dataclasses.replace(prox, z=new)
    out = {}
    for how in ("as read", "between", "within", "none"):
        f = Exchanged(how)
        rows = []
        for q in asked[4::6]:
            with torch.no_grad():
                a = f.forecast(visible_prefix(mine, link, q, None, registry), "natural", None)
            rows.append(dict(query=q.query_id, exposure=q.exposure, wear=a.point["wear"], rate=a.point["rate"], change_400=float(a.arrays["change"][:, 6].mean()), risk_600=a.point["risk_600"]))
        out[how] = rows
    save(f"explain-{row.run_id}", dict(row=row.run_id, asset=row.scope["predict"][0][1], forecasts=out))
    return 0


def rollout(args, config):
    """One forecast in words and numbers: --tool and --pass, or the row's own tool."""
    from p14_common.replay import visible_prefix

    from .evaluate import GRID, Forecaster
    from .run import beside, device_of, fitted
    row = one_row(args)
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    mine, link, asked, registry = tool_of(row, config)
    n = args.number or len(asked) // 2
    f = model.forecaster(store, quality=store.quality, draws=config["draws"])
    with torch.no_grad():
        a = f.forecast(visible_prefix(mine, link, asked[n - 1], None, registry), "natural", None)
    q = np.quantile(a.arrays["change"], [0.05, 0.5, 0.95], axis=0)
    print(json.dumps(plain(dict(query=a.query_id, exposure_s=a.exposure, point=a.point, future_wear_change_um={f"{g:g} s": [round(float(v), 1) for v in q[:, i]] for i, g in enumerate(GRID)},
                                evidence=dict(used=a.lineage.used, excluded=a.lineage.excluded), numerics=a.numerics)), indent=1, default=float))
    return 0


# tables

def collect(paths):
    """{(candidate, scenario, protocol): {seed: {tool: {score: value}}}} of scored rows, with what each row reported."""
    from .run import folder
    out, about = {}, {}
    for path in paths:
        for r in manifests.read_rows(path):
            where = folder(r)
            for f in sorted((where / "scores").glob("*.json")) if (where / "scores").exists() else []:
                scenario, protocol = f.stem.rsplit("-", 1)
                s = json.loads(f.read_text(encoding="utf-8"))
                tool = r.scope["predict"][0][1].split("/")[-1]
                out.setdefault((r.candidate, scenario, protocol), {}).setdefault(r.seed, {})[tool] = {k: v["mean"] for k, v in s["summary"].items()} | dict(queries=s["queries"], failed=s["failed"])
            about.setdefault(r.candidate, []).append(dict(row=r.run_id, status=manifests.get_status(where)["status"], seed=r.seed, tool=r.scope["predict"][0][1].split("/")[-1]))
    return out, about


def averaged(cell, seeds, name):
    """{tool: score averaged over the seeds} for tools that have all of them."""
    tools = set.intersection(*(set(cell.get(s, {})) for s in seeds)) if seeds else set()
    out = {t: [cell[s][t].get(name) for s in seeds] for t in tools}
    return {t: float(np.mean(v)) for t, v in out.items() if all(x is not None for x in v)}


def contrast(data, control, candidate, name, seeds):
    a, b = averaged(data.get(control, {}), seeds, name), averaged(data.get(candidate, {}), seeds, name)
    both = sorted(set(a) & set(b), key=lambda t: int(t[1:]))
    if len(both) < 3:
        return None
    p = metrics.paired({t: a[t] for t in both}, {t: b[t] for t in both})
    worst = sorted(p.without.values())
    return dict(control="/".join(control), candidate="/".join(candidate), score=name, seeds=list(seeds), tools=len(both), control_mean=float(np.mean([a[t] for t in both])),
                candidate_mean=float(np.mean([b[t] for t in both])), improvement=p.improvement, interval=list(p.interval), improved=p.improved, sign_flip_p=p.sign_flip_p,
                without_one_tool=[worst[0], worst[-1]], per_tool=p.per_asset)


EVENT = ("log_score", "absolute_error", "interval_score", "covered", "width", "brier_300", "brier_600")
PATH = ("energy", "variogram", "crps_200s", "crps_400s", "crps_800s", "covered_400s", "width_400s")


DIAGNOSTICS = (("wear 8 passes later, error in um", "ahead", "absolute_error_8 passes"), ("wear 16 passes later, error in um", "ahead", "absolute_error_16 passes"),
               ("energy at 400 and 800 s, same block", "same", "energy"))


def earlier(data, path, seeds):
    """`full` against the models of the earlier steps on the same pairs of split and tool (E0). path: result of compare_earlier.py."""
    old, out = json.loads(Path(path).read_text(encoding="utf-8")), []
    for n, tools in old["per_tool"].items():
        for score in ("log_score", "absolute_error", "interval_score"):
            c = contrast(data | {(n, "natural", "registered"): dict.fromkeys(seeds, tools)}, (n, "natural", "registered"), ("full", "natural", "registered"), score, seeds)
            if c and not (n == "elapsed life" and score == "interval_score"):  # one number has no interval
                out.append(dict(c, hypothesis="E0", name="full"))
    return out


def report(args, config):
    from .run import ROOT, beside
    if not args.manifest:
        raise ContractError("--manifest: one or more job lists, separated by commas")
    data, about = collect(args.manifest.split(","))
    names, _ = beside(args.config)
    seeds, first = tuple(config["seeds"]), (config["seeds"][0],)
    body = dict(primary={}, diagnostics={}, secondary=[], table=[], status={n: dict(succeeded=sum(v["status"] == "SUCCEEDED" for v in vs), rows=len(vs)) for n, vs in about.items()})
    has = lambda key, s: all(k in data.get(key, {}) for k in s)
    use = seeds if has(("full", "natural", "path"), seeds) and has(("level_only", "natural", "path"), seeds) else first
    for regime, a, b in (("measured anchor", "anchored", "anchored"), ("sensors only, shared damage", "natural", "matched"), ("sensors only, own damage", "natural", "natural")):
        for score in ("energy", "variogram"):
            c = contrast(data, ("level_only", a, "path"), ("full", b, "path"), score, use)
            if c:
                body["primary"][f"{regime}: {score}"] = c
        for score in ("log_score", "absolute_error"):
            c = contrast(data, ("level_only", a, "registered"), ("full", b, "registered"), score, use)
            if c:
                body["primary"][f"{regime}: event {score}"] = c
    for regime, a, b in (("measured anchor", "anchored", "anchored"), ("sensors only, own damage", "natural", "natural")):
        for what, protocol, score in DIAGNOSTICS:
            c = contrast(data, ("level_only", a, protocol), ("full", b, protocol), score, use)
            if c:
                body["diagnostics"][f"{regime}: {what}"] = c
    for n, v in names.items():
        if v["group"] == "primary":
            continue
        for scenario, protocol, score in (("anchored", "path", "energy"), ("natural", "path", "energy"), ("natural", "registered", "log_score"), ("natural", "registered", "absolute_error"),
                                          ("natural", "event", "log_score")):
            c = contrast(data, (v.get("control", "full"), scenario, protocol), (n, scenario, protocol), score, first)
            if c:
                body["secondary"].append(dict(c, hypothesis=v["hypothesis"], name=n))
    old = ROOT / "docs/research/a/results/earlier-models.json"
    if config["dataset"] == "nonastreda" and old.exists():
        body["secondary"] = earlier(data, old, use) + body["secondary"]
    for key, cell in sorted(data.items()):
        s = [v for v in seeds if v in cell]
        row = dict(candidate=key[0], scenario=key[1], protocol=key[2], seeds=s)
        for score in (PATH if key[2] == "path" else EVENT):
            v = averaged(cell, s, score)
            if v:
                row[score], row["tools"] = float(np.mean(list(v.values()))), len(v)
        body["table"].append(row)
    where = Path(args.out) if args.out else ROOT / "docs/research/a/results"
    body |= dict(code=manifests.code_state(ROOT), rows_from=[Path(p).name for p in args.manifest.split(",")], job_code=sorted({r.code for p in args.manifest.split(",") for r in manifests.read_rows(p)}))
    manifests.write_atomic(where / "nonastreda-development.json", json.dumps(plain(body), indent=1, default=float) + "\n")
    manifests.write_atomic(where / "nonastreda-development.md", tables(body))
    print(where / "nonastreda-development.md")
    return 0


def tables(b):
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    digits = lambda s: 0 if s in ("absolute_error", "interval_score", "width") else 3
    out = ["# Nonastreda, development splits", "", "Written by `python -m wp12_research.run --stage report`. Exploratory: these ten tools have been scored many times before.",
           "Every value averages queries within a tool, then seeds, then tools. Lower is better except for coverage. Improvement is control minus candidate.", "",
           "## Primary comparison: `level_only` against `full`"]
    head = ["", "| Regime and score | Control | Full | Improvement | 95% interval | Tools better | Without one tool | Sign-flip p |", "|---|---:|---:|---:|---|---:|---|---:|"]
    line = lambda n, c, d: (f"| {n} | {f(c['control_mean'], d)} | {f(c['candidate_mean'], d)} | {f(c['improvement'], d + 1)} | {f(c['interval'][0], d + 1)} to {f(c['interval'][1], d + 1)} | {c['improved']}/{c['tools']} | "
                            f"{f(c['without_one_tool'][0], d + 1)} to {f(c['without_one_tool'][1], d + 1)} | {f(c['sign_flip_p'])} |")
    out += head + [line(n, c, digits(c["score"])) for n, c in b["primary"].items()]
    out += ["", "### Diagnostics of the same pair", ""] + head[1:] + [line(n, c, 3 if c["score"] == "energy" else 1) for n, c in b["diagnostics"].items()]
    out += ["", "## Secondary comparisons", "", "E0 uses the seeds of the primary comparison, all others seed 17.", "Improvement is control minus candidate: negative means that the change made the model worse.", "",
            "| Hypothesis | Candidate | Control | Regime | Score | Control | Candidate | Improvement | 95% interval | Tools better |", "|---|---|---|---|---|---:|---:|---:|---|---:|"]
    for c in b["secondary"]:
        d = digits(c["score"])
        scenario, protocol = c["candidate"].split("/")[1:]
        out.append(f"| {c['hypothesis']} | {c['name']} | {c['control'].split('/')[0]} | {scenario} | {'' if protocol == 'path' else protocol + ' '}{c['score']} | {f(c['control_mean'], d)} | {f(c['candidate_mean'], d)} | "
                   f"{f(c['improvement'], d + 1)} | {f(c['interval'][0], d + 1)} to {f(c['interval'][1], d + 1)} | {c['improved']}/{c['tools']} |")
    for title, kind, names in (("Future wear", "path", PATH), ("Registered endpoint, through the bridge", "registered", EVENT), ("Latent passage scored against the registered endpoint", "event", EVENT)):
        rows = [r for r in b["table"] if r["protocol"] == kind]
        out += ["", f"## {title}", "", "| Candidate | Circumstances | Seeds | Tools | " + " | ".join(names) + " |", "|---|---|---:|---:|" + "---:|" * len(names)]
        out += [f"| {r['candidate']} | {r['scenario']} | {len(r['seeds'])} | {r.get('tools', 0)} | " + " | ".join(f(r.get(n), digits(n)) for n in names) + " |" for r in rows]
    out += ["", "## Finished rows", "", "| Candidate | Finished |", "|---|---:|", *(f"| {n} | {v['succeeded']}/{v['rows']} |" for n, v in b["status"].items())]
    return "\n".join(out) + "\n"


STAGES = dict(simulate=simulate, transfer=transfer, explain=explain, report=report, filter=convergence, rollout=rollout)
