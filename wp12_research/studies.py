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
    cells=[dict(nodes=q) for q in (15, 30, 60, 120)],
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


def resolution(args, config):
    """How many substeps the fitted process needs, and whether one learned long step can stand in for them (4.1). The learned step is trained here,
    with its own optimizer, after the process is final; no forecast uses it unless it is accepted."""
    from . import resolution as rs
    from .evaluate import LIMITS
    from .process import Noise
    from .run import beside, device_of, fitted
    row, how = one_row(args), dict(dict(steps=2000, rows=64, paths=64, lr=3e-4), **config.get("resolution", {}))
    model, _, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    process = model.parts.process
    if process.spec.memory:
        raise ContractError("the long step is built for the process without a memory")
    torch.manual_seed(row.seed)
    noise, operator, t = Noise(row.seed, stage="resolution"), rs.CoarseOperator(contexts=process.spec.contexts), time.perf_counter()
    loss = rs.train(process, operator, noise.at(part="train"), contexts=process.spec.contexts, without=rs.BAND, **how)
    seconds = time.perf_counter() - t
    save(f"resolution-{row.run_id}", dict(row=row.run_id, asset=row.scope["predict"][0][1], trained=dict(how, seconds=round(seconds, 1), first=float(np.mean(loss[:20])), last=float(np.mean(loss[-20:]))),
                                          **rs.study(process, operator, noise.at(part="study"), LIMITS, C=torch.zeros(8, process.spec.contexts, dtype=torch.float64) if process.spec.contexts else None)))
    return 0


def uncertainty(args, config):
    """Where the width of the forecasts of one row comes from (C3). The other rows of the list with the same tool and candidate, fitted from other
    random starts, give the part of the parameters."""
    from p14_common.replay import visible_prefix

    from . import uncertainty as un
    from .run import beside, device_of, fitted, folder
    row, names = one_row(args), beside(args.config)[0]
    same = [r for r in manifests.read_rows(args.manifest) if (r.candidate, r.scope, r.scenario) == (row.candidate, row.scope, row.scenario) and r.seed != row.seed]
    loaded = [fitted(r, config, names, device_of(args, config), strict=True) for r in (row, *(r for r in same if manifests.get_status(folder(r))["status"] == "SUCCEEDED"))]
    mine, link, asked, registry = tool_of(row, config)
    rows = un.study([m for m, *_ in loaded], loaded[0][1], [visible_prefix(mine, link, q, None, registry) for q in asked[2::5]], loaded[0][1].quality, config["draws"])
    body = dict(row=row.run_id, asset=row.scope["predict"][0][1], candidate=row.candidate, fits=[m.parts.seed for m, *_ in loaded], summary=un.summary(rows), rows=rows)
    print(json.dumps(body["summary"], indent=1))
    save(f"uncertainty-{row.run_id}", body)
    return 0


# synthetic worlds (E0, D2)

def simulate(args, config):
    """The whole pipeline on replicated cohorts of SYNTHETIC tools whose truth is declared (worlds.py): how often is a change found where it is,
    and how often where it is not? --row: cohorts per check; --tool: names of checks, or of worlds, separated by commas; default all; --sizes: training tools per cohort. Every result
    is stored when it is done, so several processes can share the work. Fitted models are kept, checks of one world share them."""
    from . import train as tr
    from . import worlds
    from .run import settings, state
    n, every = args.row or 5, settings(config, None, "cpu")
    small = tr.configure({k: v for k, v in every.items() if k != "reader"}, dict(reader=dict(kind="ridge", device="cpu"), process=dict(profile=()), law=dict(steps=60), forecast=dict(steps=10, stop=False, bridge=False), filter=dict(particles=128, nodes=15)))
    key, sizes = digest(plain([tr.identity(small), tr.VERSION, worlds.VERSION]))[:8], tuple(int(v) for v in (getattr(args, "sizes", None) or "10").split(","))
    wanted = [c for c, v in worlds.CHECKS.items() if args.tool is None or {c, v.world.name} & set(args.tool.split(","))]
    if not wanted:
        raise ContractError(f"no check or world of that name; there are {', '.join(worlds.CHECKS)}")
    for size in sizes:
        for k in range(n):
            for w in dict.fromkeys(worlds.CHECKS[c].world for c in wanted):
                here = None
                for c in [c for c in wanted if worlds.CHECKS[c].world == w]:
                    name = f"synthetic/{key}/{size}/{c}-{k}"
                    if read(name):
                        continue
                    here = here or worlds.cohort_of(w, 100 + k, state() / "studies" / f"synthetic/{key}/{size}/{w.name}-{k}", small, tools=size)
                    t = time.perf_counter()
                    save(name, dict(here.check(c), seconds=round(time.perf_counter() - t, 1), about=worlds.CHECKS[c].about, synthetic=True))
    rows = [r for size in sizes for c in worlds.CHECKS for k in range(200) for r in [read(f"synthetic/{key}/{size}/{c}-{k}")] if r]
    some = {}
    for r in rows:
        some.setdefault((r["check"], r["tools"]), []).append(r)
    latent = lambda v, who, what: (lambda x: float(np.mean(x)) if x else None)([r["recovery"][who][what] for r in v if r.get("recovery") and r["recovery"][who][what] is not None])
    out = [dict(check=c, tools=size, world=v[0]["world"], about=v[0]["about"], expected="found" if v[0]["expected"] else "not found", cohorts=len(v), found=sum(r["found"] for r in v), worse=sum(r["worse"] for r in v),
                mean_gain=float(np.mean([r["gain"] for r in v])), sd=float(np.std([r["gain"] for r in v], ddof=1)) if len(v) > 1 else None, control=float(np.mean([r["control"] for r in v])),
                recovery={who: {what: latent(v, who, what) for what in ("rate_correlation", "wear_error", "covered_200", "covered_400", "covered_800")} for who in ("control", "candidate")}) for (c, size), v in some.items()]
    for r in out:
        print({k: v for k, v in r.items() if k != "about"}, flush=True)
    save("synthetic", dict(synthetic=True, settings=tr.identity(small), key=key, summary=out, rows=rows))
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
        grid = f"transfer-grid-{target}-{digest(plain(dict(how, grid=D.GRID)))[:8]}"
        if read(name) and read(grid):
            print(name, "finished before")
            continue
        (p, sigma, info), _, seconds = stages.get("transfer", key, dict(scope=digest(["all but", target]), config_digest=digest(s)), lambda t=target: D.neural_source(t, tables, s))
        fit = dict(info, seconds=seconds, sigma=sigma)
        print(target, "learned drift from the other cohorts:", fit, flush=True)
        tell = lambda m: print(m, flush=True)
        if not read(name):
            rows = D.study(target, (p, sigma), tables, log=tell)
            save(name, dict(target=target, settings=how, fit=fit, summary=D.summarise(rows), rows=rows))
        # the assumed spread between data sets, half and twice as wide, on the same reference sets
        rows = [r for r in read(name)["rows"] if r["method"] in ("local", "partial", "partial-neural")] + D.study(target, (p, sigma), tables, methods=[f"partial{t}@{r:g}" for t in ("", "-neural") for r in D.GRID], log=tell)
        save(grid, dict(target=target, settings=dict(how, grid=D.GRID), fit=fit, summary=D.summarise(rows), rows=rows))
    return 0


# what the rate readings do (3.2, E2)

def explain(args, config):
    """Forecasts of one row with the rate readings exchanged for those of other tools at the same damage, with the damage readings, the context
    and everything else held fixed; with them rotated within the tool; and without each source. A diagnostic of the model, not of tools."""
    from p14_common.replay import visible_prefix

    from .run import beside, device_of, fitted
    from .scenarios import forecaster
    row = one_row(args)
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    mine, link, asked, registry = tool_of(row, config)
    out = {}
    for how in ("as read", "between", "within", "none"):
        f = forecaster(model.parts, store, "natural" if how == "as read" else f"exchanged-{how}", donors=model.data, seed=row.seed, fresh=True, quality=store.quality, draws=config["draws"])
        rows = []
        for q in asked[4::6]:
            with torch.no_grad():
                a = f.forecast(visible_prefix(mine, link, q, None, registry), "natural", None)
            rows.append(dict(query=q.query_id, exposure=q.exposure, wear=a.point["wear"], rate=a.point["rate"], change_400=float(a.arrays["change"][:, 6].mean()), risk_600=a.point["risk_600"]))
        out[how] = rows
    save(f"explain-{row.run_id}", dict(row=row.run_id, asset=row.scope["predict"][0][1], forecasts=out))
    return 0


# what the two branches give away (B4)

def features(reader, events, store, noisy=None):
    """{source: (reading, damage [n, 32], rate [n, 32], nuisance [n, 16])} of one tool. noisy: a generator that corrupts the inputs."""
    from .readers import corrupt, look
    out, meta = {}, reader.scaler(events.meta)
    device = next(reader.encoder.parameters()).device
    for k in np.unique(events.src):
        name, i = reader.names[k], np.flatnonzero(events.src == k)
        if name not in reader.encoder.sources:
            continue
        items = [look(store[events.ids[j]], *reader.shown) for j in i]
        f = lambda key: torch.as_tensor(np.stack([v[key] for v in items]).astype(np.float32), device=device)
        x, ok = f("tokens"), f("valid") > 0.5
        if noisy is not None:
            x, _ = corrupt(x, ok, 1.0, noisy)
        with torch.no_grad():
            o = reader.encoder(name, x, ok, torch.as_tensor(meta[i], dtype=torch.float32, device=device), f("numbers") if "numbers" in items[0] else None)
        out[name] = (i, *(o[k].cpu().numpy() for k in ("damage", "rate", "nuisance")))
    return out


def probe(X, y, tool, Z=None, seed=0, steps=300):
    """A fresh nonlinear probe: 64 hidden units, equal weight per tool and class. Returns ([n, classes] out-of-tool probabilities on X, the
    same on Z from a fit on all tools, or None)."""
    classes, y = np.unique(y, return_inverse=True)

    def fit(use):
        torch.manual_seed(seed)
        m, s = X[use].mean(0), X[use].std(0) + 1e-6
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, len(classes)))
        cell = np.array([1 / np.sum((tool[use] == t) & (y[use] == c)) for t, c in zip(tool[use], y[use])])
        a, b, w = torch.as_tensor((X[use] - m) / s, dtype=torch.float32), torch.as_tensor(y[use]), torch.as_tensor(cell / cell.sum(), dtype=torch.float32)
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
        for _ in range(steps):
            opt.zero_grad()
            (torch.nn.functional.cross_entropy(net(a), b, reduction="none") * w).sum().backward()
            opt.step()
        net.eval()
        return lambda v: torch.softmax(net(torch.as_tensor((v - m) / s, dtype=torch.float32)), -1).detach().numpy()
    out = np.zeros((len(y), len(classes)))
    for t in np.unique(tool):
        out[tool == t] = fit(tool != t)(X[tool == t])
    return out, None if Z is None else fit(np.ones(len(y), bool))(Z)


def balanced(p, y, classes):
    """Mean over classes of the share recognised."""
    k = np.searchsorted(classes, y)
    return float(np.mean([(p[k == c].argmax(1) == c).mean() for c in np.unique(k)]))


def probes(args, config):
    """How much the damage and the rate features of one reader say about the block, about injected noise and about the phase of life, beside
    what level and exposure say. Probes learn on training tools. The forecast tool is used with its block names and with injected noise only:
    neither its wear nor its life is read. A probe that finds nothing proves no disentanglement."""
    from p14_common.replay import visible_prefix

    from .observations import SOURCES, compile_events
    from .run import beside, device_of, fitted
    row = one_row(args)
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True, until="reader")
    torch.manual_seed(row.seed)
    data, reader = model.data, model.data.fitted_reader["reader"]
    reader.scaler = data.scaler
    mine, link, asked, registry = tool_of(row, config)
    last = compile_events(visible_prefix(mine, link, asked[-1], None, registry), SOURCES[data.dataset], store.quality)
    tools = [*data.events, last]
    life = [e.s[-1] for e in data.events]
    rows = {}
    for t, e in enumerate(tools):
        rng = np.random.default_rng([row.seed, 41, t])
        for noisy, got in ((0, features(reader, e, data.store)), (1, features(reader, e, data.store, rng))):
            for name, (i, *parts) in got.items():
                s = e.s[e.at[i]]
                level = np.stack([reader.encoder.level[name](torch.as_tensor(parts[0], device=next(reader.encoder.parameters()).device)).detach().cpu().numpy()[:, 0], s], 1)
                block = np.array([e.places[k] if k >= 0 else "" for k in e.place[i]])
                phase = np.minimum((3 * s / life[t]).astype(int), 2) if t < len(life) else np.full(len(s), -1)
                rows.setdefault(name, []).append((np.full(len(i), t), np.full(len(i), noisy), block, phase, level, *parts))
    out, T = {}, len(data.events)
    for name, v in rows.items():
        tool, noisy, block, phase, level, damage, rate, nuisance = (np.concatenate(c) for c in zip(*v))
        train, clean = tool < T, noisy == 0
        for what, y, use in (("block", block, clean & (block != "")), ("noise", noisy, np.ones(len(tool), bool)), ("phase", phase, clean)):
            fit, new = use & train, use & ~train & (what != "phase")
            classes = np.unique(y[fit])
            if len(classes) < 2 or len(np.unique(tool[fit])) < 3:
                continue
            cell = dict(chance=1 / len(classes), readings=int(fit.sum()))
            for kind, X in (("level and exposure", level), ("damage", damage), ("rate", rate), ("nuisance", nuisance)):
                p, q = probe(X[fit], y[fit], tool[fit], X[new] if new.any() else None, row.seed)
                cell[kind] = dict(other_training_tools=balanced(p, y[fit], classes), forecast_tool=None if q is None else balanced(q, y[new], classes))
            out.setdefault(name, {})[what] = cell
            print(name, what, json.dumps(cell), flush=True)
    save(f"probes-{row.run_id}", dict(row=row.run_id, asset=row.scope["predict"][0][1], candidate=row.candidate, seed=row.seed, probes=out))
    return 0


# what a reading adds to the history (3.3)

def conditioning(args, config):
    """On the training tools of one row, with readings by models that had not seen the tool: how much of every proxy the history before its
    release already says, and whether the errors of successive and of simultaneous readings still go together once state, history and lasting
    error are taken into account. No label of the forecast tool is read."""
    from . import predictive, train
    from .evaluate import contexts
    from .observations import Proxies
    from .process import Noise
    from .run import beside, device_of, fitted
    row = one_row(args)
    model, store, _ = fitted(row, config, beside(args.config)[0], device_of(args, config), strict=True)
    d, p, rd = model.data, model.parts, model.data.fitted_reader
    prox = [Proxies(rd["z"][e.asset], rd["sd"][e.asset], rd["vector"][e.asset]) for e in d.events]
    paths = train.reference_paths(d, p.process, p.grade_sigma, row.seed, 16)
    law = train.LawFit(d, prox, p.process, p.observation, p.graph, p.baseline, paths)
    names, tool, src, i = d.sources.names, law.t.numpy(), law.src.numpy(), law.i.numpy()
    at, s = np.array([d.events[t].at[k] for t, k in zip(tool, i)]), law.s[:, 0].numpy()
    z, W = np.where(law.valid.numpy(), law.z.numpy(), np.nan), law.state.W.mean(1).numpy()
    with torch.no_grad():
        lo, _ = contexts(p.graph, d.events, prox, d.scaler, p.observation.scale.numpy())
    h = np.zeros((len(tool), 0)) if lo is None else lo.numpy()[tool, i]
    out = dict(row=row.run_id, asset=row.scope["predict"][0][1], candidate=row.candidate, seed=row.seed, history={}, dependence={})
    for j, what in ((0, "level"), (2, "change over 400 s")):
        for k in np.unique(src):
            m = np.flatnonzero(src == k)
            before = np.full((len(m), 2), 0.0)  # what the source itself said last, and whether it had spoken
            for n, r in enumerate(m):
                b = m[(tool[m] == tool[r]) & (at[m] < at[r]) & np.isfinite(z[m, j])]
                if len(b):
                    before[n] = z[b[np.argmax(at[b])], j], 1.0
            v = predictive.history_share(np.column_stack([h[m], before]), z[m, j], tool[m], np.column_stack([W[m], s[m]]))
            if v:
                out["history"].setdefault(what, {})[names[k]] = v
        for stage, e in zip(("state", "state and history", "state, history and lasting error"), law.innovations(Noise(row.seed, stage="conditioning"))):
            out["dependence"].setdefault(what, {})[stage] = predictive.dependence(e[:, j], tool, src, at, names)
    print(json.dumps(out, indent=1, default=float))
    save(f"conditioning-{row.run_id}", out)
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

def collect(paths, stage="forecast"):
    """{(candidate, scenario, protocol): {seed: {tool: {score: value}}}} of scored rows, with what each row reported."""
    from .run import folder
    out, about, planned, scored = {}, {}, {}, {}
    for path in paths:
        for r in manifests.read_rows(path):
            if r.stage != stage:
                continue
            where, fold = folder(r), r.scope["fold"]
            tool, status = r.scope["predict"][0][1].split("/")[-1], manifests.get_status(where)["status"]
            for scenario in r.scenario.split("+"):
                planned.setdefault((r.candidate, scenario, r.seed, tool), {})[fold] = status
            for f in sorted((where / "scores").glob("*.json")):
                scenario, protocol = f.stem.rsplit("-", 1)
                value = json.loads(f.read_text(encoding="utf-8"))
                if "summary" in value:
                    scored.setdefault((r.candidate, scenario, protocol), {})[r.seed, tool, fold] = value
            about.setdefault(r.candidate, []).append(dict(row=r.run_id, status=status, seed=r.seed, tool=tool, fold=fold))
    for (arm, scenario, protocol), scores in scored.items():
        cell = out[arm, scenario, protocol] = {}
        for (candidate, case, seed, tool), folds in planned.items():
            if (candidate, case) != (arm, scenario):
                continue
            runs = [scores[seed, tool, f] for f in folds if (seed, tool, f) in scores]
            failed = sum(v["failed"] for v in runs) + sum(s == "FAILED" for s in folds.values())
            incomplete = len(runs) != len(folds) or any(status != "SUCCEEDED" for status in folds.values())
            names = {k for v in runs for k in v["summary"]}
            summary = {}
            for name in names:
                values = [v["summary"].get(name, {}).get("mean") for v in runs]
                summary[name] = float(np.mean(values)) if not (incomplete or failed or None in values) else None
            cell.setdefault(seed, {})[tool] = dict(summary, queries=sum(v["queries"] for v in runs), failed=failed, incomplete=incomplete, folds=sorted(folds))
    return out, about


def decision_tables(paths, wanted):
    """{candidate: {circumstances: tables of decisions.py}} for the finished rows of the wanted candidates, over all their seeds."""
    from . import decisions
    from .run import folder
    rows, lives = {}, {}
    for r in (r for p in paths for r in manifests.read_rows(p) if r.stage == "forecast"):
        for f in sorted((folder(r) / "scores").glob("*-decisions.json")) if r.candidate in wanted else []:
            forecast = json.loads(f.read_text(encoding="utf-8"))["rows"]
            rows.setdefault((r.candidate, f.stem.rsplit("-", 1)[0]), []).extend(dict(x, fold=r.scope["fold"]) for x in forecast)
            lives[r.candidate, r.scope["predict"][0][-1], r.seed, r.scope["fold"]] = json.loads((folder(r) / "fit.json").read_text(encoding="utf-8")).get("lives")
    out = {}
    for (c, s), v in rows.items():
        v = [dict(x, asset=x["asset"] if isinstance(x["asset"], str) else x["asset"][-1]) for x in v]
        known = {decisions.history_key(x): lives.get((c, x["asset"], x["seed"], x["fold"])) for x in v}
        out.setdefault(c, {})[s] = decisions.summary(v, known if all(known.values()) else None) | dict(
            clock={("copied" if k else "recorded"): t for k, t in decisions.strata([x for x in v if x["scores"] and x["scores"]["remaining"] is not None], lambda x: bool(x["scores"]["copied_clock"])).items()})
    return out


def averaged(cell, seeds, name):
    """{tool: score averaged over the seeds} for tools that have all of them."""
    if any(v.get("failed") or v.get("incomplete") for s in seeds for v in cell.get(s, {}).values()):
        return {}
    tools = set.intersection(*(set(cell.get(s, {})) for s in seeds)) if seeds else set()
    out = {t: [cell[s][t].get(name) for s in seeds] for t in tools}
    return {t: float(np.mean(v)) for t, v in out.items() if all(x is not None for x in v)}


def contrast(data, control, candidate, name, seeds):
    a, b = averaged(data.get(control, {}), seeds, name), averaged(data.get(candidate, {}), seeds, name)
    both = sorted(set(a) & set(b), key=lambda t: int(t[1:]))
    if any(data[control][s][t].get("folds") != data[candidate][s][t].get("folds") for t in both for s in seeds):
        return None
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


def challenge(paths, seeds):
    """Tools that lived long, forecast by models that knew no other long-lived tool, against models that lack as many tools of usual life (E3)."""
    held, usual = collect(paths, "long-lived held")[0], collect(paths, "others held")[0]
    out = []
    for scenario, protocol, score in (("anchored", "path", "energy"), ("natural", "path", "energy"), ("natural", "registered", "log_score"), ("natural", "registered", "absolute_error"), ("natural", "registered", "signed_error"),
                                      ("natural", "registered", "covered")):
        a, b = (averaged(d.get(("full", scenario, protocol), {}), seeds, score) for d in (usual, held))
        out += [dict(tool=t, scenario=scenario, protocol=protocol, score=score, without_others=a[t], without_long_lived=b[t]) for t in sorted(set(a) & set(b))]
    return out


def earlier(data, path, seeds):
    """`full` against the models of the earlier steps on the same pairs of split and tool (E0). path: result of compare_earlier.py."""
    old, out = json.loads(Path(path).read_text(encoding="utf-8")), []
    rotations = {}
    for fold, tool in old.get("pairs", ()):
        rotations.setdefault(tool.split("/")[-1], []).append(fold)
    for n, tools in old["per_tool"].items():
        tools = {t: dict(v, folds=sorted(rotations[t])) if t in rotations else v for t, v in tools.items()}
        for score in ("log_score", "absolute_error", "interval_score"):
            c = contrast(data | {(n, "natural", "registered"): dict.fromkeys(seeds, tools)}, (n, "natural", "registered"), ("full", "natural", "registered"), score, seeds)
            if c and not (n == "elapsed life" and score == "interval_score"):  # one number has no interval
                out.append(dict(c, hypothesis="E0", name="full"))
    return out


def report(args, config):
    from . import predictive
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
        for what, score in (("log density of the changes (nats)", "log_density"), ("CRPS at every later reading (um)", "crps_every_gap")):
            c = contrast(data, ("level_only", a, "progress"), ("full", b, "progress"), score, use)
            if c:
                body["diagnostics"][f"{regime}: {what}"] = c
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
    changed = sorted({s for n, s, _ in data if n == "full"} - {"natural", "anchored", "matched"})
    body["circumstances"] = [dict(c, name=s) for s in changed for protocol, score in (("path", "energy"), ("same", "energy"), ("registered", "log_score"), ("registered", "absolute_error"))
                             for c in [contrast(data, ("full", "natural", protocol), ("full", s, protocol), score, first)] if c]
    body["exchange"] = [c for protocol, score in (("path", "energy"), ("same", "energy"), ("registered", "log_score"), ("registered", "absolute_error"))
                        for c in [contrast(data, ("full", "exchanged-within", protocol), ("full", "exchanged-between", protocol), score, first)] if c]
    old = ROOT / "docs/research/a/results/earlier-models.json"
    if config["dataset"] == "nonastreda" and old.exists():
        body["secondary"] = earlier(data, old, use) + body["secondary"]
    mean = lambda key, score: (lambda v: float(np.mean(list(v.values()))) if v else None)(averaged(data.get(key, {}), first, score))
    points = {n: (mean((n, "anchored", "path"), "energy"), mean((n, "natural", "registered"), "log_score")) for n in ("full", *(n for n, v in names.items() if v.get("hypothesis") == "D1"))}
    good = predictive.frontier(points)
    body["long_lived"] = challenge(args.manifest.split(","), first)
    body["trade_off"] = [dict(candidate=n, future_wear=points[n][0], life=points[n][1], not_beaten=good[n]) for n in good]
    for key, cell in sorted(data.items()):
        s = [v for v in seeds if v in cell]
        row = dict(candidate=key[0], scenario=key[1], protocol=key[2], seeds=s,
                   failed=sum(v.get("failed", 0) for seed in s for v in cell[seed].values()),
                   incomplete=sum(bool(v.get("incomplete")) for seed in s for v in cell[seed].values()))
        for score in (PATH if key[2] == "path" else EVENT):
            v = averaged(cell, s, score)
            if v:
                row[score], row["tools"] = float(np.mean(list(v.values()))), len(v)
        body["table"].append(row)
    where = Path(args.out) if args.out else ROOT / "docs/research/a/results"
    from .decisions import cohort
    choices = decision_tables(args.manifest.split(","), [n for n, v in names.items() if v["group"] == "primary"])
    main = body["primary"].get("measured anchor: energy")
    more = dict(tables=choices, cohort=cohort(main["per_tool"].values(), main["control_mean"]) if main else None, code=manifests.code_state(ROOT))
    if choices:
        manifests.write_atomic(where / "nonastreda-decisions.json", json.dumps(plain(more), indent=1, default=float) + "\n")
        manifests.write_atomic(where / "nonastreda-decisions.md", decision_text(more))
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
    if b.get("circumstances"):
        out += ["", "## `full` under other circumstances", "", "Seed 17, against the same forecasts under the usual circumstances: negative means that the circumstance costs something. `exchanged-between` gives every reading the rate evidence "
                "of another tool at the same wear and age, `exchanged-within` that of another pass of the same tool. If the first costs nothing, the rate evidence adds nothing to the damage, and A-H1 is refuted.", "",
                "| Circumstance | Score | Usual | Changed | Improvement | 95% interval | Tools better |", "|---|---|---:|---:|---:|---|---:|",
                *(f"| {c['name']} | {'' if '/path' in c['candidate'] else c['candidate'].split('/')[-1] + ' '}{c['score']} | {f(c['control_mean'], digits(c['score']))} | {f(c['candidate_mean'], digits(c['score']))} | {f(c['improvement'], digits(c['score']) + 1)} | "
                  f"{f(c['interval'][0], digits(c['score']) + 1)} to {f(c['interval'][1], digits(c['score']) + 1)} | {c['improved']}/{c['tools']} |" for c in b["circumstances"])]
    if b.get("exchange"):
        out += ["", "### Rate evidence of another tool against that of another pass of the same tool", "", "The rule of A-H1 (PROTOCOL.md): if the evidence of another tool at the same wear and age costs no more than that of the same tool, the rate signal does not belong "
                "to the tool. Negative means that another tool's evidence is worse.", "", "| Score | Same tool | Another tool | Improvement | 95% interval | Tools better |", "|---|---:|---:|---:|---|---:|",
                *(f"| {'' if '/path' in c['candidate'] else c['candidate'].split('/')[-1] + ' '}{c['score']} | {f(c['control_mean'], digits(c['score']))} | {f(c['candidate_mean'], digits(c['score']))} | {f(c['improvement'], digits(c['score']) + 1)} | "
                  f"{f(c['interval'][0], digits(c['score']) + 1)} to {f(c['interval'][1], digits(c['score']) + 1)} | {c['improved']}/{c['tools']} |" for c in b["exchange"])]
    if b.get("long_lived"):
        out += ["", "## Tools that lived long, forecast without any other long-lived tool (E3)", "", "Seed 17. A retrospective challenge on three tools: a description, no test. The control lacks as many tools of usual life.", "",
                "| Tool | Regime | Score | Without as many others | Without the long-lived |", "|---|---|---|---:|---:|",
                *(f"| {r['tool']} | {r['scenario']} | {'' if r['protocol'] == 'path' else r['protocol'] + ' '}{r['score']} | {f(r['without_others'])} | {f(r['without_long_lived'])} |" for r in b["long_lived"])]
    if b.get("trade_off"):
        out += ["", "## Future wear against life (4.2)", "", "Seed 17. Energy score of the changes from a measured start, and log score of the registered endpoint from sensors only. Lower is better on both.", "",
                "| Training objective | Future wear | Life | Beaten on both by another one |", "|---|---:|---:|---|",
                *(f"| {r['candidate']} | {f(r['future_wear'])} | {f(r['life'])} | {'no' if r['not_beaten'] else 'yes'} |" for r in b["trade_off"])]
    for title, kind, names in (("Future wear", "path", PATH), ("Registered endpoint, through the bridge", "registered", EVENT), ("Latent passage scored against the registered endpoint", "event", EVENT)):
        rows = [r for r in b["table"] if r["protocol"] == kind]
        out += ["", f"## {title}", "", "| Candidate | Circumstances | Seeds | Tools | " + " | ".join(names) + " |", "|---|---|---:|---:|" + "---:|" * len(names)]
        out += [f"| {r['candidate']} | {r['scenario']} | {len(r['seeds'])} | {r.get('tools', 0)} | " + " | ".join(f(r.get(n), digits(n)) for n in names) + " |" for r in rows]
    out += ["", "## Finished rows", "", "| Candidate | Finished |", "|---|---:|", *(f"| {n} | {v['succeeded']}/{v['rows']} |" for n, v in b["status"].items())]
    return "\n".join(out) + "\n"


def decision_text(b):
    f = lambda v, d=2: "-" if v is None else f"{v:.{d}f}"
    out = ["# Decisions with the forecasts of the development splits", "", "Written by `python -m wp12_research.run --stage report`. Registered endpoint; tools count equally. The records are replayed: nobody acted on these alarms,",
           "so nothing here is a saving. The costs of an early and of a missed change are unknown, therefore no threshold is called best.", ""]
    for c, of in b["tables"].items():
        for s, t in of.items():
            if s not in ("natural", "anchored"):
                continue
            out += [f"## `{c}`, {s}", "", f"{t['forecasts']} forecasts, {t['failed']} failed. Integrated Brier score {f(t['integrated_brier'], 3)}.", "", "| Interval | Coverage | Width (s) | Worst tool | Widest tool (s) | Ends beyond the horizon |", "|---|---:|---:|---|---|---:|",
                    *(f"| {k} | {f(v['covered'])} | {f(v['width'], 0)} | {f(v['worst'][0])} {v['worst'][1] or ''} | {f(v['widest'][0], 0)} {v['widest'][1] or ''} | {v['unbounded']} |" for k, v in t["coverage"].items())]
            if t["last_600_s"]:
                out += ["", f"Last 600 s before the limit: absolute error {f(t['last_600_s']['absolute_error'], 0)} s, signed {f(t['last_600_s']['signed_error'], 0)} s ({t['last_600_s']['forecasts']} forecasts)."]
            out += ["", "| Clock of the pass | Forecasts | Absolute error (s) | 90% coverage |", "|---|---:|---:|---:|", *(f"| {k} | {v['forecasts']} | {f(v['absolute_error'], 0)} | {f(v['covered_90'])} |" for k, v in t["clock"].items())]
            out += ["", "Predicted against observed share of tools at the limit:", "", "| Within | Predicted between | Forecasts | Predicted | Observed |", "|---|---|---:|---:|---:|",
                    *(f"| {h} | {r['low']:g} and {r['high']:g} | {r['forecasts']} | {f(r['predicted'])} | {f(r['observed'])} |" for h, v in t["reliability"].items() for r in v)]
            out += ["", "First alarm, no delay:", "", "| Horizon (s) | In a row | Threshold | Cost ratio early : missed | Missed | Never | Too early | Cutting time given up (s) |", "|---:|---:|---:|---:|---:|---:|---:|---:|",
                    *(f"| {r['horizon']:g} | {r['consecutive']} | {r['threshold']:g} | {f(r['cost_ratio'])} | {f(r['missed'])} | {f(r['never'])} | {f(r['early'])} | {f(r['discarded_s'], 0)} |" for r in t["frontier"] if r["delay"] == 0)]
            out += ["", "Forecasts sent to an inspection by the distance between the sources:", "", "| Kept | Inspections per tool | Absolute error (s) | 90% width (s) | 90% coverage |", "|---:|---:|---:|---:|---:|",
                    *(f"| {f(r['kept'])} | {f(r['inspections_per_tool'], 1)} | {f(r['absolute_error'], 0)} | {f(r['width_90'], 0)} | {f(r['covered_90'])} |" for r in t["selective"]["disagreement"]), ""]
    if b["cohort"]:
        out += ["## New tools that a confirmation would need", "", f"Smallest effect worth having, fixed beforehand: 10% of the control's path score, {f(b['cohort']['smallest_effect'], 4)}. The spread of ten tools that were used many times is itself a guess.", "",
                "| Spread of paired differences | Tools for 80% power |", "|---:|---:|", *(f"| {f(r['spread'], 4)} | {r['tools_for_80_percent'] or 'more than 60'} |" for r in b["cohort"]["rows"])]
    return "\n".join(out) + "\n"


STAGES = dict(simulate=simulate, transfer=transfer, explain=explain, conditioning=conditioning, resolution=resolution, uncertainty=uncertainty, report=report, filter=convergence, rollout=rollout, probes=probes)
