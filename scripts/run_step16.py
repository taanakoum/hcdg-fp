"""Comparisons the handbook asks for around the final model, on inner splits only (step 16, D-127, D-128).

    .venv/Scripts/python.exe -B -m scripts.run_step16 late|records|errors|comparators|slope|rates|ahead

late: photos dated at arrival instead of origin. records: wear with and without force, and the warning flags.
errors: law of a reading's error. comparators: Kaplan-Meier, robust slope, naive product, discrete hazard.
slope: the slope with shrinkage (D-130). rates: one speed of wear for all tools (D-129). ahead: the same for future wear (D-133). None of them changes the final model. Writes docs/hcdg/results/step-16-<part>.json.
"""

import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.stats import norm

from scripts.run_combinations import EXTRA, add
from scripts.run_final import DIRECT, WEAR
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE
from scripts.run_outages import KEEP, photo_view
from scripts.run_robustness import chosen, fallbacks
from scripts.run_structure import slim
from wp10_hcdg import calibration, dynamics, heads, record, train
from wp10_hcdg import eval as ev
from wp10_hcdg.adapters import baselines, source
from wp10_hcdg.eval import BIN_EDGES
from wp10_hcdg.heads import Spec
from wp10_hcdg.numerics import student_t
from wp10_hcdg.survival import summary

CACHE = source.ROOT / "artifacts/cache/step16"
LATE = ("clean", "3 passes late", "5 passes late", "1-5 passes late")
WORKERS = 2  # per part; parts can run side by side
STEP = 300.0  # s, interval of the discrete hazard
GROWTH = np.round(np.arange(0, 1.01, 0.1), 1)


def picks():
    r = json.loads((RESULTS / "step-09-final.json").read_text(encoding="utf-8"))["chosen_by_fold"]
    return {int(k): v for k, v in r.items()}


def setup(fold, tool):
    """(split, engine, prior, fitted heads) of one inner split, as chosen for its fold."""
    split = next(s for s in train.splits("inner") if (s.fold, s.predict) == (fold, tool))
    spec, c = chosen()[fold]
    process, prior = train.fit_process(split.fit, c, "all passes")
    more = [EXTRA["tool photo"]] if picks()[fold] == "final" else []
    return split, train.Forecaster(process), prior, [train.fit_head(h, split.fit) for h in [*fallbacks(spec), *more]]


class AtArrival:
    """Stands in for the Replay of an `Online`: each factor is dated at the pass end where it first counted."""

    def __init__(self, run):
        self.run, self.inner, self.first, self.own = run, run.replay, {}, {}
        self.inner.likelihood = lambda f: run._likelihood(self.own[f.factor_id])

    def update_to(self, nodes, factors):
        self.own |= {f.factor_id: f for f in factors}
        return self.inner.update_to(nodes, [replace(f, origin=self.first.setdefault(f.factor_id, nodes[-1])) for f in factors])


def kept(path, make):
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def arrival(job):
    fold, tool = job
    names = {v: CACHE / f"arrival-{fold}-{tool.split('/')[1]}-{v.replace(' ', '-')}.pkl" for v in LATE}
    ready = None if all(p.exists() for p in names.values()) else setup(fold, tool)

    def run(view):
        _, engine, prior, fitted = ready
        o = train.Online(engine, prior, fitted, tool, *photo_view(tool, view))
        o.replay = AtArrival(o)
        return slim(o.run())
    return job, {v: kept(p, lambda: run(v)) for v, p in names.items()}


def recorded(job):
    def run():
        split, engine, prior, fitted = setup(*job)
        o = record.Recorded(engine, prior, fitted, job[1], life=train.fit_life(FORCE, split.fit))
        return slim(o.run()), o.records
    return job, kept(CACHE / f"record-{job[0]}-{job[1].split('/')[1]}.pkl", run)


def pairs():
    return [(s.fold, s.predict) for s in train.splits("inner", True)]


def pool_map(f, jobs):
    with ProcessPoolExecutor(WORKERS) as pool:
        return dict(pool.map(f, jobs))


def late():
    y, splits = ev.truth(), {(s.fold, s.predict): s for s in train.splits("inner", True)}
    moved, scores = pool_map(arrival, pairs()), {}
    for k, s in splits.items():
        fold, tool = k
        stored = pickle.loads((KEEP / f"{fold}-{tool.split('/')[1]}.pkl").read_bytes())
        for v in LATE:
            for how, f in (("origin", stored[v]), ("arrival", moved[k][v])):
                scores.setdefault((v, how), {})[k] = ev.tool_scores(train.add_life(f, s.fit, tool, FORCE), y[tool])
                scores.setdefault((v, how + ", without force"), {})[k] = ev.tool_scores(f, y[tool])
    m = {k: ev.equal_tool(v) for k, v in scores.items()}
    return dict(scope="40 paired inner splits", models={f"{v}: dated at {h}": x for (v, h), x in m.items()},
                arrival_minus_origin={v + e: {q: ev.paired(m[v, "arrival" + e], m[v, "origin" + e], q) for q in ("mae", "log_score")}
                                      for v in LATE for e in ("", ", without force")})


def records():
    y, out, wear = ev.truth(), {}, {}
    flags = {}
    for (fold, tool), (f, rows) in pool_map(recorded, pairs()).items():
        s = train.series(tool)
        for r, grade, t in zip(rows, s["grade"], s["exposure_s"]):
            if grade is not None and t <= s["endpoint_s"]:
                for name in ("state", "state_without_force"):
                    w = r[name]["wear_um"]
                    wear.setdefault(name, {}).setdefault((fold, tool), []).append((w["mean"] - grade, w["q05"] <= grade <= w["q95"], w["q95"] - w["q05"]))
            if r["query_id"] in y[tool]:
                left, life = y[tool][r["query_id"]], r["remaining_life_s"]
                row = abs(life["mean"] - left), life["q05"] <= left <= life["q95"], life["q95"] - life["q05"], life["mean"] - left
                for name in (*r["flags"], *(["any warning"] if r["flags"] else ["no warning"])):
                    flags.setdefault(name, set()).add((fold, tool, r["query_id"]))
                out[fold, tool, r["query_id"]] = row

    def mean(keys):
        tools = {}
        for k in keys:
            tools.setdefault(k[1], []).append(out[k])
        return {t: np.mean(np.array(v, float), axis=0) for t, v in tools.items()}

    def table(name):
        on = mean(flags[name])
        off = mean([k for k in out if k not in flags[name] and k[1] in on])
        both = sorted(set(on) & set(off))
        def side(d):
            v = np.mean([d[t] for t in both], axis=0) if both else np.full(4, np.nan)
            return dict(zip(("mae", "coverage90", "width", "bias"), map(float, v)))
        return dict(queries=len(flags[name]), of=len(out), tools=len(on), tools_with_both=len(both), flagged=side(on), other_queries_of_these_tools=side(off))
    summary_ = {}
    for name, d in wear.items():
        tools = {}
        for (_, tool), v in d.items():
            tools.setdefault(tool, []).append([np.mean(np.abs([a for a, *_ in v])), np.mean([b for _, b, _ in v]), np.mean([c for *_, c in v]), np.mean([a for a, *_ in v])])
        summary_[name] = dict(per_tool={t: dict(zip(("mae", "coverage90", "width", "bias"), map(float, np.mean(v, axis=0)))) for t, v in tools.items()})
        summary_[name] |= {k: float(np.mean([v[k] for v in summary_[name]["per_tool"].values()])) for k in ("mae", "coverage90", "width", "bias")}
    return dict(scope="40 paired inner splits", wear_um=summary_, with_minus_without_force=ev.paired(summary_["state"], summary_["state_without_force"], "mae"),
                flags={n: table(n) for n in sorted(flags)})


def left_out(head, fit):
    """Residuals of the left-out readings a calibration was made of, and how far their inputs lay from the rest."""
    e, far, names = [], [], []
    for t in fit:
        blocks, valid, grade, early, _ = train.head_rows(head.spec, t)
        use = valid & np.isfinite(grade) & early
        ridge, b = train._ridge(head.spec, tuple(u for u in fit if u != t), head.rows), [x[use] for x in blocks]
        r = ridge.predict(b, head.alpha) - head.calibration.slope * grade[use]
        e.append(r - r.mean())
        far.append(ridge.distance(b, head.alpha))
        names += [t] * int(use.sum())
    return np.concatenate(e), np.concatenate(far), heads.weights(np.array(names))


def errors_of(split):
    """{law: log density per reading} on the validation tool, and the fitted growth."""
    spec, _ = chosen()[split.fold]
    laws, tool = {}, split.predict
    head = train.fit_head(spec, split.fit)
    e, far, w = left_out(head, split.fit)
    middle = float(np.median(far))
    best = max(((s, g) for s in calibration.SCALES for g in GROWTH),
               key=lambda p: float((w * student_t(e, p[0] * (far / middle) ** p[1], 5.0)).sum()))
    blocks, valid, grade, early, _ = train.head_rows(spec, tool)
    use = valid & np.isfinite(grade) & early & head.supported(blocks)
    z, y, d = head.proxies(blocks)[use], grade[use], head.ridge.distance(blocks, head.alpha)[use]
    normal = train.fit_head(replace(spec, nu=200.0), split.fit).calibration
    c = head.calibration
    for name, scale, nu in (("Student-t, constant scale", np.full(len(z), c.scale), 5.0), ("Gaussian, constant scale", np.full(len(z), normal.scale), 200.0),
                            ("Student-t, scale grows with distance", best[0] * (d / middle) ** best[1], 5.0)):
        r = z - c.intercept - c.slope * y - calibration.NODES[:, None] * c.tool_sd
        joint = np.log(calibration.WEIGHTS) + student_t(r, scale, nu).sum(axis=1)
        laws[name] = float(np.logaddexp.reduce(joint) / len(z))
    return (split.fold, tool), (laws, float(best[1]))


def errors():
    done = pool_map(errors_of, train.splits("inner"))
    names = list(next(iter(done.values()))[0])
    m = {n: ev.equal_tool({k: dict(log_density=v[0][n]) for k, v in done.items()}) for n in names}
    return dict(scope="90 inner splits, main head; higher is better", models=m, growth={f"{k[0]}/{k[1]}": v[1] for k, v in done.items()},
                minus_constant={n: ev.paired(m[n], m[names[0]], "log_density") for n in names[1:]})


def point_forecast(events, m, sd):
    """Normal error around m, cut at zero, as for the direct regression."""
    s = norm.sf((BIN_EDGES[None] - m[:, None]) / sd)
    s[:, 0] = 1.0
    q = {k: np.maximum(m + sd * norm.ppf(k), 0.0) for k in (0.05, 0.5, 0.95)}
    return dict(events=events, mean=np.maximum(m, 0).tolist(), median=q[0.5].tolist(), lo=q[0.05].tolist(), hi=q[0.95].tolist(), survival=s)


def curves(events, survival):
    q = [summary(BIN_EDGES, s) for s in survival]
    return dict(events=events, mean=[r["mean"] for r in q], median=[r["quantiles"][0.5] for r in q], lo=[r["quantiles"][0.05] for r in q],
                hi=[r["quantiles"][0.95] for r in q], survival=np.stack(survival))


def kaplan_meier(split):
    """Survival of the fit tools' lives, given that this tool is still in use."""
    life = np.array([1000 * train._end(FORCE, t) for t in split.fit])
    events, s = train.pass_ends(split.predict)
    return curves(events, [(life[None] > t + BIN_EDGES[:, None]).sum(axis=1) / max((life > t).sum(), 1) for t in s])


def theil_sen(s, w):
    i, j = np.triu_indices(len(s), 1)
    slope = float(np.median((w[j] - w[i]) / (s[j] - s[i])))
    return slope, float(np.median(w - slope * s))


def slope_life(z, ok, s, c, fleet):
    """Remaining life (s) at each pass end from the readings released before it."""
    w, out = (z - c.intercept) / c.slope, []
    for k in range(len(s)):
        at = np.flatnonzero(ok[:k])
        slope, start = theil_sen(s[at], w[at]) if len(at) > 2 else (0.0, 0.0)
        out.append((train.LIMIT - start - slope * s[k]) / slope if slope > 1e-6 else fleet - s[k])
    return np.clip(out, 0, BIN_EDGES[-1])


def robust_slope(split):
    head = train.fit_head(chosen()[split.fold][0], split.fit)
    ends = {t: 1000 * train._end(FORCE, t) for t in split.fit}
    square = []
    for t in split.fit:
        rest = tuple(u for u in split.fit if u != t)
        blocks, valid, *_ = train.head_rows(head.spec, t)
        s = np.array(train.pass_ends(t)[1])
        m = slope_life(train._ridge(head.spec, rest, head.rows).predict(blocks, head.alpha), valid, s, head.calibration, np.mean([ends[u] for u in rest]))
        square.append(np.mean((m - (ends[t] - s))[s < ends[t]] ** 2))
    blocks, valid, *_ = train.head_rows(head.spec, split.predict)
    events, s = train.pass_ends(split.predict)
    m = slope_life(head.proxies(blocks), valid & head.supported(blocks), np.array(s), head.calibration, np.mean(list(ends.values())))
    return point_forecast(events, m, float(np.sqrt(np.mean(square))))


def shrunk_life(z, ok, s, c, fleet, slopes):
    """As `slope_life`, with the slope drawn towards that of the fit tools. slopes: (fleet slope, its precision,
    variance of a reading)."""
    w, out, (centre, prior, noise) = (z - c.intercept) / c.slope, [], slopes
    for k in range(len(s)):
        at = np.flatnonzero(ok[:k])
        if not len(at):
            out.append(fleet - s[k])
            continue
        known = np.sum((s[at] - s[at].mean()) ** 2) / noise
        b = (known * (theil_sen(s[at], w[at])[0] if len(at) > 1 else 0.0) + prior * centre) / (known + prior)
        out.append((train.LIMIT - np.median(w[at] - b * s[at]) - b * s[k]) / b if b > 1e-6 else fleet - s[k])
    return np.clip(out, 0, BIN_EDGES[-1])


def shrunken_slope(split):
    head = train.fit_head(chosen()[split.fold][0], split.fit)
    c, ends, own = head.calibration, {t: 1000 * train._end(FORCE, t) for t in split.fit}, {}
    for t in split.fit:
        blocks, valid, *_ = train.head_rows(head.spec, t)
        s = np.array(train.pass_ends(t)[1])
        z = train._ridge(head.spec, tuple(u for u in split.fit if u != t), head.rows).predict(blocks, head.alpha)
        at = valid & (s <= ends[t])
        w = (z[at] - c.intercept) / c.slope
        b, a = theil_sen(s[at], w)
        own[t] = z, valid, s, b, np.mean((w - a - b * s[at]) ** 2)

    def fleet(tools):
        b = np.array([own[t][3] for t in tools])
        return float(np.median(b)), 1 / float(np.var(b, ddof=1)), float(np.mean([own[t][4] for t in tools]))
    square = []
    for t in split.fit:
        rest = [u for u in split.fit if u != t]
        z, valid, s, *_ = own[t]
        m = shrunk_life(z, valid, s, c, np.mean([ends[u] for u in rest]), fleet(rest))
        square.append(np.mean((m - (ends[t] - s))[s < ends[t]] ** 2))
    blocks, valid, *_ = train.head_rows(head.spec, split.predict)
    events, s = train.pass_ends(split.predict)
    m = shrunk_life(head.proxies(blocks), valid & head.supported(blocks), np.array(s), c, np.mean(list(ends.values())), fleet(split.fit))
    return (split.fold, split.predict), point_forecast(events, m, float(np.sqrt(np.mean(square))))


def slope():
    y, stored = ev.truth(), json.loads((RESULTS / "step-16-comparators.json").read_text(encoding="utf-8"))["models"]["final model"]
    m = ev.equal_tool({k: ev.tool_scores(f, y[k[1]]) for k, f in pool_map(shrunken_slope, train.splits("inner")).items()})
    return dict(scope="90 inner splits", models={"robust slope with shrinkage": m},
                final_minus={"robust slope with shrinkage": {q: ev.paired(stored, m, q) for q in ("mae", "interval_score", "log_score")}})


def naive(split, engine, prior, text):
    """Every reading an independent measurement: no error shared by a tool, no discount for repeated errors."""
    specs = [chosen()[split.fold][0], *([EXTRA["tool photo"]] if picks()[split.fold] == "final" else []),
             *([h for h in fallbacks(chosen()[split.fold][0]) if h.name.startswith("log")] if text else [])]
    total = {}
    for spec in specs:
        h = train.fit_head(spec, split.fit)
        h = replace(h, calibration=replace(h.calibration, tool_sd=0.0, repeat=0.0))
        total = add(total, {k: t[:1] for k, t in train.evidence(h, split.predict, engine.grid.wear).items()})
    f = engine(prior, split.predict, after=total, scenarios=[1.0])
    life = train.fit_life(FORCE, split.fit)
    if not life.calibration.usable:
        return f
    life = replace(life, calibration=replace(life.calibration, between=0.0, repeat=0.0))
    m, s, new = life.readings(split.predict)
    return curves(f["events"], [life.update(f["survival"][k], s[k], m[:k + 1][new[:k + 1]], s[:k + 1][new[:k + 1]]) for k in range(len(s))])


@lru_cache(maxsize=None)
def periods(tool):
    """(inputs of each query, their remaining life in s) of one tool before its limit."""
    b, s, _ = train._life_inputs(DIRECT, tool)
    left = 1000 * (train._end(DIRECT, tool) - s)
    return [c[left > 0] for c in b], left[left > 0]


def expand(z, left, top):
    """Person-period rows: one per interval the query is still at risk in."""
    x, y, owner = [], [], []
    for i, v in enumerate(left):
        n = int(np.ceil(v / STEP))
        u = np.minimum((np.arange(n) + 0.5) * STEP / 1000, top)
        x.append(np.column_stack([np.repeat(z[i:i + 1], n, axis=0), u, u ** 2]))
        y.append(np.arange(n) == n - 1)
        owner += [i] * n
    return np.concatenate(x), np.concatenate(y).astype(float), np.array(owner)


def hazard(tools):
    """{penalty: coefficients}, the standardisation and the longest trained horizon (ks), for one set of tools."""
    parts = [periods(t) for t in tools]
    names = np.concatenate([[t] * len(p[1]) for t, p in zip(tools, parts)])
    w = heads.weights(names)
    inputs = heads.Inputs([np.concatenate(b) for b in zip(*(p[0] for p in parts))], replace(DIRECT, sources=(("clock", 0), *DIRECT.sources)), w)
    left = np.concatenate([p[1] for p in parts])
    top = float(left.max()) / 1000
    x, y, owner = expand(inputs([np.concatenate(b) for b in zip(*(p[0] for p in parts))]), left, top)
    v = w[owner]
    mean, sd = v @ x / v.sum(), np.sqrt(v @ (x - v @ x / v.sum()) ** 2 / v.sum())
    sd = np.where(sd > 1e-9, sd, 1.0)
    x = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    out, beta = {}, np.zeros(x.shape[1])
    for a in sorted(train.LIFE_ALPHAS, reverse=True):
        ridge = a * np.eye(len(beta))
        ridge[0, 0] = 0.0
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
            step = np.linalg.solve((x * (v * p * (1 - p))[:, None]).T @ x + ridge + 1e-10 * np.eye(len(beta)), x.T @ (v * (y - p)) - ridge @ beta)
            beta = beta + step
            if np.abs(step).max() < 1e-8:
                break
        out[a] = beta.copy()
    return tools, (out, inputs, mean, sd, top)


def hazard_loss(fit, tool):
    """{penalty: negative log likelihood per query} of a tool the fit never saw."""
    out, inputs, mean, sd, top = fit
    b, left = periods(tool)
    x, y, _ = expand(inputs(b), left, top)
    x = np.column_stack([np.ones(len(x)), (x - mean) / sd])
    return {a: float(np.logaddexp(0, np.where(y == 1, -1, 1) * (x @ beta)).sum() / len(left)) for a, beta in out.items()}


def discrete_hazard(split, fits):
    held = [hazard_loss(fits[tuple(u for u in split.fit if u != t)], t) for t in split.fit]
    alpha = min(train.LIFE_ALPHAS, key=lambda a: np.mean([h[a] for h in held]))
    out, inputs, mean, sd, top = fits[split.fit]
    z = inputs(train._life_inputs(DIRECT, split.predict)[0])
    u = np.minimum((np.arange(int(BIN_EDGES[-1] / STEP)) + 0.5) * STEP / 1000, top)
    rows = []
    for q in z:
        x = (np.column_stack([np.repeat(q[None], len(u), axis=0), u, u ** 2]) - mean) / sd
        alive = -np.logaddexp(0, out[alpha][0] + x @ out[alpha][1:])  # log(1 - hazard) of each interval
        rows.append(np.exp(np.interp(BIN_EDGES, np.arange(len(u) + 1) * STEP, np.append(0.0, np.cumsum(alive)))))
    return curves(train.pass_ends(split.predict)[0], rows)


def simple(tool):
    """Comparators that need a filter run or a head, for every inner split that forecasts this tool."""
    out, engines = {}, {}
    for s in train.splits("inner"):
        if s.predict == tool:
            process, prior = train.fit_process(s.fit, chosen()[s.fold][1], "all passes")
            engine = engines.setdefault(process, train.Forecaster(process))
            out[s.fold] = {"Kaplan-Meier": kaplan_meier(s), "robust slope": robust_slope(s), "naive product": naive(s, engine, prior, False),
                           "naive product, text counted again": naive(s, engine, prior, True)}
    return tool, out


def comparators():
    y, stored, splits = ev.truth(), baselines.stored("A1rwWF"), train.splits("inner")
    sets = sorted({s.fit for s in splits} | {tuple(u for u in s.fit if u != t) for s in splits for t in s.fit})
    fits = pool_map(hazard, sets)
    done, forecasts = pool_map(simple, sorted(y)), {}
    for s in splits:
        k = s.fold, s.predict
        base = pickle.loads((source.ROOT / f"artifacts/cache/final/{s.predict.split('/')[1]}.pkl").read_bytes())[WEAR[picks()[s.fold]], "power-110", s.fold]
        for n, f in {"final model": train.add_life(base, s.fit, s.predict, FORCE), **done[s.predict][s.fold], "discrete hazard": discrete_hazard(s, fits)}.items():
            forecasts.setdefault(n, {})[k] = f
    scores = {n: {k: ev.tool_scores(f, y[k[1]]) for k, f in d.items()} for n, d in forecasts.items()}
    m = {n: ev.equal_tool(d) for n, d in scores.items()}
    return dict(scope="90 inner splits", models=m, on_40_pairs={n: ev.equal_tool({k: v for k, v in d.items() if k in stored}) for n, d in scores.items()},
                final_minus={n: {q: ev.paired(m["final model"], m[n], q) for q in ("mae", "interval_score", "log_score")} for n in m if n != "final model"})


def one_speed(fit, c):
    """(process, prior) in which every tool wears at the same speed, fitted like `train.fit_process`."""
    g, narrow = dynamics.grid(c), dynamics.Hyper(rate_sd=(0.05, 0.051))  # the grid needs two values
    grids = [(k, n) for k in train.KAPPAS for n in train.NOISES]
    tables = {t: train.grade_tables(t, c, "all passes") for t in fit}
    fits = [dynamics.fit_prior([tables[t][i] for t in fit], dynamics.Process(c, *pair), g, narrow) for i, pair in enumerate(grids)]
    best = max(range(len(grids)), key=lambda i: fits[i].log_evidence)
    rate = fits[best].p.sum(axis=1)
    p = np.zeros_like(fits[best].p)
    p[np.searchsorted(np.cumsum(rate), 0.5)] = fits[best].p.sum(axis=0)
    return dynamics.Process(c, *grids[best]), replace(fits[best], p=p)


def fixed(job):
    """Forecasts of one split with one speed for all tools, without force."""
    def run():
        split, _, _, fitted = setup(*job)
        process, prior = one_speed(split.fit, chosen()[job[0]][1])
        return slim(train.Online(train.Forecaster(process), prior, fitted, job[1]).run())
    return job, kept(CACHE / f"one-speed-{job[0]}-{job[1].split('/')[1]}.pkl", run)


def rates():
    y, splits, scores = ev.truth(), {(s.fold, s.predict): s for s in train.splits("inner", True)}, {}
    done = pool_map(fixed, pairs())
    for k, s in splits.items():
        own = pickle.loads((KEEP / f"{k[0]}-{k[1].split('/')[1]}.pkl").read_bytes())["clean"]
        for n, f in (("own speed", own), ("one speed", done[k])):
            scores.setdefault(n, {})[k] = ev.tool_scores(train.add_life(f, s.fit, k[1], FORCE), y[k[1]])
            scores.setdefault(n + ", without force", {})[k] = ev.tool_scores(f, y[k[1]])
    m = {n: ev.equal_tool(v) for n, v in scores.items()}
    return dict(scope="40 paired inner splits", models=m, own_minus_one={e or "with force": {q: ev.paired(m["own speed" + e], m["one speed" + e], q) for q in ("mae", "log_score")}
                                                                          for e in ("", ", without force")})


def expected_wear(wear, speed, c, s, later):
    """Mean wear at exposure `later` (s), given mean wear and speed (um per 1,000 s) at exposure s."""
    rate = speed / (c * (s / 1000) ** (c - 1))
    return wear + rate * ((later / 1000) ** c - (s / 1000) ** c)


def ahead():
    errors_ = {}
    for fold, tool in pairs():
        c, s = chosen()[fold][1], train.series(tool)
        name = f"{fold}-{tool.split('/')[1]}.pkl"
        rows = pickle.loads((CACHE / f"record-{name}").read_bytes())[1]
        one = pickle.loads((CACHE / f"one-speed-{name}").read_bytes())
        at, grade = s["exposure_s"], s["grade"]
        for far in (8, 16):
            for k in range(len(at) - far):
                if at[k + far] > s["endpoint_s"] or grade[k + far] is None:
                    continue
                states = {n: (rows[k][key]["wear_um"]["mean"], rows[k][key]["speed_um_per_ks"]["mean"])
                          for n, key in (("own speed", "state_without_force"), ("own speed, with force", "state"))}
                states["one speed"] = one["wear"][k], one["rate"][k] * c * (at[k] / 1000) ** (c - 1)
                for n, (w, v) in states.items():
                    e = expected_wear(w, v, c, at[k], at[k + far]) - grade[k + far]
                    errors_.setdefault((far, n), {}).setdefault((fold, tool), []).append(e)
    m = {k: ev.equal_tool({j: dict(mae=float(np.mean(np.abs(e))), bias=float(np.mean(e))) for j, e in v.items()}) for k, v in errors_.items()}
    return dict(scope="40 paired inner splits, wear in um", models={f"{n}, {far} passes ahead": v for (far, n), v in m.items()},
                own_minus_one={f"{far} passes ahead": ev.paired(m[far, "own speed"], m[far, "one speed"], "mae") for far in (8, 16)})


PARTS = dict(late=late, records=records, errors=errors, comparators=comparators, slope=slope, rates=rates, ahead=ahead)

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        r = PARTS[name]()
        (RESULTS / f"step-16-{name}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
        for n, v in r.get("models", {}).items():
            print(f"{n:48s}", {k: round(x, 3) for k, x in v.items() if isinstance(x, float)})
        for key in ("arrival_minus_origin", "minus_constant", "final_minus", "wear_um", "with_minus_without_force", "flags", "own_minus_one"):
            if key in r:
                print(key, json.dumps(r[key], default=str)[:6000])
