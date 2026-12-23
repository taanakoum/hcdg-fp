"""Which tools may be used for what. Every fit receives a Split and sees only rows of its fit tools."""

import hashlib
import inspect
import json
import os
import pickle
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.stats import norm

from . import calibration, contracts, dynamics, features, heads
from . import filter as flt
from .adapters import outcomes, source
from .dynamics import Process
from .eval import BIN_EDGES
from .lineage import Ledger, Outage, Policy, Source
from .survival import SurvivalTable, reweight, summary

# Candidates, fixed before any score was computed (D-022, D-023); the simplest comes first.
CLOCKS = (1.0, 1.25, 1.5, 2.0)
GRADE_SCOPES = ("all passes", "before the limit")
KAPPAS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)  # below 0.02 the grid is not verified
NOISES = (4.0, 6.0, 8.0, 11.0, 15.0)  # um
LIMIT = 110.0
LONGEST_S = 7000.0 + BIN_EDGES[-1]  # longest exposure at a query plus the last horizon
CACHE = source.ROOT / "artifacts/cache/grades"
NEURAL = source.ROOT / "artifacts/cache/neural"
TOLERANCE = 0.05  # nats; D-022


class Split(NamedTuple):
    fold: int            # outer fold; its test tool is in neither list unless role is "outer"
    role: str            # "inner" (validation tool predicted) or "outer" (test tool predicted)
    fit: tuple           # tools every transform, head, process and calibrator may use
    predict: str         # the one tool to forecast

    def rows(self, rows):
        """Rows of the fit tools only."""
        return [r for r in rows if r["tool_id"] in self.fit]


def folds():
    return json.loads((source.ROOT / "data/folds.json").read_text(encoding="utf-8"))["folds"]


def splits(role, registered_only=False):
    """All inner splits (90, or the 40 that stored WP09 forecasts cover) or the 10 outer splits."""
    out, tests = [], {f["fold"]: f["test"] for f in folds()}
    for f in folds():
        if role == "outer":
            out.append(Split(f["fold"], role, tuple(f["train"]), f["test"]))
        elif role == "inner":
            out += [Split(f["fold"], role, tuple(i["fit"]), i["validation"]) for i in f["inner"]
                    if not registered_only or i["validation"] in f["registered_inner"]]
        else:
            raise ValueError(f"Unknown role {role!r}")
    for s in out:
        if s.predict in s.fit or (role == "inner" and tests[s.fold] in s.fit + (s.predict,)):
            raise ValueError(f"tools cross a boundary in {s}")
    return out


_HIDDEN = set()


def hide(tool):
    """From here on this process knows neither grades nor endpoint of the tool; using them is an error."""
    _HIDDEN.add(tool)
    for f in (series, _end, head_rows, _ridge, fit_head, _life_ridge, fit_life):
        f.cache_clear()


@lru_cache(maxsize=None)
def series(tool):
    """Pass ends of one tool in order: event_ids, exposure_s, raw grade (None if absent) and endpoint_s. Shared: do not
    change the result."""
    if tool in _HIDDEN:
        events, exposure = pass_ends(tool)
        return dict(tool=tool, events=events, exposure_s=exposure, grade=[None] * len(events), endpoint_s=float("nan"))
    grades = {r["event_id"].rsplit("/", 1)[0]: r["wear_um"] for r in outcomes.read_store("wear")}
    rows = sorted((r for r in outcomes.read_store("targets") if r["tool_id"] == tool), key=lambda r: r["exposure_s"])
    end = next(r["endpoint_s"] for r in outcomes.read_store("endpoints") if r["tool_id"] == tool and r["registered"])
    return dict(tool=tool, events=[r["event_id"] for r in rows], exposure_s=[r["exposure_s"] for r in rows],
                grade=[grades.get(r["event_id"].rsplit("/", 1)[0]) for r in rows], endpoint_s=end)


@lru_cache(maxsize=None)
def grade_tables(tool, c, scope):
    """Likelihood of one tool's own grades for every (kappa, noise). Cached under everything it depends on."""
    s = series(tool)
    grades = [y if scope == "all passes" or t <= s["endpoint_s"] else None for y, t in zip(s["grade"], s["exposure_s"])]
    code = [source.sha256(source.ROOT / f"wp10_hcdg/{f}.py") for f in ("numerics", "dynamics")]
    out = []
    for kappa in KAPPAS:
        parts = [tool, c, scope, grades, s["exposure_s"], kappa, NOISES, code]
        path = CACHE / f"{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:32]}.npy"
        if not path.exists():
            t = dynamics.grade_tables(grades, s["exposure_s"], c, [kappa], NOISES, dynamics.grid(c))
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.stack([t[kappa, n] for n in NOISES])[:, :round(dynamics.W0_TOP / 0.5) + 1])
        out.append(np.load(path))
    return np.concatenate(out)


@lru_cache(maxsize=None)
def fit_process(fit, c, scope):
    """(process, prior) from the raw grades of the fit tools: best dispersion and noise by marginal likelihood."""
    g = dynamics.grid(c)
    tables = {t: grade_tables(t, c, scope) for t in fit}
    pairs = [(k, n) for k in KAPPAS for n in NOISES]
    fits = [dynamics.fit_prior([tables[t][i] for t in fit], Process(c, *pair), g) for i, pair in enumerate(pairs)]
    best = max(range(len(pairs)), key=lambda i: fits[i].log_evidence)
    return Process(c, *pairs[best]), fits[best]


@lru_cache(maxsize=1)
def _events():
    return contracts.read(source.ROOT / "data/events/events.parquet", contracts.EVENTS)


@lru_cache(maxsize=None)
def pass_ends(tool):
    """(event ids, exposures in seconds) of every pass end, from the label-free event table."""
    rows = sorted((r for r in _events() if r["tool_id"] == tool and r["kind"] == "pass_end"),
                  key=lambda r: r["release_order"])
    return [r["event_id"] for r in rows], [r["origin_end"] for r in rows]


class Forecaster:
    """Forecasts for any tool under one process; keeps the transitions and the survival table between tools."""

    def __init__(self, process, spacing=0.5, limit=LIMIT):
        self.process, self.grid = process, dynamics.grid(process.c, spacing)
        self.table = SurvivalTable(self.grid, process, limit, LONGEST_S)
        self.steps = lru_cache(maxsize=2)(
            lambda tool: dynamics.transitions(pass_ends(tool)[1], self.process, self.grid))

    def __call__(self, prior, tool, before=None, after=None, scenarios=None):
        """scenarios: prior weights of a persistent sensor error, the first axis of the evidence tables."""
        events, exposure = pass_ends(tool)
        start = prior.p if scenarios is None else prior.p * np.asarray(scenarios)[:, None, None]
        rows = flt.forecast(start, self.steps(tool), exposure, self.table, before, after, BIN_EDGES)
        return _collect(events, rows)


def select(scores, order, tolerance=TOLERANCE):
    """D-022: the first candidate in `order` (simplest first) within `tolerance` of the lowest score."""
    best = min(scores[c] for c in order)
    return next(c for c in order if scores[c] <= best + tolerance)


ROW_SCOPES = ("before the limit", "all passes")


def _clock_control(tool):
    """Control only: acquisition block and exposure posing as a sensor (I.9, I.10)."""
    events, s = pass_ends(tool)
    s = np.array(s) / 1000
    block = np.array([[e.rsplit("/", 1)[0].endswith(f"B{b}") for b in (1, 2, 3, 4)] for e in events], float)
    return np.column_stack([s, s ** 2, block]), np.ones(len(s), bool)


@lru_cache(maxsize=512)
def head_rows(spec, tool, store=None):
    """(blocks, valid, grade, before the limit?, units) of one tool in pass order. A row needs its first source."""
    passes = [e.rsplit("/", 1)[0] for e in pass_ends(tool)[0]]
    parts = [_clock_control(tool) if name == "clock" else features.rows(name, passes, store=store) for name, _ in spec.sources]
    s = series(tool)
    y = np.array([np.nan if v is None else v for v in s["grade"]])
    units = [p.rsplit("B", 1)[1] for p in passes]
    blocks, valid = [x for x, _ in parts], parts[0][1]
    if spec.masked:
        where = features.places(spec.sources)
        for m in spec.masked:
            blocks = heads.remove(blocks, where[m])
    return blocks, valid, y, np.array(s["exposure_s"]) <= s["endpoint_s"], units


@dataclass
class FittedHead:
    spec: heads.Spec
    ridge: heads.Ridge
    alpha: float
    rows: str
    calibration: calibration.Calibration
    error: float  # out-of-fold wear error of the chosen setting, um
    reach: float = np.inf  # largest distance of a left-out fit-tool row from the training rows (D-076)

    def proxies(self, blocks):
        return self.ridge.predict(blocks, self.alpha)

    def supported(self, blocks):
        """Rows whose inputs lie within the range of the training rows. Neural heads have no such measure."""
        return self.ridge.distance(blocks, self.alpha) <= self.reach if np.isfinite(self.reach) else np.ones(len(blocks[0]), bool)


@lru_cache(maxsize=256)
def _ridge(spec, tools, scope):
    """The regression behind a head. Copies that differ only in what they do without share it."""
    if spec.masked:
        return _ridge(replace(spec, masked=()), tools, scope)
    if spec.model == "ridge":
        return _regression(spec, tools, scope)
    # neural fits are slow and shared by several splits; the name holds everything that determines them
    key = hashlib.sha256(repr((spec, tools, scope, _code(), _torch())).encode()).hexdigest()[:32]
    path = NEURAL / f"{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    model = _regression(spec, tools, scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}")
    part.write_bytes(pickle.dumps(model))
    os.replace(part, path)
    return model


@lru_cache(maxsize=None)
def _code():
    """Digest of the code and the feature files behind a fitted head."""
    h = hashlib.sha256()
    here = source.ROOT / "wp10_hcdg"
    for p in [here / n for n in ("heads.py", "features.py")] + sorted((source.ROOT / "data/features").glob("*.npz")):
        h.update(p.name.encode() + p.read_bytes())
    h.update((inspect.getsource(_regression) + inspect.getsource(head_rows)).encode())
    return h.hexdigest()


def _torch():
    import torch
    return torch.__version__


def _regression(spec, tools, scope):
    x, y, names, units, order = [], [], [], [], []
    for t in tools:
        blocks, valid, grade, early, unit = head_rows(spec, t)
        use = valid & np.isfinite(grade) & (early | (scope == "all passes"))
        x.append([b[use] for b in blocks])
        y.append(grade[use])
        names += [t] * use.sum()
        units += [u for u, k in zip(unit, use) if k]
        order += list(np.flatnonzero(use))
    names = np.array(names)
    pairs = heads.same_unit_pairs(names, units, np.array(order)) if spec.difference else None
    blocks, y, share = [np.concatenate(b) for b in zip(*x)], np.concatenate(y), None
    natural = len(y)
    if spec.dropout:
        blocks, y, names, share = heads.augment(blocks, spec, y, names, features.places(spec.sources))
    model = heads.Ridge if spec.model == "ridge" else heads.Network
    return model(blocks, spec, y, names, pairs, share, natural)


@lru_cache(maxsize=None)
def fit_head(spec, fit):
    """Head and calibration from the fit tools only.

    Penalty and training rows are those with the lowest error when each fit tool in turn is left out. The calibration
    uses the same left-out proxies, so no residual comes from a head that saw its tool.
    """
    best, settings = None, heads.ALPHAS if spec.model == "ridge" else heads.STEPS
    for scope in ROW_SCOPES:
        held = {}
        for t in fit:
            ridge = _ridge(spec, tuple(u for u in fit if u != t), scope)
            blocks, valid, grade, early, unit = head_rows(spec, t)
            use = valid & np.isfinite(grade) & early
            held[t] = ({a: ridge.predict([b[use] for b in blocks], a) for a in settings}, grade[use],
                       np.flatnonzero(use), [u for u, k in zip(unit, use) if k])
        for a in settings:
            error = float(np.mean([np.mean(abs(z[a] - y)) for z, y, _, _ in held.values()]))
            if best is None or error < best[0]:
                best = error, a, scope, held
    error, a, scope, held = best
    cal = calibration.fit(np.concatenate([v[0][a] for v in held.values()]), np.concatenate([v[1] for v in held.values()]),
                          np.concatenate([[t] * len(v[1]) for t, v in held.items()]),
                          np.concatenate([v[2] for v in held.values()]), sum((v[3] for v in held.values()), []),
                          spec.structure, spec.nu, spec.discount)
    reach = np.inf
    if spec.model == "ridge":
        reach = 0.0
        for t in fit:
            blocks, valid, grade, early, _ = head_rows(spec, t)
            use = valid & np.isfinite(grade) & early
            if use.any():
                far = _ridge(spec, tuple(u for u in fit if u != t), scope).distance([b[use] for b in blocks], a)
                reach = max(reach, float(far.max()))
    return FittedHead(spec, _ridge(spec, fit, scope), a, scope, cal, error, reach)


def evidence(head, tool, wear, store=None, guard=True):
    """{pass index: log likelihood table} of one head for one tool; empty if the head carries no information.
    guard: leave out readings whose inputs lie outside the range of the training rows."""
    blocks, valid, _, _, units = head_rows(head.spec, tool, store)
    if not head.calibration.usable:
        return {}
    names = sorted(set(units))
    if head.spec.swap:
        # a fit tool's readings at the nearest exposure, through a head that never saw that tool
        donor, rest = head.calibration.tools[0], head.calibration.tools[1:]
        other, ok, _, _, _ = head_rows(head.spec, donor)
        own, theirs = np.array(pass_ends(tool)[1]), np.array(pass_ends(donor)[1])
        near = np.flatnonzero(ok)[abs(own[:, None] - theirs[ok][None]).argmin(axis=1)]
        z = fit_head(head.spec, rest).proxies(other)[near]
        return {k: head.calibration.loglik(z[k], wear, names.index(units[k])) for k in range(len(own))}
    z = head.proxies(blocks)
    valid = valid & head.supported(blocks) if guard else valid
    return {int(k): head.calibration.loglik(z[k], wear, names.index(units[k])) for k in np.flatnonzero(valid)}


@lru_cache(maxsize=None)
def tool_events(tool):
    """One tool's label-free events in release order, and the links between them."""
    rows = sorted((r for r in _events() if r["tool_id"] == tool), key=lambda r: (r["release_order"], r["kind"] != "pass_end"))
    links = contracts.read(source.ROOT / "data/events/parents.parquet", contracts.PARENTS)
    ids = {r["event_id"] for r in rows}
    return rows, [p for p in links if p["child_id"] in ids]


class Online:
    """Forecasts of one tool, made event by event through the ledger.

    fitted: heads in order of preference. Each forecast uses exactly what has been released when its pass ends. A
    photo of that pass arrives later and changes later forecasts only.
    """

    def __init__(self, engine, prior, fitted, tool, outage=Outage(), delay=None, store=None, life=None, guard=True):
        """guard: mask readings outside the range of the training rows. life: FittedLife, evidence on total life next to the wear heads. delay: {event id: number of pass ends by which its delivery is postponed}. store: see features.rows."""
        for h in fitted:
            if any(name in ("force", "clock") for name, _ in h.spec.sources) or h.spec.swap:
                raise ValueError(f"{h.spec.name} compares with a reference the ledger does not track")
        self.engine, self.tool, self.fitted = engine, tool, {h.spec.name: h for h in fitted}
        self.delay, self.store, self.guard = delay or {}, store, guard
        self.events, links = tool_events(tool)
        self.sources = {h.spec.name: Source(h.spec.name, tuple(dict.fromkeys(
            m for name, _ in h.spec.sources for m in features.reads(name) if m not in h.spec.masked)), _version(h))
            for h in fitted if h.calibration.usable}
        self.life = life if life and life.calibration.usable else None
        policy = tuple(self.sources.values())
        if self.life:
            if any(not features.SOURCES[n][0] for n, _ in life.spec.sources):
                raise ValueError("life evidence from photos would need their delivery date")
            reads = tuple(dict.fromkeys(m for n, _ in life.spec.sources for m in features.reads(n)))
            if any(set(reads) & set(x.reads) for x in policy):
                raise ValueError("a recording cannot count as wear and as life evidence")
            policy += (Source("life", reads, hashlib.sha256(repr(life).encode()).hexdigest()[:12]),)
            self.readings = life.readings(tool, store, guard)
        self.ledger = Ledger(Policy(policy), links, outage)
        self.names, self.exposure = pass_ends(tool)
        self.index = {s: k for k, s in enumerate(self.exposure)}
        start = prior.p
        # heads that read the same physical source share its persistent error; other sources get their own axis
        families = {name: _family(self.fitted[name].spec) for name in self.sources}
        order = list(dict.fromkeys(families.values()))
        self.axes = {name: order.index(f) for name, f in families.items()}
        for f in reversed(order):  # the first family is the outermost axis
            w = {tuple(self.fitted[n].calibration.weights) for n in self.sources if families[n] == f}
            if len(w) != 1:
                raise ValueError(f"heads of {f} use different error scenarios")
            start = start * np.array(w.pop()).reshape(-1, *[1] * start.ndim)
        self.replay = flt.Replay(start, self._transition, self._likelihood, keep=8)  # photos arrive one pass late
        self.trace, self.tables, self.support = [], {}, {"life": self.readings[2]} if self.life else {}

    def _transition(self, a, b):
        i, j = self.index.get(a, -1), self.index[b]
        if j != i + 1:
            raise ValueError("pass ends are visited in order")
        return self.engine.steps(self.tool)[j]

    def _supported(self, factor):
        """Does the reading lie within the range of the training rows?"""
        if factor.source not in self.support:
            head = self.fitted[factor.source]
            self.support[factor.source] = head.supported(head_rows(head.spec, self.tool, self.store)[0])
        return self.support[factor.source][self.index[factor.origin]]

    def _likelihood(self, factor):
        if factor.factor_id not in self.tables:
            k = self.index[factor.origin]
            table = evidence(self.fitted[factor.source], self.tool, self.engine.grid.wear, self.store, False)[k]
            axis, n = self.axes[factor.source], len(set(self.axes.values()))
            self.tables[factor.factor_id] = table.reshape(*[1] * axis, -1, *[1] * (n - axis - 1), *table.shape[1:])
        return self.tables[factor.factor_id]

    def run(self):
        """The forecast dict of every pass end. `trace` keeps the evidence each one used and why the rest was not."""
        queue, rows, k, order = [], [], -1, None
        for i, e in enumerate(self.events):
            if e["kind"] == "pass_end":
                k, order = k + 1, e["release_order"]
                for due, held in [q for q in queue if q[0] <= k]:
                    self.ledger.release(held)
                queue = [q for q in queue if q[0] > k]
                # evidence released together with this pass end counts for its forecast
                for held in self.events[i + 1:]:
                    if held["release_order"] != e["release_order"]:
                        break
                    if not self.delay.get(held["event_id"]):
                        self.ledger.release(held)
                rows.append(self._forecast(k))
            elif self.delay.get(e["event_id"]):
                first = k if e["release_order"] == order else k + 1  # first forecast it could reach without delay
                queue.append((first + self.delay[e["event_id"]], e))
            else:
                self.ledger.release(e)
        return _collect(self.names, rows)

    def _forecast(self, k):
        t = self.ledger.resolve()
        if self.guard:
            far = [f for f in t.factors if not self._supported(f)]
            t.excluded.update((e, "outside the range of the training data") for f in far for e in f.events)
            t.factors = tuple(f for f in t.factors if f not in far)
        p = self.replay.update_to(self.exposure[:k + 1], [f for f in t.factors if f.source != "life"])
        self.trace.append(t)
        q = p.reshape(-1, *p.shape[-2:]).sum(axis=0)
        s = self.engine.table(q, self.exposure[k], BIN_EDGES)
        if self.life:
            m, x, _ = self.readings
            at = sorted(self.index[f.origin] for f in t.factors if f.source == "life")
            s = self.life.update(s, x[k], m[at], x[at])
        return dict(survival=s, **summary(BIN_EDGES, s), **flt.moments(q, self.engine.grid))


LIFE_ALPHAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


@lru_cache(maxsize=None)
def _end(spec, tool):
    """Total life in ks to the wear limit of the spec."""
    if tool in _HIDDEN:
        raise PermissionError(f"the endpoint of {tool} is hidden in this process")
    return next(r["endpoint_s"] for r in outcomes.read_store("endpoints") if r["tool_id"] == tool
                and r["rule"] == "power" and r["threshold_um"] == spec.limit) / 1000


def _life_inputs(spec, tool, store=None):
    """Exposure, its square, and the last evidence released by each query; exposure in ks; is there new evidence?"""
    blocks, valid, *_ = head_rows(spec, tool, store)
    now = [features.SOURCES[name][0] for name, _ in spec.sources]
    # force and logs are released with the pass end, photos only after it
    late = [b if n else np.concatenate([np.full((1, b.shape[1]), np.nan), b[:-1]]) for b, n in zip(blocks, now)]
    s = np.array(pass_ends(tool)[1]) / 1000
    return [np.column_stack([s, s ** 2]), *late], s, valid if now[0] else np.concatenate([[False], valid[:-1]])


@lru_cache(maxsize=2048)
def _life_ridge(spec, tools, target, store=None):
    """{penalty: (predicted remaining life of the target in ks, distance of each row from the training rows)} from a
    ridge on the queries of `tools`."""
    x, y, names = [], [], []
    for t in tools:
        b, s, _ = _life_inputs(spec, t)
        left = _end(spec, t) - s
        x.append([c[left > 0] for c in b])
        y.append(left[left > 0])
        names += [t] * int((left > 0).sum())
    x, y, w = [np.concatenate(b) for b in zip(*x)], np.concatenate(y), heads.weights(names)
    inputs = heads.Inputs(x, replace(spec, sources=(("clock", 0), *spec.sources)), w)
    z, level = inputs(x), w @ y
    if spec.model == "graph":
        out = heads.graph_network(z, y, w, inputs(_life_inputs(spec, target, store)[0]), spec.seed)
        return {k: (v, np.zeros(len(v))) for k, v in out.items()}
    value, vector = np.linalg.eigh(z.T @ (w[:, None] * z))
    right = vector.T @ (z.T @ (w * (y - level)))
    new, value = inputs(_life_inputs(spec, target, store)[0]) @ vector, np.maximum(value, 0)
    return {a: (new @ (right / (value + a)) + level, (new ** 2 / (value + a)).sum(axis=1)) for a in LIFE_ALPHAS}


def _left_out_life(spec, fit):
    """Penalty with the lowest error over left-out fit tools, and {tool: (prediction, truth, exposure, new?)} in ks."""
    rows = {t: (_life_ridge(spec, tuple(u for u in fit if u != t), t), _end(spec, t),
                *_life_inputs(spec, t)[1:]) for t in fit}

    def error(a):
        return np.mean([np.mean(abs(np.maximum(p[a][0], 0) - (end - s))[s < end]) for p, end, s, _ in rows.values()])
    alpha = min(heads.STEPS if spec.model == "graph" else LIFE_ALPHAS, key=error)
    return alpha, {t: (p[alpha][0], end, s, new) for t, (p, end, s, new) in rows.items()}


def direct(split, spec):
    """Comparator D-040: ridge on remaining life from exposure and the last evidence released by each query."""
    alpha, left_out = _left_out_life(spec, split.fit)
    sd = 1000 * float(np.sqrt(np.mean([np.mean((np.maximum(p, 0) - (end - s))[s < end] ** 2)
                                       for p, end, s, _ in left_out.values()])))
    m = 1000 * _life_ridge(spec, split.fit, split.predict)[alpha][0]
    s = norm.sf((BIN_EDGES[None] - m[:, None]) / sd)
    s[:, 0] = 1.0  # a crossing cannot lie before the query
    q = {k: np.maximum(m + sd * norm.ppf(k), 0.0) for k in (0.05, 0.5, 0.95)}
    return dict(events=pass_ends(split.predict)[0], mean=np.maximum(m, 0).tolist(), median=q[0.5].tolist(),
                lo=q[0.05].tolist(), hi=q[0.95].tolist(), survival=s)


@dataclass(frozen=True)
class FittedLife:
    """Evidence on a tool's total life (candidate G2, D-051), fitted on `fit` only."""
    spec: heads.Spec
    fit: tuple
    alpha: float
    calibration: calibration.LifeCalibration
    reach: float  # largest distance of a left-out fit-tool reading from the training rows (D-070)

    def readings(self, tool, store=None, guard=True):
        """Predicted remaining life and exposure in ks at each pass, and whether that pass has evidence of its own
        that lies within the range of the training rows."""
        _, s, new = _life_inputs(self.spec, tool, store)
        m, distance = _life_ridge(self.spec, self.fit, tool, store)[self.alpha]
        return m, s, new & (distance <= self.reach) if guard else new

    def update(self, curve, now, m, s):
        """Survival curve at exposure `now` (ks) given all readings m made at exposures s."""
        if not len(m):
            return np.asarray(curve, float)
        ends = now + (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2000
        return reweight(np.asarray(curve, float), self.calibration.loglik(m, s, ends), float(self.calibration.loglik(m, s, now)))


@lru_cache(maxsize=None)
def fit_life(spec, fit):
    """Penalty and calibration from left-out fit tools."""
    alpha, rows = _left_out_life(spec, fit)
    keep = {t: (new & (s < end)) for t, (_, end, s, new) in rows.items()}
    reach = max(float(_life_ridge(spec, tuple(u for u in fit if u != t), t)[alpha][1][keep[t]].max()) for t in fit if keep[t].any())
    return FittedLife(spec, fit, alpha, calibration.fit_life(
        [rows[t][0][keep[t]] for t in fit], [rows[t][2][keep[t]] for t in fit], [rows[t][1] for t in fit]), reach)


def add_life(f, fit, tool, spec, delivered=None, store=None, guard=True):
    """The forecast dict f with the life evidence of `spec` multiplied in at every query. delivered: per pass, the pass
    end from which its recording is available (inf: never); default: its own."""
    life = fit_life(spec, fit)
    if not life.calibration.usable:
        return f
    m, s, new = life.readings(tool, store, guard)
    delivered, rows = np.arange(len(s)) if delivered is None else np.asarray(delivered), []
    for k in range(len(s)):
        seen = new & (delivered <= k)
        curve = life.update(f["survival"][k], s[k], m[seen], s[seen])
        rows.append(dict(survival=curve, **summary(BIN_EDGES, curve),
                         **{n: f[n][k] for n in ("overflow", "wear", "wear_sd", "rate")}))
    return _collect(f["events"], rows)


def _family(spec):
    """Physical source whose persistent error a head shares: the cut surface and its chips, the tool, or force."""
    m = {m for name, _ in spec.sources for m in features.reads(name)}
    return "surface" if m & {"chip_photo", "work_photo", "text_chip", "text_work"} else \
        "tool" if m & {"tool_photo", "text_tool"} else "force"


def _version(head):
    return hashlib.sha256(repr((head.spec, head.alpha, head.rows, head.calibration)).encode()).hexdigest()[:12]


def _collect(events, rows):
    q = [r["quantiles"] for r in rows]
    return dict(events=events, mean=[r["mean"] for r in rows], median=[x[0.5] for x in q], lo=[x[0.05] for x in q],
                hi=[x[0.95] for x in q], survival=np.stack([r["survival"] for r in rows]),
                tail_mass=[r["tail_mass"] for r in rows], overflow=[r["overflow"] for r in rows],
                wear=[r["wear"] for r in rows], wear_sd=[r["wear_sd"] for r in rows], rate=[r["rate"] for r in rows])
