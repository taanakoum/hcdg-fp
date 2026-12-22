"""Which tools may be used for what. Every fit receives a Split and sees only rows of its fit tools."""

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import calibration, contracts, dynamics, features, heads
from . import filter as flt
from .adapters import outcomes, source
from .dynamics import Process
from .eval import BIN_EDGES
from .lineage import Ledger, Outage, Policy, Source
from .survival import SurvivalTable, summary

# Candidates, fixed before any score was computed (D-022, D-023); the simplest comes first.
CLOCKS = (1.0, 1.25, 1.5, 2.0)
GRADE_SCOPES = ("all passes", "before the limit")
KAPPAS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)  # below 0.02 the grid is not verified
NOISES = (4.0, 6.0, 8.0, 11.0, 15.0)  # um
LIMIT = 110.0
LONGEST_S = 7000.0 + BIN_EDGES[-1]  # longest exposure at a query plus the last horizon
CACHE = source.ROOT / "artifacts/cache/grades"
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


def series(tool):
    """Pass ends of one tool in order: event_ids, exposure_s, raw grade (None if absent) and endpoint_s."""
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

    def __init__(self, process, spacing=0.5):
        self.process, self.grid = process, dynamics.grid(process.c, spacing)
        self.table = SurvivalTable(self.grid, process, LIMIT, LONGEST_S)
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


@lru_cache(maxsize=None)
def head_rows(spec, tool):
    """(blocks, valid, grade, before the limit?, units) of one tool in pass order. A row needs its first source."""
    passes = [e.rsplit("/", 1)[0] for e in pass_ends(tool)[0]]
    parts = [_clock_control(tool) if name == "clock" else features.rows(name, passes) for name, _ in spec.sources]
    s = series(tool)
    y = np.array([np.nan if v is None else v for v in s["grade"]])
    units = [p.rsplit("B", 1)[1] for p in passes]
    return [x for x, _ in parts], parts[0][1], y, np.array(s["exposure_s"]) <= s["endpoint_s"], units


@dataclass
class FittedHead:
    spec: heads.Spec
    ridge: heads.Ridge
    alpha: float
    rows: str
    calibration: calibration.Calibration
    error: float  # out-of-fold wear error of the chosen setting, um

    def proxies(self, blocks):
        return self.ridge.predict(blocks, self.alpha)


def _ridge(spec, tools, scope):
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
    return heads.Ridge([np.concatenate(b) for b in zip(*x)], spec, np.concatenate(y), names, pairs)


@lru_cache(maxsize=None)
def fit_head(spec, fit):
    """Head and calibration from the fit tools only.

    Penalty and training rows are those with the lowest error when each fit tool in turn is left out. The calibration
    uses the same left-out proxies, so no residual comes from a head that saw its tool.
    """
    best = None
    for scope in ROW_SCOPES:
        held = {}
        for t in fit:
            ridge = _ridge(spec, tuple(u for u in fit if u != t), scope)
            blocks, valid, grade, early, unit = head_rows(spec, t)
            use = valid & np.isfinite(grade) & early
            held[t] = ({a: ridge.predict([b[use] for b in blocks], a) for a in heads.ALPHAS}, grade[use],
                       np.flatnonzero(use), [u for u, k in zip(unit, use) if k])
        for a in heads.ALPHAS:
            error = float(np.mean([np.mean(abs(z[a] - y)) for z, y, _, _ in held.values()]))
            if best is None or error < best[0]:
                best = error, a, scope, held
    error, a, scope, held = best
    cal = calibration.fit(np.concatenate([v[0][a] for v in held.values()]), np.concatenate([v[1] for v in held.values()]),
                          np.concatenate([[t] * len(v[1]) for t, v in held.items()]),
                          np.concatenate([v[2] for v in held.values()]), sum((v[3] for v in held.values()), []),
                          spec.structure, spec.nu, spec.discount)
    return FittedHead(spec, _ridge(spec, fit, scope), a, scope, cal, error)


def evidence(head, tool, wear):
    """{pass index: log likelihood table} of one head for one tool; empty if the head carries no information."""
    blocks, valid, _, _, units = head_rows(head.spec, tool)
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

    def __init__(self, engine, prior, fitted, tool, outage=Outage(), delay=None):
        """delay: {event id: number of pass ends by which its delivery is postponed}."""
        for h in fitted:
            if any(name in ("force", "clock") for name, _ in h.spec.sources) or h.spec.swap:
                raise ValueError(f"{h.spec.name} compares with a reference the ledger does not track")
        self.engine, self.tool, self.fitted = engine, tool, {h.spec.name: h for h in fitted}
        self.delay = delay or {}
        self.events, links = tool_events(tool)
        self.sources = {h.spec.name: Source(h.spec.name, tuple(dict.fromkeys(
            m for name, _ in h.spec.sources for m in features.reads(name))), _version(h)) for h in fitted if h.calibration.usable}
        self.ledger = Ledger(Policy(tuple(self.sources.values())), links, outage)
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
        self.replay = flt.Replay(start, self._transition, self._likelihood)
        self.trace, self.tables = [], {}

    def _transition(self, a, b):
        i, j = self.index.get(a, -1), self.index[b]
        if j != i + 1:
            raise ValueError("pass ends are visited in order")
        return self.engine.steps(self.tool)[j]

    def _likelihood(self, factor):
        if factor.factor_id not in self.tables:
            k = self.index[factor.origin]
            table = evidence(self.fitted[factor.source], self.tool, self.engine.grid.wear)[k]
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
        p = self.replay.update_to(self.exposure[:k + 1], t.factors)
        self.trace.append(t)
        q = p.reshape(-1, *p.shape[-2:]).sum(axis=0)
        s = self.engine.table(q, self.exposure[k], BIN_EDGES)
        return dict(survival=s, **summary(BIN_EDGES, s), **flt.moments(q, self.engine.grid))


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
