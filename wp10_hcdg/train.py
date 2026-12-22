"""Which tools may be used for what. Every fit receives a Split and sees only rows of its fit tools."""

import hashlib
import json
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from . import contracts, dynamics
from . import filter as flt
from .adapters import outcomes, source
from .dynamics import Process
from .eval import BIN_EDGES
from .survival import SurvivalTable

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

    def __call__(self, prior, tool, before=None, after=None):
        events, exposure = pass_ends(tool)
        rows = flt.forecast(prior.p, self.steps(tool), exposure, self.table, before, after, BIN_EDGES)
        q = [r["quantiles"] for r in rows]
        return dict(events=events, mean=[r["mean"] for r in rows], median=[x[0.5] for x in q], lo=[x[0.05] for x in q],
                    hi=[x[0.95] for x in q], survival=np.stack([r["survival"] for r in rows]),
                    tail_mass=[r["tail_mass"] for r in rows], overflow=[r["overflow"] for r in rows],
                    wear=[r["wear"] for r in rows], wear_sd=[r["wear_sd"] for r in rows],
                    rate=[r["rate"] for r in rows])


def select(scores, order, tolerance=TOLERANCE):
    """D-022: the first candidate in `order` (simplest first) within `tolerance` of the lowest score."""
    best = min(scores[c] for c in order)
    return next(c for c in order if scores[c] <= best + tolerance)
