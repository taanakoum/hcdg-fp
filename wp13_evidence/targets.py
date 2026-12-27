"""Labels of one fit scope as tensors, and what is fitted on them: scales, bins and reference losses.

A query without a label for a task has code NONE there. It is never counted as a negative and never as a perfect score.
"""

import dataclasses
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from . import common, registry, scores

NONE, OBSERVED, INTERVAL, CENSORED = 0, 1, 2, 3
CODE = dict(observed=OBSERVED, interval=INTERVAL, right_censored=CENSORED)
FLOOR = 1e-4  # smallest reference magnitude


@dataclass
class Target:
    """One task over the queries of a batch, all [Q]. span: seconds until the next look, for onset. entry: seconds after the query until which the asset is known
    to be free of the event because it would not be in the records otherwise (delayed entry); None or 0: no such condition."""
    code: torch.Tensor
    value: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    span: torch.Tensor
    entry: torch.Tensor | None = None

    def to(self, device):
        return Target(*(None if getattr(self, f.name) is None else getattr(self, f.name).to(device) for f in dataclasses.fields(self)))

    def at(self, rows):
        """The targets of some queries"""
        return Target(*(None if getattr(self, f.name) is None else getattr(self, f.name)[rows] for f in dataclasses.fields(self)))

    @property
    def known(self):
        return self.code != NONE


@dataclass(frozen=True)
class TaskFit:
    """Numbers of one task from the training assets."""
    mean: float = 0.0
    sd: float = 1.0
    counts: tuple = ()  # per class or grade
    bins: int = 0
    landmarks_free: bool = True  # every query is verified to lie before the event: a property of the endpoint, not of the sample
    tail_events: int = 0
    reference: float = 1.0  # mean absolute loss of the reference law, cross-fitted over assets
    horizon_reference: dict = dataclasses.field(default_factory=dict)  # horizon -> the same for the risk by that horizon
    queries: int = 0
    assets: int = 0
    form: str = ""  # how the numbers of a wear law are read: "" Student laws, "flow" spline flows (set by the network that writes them)


def rows_of(cohort, scope, task):
    """{query ID: (asset, code, value, lower, upper)} through the scoped label reader. Assets outside the scope are never returned."""
    labels = cohort.labels()
    out = {}
    for o in labels.outcomes(scope, task.kind, task.definition):
        if o.status == "unsupported":
            continue
        nan = float("nan")
        value = nan if o.value is None else float(o.value)
        lower = value if o.lower is None else float(o.lower)
        upper = math.inf if o.status == "right_censored" else value if o.upper is None else float(o.upper)
        out[o.query_id] = (o.asset, CODE[o.status], value, lower, upper)
    return out


class Supervision:
    """All labels that one fit may use, and the statistics fitted on them."""

    def __init__(self, scope, cohorts, wanted=None, fit_on=None):
        """fit_on: the assets behind the fitted statistics, default: all of the scope. The others only judge."""
        fit_on = set(scope.fit if fit_on is None else fit_on)
        self.scope, self.rows, self.fits, self.spans, self.brackets, self.entries = scope, {}, {}, {}, {}, {}  # entries {(task, query): seconds}: delayed entry
        for c in cohorts:
            for t in registry.tasks_of(c.dataset, wanted):
                found = rows_of(c, scope, t)
                if found:
                    self.rows.setdefault(t.name, {}).update(found)
            for a in scope.fit:
                if a in c.by_asset:
                    q = common.queries(c.by_asset[a])
                    ends = [v.exposure * registry.SECONDS.get(v.unit, 1.0) for v in q]
                    self.spans |= {v.query_id: b - a_ for v, a_, b in zip(q, ends, ends[1:])}
                    self._widen(c.dataset, [v.query_id for v in q], ends, wanted)
        for t in registry.TASKS:
            own = {q: v for q, v in self.rows.get(t.name, {}).items() if v[0] in fit_on}
            if own:
                self.fits[t.name] = fit_task(t, own)
        self.tasks = tuple(t for t in registry.TASKS if t.name in self.fits)

    def _widen(self, dataset, ids, ends, wanted):
        """An onset bracket can hold looks that nobody could judge. They are no monitoring times: the look before the bracket is followed by the first
        one after it, which is where the label is known again."""
        for t in registry.tasks_of(dataset, wanted):
            for i, q in enumerate(ids if t.head == "onset" else ()):
                r = self.rows.get(t.name, {}).get(q)
                if r and r[1] == INTERVAL and i + 1 < len(ends) and r[3] < ends[i + 1] - ends[i] < r[4] - 1e-6:
                    self.brackets[t.name, q] = next((e - ends[i] for e in ends[i + 1:] if e - ends[i] >= r[4] - 1e-6), r[4])

    def batch(self, query_ids, tasks=None):
        """{task: Target} for the queries of a batch"""
        out = {}
        for t in self.tasks if tasks is None else tasks:
            r = [self.rows[t.name].get(q) for q in query_ids]
            col = lambda i, empty: torch.tensor([empty if v is None else v[i] for v in r], dtype=torch.float64)
            out[t.name] = Target(torch.tensor([NONE if v is None else v[1] for v in r]), col(2, math.nan), col(3, math.nan), col(4, math.nan),
                                 torch.tensor([self.brackets.get((t.name, q), self.spans.get(q, math.nan)) for q in query_ids], dtype=torch.float64),
                                 torch.tensor([self.entries.get((t.name, q), 0.0) for q in query_ids], dtype=torch.float64) if any((t.name, q) in self.entries for q in query_ids) else None)
        return out

    def supported(self, query_id):
        return [n for n, r in self.rows.items() if query_id in r]


# reference laws: what somebody would forecast who knows the training labels and nothing about the asset

def _smooth(y, classes):
    n = np.bincount(np.asarray(y, int), minlength=classes) + 1.0
    return n / n.sum()


def _hazard(rows, width, bins):
    """Remaining life without covariates: events over exposure per bin, one half event added. Intervals count at their middle."""
    events, risk = np.full(bins, 0.5), np.full(bins, 1.0)
    crossed, total = 0.5, 1.0
    for _, code, value, lower, upper in rows:
        t = value if code == OBSERVED else lower if code == CENSORED else (max(lower, 0) + upper) / 2
        total += 1
        if code != CENSORED and upper <= 0:
            crossed += 1
            continue
        j = min(int(max(t, 0) // width), bins - 1)
        risk[:j] += 1
        risk[j] += 1 if code != CENSORED else 0.5
        events[j] += code != CENSORED
    h = np.clip(events / risk, 1e-4, 1 - 1e-4)
    return torch.tensor(np.log(h / (1 - h))), torch.tensor(math.log(crossed / (total - crossed)), dtype=torch.float64)


def bins_of(task, rows):
    follow = [v[3] if v[1] == CENSORED else v[4] for v in rows.values()]
    return max(10, math.ceil(max(max(follow), 1.0) / task.width))


def reference_losses(task, fit_rows, rows, bins, horizons=()):
    """Loss of the reference law fitted on `fit_rows`, per row of `rows`: (list, {horizon: list})"""
    f64 = lambda v: torch.tensor(v, dtype=torch.float64)
    if task.head == "survival":
        z, p0 = _hazard(fit_rows, task.width, bins)
        law = scores.SurvivalLaw(z, task.width, p0)
        out, at = [], {h: [] for h in horizons}
        for _, code, value, lower, upper in rows:
            status = {v: k for k, v in CODE.items()}[code]
            out.append(float(law.nll(status, f64(value if code == OBSERVED else lower), None if code != INTERVAL else f64(upper))))
            for h in horizons:
                y = scores.horizon_status(status, lower, upper, h)
                if y is not None:
                    p = float(law.risk(h))
                    at[h].append(-math.log(max(p if y else 1 - p, 1e-300)))
        return out, at
    if task.head == "student":
        y = np.array([v[2] for v in fit_rows])
        sd = max(float(y.std()), 1e-6)
        return [float(scores.student_nll(f64(y.mean()) / sd, f64(1.0), f64(v[2]) / sd, sd)) for v in rows], {}
    if task.head in ("ordinal", "categorical", "status"):
        p = _smooth([v[2] for v in fit_rows], max(len(task.classes), 2))
        return [-math.log(p[int(v[2])]) for v in rows], {}
    if task.head == "multilabel":
        n = len(task.classes)
        bits, seen = (lambda v: np.array([(int(v[2]) >> j) & 1 for j in range(n)]) * seen(v)), (lambda v: 1 - np.array([(int(v[2]) >> (n + j)) & 1 for j in range(n)]))
        p = (np.sum([bits(v) for v in fit_rows], 0) + 0.5) / (np.sum([seen(v) for v in fit_rows], 0) + 1)  # a finding that nobody judged is neither present nor absent
        return [float(np.mean([-math.log(q if b else 1 - q) for q, b, s in zip(p, bits(v), seen(v)) if s])) for v in rows], {}
    if task.head == "onset":  # constant intensity
        events = sum(v[1] == INTERVAL for v in fit_rows) + 0.5
        rate = events / max(sum(v[3] if v[1] == CENSORED else (v[3] + v[4]) / 2 for v in fit_rows), 1.0)
        return [rate * v[3] if v[1] == CENSORED else -math.log(max(math.exp(-rate * v[3]) - math.exp(-rate * v[4]), 1e-300)) for v in rows], {}
    raise ValueError(task.head)


def fit_task(task, rows):
    values, by = list(rows.values()), defaultdict(list)
    for v in values:
        by[v[0]].append(v)
    more = dict(queries=len(values), assets=len(by))
    bins = bins_of(task, rows) if task.head == "survival" else 0
    if task.head == "student":
        y = np.array([v[2] for v in values])
        if y.std() <= 0:
            raise ValueError(f"{task.name}: a constant training target needs a documented resolution")
        more |= dict(mean=float(y.mean()), sd=float(y.std()))
    elif task.head in ("ordinal", "categorical", "status"):
        more |= dict(counts=tuple(int(n) for n in np.bincount([int(v[2]) for v in values], minlength=max(len(task.classes), 2))))
    elif task.head == "multilabel":
        n = len(task.classes)
        more |= dict(counts=tuple(int(sum((int(v[2]) >> j) & 1 and not (int(v[2]) >> (n + j)) & 1 for v in values)) for j in range(n)))
    elif task.head == "survival":
        if task.verified_free and any(v[4] <= 0 for v in values):
            raise ValueError(f"{task.name}: a query at or after the event, although the endpoint promises none")
        more |= dict(bins=bins, landmarks_free=task.verified_free, tail_events=sum(v[1] != CENSORED and v[4] > bins * task.width for v in values))
    per_asset, per_horizon = [], defaultdict(list)
    for a, own in by.items():
        rest = [v for b, r in by.items() if b != a for v in r] or own  # a single asset has nobody else to refer to
        loss, at = reference_losses(task, rest, own, bins, task.horizons)
        per_asset.append(np.mean(np.abs(loss)))
        for h, l in at.items():
            if l:
                per_horizon[h].append(np.mean(l))
    reference = max(FLOOR, float(np.mean(per_asset)))
    return TaskFit(bins=more.pop("bins", 0), reference=reference, horizon_reference={h: max(FLOOR, float(np.mean(l))) for h, l in per_horizon.items()}, **more)
