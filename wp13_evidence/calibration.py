"""Corrections fitted on forecasts of training assets by teachers that never saw them.

`Calibration` changes how sure a head is, with one or two numbers per task and a pull towards no change. `tempered` answers the amendment's question
about a source: how far should its evidence move the forecast? q_a is proportional to q_without^(1-a) q_with^a; a = 1 is the forecast as it is.
"""

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from . import registry, scores
from .heads import _ordinal, law, losses, wear_law
from .targets import INTERVAL, NONE, OBSERVED
from .views import MASKS

PULL = 0.05  # weight of the squared distance from no change
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
SIZE = dict(student=1, survival=3, multilabel=1, categorical=1, status=1, onset=1, ordinal=0)


def _inverse_softplus(x):
    return x + torch.log(-torch.expm1(-x))


def apply(task, p, c, fit=None):
    """Corrected parameters. c: numbers of the task, all zero for no change. fit: needed where the form of the law is not that of a plain head"""
    if not len(c):
        return p
    p, c = p.double(), torch.as_tensor(c, dtype=torch.float64)
    if task.head == "student" and fit is not None and fit.form == "flow":  # stretched around the location of every flow
        from .v5 import flows
        q = p.unflatten(-1, (-1, flows.NUMBERS))
        s = (F.softplus(q[..., 2]) + flows.LEAST) * torch.exp(c[0])
        return torch.cat([q[..., :2], _inverse_softplus((s - flows.LEAST).clamp(min=1e-6))[..., None], q[..., 3:]], -1).flatten(-2)
    if task.head == "student" and p.shape[-1] != 2:  # one factor for the scales of all parts
        w, m, s = p.unflatten(-1, (-1, 3)).unbind(-1)
        s = scores.student_scale(s) * torch.exp(c[0])
        return torch.stack([w, m, _inverse_softplus((s - scores.MIN_SCALE).clamp(min=1e-6))], -1).flatten(-2)
    if task.head == "student":
        s = scores.student_scale(p[..., 1]) * torch.exp(c[0])
        return torch.stack([p[..., 0], _inverse_softplus((s - scores.MIN_SCALE).clamp(min=1e-6))], -1)
    if task.head == "survival":  # already crossed, then level and spread of the hazards
        # the numbers were fitted on hazards of whole bins; a law on n parts per bin has hazards about n times smaller, that is logits lower by log n
        n = 1 if fit is None or not fit.bins else (p.shape[-1] - 2) // fit.bins
        return torch.cat([p[..., :1] + c[2], c[0] + torch.exp(c[1]) * p[..., 1:2], c[0] + torch.exp(c[1]) * (p[..., 2:] + math.log(n)) - math.log(n)], -1)
    if task.head == "multilabel" and p.shape[-1] != len(task.classes):  # weights of the parts stay, their margins are tempered
        q = p.unflatten(-1, (-1, 1 + len(task.classes)))
        return torch.cat([q[..., :1], q[..., 1:] * torch.exp(-c[0])], -1).flatten(-2)
    return p + c[0] if task.head == "onset" else p * torch.exp(-c[0])


def whole_view(valid):
    """Largest valid mask of every query, -1 where the reveal cannot be taken apart. valid [N, 8]"""
    return np.where(valid.any(1), MASKS - 1 - np.argmax(valid[:, ::-1], 1), -1)


def cross_fitted(shards, supervision, task, replay=0):
    """[(asset, fit of the teacher, params of the whole view [n, D], Target)] of labelled queries"""
    out = []
    for s in shards:
        for row in s["rows"]:
            name = f"params/{task.name}"
            if row["replay"] != replay or name not in row:
                continue
            y, view = supervision.batch(row["query"], [task])[task.name], whole_view(row["mask_valid"])
            keep = np.flatnonzero((y.code.numpy() != NONE) & (view >= 0))
            if len(keep):
                y = y.at(keep)
                out.append(("/".join(row["query"][0].split("/")[:2]), s["fits"][task.name], torch.from_numpy(row[name][keep, view[keep]]), y))
    return out


def fit(shards, supervision, tasks=None):
    """{task: numbers}. Every training asset has the same weight. Returns the losses before and after, on the same cross-fitted forecasts."""
    out, log = {}, {}
    for t in supervision.tasks if tasks is None else tasks:
        data = cross_fitted(shards, supervision, t)
        out[t.name] = [0.0] * SIZE[t.head]
        if not data or not SIZE[t.head]:
            continue
        scale = supervision.fits[t.name].reference

        def loss(c):
            by = defaultdict(list)
            for a, f, p, y in data:
                l = losses(t, f, apply(t, p, c, f)[:, None], y)[:, 0]
                if bool(torch.isfinite(l).any()):
                    by[a].append(l[torch.isfinite(l)].mean())
            return torch.stack([torch.stack(v).mean() for v in by.values()]).mean() / scale
        c = torch.zeros(SIZE[t.head], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([c], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            v = loss(c) + PULL * (c ** 2).sum()
            v.backward()
            return v
        before = float(loss(c.detach()))
        opt.step(closure)
        out[t.name] = [float(v) for v in c.detach()]
        log[t.name] = dict(before=before, after=float(loss(c.detach())), assets=len({a for a, *_ in data}))
    return out, log


def accept(model, study, numbers, device="cpu"):
    """How much of the teachers' correction this student may use. Teachers are other networks: a correction that helps them can hurt the student.

    Every task takes the share of its numbers with the lowest loss on the student's validation assets, which trained neither. Ties, and tasks without a
    validation label, take no correction. Returns ({task: numbers}, log).
    """
    by, eligible = defaultdict(lambda: defaultdict(list)), study.eligible(study.validation)
    for a, n in eligible.items():
        batch = study.pack(study.reveals(a, n)).to(device)
        with torch.no_grad():
            params = model.eval()(batch).params
        for name, y in study.supervision.batch(batch.query_ids, [t for t in study.supervision.tasks if t.name in params and numbers.get(t.name)]).items():
            t, p = registry.task(name), params[name].double().cpu()
            for c in SHARES:
                l = losses(t, model.fits[name], apply(t, p, [c * v for v in numbers[name]], model.fits[name]), y)[:, 0]
                if bool(torch.isfinite(l).any()):
                    by[name][c].append(float(l[torch.isfinite(l)].mean()))
    out, log = {}, {}
    for name, c in numbers.items():
        curve = {s: float(np.mean(v)) for s, v in by[name].items()}
        share = min(curve, key=lambda s: (curve[s], s)) if curve else 0.0
        out[name] = [share * v for v in c]
        log[name] = dict(share=share, curve={str(s): v for s, v in curve.items()}, assets=len(by[name][0.0]) if curve else 0)
    return out, log


# tempering between two forecasts

def log_law(task, f, p):
    """Forecast as log probabilities over cells [..., C]: classes, survival bins or 512 equal cells of a Student-t range"""
    if task.head == "survival":
        return law(task, f, p).log_masses()
    if task.head == "ordinal":
        return _ordinal(p.double())
    if task.head == "categorical":
        return torch.log_softmax(p.double(), -1)
    if task.head == "status":
        return torch.stack([F.logsigmoid(-p[..., 0].double()), F.logsigmoid(p[..., 0].double())], -1)
    if task.head == "student":
        y = torch.linspace(-12, 12, 513, dtype=torch.float64)
        mid = (y[1:] + y[:-1]) / 2
        if p.shape[-1] != 2:
            return torch.log_softmax(-wear_law(f).nll(p[..., None, :], mid.expand(*p.shape[:-1], -1)), -1)
        return torch.log_softmax(-scores.student_nll(p[..., :1], scores.student_scale(p[..., 1:2]), mid), -1)
    raise ValueError(f"no single law for {task.head}")


def _cells(task, f, y):
    """Which cells contain the outcome of each query: [N, C]"""
    n = len(y.code)
    if task.head == "survival":
        edge = torch.arange(f.bins + 1, dtype=torch.float64) * task.width
        far = torch.tensor([math.inf], dtype=torch.float64)
        lower, upper = torch.cat([-far, edge]), torch.cat([edge, far])  # at zero, bins, tail
        lo = torch.where(y.code == OBSERVED, y.value, y.lower)[:, None]
        hi = torch.where(y.code == OBSERVED, y.value, torch.where(y.code == INTERVAL, y.upper, torch.full_like(y.upper, math.inf)))[:, None]
        # an exact time belongs to the one bin that closes at or after it; a bracket covers every bin it touches
        return torch.where((y.code == OBSERVED)[:, None], (lower < lo) & (lo <= upper), (upper > lo) & (lower < hi))
    if task.head == "student":
        z = ((y.value - f.mean) / f.sd).clamp(-11.999, 11.999)
        return F.one_hot(((z + 12) / 24 * 512).long(), 512).bool()
    return F.one_hot(y.value.long(), max(len(task.classes), 2)).bool().reshape(n, -1)


def tempered(task, f, without, whole, y, alphas=ALPHAS):
    """Cell score of q_a for every a: [N, len(alphas)]. All of them use the same cells, so they compare with one another and with nothing else."""
    a, b, hit = log_law(task, f, without), log_law(task, f, whole), _cells(task, f, y)
    floor = math.log(1e-12)
    a, b, out = a.clamp(min=floor), b.clamp(min=floor), []
    for v in alphas:
        q = torch.log_softmax((1 - v) * a + v * b, -1)
        out.append(-torch.logsumexp(q.masked_fill(~hit, -math.inf), -1))
    return torch.stack(out, -1)


def fit_alpha(shards, supervision, task, source):
    """{"alpha", "curve", "assets"} of one source for one task: best a on cross-fitted forecasts, each asset with the same weight. None without support."""
    if task.head in ("onset", "multilabel"):
        return None
    by = defaultdict(list)
    for s in shards:
        for row in s["rows"]:
            name = f"params/{task.name}"
            if row["replay"] or name not in row:
                continue
            y, view = supervision.batch(row["query"], [task])[task.name], whole_view(row["mask_valid"])
            keep = np.flatnonzero((y.code.numpy() != NONE) & (view >= 0) & (view >> source & 1 == 1))
            if len(keep):
                y = y.at(keep)
                p = torch.from_numpy(row[name][keep])
                n = torch.arange(len(keep))
                l = tempered(task, s["fits"][task.name], p[n, torch.from_numpy(view[keep] & ~(1 << source))], p[n, torch.from_numpy(view[keep])], y)
                by["/".join(row["query"][0].split("/")[:2])].append(l.mean(0))
    if not by:
        return None
    curve = torch.stack([torch.stack(v).mean(0) for v in by.values()]).mean(0)
    best = min(range(len(ALPHAS)), key=lambda i: (float(curve[i]), abs(ALPHAS[i] - 1)))
    return dict(alpha=ALPHAS[best], curve={str(a): float(v) for a, v in zip(ALPHAS, curve)}, assets=len(by))
