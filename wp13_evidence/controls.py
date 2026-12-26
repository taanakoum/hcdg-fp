"""Baselines without any recording: the training frequencies, and the elapsed exposure alone.

They answer in the parameters of the heads, so they are sealed and scored by the same code as every network.
"""

import math

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm

from . import common, registry
from .evaluate import FIELDS, summary
from .targets import CENSORED, OBSERVED, _hazard
from .views import MASKS

KINDS = ("constant", "elapsed")


def _raw_scale(s):
    s = max(s - 1e-3, 1e-6)
    return s + math.log(-math.expm1(-s))


def _student(y, fit):
    """Maximum likelihood location and scale for five degrees of freedom, in units of the fit"""
    from scipy.stats import t
    z = (np.asarray(y) - fit.mean) / fit.sd
    r = minimize(lambda v: -t.logpdf(z, 5, v[0], math.exp(v[1])).sum(), [np.median(z), math.log(max(z.std(), 1e-3))], method="Nelder-Mead")
    return float(r.x[0]), _raw_scale(math.exp(r.x[1]))


def _lognormal(rows, exposure):
    """Total life T = elapsed + remaining over the training assets, one row per asset (its first query), with brackets and censoring"""
    first = {}
    for q, v in rows.items():
        if v[0] not in first or exposure[q] < exposure[first[v[0]][0]]:
            first[v[0]] = (q, v)
    cells = [(exposure[q] + (v[2] if v[1] == OBSERVED else v[3]), exposure[q] + (v[2] if v[1] == OBSERVED else v[4]), v[1]) for q, v in first.values()]

    def loss(x):
        m, s, total = x[0], math.exp(x[1]), 0.0
        for lo, hi, code in cells:
            a = (math.log(max(lo, 1.0)) - m) / s
            total -= norm.logsf(a) if code == CENSORED else norm.logpdf(a) - x[1] if hi <= lo else math.log(max(norm.cdf((math.log(max(hi, 1.0)) - m) / s) - norm.cdf(a), 1e-12))
        return total + 0.5 * ((x[1] - math.log(0.4)) / 0.5) ** 2  # a weak prior on the spread: a handful of lives cannot fix it
    middle = np.log([max((lo + hi) / 2 if math.isfinite(hi) else lo, 1.0) for lo, hi, _ in cells])
    r = minimize(loss, [middle.mean(), math.log(max(middle.std(), 0.1))], method="Nelder-Mead")
    return float(r.x[0]), math.exp(r.x[1])


class Control:
    """fit on the training rows of a Supervision; `params(task, exposure)` -> [D]"""

    def __init__(self, kind, supervision, exposure):
        """exposure {query ID: seconds or the unit of the data set}"""
        if kind not in KINDS:
            raise ValueError(f"unknown control {kind!r}")
        self.kind, self.fits, self.laws = kind, supervision.fits, {}
        for t in supervision.tasks:
            rows, fit = supervision.rows[t.name], supervision.fits[t.name]
            values = list(rows.values())
            if t.head == "survival":
                z, _ = _hazard(values, t.width, fit.bins)
                self.laws[t.name] = ("hazard", z) if kind == "constant" else ("lognormal", _lognormal(rows, exposure))
            elif t.head == "student":
                x, y = np.array([math.log1p(exposure[q]) for q in rows]), np.array([v[2] for v in values])
                line = np.polyfit(x, y, 1) if kind == "elapsed" and x.std() > 0 else np.array([0.0, 0.0])
                self.laws[t.name] = ("line", line, _student(y - np.polyval(line, x), fit))
            else:
                self.laws[t.name] = ("frequency", fit.counts)

    def params(self, task, exposure):
        fit, l = self.fits[task.name], self.laws[task.name]
        if l[0] == "hazard":
            return torch.cat([torch.tensor([-20.0, float(l[1][-1])], dtype=torch.float64), l[1]])
        if l[0] == "lognormal":
            m, s = l[1]
            edges = exposure + np.arange(fit.bins + 1) * task.width
            log = norm.logsf((np.log(np.maximum(edges, 1.0)) - m) / s)
            h = np.clip(-np.expm1(np.diff(log)), 1e-6, 1 - 1e-6)
            z = torch.from_numpy(np.log(h) - np.log1p(-h))
            return torch.cat([torch.tensor([-20.0, float(z[-1])], dtype=torch.float64), z])
        if l[0] == "line":
            return torch.tensor([l[2][0] + float(np.polyval(l[1], math.log1p(exposure))) / fit.sd, l[2][1]], dtype=torch.float64)
        n = np.array(l[1], float)
        if task.head == "multilabel":
            p = (n + 0.5) / (fit.queries + 1)
            return torch.from_numpy(np.log(p) - np.log1p(-p))
        p = (n + 1) / (n + 1).sum()
        if task.head == "ordinal":
            from .scores import cutpoints_from
            return torch.cat([torch.zeros(1, dtype=torch.float64), cutpoints_from(fit.counts).double()])
        if task.head == "status":
            return torch.tensor([math.log(p[1] / p[0])], dtype=torch.float64)
        return torch.from_numpy(np.log(p))


def predictions(control, study, asset, scope, digest, config_digest, replay=None):
    """One Prediction per query, in the format of the networks. All eight views agree, because nothing was read."""
    from .history import _exposure
    t, c, out = study.timeline(asset, replay), common.contracts, []
    with common.labels.inference():
        for n, q in enumerate(t.queries):
            prefix, x, point, arrays = t.prefix(n), _exposure(q)[0], {}, dict(valid=np.zeros(MASKS), edge=np.zeros(12), face=np.zeros(6))
            support = []
            for k, fit in control.fits.items():
                task = registry.task(k)
                if not task.covers(asset.dataset) or task.head == "onset":
                    continue
                p = control.params(task, x)
                arrays |= {f"p/{k}": p[None].expand(1 + MASKS, -1).numpy(), f"fit/{k}": np.array([float(getattr(fit, f)) for f in FIELDS]),
                           f"horizons/{k}": np.array([[h, r] for h, r in sorted(fit.horizon_reference.items())]).reshape(-1, 2)}
                value = summary(task, fit, p[None])
                point |= {f"{k}/{name}": v for name, v in value.items()}
                support += [c.TaskSupport(f"{k}/{name}", False, "beyond_the_supported_range") for name, v in value.items() if v is None]
            out.append(c.Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, digest, config_digest, scope.digest, 0, prefix.intervention, point, tuple(support),
                                    c.EvidenceLineage(), q.clock_quality, arrays))
    return out
