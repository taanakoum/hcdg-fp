"""Output heads and their losses. One head per endpoint; a survival curve is one joint law from which every risk is read.

Parameters of a task are one tensor [..., D], so that the forecasts of a teacher can be stored and scored without the network:
status, onset: logit | student: location, raw scale | ordinal: score, raw cutpoints | categorical, multilabel: logits | survival: already crossed, tail, bins
"""

import math

import torch
from torch import nn

from . import registry, scores
from .targets import CENSORED, INTERVAL, NONE, OBSERVED


def width(task, fit):
    if task.head in ("status", "onset"):
        return 1
    if task.head == "student":
        return 2
    if task.head == "ordinal":
        return len(task.classes)
    if task.head == "survival":
        return fit.bins + 2
    return len(task.classes)


def mlp(dim, out, dropout=0.1):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, out))


def _name(task):
    return task.name.replace(".", "_")


class Heads(nn.Module):
    """fits: {task name: targets.TaskFit}; they set the number of bins and the starting point of every head."""

    def __init__(self, fits, dim=256, dropout=0.1):
        super().__init__()
        self.fits, self.net, self.cut = dict(fits), nn.ModuleDict(), nn.ParameterDict()
        for name, fit in fits.items():
            t = registry.task(name)
            if t.head == "survival":
                self.net[_name(t) + "_bin"], self.net[_name(t) + "_crossed"], self.net[_name(t) + "_tail"] = mlp(dim, 1, dropout), mlp(dim, 1, dropout), mlp(dim, 1, dropout)
                nn.init.constant_(self.net[_name(t) + "_bin"][-1].bias, -math.log(max(fit.bins / 2, 2.0)))  # a usual life of half the grid
                nn.init.constant_(self.net[_name(t) + "_crossed"][-1].bias, -3.0)
            else:
                self.net[_name(t)] = mlp(dim, 1 if t.head == "ordinal" else width(t, fit), dropout)
            if t.head == "ordinal":
                self.cut[_name(t)] = nn.Parameter(scores.cutpoints_from(fit.counts).float())

    def forward(self, plan, x):
        """x [Q, S, A, dim] -> {task: [Q, S, D]}"""
        out = {}
        for i, a in enumerate(plan.asks):
            t = registry.task(a.task)
            if a.type in ("risk", "bin", "crossed") or t.name not in self.fits:
                continue
            if t.head != "survival":
                y = self.net[_name(t)](x[:, :, i])
                out[t.name] = y if t.head != "ordinal" else torch.cat([y, self.cut[_name(t)].expand(*y.shape[:-1], -1)], -1)
                continue
            lo, hi = plan.span(t.name)
            bins = self.net[_name(t) + "_bin"](x[:, :, lo:hi])[..., 0]
            out[t.name] = torch.cat([self.net[_name(t) + "_crossed"](x[:, :, plan.at("crossed", t.name)]), self.net[_name(t) + "_tail"](x[:, :, i]), bins], -1)
        return out


def law(task, fit, p):
    """SurvivalLaw of parameters [..., K + 2]. The tail follows the last bin unless training events reached beyond the grid."""
    return scores.SurvivalLaw(p[..., 2:], task.width, None if fit.landmarks_free else p[..., 0], p[..., 1] if fit.tail_events else None)


def losses(task, fit, p, target, horizon=None):
    """Proper loss [Q, S] in physical units, NaN where the query has no label (or its status at `horizon` is unknown). p [Q, S, D]

    horizon: seconds, for the binary log score of the risk read from the survival law.
    """
    out = torch.full(p.shape[:2], math.nan, dtype=torch.float64, device=p.device)
    known = target.known
    if task.head == "survival":
        for code, status in ((OBSERVED, "observed"), (INTERVAL, "interval"), (CENSORED, "right_censored")):
            i = (target.code == code).nonzero()[:, 0]
            if not len(i):
                continue
            l = law(task, fit, p[i])
            lower, upper = target.lower[i][:, None].expand(-1, p.shape[1]), target.upper[i][:, None].expand(-1, p.shape[1])
            if horizon is None:
                y = l.nll(status, lower, upper)
            else:
                s = l.log_survival(float(horizon))[..., 0]
                happened, not_yet = upper <= horizon, lower >= horizon
                y = torch.where(happened, -torch.log(-torch.expm1(s)), torch.where(not_yet, -s, math.nan))
            out = out.index_copy(0, i, y)
        return out
    if task.head == "onset":
        # the next look decides: abnormal by then, still normal, or unknown when the label brackets a longer time. Rows are picked before anything is
        # computed, because an unknown time to the next look would turn the gradient of every row into NaN
        yes = (target.code == INTERVAL) & (target.upper <= target.span + 1e-6)
        no = known & ~yes & (target.lower >= target.span - 1e-6)
        for rows, happened in ((yes, True), (no, False)):
            i = rows.nonzero()[:, 0]
            if len(i):
                rate = torch.nn.functional.softplus(p[i][..., 0].double()) * target.span[i][:, None] / 60
                out = out.index_copy(0, i, -torch.log(-torch.expm1(-rate)) if happened else rate)
        return out
    i = known.nonzero()[:, 0]
    if not len(i):
        return out
    q, y = p[i].double(), target.value[i][:, None].expand(-1, p.shape[1])
    if task.head == "status":
        v = scores.binary_nll(q[..., 0], y)
    elif task.head == "student":
        v = scores.student_nll(q[..., 0], scores.student_scale(q[..., 1]), (y - fit.mean) / fit.sd, fit.sd)
    elif task.head == "ordinal":
        v = -_ordinal(q).gather(-1, y.long()[..., None])[..., 0]
    elif task.head == "categorical":
        v = scores.categorical_nll(q, y.long())
    else:
        bits = torch.stack([(y.long() >> j) & 1 for j in range(q.shape[-1])], -1)
        v = scores.multilabel_nll(q, bits, torch.ones_like(bits))
    return out.index_copy(0, i, v)


def _ordinal(q):
    """Log probabilities [..., J] of parameters [..., J]: score, raw cutpoints"""
    raw = q[..., 1:]
    b = torch.cumsum(torch.cat([raw[..., :1], torch.nn.functional.softplus(raw[..., 1:]) + 1e-3], -1), -1)
    return scores.ordinal_log_probs(q[..., 0], b)


def divergence(task, fit, plus, minus, horizon=None, span=None):
    """KL(plus || minus) of two forecasts [...] from their parameters [..., D]: the gain that the forecast itself expects."""
    if task.head == "survival":
        a, b = law(task, fit, plus), law(task, fit, minus)
        if horizon is not None:
            s = lambda l: l.log_survival(float(horizon))[..., 0]
            two = lambda v: torch.stack([v, torch.log(-torch.expm1(v))], -1)
            return scores.discrete_kl(two(s(a)), two(s(b)))
        return scores.discrete_kl(a.log_masses(), b.log_masses())
    if task.head == "student":
        return scores.student_kl(plus[..., 0], scores.student_scale(plus[..., 1]), minus[..., 0], scores.student_scale(minus[..., 1]))
    if task.head == "ordinal":
        return scores.discrete_kl(_ordinal(plus.double()), _ordinal(minus.double()))
    if task.head == "categorical":
        return scores.discrete_kl(torch.log_softmax(plus.double(), -1), torch.log_softmax(minus.double(), -1))
    if task.head == "onset":
        s = lambda z: -torch.nn.functional.softplus(z[..., 0].double()) * span / 60
        two = lambda v: torch.stack([v, torch.log(-torch.expm1(v))], -1)
        return scores.discrete_kl(two(s(plus)), two(s(minus)))
    return scores.binary_kl(plus, minus).mean(-1)


def episode_loss(p, target, exposure, assets):
    """Onset likelihood once per episode, over the looks of the batch. p [Q, D] of the onset task; exposure [Q] seconds.

    A constant intensity between two looks makes any subset of looks a valid monitoring grid; a bracket that ends between them is widened to
    the next look. Returns {asset: loss}.
    """
    out = {}
    for a in dict.fromkeys(assets):
        i = [j for j, b in enumerate(assets) if b == a and int(target.code[j]) != NONE]
        i.sort(key=lambda j: float(exposure[j]))
        if len(i) < 2:
            continue
        t, first = exposure[i].double(), i[0]
        A = scores.onset_log_survival(p[i[:-1], 0], t.diff())
        lower, upper = t[0] + target.lower[first], t[0] + target.upper[first]
        if int(target.code[first]) == CENSORED:
            out[a] = scores.onset_nll(A, "right", int((t <= lower + 1e-6).sum()) - 1)
        else:
            lo, hi = int((t <= lower + 1e-6).sum()) - 1, int((t < upper - 1e-6).sum())
            # looks after the onset are not in the batch: what is known is that it had not begun at the last one
            out[a] = scores.onset_nll(A, "interval", lo, hi) if hi < len(t) else scores.onset_nll(A, "right", lo)
    return out
