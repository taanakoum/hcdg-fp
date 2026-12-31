"""Forecast laws of all endpoints as mixtures of whole experts, p(y) = sum of pi_j p_j(y), and their export.

Every law can be written in the form that the scorers of this track read (`params`), so V3, V4 and V5 are judged by the same functions. A mixture of
Student laws gets its own form (3 K numbers); chances, grades and survival at the edges of the bins are exact.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import registry, scores
from ..heads import _ordinal, width
from ..targets import INTERVAL, OBSERVED
from . import flows, lifetime

DECODERS = ("hazard", "flow", "grid")


def mlp(dim, out, dropout):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, out))


def key(task):
    return task.name.replace(".", "_")


class Head(nn.Module):
    """One endpoint of one expert"""

    def __init__(self, task, fit, dim, dropout=0.1, decoder="hazard", scales=lifetime.SCALES, parts=lifetime.PARTS, wear="student"):
        super().__init__()
        self.task, self.fit, self.decoder, self.parts = task, fit, decoder, parts
        if task.head == "survival":
            self.body = nn.LayerNorm(dim)
            usual = max(fit.bins * task.width / 2, 60.0)
            if decoder == "flow":
                self.widen, self.flow = nn.Sequential(nn.Linear(dim, 128), nn.GELU()), flows.Conditioner(128)
                with torch.no_grad():
                    self.flow.last.bias[0] = math.log(usual / lifetime.KS)
            else:
                self.hazard = lifetime.HazardNet(dim, usual, scales)
            self.crossed = None if fit.landmarks_free else nn.Linear(dim, 1)
            if self.crossed is not None:
                nn.init.constant_(self.crossed.bias, -3.0)
        elif task.head == "onset":
            self.body, self.hazard = nn.LayerNorm(dim), lifetime.HazardNet(dim, 1800.0, scales)
        elif task.head == "student" and wear == "flow":  # the competitor of the Student mixture: same first layers, a spline flow per expert
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Dropout(dropout), flows.Conditioner(128))
        else:
            self.net = mlp(dim, 1 if task.head == "ordinal" else width(task, fit), dropout)
            if task.head == "ordinal":
                self.cut = nn.Parameter(scores.cutpoints_from(fit.counts).float())

    def forward(self, x):
        """x [..., d] -> raw parameters, or for a lifetime the vector and the logit of the mass at zero"""
        if self.task.head in ("survival", "onset"):
            h = self.body(x)
            return h, None if self.task.head == "onset" or self.crossed is None else self.crossed(h)[..., 0]
        y = self.net(x)
        if isinstance(y, flows.Flow):
            return torch.cat([y.loc[..., None], torch.log(torch.expm1(y.scale - flows.LEAST))[..., None], *y.raws], -1)
        return y if self.task.head != "ordinal" else torch.cat([y, self.cut.expand(*y.shape[:-1], -1)], -1)


class Experts:
    """The laws of K experts side by side. A hazard net per expert is called with the vectors of its own expert only."""

    def __init__(self, nets):
        self.nets = nets

    def __call__(self, h, seconds):
        """h [..., K, d]; seconds [T] or [..., K, T]"""
        k = h.shape[-2]
        of = lambda j: seconds if seconds.dim() == 1 else seconds[..., j, :]
        return torch.stack([self.nets[j % len(self.nets)](h[..., j, :], of(j)) for j in range(k)], -2)


class Forecast:
    """The mixed law of one task over [Q, S]. log_weight [Q, S, K]; experts `raw` [Q, S, K, D] or a lifetime law."""

    def __init__(self, task, fit, log_weight, raw=None, life=None):
        self.task, self.fit, self.log_weight, self.raw, self.life = task, fit, log_weight.double(), None if raw is None else raw.double(), life

    def log_prob(self, value):
        """log p(y) [Q, S] of a finite or continuous label [Q]"""
        t, raw = self.task, self.raw
        y = value[:, None, None].expand(self.log_weight.shape)
        if t.head == "status":
            l = -scores.binary_nll(raw[..., 0], y)
        elif t.head == "student":
            z = (y - self.fit.mean) / self.fit.sd
            if self.fit.form == "flow":
                l = flows.Flow(list(raw[..., 2:].split(flows.RAW, -1)), raw[..., 0], raw[..., 1]).log_prob(z) - math.log(self.fit.sd)
            else:
                l = -scores.student_nll(raw[..., 0], scores.student_scale(raw[..., 1]), z, self.fit.sd)
        elif t.head == "ordinal":
            l = _ordinal(raw).gather(-1, y.long()[..., None])[..., 0]
        elif t.head == "categorical":
            l = torch.log_softmax(raw, -1).gather(-1, y.long()[..., None])[..., 0]
        else:  # conditionally independent findings inside an expert; the mixture lets them depend on each other
            bits, annotated = scores.findings(y, raw.shape[-1])
            l = -(scores.binary_nll(raw, bits * annotated) * annotated).sum(-1)
        return torch.logsumexp(self.log_weight + l, -1)

    def interval_hazard(self, span):
        """Onset: hazard of the next interval, combined over the experts before survival factors are multiplied in time [Q, S]"""
        a = self.life.cumulative(torch.as_tensor(span, dtype=torch.float64, device=self.log_weight.device)[:, None, None].expand(self.log_weight.shape))
        return (torch.exp(self.log_weight) * a).sum(-1)

    def intensity(self, at):
        """Onset: rate per second at `at` seconds [Q] after the query, the same combination of the experts as in the interval hazard [Q, S]"""
        t = torch.as_tensor(at, dtype=torch.float64, device=self.log_weight.device)[:, None, None].expand(self.log_weight.shape)
        return (torch.exp(self.log_weight) * self.life.net(self.life.h, t[..., None])[..., 0]).sum(-1) / lifetime.KS

    def loss(self, target, cell=None):
        """[Q, S] nats, NaN without a label. The findings of a multilabel endpoint count as one joint outcome, divided by their number as in the marginal score."""
        out = torch.full(self.log_weight.shape[:2], math.nan, dtype=torch.float64, device=self.log_weight.device)
        if self.task.head == "survival":
            return lifetime.losses(lifetime.Mixture(self.life, self.log_weight), target, cell)
        if self.task.head == "onset":
            exact = (target.code == OBSERVED) & (target.value > 0) & ~(target.value > target.span + 1e-6)  # its time is known: integrated intensity minus log intensity
            yes = (target.code == INTERVAL) & (target.upper <= target.span + 1e-6)
            rows = yes | exact | target.known & ~yes & (target.lower >= target.span - 1e-6)
            i = rows.nonzero()[:, 0]
            if not len(i):
                return out
            own, at = Forecast(self.task, self.fit, self.log_weight[i], life=lifetime.pick(self.life, i)), torch.where(exact, target.value, target.span)[i]
            a = own.interval_hazard(at)
            l = torch.where(yes[i][:, None], -torch.log(-torch.expm1(-a)), a)
            return out.index_copy(0, i, torch.where(exact[i][:, None], a - torch.log(own.intensity(at)), l) if bool(exact.any()) else l)
        i = target.known.nonzero()[:, 0]
        if not len(i):
            return out
        l = -Forecast(self.task, self.fit, self.log_weight[i], self.raw[i]).log_prob(target.value[i])
        if self.task.head == "multilabel":
            n = scores.findings(target.value[i], self.raw.shape[-1])[1].sum(-1)
            if bool((n == 0).any()):
                raise ValueError("a query without any annotated finding has no score")
            l = l / n[:, None]
        return out.index_copy(0, i, l)

    def params(self):
        """[Q, S, D] in the form of `wp13_evidence.heads`"""
        t, w = self.task, self.log_weight[..., None]
        logit = lambda yes, no: torch.logsumexp(w + yes, -2) - torch.logsumexp(w + no, -2)
        if t.head == "survival":
            return lifetime.Mixture(self.life, self.log_weight).params(self.fit.bins, t.width)
        if t.head == "onset":  # rate per minute over the first minute: what a forecast can say before the length of the next interval is known
            a = self.interval_hazard(torch.full((len(self.log_weight),), 60.0)).clamp(min=1e-12)
            return (a + torch.log(-torch.expm1(-a)))[..., None]
        if t.head == "status":
            return logit(F.logsigmoid(self.raw), F.logsigmoid(-self.raw))
        if t.head == "multilabel":  # the joint law: the margins alone would forget which findings come together
            return self.raw[..., 0, :] if self.raw.shape[-2] == 1 else torch.cat([w, self.raw], -1).flatten(-2)
        if t.head == "categorical":
            return torch.logsumexp(w + torch.log_softmax(self.raw, -1), -2)
        if t.head == "ordinal":
            p = torch.logsumexp(w + _ordinal(self.raw), -2)
            at_least = torch.stack([torch.logsumexp(p[..., j:], -1) - torch.logsumexp(p[..., :j], -1) for j in range(1, p.shape[-1])], -1)
            b = -at_least
            step = (b[..., 1:] - b[..., :-1] - 1e-3).clamp(min=1e-9)
            return torch.cat([torch.zeros_like(b[..., :1]), b[..., :1], step + torch.log(-torch.expm1(-step))], -1)
        if self.fit.form == "flow":
            return flows.pack(self.log_weight, self.raw[..., 0], self.raw[..., 1], self.raw[..., 2:])
        return torch.stack([self.log_weight, self.raw[..., 0], self.raw[..., 1]], -1).flatten(-2)


def join(parts):
    """One forecast from several draws of the domain code or of the stochastic evidence: the average of their laws"""
    if len(parts) == 1:
        return parts[0]
    a, n = parts[0], math.log(len(parts))
    weight = torch.cat([p.log_weight - n for p in parts], -1)
    if a.raw is not None:
        return Forecast(a.task, a.fit, weight, torch.cat([p.raw for p in parts], -2))
    return Forecast(a.task, a.fit, weight, life=join_lives([p.life for p in parts]))


def join_lives(laws):
    a = laws[0]
    crossed = None if a.crossed is None else torch.cat([l.crossed for l in laws], -1)
    if isinstance(a, lifetime.Hazard):
        return lifetime.Hazard(a.net, torch.cat([l.h for l in laws], -2), crossed, a.parts, a.points)
    if isinstance(a, lifetime.LifeFlow):
        f = flows.Flow.of([torch.cat(r, -2) for r in zip(*(l.flow.raws for l in laws))], torch.cat([l.flow.loc for l in laws], -1), torch.cat([l.flow.scale for l in laws], -1))
        return lifetime.LifeFlow(f, crossed)
    return lifetime.Grid(torch.cat([l.law.logits for l in laws], -2), a.width, crossed)


def forecast(heads, xs, log_weight, decoder):
    """Forecast of one task from its K heads and the K expert vectors [Q, S, K, d]"""
    task, fit = heads[0].task, heads[0].fit
    if task.head not in ("survival", "onset"):
        return Forecast(task, fit, log_weight, torch.stack([h(xs[:, :, j]) for j, h in enumerate(heads)], 2))
    out = [h(xs[:, :, j]) for j, h in enumerate(heads)]
    h = torch.stack([o[0] for o in out], 2)
    crossed = None if out[0][1] is None else torch.stack([o[1] for o in out], 2)
    if task.head == "onset" or decoder == "hazard":
        return Forecast(task, fit, log_weight, life=lifetime.Hazard(Experts([v.hazard for v in heads]), h, crossed, heads[0].parts))
    if decoder == "flow":
        f = [v.flow(v.widen(h[:, :, j])) for j, v in enumerate(heads)]
        joint = flows.Flow.of([torch.stack(r, 2) for r in zip(*(v.raws for v in f))], torch.stack([v.loc for v in f], 2), torch.stack([v.scale for v in f], 2))
        return Forecast(task, fit, log_weight, life=lifetime.LifeFlow(joint, crossed))
    # inherited bins: the same network gives the hazard of a bin from its middle
    middle = (torch.arange(fit.bins, dtype=torch.float64, device=h.device) + 0.5) * task.width
    a = Experts([v.hazard for v in heads])(h, middle) * task.width / lifetime.KS
    return Forecast(task, fit, log_weight, life=lifetime.Grid(a + torch.log(-torch.expm1(-a)), task.width, crossed))


assert registry.TASKS
