"""The distribution of the benefit of one source for one task and horizon, given what is known without it.

A label is the gain that one frozen teacher really had on one asset it never saw. Every teacher is one observation of the same query, so the spread of the
predicted law holds two things: outcomes differ and teachers differ. A second head predicts how much of it is disagreement between teachers.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..encoders import full
from . import flows

PARTS, LEAST, EPS = 5, 1e-3, 0.1  # components, least standard deviation, a loss of this many units of the reference counts as harm
LEVELS = (0.1, 0.5, 0.9)
KINDS = ("mixture", "gaussian", "mse", "hurdle", "flow")
WIDTH = dict(mixture=3 * PARTS, gaussian=2, mse=1, hurdle=3 * PARTS + 1, flow=2)  # numbers that a local correction may move
LOW, HIGH = -6.0, 4.0
_ROOT2 = math.sqrt(2)
Phi = lambda z: 0.5 * torch.erfc(-z / _ROOT2)


class Law:
    """Weights, locations and spreads [..., R] of normal parts, and a chance [...] of exactly zero for the hurdle"""

    def __init__(self, log_weight, mu, sd, zero=None):
        self.log_weight, self.mu, self.sd, self.zero = log_weight.double(), mu.double(), sd.double(), None if zero is None else zero.double()  # zero: logit

    def _scale(self):
        return 1.0 if self.zero is None else torch.sigmoid(-self.zero)

    def log_prob(self, g, tie=None):
        """tie [...]: the two effective forecasts were identical; then the gain is a structural zero, which only the hurdle can give a mass"""
        z = (g.double()[..., None] - self.mu) / self.sd
        l = torch.logsumexp(self.log_weight - 0.5 * z * z - torch.log(self.sd) - 0.5 * math.log(2 * math.pi), -1)
        if self.zero is None:
            return l
        l = l + F.logsigmoid(-self.zero)
        return l if tie is None else torch.where(tie, F.logsigmoid(self.zero), l)

    def mean(self):
        return (torch.exp(self.log_weight) * self.mu).sum(-1) * self._scale()

    def variance(self):
        return ((torch.exp(self.log_weight) * (self.sd ** 2 + self.mu ** 2)).sum(-1) * self._scale() - self.mean() ** 2).clamp(min=1e-12)

    def below(self, x):
        """P(g < x)"""
        x = torch.as_tensor(x, dtype=torch.float64, device=self.mu.device)
        p = (torch.exp(self.log_weight) * Phi((x[..., None] - self.mu) / self.sd)).sum(-1)
        return p if self.zero is None else p * self._scale() + torch.sigmoid(self.zero) * (x > 0)

    def above(self, x):
        """P(g > x)"""
        x = torch.as_tensor(x, dtype=torch.float64, device=self.mu.device)
        p = (torch.exp(self.log_weight) * Phi((self.mu - x[..., None]) / self.sd)).sum(-1)
        return p if self.zero is None else p * self._scale() + torch.sigmoid(self.zero) * (x < 0)

    def quantile(self, level, steps=50):
        """Bracketing and bisection; the last step carries the gradient of the implicit function dq = -dF / f."""
        with torch.no_grad():
            lo, hi = (self.mu - 9 * self.sd).min(-1).values, (self.mu + 9 * self.sd).max(-1).values
            if self.zero is not None:
                lo, hi = lo.clamp(max=-1e-9), hi.clamp(min=1e-9)
            for _ in range(steps):
                mid = (lo + hi) / 2
                low = self.below(mid) < level
                lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
            q = (lo + hi) / 2
            # between two far parts the density vanishes and the slope of a quantile has no bound; at a point mass it is zero
            slope = torch.exp(Law.log_prob(self, q)).clamp(min=0.02) if self.zero is None else torch.where(q.abs() < 1e-9, torch.inf, torch.exp(Law.log_prob(self, q)).clamp(min=0.02))
        if not torch.is_grad_enabled():
            return q
        return q - (self.below(q) - level) / slope + ((self.below(q) - level) / slope).detach()


class FlowLaw:
    def __init__(self, flow):
        self.flow, self._moments = flow, None

    def log_prob(self, g, tie=None):
        return self.flow.log_prob(g)

    def moments(self, n=121):
        """Mean and variance by the trapezoid rule over the base, which forgives the bent slopes at the knots better than Gauss points do"""
        if self._moments is None:
            z = torch.linspace(-6, 6, n, dtype=torch.float64, device=self.flow.loc.device)
            w = torch.softmax(-0.5 * z * z, 0).reshape(-1, *[1] * self.flow.loc.dim())
            y = self.flow.forward(z.reshape(w.shape).expand(n, *self.flow.loc.shape))[0]
            mean = (y * w).sum(0)
            self._moments = mean, ((y - mean) ** 2 * w).sum(0).clamp(min=1e-12)
        return self._moments

    def mean(self):
        return self.moments()[0]

    def variance(self):
        return self.moments()[1]

    def below(self, x):
        z, _ = self.flow.inverse(torch.as_tensor(x, dtype=torch.float64, device=self.flow.loc.device).expand(self.flow.loc.shape))
        return Phi(z)

    def above(self, x):
        z, _ = self.flow.inverse(torch.as_tensor(x, dtype=torch.float64, device=self.flow.loc.device).expand(self.flow.loc.shape))
        return Phi(-z)

    def quantile(self, level):
        z = torch.special.ndtri(torch.tensor(level, dtype=torch.float64, device=self.flow.loc.device))
        return self.flow.forward(z.expand(self.flow.loc.shape))[0]


class Several:
    """The average of several flow laws. Quantiles are those of the average, by bisection, and never averages of quantiles."""

    def __init__(self, laws):
        self.laws = laws

    def log_prob(self, g, tie=None):
        return torch.logsumexp(torch.stack([l.log_prob(g) for l in self.laws]), 0) - math.log(len(self.laws))

    def mean(self):
        return torch.stack([l.mean() for l in self.laws]).mean(0)

    def variance(self):
        return (torch.stack([l.variance() + l.mean() ** 2 for l in self.laws]).mean(0) - self.mean() ** 2).clamp(min=1e-12)

    def below(self, x):
        return torch.stack([l.below(x) for l in self.laws]).mean(0)

    def above(self, x):
        return torch.stack([l.above(x) for l in self.laws]).mean(0)

    def quantile(self, level, steps=50):
        q = torch.stack([l.quantile(level) for l in self.laws])
        lo, hi = q.min(0).values, q.max(0).values
        for _ in range(steps):
            mid = (lo + hi) / 2
            low = self.below(mid) < level
            lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        return (lo + hi) / 2


def join(laws):
    """One law of the gain from those of several draws of the domain code or of the stochastic evidence: their average"""
    if len(laws) == 1:
        return laws[0]
    if isinstance(laws[0], FlowLaw):
        return Several(laws)
    n, weight = math.log(len(laws)), torch.cat([l.log_weight for l in laws], -1) - math.log(len(laws))
    zero = None
    if laws[0].zero is not None:  # chance of an exact zero, and the parts by the chance of not being zero
        yes, no = (torch.logsumexp(torch.stack([F.logsigmoid(s * l.zero) for l in laws]), 0) - n for s in (1, -1))
        weight = torch.cat([l.log_weight + F.logsigmoid(-l.zero)[..., None] for l in laws], -1) - n - no[..., None]
        zero = yes - no
    return Law(weight, torch.cat([l.mu for l in laws], -1), torch.cat([l.sd for l in laws], -1), zero)


def some(law, at):
    """The law of some asks: at indexes the second axis"""
    if isinstance(law, FlowLaw):
        f = law.flow
        return FlowLaw(flows.Flow.of([r[:, at] for r in f.raws], f.loc[:, at], f.scale[:, at]))
    return Law(law.log_weight[:, at], law.mu[:, at], law.sd[:, at], None if law.zero is None else law.zero[:, at])


def describe(law, eps=EPS):
    """[..., 7]: mean, SD, P(g > 0), P(g < -eps), quantiles at 0.1, 0.5 and 0.9"""
    return torch.stack([law.mean(), law.variance().sqrt(), law.above(0.0), law.below(-eps), *(law.quantile(q) for q in LEVELS)], -1)


class Utility(nn.Module):
    """[query, source, h(S), 16 quality, 40 time, 64 context] = 3 d + 120 -> LayerNorm -> 512 -> 256 -> 128 -> law, and a second head [log(1 + V), log(1 + I)]"""

    def __init__(self, dim, kind="mixture", context=24):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown law of the gain {kind!r}")
        self.kind, self.width = kind, 3 * dim + 120
        self.context = nn.Linear(context, 64)
        self.trunk = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU())
        self.head = flows.Conditioner(128) if kind == "flow" else nn.Linear(128, WIDTH[kind])
        self.second = nn.Linear(128, 2)
        if kind == "mse":
            self.register_buffer("spread", torch.tensor(1.0))  # error of the point forecast on the validation assets, only to read chances from it
        if kind in ("mixture", "hurdle"):  # parts that start apart, or they would all learn the same
            with torch.no_grad():
                self.head.bias[PARTS:2 * PARTS] = torch.linspace(-0.5, 0.5, PARTS)
                if kind == "hurdle":
                    self.head.bias[-1] = -3.0

    # nothing in here runs in half precision: a gain of some hundredths has to survive the last map

    def features(self, q, source, history, quality, times, context):
        with torch.autocast(q.device.type, enabled=False):
            x = torch.cat([*(full(v) for v in (q, source, history, quality, times)), self.context(full(context))], -1)
            if x.shape[-1] != self.width:
                raise ValueError(f"the utility network reads {self.width} numbers, not {x.shape[-1]}")
            return self.trunk(x)

    def law(self, z, shift=None):
        """z [..., 128]; shift [..., WIDTH]: local correction of the raw parameters"""
        with torch.autocast(z.device.type, enabled=False):
            return self._law(full(z), shift)

    def _law(self, z, shift):
        if self.kind == "flow":
            return FlowLaw(self.head(z, shift))
        y = self.head(z).double()
        y = y if shift is None else y + shift
        if self.kind == "mse":
            return Law(torch.zeros_like(y), y, self.spread.double().expand(y.shape).clamp(min=LEAST))
        if self.kind == "gaussian":
            return Law(torch.zeros_like(y[..., :1]), y[..., :1], torch.exp(0.5 * y[..., 1:].clamp(LOW, HIGH)))
        a, mu, s = y[..., :PARTS], y[..., PARTS:2 * PARTS], y[..., 2 * PARTS:3 * PARTS]
        return Law(torch.log_softmax(a, -1), mu, F.softplus(s) + LEAST, y[..., -1] if self.kind == "hurdle" else None)

    def moments(self, z):
        """[..., 2]: log(1 + V) of the gain between teachers and log(1 + I), both nonnegative"""
        with torch.autocast(z.device.type, enabled=False):
            return F.softplus(self.second(full(z)).double())


def nll(law, kind, gains, tie=None):
    """Score of every teacher's gain [J, ...] under the law [...]; NaN where a teacher has none. The mean over the teachers of a query is taken by the caller."""
    ok = torch.isfinite(gains)
    g = torch.where(ok, gains, torch.zeros_like(gains)).double()
    if kind == "mse":
        l = (g - law.mu[..., 0]) ** 2
    else:
        l = torch.stack([law.log_prob(v, None if tie is None else t) for v, t in zip(g, g if tie is None else tie)])
        l = -l
    return torch.where(ok, l, torch.full_like(l, math.nan))


def calibration(chance, happened, bins=10):
    """Rows (mean chance, frequency, count) of equally filled bins, and their mean absolute gap"""
    order = torch.argsort(chance)
    rows = [(float(chance[i].mean()), float(happened[i].double().mean()), len(i)) for i in torch.chunk(order, bins) if len(i)]
    n = sum(r[2] for r in rows)
    return rows, sum(abs(a - b) * k for a, b, k in rows) / max(n, 1)
