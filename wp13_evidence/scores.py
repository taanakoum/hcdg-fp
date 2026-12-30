"""Proper scores and forecast laws of all heads. Everything is a negative log score, in float64, without hidden floors.

A probability of zero gives an infinite loss, which the callers report as a numerical failure. Shapes: `...` is any batch.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t as student

NU = 5.0
MIN_SCALE = 1e-3


def logdiffexp(x, y):
    """log(exp(x) - exp(y)) for x > y. Equal values mean an impossible or a mis-stated interval."""
    if bool((x <= y).any()):
        raise ArithmeticError("logdiffexp needs x > y")
    return x + torch.log(-torch.expm1(y - x))


# snapshots and labels

def binary_nll(z, y):
    z, y = z.double(), y.double()
    return F.softplus(z) - y * z


def multilabel_nll(z, y, known):
    """Mean binary score over the entries that were annotated. z, y, known [..., D]"""
    known = known.double()
    if bool((known.sum(-1) == 0).any()):
        raise ValueError("a query without any annotated entry has no score")
    return (binary_nll(z, torch.where(known > 0, y.double(), 0.0)) * known).sum(-1) / known.sum(-1)


def multilabel_parts(p, classes):
    """(log weights [..., K], logits [..., K, C]) of C margins, or of a mixture of K laws written as K (1 + C) numbers"""
    if p.shape[-1] == classes:
        return torch.zeros_like(p[..., :1], dtype=torch.float64), p[..., None, :].double()
    if p.shape[-1] % (1 + classes):
        raise ValueError(f"{p.shape[-1]} numbers are no law over {classes} findings")
    q = p.double().unflatten(-1, (-1, 1 + classes))
    return torch.log_softmax(q[..., 0], -1), q[..., 1:]


def multilabel_joint_nll(p, y, known):
    """Score of all annotated findings as one outcome, divided by their number. One law gives the mean binary score; a mixture also knows which findings come
    together. y, known [..., C]"""
    w, z = multilabel_parts(p, y.shape[-1])
    known = known.double()
    if bool((known.sum(-1) == 0).any()):
        raise ValueError("a query without any annotated entry has no score")
    l = (binary_nll(z, torch.where(known > 0, y.double(), 0.0)[..., None, :]) * known[..., None, :]).sum(-1)
    return -torch.logsumexp(w - l, -1) / known.sum(-1)


def multilabel_margins(p, classes):
    """log P(yes) and log P(no) [..., C] of every finding"""
    w, z = multilabel_parts(p, classes)
    return torch.logsumexp(w[..., None] + F.logsigmoid(z), -2), torch.logsumexp(w[..., None] + F.logsigmoid(-z), -2)


def multilabel_kl(plus, minus, classes):
    """KL of two joint laws over the 2^C outcomes, divided by C"""
    bits = torch.tensor([[(v >> j) & 1 for j in range(classes)] for v in range(2 ** classes)], device=plus.device)
    one = torch.ones_like(bits)
    a, b = (-multilabel_joint_nll(p[..., None, :], bits.expand(*p.shape[:-1], -1, -1), one.expand(*p.shape[:-1], -1, -1)) * classes for p in (plus, minus))
    return discrete_kl(a, b) / classes


def findings(value, classes):
    """(bits, annotated) [..., C] of a coded label: the findings in the low C bits, and in the next C bits a mark for every finding that nobody judged"""
    v = value.long()
    bits = torch.stack([(v >> j) & 1 for j in range(classes)], -1)
    return bits, 1 - torch.stack([(v >> (classes + j)) & 1 for j in range(classes)], -1)


def categorical_nll(z, y):
    z = z.double()
    return torch.logsumexp(z, -1) - z.gather(-1, y[..., None]).squeeze(-1)


# ordered grades

def cutpoints(raw):
    """b_1 free, then growing by softplus + 0.001. raw [J-1]"""
    raw = raw.double()
    return torch.cumsum(torch.cat([raw[:1], F.softplus(raw[1:]) + 1e-3]), 0)


def cutpoints_from(frequencies):
    """Raw parameters whose cutpoints reproduce smoothed training frequencies at score zero. frequencies: counts per grade"""
    p = (torch.as_tensor(frequencies, dtype=torch.float64) + 1)
    p = p / p.sum()
    b = torch.logit(torch.cumsum(p, 0)[:-1])
    step = torch.clamp(b.diff() - 1e-3, min=1e-4)
    return torch.cat([b[:1], step + torch.log(-torch.expm1(-step))])


def ordinal_log_probs(z, b):
    """[..., J] from a score [...] and cutpoints [J-1]. P(grade >= j) = sigmoid(z - b_j)."""
    a = z.double()[..., None] - b.double()
    first, last = F.logsigmoid(-a[..., :1]), F.logsigmoid(a[..., -1:])
    hi, lo = a[..., :-1], a[..., 1:]  # sigmoid(hi) - sigmoid(lo), hi > lo
    mid = F.logsigmoid(hi) + F.logsigmoid(-lo) + torch.log(-torch.expm1(lo - hi))
    return torch.cat([first, mid, last], -1)


# wear

def student_scale(raw):
    return F.softplus(raw.double()) + MIN_SCALE


def student_nll(m, s, y, sd=1.0):
    """m, s in standard units, y in physical units divided by the same standardization; log(sd) restores the physical density."""
    m, s, y = m.double(), s.double(), y.double()
    r = (y - m) / s
    return (torch.log(s) + 0.5 * math.log(NU * math.pi) + math.lgamma(NU / 2) - math.lgamma((NU + 1) / 2) + (NU + 1) / 2 * torch.log1p(r ** 2 / NU)
            + math.log(sd))


def student_quantile(m, s, level):
    return m.double() + s.double() * float(student.ppf(level, NU))


def student_between(m, s, low, high):
    """P(low < y <= high), from the side of the center on which the interval lies, so that far tails keep their digits"""
    a, b = ((float(v) - float(m)) / float(s) for v in (low, high))
    return float(student.sf(a, NU) - student.sf(b, NU)) if a > 0 else float(student.cdf(b, NU) - student.cdf(a, NU))


# a mixture of K Student laws: 3 K numbers (log weight, location, raw scale) per law. Two numbers are one law, as in V3

def student_parts(p):
    """(log weights, locations, scales) [..., K] of parameters [..., 2] or [..., 3 K]"""
    if p.shape[-1] == 2:
        return torch.zeros_like(p[..., :1], dtype=torch.float64), p[..., :1].double(), student_scale(p[..., 1:])
    w, m, s = p.double().unflatten(-1, (-1, 3)).unbind(-1)
    return torch.log_softmax(w, -1), m, student_scale(s)


def student_mixture_nll(p, y, sd=1.0):
    w, m, s = student_parts(p)
    return -torch.logsumexp(w - student_nll(m, s, y[..., None], sd), -1)


def student_mixture_cdf(p, x):
    """P(y <= x) of one law [3 K] at a number, and P(y > x), each from its own tail"""
    w, m, s = (v.detach().cpu().numpy() for v in student_parts(p))
    z, w = (float(x) - m) / s, np.exp(w)
    return float((w * student.cdf(z, NU)).sum()), float((w * student.sf(z, NU)).sum())


def student_cdf(z):
    """P(T <= z) of a Student law with five degrees of freedom, in closed form, so that thousands of laws are inverted at once"""
    a = torch.atan(z / math.sqrt(NU))
    s, c = torch.sin(a), torch.cos(a)
    return 0.5 + (a + s * c * (1 + 2 / 3 * c * c)) / math.pi


def student_mixture_quantiles(p, level):
    """[...]: quantiles of the mixtures by bisection, never averages of the quantiles of their parts. p [..., 3 K]"""
    w, m, s = student_parts(p)
    w, q = torch.exp(w), m + s * float(student.ppf(level, NU))
    lo, hi = q.min(-1).values, q.max(-1).values
    for _ in range(60):
        mid = (lo + hi) / 2
        low = (w * student_cdf((mid[..., None] - m) / s)).sum(-1) < level
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
    return (lo + hi) / 2


def student_mixture_quantile(p, level):
    """The same for one law [3 K]"""
    return float(student_mixture_quantiles(p, level))


def student_mixture_kl(plus, minus, n=256):
    """KL(plus || minus) by n midpoints in probability of every part of `plus`, weighted like the parts: the same points for both laws"""
    w, m, s = student_parts(plus)
    nodes = _NODES if n == len(_NODES) else torch.as_tensor(student.ppf((np.arange(n) + 0.5) / n, NU))
    y = m[..., None] + s[..., None] * nodes.to(m.device)  # [..., K, n]
    flat = y.flatten(-2)
    d = student_mixture_nll(minus[..., None, :], flat) - student_mixture_nll(plus[..., None, :], flat)
    return (torch.exp(w) * d.unflatten(-1, y.shape[-2:]).mean(-1)).sum(-1)


# onset over monitored intervals

def onset_log_survival(z, seconds):
    """A(j) after monitored interval j, starting with A = 0 before the first. z, seconds [..., J] -> [..., J+1]"""
    step = F.softplus(z.double()) * seconds.double() / 60
    return torch.cat([torch.zeros_like(step[..., :1]), -torch.cumsum(step, -1)], -1)


def onset_nll(A, status, lower=None, upper=None, entry=0):
    """One episode. A [J+1]; lower, upper, entry index A. Conditional on being event-free at `entry`."""
    base = A[entry]
    if status == "right":
        return base - A[lower]
    if status == "interval":
        if not entry <= lower < upper:
            raise ValueError(f"impossible onset interval ({lower}, {upper}] after entry {entry}")
        return base - logdiffexp(A[lower], A[upper])
    if status == "left":  # already abnormal at the first look after entry
        return -torch.log(-torch.expm1(A[upper] - base))
    raise ValueError(f"unknown onset status {status!r}")


def onset_exact(z, seconds, at):
    """One episode whose onset is known, `at` seconds after its first look: integrated intensity minus the logarithm of the intensity per second. z, seconds [J]"""
    ends = torch.cumsum(seconds.double(), 0)
    j = int((ends < at - 1e-9).sum())
    if not 0 < at <= float(ends[-1]) + 1e-6:
        raise ValueError(f"the onset at {at} s lies outside the looks")
    start, rate = ends[j] - seconds[j].double(), F.softplus(z[j].double()) / 60
    return -onset_log_survival(z, seconds)[j] + rate * (at - start) - torch.log(rate)


# remaining life

@dataclass(frozen=True)
class SurvivalLaw:
    """Discrete hazards on bins of `width` seconds, constant rate inside a bin and beyond the grid.

    logits [..., K]; crossed: logit of having crossed already, or None for a landmark verified to be free of the event;
    tail: rate parameter beyond the grid, or None to go on with the rate of the last bin (then the tail is an extrapolation).
    """
    logits: torch.Tensor
    width: float
    crossed: torch.Tensor | None = None
    tail: torch.Tensor | None = None
    parts: int = 1  # bins of this law per bin of the common score: a continuous law is written down on a finer grid, and is judged on the same bins as the others

    @property
    def bins(self):
        return self.logits.shape[-1]

    def log_edges(self):
        """log S at 0, width, ..., K width: [..., K+1]"""
        z = self.logits.double()
        start = torch.zeros_like(z[..., 0]) if self.crossed is None else F.logsigmoid(-self.crossed.double())
        return start[..., None] + torch.cat([torch.zeros_like(z[..., :1]), torch.cumsum(F.logsigmoid(-z), -1)], -1)

    def rates(self):
        """Per second: [..., K+1], the last one for the tail."""
        r = F.softplus(self.logits.double())
        last = r[..., -1:] if self.tail is None else F.softplus(self.tail.double())[..., None]
        return torch.cat([r, last], -1) / self.width

    def log_survival(self, t):
        """log S(t) with S(0) after the mass at zero. t [..., T] or broadcastable to it"""
        t = torch.as_tensor(t, dtype=torch.float64, device=self.logits.device)
        edges, rates = self.log_edges(), self.rates()
        t = t.expand(*edges.shape[:-1], t.shape[-1]) if t.dim() else t.expand(*edges.shape[:-1], 1)
        j = torch.clamp(torch.floor(t / self.width).long(), 0, self.bins)
        return edges.gather(-1, j) - rates.gather(-1, j) * (t - j * self.width)

    def risk(self, horizon):
        """P(event by horizon), including the mass at zero"""
        return -torch.expm1(self.log_survival(float(horizon))[..., 0])

    def event_bin(self, t):
        """Number of the common bin ((j-1) w, j w], w = parts * width, that contains t; 0 is the mass at zero."""
        return torch.ceil(torch.as_tensor(t, dtype=torch.float64) / (self.width * self.parts)).long()

    def log_mass(self, t):
        """Log probability of the bin that contains an exactly known event time [...]. Beyond the grid the bins go on with the tail rate."""
        t = torch.as_tensor(t, dtype=torch.float64, device=self.logits.device)
        j = self.event_bin(t)
        if self.crossed is None and bool((j == 0).any()):
            raise ValueError("an event at time zero needs the already-crossed head")
        w = self.width * self.parts
        lo, hi = self.log_survival((torch.clamp(j - 1, min=0) * w)[..., None])[..., 0], self.log_survival((torch.clamp(j, min=1) * w)[..., None])[..., 0]
        body = logdiffexp(lo, hi)
        return body if self.crossed is None else torch.where(j == 0, F.logsigmoid(self.crossed.double()), body)

    def nll(self, status, lower, upper=None, entry=None):
        """observed: the bin of the event; interval (lower, upper]; right_censored at lower. One status for the whole batch.
        entry [...]: seconds until which the asset is known to be free of the event, 0 for none; the law is conditioned on having survived until then."""
        if entry is not None and bool((entry > 0).any()):
            if bool(((torch.as_tensor(lower) < entry) & (entry > 0)).any()):
                raise ValueError("an event or the end of the observation before the entry")
            on = torch.as_tensor(entry, dtype=torch.float64, device=self.logits.device)
            start = torch.where(on > 0, self.log_survival(on[..., None].clamp(min=0))[..., 0], 0.0)
            if status == "observed":  # the part of the bin that lies after the entry
                w = self.width * self.parts
                hi = self.event_bin(lower) * w
                lo = torch.maximum(hi - w, on)
                late = logdiffexp(self.log_survival(lo[..., None])[..., 0], self.log_survival(hi[..., None])[..., 0])
                return torch.where(on > 0, start - late, self.nll(status, lower))
            return start + self.nll(status, lower, upper)
        if status == "observed":
            return -self.log_mass(lower)
        lower = torch.as_tensor(lower, dtype=torch.float64, device=self.logits.device)
        if status == "right_censored":
            return -self.log_survival(lower[..., None])[..., 0]
        if status != "interval":
            raise ValueError(f"unknown event status {status!r}")
        upper = torch.as_tensor(upper, dtype=torch.float64, device=self.logits.device)
        lo = self.log_survival(lower[..., None].clamp(min=0))[..., 0]
        # an interval that includes zero starts before the mass at zero
        lo = torch.where(lower < 0, torch.zeros_like(lo), lo)
        return -logdiffexp(lo, self.log_survival(upper[..., None])[..., 0])

    def quantile(self, level):
        """First time at which P(event) reaches `level`; inf if the grid and its tail rate never get there."""
        edges, rates, want = self.log_edges(), self.rates(), math.log1p(-level)
        j = (edges > want).sum(-1) - 1  # last edge above the wanted survival
        at = j.clamp(min=0)
        left, rate = edges.gather(-1, at[..., None])[..., 0], rates.gather(-1, at[..., None])[..., 0]
        return torch.where(j < 0, torch.zeros_like(left), at * self.width + (left - want) / rate)

    def restricted_mean(self, limit=None):
        """Mean of min(T, limit); limit defaults to the end of the grid."""
        limit = self.bins * self.width if limit is None else float(limit)
        edges, rates = self.log_edges(), self.rates()
        start = torch.arange(self.bins + 1, dtype=torch.float64, device=self.logits.device) * self.width
        length = (limit - start).clamp(min=0)
        length = torch.cat([length[:-1].clamp(max=self.width), length[-1:]])
        area = torch.where(rates * length > 1e-12, -torch.expm1(-rates * length) / rates.clamp(min=1e-300), length.expand_as(rates))
        return (torch.exp(edges) * area).sum(-1)

    def tail_mass(self):
        return torch.exp(self.log_edges()[..., -1])

    def log_masses(self):
        """[..., K+2]: at zero, every bin, beyond the grid. The first is -inf without the already-crossed head."""
        z, e = self.logits.double(), self.log_edges()
        zero = torch.full_like(e[..., :1], -math.inf) if self.crossed is None else F.logsigmoid(self.crossed.double())[..., None]
        if self.parts > 1:
            step = -F.logsigmoid(-z).unflatten(-1, (-1, self.parts)).sum(-1)
            return torch.cat([zero, e[..., :-1:self.parts] + torch.log(-torch.expm1(-step)), e[..., -1:]], -1)
        return torch.cat([zero, e[..., :-1] + F.logsigmoid(z), e[..., -1:]], -1)


def horizon_status(status, lower, upper, horizon):
    """1 or 0 if the event had or had not happened by the horizon, None if the record does not tell."""
    if status == "right_censored":
        return 0 if lower >= horizon else None
    upper = lower if status == "observed" else upper
    if upper <= horizon:
        return 1
    return 0 if lower >= horizon else None


# how far one forecast moves from another: KL(plus || minus), the gain that the forecast itself expects

def binary_kl(plus, minus):
    p, q = plus.double(), minus.double()
    return torch.sigmoid(p) * (F.logsigmoid(p) - F.logsigmoid(q)) + torch.sigmoid(-p) * (F.logsigmoid(-p) - F.logsigmoid(-q))


def discrete_kl(log_plus, log_minus):
    """Log probabilities [..., D]; entries that are impossible under `plus` count zero."""
    keep = torch.isfinite(log_plus)
    d = torch.where(keep, log_plus - log_minus, 0.0)
    return (torch.where(keep, torch.exp(log_plus), 0.0) * d).sum(-1)


def grid_kl(nll, p, pairs, low, high, n=512):
    """KL(a || b) for several pairs of the laws of one row [Q, E], from the densities of all laws at one set of points. A sum over the points of every part of a
    mixture needs the square of the number of parts; this needs the number itself.

    nll(p, y): p [Q, V, D], y [n, Q, 1] -> [n, Q, V]. pairs: (indices a, indices b) into V. low, high [Q]: the 1 % and 99 % points of the outermost laws. The points
    are the midpoints in probability of a wider Student law. Rows in which a density does not integrate to one get finer points.
    """
    (a, b), reach = pairs, float(student.ppf(0.99, NU))
    center, scale = (low + high) / 2, ((high - low) / (2 * reach) * 1.2).clamp(min=MIN_SCALE)
    out, rows = torch.full((len(p), len(a)), math.nan, dtype=torch.float64), torch.arange(len(p))
    while len(rows):
        z, coarse = torch.as_tensor(student.ppf((np.arange(n) + 0.5) / n, NU))[:, None], []
        for r in rows.split(max(1, 2 ** 26 // (n * p[0].numel()))):  # half a gigabyte at a time
            l = -nll(p[r], (center[r] + scale[r] * z)[..., None])
            weight = torch.exp(l + student_nll(torch.zeros(()), scale[r], scale[r] * z)[..., None])  # density over that of the points
            mass, value = weight.mean(0), (weight[..., a] * (l[..., a] - l[..., b])).mean(0)
            fine = ((mass - 1).abs().amax(-1) < 1e-4) | (n >= 2 ** 16)
            out[r[fine]] = value[fine]
            coarse.append(r[~fine])
        rows, n = torch.cat(coarse), n * 4
    return out


_NODES = torch.as_tensor(student.ppf((torch.arange(256).double().numpy() + 0.5) / 256, NU))


def student_kl(m1, s1, m0, s0):
    """KL between Student-t laws by the midpoint rule in probability (256 nodes)."""
    y = m1.double()[..., None] + s1.double()[..., None] * _NODES.to(m1.device)
    return (student_nll(m0[..., None], s0[..., None], y) - student_nll(m1[..., None], s1[..., None], y)).mean(-1)


def normal_quasi_nll(g, u, v):
    """0.5 (exp(-v) (g - u)^2 + v), with v already bounded"""
    return 0.5 * (torch.exp(-v) * (g - u) ** 2 + v)


# a law of a gain

GAIN_CELLS = (-5.0, -2.0, -1.0, -0.5, -0.25, -0.1, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)  # in units of the reference loss
GAIN_FLOOR = 1e-6  # share of an even law: a point forecast that is wrong would otherwise cost infinitely much and hide every other difference


def gain_cells(cdf, gain):
    """Negative log chance of the cell (a, b] that holds a realized gain. Every law is judged by its distribution at the same edges, so a density, a point mass at
    zero and a spline compare. cdf [..., 19] at GAIN_CELLS, gain [...]"""
    edges = torch.tensor(GAIN_CELLS, dtype=torch.float64)
    f = torch.as_tensor(cdf, dtype=torch.float64).clamp(0, 1)
    whole = torch.cat([torch.zeros_like(f[..., :1]), torch.cummax(f, -1).values, torch.ones_like(f[..., :1])], -1)
    p = (1 - GAIN_FLOOR) * (whole[..., 1:] - whole[..., :-1]) + GAIN_FLOOR / (len(GAIN_CELLS) + 1)
    at = torch.searchsorted(edges, torch.as_tensor(gain, dtype=torch.float64).contiguous(), right=False)
    return -torch.log(p.gather(-1, at[..., None]))[..., 0]


def normal_cells(mean, logvar):
    """The same distribution function of a normal law [..., 19]"""
    mean, logvar = (torch.as_tensor(v, dtype=torch.float64) for v in (mean, logvar))
    return torch.special.ndtr((torch.tensor(GAIN_CELLS, dtype=torch.float64) - mean[..., None]) / torch.exp(logvar / 2)[..., None])
