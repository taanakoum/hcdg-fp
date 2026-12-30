"""Every loss of V4 (II.6), one function per term, so that each can be differentiated alone.

    L = L_gen + L_energy + L_event + 0.5 L_resid + 0.1 L_rank + 0.1 L_align + 0.2 L_ssl + 0.1 L_transfer

L_gen is one of two estimators of the same evidence: the mean of Q - L over reparameterised paths (variational) or the negative sum of the
log normalisers (particle). It already holds the density of the grouped readings; no other term repeats it. Energy, event, residual and rank
terms are scores of forecasts, added as a declared composite objective and not as further likelihoods of the same readings.

A discrete draw d contributes stopgrad(cost - baseline) (log p(d) - stopgrad log p(d)): its value is zero, so no reported number changes.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .. import matches
from ..memory import Residual
from ..conditional_innovations import log_t, submatrix_cholesky
from ..path_scores import energy as energy_score
from ..path_scores import graded_changes
from ..process import NumericsError
from .emissions import SCALE
from .splines import mlp
from .state import B, M, Z

COMPONENTS = ("gen", "energy", "event", "resid", "rank", "align", "ssl", "transfer", "resolution")
CHANGE = SCALE[1:]  # um, of the 200, 400 and 800 s changes


# discrete draws

def score_function(cost, log_p, baseline):
    """Zero, with the gradient of the expected cost through the law of a discrete draw. The baseline takes variance away and no bias."""
    return (cost - baseline).detach() * (log_p - log_p.detach())


class Baseline(nn.Module):
    """Expected cost still to come, from the left state of an interval. Fitted by squared error to the detached cost and to nothing else."""

    def __init__(self):
        super().__init__()
        self.net = mlp(B, 64, 1)
        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("sd", torch.ones((), dtype=torch.float64))

    def forward(self, b):
        return self.mean + self.sd * self.net(b)[..., 0].double()

    def loss(self, b, cost):
        cost = cost.detach()
        with torch.no_grad():
            self.mean.lerp_(cost.mean(), 0.1)
            self.sd.lerp_(cost.std().clamp_min(1e-3) if cost.numel() > 1 else torch.ones_like(self.sd), 0.1)
        return (((cost - self.mean) / self.sd - self.net(b.detach())[..., 0].double()) ** 2).mean()


# evidence

def variational(result, baseline=None):
    """(loss, loss of the baseline). loss: mean of Q - L over the paths, per tool, plus the zero-valued term of the discrete draws.

    A draw at position g can only change what comes from g on; its cost is that suffix, not the whole path."""
    gains = torch.stack(result.gains)  # [position, N, P]
    if not bool(torch.isfinite(gains).all()):
        raise NumericsError("a path has no density under the model")
    value = -gains.sum(0).mean()
    later = -torch.flip(torch.cumsum(torch.flip(gains.detach(), (0,)), 0), (0,))
    extra, fit = 0.0, torch.zeros((), dtype=torch.float64, device=gains.device)
    for g, log_q in enumerate(result.discrete):
        if not log_q.requires_grad:
            continue
        b = result.lefts[g - 1] if g else None
        if baseline is None or b is None:
            n = later.shape[-1]  # the mean of the other particles: a baseline that does not depend on the draw itself
            at = (later[g].sum(-1, keepdim=True) - later[g]) / max(n - 1, 1)
        else:
            at, fit = baseline(b), fit + baseline.loss(b, later[g])
        extra = extra + score_function(later[g], log_q, at).mean()
    return value + extra, fit / max(len(gains) - 1, 1)


def particle(result):
    """Negative sum of the log normalisers, mean over tools."""
    return -result.log_z.mean()


def per_reading(loss, tl):
    """The same per release group, so that long histories do not drown the other terms."""
    n = tl.there.any(-1).double().sum() / len(tl.s) + tl.graded.double().sum() / len(tl.s)
    return loss / n.clamp_min(1)


# forecasts of future wear

def equal_tools(each, tool):
    """Mean over tools of the mean of each tool."""
    return torch.stack([each[tool == t].mean() for t in torch.unique(tool)]).mean()


def energy(paths, y, valid, scale, tool, weight=None):
    """Unbiased energy score of simulated graded changes [R, M, J] against y [R, J], on supported coordinates divided by the training scale and
    sqrt(J). Rows without any are left out. It can be negative by sampling error and is then left as it is."""
    some = valid.any(-1)
    if not bool(some.any()):
        return paths.sum() * 0
    e = energy_score(paths[some], y[some], valid[some], scale, None if weight is None else weight[some])
    return equal_tools(e, tool[some])


def variogram(paths, y, valid, scale, power=0.5):
    """[R] squared error of the expected |x_i - x_j|^p over supported pairs of horizons, the standard score for dependence."""
    x, t = paths / scale, torch.where(valid, y, torch.zeros_like(y)) / scale
    i, j = torch.triu_indices(3, 3, 1)
    both = valid[:, i] & valid[:, j]
    d = lambda v: torch.sqrt(((v[..., i] - v[..., j]) ** 2 + 1e-6)) ** power
    e = (d(x).mean(1) - d(t)) ** 2 * both
    return e.sum(-1) / both.sum(-1).clamp_min(1)


def graded(start, future, sigma, nu, noise, anchor=None):
    """What a grader would report: with an observed anchor that number is taken off as it stands, and its error is not drawn a second time."""
    return graded_changes(start, future, sigma, nu, noise, anchor)


def temperature(epoch, first=2.0, last=0.25, epochs=20):
    """um; falls geometrically over the first twenty epochs."""
    return first * (last / first) ** min(max(epoch, 0) / epochs, 1.0)


TINY = 1e-300
RARE = 1e-4  # a probability that is counted as rare in the reports; it changes no loss


def log_passage(wear_low, wear_high, start, limit, status, tau, weight=None):
    """([R] log probability of what was seen, [R] whether only the numerical floor kept it finite). Arguments as in `event`.

    The probability of an interval is a mean over paths of sigmoid(a) - sigmoid(b), a >= b, and each of these differences is
    sigmoid(a) sigmoid(-b) (1 - exp(b - a)). Its logarithm is summed from there, so that nothing is subtracted, a probability of any size keeps its
    digits, and the gradient never ends at a floor (II.6: stable log differences)."""
    w = torch.full_like(wear_low, -math.log(wear_low.shape[-1])) if weight is None else torch.log(weight.clamp_min(TINY))
    a, b, now = ((limit - W) / tau for W in (wear_low, wear_high, start))
    gap = a - b
    between = F.logsigmoid(a) + F.logsigmoid(-b) + torch.log(-torch.expm1(-gap.clamp_min(TINY)))
    interval = (status > 0)[:, None]
    p = torch.logsumexp(w + torch.where(interval, between, F.logsigmoid(a)), -1) - torch.logsumexp(w + F.logsigmoid(now), -1)
    return p, (interval & (gap <= TINY)).all(-1)


def event(wear_low, wear_high, start, limit, status, tool, tau, weight=None, facts=None):
    """Negative log probability that the limit is reached between two times. wear_low, wear_high [R, M]: wear on common paths at the last time it
    was below and the first at which it was above; status 1: interval, 0: censored at the first. start [R, M]: wear now; the share that is
    already across cannot cross again and stays in the denominator. facts: a dictionary that takes how many of the terms are rare or floored.

    The wear never falls, so S(h) = P(W(h) < limit). For training the step is a sigmoid of width tau, evaluated on the same paths."""
    p, floored = log_passage(wear_low, wear_high, start, limit, status, tau, weight)
    if facts is not None:
        facts |= dict(events=len(p), events_rare=int((p.detach() < math.log(RARE)).sum()), events_floored=int(floored.sum()))
    return equal_tools(-p, tool)


def exact_gamma_survival(W, r, kappa, d, limit):
    """P(W + dW < limit) of one A4.1 step, the exact counterpart of the sigmoid. Differentiable in W; the gradient in the shape is numerical."""
    return _GammaBelow.apply(r.double() * d / kappa.double(), (limit - W).clamp_min(1e-12) / kappa.double()) * (W < limit)


class _GammaBelow(torch.autograd.Function):
    """Regularised lower incomplete Gamma function P(a, x) with both derivatives; the library has none in a."""

    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a, x)
        return torch.special.gammainc(a, x)

    @staticmethod
    def backward(ctx, g):
        a, x = ctx.saved_tensors
        h = 1e-4 * a.clamp_min(1e-3)
        da = (torch.special.gammainc(a + h, x) - torch.special.gammainc((a - h).clamp_min(1e-12), x)) / (2 * h)
        dx = torch.exp((a - 1) * torch.log(x) - x - torch.lgamma(a))
        return g * da, g * dx


# the two branches of the history

def residual(out, y, valid, sigma, tool):
    """Joint Student-t score of the future change beyond what present damage and exposure explain. out [R, 6]: three means and three log spreads in
    units of SCALE. The error of the reading at the start is common to the horizons, which whitens the three together."""
    some = valid.any(-1)
    if not bool(some.any()):
        return out.sum() * 0
    s = torch.tensor(CHANGE, dtype=torch.float64, device=out.device)
    mean, sd = out[some, :3].double() * s, s * torch.exp(out[some, 3:].double().clamp(-3, 2))
    S = torch.diag_embed(sd ** 2) + sigma ** 2 * (torch.eye(3, dtype=torch.float64, device=out.device) + 1)
    ok = valid[some]
    low, _ = submatrix_cholesky(S, ok)
    e = torch.where(ok, y[some] - mean, torch.zeros_like(mean))
    return equal_tools(-log_t(e[:, None], low, ok.sum(1), 5.0)[:, 0] / ok.sum(1), tool[some])


def rank(rate, change, level, valid, tool, sigma, tolerance=10.0):
    """Order of the 400 s changes of different tools at the same damage, only where the readings can tell them apart."""
    ok = valid & torch.isfinite(level)
    if int(ok.sum()) < 2:
        return rate.sum() * 0
    rate, change, level, tool = rate[ok], change[ok], level[ok].cpu().numpy(), tool[ok]
    same = [0] * len(level)
    pos = matches.affinity(level, tool.cpu().numpy(), same, same, 0.0, tolerance)[0]
    sd = torch.full((len(level),), math.sqrt(2) * sigma, dtype=torch.float64, device=rate.device)
    return matches.ranking(rate.double(), change.double(), sd, torch.as_tensor(pos, device=rate.device), tool, CHANGE[1])[0]


def align(damage, level, valid, tool, tolerance=10.0):
    """Damage vectors of different tools at the same wear close, at clearly different wear apart. Exposure, rate and place take no part."""
    ok = valid & torch.isfinite(level)
    if int(ok.sum()) < 3:
        return damage.sum() * 0
    level, tool = level[ok].cpu().numpy(), tool[ok]
    same = [0] * len(level)
    pos, neg, _ = matches.affinity(level, tool.cpu().numpy(), same, same, 0.0, tolerance)
    return matches.contrastive(damage[ok], torch.as_tensor(pos, dtype=damage.dtype, device=damage.device), torch.as_tensor(neg, device=damage.device), tool)[0]


def next_group(guess, goal, there, tool):
    """Reconstruction of the next release group from the context before it, against fixed targets that nothing trains: the guard against a learned
    reading that turns into a constant (II.2). In units of SCALE."""
    ok = there.double()
    e = F.huber_loss(guess.double(), torch.where(there, goal, torch.zeros_like(goal)), reduction="none") * ok
    some = ok.sum(-1) > 0
    return equal_tools((e.sum(-1) / ok.sum(-1).clamp_min(1))[some], tool[some]) if bool(some.any()) else guess.sum() * 0


def filled(guess, goal, tool):
    """Mean 1 - cosine between the guess and the standardised features of hidden readings, which a frozen teacher gives (V3.1, 1.3). [R, D]"""
    return equal_tools(1 - F.cosine_similarity(guess.double(), goal.double(), dim=-1), tool)


def retrieved(a, b, tool, heat=0.1):
    """Symmetric cross-entropy over aligned pairs: which reading of the other source was made at the same pass? a, b [R, 64], pair by pair."""
    s = F.normalize(a.double(), dim=-1) @ F.normalize(b.double(), dim=-1).T / heat
    own = torch.arange(len(a), device=a.device)
    return equal_tools((F.cross_entropy(s, own, reduction="none") + F.cross_entropy(s.T, own, reduction="none")) / 2, tool)


# one long step against many short ones

def energy_distance(x, y):
    """2 E|X - Y| - E|X - X'| - E|Y - Y'| of samples x [R, M, D], y [R, L, D]; unbiased, so it may be negative."""
    d = lambda a, b: torch.sqrt(((a[:, :, None] - b[:, None]) ** 2).sum(-1) + 1e-12)
    m, n = x.shape[1], y.shape[1]
    return 2 * d(x, y).mean((1, 2)) - d(x, x).sum((1, 2)) / (m * (m - 1)) - d(y, y).sum((1, 2)) / (n * (n - 1))


class LongStep(nn.Module):
    """One step over a whole duration in place of many: the coarse network of II.6, with an optimiser of its own and with fine targets that carry
    no gradient. It moves W, z, m and leaves e; its increment of the wear is positive."""

    def __init__(self):
        super().__init__()
        self.size = 1 + Z + M
        self.net = nn.Sequential(nn.Linear(B + 2 + 16, 128), *(Residual(128) for _ in range(4)), nn.Linear(128, 1 + 2 * (Z + M)))

    def forward(self, dyn, x, ctx, d, noise, start):
        """(W', z', m') [N, P, ...] after d [N, 1] ks. No time, no change: every part is a multiple of d or of its root."""
        h = dyn.heads(x, ctx)
        w, (N, P) = dyn.dtype, x.shape
        n = noise.normal((N, P, 16)).to(w)
        clocks = torch.cat([start.reshape(N, 1), d.reshape(N, 1)], -1).to(w)
        out = self.net(torch.cat([h.b, clocks[:, None].expand(N, P, 2), n], -1))
        dz = out[..., 1:]
        dW = dyn.speed(h) * d * F.softplus(out[..., 0].double())
        root = torch.sqrt(d).to(w)[:, None]
        free = noise.normal((N, P, Z + M)).to(w)
        dz = 3 * torch.tanh(dz[..., :Z + M]) * d.to(w)[:, None] + root * F.softplus(dz[..., Z + M:]) * free * 0.3
        still = d == 0
        return (torch.where(still, x.W[..., 0], x.W[..., 0] + dW), torch.where(still[..., None], x.z, x.z + dz[..., :Z]),
                torch.where(still[..., None], x.m, x.m + dz[..., Z:]))


def standardised(W, z, m, scales):
    """[N, P, 97] endpoint state in comparable units."""
    return torch.cat([(W / scales.kappa)[..., None], z.double(), m.double()], -1)


def discrepancy(coarse, fine, limits, scales, tau=1.0):
    """Energy distance of the endpoint states plus the squared difference of the crossing probabilities. fine: (W, z, m) without gradient."""
    a, b = standardised(*coarse, scales), standardised(*(t.detach() for t in fine), scales)
    p = lambda W: torch.stack([torch.sigmoid((c - W) / tau).mean(-1) for c in limits], -1)
    return (energy_distance(a, b) + 100 * ((p(coarse[0]) - p(fine[0].detach())) ** 2).sum(-1)).mean()


def total(parts, weights):
    """The composite objective from the terms that have support."""
    return sum(weights[n] * v for n, v in parts.items() if v is not None and weights.get(n, 0))
