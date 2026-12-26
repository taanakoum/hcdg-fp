"""What a particle is, how a life starts, and what stays fixed during it (V4, II.1 and II.2).

W [N, P, 1] um, z [N, P, 64], m [N, P, 32], e [N, P, 16], k [N, P] of four regimes; log weights stand apart [N, P]. The rate is read off the
state and is no coordinate of its own. The vector b that every head reads has 193 numbers: W / W_ref, z, m, e, regime (16), context (64).
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..process import NumericsError
from .splines import HALF_LOG_2PI, mlp

Z, M, E, K_WIDTH, CONTEXT, REGIMES = 64, 32, 16, 16, 64, 4
B = 1 + Z + M + E + K_WIDTH + CONTEXT  # 193
HISTORY = 128


@dataclass(frozen=True)
class Scales:
    """Positive numbers fitted on the training tools alone. They carry the units of the model."""
    wear: float = 100.0  # um, W enters the networks divided by it
    rate: float = 75.0  # um per ks
    kappa: float = 5.0  # um
    jump: float = 5.0  # um
    start: float = 10.0  # um, scale of the softplus of W0

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in vars(self).values()):
            raise NumericsError("the reference scales of the wear process must be positive")


@dataclass(frozen=True)
class Cell:
    """The step of the declared mesh that a particle is in (A4.2): wear at both ends, drawn once. Wear inside it is on the straight line."""
    left: torch.Tensor  # [N, P] um
    right: torch.Tensor
    index: torch.Tensor  # [N] number of the cell, -1 before the first


@dataclass(frozen=True)
class Latent:
    W: torch.Tensor
    z: torch.Tensor
    m: torch.Tensor
    e: torch.Tensor
    k: torch.Tensor
    bias: torch.Tensor | None = None  # what is known, or was drawn, of the lasting errors of the sources; not a coordinate of the wear state
    cell: Cell | None = None

    @property
    def shape(self):
        return self.W.shape[:2]

    def map(self, f):
        """f on every tensor with a particle axis."""
        c = None if self.cell is None else Cell(f(self.cell.left), f(self.cell.right), self.cell.index)
        return Latent(f(self.W), f(self.z), f(self.m), f(self.e), f(self.k), None if self.bias is None else f(self.bias), c)

    def take(self, i):
        """Particles i [N, P'] of every row."""
        return self.map(lambda t: torch.gather(t, 1, i.reshape(*i.shape, *[1] * (t.dim() - 2)).expand(*i.shape, *t.shape[2:])))

    def rows(self, i):
        out = self.map(lambda t: t[i])
        return out if out.cell is None else replace(out, cell=replace(out.cell, index=self.cell.index[i]))

    def detach(self):
        return self.map(torch.Tensor.detach)

    @staticmethod
    def cat(states):
        f = lambda g: None if g(states[0]) is None else torch.cat([g(x) for x in states])
        c = None if states[0].cell is None else Cell(*(torch.cat([getattr(x.cell, n) for x in states]) for n in ("left", "right", "index")))
        return Latent(*(f(lambda x, n=n: getattr(x, n)) for n in ("W", "z", "m", "e", "k", "bias")), c)

    @staticmethod
    def where(ok, a, b):
        """Rows of a where ok [N, 1], of b elsewhere."""
        pick = lambda s, t: torch.where(ok.reshape(-1, *[1] * (s.dim() - 1)), s, t)
        c = None if a.cell is None else Cell(pick(a.cell.left, b.cell.left), pick(a.cell.right, b.cell.right), torch.where(ok[:, 0], a.cell.index, b.cell.index))
        return Latent(*(pick(getattr(a, n), getattr(b, n)) for n in ("W", "z", "m", "e", "k")), a.bias if b.bias is None else pick(a.bias, b.bias), c)


class ContextNet(nn.Module):
    """Operating values, standardised on the training tools, and which of them are missing: Linear 128, SiLU, Linear 64."""

    def __init__(self, inputs):
        super().__init__()
        self.inputs, self.net = inputs, nn.Sequential(nn.Linear(2 * inputs + 1, 128), nn.SiLU(), nn.Linear(128, CONTEXT))

    def forward(self, C, known=None):
        """C [..., inputs]; a value that is not known enters as zero with its bit set."""
        w = self.net[0].weight.dtype
        known = torch.isfinite(C) if known is None else known & torch.isfinite(C)
        one = torch.ones(*C.shape[:-1], 1, dtype=w, device=C.device)
        return self.net(torch.cat([torch.where(known, torch.nan_to_num(C), torch.zeros_like(C)).to(w), (~known).to(w), one], -1))


def softplus_inverse(x):
    return x + math.log(-math.expm1(-x))


class Prior(nn.Module):
    """The start of a life: raw W0 normal, W0 = start scale * softplus(raw); z0 and e normal given the context; m0 = 0; k0 from 64-64-4 logits."""

    def __init__(self, scales, w0=(15.0, 6.0), individual=True, regimes=REGIMES):
        super().__init__()
        self.scales, self.individual, self.regimes = scales, individual, regimes
        mean = softplus_inverse(max(w0[0], 0.1) / scales.start)
        slope = torch.sigmoid(torch.tensor(mean)).item()
        self.w0_mean = nn.Parameter(torch.tensor(mean, dtype=torch.float64))
        self.w0_raw_sd = nn.Parameter(torch.tensor(softplus_inverse(max(w0[1], 0.1) / scales.start / slope), dtype=torch.float64))
        self.z0 = mlp(CONTEXT, 128, 2 * Z)
        self.e0 = mlp(CONTEXT, 128, 2 * E) if individual else None
        self.k0 = mlp(CONTEXT, 64, regimes) if regimes > 1 else None

    @property
    def size(self):
        """Coordinates of the start that the proposal has to draw: 81 with an individual effect."""
        return 1 + Z + (E if self.individual else 0)

    def location(self, ctx):
        """(mean, sd) [N, size] of the unconstrained coordinates raw W0, z0, e."""
        ctx = ctx.to(self.z0[0].weight.dtype)
        n = len(ctx)
        mean, sd = [self.w0_mean.expand(n, 1)], [(F.softplus(self.w0_raw_sd) + 1e-4).expand(n, 1)]
        for net in (self.z0, self.e0) if self.individual else (self.z0,):
            m, s = net(ctx).double().chunk(2, -1)
            mean, sd = [*mean, m], [*sd, torch.exp(2 * torch.tanh(s / 2))]  # between 1/7 and 7
        return torch.cat(mean, -1), torch.cat(sd, -1)

    def log_prob(self, x, mean, sd):
        """x [N, P, size] in unconstrained coordinates."""
        return (-0.5 * ((x - mean[:, None]) / sd[:, None]) ** 2 - torch.log(sd[:, None]) - HALF_LOG_2PI).sum(-1)

    def regime(self, ctx):
        """Log probabilities [N, regimes] of the first regime."""
        if self.k0 is None:
            return torch.zeros(len(ctx), 1, dtype=torch.float64, device=ctx.device)
        return torch.log_softmax(self.k0(ctx.to(self.k0[0].weight.dtype)).double(), -1)

    def wear(self, raw):
        return self.scales.start * F.softplus(raw)

    def log_slope(self, raw):
        """log dW0/draw, for a density of the wear itself."""
        return math.log(self.scales.start) + F.logsigmoid(raw)

    def unpack(self, x, k, dtype):
        """Particles at exposure zero from coordinates [N, P, size]."""
        W, z = self.wear(x[..., :1]), x[..., 1:1 + Z].to(dtype)
        e = x[..., 1 + Z:].to(dtype) if self.individual else torch.zeros(*z.shape[:-1], E, dtype=dtype, device=z.device)
        return Latent(W, z, torch.zeros(*z.shape[:-1], M, dtype=dtype, device=z.device), e, k)


class IndividualEncoder(nn.Module):
    """Where the individual effect of this tool lies, from its legal history: 128-128-64-32, as a change of the population law."""

    def __init__(self):
        super().__init__()
        self.net = mlp(HISTORY, 128, 64, 2 * E)

    def forward(self, h):
        """(shift in units of the population sd, log factor on the sd), both [N, 16]."""
        a, b = self.net(h.to(self.net[0].weight.dtype)).double().chunk(2, -1)
        return 5 * torch.tanh(a / 5), 2 * torch.tanh(b / 2)


class SupportAdapter(nn.Module):
    """Scale and shift of the 64 drift features of z from the mean embedding of independent support tools. The residual starts at zero and no
    support means the identity (V4, II.2)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HISTORY, 128), nn.SiLU(), nn.Linear(128, 2 * Z))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, support):
        """support [tools, 128] or None -> (scale [64], shift [64]) or None."""
        if support is None or len(support) == 0:
            return None
        a, b = self.net(support.mean(0)).chunk(2, -1)
        return 1 + torch.tanh(a), b


@dataclass(frozen=True)
class Strata:
    """Equal wear for every arm (V4, II.2): bins of [0, upper] and one overflow bin, with common probabilities."""
    edges: np.ndarray  # um, the last one is infinite
    p: np.ndarray

    @staticmethod
    def build(W, w, upper, step=0.5):
        """From the weighted wear draws of the baseline arm after the shared anchor."""
        edges = np.append(np.arange(0, upper + step / 2, step), np.inf)
        p = np.histogram(np.clip(W, 0, None), edges, weights=w)[0]
        return Strata(edges, p / p.sum())


@dataclass(frozen=True)
class Matched:
    index: np.ndarray  # chosen particles
    stratum: np.ndarray
    empty: np.ndarray  # strata with probability but without a particle of this arm
    lost: float  # probability of those strata; it is reported and never spread over the others
    least: float  # smallest number of effective particles in a stratum that is used


def matched(W, w, strata, draws, uniform, rate=None, rates=None):
    """Particles of one arm whose wear follows the common strata. W, w [P]; uniform [draws, 2] shared by all arms.

    Inside a stratum the arm keeps its own conditional law of everything else, through its own weights. rate, rates: the present rate of the
    particles and a second set of strata, for the stricter control that also matches the rate; the pair is then the stratum.
    """
    a = np.clip(np.searchsorted(strata.edges, np.clip(W, 0, None), side="right") - 1, 0, len(strata.p) - 1)
    p = strata.p
    if rates is not None:
        b = np.clip(np.searchsorted(rates.edges, rate, side="right") - 1, 0, len(rates.p) - 1)
        a, p = a * len(rates.p) + b, rates.joint.ravel()
    want = np.minimum(np.searchsorted(np.cumsum(p), uniform[:, 0] * p.sum(), side="right"), len(p) - 1)
    has = np.bincount(a, weights=w, minlength=len(p)) > 0
    empty = np.flatnonzero((p > 0) & ~has)
    index, least = np.full(len(want), -1), math.inf
    for g in np.unique(want):
        if not has[g]:
            continue
        i = np.flatnonzero(a == g)
        q = w[i] / w[i].sum()
        least = min(least, 1 / (q ** 2).sum())
        rows = np.flatnonzero(want == g)
        index[rows] = i[np.minimum(np.searchsorted(np.cumsum(q), uniform[rows, 1], side="right"), len(i) - 1)]
    return Matched(index, want, empty, float(p[empty].sum()), float(least))


@dataclass(frozen=True)
class RateStrata:
    """Bins of the present rate crossed with the wear strata, from the baseline arm."""
    edges: np.ndarray
    p: np.ndarray
    joint: np.ndarray = field(repr=False, default=None)  # [wear stratum, rate bin]

    @staticmethod
    def build(W, rate, w, strata, bins=8):
        order = np.argsort(rate)
        inner = np.interp(np.arange(1, bins) / bins, np.cumsum(w[order]) / w.sum(), rate[order])
        edges = np.concatenate([[0.0], np.maximum.accumulate(inner) + 1e-9 * np.arange(bins - 1), [np.inf]])
        joint = np.histogram2d(np.clip(W, 0, None), rate, [np.append(strata.edges[:-1], 1e12), np.append(edges[:-1], 1e12)], weights=w)[0]
        return RateStrata(edges, joint.sum(0) / joint.sum(), joint / joint.sum())
