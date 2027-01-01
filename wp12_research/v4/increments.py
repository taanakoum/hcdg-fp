"""Three laws of the wear increment, all positive (V4, II.4).

    A4.1  dW ~ Gamma(shape r d / kappa, rate 1 / kappa)      mean r d, variance r kappa d
    A4.2  dW = d r_ref softplus(T(e | b, log d)), e ~ N(0, 1)  on one declared mesh, never on another
    A4.3  dW = r d + sum of N ~ Poisson(lambda d) jumps, J = J_ref softplus(T_J(e | b))

r in um per ks, d in ks, kappa and J_ref in um. A step of length zero changes nothing. Every law can be sampled, scored and proposed from a
tilted version of itself with the exact ratio of the two densities.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..process import NumericsError
from .splines import BINS, HALF_LOG_2PI, knots, spline

TINY = 1e-290


@dataclass
class Increment:
    """What one step did to the wear. Shapes [N, P] in double precision, jumps [N, P, M] padded with times at infinity."""
    dW: torch.Tensor
    log_p: torch.Tensor  # log density of the draws that were proposed by another law than their own, zero otherwise
    log_q: torch.Tensor
    discrete: torch.Tensor  # log probability of the discrete draws under the law that drew them, for the score-function term
    times: torch.Tensor | None = None  # ks after the start of the step
    sizes: torch.Tensor | None = None  # um
    count: torch.Tensor | None = None
    underflow: int = 0


@dataclass
class Tilt:
    """A learned change of an increment law. a: log factor on the shape (A4.1), shift of the normal draw (A4.2), log factor on the intensity
    (A4.3). c: log factor on the scale (A4.1), log spread (A4.2). free [N, P]: particles whose whole step is drawn from the transition; both
    densities are still those of the value that was drawn, so that the caller can form the density of the one joint mixture."""
    a: torch.Tensor
    c: torch.Tensor | None = None
    free: torch.Tensor | None = None
    fixed: bool = False  # the draw is held; gradients reach the law through its density alone

    def used(self):
        keep = lambda t: t if self.free is None or t is None else torch.where(self.free, torch.zeros_like(t), t)
        return keep(self.a), keep(self.c)


# A4.1

def log_gamma_draw(noise, shape):
    """Logarithm of standard Gamma draws. A shape of 0.001 gives draws far below the smallest number, so the logarithm is drawn:
    Gamma(a) = Gamma(a + 1) U^(1 / a). Differentiable in the shape."""
    return torch.log(noise.gamma(shape + 1)) + torch.log(noise.uniform(shape.shape).clamp_min(TINY)) / shape


def log_gamma_density(log_y, shape):
    """Log density of a standard Gamma draw y with respect to log y."""
    return shape * log_y - torch.exp(log_y) - torch.lgamma(shape)


def gamma_step(r, kappa, d, noise, tilt=None):
    """r, kappa [N, P], d broadcastable. tilt: Tilt or None."""
    r, kappa, d = r.double(), kappa.double(), torch.as_tensor(d, dtype=torch.float64, device=r.device)
    moves = (d > 0).expand(r.shape)
    if bool((r <= 0).any()) or bool((kappa <= 0).any()):
        raise NumericsError("a Gamma increment needs a positive rate and a positive dispersion")
    shape = torch.where(moves, r * d / kappa, torch.ones_like(r))
    zero = torch.zeros_like(r)
    if tilt is None:
        y = log_gamma_draw(noise, shape)
        log_p = log_q = zero
    else:
        a, c = tilt.used()
        y = log_gamma_draw(noise, shape * torch.exp(a)) + c
        y = y.detach() if tilt.fixed else y
        log_p, log_q = log_gamma_density(y, shape), log_gamma_density(y - tilt.c, shape * torch.exp(tilt.a))
    out = kappa * torch.exp(y)
    lost = int(((out == 0) & moves).sum())  # smaller than any number; the increment is then zero, and nothing is raised to a floor
    return Increment(torch.where(moves, out, zero), torch.where(moves, log_p, zero), torch.where(moves, log_q, zero), zero, underflow=lost)


def gamma_log_density(dW, r, kappa, d):
    """Log density of an increment dW > 0 in um."""
    shape = r.double() * d / kappa.double()
    return (shape - 1) * torch.log(dW) - dW / kappa.double() - torch.lgamma(shape) - shape * torch.log(kappa.double())


# A4.2

def positive_flow(eps, raw, scale):
    """(x, log density of x) with x = scale softplus(T(eps)): log phi(eps) - log |T'| - log scale - log sigma(y)."""
    y, slope = spline(eps, raw)
    scale = torch.as_tensor(scale, dtype=torch.float64, device=y.device)
    return scale * F.softplus(y), -0.5 * eps.double() ** 2 - HALF_LOG_2PI - slope - torch.log(scale) - F.logsigmoid(y)


def positive_flow_density(x, raw, scale):
    """Log density at given x > 0, through the inverse."""
    scale = torch.as_tensor(scale, dtype=torch.float64, device=x.device)
    a = x.double() / scale
    y = a + torch.log(-torch.expm1(-a))  # inverse of softplus
    eps, slope = spline(y, raw, inverse=True)
    return -0.5 * eps ** 2 - HALF_LOG_2PI + slope - torch.log(scale) - F.logsigmoid(y)


def flow_step(raw, d, reference, noise, moves=None, tilt=None):
    """One increment on the declared mesh of length d. tilt moves the normal draw behind it."""
    n = noise.normal(raw.shape[:-1])
    zero = torch.zeros_like(n)
    if tilt is None:
        eps, log_p, log_q = n, zero, zero
    else:
        a, c = tilt.used()
        eps = a + torch.exp(c) * n
        eps = eps.detach() if tilt.fixed else eps
        log_p, log_q = -0.5 * eps ** 2, -0.5 * ((eps - tilt.a) * torch.exp(-tilt.c)) ** 2 - tilt.c
    scale = torch.as_tensor(d, dtype=torch.float64, device=raw.device) * reference
    x = scale * F.softplus(spline(eps, raw)[0])
    if moves is not None:
        x, log_p, log_q = (torch.where(moves, v, zero) for v in (x, log_p, log_q))
    return Increment(x, log_p, log_q, zero)


_HERMITE = {}


def hermite(n, device="cpu"):
    """Nodes and weights of a standard normal."""
    if n not in _HERMITE:
        x, w = np.polynomial.hermite_e.hermegauss(n)
        _HERMITE[n] = torch.tensor(x), torch.tensor(w / w.sum())
    return tuple(t.to(device) for t in _HERMITE[n])


_LEGENDRE = {}


def expected_softplus(raw, nodes=32, rule="bins"):
    """E softplus(T(eps)) by Gaussian quadrature: times r_ref the rate that A4.2 implies, times J_ref the mean of a jump of A4.3.

    rule "bins": nodes / 8 Gauss-Legendre nodes in every bin of the spline, in units of probability. A spline is smooth inside its bins only, and
    the 32 Hermite nodes that take no notice of them ("hermite") were wrong by up to 8 % for ordinary and 50 % for steep splines; the same number
    of nodes between the knots by 0.5 % and 8 %. Both are checked against 64 nodes (V4, II.4)."""
    if rule == "hermite":
        e, w = hermite(nodes, raw.device)
        e = e.expand(*raw.shape[:-1], nodes)
    else:
        if nodes % BINS:
            raise ValueError("the bins need equally many nodes")
        if nodes not in _LEGENDRE:
            _LEGENDRE[nodes] = tuple(torch.tensor(v) for v in np.polynomial.legendre.leggauss(nodes // BINS))
        u, w = (t.to(raw.device) for t in _LEGENDRE[nodes])
        p = torch.special.ndtr(knots(raw)[0][..., 1:-1])
        p = torch.cat([torch.zeros_like(p[..., :1]), p, torch.ones_like(p[..., :1])], -1)
        a, half = p[..., :-1, None], (p[..., 1:] - p[..., :-1])[..., None] / 2
        e, w = torch.special.ndtri((a + half * (1 + u)).clamp(1e-300, 1 - 1e-16)).flatten(-2), (half * w).flatten(-2)
    y = spline(e, raw[..., None, :].expand(*raw.shape[:-1], nodes, raw.shape[-1]))[0]
    return (F.softplus(y) * w).sum(-1)


# A4.3

def log_poisson(count, mean):
    mean = mean.double()
    return torch.where(mean > 0, count * torch.log(mean.clamp_min(TINY)) - mean, torch.zeros_like(mean)) - torch.lgamma(count.double() + 1)


def poisson(noise, mean):
    """Counts by inversion of one uniform number per particle, so that equal names give equal numbers on every device. The whole
    distribution is kept: the sums go on until what is left of it is below the spacing of the uniform numbers, for the largest mean and so for all."""
    u, mean = noise.uniform(mean.shape), mean.detach().double()
    top = float(mean.max()) if mean.numel() else 0.0
    if top > 50:
        raise NumericsError("more than 50 expected jumps in one step: the step is too long for this intensity")
    K, left = 0, math.exp(-top)
    while K < top or left > 1e-17:
        K += 1
        left *= top / K
    if K == 0 or top == 0:
        return torch.zeros_like(mean, dtype=torch.long)
    k = torch.arange(1, K + 1, dtype=torch.float64, device=mean.device)
    p = torch.exp(-mean)[..., None] * torch.cumprod(mean[..., None] / k, -1)  # of 1, 2 .. K jumps
    below = torch.exp(-mean)[..., None] + torch.cumsum(p, -1) - p  # of fewer
    return ((u[..., None] > below) & ((k <= mean[..., None]) | (p > 1e-17))).sum(-1)  # past the mean, below 1e-17: the sum stands still a bit under one and cannot reach the last uniform number


def jump_step(r, intensity, raw, reference, d, noise, tilt=None, on=True):
    """r, intensity [N, P], raw [N, P, 23] of the size spline. tilt.a: log factor on the intensity of the proposal."""
    r, d = r.double(), torch.as_tensor(d, dtype=torch.float64, device=r.device).expand(r.shape)
    zero = torch.zeros_like(r)
    if not on:
        return Increment(r * d, zero, zero, zero, count=torch.zeros_like(r, dtype=torch.long))
    mean = intensity.double() * d
    own = mean if tilt is None else mean * torch.exp(tilt.used()[0])
    count = poisson(noise.at(part="count"), own)
    discrete = log_poisson(count, own)
    log_p, log_q = (zero, zero) if tilt is None else (log_poisson(count, mean), log_poisson(count, mean * torch.exp(tilt.a)))
    M = int(count.max())
    if M == 0:
        return Increment(r * d, log_p, log_q, discrete, count=count)
    there = torch.arange(M, device=r.device) < count[..., None]
    at = noise.at(part="times").uniform((*r.shape, M)) * d[..., None]
    at = torch.where(there, at, torch.full_like(at, math.inf)).sort(-1).values
    eps = noise.at(part="sizes").normal((*r.shape, M))
    size = reference * F.softplus(spline(eps, raw[..., None, :].expand(*raw.shape[:-1], M, raw.shape[-1]))[0])
    size = torch.where(there, size, torch.zeros_like(size))
    return Increment(r * d + size.sum(-1), log_p, log_q, discrete, at, size, count)


def first_passage(W, r, d, step, limit):
    """Exposure after the start of the step at which the wear first reaches `limit`, infinity if it does not (A4.3).

    Between jumps the wear is a straight line, so the crossing is exact given the rate of the step; a jump can also carry it over the limit.
    Only the first one counts. Wear that is at the limit already gives zero.
    """
    W, r, d = W.double(), r.double(), torch.as_tensor(d, dtype=torch.float64, device=W.device).expand(W.shape)
    room = limit - W
    if step.times is None:
        t = torch.where(room <= 0, torch.zeros_like(room), room / r)
        return torch.where(t <= d, t, torch.full_like(t, math.inf))
    before = torch.cumsum(step.sizes, -1) - step.sizes  # jumps already made when jump j comes
    line = (room[..., None] - before) / r[..., None]  # where the line before jump j would reach the limit
    left = torch.cat([torch.zeros_like(line[..., :1]), step.times[..., :-1]], -1)
    smooth = torch.where((line <= torch.minimum(step.times, d[..., None])) & (left < math.inf), torch.maximum(line, left), torch.full_like(line, math.inf))
    leap = torch.where((step.times < math.inf) & (W[..., None] + r[..., None] * torch.nan_to_num(step.times, posinf=0.0) + before + step.sizes >= limit),
                       step.times, torch.full_like(line, math.inf))
    end = (room - step.sizes.sum(-1)) / r  # after the last jump
    last = torch.where(step.times < math.inf, step.times, torch.zeros_like(step.times)).amax(-1)
    tail = torch.where(end <= d, torch.maximum(end, last), torch.full_like(end, math.inf))
    t = torch.minimum(torch.minimum(smooth.amin(-1), leap.amin(-1)), tail)
    return torch.where(room <= 0, torch.zeros_like(t), t)


def at_offsets(W, r, d, step, offsets):
    """Wear at offsets [K] inside the step, from the same draw: asking for one more time never draws a new increment."""
    t = torch.as_tensor(offsets, dtype=torch.float64, device=W.device)
    out = W.double()[..., None] + r.double()[..., None] * t
    if step.times is not None:
        out = out + (step.sizes[..., None, :] * (step.times[..., None, :] <= t[:, None])).sum(-1)
    return out


def thinned(rate_of, size_of, bound, d, W, r, noise):
    """Event-driven reference of one step: candidate events come at the declared rate `bound`, and one at time t is a jump with probability
    lambda(W(t)) / bound, where W(t) already holds the earlier jumps. rate_of(W) -> [N, P]; size_of(W, eps) -> um.

    Returns (wear at the end, number of jumps, share of candidates at which the bound was exceeded). The bound is part of the statement: if it
    is ever exceeded the reference is not valid and says so.
    """
    d = torch.as_tensor(d, dtype=torch.float64, device=W.device).expand(W.shape)
    n = poisson(noise.at(part="candidates"), torch.full_like(W, bound) * d)
    M = int(n.max())
    x, jumps, t0, over = W.double(), torch.zeros_like(n), torch.zeros_like(W), 0
    if M:
        there = torch.arange(M, device=W.device) < n[..., None]
        at = torch.where(there, noise.at(part="when").uniform((*W.shape, M)) * d[..., None], torch.full((), math.inf, dtype=torch.float64, device=W.device)).sort(-1).values
        u, eps = noise.at(part="keep").uniform((*W.shape, M)), noise.at(part="size").normal((*W.shape, M))
        for j in range(M):
            live = at[..., j] < math.inf
            t = torch.where(live, at[..., j], t0)
            x = x + r * (t - t0)
            lam = rate_of(x)
            over += int((live & (lam > bound)).sum())
            keep = live & (u[..., j] * bound < lam)
            x = torch.where(keep, x + size_of(x, eps[..., j]), x)
            jumps, t0 = jumps + keep, t
    return x + r * (d - t0), jumps, over / max(1, int(n.sum()))

