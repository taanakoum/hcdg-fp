"""The learned proposal and its exact density (V4, II.5).

    start   (raw W0, z0, e) and k0 from six coupling blocks, given 128 numbers of history, 64 of context and the regime
    path    per step k', then eight or twelve innovations, given the left state, the interval, h+ and k'; in a second arm also the increment

A proposal changes how fast the particles find the posterior, never what the posterior is: every changed variable enters the weight with the
exact ratio of the transition to the proposal. At inference one flag per particle and step decides whether all of its variables come from the
learned law (90 %) or from the transition (10 %), and the density is that of this one joint mixture. For the variational experiment the pure
flow is used; its tails are the identity, so it has the support of the transition.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .bounds import bounded
from .dynamics import Choice, Dynamics
from .increments import Tilt
from .splines import Flow, log_normal, mlp
from .state import B, CONTEXT, HISTORY, K_WIDTH, IndividualEncoder

SAFE = 0.1  # share of the transition in the mixture
META = 5  # of a step: its length, the time left to the reading, the whole interval, the exposure, whether a reading waits at its end


@dataclass(frozen=True)
class How:
    """guided: use the learned laws at all. pure: without the share of the transition. path: gradients reach the proposal through its draws."""
    guided: bool = True
    pure: bool = False
    path: bool = False


def tilted(log_p, raw, bound=4.0):
    """Log probabilities that the learned logits can move but never create: an entry without support stays without."""
    if log_p.shape[-1] == 1:
        return log_p
    return torch.log_softmax(log_p + bounded(raw.double() / bound, bound, "tilt of the regimes"), -1)


def pick(log_p, u):
    """Categories by inversion of u [...]."""
    c = torch.cumsum(torch.exp(log_p.detach()), -1)
    return (u[..., None] * c[..., -1:] > c).sum(-1).clamp_max(log_p.shape[-1] - 1)


def of(log_p, k):
    return torch.gather(log_p, -1, k[..., None])[..., 0]


def mixture_ratio(log_p, log_q, how):
    """log p - log((1 - safe) q + safe p), the weight of a draw from the joint mixture. For draws that are held the density they came from is a
    constant: the gradient of a log normaliser is then the posterior mean of the gradient of log p (Fisher), and nothing else."""
    log_q = log_q if how.pure else torch.logaddexp(math.log1p(-SAFE) + log_q, math.log(SAFE) + log_p)
    return log_p - (log_q if how.path else log_q.detach())


def silent(how):
    """Where draws are held, the density that they came from is a constant of the weight (`mixture_ratio`): only its value is needed, and no gradient is
    recorded for it. Where gradients reach the proposal through its draws, everything is recorded as usual."""
    return torch.set_grad_enabled(how.path and torch.is_grad_enabled())


def held(p):
    """Zero with the gradient of p: the term of a discrete draw from the law itself, whose value is fixed."""
    return p - p.detach()


def from_law(p, how):
    """Ratio of a draw from the transition: one. Its gradient belongs here where draws are held, and in the surrogate where they are not."""
    return torch.zeros_like(p) if how.path else held(p)


@dataclass
class Draw:
    ratio: torch.Tensor  # [N, P] log of the generative law over the law that drew the values
    discrete: torch.Tensor  # log probability of the discrete draws under the law that drew them


class StartProposal(nn.Module):
    def __init__(self, prior, hidden=256):
        super().__init__()
        self.size, self.individual = prior.size, prior.individual
        self.encoder = IndividualEncoder() if prior.individual else None
        self.regime = nn.Embedding(prior.regimes, K_WIDTH)
        self.flow = Flow(prior.size, HISTORY + CONTEXT + K_WIDTH, hidden)
        self.k = mlp(HISTORY + CONTEXT, 128, prior.regimes) if prior.regimes > 1 else None

    def frame(self, mean, sd, h):
        """Where the flow works: the prior, with the individual effect moved to where the encoder expects it."""
        if self.encoder is None:
            return mean, sd
        a, b = self.encoder(h)
        n = self.size - a.shape[-1]
        return torch.cat([mean[:, :n], mean[:, n:] + sd[:, n:] * a], -1), torch.cat([sd[:, :n], sd[:, n:] * torch.exp(b)], -1)

    def condition(self, h, ctx, k):
        w = self.regime.weight.dtype
        return torch.cat([torch.cat([h.to(w), ctx.to(w)], -1)[:, None].expand(*k.shape, HISTORY + CONTEXT), self.regime(k)], -1)

    def log_prob(self, x, k, prior, h, ctx, mean=None, sd=None):
        """Log density of the pure learned law at (x, k)."""
        if mean is None:
            mean, sd = prior.location(ctx)
        a, b = self.frame(mean, sd, h)
        log_k = self.regimes(prior, h, ctx)
        return self.flow.log_prob((x - a[:, None]) / b[:, None], self.condition(h, ctx, k)) - torch.log(b).sum(-1)[:, None] + of(log_k[:, None].expand(*k.shape, -1), k)

    def regimes(self, prior, h, ctx):
        log_p = prior.regime(ctx)
        return log_p if self.k is None else tilted(log_p, self.k(torch.cat([h, ctx], -1).to(self.regime.weight.dtype)))

    def draw(self, prior, h, there, ctx, P, noise, how):
        """(x [N, P, size], k [N, P], Draw). Rows of `there` [N] that are False have no visible reading: they get the prior and a ratio of zero."""
        N, (mean, sd) = len(ctx), prior.location(ctx)
        eps, u = noise.at(what="start").normal((N, P, self.size)), noise.at(what="k0").uniform((N, P))
        prior_k = prior.regime(ctx)[:, None].expand(N, P, -1)
        if not how.guided or h is None or not bool(there.any()):
            k = pick(prior_k, u)
            return mean[:, None] + sd[:, None] * eps, k, Draw(from_law(of(prior_k, k), how), of(prior_k, k))
        safe = 0.0 if how.pure else SAFE
        free = (noise.at(what="which").uniform((N, P)) < safe) | ~there[:, None]
        own_k = self.regimes(prior, h, ctx)[:, None].expand(N, P, -1)
        k = torch.where(free, pick(prior_k, u), pick(own_k, u))
        with silent(how):
            a, b = self.frame(mean, sd, h)
            c = self.condition(h, ctx, k)
            y, slope = self.flow(eps, c)
        x = torch.where(free[..., None], mean[:, None] + sd[:, None] * eps, a[:, None] + b[:, None] * y)
        x = x if how.path else torch.where(there[:, None, None], x.detach(), x)  # a start from the prior keeps its path to the prior
        if how.pure or how.path:
            log_q = log_normal(eps) - slope - torch.log(b).sum(-1)[:, None] + of(own_k, k)
        if not how.pure and (not how.path or bool(free.any())):  # a value from the prior has a density under the flow too; without the mixture it is never asked for
            with silent(how):
                again = self.log_prob(x, k, prior, h, ctx, mean, sd)
            log_q = torch.where(free, again, log_q) if how.path else again
        log_p = prior.log_prob(x, mean, sd) + of(prior_k, k)
        ratio = torch.where(there[:, None], mixture_ratio(log_p, log_q, how), from_law(of(prior_k, k), how))
        drawn = of(own_k, k) if how.pure else torch.logaddexp(math.log1p(-SAFE) + of(own_k, k), math.log(SAFE) + of(prior_k, k))
        return x, k, Draw(ratio, torch.where(there[:, None], drawn, of(prior_k, k)))


class PathProposal(nn.Module):
    def __init__(self, innovations, regimes, law, tilt=False, hidden=128):
        super().__init__()
        self.innovations, self.law = innovations, law
        inputs = B + HISTORY + META
        self.regime = nn.Embedding(regimes, K_WIDTH)
        self.flow = Flow(innovations, inputs + K_WIDTH, hidden)
        self.k = mlp(inputs, 64, regimes) if regimes > 1 else None
        self.tilt = mlp(inputs + K_WIDTH, 128, 2) if tilt else None

    def laws(self, b, log_k, h, meta):
        """(inputs without the regime, log probabilities of the proposed regime)."""
        w = self.regime.weight.dtype
        N, P = b.shape[:2]
        c = torch.cat([b.to(w), h.to(w)[:, None].expand(N, P, HISTORY), meta.to(w)[:, None].expand(N, P, META)], -1)
        return c, log_k if self.k is None else tilted(log_k, self.k(c))

    def tilts(self, c):
        a, b = self.tilt(c).double().unbind(-1)
        # shape within e^1 and scale within e^2 either way; the normal draw within three spreads; the intensity within e^3
        tilt = lambda v, most: bounded(v, most, "tilt of the increments")
        return dict(gamma=lambda: (tilt(a, 1), tilt(b, 2)), flow=lambda: (tilt(a, 3), tilt(b, 1)), jumps=lambda: (tilt(a, 3), None))[self.law]()

    def log_prob(self, xi, k, b, log_k, h, meta):
        """Log density of the pure learned law of (k', xi)."""
        c, own = self.laws(b, log_k, h, meta)
        return self.flow.log_prob(xi, torch.cat([c, self.regime(k)], -1)) + of(own, k)

    def choose(self, heads, log_k, h, use, meta, noise, how):
        """(Choice for the step, function that turns the step's increment into a Draw). use [N, 1]: rows with a reading at the end of the interval."""
        N, P = heads.scalar_rate.shape
        n, u = noise.at(what="xi").normal((N, P, self.innovations)), noise.at(what="regime").uniform((N, P))
        if not how.guided or h is None or not bool(use.any()):
            k = pick(log_k, u)

            def plain(inc):
                p = of(log_k, k) + (0 if inc is None else inc.discrete)
                return Draw(from_law(p, how), p)
            return Choice(k, n), plain
        safe = 0.0 if how.pure else SAFE
        free = (noise.at(what="which").uniform((N, P)) < safe) | ~use
        with silent(how):
            c, own = self.laws(heads.b, log_k, h, meta)
            k = torch.where(free, pick(log_k, u), pick(own, u))
            full = torch.cat([c, self.regime(k)], -1)
            y, slope = self.flow(n, full)
            tilt = None if self.tilt is None else Tilt(*self.tilts(full), free, not how.path)
        xi = torch.where(free[..., None], n, y)
        xi = xi if how.path else xi.detach()
        if how.pure or how.path:
            log_q = log_normal(n) - slope
        if not how.pure and (not how.path or bool(free.any())):
            with silent(how):
                again = self.flow.log_prob(xi, full)
            log_q = torch.where(free, again, log_q) if how.path else again
        log_p, log_q = log_normal(xi) + of(log_k, k), log_q + of(own, k)

        def settle(inc):
            """One mixture over all changed variables of the step."""
            p, q = (log_p, log_q) if inc is None or tilt is None else (log_p + inc.log_p, log_q + inc.log_q)
            count = torch.zeros_like(p) if inc is None else inc.discrete
            ratio = torch.where(use, mixture_ratio(p, q, how) + (from_law(count, how) if tilt is None else 0), from_law(of(log_k, k) + count, how))
            return Draw(ratio, torch.where(free, of(log_k, k), of(own, k)) + count)
        return Choice(k, xi, tilt), settle


class Proposal(nn.Module):
    """Both parts. The baseline posterior is the same filter with `How(guided=False)`: every value from the transition."""

    def __init__(self, dynamics: Dynamics, tilt=False):
        super().__init__()
        d = dynamics.design
        self.start = StartProposal(dynamics.prior)
        self.path = PathProposal(dynamics.innovations, d.regimes, d.law, tilt)


def interval(d, left, whole, s, fresh):
    """[N, 5] numbers that describe a step to the proposal."""
    return torch.stack([10 * d, 10 * left, 10 * whole, s / 5, fresh.to(d.dtype)], -1)
