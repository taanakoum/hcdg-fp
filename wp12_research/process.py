"""The one physical trajectory law (specification V3.1, C1 and 2.2).

    log r = mu + gamma . C + u + v          u persistent per tool, v transient
    v' = a v + (1 - a) f(W, C) + sigma_v sqrt(-expm1(-2 lambda d) / (2 lambda)) eps,   a = exp(-lambda d)
    W' = W + G,   G ~ Gamma(shape dLambda / kappa, scale kappa r),   Lambda(s) = s^c

W in um, s and d in thousands of cutting seconds. f is a bounded network that is zero at the reference wear and context. Both coordinates
move from the same left state. At d = 0 nothing moves. With f = 0 and sigma_v = 0 this is the static process of steps 5 to 16.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from . import memory

LIMIT = 110.0
W_SCALE = 100.0
KINDS = ("static", "ou", "neural")
DISPERSIONS = ("rate", "mean")  # variance kappa r^2 dLambda, or kappa_w times the mean


class NumericsError(ArithmeticError):
    """No supported state or a covariance that cannot be used. The row fails; nothing is substituted."""


def clipped(params, limit, what, **how):
    """Clip the gradient and return its norm before that. One step along a gradient that is not finite turns every later number into NaN, and the
    failure then shows far from its cause; so it is an error here, before the optimiser takes the step."""
    norm = float(nn.utils.clip_grad_norm_(params, limit, **how))
    if not math.isfinite(norm):
        raise NumericsError(f"{what}: the gradient is not finite; the step was not taken")
    return norm


@dataclass(frozen=True)
class ProcessSpec:
    kind: str = "neural"
    clock: float = 1.0
    kappa: float = 0.1  # um-free with dispersion "rate", um with "mean"
    dispersion: str = "rate"
    relaxation: float = 1.0  # lambda per ks
    contexts: int = 0
    max_step: float = 0.05  # ks
    width: int = 32
    reference_wear: float = 20.0
    memory: int = 0  # coordinates of the learned memory (see memory.py); none is V3.1
    memory_kind: str = "sde"
    memory_noise: bool = True
    sources: int = 0  # of readings that drive the memory of kind "cde"

    def __post_init__(self):
        if self.kind not in KINDS or self.dispersion not in DISPERSIONS:
            raise ValueError(f"unknown process {self.kind!r} or dispersion {self.dispersion!r}")
        if not (self.kappa > 0 and self.clock > 0 and self.relaxation >= 0 and self.max_step > 0):
            raise ValueError("clock, dispersion and step must be positive")


@dataclass(frozen=True)
class State:
    """Particles: wear in um, persistent and transient log-rate deviation, bias coordinates, memory and what it adds to the log rate.
    All [..., particle] or [..., particle, coordinate]."""
    W: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    b: torch.Tensor | None = None
    M: torch.Tensor | None = None
    m: torch.Tensor | None = None

    def map(self, f):
        return State(*(None if t is None else f(t) for t in (self.W, self.u, self.v, self.b, self.M, self.m)))

    @property
    def drive(self):
        """All of the log rate that changes along the life of a tool."""
        return self.v if self.m is None else self.v + self.m

    @staticmethod
    def cat(states):
        """Rows of several states under each other, without biases."""
        one = [replace(x, b=None) for x in states]
        return State(*(None if getattr(one[0], k) is None else torch.cat([getattr(x, k) for x in one]) for k in ("W", "u", "v", "b", "M", "m")))


def inverse_softplus(x):
    return x + math.log(-math.expm1(-x))


def positive(raw):
    return F.softplus(raw) + 1e-6


class WearProcess(nn.Module):
    def __init__(self, spec, mu=4.0, sigma_u=0.4, w0_mean=15.0, w0_sd=6.0, sigma_v=0.1, dtype=torch.float64):
        super().__init__()
        self.spec = spec
        p = lambda x: nn.Parameter(torch.tensor(float(x), dtype=dtype))
        self.mu = p(mu)
        self.gamma = nn.Parameter(torch.zeros(spec.contexts, dtype=dtype))
        self.raw_sigma_u, self.raw_w0_mean, self.raw_w0_sd = p(inverse_softplus(sigma_u)), p(inverse_softplus(w0_mean)), p(inverse_softplus(w0_sd))
        if spec.kind != "static":
            self.raw_sigma_v = p(inverse_softplus(sigma_v))
        if spec.kind == "neural":
            w = spec.width
            self.drift = nn.Sequential(nn.Linear(1 + spec.contexts, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 1)).to(dtype)
            with torch.no_grad():  # start from no drift, so that the first model is the plain OU process
                self.drift[-1].weight.mul_(0.01)
                self.drift[-1].bias.zero_()
        self.memory = memory.make(spec) if spec.memory else None

    def __setstate__(self, state):
        super().__setstate__(state)
        if "memory" not in self._modules:  # stored before there was one
            self.__dict__.setdefault("memory", None)

    sigma_u = property(lambda self: positive(self.raw_sigma_u))
    w0_mean = property(lambda self: positive(self.raw_w0_mean))
    w0_sd = property(lambda self: positive(self.raw_w0_sd))
    sigma_v = property(lambda self: positive(self.raw_sigma_v) if self.spec.kind != "static" else torch.zeros((), dtype=self.mu.dtype, device=self.mu.device))

    # pieces

    def clock(self, s):
        return s ** self.spec.clock if self.spec.clock != 1 else s

    def elapsed(self, s, d):
        """Lambda(s + d) - Lambda(s)."""
        return self.clock(s + d) - self.clock(s)

    def rate(self, u, v, C=None):
        """um per unit of transformed exposure. C: [..., contexts], broadcast against the particles."""
        log = self.mu + u + v
        return torch.exp(log if C is None or not self.spec.contexts else log + (C @ self.gamma)[..., None])

    def equilibrium(self, W, C=None):
        """Bounded log-rate deviation that v returns to; exactly zero at the reference state."""
        if self.spec.kind != "neural":
            return torch.zeros_like(W)
        x = (W[..., None] / W_SCALE)
        ref = torch.full((1, 1 + self.spec.contexts), 0.0, dtype=W.dtype, device=W.device)
        ref[0, 0] = self.spec.reference_wear / W_SCALE
        if self.spec.contexts:
            x = torch.cat([x, C[..., None, :].expand(*W.shape, self.spec.contexts)], dim=-1)
        return torch.tanh(self.drift(x) - self.drift(ref))[..., 0]

    def ou(self, W, v, d, C=None):
        """Mean and standard deviation of v after d, with the equilibrium frozen at the left end."""
        lam = self.spec.relaxation
        d = torch.as_tensor(d, dtype=v.dtype, device=v.device)
        a = torch.exp(-lam * d)
        mean = a * v + (-torch.expm1(-lam * d)) * self.equilibrium(W, C)
        var = d if lam == 0 else -torch.expm1(-2 * lam * d) / (2 * lam)
        return mean, self.sigma_v * torch.sqrt(var)

    def gamma_law(self, u, v, s, d, C=None):
        """(shape, scale) of the wear increment over [s, s + d]."""
        r, da = self.rate(u, v, C), self.elapsed(s, d)
        if self.spec.dispersion == "rate":
            return (da / self.spec.kappa).expand(r.shape), self.spec.kappa * r
        return r * da / self.spec.kappa, torch.full_like(r, self.spec.kappa)

    # transitions

    def step(self, x, s, d, noise, C=None, eps=None, stretch=None, shaped=None):
        """State after one substep of length d [..., 1] from exposure s. noise: see Noise. eps: innovation of v, drawn if not given.
        stretch: factor on the standard Gamma draw of every particle, for proposals with a heavier tail (see smc.Filter.candidates).
        shaped: factor on the shape of that draw, for a learned proposal."""
        d = torch.as_tensor(d, dtype=x.W.dtype, device=x.W.device)
        moves = d > 0
        if not bool(moves.any()):
            return x
        shape, scale = self.gamma_law(x.u, x.drive, s, d, C)
        # rows that do not move get a harmless shape and keep their state: a Gamma of shape zero is never built
        safe = torch.where(moves, shape, torch.ones_like(shape))
        W = torch.where(moves, x.W + scale * noise.gamma(safe if shaped is None else safe * shaped) * (1.0 if stretch is None else stretch), x.W)
        v = x.v
        if self.spec.kind != "static":
            mean, sd = self.ou(x.W, x.v, d, C)
            v = torch.where(moves, mean + sd * (noise.normal(x.v.shape) if eps is None else eps), x.v)
        if self.memory is None:
            return replace(x, W=W, v=v)
        M = torch.where(moves[..., None], self.memory.move(x, d.expand(x.W.shape[0], 1), noise, C), x.M)
        return replace(x, W=W, v=v, M=M, m=self.memory.modulation(M))

    def heard(self, x, src, z, valid):
        """The state after readings that drive the memory (kind "cde"); any other process leaves it alone. See memory.Driven.hear."""
        if self.memory is None or not self.memory.driven or not bool(valid.any()):
            return x
        M = self.memory.hear(x.M, src, z, valid)
        return replace(x, M=M, m=self.memory.modulation(M))

    def log_transition(self, x, y, s, d, C=None):
        """log density of (W', v') given the left state, for tests and density corrections."""
        shape, scale = self.gamma_law(x.u, x.drive, s, d, C)
        g = y.W - x.W
        out = torch.where(g > 0, (shape - 1) * torch.log(g.clamp_min(1e-300)) - g / scale - torch.lgamma(shape) - shape * torch.log(scale), -torch.inf)
        if self.spec.kind != "static":
            mean, sd = self.ou(x.W, x.v, d, C)
            out = out - 0.5 * ((y.v - mean) / sd) ** 2 - torch.log(sd) - 0.5 * math.log(2 * math.pi)
        return out

    def below(self, x, s, d, limit, C=None):
        """P(wear < limit after d | left state), analytic in the last increment. Differentiable in wear and rate; clock and dispersion are fixed."""
        room = torch.as_tensor(limit, dtype=x.W.dtype, device=x.W.device) - x.W
        shape, scale = self.gamma_law(x.u, x.drive, s, d, C)
        if self.spec.dispersion == "mean" and shape.requires_grad:
            raise NumericsError("the incomplete Gamma function has no gradient in its shape; use dispersion 'rate' for this stage")
        still = torch.as_tensor(d, dtype=x.W.dtype, device=x.W.device) <= 0
        p = torch.special.gammainc(torch.where(still, torch.ones_like(shape), shape), room.clamp_min(1e-12) / scale)
        return torch.where(room > 0, torch.where(still, torch.ones_like(p), p), torch.zeros_like(p))

    # start

    def initial(self, uniform, u, b=None):
        """Wear of an unused tool from a normal law cut at zero, by inversion of `uniform` in (0, 1)."""
        m, sd = self.w0_mean, self.w0_sd
        low = torch.special.ndtr(-m / sd)
        W = m + sd * torch.special.ndtri((low + uniform * (1 - low)).clamp(1e-12, 1 - 1e-12))
        x = State(W.clamp_min(0.0), u.expand(uniform.shape), torch.zeros_like(uniform), b)
        return x if self.memory is None else self.empty(x)

    def empty(self, x):
        """The state with the memory of an unused tool."""
        M, m = self.memory.start(x.W)
        return replace(x, M=M, m=m)

    def penalty(self):
        """Declared weak priors: half-normal on the two spreads, and shrinkage of the drift towards zero."""
        out = 0.5 * (self.sigma_u / 0.5) ** 2 + 0.5 * (self.w0_sd / 8.0) ** 2
        if self.spec.kind != "static":
            out = out + 0.5 * (self.sigma_v / 0.5) ** 2
        if self.spec.kind == "neural":
            out = out + 0.05 * sum((p ** 2).sum() for n, p in self.drift.named_parameters() if n.endswith("weight"))
        return out if self.memory is None else out + self.memory.penalty()


def substeps(d, longest):
    """Number of equal substeps, none longer than `longest`."""
    d = float(d)
    if d < 0:
        raise NumericsError("cutting time cannot run backwards")
    return 0 if d == 0 else max(1, math.ceil(d / longest - 1e-9))


class Noise:
    """Random numbers by name. Two runs that ask for the same names get the same numbers, whatever else they do in between."""

    def __init__(self, seed, device="cpu", dtype=torch.float64, **names):
        self.seed, self.names, self.device, self.dtype = seed, names, device, dtype
        self._gen, self._count = None, 0

    def at(self, **names):
        """The stream of one place, for example one interval of one tool."""
        return type(self)(self.seed, self.device, self.dtype, **self.names, **names)

    def _generator(self):
        if self._gen is None:
            from p14_common.manifests import stream_seed
            self._gen = torch.Generator(self.device)
            self._gen.manual_seed(stream_seed(self.seed, **self.names))
        return self._gen

    def normal(self, shape):
        return torch.randn(shape, generator=self._generator(), device=self.device, dtype=self.dtype)

    def uniform(self, shape):
        return torch.rand(shape, generator=self._generator(), device=self.device, dtype=self.dtype)

    def gamma(self, shape):
        """Standard Gamma draws; differentiable in the shape parameter where that needs a gradient."""
        return torch._standard_gamma(shape, generator=self._generator()).clamp_min(torch.finfo(self.dtype).tiny)


class HostNoise(Noise):
    """The same numbers on every device: drawn on the CPU in double precision, then moved. For comparing devices and precisions."""

    def _host(self):
        if self._gen is None:
            self._gen = Noise(self.seed, "cpu", torch.float64, **self.names)._generator()
        return self._gen

    def normal(self, shape):
        return torch.randn(shape, generator=self._host(), dtype=torch.float64).to(self.device, self.dtype)

    def uniform(self, shape):
        return torch.rand(shape, generator=self._host(), dtype=torch.float64).to(self.device, self.dtype)

    def gamma(self, shape):
        return torch._standard_gamma(shape.detach().double().cpu(), generator=self._host()).to(self.device, self.dtype).clamp_min(torch.finfo(self.dtype).tiny)


def rollout(process, x, s, ends, noise, C=None, longest=None):
    """States at the exposures `ends` (increasing, ks) from states x at s [..., 1]. No sensor value enters. Returns lists of (state, exposure)."""
    out, longest = [], longest or process.spec.max_step
    s = torch.as_tensor(s, dtype=x.W.dtype, device=x.W.device)
    i = 0
    for e in ends:
        d = e - s
        if bool((d < -1e-12).any()):
            raise NumericsError("cutting time cannot run backwards")
        n = substeps(float(d.max().clamp_min(0)), longest)
        for _ in range(n):
            x = process.step(x, s, d.clamp_min(0) / n, noise.at(step=i), C)
            s, i = s + d.clamp_min(0) / n, i + 1
        out.append((x, s))
    return out
