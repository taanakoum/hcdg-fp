"""The rivals of the neural process (V4, II.3 and II.7).

    RateExperts     four independent rate heads chosen by the regime, against one head that reads the regime's embedding
    FlowMatching    32 future steps of 0.05 ks of log rate at once, by a learned velocity field and 32 Heun steps
    Diffusion       the same steps by denoising: 100 cosine steps, sampled with 100 or 25
    DirectSurvival  the hazard of reaching the limit straight from the history, without any wear path

The two trajectory rivals see the same prefix and share the start wear and the reading error of the main model. No dense wear path is ever
observed: they learn from made-up tools whose paths are known and from paths that a fitted model imputes on its own training tools, which are
called imputed wherever they appear, and are then tuned on the readings alone. They answer for 1.6 ks and not beyond.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .bounds import note
from .dynamics import UNIT
from .splines import mlp
from .state import B, CONTEXT, HISTORY

STEPS, LENGTH = 32, 0.05  # future steps, ks each
DILATIONS = (1, 2, 4, 8, 4, 2)


class RateExperts(nn.Module):
    def __init__(self, regimes):
        super().__init__()
        self.experts = nn.ModuleList(mlp(B, 128, 1, last=0.3, bias=UNIT) for _ in range(regimes))

    def forward(self, b, k):
        every = torch.cat([f(b) for f in self.experts], -1)
        return torch.gather(every, -1, k[..., None])


def sinusoid(t, width=64):
    """Positions of a noise time in [0, 1]."""
    f = torch.exp(torch.arange(width // 2, dtype=torch.float32, device=t.device) * (-math.log(1e4) / (width // 2 - 1)))
    a = 1000 * t.float()[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv, self.tell, self.out = nn.Conv1d(width, 2 * width, 3, padding=dilation, dilation=dilation), nn.Linear(width, width), nn.Conv1d(width, width, 1)

    def forward(self, x, c):
        a, g = self.conv(x + self.tell(c)[..., None]).chunk(2, 1)
        return x + self.out(torch.tanh(a) * torch.sigmoid(g))


class Denoiser(nn.Module):
    """[B, 32] noisy path, [B] noise time, [B, condition] -> [B, 32]. Width 128, six blocks of kernel 3."""

    def __init__(self, condition, width=128):
        super().__init__()
        self.enter, self.time, self.tell = nn.Conv1d(2, width, 1), nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width)), nn.Sequential(nn.Linear(condition, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(ResidualBlock(width, d) for d in DILATIONS)
        self.leave = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, 1, 1))

    def forward(self, x, t, c):
        w = self.enter.weight.dtype
        place = torch.linspace(-1, 1, x.shape[-1], dtype=w, device=x.device).expand_as(x)  # the steps are not exchangeable
        h, e = self.enter(torch.stack([x.to(w), place], 1)), self.time(sinusoid(t).to(w)) + self.tell(c.to(w))
        for block in self.blocks:
            h = block(h, e)
        return self.leave(h)[:, 0]


class Trajectory(nn.Module):
    """Common part: standardised log rates in, wear out."""

    CONDITION = HISTORY + CONTEXT + 3  # context after the last reading, operating context, wear, wear squared, exposure

    def __init__(self, mean=math.log(75.0), sd=0.8):
        super().__init__()
        self.net = Denoiser(self.CONDITION)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("sd", torch.tensor(float(sd)))

    @staticmethod
    def condition(h, ctx, W, s):
        """[N, P, condition] from h [N, 128], ctx [N, 64], W [N, P] um, s [N, 1] ks."""
        N, P = W.shape
        a = W[..., None].float() / 100
        return torch.cat([h[:, None].expand(N, P, HISTORY).float(), ctx[:, None].expand(N, P, CONTEXT).float(), a, a ** 2, (s / 5).float()[:, None].expand(N, P, 1)], -1)

    def standard(self, rate):
        return (torch.log(rate).float() - self.mean) / self.sd

    def rates(self, x):
        return torch.exp(self.mean.double() + self.sd.double() * x.double())

    def wear(self, W, x, offsets):
        """Wear at offsets [K] ks: the positive rates are integrated first, reading errors are added by the caller afterwards."""
        r = self.rates(x)
        ends = torch.cat([torch.zeros_like(r[..., :1]), torch.cumsum(r * LENGTH, -1)], -1)
        t = torch.as_tensor(offsets, dtype=torch.float64, device=W.device) / LENGTH
        if bool((t > STEPS + 1e-9).any()):
            raise ValueError("a trajectory rival answers for 1.6 ks only")
        i = t.floor().long().clamp_max(STEPS - 1)
        return W[..., None] + ends[..., i] + (ends[..., i + 1] - ends[..., i]) * (t - i)


class FlowMatching(Trajectory):
    kind = "flow_matching"

    def loss(self, x, c, noise):
        """x [B, 32] standardised log rates, c [B, condition]."""
        e, t = noise.normal(x.shape).to(x.dtype), noise.uniform((len(x),)).to(x.dtype)
        path = (1 - t[:, None]) * e + t[:, None] * x
        return ((self.net(path, t, c) - (x - e)) ** 2).mean()

    def sample(self, c, noise, steps=32):
        """Differentiable samples, one per row of c."""
        x, h = noise.normal((len(c), STEPS)).to(c.dtype), 1 / steps
        for i in range(steps):
            t = torch.full((len(c),), i * h, device=c.device)
            a = self.net(x, t, c)
            b = self.net(x + h * a, t + h, c)
            x = x + h / 2 * (a + b)
        return x


class Diffusion(Trajectory):
    kind = "diffusion"
    TIMES = 100

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        t = torch.arange(self.TIMES + 1, dtype=torch.float64) / self.TIMES
        f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        beta = (1 - f[1:] / f[:-1]).clamp(0, 0.999)
        self.register_buffer("keep", torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - beta, 0)]))  # share of the signal after step t

    def loss(self, x, c, noise):
        t = (noise.uniform((len(x),)) * self.TIMES).long().clamp_max(self.TIMES - 1) + 1
        e, a = noise.normal(x.shape).to(x.dtype), self.keep[t][:, None].to(x.dtype)
        noisy = torch.sqrt(a) * x + torch.sqrt(1 - a) * e
        predicted, _ = self.denoise(noisy, t / self.TIMES, c, a)
        return ((predicted - e) ** 2).mean()

    def denoise(self, noisy, time, condition, keep):
        """Orthogonal parametrization of noise and clean log rates; train on noise MSE."""
        velocity = self.net(noisy, time, condition)
        signal, noise = torch.sqrt(keep), torch.sqrt(1 - keep)
        return noise * noisy + signal * velocity, signal * noisy - noise * velocity

    def sample(self, c, noise, steps=100):
        """Ancestral sampling over `steps` of the hundred noise levels."""
        x = noise.normal((len(c), STEPS)).to(c.dtype)
        levels = torch.linspace(self.TIMES, 0, steps + 1).round().long().tolist()
        for t, u in zip(levels, levels[1:]):
            a, b = self.keep[t], self.keep[u]
            _, clean = self.denoise(x.double(), torch.full((len(c),), t / self.TIMES, device=c.device), c, a)
            step = 1 - a / b
            mean = (torch.sqrt(b) * step * clean + torch.sqrt(a / b) * (1 - b) * x.double()) / (1 - a)
            x = (mean + (torch.sqrt((1 - b) / (1 - a) * step) * noise.normal(x.shape) if u else 0)).to(c.dtype)
        return x


class DirectSurvival(nn.Module):
    """Log hazard per ks at 24 knots from the history, joined by lines. It never sees a wear path; the present wear enters as its mean and spread."""

    def __init__(self, knots=24, horizon=15.0):
        super().__init__()
        self.net = mlp(HISTORY + CONTEXT + 3, 128, 64, knots, last=0.1, bias=-1.0)
        self.register_buffer("at", horizon * torch.linspace(0, 1, knots, dtype=torch.float64) ** 2)

    def forward(self, h, ctx, wear, sd, s, edges):
        """Survival [N, edge] at edges in ks."""
        return torch.exp(-self.hazard(h, ctx, wear, sd, s, edges))

    def hazard(self, h, ctx, wear, sd, s, edges):
        """Cumulative hazard [N, edge]: minus the log of the survival, without the way through a number that may round to zero."""
        c = torch.cat([h.float(), ctx.float(), torch.stack([wear / 100, sd / 20, s / 5], -1).float()], -1)
        log = self.net(c).double()
        t = torch.as_tensor(edges, dtype=torch.float64, device=h.device)
        fine = torch.linspace(0, float(t.max()), 4 * len(t) - 3, dtype=torch.float64, device=h.device)
        i = (torch.searchsorted(self.at, fine, right=True) - 1).clamp(0, len(self.at) - 2)
        u = (fine - self.at[i]) / (self.at[i + 1] - self.at[i])
        raw = log[:, i] * (1 - u) + log[:, i + 1] * u
        note("hazard of the direct model", (raw <= -12) | (raw >= 8))
        rate = torch.exp(raw.clamp(-12, 8))
        H = torch.cat([torch.zeros_like(rate[:, :1]), torch.cumsum((rate[:, 1:] + rate[:, :-1]) / 2 * fine.diff(), -1)], -1)
        j = torch.searchsorted(fine, t).clamp_max(len(fine) - 1)
        return H[:, j]
