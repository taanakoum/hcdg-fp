"""Memory of what a tool has been through (V4, II.2).

`GenerativeMemory` is the 32-wide memory of every particle in V4: dm = tanh(net(b)) - softplus(d) m, with or without a bounded noise of rank
four. It is driven by the state alone; no reading and no future signal enters it.

`BridgeMemory` is V3.2: the complete OU and Gamma process of V3.1 with a memory of its own kind. It has the interface of `wp12_research.memory`
and is run by the V3.1 code, so that nothing but the memory differs from the control.

`CDEHistory` is the causal neural controlled differential equation that may replace the graph summary h+ in the proposal. It reads the
released history as a piecewise rectilinear path, time before content. It never enters the generative law.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..process import NumericsError
from .bounds import bounded
from .splines import mlp
from .state import B, HISTORY, M

RANK = 4


class GenerativeMemory(nn.Module):
    KINDS = ("none", "deterministic", "stochastic")

    def __init__(self, kind="stochastic"):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"unknown memory {kind!r}")
        self.kind = kind
        if kind != "none":
            self.drift, self.decay = mlp(B, 128, 128, M, last=0.3), nn.Parameter(torch.zeros(M))
        if kind == "stochastic":
            self.spread = mlp(B, 128, M * RANK, last=0.3)

    @property
    def innovations(self):
        return RANK if self.kind == "stochastic" else 0

    def forward(self, b, m, bound=1.0):
        """(derivative [N, P, 32] per ks, diffusion [N, P, 32, 4] or None)."""
        if self.kind == "none":
            return torch.zeros_like(m), None
        f = bound * torch.tanh(self.drift(b)) - F.softplus(self.decay) * m
        return f, None if self.kind != "stochastic" else 0.5 * bound * torch.tanh(self.spread(b)).unflatten(-1, (M, RANK)) / math.sqrt(RANK)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x):
        return x + self.b(F.silu(self.a(x)))


class BridgeMemory(nn.Module):
    """V3.2: m' = m + f(m, W, v, C) d + G(m, W, v, C) sqrt(d) xi with 32 x 4 diffusion, by Euler-Maruyama from the left state, and
    log rate + alpha tanh(g(m)), alpha = 2 sigmoid(a), a = -2 at the start. `alpha=0` is the V3.1 process to the last bit."""
    driven = False
    kind = "bridge"

    def __init__(self, size=M, contexts=0, width=128, rank=RANK, fixed_alpha=None, dtype=torch.float32):
        super().__init__()
        self.size = self.columns = size
        self.contexts, self.rank, self.fixed_alpha, self.noisy = contexts, rank, fixed_alpha, True
        self.enter, self.blocks = nn.Linear(size + 2 + contexts, width), nn.Sequential(Block(width), Block(width))
        self.drift, self.spread = nn.Linear(width, size), nn.Linear(width, size * rank)
        self.g = mlp(size, 64, 1)
        self.raw_alpha = nn.Parameter(torch.tensor(-2.0))
        self.to(dtype)

    @property
    def alpha(self):
        return 2 * torch.sigmoid(self.raw_alpha) if self.fixed_alpha is None else torch.as_tensor(float(self.fixed_alpha), dtype=self.raw_alpha.dtype, device=self.raw_alpha.device)

    def start(self, W):
        m = torch.zeros(*W.shape, self.size, dtype=self.raw_alpha.dtype, device=W.device)
        return m, self.modulation(m)

    def modulation(self, m):
        """Bounded log-rate effect; fixed_alpha=0 exactly recovers V3.1."""
        g = self.g(m)
        return (self.alpha * torch.tanh(g[..., 0])).double()

    def move(self, x, d, noise, C=None):
        """x: wp12_research.process.State at the left end; d [N, 1] ks."""
        w = self.raw_alpha.dtype
        more = [] if not self.contexts else [C[..., None, :].expand(*x.W.shape, self.contexts).to(w)]
        h = self.blocks(self.enter(torch.cat([x.M, (x.W / 100.0)[..., None].to(w), x.v[..., None].to(w), *more], -1)))
        f = bounded(self.drift(h), 1, "drift of the bridge memory") - x.M  # bounded, and pulled back at a rate of one per ks
        G = 0.5 * torch.tanh(self.spread(h)).unflatten(-1, (self.size, self.rank)) / math.sqrt(self.rank)
        xi = noise.at(part="memory").normal((*x.W.shape, self.rank)).to(w)
        d = d.to(w)[..., None]
        return x.M + f * d + torch.sqrt(d) * (G @ xi[..., None])[..., 0]

    def penalty(self):
        """Weak: a small effect on the rate and small weights."""
        return ((self.raw_alpha + 2) ** 2 / 8 + 1e-3 * sum((p ** 2).sum() for n, p in self.named_parameters() if n.endswith("weight"))).double()


class CDEHistory(nn.Module):
    """dH = F(H) dX, H in R^128, F: 128-128-4352 = 128 x 34, X = 32 channels of the released content, elapsed exposure, release time.

    The control is piecewise rectilinear: before a release the two clocks advance with the content held, then the content jumps to its new value
    at fixed clocks. Each of the two linear pieces takes four RK4 substeps. Nothing after the cutoff is touched, and an outage simply holds
    the last visible content while the clocks go on.
    """
    CHANNELS = 32
    SUBSTEPS = 4

    def __init__(self, substeps=SUBSTEPS):
        super().__init__()
        self.substeps = substeps
        self.squeeze = nn.Linear(HISTORY, self.CHANNELS)
        self.field = nn.Sequential(nn.Linear(HISTORY, 128), nn.SiLU(), nn.Linear(128, HISTORY * (self.CHANNELS + 2)))
        self.first, self.leave = nn.Parameter(torch.zeros(HISTORY)), nn.Linear(HISTORY, HISTORY)
        with torch.no_grad():
            self.field[-1].weight.mul_(0.1)

    def slope(self, H, dX):
        F_ = bounded(self.field(H), 1, "field of the neural CDE").unflatten(-1, (HISTORY, self.CHANNELS + 2)) / math.sqrt(self.CHANNELS + 2)
        return (F_ @ dX[..., None])[..., 0]

    def piece(self, H, dX):
        """H at the end of one linear piece of the control."""
        h = 1 / self.substeps
        for _ in range(self.substeps):
            a = self.slope(H, dX)
            b = self.slope(H + h / 2 * a, dX)
            c = self.slope(H + h / 2 * b, dX)
            H = H + h / 6 * (a + 2 * b + 2 * c + self.slope(H + h * c, dX))
        return H

    def forward(self, h, there, s, release):
        """h [N, G, 128]: content of every release group; there [N, G]; s, release [N, G]: exposure (ks) and release time (any increasing clock)
        of every group. Returns [N, G, 128]: the state after group g, which depends on groups up to g alone."""
        if bool((s.diff(dim=1) < -1e-12).any()) or bool((release.diff(dim=1) < -1e-12).any()):
            raise NumericsError("the control path of the history runs backwards")
        w = self.first.dtype
        x, H, out = self.squeeze(h.to(w)), self.first.expand(len(h), HISTORY), []
        clocks = torch.stack([s, release], -1).to(w)
        X, c = torch.zeros_like(x[:, 0]), torch.zeros_like(clocks[:, 0])
        still = torch.zeros_like(X)
        for g in range(h.shape[1]):
            H = self.piece(H, torch.cat([still, clocks[:, g] - c], -1))  # time first
            c = clocks[:, g]
            new = torch.where(there[:, g, None], x[:, g], X)  # then content, held where nothing came
            H = self.piece(H, torch.cat([new - X, torch.zeros_like(c)], -1))
            X = new
            out.append(self.leave(H))
        return torch.stack(out, 1)
