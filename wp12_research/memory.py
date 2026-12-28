"""A learned memory of what a tool has been through. Extension of V3.1; the V3.1 process (C1, 2.2) is its control and is nested exactly.

    dM = rho (tanh f(M, W, v, C) - M) ds + sqrt(2 rho) U diag(g(M, C)) dB,   M in R^32, M = 0 for an unused tool
    log r = mu + gamma . C + u + v + m,   m = alpha tanh(h(M) - h(0)),   0 < alpha < 1

f has two residual blocks of width 128, U has rank 4, the relaxation times 1 / rho start spread from 0.1 to 4 ks. Two tools with the same wear
and the same present rate can so have different futures. M belongs to a particle: readings reach it only as evidence, through the rate it
causes and through what a reading shows of it (`recall` in conditional_innovations), each reading once. In a forecast it goes on by the same
law without any reading. h starts at zero, so before any fit the process is V3.1 to the last bit; its random numbers have a stream of their own.

What the coordinates mean is not known. Heat, chatter or a worn coating are guesses that need measurements of their own.

`Driven` is the rival: a neural controlled differential equation whose path is the time and the readings made before an interval. All
particles share it. A transition that depends on earlier readings and a density of the present reading given those are one coherent joint
law, so no reading counts twice; a present reading never drives the interval it is evidence for (appendix A, 3.3).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("sde", "forgetful", "cde")  # forgetful: as large, but a function of the present state alone
W_SCALE = 100.0
SLOWEST, FASTEST = 4.0, 0.1  # ks


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b, self.norm = nn.Linear(width, width), nn.Linear(width, width), nn.LayerNorm(width)

    def forward(self, x):
        return x + self.b(F.silu(self.a(self.norm(x))))


class Memory(nn.Module):
    driven = False

    def __init__(self, size=32, contexts=0, kind="sde", noisy=True, width=128, blocks=2, rank=4, dtype=torch.float32):
        super().__init__()
        self.size, self.columns, self.kind, self.noisy, self.contexts = size, size, kind, noisy and kind == "sde", contexts
        self.enter, self.leave = nn.Linear(size + 2 + contexts, width), nn.Linear(width, size)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(blocks)])
        self._common(size, dtype)
        if self.noisy:
            self.spread = nn.Linear(size + contexts, rank)
            self.across = nn.Parameter(torch.linalg.qr(torch.randn(size, rank))[0] * math.sqrt(size / rank))  # rows of length about one
            with torch.no_grad():
                self.spread.bias.fill_(math.log(math.expm1(0.15)))
        self.to(dtype)

    def _common(self, size, dtype):
        self.log_rho = nn.Parameter(-torch.linspace(math.log(FASTEST), math.log(SLOWEST), size))  # per ks
        self.register_buffer("first_rho", self.log_rho.detach().clone())
        self.tell, self.gain = nn.Linear(size, 32), nn.Linear(32, 1, bias=False)
        self.raw_alpha = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.gain.weight)

    def start(self, W):
        """(M, m) of an unused tool for every particle of W."""
        return torch.zeros(*W.shape, self.columns, dtype=self.log_rho.dtype, device=W.device), torch.zeros_like(W)

    def modulation(self, M):
        """m, bounded by alpha < 1 and exactly zero at M = 0."""
        M = M[..., :self.size]
        h = self.gain(F.silu(self.tell(M)) - F.silu(self.tell(torch.zeros_like(M[..., :1, :]))))[..., 0]
        return (torch.sigmoid(self.raw_alpha) * torch.tanh(h)).double()

    def _keep(self, d, M):
        return torch.exp(-torch.exp(self.log_rho) * d.to(M.dtype)[..., None])  # [N, 1, size]

    def move(self, x, d, noise, C=None):
        """M after a substep of length d [N, 1] > 0 from the state x at its left end, whose drift is frozen there."""
        M, w = x.M, self.log_rho.dtype
        more = [] if not self.contexts else [C[..., None, :].expand(*x.W.shape, self.contexts).to(w)]
        past = torch.zeros_like(M) if self.kind == "forgetful" else M
        goal = torch.tanh(self.leave(self.blocks(self.enter(torch.cat([past, (x.W / W_SCALE)[..., None].to(w), x.v[..., None].to(w), *more], -1)))))
        if self.kind == "forgetful":
            return goal
        keep = self._keep(d, M)
        out = keep * M + (1 - keep) * goal
        if self.noisy:
            e = noise.at(part="memory").normal((*x.W.shape, self.across.shape[1])).to(w)
            var = 1 - keep ** 2  # zero for a tool that does not move; the root has no finite derivative there, not even one that is multiplied by zero
            out = out + torch.where(var > 0, torch.sqrt(torch.where(var > 0, var, torch.ones_like(var))), torch.zeros_like(var)) * ((F.softplus(self.spread(torch.cat([M, *more], -1))) * e) @ self.across.T)
        return out

    def penalty(self):
        """A weak pull to no effect on the rate, to the first relaxation times and to small weights."""
        out = (self.gain.weight ** 2).sum() / (2 * 0.5 ** 2) + ((self.log_rho - self.first_rho) ** 2).sum() / (2 * 0.5 ** 2) + self.raw_alpha ** 2 / 2
        return (out + 1e-3 * sum((p ** 2).sum() for n, p in self.named_parameters() if n.endswith("weight") and not n.startswith(("gain", "blocks.0.norm", "blocks.1.norm")))).double()


class Driven(Memory):
    """dM = rho (tanh f(M) - M) ds + F(M) dX, X the latest reading of every source and coordinate, which jumps when a reading arrives.

    The columns of the state behind M are X itself, so that a stored state goes on by itself."""
    driven = True

    def __init__(self, size=32, sources=1, coordinates=4, width=128, blocks=2, scale=(20.0, 10.0, 15.0, 25.0), dtype=torch.float32):
        nn.Module.__init__(self)
        self.size, self.channels, self.kind, self.noisy, self.contexts = size, sources * coordinates, "cde", False, 0
        self.columns, self.coordinates = size + self.channels, coordinates
        self.enter, self.leave = nn.Linear(size, width), nn.Linear(width, size)
        self.blocks, self.field = nn.Sequential(*[Residual(width) for _ in range(blocks)]), nn.Linear(width, size * self.channels)
        self._common(size, dtype)
        self.register_buffer("scale", torch.tensor(scale))
        self.to(dtype)

    def move(self, x, d, noise, C=None):
        M, X = x.M[..., :1, :self.size], x.M[..., self.size:]  # the same for all particles of a row
        keep = self._keep(d, M)
        out = keep * M + (1 - keep) * torch.tanh(self.leave(self.blocks(self.enter(M))))
        return torch.cat([out.expand(*x.W.shape, self.size), X], -1)

    def hear(self, M, src, z, valid):
        """The state after the readings of one position in their order. src [N, R], z and valid [N, R, D]."""
        M, X, K = M[..., :1, :self.size], M[..., 0, self.size:].clone(), M.shape[-2]
        old, rows = X, torch.arange(len(X), device=X.device)
        X = X.unflatten(-1, (-1, self.coordinates)).clone()
        for r in range(src.shape[1]):
            X = X.index_put((rows, src[:, r]), torch.where(valid[:, r], (torch.nan_to_num(z[:, r]).to(X.dtype) / self.scale).clamp(-5, 5), X[rows, src[:, r]]))
        X = X.flatten(-2)
        dX = (X - old)[:, None]  # [N, 1, channels]
        F_ = torch.tanh(self.field(self.blocks(self.enter(M)))).unflatten(-1, (self.size, self.channels)) / math.sqrt(self.coordinates)
        out = M + (F_ @ dX[..., None])[..., 0]
        return torch.cat([out, X[:, None]], -1).expand(-1, K, -1)


def make(spec):
    if spec.memory_kind == "bridge":  # V3.2, see v4/memory.py
        from .v4.memory import BridgeMemory
        return BridgeMemory(spec.memory, spec.contexts)
    if spec.memory_kind not in KINDS:
        raise ValueError(f"unknown memory {spec.memory_kind!r}")
    return Driven(spec.memory, spec.sources) if spec.memory_kind == "cde" else Memory(spec.memory, spec.contexts, spec.memory_kind, spec.memory_noise)
