"""What a few assets of a new domain change. A code of 32 numbers is inferred from the support assets, steers the graph through a hypernetwork and adds a
local correction to the law of the gain. Without support the code comes from the prior and the correction is exactly zero.
"""

import torch
from torch import nn

from .evidence_graph import precise

SIZE = 32


class Code:
    """Posterior over the code. count: support assets behind it; 0 means the prior."""

    def __init__(self, mean, log_sd, count):
        self.mean, self.log_sd, self.count = mean, log_sd, int(count)

    def draws(self, n, generator=None, noise=None):
        """[n, 32]; noise [n, 32] to replay the same innovations"""
        e = torch.randn(n, SIZE, generator=generator).to(self.mean) if noise is None else noise.to(self.mean)
        return self.mean + torch.exp(self.log_sd) * e

    def kl(self):
        """KL to the standard normal prior in nats"""
        return 0.5 * (self.mean.double() ** 2 + torch.exp(2 * self.log_sd.double()) - 1 - 2 * self.log_sd.double()).sum()


class Domain(nn.Module):
    def __init__(self, dim, context=24, router=True, graph=True, settings=True):
        """router, graph: does the network have one that reads the code? What nobody reads is not built. settings False: a control that knows no operating condition"""
        super().__init__()
        self.settings = settings
        self.context = nn.Linear(context, 64)
        self.asset = nn.Sequential(nn.LayerNorm(dim + 64), nn.Linear(dim + 64, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU())
        self.posterior = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2 * SIZE))
        self.hyper = nn.Sequential(nn.Linear(SIZE, 128), nn.GELU(), nn.Linear(128, 2 * dim)) if graph else None
        if graph:
            nn.init.zeros_(self.hyper[-1].weight)
            nn.init.zeros_(self.hyper[-1].bias)
        self.register_buffer("origin", torch.zeros(SIZE))
        self.enter = nn.Parameter(torch.zeros(SIZE)) if router else None  # how much of the code the router reads: nothing at the start, so that a code changes no forecast before it has learned to

    def prior(self):
        return Code(self.origin, torch.zeros_like(self.origin), 0)

    @precise
    def infer(self, history, context):
        """history [A, d]: mean legal representation of every support asset, context [A, 24]. An empty support is the prior."""
        if not len(history):
            return self.prior()
        x = self.asset(torch.cat([history, self.context(context if self.settings else torch.zeros_like(context))], -1)).mean(0)
        m, s = self.posterior(x).chunk(2, -1)
        return Code(m, s.clamp(-6, 2), len(history))

    @precise
    def film(self, code):
        """(scale, shift) [d] after the normalization of the graph; the identity at the start"""
        a, b = self.hyper(code).chunk(2, -1)
        return 1 + 0.1 * torch.tanh(a), 0.1 * torch.tanh(b)


class Local(nn.Module):
    """[128 utility features, 32 code] -> 64 -> correction of the raw parameters, times a gate that knows the support. Zero support is an exact zero."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128 + SIZE, 64), nn.GELU(), nn.Linear(64, width))
        self.gate = nn.Linear(SIZE + 1, 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @precise
    def forward(self, z, code, count):
        if not count:
            return None
        g = torch.sigmoid(self.gate(torch.cat([code, code.new_tensor([float(count)]).log1p()])))
        return (g * self.net(torch.cat([z, code.expand(*z.shape[:-1], -1)], -1))).double()


def choose(rows):
    """Borrow or not: the lower loss on the *support validation* assets wins, ties go to the shared model. rows {"shared": loss, "local": loss}. The target test
    never enters, and a missing local model means shared."""
    local = rows.get("local")
    return "local" if local is not None and local < rows["shared"] else "shared"
