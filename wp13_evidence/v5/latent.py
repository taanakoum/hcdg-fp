"""Stochastic evidence: what a source says is a normal law over 64 coordinates instead of a point (arm `v5-latent`).

The posterior reads source, history and query; the prior only history and query, so their distance is what the source adds. An absent source has no draw:
its place stays zero and its divergence is not counted.
"""

import torch
from torch import nn

SIZE, LOW, HIGH = 64, -6.0, 2.0


class Evidence(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.posterior = nn.Sequential(nn.LayerNorm(3 * dim), nn.Linear(3 * dim, 256), nn.GELU(), nn.Linear(256, 2 * SIZE))
        self.prior = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, 256), nn.GELU(), nn.Linear(256, 2 * SIZE))
        self.back = nn.Linear(SIZE, dim, bias=False)

    @staticmethod
    def _parts(y):
        m, s = y.chunk(2, -1)
        return m, s.clamp(LOW, HIGH)

    def forward(self, source, history, q, there, noise=None):
        """source, history, q [..., d], there [...] -> (source with its draw [..., d], KL in nats [...], statistics). noise None: the mean (deterministic control)."""
        m, s = self._parts(self.posterior(torch.cat([source, history, q], -1)))
        m0, s0 = self._parts(self.prior(torch.cat([history, q], -1)))
        z = m if noise is None else m + torch.exp(s) * noise
        kl = (s0 - s + 0.5 * (torch.exp(2 * (s - s0)) + (m - m0) ** 2 * torch.exp(-2 * s0) - 1)).double()
        on = there.to(z.dtype)
        active = (kl * there[..., None]).flatten(0, -2).sum(0) / there.sum().clamp(min=1)  # nats per coordinate; near zero everywhere means collapse
        return source + self.back(z) * on[..., None], kl.sum(-1) * there, dict(active=active.detach(), sd=torch.exp(s).detach())


def ramp(epoch, whole=1e-3, epochs=10):
    """Weight of the divergence: from 0 to 0.001 over ten epochs"""
    return whole * min(max(epoch, 0) / epochs, 1.0)


def collapse(active, least=0.01):
    """Share of the coordinates that carry less than `least` nats"""
    return float((active < least).double().mean())
