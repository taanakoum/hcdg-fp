"""Small models and made-up release histories for the tests of V4. No number here is evidence about a tool."""

import torch

from wp12_research.process import Noise
from wp12_research.v4 import dynamics, emissions, filter as particles, history, posterior

FAMILIES = (0, 0, 1, 2, 2, 3, 3)
D = torch.float64


def dyn(law="jumps", seed=0, double=True, **design):
    torch.manual_seed(seed)
    d = dynamics.Dynamics(dynamics.Design(law=law, **design))
    return d.double() if double else d


def shake(module, size=0.3, seed=1):
    """Move every weight away from its first value, so that nothing holds only because a network starts near zero."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(size * p.abs().mean().clamp_min(0.05) * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return module


def released(N=2, G=5, S=1, seed=0, share=0.5, step=0.08, dtype=D, F=4, level=20.0):
    g = torch.Generator().manual_seed(seed)
    s = torch.cat([torch.zeros(N, 1, dtype=D), torch.cumsum(step * (0.75 + 0.5 * torch.rand(N, G, dtype=D, generator=g)), 1)], 1)
    there = torch.rand(N, G + 1, S, F * 4, generator=g) < share
    there[:, 0] = False
    y = level + 60 * s[:, :, None, None] + 10 * torch.randn(N, G + 1, S, F * 4, dtype=D, generator=g)
    view = torch.tensor([0, 2, 3, 5][:F]).expand(N, G + 1, S, F).clone()
    h = lambda *n: torch.randn(*n, 128, dtype=dtype, generator=g)
    hi = h(N, G + 1)
    return history.Released(s, torch.zeros(N, G + 1, 0, dtype=D), y, there, view, torch.ones(N, G + 1, S, dtype=torch.bool), h(N, G + 1, S), hi, hi[:, 1],
                            torch.zeros(N, G + 1, dtype=D), torch.zeros(N, G + 1, dtype=torch.bool))


def model(law="jumps", kind="mixture", tilt=False, seed=0, double=True, **design):
    d = dyn(law, seed, double, **design)
    e, q = emissions.Emission(kind, 7, FAMILIES), posterior.Proposal(d, tilt)
    return d, (e.double() if double else e), (q.double() if double else q)


def run(parts, tl, P=64, how=posterior.How(), noise=None, wanted=(), **settings):
    f = particles.Filter(*parts, particles.Settings(particles=P, how=how, **settings))
    return f.run(tl, noise or Noise(3), wanted=wanted)
