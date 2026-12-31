"""What the tests of the plan stand on: the arms that the campaign itself builds, and the names of the demands that a test proves.

Rules of this folder (docs/research/a/plan/README.md). An expected value is typed from the wording of the plan, with its line, never copied from
the code. A formula is written out again here. The object under test comes from configs/research/a/v4/full.yaml, never from a default.
"""

import functools
from pathlib import Path

import torch
from torch import nn

from wp12_research.v4 import config, model, state

ROOT = Path(__file__).resolve().parents[4]
FULL = ROOT / "configs/research/a/v4/full.yaml"
D = torch.float64
# numbers as a training scope would give them; none is one or zero, so that a scale that is forgotten shows
SCALES = state.Scales(wear=130.0, rate=70.0, kappa=3.0, jump=6.0, start=17.0)


def proves(*ids):
    """Names the demands (docs/research/a/plan/demands.csv) that this test is evidence for. The gate reads the names from the source."""
    def mark(f):
        f.demands = ids
        return f
    return mark


@functools.lru_cache(maxsize=1)
def campaign():
    return config.read(FULL)


def registry(**more):
    return model.FitRegistry(**(dict(dataset="nonastreda", scope="scope", assets=("T1", "T2"), features="readings", store="store", width=134, scales=SCALES) | more))


def built(arm, moved=0.3, **more):
    """The network of one arm of the campaign in double precision. moved: every weight is pushed away from its start, so that nothing holds only
    because a new network is close to zero."""
    m = model.build_model(campaign().arm(arm), registry(**more), dtype=D)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(moved * p.abs().mean().clamp_min(0.05) * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return m.eval()


def widths(net):
    """[inputs, width, ..., outputs] of a chain of linear layers."""
    layers = [m for m in net.modules() if isinstance(m, nn.Linear)]
    assert all(a.out_features == b.in_features for a, b in zip(layers, layers[1:]))
    return [layers[0].in_features, *(m.out_features for m in layers)]


def silu_between(net):
    """SiLU after every hidden layer and nothing after the last linear one."""
    kinds = [type(m) for m in net.modules() if not list(m.children())]
    n = kinds.count(nn.Linear)
    return kinds == [nn.Linear, nn.SiLU] * (n - 1) + [nn.Linear]


def particles(m, N=2, P=5, seed=3, regimes=4):
    g = torch.Generator().manual_seed(seed)
    r = lambda *n: torch.randn(*n, dtype=D, generator=g)
    x = state.Latent(20 + 60 * torch.rand(N, P, 1, dtype=D, generator=g), r(N, P, 64), 0.5 * r(N, P, 32), r(N, P, 16), torch.randint(0, regimes, (N, P), generator=g))
    return x, r(N, 64)
