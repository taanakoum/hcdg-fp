import pytest
import torch


@pytest.fixture(scope="session")
def small():
    """Synthetic study of six assets and a builder of small networks. SYNTHETIC: nothing here says anything about a machine."""
    from b_small import DIMS, World

    from wp13_evidence.v5 import model
    w = World("task")
    facts = model.Registry(w.study.supervision.fits, w.scope.digest)

    class Small:
        world, study, cohort, registry = w, w.study, w.cohort, facts

        @staticmethod
        def net(seed=17, stir=0.0, **more):
            """stir: noise on every tensor, so that parts that start at zero take part as well"""
            size = dict(arm="test", dims=DIMS, dim=32, heads=4, layers=2, expansion=64, native_signal="multiscale", dropout=0.0, expert_dropout=0.0, draws=(1, 1))
            net = model.build_model(dict(size, **more), facts, seed=seed)
            if stir:
                g = torch.Generator().manual_seed(seed)
                with torch.no_grad():
                    for p in net.parameters():
                        p += stir * torch.randn(p.shape, generator=g)
            return net

        @staticmethod
        def pack(numbers=None, asset=0, double=False):
            b = w.study.pack(w.study.reveals(w.cohort.assets[asset], numbers))
            return b.to("cpu", torch.float64) if double else b
    return Small
