"""Small synthetic studies and networks for the tests. SYNTHETIC: nothing here says anything about a machine."""

import math

import torch

from wp13_evidence import common, encoders, gains, optim, registry, study, synthetic, train

SIZE = dict(dim=32, heads=4, layers=2, expansion=64, native_signal="multiscale", dropout=0.0)
DIMS = dict(signal=32, image=588, text=64)
ENCODERS = "configs/research/b/encoder_registry.yaml"


def readers():
    import pathlib
    r = registry.encoder_registry(pathlib.Path(__file__).resolve().parents[4] / ENCODERS)
    return dict(signal=encoders.Reader(r["multiscale"]), image=encoders.Reader(r["patches"]), text=encoders.Reader(r["words"]))


class World:
    def __init__(self, name="task", assets=6, passes=8, held=1, validation=1, seed=17, awkward=True, tasks=None):
        self.cohort = synthetic.cohort(name, seed, assets, passes, awkward)
        a = self.cohort.assets
        self.scope = common.splits.FitScope("development", a[:len(a) - held], a[len(a) - held:])
        self.readers, self.tasks = readers(), tasks
        self.study = study.Study({"synthetic": self.cohort}, self.scope, self.readers, tasks, validation=self.scope.fit[len(self.scope.fit) - validation:] if validation else ())

    def plain(self, epochs=1, seed=17, size=None, **more):
        return train.plain(self.study, DIMS, optim.Schedule(epochs=epochs), seed, size=dict(SIZE, **(size or {})), **more)[0]


def evidence(q=5, g=3, d=32, r=4, seed=0):
    """Random inputs of the utility networks"""
    k = torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(*s, generator=k)
    ok = torch.ones(q, dtype=torch.bool)
    return gains.Evidence(n(q, g, d), torch.tensor([math.nan, 300.0, 600.0], dtype=torch.float64)[:g], n(q, 3, d), torch.ones(q, 3, dtype=torch.bool), n(q, 8, d), n(q, 3, 16), n(q, 3, 2), n(q, r, d),
                          torch.ones(q, r, dtype=torch.bool), n(q, r, 2), torch.zeros(q, 3, 3 + r, dtype=torch.bool), n(q, 24), ok[:, None].expand(-1, 12), ok[:, None].expand(-1, 6))
