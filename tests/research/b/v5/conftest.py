import pytest
import torch


@pytest.fixture(scope="session")
def small():
    """Synthetic study of six assets and a builder of small networks. SYNTHETIC: nothing here says anything about a machine."""
    from b_small import DIMS, World

    from wp13_evidence.v5 import model
    w = World("task")
    facts = model.Registry(w.study.supervision.fits, w.scope.digest)
    arms = ("test",)  # no registered arm: what a test builds is not a comparison

    class Small:
        world, study, cohort, registry = w, w.study, w.cohort, facts

        @staticmethod
        def net(seed=17, stir=0.0, **more):
            """stir: noise on every tensor, so that parts that start at zero take part as well"""
            size = dict(arm="test", dims=DIMS, dim=32, heads=4, layers=2, expansion=64, native_signal="multiscale", dropout=0.0, expert_dropout=0.0, draws=(1, 1))
            net = model.build_model(dict(size, **more), facts, arms, seed=seed)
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


@pytest.fixture(scope="session")
def shards(small, tmp_path_factory):
    """Two families, two populations: every training asset has two teachers that never saw it"""
    from b_small import DIMS, SIZE

    from wp13_evidence import optim, teacher, train
    from wp13_evidence import study as studies
    from wp13_evidence.v5 import teachers
    folder, out, w = tmp_path_factory.mktemp("v5 shards"), [], small.world
    for family in teachers.FAMILIES:
        for k, scope in enumerate(teacher.folds(w.scope, 1, 2)):
            s = studies.Study({"synthetic": w.cohort}, scope, w.readers)
            net = train.plain(s, DIMS, optim.Schedule(epochs=1, steps=1), 17, size=dict(SIZE, fusion=family))[0]
            found = [f for a in scope.predict for f in teacher.forecast(net, s, a, 17, (0, 1))]
            about = dict(parent=w.scope.digest, fit=[a.key for a in scope.fit], excluded=[a.key for a in scope.predict], checkpoint=f"{family}{k}", seed=17, family=family, code="x", config="y")
            out.append(teacher.read_shard(teacher.write_shard(folder / f"{family}{k}", found, about, net.fits)))
    return out


@pytest.fixture(scope="session")
def facts(small):
    from wp13_evidence.v5 import train
    return train.facts_of(small.study, small.world.readers)


@pytest.fixture(scope="session")
def table(small, shards, facts):
    from wp13_evidence.v5 import teachers
    return teachers.join(shards, small.study.supervision, {"synthetic": small.net().plan("synthetic").asks}, facts, 17, small.world.scope.digest, drawn=3)
