"""The tests of V4 share small models (v4_kit.py) and one small fit."""

from types import SimpleNamespace

import pytest


@pytest.fixture(scope="session")
def small(tmp_path_factory):
    """Five made-up training tools read by a fitted ridge reader of V3.1, and what a stage of V4 needs beside them. Fixture, no evidence about a tool."""
    from wp12_research import fixture, run, train
    from wp12_research.v4 import config, pipeline
    from wp12_research.v4.model import build_model
    from wp12_research.v4.tools import Errors, real
    from wp12_research.v4.training import Trainer
    records, scope, store, labels, _ = fixture.setting("positive", tools=6)
    c = config.read("configs/research/a/v4/full.yaml")
    c.losses.update(updates=2, paths=12, event_paths=6, reference_batches=1, reference_particles=24, tools=2, landmarks=2, particles=dict(first=12, last=12))
    c.folds.update(monitor=1)
    c.full["filter"] = dict(particles=48, threshold=0.5)
    root = tmp_path_factory.mktemp("v4")
    v31 = run.settings(run.read_config("configs/research/a/fixture.yaml"))
    v31["reader"]["groups"] = 1  # a round without one of the five tools has four; the ridge reader needs three to choose its penalty
    up = pipeline.upstream(scope, v31, 17, train.Stages(root, "x"), "synthetic", store, labels, records.records, records.links, lambda m: None)
    tools, d = real(up.data, up.process, 17), up.data
    about = dict(baseline=d.baseline, scaler=d.scaler, width=d.scale, sigma=d.sigma, limit=d.limit, source=(Errors.of(tools, d.baseline), up.process))

    def make(arm="a43", seed=17):
        s = c.arm(arm)
        return build_model(s, up.registry(store), d.reader_digest, scope.digest, seed), s

    def trainer(arm="a43", seed=17):
        model, s = make(arm, seed)
        out = Trainer(model, tools, s, seed, **about)
        out.train = list(range(len(tools.events)))
        return out
    return SimpleNamespace(config=c, scope=scope, store=store, labels=labels, records=records, root=root, v31=v31, up=up, tools=tools, about=about, make=make, trainer=trainer)


SHORT = dict(synthetic=1, observation=1, proposal=1, joint=1, imputed=1, tuned=1, survival=2, updates=2)


@pytest.fixture(scope="session")
def fitted(small):
    """fitted(arm): the arm after one epoch of every stage, and what a forecast of the sixth tool needs. Each arm is fitted once."""
    from p14_common.replay import queries, visible_prefix
    from p14_common.synthetic import REGISTRY
    from wp12_research import train
    from wp12_research.v4 import pipeline
    done, asset = {}, small.scope.predict[0]
    mine = [r for r in small.records.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    link, asked = [k for k in small.records.links if k.child in own], queries(mine, asset)

    def of(arm="a43"):
        if arm not in done:
            f = pipeline.fit_arm(small.config, arm, small.scope, 17, train.Stages(small.root, "x"), small.v31, "synthetic", small.store, small.labels, small.records.records, small.records.links, epochs=SHORT, log=lambda m: None)
            done[arm] = SimpleNamespace(fitted=f, asked=asked, records=mine, prefix=lambda q, change=None: visible_prefix(mine, link, q, change, REGISTRY))
        return done[arm]
    return of
