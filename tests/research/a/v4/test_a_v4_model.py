"""The registry (I.1): what may be built, what may be resumed, what may be taken over from another version, and nothing in silence."""

import copy
import dataclasses

import pytest
import torch
from p14_common.contracts import ContractError
from wp12_research.v4 import model as md


def test_the_factory_refuses_what_is_incomplete_or_foreign(small):
    s, fit = small.config.arm("a43"), small.up.registry(small.store)
    import numpy as np
    expected = np.median([np.quantile(v[v > 0], 0.9) for v in small.up.data.grades])
    assert fit.scales.wear == pytest.approx(expected)
    build = lambda s=s, fit=fit, features=small.up.data.reader_digest, scope=small.scope.digest: md.build_model(s, fit, features, scope)
    assert build().count()["dynamics"]["trainable"] > 0
    for bad, says in ((dict(s=None), "version"), (dict(s=dict(s, version="3.1")), "version"), (dict(s={k: v for k, v in s.items() if k != "posterior"}), "posterior"), (dict(fit=None), "training tools"),
                      (dict(fit=dataclasses.replace(fit, units=dict(fit.units, wear="mm"))), "units"), (dict(features="0" * 64), "verified"), (dict(scope="0" * 64), "other tools")):
        with pytest.raises(ContractError, match=says):
            build(**bad)
    with pytest.raises(ContractError):
        small.config.arm("a44")


def test_a_resume_is_strict_and_a_part_of_a_checkpoint_is_none(small):
    m, _ = small.make()
    kept = md.content(m, "a43", "joint", 17, torch.optim.AdamW(m.parameters(), 1e-3))
    other, _ = small.make(seed=18)
    assert not torch.equal(next(iter(other.dynamics.parameters())), next(iter(m.dynamics.parameters())))
    md.restore(other, kept, "a43", "joint")
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in other.state_dict().items())
    first = next(iter(kept["state"]))
    for change, says in ((dict(arm="a41"), "arm"), (dict(version="3"), "version"), (dict(stage="proposal"), "stage"), (dict(settings="x"), "settings"), (dict(units={}), "units"),
                         (dict(state={k: v for k, v in kept["state"].items() if k != first}), "partial"), (dict(state=dict(kept["state"], more=torch.zeros(1))), "partial"), (dict(state=dict(kept["state"], **{first: torch.zeros(3, 3, 3)})), "partial")):
        with pytest.raises(ContractError, match=says):
            md.restore(copy.deepcopy(m), dict(kept, **change), "a43", "joint")
    with pytest.raises(ContractError, match="registry"):
        md.restore(copy.deepcopy(m), dict(kept, registry=dataclasses.replace(kept["registry"], scope="another")), "a43", "joint")
    with pytest.raises(ContractError, match="optimiser"):
        md.restore(copy.deepcopy(m), dict(kept, optimizer=None), "a43", "joint", torch.optim.AdamW(m.parameters(), 1e-3))


def test_a_warm_start_takes_the_named_tensors_only_and_reports_all_of_them(small):
    m, _ = small.make()
    graph = {n.removeprefix("history.encoder."): torch.full_like(v, 0.5) if v.is_floating_point() else v for n, v in m.state_dict().items() if n.startswith("history.encoder.")}
    before = {k: v.clone() for k, v in m.state_dict().items()}
    old = dict(graph, unrelated=torch.ones(4), source=graph["source.weight"]) if "source" not in graph and "source.weight" in graph else dict(graph, unrelated=torch.ones(4))
    seen = [a.key for a in small.scope.fit]
    report = md.warm_start(m, old, md.GRAPH, seen)
    took = {c["target"] for c in report["copied"]}
    now = m.state_dict()
    assert took and all(k.startswith("history.encoder.") for k in took) and all(torch.equal(now[k], before[k]) for k in now if k not in took) and report["untouched"] == len(now) - len(took)
    wrong = {k: torch.zeros(2, 2, 2) for k in graph}
    with pytest.raises(ContractError, match="nothing was copied"):
        md.warm_start(copy.deepcopy(m), wrong, md.GRAPH, seen)
    with pytest.raises(ContractError, match="may not have seen"):
        md.warm_start(copy.deepcopy(m), old, md.GRAPH, [*seen, small.scope.predict[0].key])
