"""Plan II.8, Detection: "Keep the validation false-alarm budget, event misses and bounded alert delay." """
import copy
import json

import numpy as np
import pytest

from wp13_evidence import common, evaluate
from wp13_evidence.v5 import alerts, report


@pytest.fixture(scope="module")
def run(small, tmp_path_factory):
    """(sealed forecasts of the held-out asset, signals of a validation asset, world) of an untrained network"""
    w, net = small.world, small.net(stir=0.05).eval()
    row = common.manifests.RunRow("b", "predict", "config", common.contracts.plain(w.scope), 17, code="x")
    f = evaluate.Frozen(net, w.study, w.scope, 17, "model", "config", w.scope.predict[0])
    sealed = common.artifacts.open_seal(common.seal(evaluate.forecast_asset(f), row, tmp_path_factory.mktemp("alerts") / "seal"))
    study = copy.copy(w.study)
    study.validation = w.scope.fit[:2]
    return sealed, alerts.watch(net, study, w.scope, 17, "model", "config"), type("W", (), dict(cohorts={"synthetic": w.cohort}))


def signals(watched, value):
    """The same looks with signals of our own"""
    a = {k: dict(r, status=[value(k, i, len(r["query"])) for i in range(len(r["query"]))]) for k, r in watched["assets"].items()}
    return dict(assets=a, digest=common.contracts.digest(a))


def test_signals_of_the_validation_assets_and_nothing_else(run, small):
    _, watched, _ = run
    assert set(watched["assets"]) == {a.key for a in small.world.scope.fit[:2]}
    for r in watched["assets"].values():
        assert len(r["query"]) == len(r["seconds"]) == len(r["status"]) == len(r["onset"]) and np.isfinite(r["onset"]).all() and r["seconds"] == sorted(r["seconds"])
    json.dumps(watched)


def test_every_episode_has_an_alarm_a_miss_or_a_delay(run, small):
    sealed, watched, world = run
    rows = alerts.judge(world, sealed, small.world.scope, watched)
    assert {r["signal"] for r in rows} == {"status", "onset"} and all(r["status"] == "scored" and r["budget"] == 0.1 and r["asset"] == small.world.scope.predict[0].key for r in rows)
    for r in rows:
        assert not (r["missed"] and r["alarm"] is not None) and (r["delay_low"] is None) == (r["delay_high"] is None)
        if r["delay_low"] is not None:
            assert r["delay_low"] <= r["delay_high"], "the delay of an interval is an interval"
    done = alerts.table([dict(r, arm="v5") for r in rows])
    assert {r["signal"] for r in done} == {"status", "onset"} and all(r["assets"] == 1 and "false_per_hour" in r and "missed" in r for r in done)


def test_the_threshold_comes_from_the_validation_assets_and_keeps_their_budget(run, small):
    sealed, watched, world = run
    low, high = (alerts.judge(world, sealed, small.world.scope, signals(watched, lambda k, i, n, v=v: v)) for v in (-50.0, 50.0))
    at = lambda rows: next(r["threshold"] for r in rows if r["signal"] == "status")
    # signals that never move give a false alarm at once, whatever they are, so only silence keeps one alarm in ten hours
    assert at(low) == at(high) == float("inf") and all(r["alarm"] is None for r in low + high if r["signal"] == "status")
    late = alerts.judge(world, sealed, small.world.scope, signals(watched, lambda k, i, n: 5.0 if i == n - 1 else -5.0))
    assert at(late) < float("inf")


def test_a_changed_signal_is_refused_and_a_recording_gets_a_reason(run, small):
    sealed, watched, world = run
    bad = copy.deepcopy(watched)
    next(iter(bad["assets"].values()))["status"][0] += 1
    with pytest.raises(common.contracts.ContractError, match="changed"):
        alerts.judge(world, sealed, small.world.scope, bad)
    none = dict(assets={}, digest=common.contracts.digest({}))
    assert [r["reason"] for r in alerts.judge(world, sealed, small.world.scope, none)] == ["no_validation_asset_for_a_threshold"]
    scope = type("S", (), dict(predict=[type("A", (), dict(dataset="nonastreda", key="nonastreda/T1"))]))
    rows = alerts.judge(type("W", (), dict(cohorts={"nonastreda": None})), sealed, scope, none)
    assert rows == [dict(dataset="nonastreda", status="unsupported", reason="no_independent_onset_annotation")]
    assert alerts.table(rows * 3) == [dict(dataset="nonastreda", signal="", arm="", reason="no_independent_onset_annotation")]


def test_an_arm_that_did_not_run_is_not_called_silent():
    gains = [dict(arm="v5", task="life.d", log_score=1.0, horizon=0, source="all")]
    say = lambda rows: {r["control"]: r["verdict"] for r in report.hypotheses(rows, gains, []) if r["id"] == "V5-H3"}
    assert say([]) == {"v5-gaussian": "the control was not scored", "v5-mse": "the control was not scored"}
    ran = dict(control="v5-mse", candidate="v5", scenario="natural", primary=False)
    assert say([ran])["v5-mse"] == "the control makes no such prediction"
