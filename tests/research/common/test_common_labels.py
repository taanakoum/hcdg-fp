"""Splits, the wall around labels, and seals."""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from p14_common.api import encode_visible, predict, score, seal, training_targets, visible_prefix
from p14_common.artifacts import ArrayCache, cache_key, load_checkpoint, open_seal, save_checkpoint
from p14_common.contracts import ContractError, HiddenAccess, Prediction, Unsupported
from p14_common.labels import LabelRegistry, OutcomeStore, Sentinel, inference
from p14_common.manifests import RunRow, stream
from p14_common.replay import queries
from p14_common.splits import FitScope, asset, limit, split_manifest, support_draws
from p14_common.synthetic import REGISTRY, cohort
from p14_common.testing import CONFIG, Reference, event_protocol, fit, forecasts, path_protocol

ROOT = Path(__file__).resolve().parents[3]
C = cohort("positive")
A = C.assets
SCOPE = FitScope("inner", A[:4], (A[4],), (A[5],), 0)
ROW = RunRow("common", "fixture", CONFIG, {}, 17)


def ids(a):
    return [q.query_id for q in queries(C.records, a)]


# splits

def test_a_scope_cannot_leak():
    for bad in (dict(fit=A[:2], predict=(A[1],)), dict(fit=A[:2], predict=(A[2],), sealed=(A[0],)), dict(fit=(), predict=(A[0],)), dict(fit=(A[0], A[0]), predict=(A[1],))):
        with pytest.raises(ContractError):
            FitScope("inner", **bad)
    with pytest.raises(ContractError, match="unknown role"):
        FitScope("test", A[:2], (A[3],))


def test_nested_fits_stay_inside_the_training_assets():
    for s in SCOPE.nested():
        assert set(s.fit) | set(s.predict) == set(SCOPE.fit) and not set(s.fit) & set(s.predict)
        assert set(s.sealed) == {A[4], A[5]}
    assert len({s.digest for s in SCOPE.nested()}) == 4
    with pytest.raises(ContractError, match="not a training asset"):
        limit(SCOPE, [A[0], A[4]])


def test_the_split_manifest_finds_shared_payloads_and_missing_assets():
    m = split_manifest([SCOPE], C.records)
    assert m["splits"][0]["predict_events"] == sum(r.acquisition.asset == A[4] for r in C.records)
    copy = [dataclasses.replace(r, acquisition=dataclasses.replace(r.acquisition, payload_digest=next(v.acquisition.payload_digest for v in C.records if v.event_id == f"{A[0].name}/P5/force")))
            if r.event_id == f"{A[4].name}/P5/force" else r for r in C.records]
    with pytest.raises(ContractError, match="both sides"):
        split_manifest([SCOPE], copy)
    with pytest.raises(ContractError, match="no events"):
        split_manifest([FitScope("inner", (asset("d/x"),), (A[0],))], C.records)


def test_support_draws_keep_the_evaluation_assets_apart():
    rows = support_draws(A, (0, 1, 2, 8), 3, np.random.default_rng(0), evaluation=A[4:])
    assert all(not set(r["assets"]) & set(A[4:]) for r in rows if r["supported"])
    assert {r["size"]: r["supported"] for r in rows} == {0: True, 1: True, 2: True, 8: False}
    for d in range(3):
        one, two = (next(r["assets"] for r in rows if r["draw"] == d and r["size"] == n) for n in (1, 2))
        assert two[:1] == one


# labels

def test_training_targets_stay_in_scope():
    labels = LabelRegistry(C.load)
    t = training_targets(SCOPE, ids(A[0]), labels)
    assert t.scope == SCOPE.digest and set(t.assets) == {A[0]} and np.isfinite(t.value).all()
    for a in (A[4], A[5]):
        with pytest.raises(HiddenAccess, match="outside the training scope"):
            training_targets(SCOPE, ids(a), labels)
    with pytest.raises(ContractError, match="twice"):
        training_targets(SCOPE, ids(A[0])[:1] * 2, labels)
    assert {o.asset for o in labels.outcomes(SCOPE, "raw_wear")} == set(SCOPE.fit)


def test_an_unsupported_label_is_an_error_and_not_an_empty_set():
    with pytest.raises(HiddenAccess, match="unlabelled"):
        training_targets(SCOPE, ids(A[0]), LabelRegistry(C.load), kind="independent_onset")


def test_labels_cannot_be_read_while_a_forecast_is_made():
    labels = LabelRegistry(C.load)

    class Peeking(Reference):
        def forecast(self, prefix, scenario, rng):
            training_targets(self.scope, ids(A[0]), labels)
    model = fit(C, SCOPE, True)
    spy = Peeking(**{f.name: getattr(model, f.name) for f in dataclasses.fields(model)})
    p = visible_prefix(C.records, C.links, queries(C.records, A[4])[5], None, REGISTRY)
    with pytest.raises(HiddenAccess, match="while a forecast"):
        predict(p, spy, "natural", stream(1))
    predict(p, model, "natural", stream(1))
    with inference(), pytest.raises(HiddenAccess):
        labels.outcomes(SCOPE, "raw_wear")
    labels.outcomes(SCOPE, "raw_wear")  # open again afterwards


def test_a_predictor_runs_with_a_sentinel_in_place_of_every_outcome():
    s = Sentinel()
    for touch in (lambda: s.wear, lambda: s["x"], lambda: list(s), lambda: len(s)):
        with pytest.raises(HiddenAccess):
            touch()
    blind = dataclasses.replace(C, outcomes=s, truth=s)
    model = fit(C, SCOPE, True)
    q = queries(blind.records, A[4])[6]
    a, b = (predict(visible_prefix(c.records, c.links, q, None, REGISTRY), model, "natural", stream(1)) for c in (blind, C))
    assert dict(a.point) == dict(b.point)


def test_changed_future_labels_change_no_forecast():
    other = {k: tuple(dataclasses.replace(o, value=o.value + 100) if o.value is not None and o.asset == A[4] else o for o in v) for k, v in C.outcomes.items()}
    a, b = ([predict(visible_prefix(C.records, C.links, q, None, REGISTRY), fit(c, SCOPE, True), "natural", stream(1, q=q.query_id)) for q in queries(C.records, A[4])]
            for c in (C, dataclasses.replace(C, outcomes=other)))
    assert all(np.array_equal(x.arrays["survival"], y.arrays["survival"]) for x, y in zip(a, b))


def test_a_model_may_not_forecast_its_training_asset_or_take_anything_but_a_prefix():
    model = fit(C, SCOPE, True)
    with pytest.raises(ContractError, match="training asset"):
        predict(visible_prefix(C.records, C.links, queries(C.records, A[0])[3], None, REGISTRY), model, "natural", stream(1))
    with pytest.raises(ContractError, match="visible prefix"):
        predict(C.outcomes, model, "natural", stream(1))


def test_encoding_uses_visible_payloads_only():
    class Mean:
        revision = "mean-1"

        def encode(self, record, payload, references):
            v = np.array([np.mean(payload)])
            return v, np.ones(1, bool)

    class Registry:
        encoders = dict(force=Mean(), tool_photo=Mean())
        payloads = {k: (v if k.startswith(A[4].name) and int(k.split("/P")[1].split("/")[0]) <= 5 else Sentinel()) for k, v in C.payloads.items()}
    q = queries(C.records, A[4])
    f = encode_visible(visible_prefix(C.records, C.links, q[4], None, REGISTRY), None, Registry)
    assert set(f) == {f"{A[4].name}/P{k}/{m}" for k, m in ((1, "photo"), (2, "photo"), (3, "photo"), (4, "photo"), (2, "force"), (4, "force"), (5, "force"))}
    del Registry.encoders["force"]
    with pytest.raises(ContractError, match="no encoder"):
        encode_visible(visible_prefix(C.records, C.links, q[4], None, REGISTRY), None, Registry)


# seals

@pytest.fixture(scope="module")
def sealed(tmp_path_factory):
    return seal(forecasts(C, True), ROW, tmp_path_factory.mktemp("seal") / "a")


def test_outcomes_open_only_for_a_seal_and_only_as_granted(sealed):
    store = OutcomeStore(C.load, A)
    with pytest.raises(HiddenAccess, match="sealed"):
        store.open(object(), "raw_wear", "")
    with pytest.raises(HiddenAccess, match="no permission"):
        score(sealed, OutcomeStore(C.load, A[:3]), path_protocol())
    with pytest.raises(PermissionError, match="not sealed"):
        open_seal(sealed.parent)


def test_a_seal_is_final(sealed, tmp_path):
    with pytest.raises(PermissionError, match="never replaced"):
        seal(forecasts(C, True), ROW, sealed)
    s = open_seal(sealed)
    assert s.manifest["run_id"] == ROW.run_id and len(s.predictions) == sum(len(ids(a)) for a in A)
    import shutil
    for name in ("predictions.jsonl", "arrays.parquet", "manifest.json", "SEAL.json"):
        copy = tmp_path / name
        shutil.copytree(sealed, copy)
        data = bytearray((copy / name).read_bytes())
        data[len(data) // 2] ^= 1
        (copy / name).write_bytes(bytes(data))
        with pytest.raises((ContractError, json.JSONDecodeError, UnicodeDecodeError)):
            open_seal(copy)


def test_the_same_forecast_twice_or_nothing_cannot_be_sealed(tmp_path):
    f = forecasts(C, False)[:2]
    with pytest.raises(ContractError, match="twice"):
        seal([f[0], f[0]], ROW, tmp_path / "x")
    with pytest.raises(ContractError, match="nothing"):
        seal([], ROW, tmp_path / "x")
    assert not list(tmp_path.iterdir())


def test_a_missing_forecast_is_an_error_and_a_failed_one_stays_in_the_denominator(sealed, tmp_path):
    f, store = forecasts(C, True), OutcomeStore(C.load, A)
    with pytest.raises(ContractError, match="no forecast"):
        score(seal(f[1:], ROW, tmp_path / "short"), store, path_protocol())

    class Failing(Reference):
        def forecast(self, prefix, scenario, rng):
            raise Unsupported("no_support")
    m = fit(C, SCOPE, True)
    bad = predict(visible_prefix(C.records, C.links, queries(C.records, A[4])[5], None, REGISTRY),
                  Failing(**{k.name: getattr(m, k.name) for k in dataclasses.fields(m)}), "natural", stream(1))
    assert isinstance(bad, Prediction) and bad.failed == "no_support" and bad.point == {}
    r = score(seal([bad if p.query_id == bad.query_id else p for p in f], ROW, tmp_path / "failed"), store, path_protocol())
    e = r["summary"]["energy"]
    assert r["failed"] == 1 and e["mean"] is None and e["per_asset"][A[4].key] is None and e["per_asset"][A[0].key] is not None and e["mean_of_succeeded"] > 0


def test_a_second_process_scores_the_same(sealed):
    here = score(sealed, OutcomeStore(C.load, A), event_protocol())["summary"]
    code = ("import json,sys\nfrom p14_common.artifacts import score\nfrom p14_common.labels import OutcomeStore\nfrom p14_common.synthetic import cohort\n"
            "from p14_common.testing import event_protocol\nc=cohort('positive')\n"
            "print(json.dumps(score(sys.argv[1],OutcomeStore(c.load,c.assets),event_protocol())['summary']))")
    out = subprocess.run([sys.executable, "-B", "-c", code, str(sealed)], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == json.loads(json.dumps(here))


# caches and checkpoints

def test_cache_keys_need_every_field_and_damage_is_noticed(tmp_path):
    base = dict(partition="d", fit_scope=SCOPE.digest, data="x", revision="1", encoder="e", cutoff="q", source_mask="m", preprocessing="p")
    k = cache_key(**base)
    assert all(cache_key(**base | {f: "other"}) != k for f in base)
    with pytest.raises(ContractError):
        cache_key(**{f: v for f, v in base.items() if f != "cutoff"})
    cache, calls = ArrayCache(tmp_path), []
    make = lambda: calls.append(1) or dict(a=np.arange(3))
    assert np.array_equal(cache.get(k, make)["a"], cache.get(k, make)["a"]) and len(calls) == 1
    path = next(tmp_path.rglob("*.npz"))
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ContractError, match="damaged"):
        cache.get(k, make)


def test_checkpoints_are_immutable_and_checked(tmp_path):
    about = dict(scope=SCOPE.digest, config_digest="c", code="abc", schema="1")
    d = save_checkpoint(tmp_path / "c", dict(weights=b"123"), about)
    assert load_checkpoint(tmp_path / "c", dict(scope=SCOPE.digest))[2] == d
    with pytest.raises(PermissionError):
        save_checkpoint(tmp_path / "c", dict(weights=b"123"), about)
    with pytest.raises(ContractError, match="expected"):
        load_checkpoint(tmp_path / "c", dict(scope="another"))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "none")
    (tmp_path / "c/weights").write_bytes(b"124")
    with pytest.raises(ContractError, match="damaged"):
        load_checkpoint(tmp_path / "c")
