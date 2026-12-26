"""Records, units and checks of the shared layer."""

import dataclasses

import numpy as np
import pytest

from p14_common.contracts import (Acquisition, Asset, ContractError, Feature, Interval, Link, Outcome, Prediction, Quality, Record, Release, TaskSupport,
                                  Unsupported, canonical, check_records, convert, digest)
from p14_common.synthetic import cohort

A = Asset("d", "d/t")


def raw(e="d/t/1/force", **more):
    base = dict(event_id=e, asset=A, modality="force", view="raw", origin=Interval(0, 1), pass_id="1", covered_pass_ids=("1",), roots=(e,), payload_digest="x")
    return Acquisition(**base | more)


def test_units_convert_exactly_or_not_at_all():
    assert convert(2500.0, "cutting_s", "cutting_ks") == 2.5
    assert convert(2.0, "cutting_min", "cutting_s") == 120.0
    assert Interval(60, 120).to("cutting_min") == Interval(1.0, 2.0, "cutting_min")
    for bad in ("sensor_megasamples", "passes"):
        with pytest.raises(Unsupported, match="calibration"):
            convert(1.0, bad, "cutting_s")
    assert convert(3.0, "passes", "passes") == 3.0
    with pytest.raises(Unsupported, match="unknown_unit"):
        convert(1.0, "furlong", "cutting_s")


@pytest.mark.parametrize("make, what", [
    (lambda: Interval(2, 1), "impossible interval"), (lambda: Interval(0, float("nan")), "impossible interval"), (lambda: Interval(0, 1, "days"), "unknown exposure"),
    (lambda: raw(view="guess"), "unknown view"), (lambda: raw(roots=("other",)), "own only root"), (lambda: raw(payload_digest=None), "no payload digest"),
    (lambda: raw(acquired_at=3.0), "go together"), (lambda: raw(covered_pass_ids=("2",)), "covered passes"), (lambda: raw(supersedes="d/t/1/force"), "replaces itself"),
    (lambda: Quality(clipped_share=1.2), "not a share"), (lambda: Link("a", "b", "friend"), "unknown role"), (lambda: Asset("", "x"), "without dataset"),
    (lambda: Outcome("q", A, "raw_wear", 1.0, "mm"), "stored in um"), (lambda: Outcome("q", A, "wishes", 1.0, None), "unknown outcome"),
    (lambda: Outcome("q", A, "raw_wear", None, "um"), "needs a value"), (lambda: Outcome("q", A, "latent_crossing", None, "cutting_s", 5.0, 5.0, "interval"), "lower < upper"),
    (lambda: Outcome("q", A, "latent_crossing", None, "cutting_s", 5.0, 6.0, "right_censored"), "no upper"), (lambda: TaskSupport("onset", False), "without a reason"),
    (lambda: Record(raw(acquired_at=5.0, wall_unit="s"), Release("d/t/1/force", 1, available_at=4.0)), "before it was recorded")])
def test_broken_records_are_refused(make, what):
    with pytest.raises(ContractError, match=what):
        make()


def test_records_cannot_be_changed():
    a = raw()
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.pass_id = "2"
    f = Feature(("e",), "x", np.ones(3), np.array([True, True, False]), "um", "t", None)
    with pytest.raises(ValueError):
        f.values[0] = 2
    p = prediction()
    with pytest.raises(TypeError):
        p.point["mean"] = 0.0


def prediction(**more):
    return Prediction(**dict(query_id="q", asset=A, cutoff_order=0, exposure=1.0, unit="cutting_s", model_digest="m", config_digest="c", scope="s", seed=1, scenario="natural",
                             point=dict(mean=1.0), support=(), lineage=None) | more)


def test_an_unsupported_quantity_is_null_with_a_reason_and_never_a_number():
    with pytest.raises(ContractError, match="null without a reason"):
        prediction(point=dict(onset=None))
    assert prediction(point=dict(onset=None), support=(TaskSupport("onset", False, "no_annotation"),)).point["onset"] is None
    with pytest.raises(ContractError, match="not finite"):
        prediction(point=dict(mean=float("inf")))
    with pytest.raises(ContractError, match="not finite"):
        prediction(arrays=dict(survival=[1.0, np.nan]))


def test_a_valid_value_must_be_finite_and_masks_must_fit():
    with pytest.raises(ContractError, match="not finite"):
        Feature(("e",), "x", np.array([np.nan]), np.array([True]), None, "t", None)
    Feature(("e",), "x", np.array([np.nan]), np.array([False]), None, "t", None)
    with pytest.raises(ContractError, match="mask"):
        Feature(("e",), "x", np.ones(2), np.ones(3, bool), None, "t", None)


def test_digests_depend_on_content_only():
    assert digest(dict(b=1, a=(2, 3))) == digest(dict(a=[2, 3], b=1)) != digest(dict(a=[3, 2], b=1))
    with pytest.raises(ContractError):
        canonical(dict(x=float("nan")))


@pytest.mark.parametrize("effect", ["null", "positive"])
def test_the_fixture_is_sound_and_reproducible(effect):
    c = cohort(effect)
    assert check_records(c.records, c.links) == []
    assert c.digest == cohort(effect).digest != cohort(effect, seed=43).digest


def test_checks_across_records():
    c = cohort(tools=1)
    r, k = list(c.records), list(c.links)
    assert "duplicate" in check_records([*r, r[0]], k)[0]
    assert "orphan" in check_records(r, [*k, Link(r[1].event_id, "nobody", "content")])[0]
    foreign = cohort(tools=2)
    other = [v for v in foreign.records if v.acquisition.asset.name.endswith("S2")][5]
    assert any("another asset" in p for p in check_records(foreign.records, [*foreign.links, Link(r[3].event_id, other.event_id, "content")]))
    late = [dataclasses.replace(v, release=dataclasses.replace(v.release, order=0)) if v.event_id.endswith("P9/force") else v for v in r]
    assert any("describes exposure" in p for p in check_records(late, k))
