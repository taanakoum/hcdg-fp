"""Heads that lose a photo source, augmented training and the neural heads (handbook I.7 and I.8)."""

from dataclasses import replace

import numpy as np
import pytest

from wp10_hcdg import features, heads, train
from wp10_hcdg.heads import Spec

JOINT = Spec("joint", (("chip_work", 0), ("chip_photo", 8)), 2.0)
SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")
TOOL = SPLIT.predict


def disturb(blocks, places):
    return [b + 1e3 * sum(np.isin(np.arange(b.shape[1]), np.arange(b.shape[1])[p]) for i, p in places if i == k)
            for k, b in enumerate(blocks)]


@pytest.mark.parametrize("lost", ["chip_photo", "work_photo"])
def test_a_masked_head_ignores_the_lost_photo(lost, monkeypatch):
    places = features.places(JOINT.sources)
    masked = replace(JOINT, masked=(lost,))
    model = train._ridge(masked, SPLIT.fit, "all passes")
    before = model.predict(train.head_rows(masked, TOOL)[0], 1.0)
    natural = train.head_rows(JOINT, TOOL)[0]
    assert not np.array_equal(model.predict(natural, 1.0), before, equal_nan=True)  # the photo matters when present
    changed = heads.remove(disturb(natural, places[lost]), places[lost])
    np.testing.assert_array_equal(model.predict(changed, 1.0), before)


def test_every_photo_of_a_head_can_be_removed():
    assert features.places(JOINT.sources) == {"chip_photo": [(0, slice(0, 4)), (1, slice(None))],
                                              "work_photo": [(0, slice(4, 7))]}


def test_the_training_mix_keeps_its_shares():
    blocks, _, grade, _, _ = train.head_rows(JOINT, SPLIT.fit[0])
    use = np.isfinite(grade)
    blocks, y = [b[use] for b in blocks], grade[use]
    out, target, tools, share = heads.augment(blocks, JOINT, y, np.array(["a"] * len(y)), features.places(JOINT.sources))
    n = len(y)
    np.testing.assert_allclose([share[i * n:(i + 1) * n].sum() for i in range(4)], [0.75, 0.10, 0.10, 0.05])
    np.testing.assert_array_equal(target, np.tile(y, 4))
    np.testing.assert_array_equal(out[1][:n], blocks[1])
    assert np.isnan(out[1][n:2 * n]).all() and np.isnan(out[0][2 * n:3 * n, 4:]).all()
    assert np.isfinite(out[0][2 * n:3 * n, :4]).any()


@pytest.mark.parametrize("model", ["network", "adapter"])
def test_neural_heads_repeat_and_never_read_the_forecast_tool(model, monkeypatch, tmp_path):
    monkeypatch.setattr(heads, "STEPS", (3, 6))
    monkeypatch.setattr(train, "NEURAL", tmp_path)
    spec, fit = replace(JOINT, model=model), SPLIT.fit[:3]
    asked, original = [], train.head_rows
    monkeypatch.setattr(train, "head_rows", lambda s, t, store=None: asked.append(t) or original(s, t, store))
    x = original(spec, TOOL)[0]
    a, b = (train._regression(spec, fit, "all passes").predict(x, 6) for _ in range(2))
    assert set(asked) == set(fit)
    np.testing.assert_array_equal(a, b)
    train._ridge.cache_clear()
    first = train._ridge(spec, fit, "all passes")
    train._ridge.cache_clear()
    stored = train._ridge(spec, fit, "all passes")
    np.testing.assert_array_equal(stored.predict(x, 6), first.predict(x, 6))
    train._ridge(spec, fit[:2], "all passes")
    train._ridge(replace(spec, seed=1), fit, "all passes")
    train._ridge(spec, fit, "before the limit")
    assert len(list(tmp_path.iterdir())) == 4  # tools, seed and rows are part of the name
    train._ridge.cache_clear()


def test_corrupted_photos_start_after_pass_10():
    clean, _, _, _, _ = train.head_rows(JOINT, TOOL)
    bad, _, _, _, _ = train.head_rows(JOINT, TOOL, train.source.ROOT / "data/corrupted")
    for a, b in zip(clean, bad):
        np.testing.assert_array_equal(a[:10], b[:10])
        assert (np.nanmax(abs(a[10:] - b[10:]), axis=1) > 0).all()


def test_one_missing_photo_does_not_switch_off_the_whole_source():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 50)) + 3 * rng.normal(size=(30, 1))
    gap = x.copy()
    gap[0] = np.nan
    part = heads.Components(gap, 2)
    assert np.isfinite(part.basis).all() and abs(part(x[1:])).max() > 1
    np.testing.assert_allclose(part(gap)[0], 0)  # the missing photo counts as the average one
    np.testing.assert_allclose(part.basis, heads.Components(gap[1:], 2).basis)
