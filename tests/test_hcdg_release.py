"""Forecasts are frozen before outcomes are joined, and made without the test tool's labels (handbook sections 15, 22)."""

import json

import pytest

from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.heads import Spec

SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")


@pytest.fixture
def shown():
    yield
    train._HIDDEN.clear()
    for f in (train.series, train._end, train.head_rows, train._ridge, train.fit_head, train._life_ridge, train.fit_life):
        f.cache_clear()


def test_unsealed_predictions_cannot_be_scored(tmp_path):
    (tmp_path / "fold-0.json").write_text("{}")
    with pytest.raises(PermissionError, match="only after"):
        ev.sealed(tmp_path)


def test_a_seal_is_final_and_notices_changes(tmp_path):
    (tmp_path / "fold-0.json").write_text(json.dumps(dict(mean=[1.0])))
    ev.seal(tmp_path, commit="abc")
    assert ev.sealed(tmp_path) == {"fold-0.json": dict(mean=[1.0])}
    with pytest.raises(PermissionError, match="already"):
        ev.seal(tmp_path)
    (tmp_path / "fold-0.json").write_text(json.dumps(dict(mean=[2.0])))
    with pytest.raises(ValueError, match="changed"):
        ev.sealed(tmp_path)
    (tmp_path / "fold-0.json").write_text(json.dumps(dict(mean=[1.0])))
    (tmp_path / "fold-1.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        ev.sealed(tmp_path)


def test_fits_and_proxies_do_not_need_the_hidden_labels(shown):
    head, life = Spec("chip+work", (("chip_work", 0),), 2.0), Spec("force", (("force_abs", 0),))
    before = train.fit_head(head, SPLIT.fit), train.fit_life(life, SPLIT.fit)
    z = before[0].proxies(train.head_rows(head, SPLIT.predict)[0]), before[1].readings(SPLIT.predict)[0]
    train.hide(SPLIT.predict)
    after = train.fit_head(head, SPLIT.fit), train.fit_life(life, SPLIT.fit)
    assert after[0].calibration == before[0].calibration and after[1] == before[1]
    assert (after[0].proxies(train.head_rows(head, SPLIT.predict)[0]) == z[0]).all()
    assert (after[1].readings(SPLIT.predict)[0] == z[1]).all()


def test_hidden_labels_are_out_of_reach(shown):
    train.hide(SPLIT.predict)
    assert set(train.series(SPLIT.predict)["grade"]) == {None}
    with pytest.raises(PermissionError, match="hidden"):
        train._end(Spec("force", ()), SPLIT.predict)
