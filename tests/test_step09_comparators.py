"""Direct regression and alarms (D-040, D-041)."""

import numpy as np

from scripts.run_combinations import INPUTS
from wp10_hcdg import eval as ev
from wp10_hcdg import train

SPLIT = next(s for s in train.splits("inner") if s.predict == "nonastreda/T8")


def test_direct_regression_uses_fit_labels_and_delivered_photos_only(monkeypatch):
    rows, series = train.head_rows, train.series
    base = train.direct(SPLIT, INPUTS)

    def other_labels(changed):
        return lambda t: dict(series(t), endpoint_s=9999.0, grade=[1.0] * len(series(t)["grade"])) if t == changed else series(t)
    end = train._end

    def change(tool):
        train.head_rows.cache_clear(), train._life_ridge.cache_clear()
        monkeypatch.setattr(train, "series", other_labels(tool))
        monkeypatch.setattr(train, "_end", lambda spec, t: 9.999 if t == tool else end(spec, t))
    change(SPLIT.predict)
    assert train.direct(SPLIT, INPUTS)["mean"] == base["mean"]
    change(SPLIT.fit[0])
    assert train.direct(SPLIT, INPUTS)["mean"] != base["mean"]  # the check above can fail
    monkeypatch.setattr(train, "series", series), monkeypatch.setattr(train, "_end", end)
    train.head_rows.cache_clear(), train._life_ridge.cache_clear()

    def changed(spec, tool, store=None):
        blocks, *rest = rows(spec, tool, store)
        return [np.where((np.arange(len(b)) >= 20)[:, None] & (tool == SPLIT.predict), b + 9, b) for b in blocks], *rest
    monkeypatch.setattr(train, "head_rows", changed)
    train._life_ridge.cache_clear()
    after = train.direct(SPLIT, INPUTS)
    # the photo of pass 21 (index 20) arrives after that pass's forecast
    assert after["mean"][:21] == base["mean"][:21] and after["mean"][21] != base["mean"][21]
    train._life_ridge.cache_clear()


def test_first_alert_decides():
    events, y = ["a", "b", "c", "d"], {"a": 2000.0, "b": 1000.0, "c": 500.0}
    assert ev.alarm(events, [0.1, 0.2, 0.9, 1.0], y, 0.5) == dict(missed=False, lead_s=500.0, premature=False)
    assert ev.alarm(events, [0.1, 0.6, 0.2, 1.0], y, 0.5) == dict(missed=False, lead_s=1000.0, premature=True)
    assert ev.alarm(events, [0.1, 0.2, 0.3, 1.0], y, 0.5)["missed"]  # an alert after crossing is a miss


def test_risk_reads_the_survival_curve():
    s = np.linspace(1, 0, len(ev.BIN_EDGES))[None]
    np.testing.assert_allclose(ev.risk(dict(survival=s), 300), 1 - s[:, 5])
