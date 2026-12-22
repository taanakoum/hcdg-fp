"""Step 6: forecasts without sensors, and from past inspections only."""

import json

import numpy as np
import pytest

from scripts import run_no_sensor
from wp10_hcdg import dynamics, train
from wp10_hcdg.dynamics import Process
from wp10_hcdg.numerics import student_t

PROCESS = Process(1.5, 0.4, 6.0)


@pytest.fixture(scope="module")
def engine():
    return train.Forecaster(PROCESS, spacing=1.0)


@pytest.fixture(scope="module")
def prior(engine):
    x = np.log(engine.grid.rate * dynamics.clock(dynamics.S_REF, 1.5))
    p = np.exp(-0.5 * ((x - np.log(90)) / 0.4) ** 2)[:, None] * np.exp(-0.5 * ((engine.grid.wear - 28) / 5) ** 2)
    return dynamics.Prior(p / p.sum(), 0.0)


def grades(engine, values):
    return {k: student_t(y - engine.grid.wear, 6.0)[None] for k, y in enumerate(values) if y is not None}


def same(a, b, upto=None):
    return all(np.array_equal(np.asarray(a[k])[:upto], np.asarray(b[k])[:upto]) for k in a)


def test_a_fully_masked_run_equals_exposure_only(engine, prior):
    tool = "nonastreda/T3"
    plain = engine(prior, tool)
    assert same(plain, engine(prior, tool, before={}, after={}))
    # flat evidence, such as a sensor that says nothing, changes nothing beyond rounding
    flat = {k: np.zeros((1, len(engine.grid.wear))) for k in range(10)}
    assert np.allclose(plain["survival"], engine(prior, tool, before=flat, after=flat)["survival"], atol=1e-12)


def test_an_inspection_is_scored_before_it_is_used(engine, prior):
    tool = "nonastreda/T5"
    y = train.series(tool)["grade"]
    changed = y[:12] + [300.0] + y[13:]
    a, b = (engine(prior, tool, after=grades(engine, v)) for v in (y, changed))
    assert same(a, b, 13)  # forecasts 0..12 were made before photo 12 was graded
    assert abs(a["mean"][13] - b["mean"][13]) > 10


def test_forecasts_depend_on_exposure_not_on_identity(engine, prior, monkeypatch):
    events, exposure = train.pass_ends("nonastreda/T3")
    before = engine(prior, "nonastreda/T3")
    monkeypatch.setattr(train, "pass_ends", lambda tool: (events, exposure))
    after = train.Forecaster(PROCESS, spacing=1.0)(prior, "another/tool")
    assert same(before, after)


def test_the_prior_never_uses_the_forecast_tool():
    """Changing the held-out tools' grades cannot matter: only fit tools' tables are read."""
    split = train.splits("inner")[0]
    seen = []
    original = train.grade_tables

    def spy(tool, c, scope):
        seen.append(tool)
        raise KeyError(tool) if tool not in split.fit else RuntimeError("enough")
    train.grade_tables = spy
    try:
        with pytest.raises(RuntimeError):
            train.fit_process.__wrapped__(split.fit, 1.0, "all passes")
    finally:
        train.grade_tables = original
    assert set(seen) <= set(split.fit) and split.predict not in split.fit


def test_selection_prefers_the_simpler_model_within_tolerance():
    order = ["simple", "medium", "complex"]
    assert train.select(dict(simple=4.04, medium=4.02, complex=4.0), order) == "simple"
    assert train.select(dict(simple=4.06, medium=4.04, complex=4.0), order) == "medium"
    assert train.select(dict(simple=4.2, medium=4.1, complex=4.0), order) == "complex"


def test_recorded_results_are_complete():
    r = json.loads(run_no_sensor.OUT.read_text(encoding="utf-8"))
    assert set(r["exposure"]["candidates"]) == set(run_no_sensor.CANDIDATES)
    assert all(len(v) == 90 for v in r["fits"].values())
    # measured wear must help a sound process model
    assert r["inspection"]["selected"]["log_score"] < r["exposure"]["selected"]["log_score"]
    assert r["inspection"]["selected"]["mae_median"] < r["wp09_inspection"]["mae_median"]
