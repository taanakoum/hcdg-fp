"""Remaining life from sensor readings (D-105)."""

import numpy as np
import pytest
from test_step11_fleet import fit, simulated, small  # noqa: F401  (small is an automatic fixture)

from wp10_hcdg.numerics import student_t
from wp11_fleet import data, life, model


@pytest.fixture(autouse=True)
def limit(monkeypatch):
    monkeypatch.setitem(data.LIMIT_UM, "sim", 100.0)


def test_exact_evidence_gives_the_forecast_from_measured_wear(monkeypatch):
    monkeypatch.setattr(model, "NOISES", np.array([5.0]))
    model._load_table.cache_clear()
    rng = np.random.default_rng(0)
    tools = simulated(rng, 5)
    r, t = fit(tools[:4]), tools[4]
    s, y = t.exposure[:20], t.wear[:20]
    g = model.grid()
    e = np.stack([[student_t(w - g.wear, 5.0) for w in y]] * len(life.NODES))
    a, b = model.forecast(t, [r], s, y)[0], life.forecast(t, [r], s, [e])[0]
    for u, v in zip(a, b):
        assert all(u["quantiles"][q] == pytest.approx(v["quantiles"][q], rel=1e-6, abs=1e-9) for q in (0.05, 0.5, 0.95))


def test_no_evidence_and_flat_evidence_agree():
    rng = np.random.default_rng(1)
    tools = simulated(rng, 4)
    r, t = fit(tools[:3]), tools[3]
    flat = np.zeros((len(life.NODES), 6, len(model.grid().wear)))
    a, b = life.forecast(t, [r, r], t.exposure[:6], [None, flat])
    assert [u["quantiles"][0.5] for u in a] == pytest.approx([v["quantiles"][0.5] for v in b])


def readings(rng, tools, passes=40, slope=0.8, level=0.6, shift=0.1, noise=0.08):
    z, y, tool, dataset = [], [], [], []
    for d, n in tools.items():
        for i in range(n):
            w = np.exp(np.linspace(3, 4.8, passes))
            z.append(level + (0.3 if d == "old" else 0) + slope * np.log(w) + rng.normal(0, shift) + noise * rng.standard_t(5, passes))
            y.append(w)
            tool += [f"{d}/{i}"] * passes
            dataset += [d] * passes
    return np.concatenate(z), np.concatenate(y), np.array(tool), np.array(dataset)


def test_error_law_is_recovered_and_the_level_is_that_of_the_new_dataset():
    e = life.calibrate(*readings(np.random.default_rng(2), dict(old=30, new=30)), "new")
    assert e.slope == pytest.approx(0.8, abs=0.02) and e.level == pytest.approx(0.6, abs=0.1)
    assert e.scale == pytest.approx(0.08, abs=0.02) and e.shift_sd == pytest.approx(0.1, abs=0.03) and e.repeat < 0.1
    few = life.calibrate(*readings(np.random.default_rng(3), dict(old=30, new=1)), "new")
    assert few.shift_sd > 1.2 * e.shift_sd  # one labelled tool leaves the level uncertain


def test_error_law_listens_to_the_datasets_own_tools_when_told_to():
    """Other datasets with a ten times larger error per tool no longer hide that this dataset is read well (D-120)."""
    rng = np.random.default_rng(4)
    a, b = readings(rng, dict(old=30), shift=0.6, noise=0.2), readings(rng, dict(new=4), shift=0.06, noise=0.05)
    both = [np.concatenate(v) for v in zip(a, b)]
    pooled, weighted = life.calibrate(*both, "new"), life.calibrate(*both, "new", foreign=2.0)
    alone = life.calibrate(*b, "new")
    assert pooled.shift_sd > 0.5 and alone.shift_sd < 0.15
    assert alone.shift_sd < weighted.shift_sd < 0.8 * pooled.shift_sd and weighted.scale < pooled.scale
    assert life.calibrate(*both, "new", foreign=30.0).shift_sd == pytest.approx(pooled.shift_sd, rel=1e-9)
    assert life.calibrate(*both, "new", foreign=1e-6).shift_sd == pytest.approx(alone.shift_sd, rel=1e-3)


def test_evidence_points_at_the_wear_that_caused_the_reading():
    e = life.ReadingError(0.6, 0.8, 0.08, 0.1, 0.2, 4)
    wear = np.arange(0, 200, 2.0)
    z = [0.6 + 0.8 * np.log(60.0), np.nan]
    l = life.evidence(e, z, "sim", wear)
    assert wear[l[3, 0].argmax()] == pytest.approx(60, abs=2)  # middle scenario: no persistent error
    assert (l[:, 1] == 0).all()  # a missing reading says nothing


def test_later_readings_leave_earlier_forecasts_unchanged():
    rng = np.random.default_rng(4)
    tools = simulated(rng, 4)
    r, t = fit(tools[:3]), tools[3]
    err, g = life.ReadingError(0.0, 1.0, 0.1, 0.1, 0.3, 3), model.grid()
    z = np.log(np.maximum(t.wear[:8], 1))
    other = z.copy()
    other[5:] += 1.0
    a, b = (life.forecast(t, [r], t.exposure[:8], [life.evidence(err, v, "sim", g.wear)])[0] for v in (z, other))
    assert [u["quantiles"][0.5] for u in a[:5]] == [v["quantiles"][0.5] for v in b[:5]]
    assert a[7]["quantiles"][0.5] != b[7]["quantiles"][0.5]
