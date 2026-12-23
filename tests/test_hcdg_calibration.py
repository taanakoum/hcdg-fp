"""Observation heads, their inputs and their calibration (handbook I.4, 5.1, 5.5)."""

import re

import numpy as np
import pytest

from wp10_hcdg import calibration, features, heads, train
from wp10_hcdg.adapters import hmm
from wp10_hcdg.heads import Spec

WORK = Spec("chip+work", (("chip_work", 0),))
SPLIT = train.splits("inner")[0]


def passes(tool):
    return [e.rsplit("/", 1)[0] for e in train.pass_ends(tool)[0]]


def simulated(seed=0, tools=9, n=45, slope=0.7, scale=8.0, tool_sd=6.0, repeat=0.5):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(tools):
        y = np.linspace(30, 110, n) + rng.normal(size=n)
        e = np.zeros(n)
        for k in range(n):
            e[k] = repeat * (e[k - 1] if k else 0) + np.sqrt(1 - repeat ** 2) * scale * rng.normal()
        out += [(15 + slope * a + tool_sd * b + c, a, f"tool{t}", k)
                for k, (a, b, c) in enumerate(zip(y, np.full(n, rng.normal()), e))]
    return map(list, zip(*out))


def test_calibration_recovers_a_known_sensor():
    c = calibration.fit(*simulated(), nu=200.0)
    assert c.slope == pytest.approx(0.7, abs=0.06)
    assert c.scale == pytest.approx(8, rel=0.2)
    assert 3 < c.tool_sd < 10
    assert c.repeat == pytest.approx(0.5, abs=0.15)
    assert c.power == pytest.approx((1 - c.repeat) / (1 + c.repeat))


def test_errors_that_repeat_carry_less_weight():
    z, y, t, o = simulated(repeat=0.8)
    c = calibration.fit(z, y, t, o)
    free = calibration.fit(z, y, t, o, discount=False)
    assert free.power == 1 and c.power < 0.35
    wear = np.arange(0, 200, 1.0)
    assert np.allclose(c.loglik(60.0, wear), c.power * free.loglik(60.0, wear))


def test_unit_structures_recover_unit_differences():
    rng = np.random.default_rng(3)
    z, y, t, o, u = [], [], [], [], []
    for tool in range(9):
        own = rng.normal(size=4) * 7
        for k in range(48):
            wear = 30 + 1.7 * k
            z.append(wear + own[k % 4] + rng.normal() * 3)
            y.append(wear), t.append(f"tool{tool}"), o.append(k), u.append("1234"[k % 4])
    c = calibration.fit(z, y, t, o, u, "unit_offset")
    assert c.unit_sd == pytest.approx(7, rel=0.35) and c.scale < 5
    table = c.loglik(70.0, np.arange(0, 200, 1.0), unit=2)
    assert table.shape == (calibration.UNIT_SCENARIOS, 1, 200) and len(c.weights) == calibration.UNIT_SCENARIOS
    assert calibration.fit(z, y, t, o, u, "single").unit_sd == 0


def test_a_proxy_that_ignores_wear_is_not_used():
    z, y, t, o = simulated(slope=0.0)
    assert not calibration.fit(z, y, t, o).usable


def test_heads_and_calibration_never_see_the_forecast_tool(monkeypatch):
    """Corrupt the validation and outer test tools completely: the fitted head must not move."""
    before = train.fit_head.__wrapped__(WORK, SPLIT.fit)
    original = train.head_rows

    def corrupted(spec, tool):
        blocks, valid, y, early, units = original(spec, tool)
        return (blocks, valid, y, early, units) if tool in SPLIT.fit else ([b * 0 + 1e6 for b in blocks], valid, y * 9, early, units)
    monkeypatch.setattr(train, "head_rows", corrupted)
    after = train.fit_head.__wrapped__(WORK, SPLIT.fit)
    assert before.calibration == after.calibration and before.alpha == after.alpha
    assert np.array_equal(before.ridge.beta[before.alpha], after.ridge.beta[after.alpha])
    assert set(before.calibration.tools) == set(SPLIT.fit) and SPLIT.predict not in before.calibration.tools


def test_calibration_uses_only_left_out_proxies(monkeypatch):
    """Every ridge whose proxies reach the calibration must have been fitted without that tool."""
    seen = []
    original = train._ridge
    monkeypatch.setattr(train, "_ridge", lambda spec, tools, scope: seen.append(tools) or original(spec, tools, scope))
    train.fit_head.__wrapped__(WORK, SPLIT.fit)
    *held, final = seen
    assert final == SPLIT.fit
    assert held == [tuple(u for u in SPLIT.fit if u != t) for t in SPLIT.fit] * (len(train.ROW_SCOPES) + 1)  # and the range (D-076)


@pytest.mark.parametrize("name", list(features.SOURCES))
def test_rows_do_not_depend_on_later_passes(name):
    p = passes("nonastreda/T2")
    full, _ = features.rows(name, p)
    for cut in (1, 3, 5, 17):
        part, _ = features.rows(name, p[:cut])
        assert np.array_equal(part, full[:cut], equal_nan=True)


def test_hiding_a_pass_rebuilds_the_references_without_it():
    p = passes("nonastreda/T3")
    full, valid = features.rows("force", p)
    first = int(np.flatnonzero(valid)[0])
    hidden, now = features.rows("force", p, hidden=[first])
    later = [k for k in np.flatnonzero(valid) if k > first][-1]
    assert not now[first]
    assert np.array_equal(full[later, :24], hidden[later, :24])  # the recording itself is untouched
    assert not np.array_equal(full[later, 24:48], hidden[later, 24:48])  # its reference changed


def test_text_features_contain_no_clock():
    for name in ("log_force", "log_chip", "log_work"):
        _, data = features._stored(name)
        for text in data["text"]:
            assert not re.search(r"Maintenance log|cumulative|cutting time|\d+ s\b|pass \d", text), text


def test_log_figures_agree_with_the_photo_statistics():
    """The clause states the change against the first passes; recompute it from the photo numbers."""
    index, data = features._stored("log_work")
    photo, stats = features._stored("photo")
    for tool in ("nonastreda/T1", "nonastreda/T8"):
        p = passes(tool)
        x = np.array([stats["numbers"][photo[k]] for k in p])
        for k in range(8, len(p)):
            if p[k] in index:
                ref = np.median(x[:4, 4])
                assert data["numbers"][index[p[k]], 0] == pytest.approx(100 * (x[k, 4] - ref) / ref, abs=0.51)


def test_missing_values_count_as_average_and_are_flagged():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3))
    y = np.exp(4 + 0.3 * x[:, 0])
    x[::5, 2] = np.nan
    tools = np.repeat(["a", "b", "c", "d"], 20)
    ridge = heads.Ridge([x], Spec("s", (("x", 0),)), y, tools)
    q = np.array([[0.5, 0.0, np.nan]])
    assert np.isfinite(ridge.predict([q], 0.01)).all()
    # a channel that was never seen in training cannot change a forecast
    blank = x.copy()
    blank[:, 2] = np.nan
    ridge = heads.Ridge([blank], Spec("s", (("x", 0),)), y, tools)
    assert ridge.predict([q], 0.01) == ridge.predict([np.array([[0.5, 0.0, 77.0]])], 0.01)


def test_dead_force_axis_is_masked_not_imputed():
    physical = hmm.module("wp02.features").physical_features
    t = np.arange(4096) / 1000
    x = np.stack([np.sin(2 * np.pi * f * t) for f in (30, 60, 90)], axis=1)
    axis, joint = physical(np.where([True, False, True], x, np.nan), t, 1000.0)
    assert np.isnan(axis[1]).all() and np.isfinite(axis[[0, 2], :7]).all()


def test_force_features_use_physical_time_not_sample_counts():
    """The same signal at 1 and 2 kHz gives the same frequency features."""
    physical = hmm.module("wp02.features").physical_features
    out = []
    for fs in (1000.0, 2000.0):
        t = np.arange(int(8.192 * fs)) / fs
        x = np.stack([np.sin(2 * np.pi * 41.37 * t) + 0.5 * np.sin(2 * np.pi * 211.73 * t + k) for k in range(3)], axis=1)
        out.append(physical(x, t, fs))
    assert out[0][0][:, :4] == pytest.approx(out[1][0][:, :4], abs=0.01)
    assert out[0][1][9:] == pytest.approx(out[1][1][9:], abs=0.01)  # share of power above 150 Hz


def test_same_unit_pairs():
    pairs = heads.same_unit_pairs(["a"] * 5 + ["b"] * 2, list("12121") + ["1", "1"], np.r_[np.arange(5), 0, 1])
    assert {tuple(p) for p in pairs} == {(0, 2), (2, 4), (0, 4), (1, 3), (5, 6)}
    assert len(heads.same_unit_pairs(["a"] * 4, [None] * 4, np.arange(4))) == 0
