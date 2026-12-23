"""No tool is read by something that was trained on it (D-123, D-124)."""

import numpy as np
import pytest

from scripts import run_step15 as r


def fake_rows(monkeypatch, tools):
    rows = type("Rows", (), {})()
    rows.tool = np.repeat(tools, 3)
    rows.dataset = np.array([t.split("/")[0] for t in rows.tool])
    monkeypatch.setattr(r.sensors, "load", lambda: (rows, np.ones(len(rows.tool))))
    return rows


@pytest.mark.parametrize("tool", ["matwi/set5", "matwi/set3"])
def test_life_part_reads_every_set_with_a_layer_trained_without_it_and_without_the_forecast_set(monkeypatch, tool):
    rows = fake_rows(monkeypatch, r.DEVELOPMENT + ["matwi/set3", "matwi/set4"])
    trained = []

    def layer_reading(dataset, tools, camera=None):
        trained.append(tuple(tools))
        return np.full(len(rows.tool), float(len(trained) - 1))
    monkeypatch.setattr(r, "layer_reading", layer_reading)
    out = r.unseen_layer(tool)
    for t in dict.fromkeys(rows.tool):
        used = trained[int(out[rows.tool == t][0])]
        assert t not in used and tool not in used and set(used) <= set(r.DEVELOPMENT)
        assert (out[rows.tool == t] == out[rows.tool == t][0]).all()


def test_unseen_sets_are_not_among_the_ones_used_for_design():
    from wp11_fleet import sensors
    rows, _ = sensors.load()
    everything = set(rows.tool[rows.dataset == "matwi"])
    assert set(r.DEVELOPMENT) < everything and len(everything) - len(r.DEVELOPMENT) == 11


def test_area_is_the_share_of_pairs_in_order():
    score, real = np.array([3.0, 1.0, 2.0, 1.0]), np.array([True, True, False, False])
    assert r.area(score, real) == pytest.approx((1 + 1 + 0 + 0.5) / 4)


def test_a_new_camera_learns_only_two_constants(monkeypatch):
    """Doubling the wear of the labelled tools doubles every reading; the course within a tool does not depend on the grades."""
    from wp11_fleet import sensors
    n, tools = 12, ["nonastreda/A", "nonastreda/B", "nonastreda/C"]
    rng, number = np.random.default_rng(0), np.repeat([0, 1, 2], n)
    rows = sensors.Rows(np.full(3 * n, "nonastreda"), np.repeat(tools, n), np.tile(np.arange(n), 3), np.tile(np.arange(n) + 1.0, 3), np.ones(3 * n, bool), {}, {}, {})
    monkeypatch.setattr(sensors, "load", lambda: (rows, None))
    h = np.tile(np.linspace(1, 6, n), 3) * np.exp(0.02 * rng.standard_normal(3 * n))
    y = 15 * (h + r.bands.OFFSET)
    a = r.transferred(y, h, np.log(h), tools[:1])
    assert np.exp(a[number > 0]) == pytest.approx(y[number > 0], rel=0.15)
    assert r.transferred(2 * y, h, np.log(h), tools[:1]) - a == pytest.approx(np.full(3 * n, np.log(2)))
    changed = np.where(number > 0, 9 * y, y)
    assert np.array_equal(r.transferred(changed, h, np.log(h), tools[:1]), a)
