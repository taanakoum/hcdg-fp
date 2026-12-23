"""Measuring the worn band (D-121)."""

import numpy as np
import pytest

from wp11_fleet import bands


def photos(rng, n, scale=24.0, rows=20, columns=16, dim=24, tools=4):
    """Tokens of a clean and a worn kind with noise; the edge lies at a different height in every photo."""
    clean, worn, dark = rng.standard_normal((3, dim))
    x, y = np.zeros((n, rows, columns, dim), np.float32), np.zeros(n)
    for i in range(n):
        edge, height = int(rng.integers(3, 8)), rng.integers(1, 9)
        x[i, :edge], x[i, edge:] = dark, clean
        a = int(rng.integers(0, columns - 6))
        x[i, edge:edge + height, a:a + 6] = worn
        y[i] = scale * height
    return x + 0.4 * rng.standard_normal(x.shape).astype(np.float32), y, np.arange(n) % tools


def test_a_band_is_measured_wherever_the_edge_lies():
    rng = np.random.default_rng(0)
    x, y, tools = photos(rng, 90)
    b = bands.fit(x[:60], y[:60], tools[:60], ["a"] * 60)
    error = np.abs(np.log(b.read(x[60:], "a") / y[60:]))
    assert error.mean() < 0.12
    moved = np.roll(x[60:], 3, axis=1)
    assert b.read(moved, "a") == pytest.approx(b.read(x[60:], "a"), rel=1e-5)


def test_a_new_camera_needs_only_its_constant():
    rng = np.random.default_rng(1)
    x, y, tools = photos(rng, 90)
    b = bands.fit(x[:60], y[:60], tools[:60], ["a"] * 60)
    other = y[60:] * 40 / 24
    k = bands.constant(b.height(x[60:65]), other[:5], tools[60:65])
    assert np.abs(np.log(k * b.height(x[65:]) / other[5:])).mean() < 0.15


def test_fit_repeats_and_every_tool_weighs_one():
    x, y, tools = photos(np.random.default_rng(2), 40)
    a, b = (bands.fit(x, y, tools, ["a"] * 40) for _ in range(2))
    assert np.array_equal(a.w, b.w) and a.um_per_token == b.um_per_token
    assert np.bincount(tools, bands.weights(tools)) == pytest.approx(np.ones(4))


def edge_photo(rng, scale=1, slope=0.1, chip=True):
    """A dark background over a bright tool, with a bright chip across part of the edge."""
    n, m = 400 * scale, 600 * scale
    x, y = np.meshgrid(np.arange(m) / m, np.arange(n) / n)
    g = np.where(y > 0.3 + slope * x, 150.0, 40.0)
    if chip:
        g[int(0.1 * n):int(0.35 * n), int(0.4 * m):int(0.55 * m)] = 220
    return g + 8 * rng.standard_normal(g.shape)


def test_the_edge_is_found_under_a_chip_and_at_any_resolution():
    for scale in (1, 2):
        start, slope = bands.edge_line(edge_photo(np.random.default_rng(3), scale))
        assert start == pytest.approx(0.3, abs=0.012) and slope == pytest.approx(0.1, abs=0.02)


def test_band_is_measured_without_labels_and_specks_do_not_count():
    rng = np.random.default_rng(4)
    clean, worn, dark = rng.standard_normal((3, 64))
    line, shape = (0.25, 0.1), (28, 42)
    d = bands.depth(line, *shape)

    def photo(height, speck=False):
        x = np.where((d < 0)[..., None], dark, clean)
        x = np.where(((d >= 0) & (d < height) & (np.arange(42) > 12))[..., None], worn, x)
        if speck:
            x[22:25, 20:30] = worn
        return (x + 0.25 * rng.standard_normal(x.shape)).astype(np.float32)

    bank = bands.own_flank(np.stack([photo(1) for _ in range(5)]), np.stack([d] * 5))
    h = [bands.band_height(photo(k), d, bank) for k in (1, 3, 6, 10)]
    assert h == pytest.approx([1, 3, 6, 10], abs=0.6)
    assert bands.band_height(photo(3, speck=True), d, bank) == pytest.approx(3, abs=0.6)
    level, slope = bands.calibrate(h, 24 * (np.array(h) + bands.OFFSET), np.arange(4))
    assert np.exp(level) == pytest.approx(24, rel=1e-6) and slope == pytest.approx(1)
