"""Borrowed effects of settings and load (step 14)."""

import numpy as np
import pytest

from wp11_fleet import causes, data


def design(rng, effect=(0.9, 0.0, 1.5), noise=0.2):
    x = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)] * 2, float)
    return x, x @ np.array(effect) + rng.normal(0, noise, len(x))


def test_permutation_test_finds_causes_and_keeps_its_level():
    rng = np.random.default_rng(0)
    found = np.array([[causes.permutation_test(y, x, j)[1] < 0.05 for j in range(3)] for x, y in (design(rng) for _ in range(60))])
    assert found[:, 0].mean() > 0.95 and found[:, 2].mean() > 0.95
    assert found[:, 1].mean() < 0.15  # no effect: about 5% of false alarms
    x, y = design(rng)
    d, p, n = causes.permutation_test(y, x, 0)
    assert n == 6 ** 4 and d == pytest.approx(0.9, abs=0.3)


def test_wear_rate_is_the_slope_up_to_the_limit():
    s = tuple(np.arange(1, 9.0))
    t = data.Tool("sim", "a", s, tuple(20 * v for v in s), 5.0)
    assert np.exp(causes.wear_rate(t)) == pytest.approx(20)
    assert causes.wear_rate(data.Tool("sim", "b", s[:2], (1.0, 2.0), None)) is None


def test_average_is_wide_when_datasets_disagree():
    b, v = causes.average([1.0, 1.1], [0.01, 0.01])
    assert b == pytest.approx(1.05) and v < 0.02
    b, v = causes.average([0.0, 2.0], [0.01, 0.01])
    assert b == pytest.approx(1.0) and v > 1


def test_a_true_effect_transports_and_a_false_one_harms():
    rng = np.random.default_rng(1)
    load = rng.normal(0, 0.5, (40, 1))
    life = 3 - 0.8 * load[:, 0] + rng.normal(0, 0.1, 40)
    e = {b: np.mean([np.abs(np.array(causes.transport(life, load, [b], [i - 1, i - 2, i - 3], i)) - life[i]) for i in range(40)], axis=0) for b in (0.8, -0.8)}
    assert e[0.8][1] < 0.6 * e[0.8][0] and e[-0.8][1] > e[-0.8][0]


def test_known_intervals():
    b, cov, sd, df = causes.regress(np.array([1.0, 2.1, 2.9, 4.0]), [np.arange(4.0)])
    low, high = causes.interval(b[0], cov[0, 0], df)
    assert low < 1 < high and df == 2
