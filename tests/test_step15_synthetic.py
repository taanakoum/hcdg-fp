"""Synthetic tools (D-122)."""

import numpy as np
import pytest

from wp11_fleet import model, synthetic


def theta(**k):
    p = dict(zip(model.NAMES, np.zeros(model.D))) | {"log kappa": np.log(0.05), "log noise": np.log(5), "log start": np.log(20), "log start_sd": np.log(3),
                                                    "log rate": np.log(80), "log rate_sd": np.log(0.2)} | k
    return np.array([p[n] for n in model.NAMES])


def real(rng, n, offset=0.3):
    out, slope = [], rng.standard_normal((2, 5))
    while len(out) < n:
        made = synthetic.wear_curve(rng, theta(), np.full(40, 1 / 40))
        if made is None or len(made[0]) < 5:
            continue
        s, w, life = made
        z = [np.log(w / 100)[:, None] * b + offset * rng.standard_normal(5) + 0.05 * rng.standard_normal((len(s), 5)) for b in slope]
        ok = np.ones(len(s), bool)
        ok[::4] = False
        z[1][~ok] = 0
        out.append(synthetic.Passes(f"r{len(out)}", s, w, tuple(z), (np.ones(len(s), bool), ok), life))
    return out


def test_lives_follow_the_wear_model():
    rng = np.random.default_rng(0)
    lives = [synthetic.wear_curve(rng, theta(), np.full(50, 0.02))[2] for _ in range(600)]
    assert np.median(lives) == pytest.approx(1.0, abs=0.05)  # (100 - 20) / 80
    assert np.std(np.log(lives)) == pytest.approx(np.sqrt(0.2 ** 2 + (3 / 80) ** 2 + 0.05), abs=0.06)


def test_training_on_synthetic_tools_is_as_good_as_on_the_real_ones_behind_them():
    e = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        tools = real(rng, 9)
        g = synthetic.Generator(tools[:5], np.tile(theta(), (20, 1)))
        x, y, _, _ = synthetic.rows(tools[5:], "wear")
        error = lambda v: np.abs(synthetic.ridge([synthetic.rows(v, "wear")[:3]], np.array([1.0]))(x)[0] - y).mean()
        e.append((error(tools[:5]), error([g.draw(rng, "s") for _ in range(30)]), np.abs(y - y.mean()).mean()))
    own, made, constant = np.mean(e, axis=0)
    assert made < 1.25 * own and made < 0.6 * constant


def test_missing_recordings_stay_missing_and_donors_stay_whole():
    rng = np.random.default_rng(2)
    tools = real(rng, 3)
    t = synthetic.Generator(tools, np.tile(theta(), (5, 1))).draw(rng, "s")
    assert not t.blocks[1][~t.present[1]].any() and np.abs(t.blocks[1][t.present[1]]).min() > 0
    assert (t.wear < 100).all() and t.exposure[-1] < t.life


def test_broken_generator_loses_the_wear():
    rng = np.random.default_rng(3)
    tools = real(rng, 6)
    g = synthetic.Generator(tools[:5], np.tile(theta(), (20, 1)))
    x, y, _, _ = synthetic.rows(tools[5:], "wear")
    drop = lambda v: v[:, :-2]  # without exposure
    e = []
    for broken in (False, True):
        a, b, w, _ = synthetic.rows([g.draw(rng, "s", broken) for _ in range(30)], "wear")
        e.append(np.abs(synthetic.ridge([(drop(a), b, w)], np.array([0.1]))(drop(x))[0] - y).mean())
    assert e[0] < 0.6 * e[1]


def test_no_weight_means_real_tools_only():
    rng = np.random.default_rng(4)
    tools = real(rng, 4)
    a = synthetic.rows(tools[:3], "life")[:3]
    x, y, w, _ = synthetic.rows([synthetic.Generator(tools[:3], np.tile(theta(), (5, 1))).draw(rng, "s")], "life")
    q = synthetic.rows(tools[3:], "life")[0]
    alphas = np.array([0.1, 1.0])
    assert np.array_equal(synthetic.ridge([a], alphas)(q), synthetic.ridge([a, (x, y, 0 * w)], alphas)(q))
