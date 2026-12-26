"""Calibration on a device that was never seen (E2), on SYNTHETIC readings with declared shifts."""

import numpy as np
import pytest

from wp12_research import devices as dv


def world(shift, scale, devices=5, tools=4, n=25, seed=0, noise=0.1, tool=0.1):
    rng, rows = np.random.default_rng(seed), []
    for d in range(devices):
        a, b = shift * rng.normal(), scale * rng.normal()
        for t in range(tools):
            x = np.sort(rng.uniform(1, 4, n))
            y = 1.0 + a + (1 + b) * x + tool * rng.normal() + noise * rng.normal(size=n)
            rows.append((x, y, np.full(n, f"d{d}t{t}"), np.full(n, f"d{d}")))
    x, y, t, d = (np.concatenate([r[j] for r in rows]) for j in range(4))
    return dv.Photos(x, y, t, d, np.full(len(x), 1e-6))


def test_the_exact_posterior_is_that_of_the_linear_model():
    """Against the textbook answer for the coefficients of one device without any tool effect."""
    p = world(0, 0, 1, 2, 10)
    law = dv.Law(0.4, 0.3, 0.0, 0.1, slope=1.0, centre=2.0, start=3.0)
    known, new = p.take(np.arange(10)), p.take(np.arange(10, 20))
    X, Z = np.column_stack([np.ones(10), known.x - 2.0]), np.column_stack([np.ones(10), new.x - 2.0])
    P0 = np.diag([1 / (dv.LEVEL ** 2 + 0.16), 1 / (dv.SLOPE ** 2 + 0.09)])
    s2 = 0.01 + 1e-6
    S = np.linalg.inv(P0 + X.T @ X / s2)
    b = S @ (X.T @ (known.y - 3.0 - (known.x - 2.0)) / s2)
    m, sd = law.predict(known, new)
    assert np.allclose(m, 3.0 + (new.x - 2.0) + Z @ b) and np.allclose(sd, np.sqrt(np.einsum("ij,jk,ik->i", Z, S, Z) + s2))
    m, sd = law.predict(known.take(np.arange(0)), new)  # nothing known: the prior
    assert np.allclose(m, 3.0 + new.x - 2.0) and (sd > 2).all()


def test_sums_per_tool_give_what_the_full_covariance_gives():
    p, law = world(0.5, 0.2, 3, 3, 8), dv.Law(0.4, 0.3, 0.2, 0.1, slope=0.9, centre=2.0, start=3.0)
    p = dv.Photos(p.x, p.y, p.tool, p.device, np.where(p.device == "d1", 0.03, 0.001))
    C, r = law.cov(p, p, True), p.y - law.usual(p.x)
    assert dv.log_likelihood(law, p) == pytest.approx(-0.5 * (r @ np.linalg.solve(C, r) + np.linalg.slogdet(C)[1] + len(r) * np.log(2 * np.pi)), rel=1e-9)
    known, new = p.take(p.device != "d2"), p.take(p.device == "d2")
    k = law.cov(new, known)
    m, sd = law.predict(known, new)
    G = np.linalg.solve(law.cov(known, known, True), k.T).T
    assert np.allclose(m, law.usual(new.x) + G @ (known.y - law.usual(known.x))) and np.allclose(sd ** 2, np.diag(law.cov(new, new, True) - G @ k.T))


def test_the_spread_between_devices_is_recovered_and_vanishes_where_there_is_none():
    big = np.median([dv.fit(world(0.6, 0.0, 8, seed=s)).shift for s in range(4)])
    small = np.median([dv.fit(world(0.0, 0.0, 8, seed=s)).shift for s in range(4)])
    assert 0.35 < big < 0.9 and small < 0.2


@pytest.mark.parametrize("shift", [0.6, 0.0])
def test_a_new_device_is_covered_before_any_label_and_learned_from_one_tool(shift):
    got = {}
    for s in range(6):
        p = world(shift, 0.15 if shift else 0.0, 5, seed=s)
        rows, _ = dv.study(p, [t for t in dict.fromkeys(p.tool) if t[:2] != "d4"], [f"d4t{t}" for t in range(4)], sizes=(0, 1, 2), draws=3)
        for r in rows:
            got.setdefault((r["treatment"], r["references"]), []).append((r["log_density"], r["error"], r["covered"]))
    m = {k: np.mean(v, 0) for k, v in got.items()}
    if shift:
        assert m["shift and scale", 0][0] > m["none", 0][0] + 0.3 and m["shift and scale", 0][2] > 0.75 > m["none", 0][2]
        assert m["shift and scale", 1][1] < 0.6 * m["shift and scale", 0][1]
        assert m["shift and scale", 1][0] > m["local", 1][0]  # what the other devices taught still helps
    else:
        price = [m["none", k][0] - m["shift and scale", k][0] for k in (0, 1, 2)]  # of allowing for a difference where there is none
        assert 0 < price[2] < price[1] < price[0] < 0.5 and price[2] < 0.15 and m["shift and scale", 0][2] > 0.95


def test_the_noise_of_a_feature_is_told_from_its_course():
    rng = np.random.default_rng(0)
    t = np.repeat(["a", "b"], 200)
    x = np.concatenate([np.linspace(0, 5, 200), np.linspace(0, 5, 200) + 0.2 * rng.normal(size=200)])
    v = dv.roughness(x, t)
    assert v[0] == pytest.approx(1e-4) and v[-1] == pytest.approx(0.04, rel=0.25)


def test_labels_of_the_tool_that_is_read_change_nothing():
    p = world(0.3, 0.1, 3)
    law = dv.fit(p.take(p.device != "d2"))
    known, new = p.take(p.device != "d2"), p.take(p.tool == "d2t0")
    a = law.predict(known, new)
    b = law.predict(known, dv.Photos(new.x, new.y * np.nan, new.tool, new.device, new.var))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
