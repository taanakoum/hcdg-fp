"""The SYNTHETIC worlds hold what they declare, and a check runs through the real pipeline."""

import dataclasses

import numpy as np
import pytest
import torch

from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research import train as tr
from wp12_research import worlds as w

torch.set_num_threads(2)


def slope(x, y):
    x, y = np.concatenate(x), np.concatenate(y)
    return np.polyfit(x, y, 1)[0]


def truths(world, seeds=(1, 2), **how):
    return [t for s in seeds for t in w.build(world, s, **how).truth.values()]


def test_a_cohort_is_reproducible_and_its_records_are_valid():
    a, b, c = w.build(w.PLAIN, 1, 3, 2), w.build(w.PLAIN, 1, 3, 2), w.build(w.PLAIN, 2, 3, 2)
    assert a.digest == b.digest != c.digest and len(a.assets) == 5
    asset = a.assets[-1]
    mine = [r for r in a.records if r.acquisition.asset == asset]
    p = visible_prefix(mine, [k for k in a.links if k.child.startswith(asset.name)], queries(mine, asset)[5], None, REGISTRY)
    assert {r.acquisition.modality for r in p.active} == {"force", "tool_photo"}  # sentences repeat a recording that is there
    assert max(r.acquisition.origin.end for r in p.records) <= queries(mine, asset)[5].exposure


def test_wear_speeds_up_only_where_declared():
    for world, low, high in ((w.PLAIN, -0.05, 0.05), (w.FAST, 0.95, 1.05)):
        t = truths(world)
        got = slope([np.minimum(x["wear"], 160) / 100 for x in t], [np.array(x["log_speed"]) - x["u"] for x in t])
        assert low < got < high


def test_the_past_acts_late_so_that_the_present_speed_does_not_tell_the_future():
    t = truths(w.PAST)
    now, load, later = [], [], []
    for x in t:
        v = np.array(x["log_speed"]) - x["u"]
        now.append(v[5:-5]), load.append(np.array(x["load"])[5:-5]), later.append(v[10:])
    X = np.column_stack([np.concatenate(now), np.concatenate(load), np.ones(sum(map(len, now)))])
    beta = np.linalg.lstsq(X, np.concatenate(later), rcond=None)[0]
    assert beta[1] > 0.15  # at equal present speed, a tool under load is faster half a kilosecond later
    assert all(np.allclose(np.array(x["log_speed"]) - x["u"], np.log(w.BASE)) for x in truths(w.PLAIN))


def test_cameras_retirement_loss_and_long_lives():
    c = w.build(w.CAMERA, 1)
    devices = {(r.acquisition.asset.key, r.acquisition.device) for r in c.records if r.acquisition.modality == "tool_photo"}
    assert len(devices) == 18 and {d for _, d in devices} == {"camera 1", "camera 2"}
    some = [w.build(w.CHECKS["retired"].world, s) for s in (1, 2, 3)]
    r, t = some[0], [list(c.truth.values()) for c in some]
    gone = [v for c in t for v in c[:10] if v["withdrawn"]]
    stay = [v for c in t for v in c[:10] if not v["withdrawn"]]
    assert gone and all(len(v["wear"]) < 30 and v["wear"][-1] >= 80 for v in gone) and all(len(v["wear"]) == 30 for v in stay)
    assert np.mean([v["u"] for v in gone]) > np.mean([v["u"] for v in stay]) + 0.3 and not any(v["withdrawn"] for c in t for v in c[10:])
    assert all(sum(not v["withdrawn"] for v in c[:10]) >= 6 for c in t)  # enough for the readers
    kinds = {o.status for o in r.outcomes["latent_crossing", "limit-110"]}
    assert kinds == {"interval", "right_censored"}
    lost = [w.build(w.CHECKS["worn-and-lost"].world, s) for s in (1, 2)]
    there = {(r.acquisition.asset.key, k, r.acquisition.pass_id) for k, c in enumerate(lost) for r in c.records if r.acquisition.modality == "force"}
    wear = [(v, (a, k, f"P{i + 1}") in there) for k, c in enumerate(lost) for a, t in c.truth.items() for i, v in enumerate(t["wear"])]
    share = lambda lo, hi: np.mean([y for v, y in wear if lo <= v < hi])
    assert share(0, 50) > 0.8 > 0.45 > share(110, 400)
    slow = w.build(w.CHECKS["long-lived"].world, 1).truth
    u = np.array([t["u"] for t in slow.values()])
    assert u[10:].max() < u[:10].mean()


def test_a_silent_signal_says_nothing_about_the_wear():
    size = lambda c: ([np.std(c.payloads[f"{a}/P{k + 1}/force"]) for a, t in c.truth.items() for k in range(30)], [v for t in c.truth.values() for v in t["wear"]])
    a, b = (np.corrcoef(*size(w.build(v, 1)))[0, 1] for v in (w.PLAIN, w.CHECKS["silent-signal"].world))
    assert a > 0.5 and abs(b) < 0.15


def test_wear_without_sudden_parts_is_the_plain_recurrence_to_the_last_bit():
    """Sudden wear has streams of its own. The Gamma steps of all other worlds are the ones of the checks that were already made."""
    s = np.array([0.0, 0.0523, 0.31, 0.6])
    got = w.course(np.random.default_rng(3), w.PLAIN, 0.2, s)[0]
    rng = np.random.default_rng(3)
    n = int(np.ceil(s[-1] / w.STEP)) + 1
    rng.normal(size=n)
    W = [15.0 + rng.normal(0, 2)]
    for _ in range(n - 1):
        W.append(W[-1] + rng.gamma(w.STEP / w.KAPPA, w.KAPPA * np.exp(np.log(w.BASE) + 0.2)))
    assert np.array_equal(got, np.interp(s, np.arange(n) * w.STEP, W))


def test_sudden_wear_is_exact_at_the_end_of_a_pass_and_stands_still_at_speed_zero():
    calm = w.World("calm", smooth=True, speed=0.0)
    steps = np.arange(61) * w.STEP
    s = np.array([0.0999, 0.1, 0.15, 0.2, 0.3])
    still = (steps >= 0.1) & (steps < 0.2)
    wear, log_speed, *_ = w.course(np.random.default_rng(0), calm, 0.0, s, ({20: 7.0}, [(0.1, 7.0)], np.where(still, 0.0, 1.0)))
    assert np.allclose(wear - wear[0], [0, 0.005 + 7, 0.005 + 7, 0.005 + 7, 5.005 + 7], atol=1e-9)  # the jump belongs to the pass that ends with it
    assert np.isneginf(log_speed[1:3]).all() and np.allclose(log_speed[[0, 3, 4]], np.log(w.BASE))
    c = w.build(w.World("both", smooth=True, speed=0.0, jumps=3.0, spells=((1, 0.35, 0.0),), passes=10), 4, tools=2, asked=0, truth_horizons=(200,))
    for t in c.truth.values():
        e, v = np.array(t["exposure"]), np.array(t["speed"])
        jumped = sum((np.where(e >= at, size, 0.0) for at, size in t["jumps"]), np.zeros(len(e)))
        smooth = np.array(t["wear"]) - jumped
        assert len(t["jumps"]) and 0 < (v == 0).sum() < len(v) and [x is None for x in t["log_speed"]] == (v == 0).tolist()
        assert (np.diff(smooth) >= -1e-9).all() and np.isclose(smooth[-1] - smooth[0], w.BASE * ((e[-1] - e[0]) / 1000 - 0.35), atol=w.BASE * 2 * w.STEP)
        assert np.allclose(np.interp(e, t["path_times"], t["path_wear"]), t["wear"])


def test_every_check_names_known_settings_and_worlds_are_told_apart():
    assert {side[0] for c in w.CHECKS.values() if not isinstance(c.world, w.Loan) for side in (c.control, c.candidate)} <= set(w.SETTINGS)
    assert {side for c in w.CHECKS.values() if isinstance(c.world, w.Loan) for side in (c.control, c.candidate)} == {("local",), ("source",), ("partial",)}
    worlds = {c.world for c in w.CHECKS.values()}
    assert len({v.name for v in worlds}) == len(worlds)
    assert sum(not c.found for c in w.CHECKS.values()) >= 5  # as much about what must not be found


def test_the_interval_score_punishes_false_certainty_and_needless_width():
    y = np.random.default_rng(0).normal(size=4000)
    score = {k: np.mean([w.interval_score(-1.645 * k, 1.645 * k, v) for v in y]) for k in (0.5, 0.8, 1.0, 1.25, 2.0)}
    assert min(score, key=score.get) == 1.0 and w.interval_score(0, 10, 12) == pytest.approx(10 + 20 * 2)


def test_a_foreign_law_does_harm_and_moving_it_toward_the_own_tools_limits_it():
    foreign, similar = (next(c.world for c in w.CHECKS.values() if c.world.name == n) for n in ("foreign-lender", "similar-lender"))
    s = w.cohort_of(foreign, 1, None, None, tools=5)
    assert isinstance(s, w.Lending) and (len(s.lenders), len(s.graded), len(s.ask)) == (5, 2, 8)
    speed = lambda tools: np.mean([np.log((h.wear[-1] - 15) / h.s[-1]) for h in tools])
    assert speed(s.lenders) - speed(s.graded + s.ask) > 0.8 and all(h.wear.max() < 280 and len(h.s) >= 4 for h in s.lenders)
    t = w.cohort_of(similar, 1, None, None, tools=5)
    assert abs(speed(t.lenders) - speed(t.graded + t.ask)) < 0.6
    harm, guarded = s.check("lent-foreign"), s.check("lent-guarded")
    assert harm["of"] == 8 and harm["control"] == guarded["control"] and harm["gain"] > 0 and guarded["gain"] > 0
    with pytest.raises(ValueError, match="belongs to the world"):
        s.check("lent")


@pytest.mark.parametrize("name", ["twice", "worn-and-lost", "long-lived"])
def test_a_check_runs_through_the_real_pipeline(name, tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "exact_static", lambda *a, **k: dict(kappa=0.1, sigma=4.0, mu=float(np.log(50)), sigma_u=0.4, w0_mean=15.0, w0_sd=3.0, log_evidence=0.0))
    small = tr.configure(dict(reader=dict(kind="ridge"), process=dict(kind="ou", steps=0), law=dict(steps=10, paths=4), forecast=dict(steps=0, bridge=False), filter=dict(particles=48, nodes=7)))
    c = w.CHECKS[name]
    s = w.Setting(dataclasses.replace(c.world, passes=14), 100, tmp_path, small, every=5, tools=6)  # the readers need three tools in each half
    s.world = c.world  # shorter lives, otherwise the same
    r = s.check(name)
    assert r["of"] == 8 and np.isfinite([r["control"], r["candidate"]]).all() and r["control"] != r["candidate"] and r["expected"] is True
    assert s.check(name) == r  # from the seals
    for who in ("control", "candidate"):  # 4.2: the hidden state beside the forecast
        v = r["recovery"][who]
        assert 0 < v["wear_error"] < 60 and all(v[f"covered_{h}"] is None or 0 <= v[f"covered_{h}"] <= 1 for h in (200, 400, 800)) and (v["rate_correlation"] is None or -1 <= v["rate_correlation"] <= 1)
