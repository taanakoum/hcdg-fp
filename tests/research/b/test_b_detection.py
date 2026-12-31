"""Alarms, episodes, the control that knows no fault, and the checks that compare an analysis with chance."""

import math
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from b_small import DIMS

from wp13_evidence import common, detection, encoders, evaluate, explanations, heads, pretrain, registry, report, scores
from wp13_evidence.backbone import Backbone
from wp13_evidence.targets import INTERVAL, Supervision

ONSET = registry.task("onset.synthetic")


def test_a_reset_starts_a_new_episode():
    times = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    # onset in (200, 300], repaired before the look at 400, never abnormal again until 600
    b = [(100.0, 200.0), (0.0, 100.0), None, (200.0, math.inf), (100.0, math.inf), None]
    e = evaluate.episodes(times, b)
    assert [(v["start"], v["end"], v["lower"], v["upper"]) for v in e] == [(0, 3, 200.0, 300.0), (3, 6, 600.0, math.inf)]
    assert evaluate.episodes(times, [None] * 6) == []
    c = detection.cases(times, b, np.arange(6.0))
    assert c[0][2] == (200.0, 300.0) and c[0][0].tolist() == [100, 200, 300] and c[1][2] is None and c[1][0].tolist() == [0, 100, 200] and c[1][1].tolist() == [3, 4, 5]


def test_every_episode_is_scored_once_with_its_own_entry():
    times, z = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0], [0.3, -0.4, 5.0, 0.1, 0.2, 9.0]
    ids = [f"synthetic/W1/P{i}/end" for i in range(6)]
    sealed = SimpleNamespace(predictions=[dict(asset="synthetic/W1", exposure=t, query_id=q) for t, q in zip(times, ids)], arrays=lambda p: {f"p/{ONSET.name}": np.full((9, 1), z[ids.index(p["query_id"])])})
    o = lambda lower, upper: SimpleNamespace(status="right_censored" if upper is None else "interval", lower=lower, upper=upper)
    truth = {ids[0]: o(100.0, 200.0), ids[1]: o(0.0, 100.0), ids[3]: o(200.0, None), ids[4]: o(100.0, None)}
    r = [float(torch.nn.functional.softplus(torch.tensor(v, dtype=torch.float64))) * 100 / 60 for v in z]
    first, second = r[0] - math.log(1 - math.exp(-r[1])), r[3] + r[4]  # normal at 200, abnormal by 300; then normal for two intervals
    assert evaluate.onset_scores(sealed, truth, ONSET)["synthetic/W1"] == pytest.approx((first + second) / 2, rel=1e-9)


def test_looks_inside_a_bracket_are_no_monitoring_times():
    """The training loss of the looks of an episode is its likelihood, also when the onset is only known to lie between looks that are not neighbours"""
    s, a = object.__new__(Supervision), common.contracts.Asset("synthetic", "synthetic/W1")
    ids, ends = [f"q{i}" for i in range(5)], [100.0, 200.0, 300.0, 420.0, 500.0]
    s.rows, s.brackets, s.entries = {ONSET.name: {"q0": (a, INTERVAL, math.nan, 100.0, 320.0), "q1": (a, INTERVAL, math.nan, 0.0, 220.0)}}, {}, {}
    s.spans = dict(zip(ids, np.diff(ends)))
    s._widen("synthetic", ids, ends, None)
    assert s.brackets == {(ONSET.name, "q1"): 220.0}
    y, z = s.batch(["q0", "q1", "q2"], [ONSET])[ONSET.name], torch.tensor([[[0.4]], [[-0.7]], [[3.0]]])
    l = heads.losses(ONSET, None, z, y)[:, 0]
    A = scores.onset_log_survival(z[:2, 0, 0], torch.tensor([100.0, 220.0]))
    assert torch.isnan(l[2]) and float(l[:2].sum()) == pytest.approx(float(scores.onset_nll(A, "interval", 1, 2)), rel=1e-6)


def test_the_threshold_comes_from_the_validation_assets():
    t, onset = np.arange(1, 6) * 3600.0, (3 * 3600.0, 5 * 3600.0)
    one = (t, [0.1, 0.2, 0.5, 0.3, 0.1], None)  # five normal hours
    tests = [("early", (t, [0.1, 0.6, 0.1, 0.1, 0.9], onset)), ("silent", (t, [0.1] * 5, onset)), ("late", (t, [0.1, 0.1, math.nan, 0.7, 0.8], onset))]
    rows, *_ = detection.judge([one], tests)
    assert all(r["threshold"] == math.inf and r["missed"] for r in rows)  # one false alarm in five hours is twice the budget: no alarm at all
    # ten more normal hours: one false alarm in fifteen is allowed, two are not
    rows, curve, test = detection.judge([one, (t * 2, [0.1] * 5, None)], tests)
    early, silent, late = rows
    assert {r["threshold"] for r in rows} == {0.2} and curve[0]["false_per_hour"] == pytest.approx(2 / 15)
    assert early["false"] and early["alarm"] == 2 * 3600 and early["normal_hours"] == 3 and silent["missed"] and not silent["false"]
    assert not late["false"] and (late["delay_low"], late["delay_high"]) == (-3600.0, 3600.0) and late["perhaps_early"] and late["separation"] == 1.0
    s = detection.summarize([dict(r, dataset="synthetic", signal="status", arm="x") for r in rows])[0]
    assert s["false_per_hour"] == pytest.approx(1 / 9) and s["missed"] == pytest.approx(1 / 3) and s["assets"] == 3


def test_the_risk_since_a_reset_uses_earlier_looks_only():
    z, t = np.array([0.2, 0.1, 1.0, -1.0, 7.0]), np.array([100.0, 200.0, 320.0, 400.0, 500.0])
    r = detection.onset_risk(z, t, 1)
    assert math.isnan(r[0]) and r[1] == 0 and (np.diff(r[1:]) > 0).all()
    assert np.array_equal(r[:4], detection.onset_risk(np.r_[z[:3], 99, 99], t, 1)[:4], equal_nan=True) and r[4] == detection.onset_risk(np.r_[z[:4], 99], t, 1)[4]


def test_surprise_reads_the_past_only_and_its_scale_comes_from_normal_looks(world):
    s, a = world.study, world.scope.fit[0]
    torch.manual_seed(0)
    net = pretrain.Pretext(Backbone(DIMS, 32, 4, 2, 64, 4, 0.0, {"signal": encoders.MultiScale(32)}))
    normal = {b: {0, 1, 2, 3} for b in s.training}
    score = detection.Surprise(net, s, normal)
    whole = score.raw(a)
    assert whole and min(n for n, *_ in whole) >= 1  # the first group is foretold by nothing
    # the same residuals come out when the later recordings do not exist yet
    batch = s.pack(s.reveals(a, [4]))
    early = {ids[0]: float(v) for ids, v in zip(batch.event_ids, pretrain.surprise(net.eval(), batch)) if math.isfinite(v)}
    last = s.pack(s.reveals(a, [len(s.timeline(a).queries) - 1]))
    late = {ids[0]: float(v) for ids, v in zip(last.event_ids, pretrain.surprise(net, last)) if math.isfinite(v)}
    assert early and all(late[e] == pytest.approx(v, abs=1e-5) for e, v in early.items())
    v = [score.scale[m] for m in sorted(score.scale)]
    more = detection.Surprise(net, s, {b: set(range(3, 9)) for b in s.training})
    assert v != [more.scale[m] for m in sorted(more.scale)] and np.isfinite(score(a)).any()


# analyses against chance

def test_the_best_of_several_random_deletions():
    x = [0.3, 0.1, 0.9, 0.4, 0.2, 0.25]
    for k in (1, 2, 4, 6):
        assert explanations.expected_largest(x, k) == pytest.approx(np.mean([max(c) for c in combinations(x, k)]))
    assert explanations.expected_largest(x, 9) == 0.9


def test_regions_without_an_effect_do_not_look_important():
    rng, rows = np.random.default_rng(0), []
    for asset in range(12):
        for event in range(6):
            noise = rng.exponential(size=32)
            for seed in (1, 2):
                for w, v in enumerate(rng.exponential(size=8)):
                    rows.append(dict(arm="field", task="t", modality="force", asset=f"a{asset}", event_id=f"a{asset}/{event}", seed=seed, where=dict(windows=[w, w + 1]), informativeness=float(v),
                                     random=explanations.expected_largest(noise, 8), uncertain=True))
    r = explanations.deletion_test(rows)[0]
    assert r["low"] < 0 < r["high"] and abs(r["stable"]) < 0.2 and r["assets"] == 12
    plain = np.mean([v["informativeness"] for v in rows])  # against the mean of random deletions the same noise would look like an effect
    assert r["top"] - plain > 1


def test_a_region_is_covered_by_another_part_of_the_same_recording():
    """The control for artifacts of the mask: nothing is changed outside the region, and what appears inside was really recorded somewhere else"""
    from wp13_evidence import data
    rng = np.random.default_rng(0)
    x = data.Payload("signal", rng.normal(size=(16, 2, 512)), rate=1000.0, starts=np.arange(16.0), channels=("fx", "fy"))
    h = np.zeros((16, 8), bool)
    h[2:4] = True
    y = explanations.covered(x, h).values
    assert (y[2:4] == x.values[10:12]).all() and (np.delete(y, [2, 3], 0) == np.delete(x.values, [2, 3], 0)).all() and explanations.covered(x, np.ones((16, 8), bool)) is None
    valid = np.zeros((16, 16), bool)
    valid[:, 4:12] = True  # a letterboxed photo
    p, h = data.Payload("image", rng.integers(256, size=(3, 224, 224), dtype=np.uint8), valid=valid), np.zeros((16, 16), bool)
    h[0:6, 2:8] = True  # partly padding, which stays padding
    z, gone = explanations.covered(p, h).values, np.repeat(np.repeat(h & valid, 14, 0), 14, 1)
    assert z.dtype == np.uint8 and (z[:, ~gone] == p.values[:, ~gone]).all() and (z[:, gone] != p.values[:, gone]).mean() > 0.9
    shown = {p.values[:, 14 * r:14 * r + 14, 14 * c:14 * c + 14].tobytes() for r, c in np.argwhere(valid & ~h)}
    assert all(z[:, 14 * r:14 * r + 14, 14 * c:14 * c + 14].tobytes() in shown for r, c in np.argwhere(h & valid))


def _scored(gains, asset="a", seed=1):
    """Scores of queries whose value of a view is a known function"""
    from wp13_evidence.views import EDGES, FACES
    rows = []
    for q, (true, hat) in enumerate(gains):
        v = {f"gain/0/{e}": true[b] - true[c] for e, (_, b, c) in enumerate(EDGES)} | {f"gain_hat/0/{e}": hat[b] - hat[c] for e, (_, b, c) in enumerate(EDGES)}
        for name, x in (("pair", true), ("pair_hat", hat)):
            v |= {f"{name}/0/{f}": x[sm] + x[sn] - x[smn] - x[s] for f, (_, _, s, sm, sn, smn) in enumerate(FACES)}
        rows.append(dict(asset=asset, query_id=f"q{q}", seed=seed, scores=dict(v, loss=1.0)))
    return dict(rows=rows, summary={}, queries=len(rows), failed=0)


def test_interactions_third_order_and_order_of_addition():
    rng = np.random.default_rng(1)
    true = rng.normal(size=(20, 8))
    r = report.interactions({("wear.synthetic", "field", "natural"): _scored([(t, t) for t in true])})[0]
    assert r["explained"] == pytest.approx(1) and r["order_gap"] == pytest.approx(0, abs=1e-12) and r["third"] == pytest.approx(r["third_predicted"]) and r["third"] > 1
    s = _scored([(t, t) for t in true])
    s["rows"][0]["scores"]["gain_hat/0/0"] += 1  # gains that belong to no common value per view
    assert report.interactions({("wear.synthetic", "v3", "natural"): s})[0]["order_gap"] > 0.1


def test_opposite_uses_of_one_source_show_as_a_conflict():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(30, 8))
    both = lambda x: evaluate.merge([_scored([(v, v) for v in x], seed=1), _scored([(v, v) for v in x + 0.1 * rng.normal(size=x.shape)], seed=2)])
    rows = {(r["task_a"], r["task_b"]): r for r in report.conflicts({("wear.synthetic", "field", "natural"): both(t), ("damage.synthetic", "field", "natural"): both(-t)})}
    assert rows["damage.synthetic", "wear.synthetic"]["rank"] < -0.9 and rows["wear.synthetic", "wear.synthetic"]["rank"] > 0.9 and rows["damage.synthetic", "wear.synthetic"]["opposite"] > 0.9


def test_probability_of_an_interval_keeps_its_digits_in_both_tails():
    m, s = torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
    f = lambda a, b: scores.student_between(m, s, a, b)
    assert f(-math.inf, math.inf) == 1 and f(500, 700) > 0 and f(500, 700) == pytest.approx(f(-700, -500), rel=1e-9) and f(-1, 0.3) + f(0.3, 2) == pytest.approx(f(-1, 2))


def test_a_grade_and_a_crossing_are_compared_with_the_wear_forecast(world, fitted_plain):
    a = world.scope.predict[0]
    p = evaluate.forecast_asset(evaluate.Frozen(fitted_plain, world.study, world.scope, 17, "m", "c", a), numbers=[3])[0]
    o = SimpleNamespace(value=1.0, status="observed", lower=None, upper=None)
    arrays, f = dict(p.arrays), fitted_plain.fits["wear.synthetic"]
    m, s = arrays["p/wear.synthetic"][0]
    y = f.mean + f.sd * (float(m) + float(scores.student_scale(torch.tensor(s))) * torch.distributions.StudentT(5.0).sample((200000,)).double().numpy())
    grade, life = registry.task("grade.synthetic"), registry.task("life.synthetic")
    v = evaluate.agreement(grade, fitted_plain.fits[grade.name], arrays, o)
    assert math.exp(-v["loss_from_wear"]) == pytest.approx(((y > 35) & (y <= 65)).mean(), abs=0.01)
    v = evaluate.agreement(life, fitted_plain.fits[life.name], arrays, o)
    assert v["threshold_gap"] == pytest.approx(abs(1 / (1 + math.exp(-arrays["p/life.synthetic"][0, 0])) - (y > 100).mean()), abs=0.01)
    assert evaluate.agreement(registry.task("damage.synthetic"), None, arrays, o) == {}


def test_the_constant_guess_is_the_mean_of_the_training_assets():
    from wp13_evidence.teacher import GainTable, Row
    nan = np.full((1, 12), np.nan)
    row = lambda v, asset: Row(np.where(np.arange(12) < 6, v, np.nan)[None], np.zeros((1, 6)), nan, nan, 0, asset)
    t = GainTable({"d": ("ask",)}, {("d/1", 0): row(1.0, "d/a"), ("d/2", 0): row(3.0, "d/a"), ("d/3", 0): row(6.0, "d/b"), ("d/3", 1): row(99.0, "d/b")}, {})
    m = t.means()["d"]
    assert (m[0, :6] == 4).all() and np.isnan(m[0, 6:]).all()  # each asset counts once: not 10 / 3, the mean over the queries
    with pytest.raises(ValueError, match="does not name its asset"):
        GainTable({"d": ("ask",)}, {("d/1", 0): row(1.0, "")}, {}).means()
    rows = [dict(asset="a", realized=g, gain=4.0, logvar=0.0, constant=4.0) for g in (1.0, 3.0)]
    assert evaluate.utility_quality(rows)["explained"] == 0 and evaluate.utility_quality([dict(r, constant=None) for r in rows])["explained"] == pytest.approx(0)


# observations of different age

def test_silent_stretches_leave_an_older_observation_to_be_judged(world):
    from wp13_evidence import history, study, views
    a = world.scope.fit[0]
    i, _ = history.tested(world.cohort, a, "silent_2")
    t = history.Timeline(world.cohort, a, i)
    r = [views.reveal(t, n, True) for n in range(len(t.queries))]
    fresh = {n: {e.group for e in v.fresh} for n, v in enumerate(r)}
    assert [n - v.boundary for n, v in enumerate(r)][:6] == [0, 1, 2, 0, 1, 2] and all(g == {n - n % 3} for n, g in fresh.items())
    assert views.reveal(t, 1).fresh == () and views.reveal(t, 1).present == 0  # a paired experiment still sees that nothing came
    assert any(v.edge(e) for v in r[1:3] for e in views.EDGES)
    batch = world.study.pack(r[:3])
    first = [n for n in range(3) if batch.f_event[n, 0] >= 0]
    age = batch.f_offset[first, 0, 0]
    assert first == [0, 1, 2] and age[0] == 0 and age[2] > age[1] > 0
    # the replay for training is the same in every process and says itself that it is read as a stream
    one, two = (study.replay_of(world.cohort, a, 17, -1) for _ in range(2))
    assert one[1] == two[1] and one[3]["streaming"] and one[1].never and all(v.boundary <= n for n, v in enumerate(world.study.reveals(a, None, one)))
    assert any(v.boundary < n for n, v in enumerate(world.study.reveals(a, None, one)))


def test_an_older_recording_is_judged_by_a_rerun_without_it(world, fitted_plain):
    from wp13_evidence import history, views
    a = world.scope.predict[0]
    f = evaluate.Frozen(fitted_plain, world.study, world.scope, 17, "m", "c", a)
    rows = [r for r in explanations.older(f, 5, np.random.default_rng(0), 3) if r["task"] == "wear.synthetic"]
    assert len(rows) == 3 and all(r["age"] > 0 and r["informativeness"] >= 0 for r in rows)
    e = rows[0]["event_ids"][0]
    root = next(v.roots[0] for v in f.timeline.sight(5).events if v.event_id == e)
    without = evaluate.Frozen(fitted_plain, world.study, world.scope, 17, "m", "c", a, ("w", common.replay.Intervention("w", never=frozenset({root})), {}, {}))
    p = evaluate.forecast_asset(without, numbers=[5])[0].point["wear.synthetic/mean"]
    assert rows[0]["concealed"] == pytest.approx(p, rel=1e-5) and rows[0]["change"] == pytest.approx(rows[0]["forecast"] - p, abs=1e-3)
    assert set(rows[0]) <= set(explanations.schema()["properties"])


def test_damping_helps_exactly_when_the_forecaster_trusts_a_source_too_much():
    """Truth: the source says nothing. A forecaster that follows it halfway gains from any exponent below one, and its gap U - I is negative"""
    from wp13_evidence.targets import Target, TaskFit
    t, fit, nan = registry.task("damage.synthetic"), TaskFit(), torch.tensor([math.nan], dtype=torch.float64)
    p = np.zeros((9, 3))
    p[[0, 2]] = [2.0, 0.0, 0.0]  # the full view and the one with source 0
    arrays, gain, belief = {"valid": np.array([1, 1, 0, 0, 0, 0, 0, 0]), f"alpha/{t.name}": np.array([0.5, 1.0, 1.0]), f"p/{t.name}": p}, [], []
    for y in range(3):
        target = Target(torch.tensor([1]), torch.tensor([float(y)], dtype=torch.float64), nan, nan, nan)
        gain.append(evaluate.tempering(t, fit, torch.from_numpy(p), target, arrays)["temper/0"])
    assert set(evaluate.tempering(t, fit, torch.from_numpy(p), target, arrays)) == {"temper/0"} and np.mean(gain) > 0 > gain[0]
    m = evaluate.metric_of(t)
    rows = [m(None, dict(arrays, edge=np.eye(12)[0], face=np.zeros(6), **{f"fit/{t.name}": np.array([0, 1, 0, 1, 0, 1.0]), f"horizons/{t.name}": np.zeros((0, 2))}),
              SimpleNamespace(status="observed", value=float(y), lower=None, upper=None), None) for y in range(3)]
    assert np.mean([r["gain/0/0"] for r in rows]) < 0 < rows[0]["belief/0/0"]
    results = {(t.name, "x", "natural"): dict(rows=[dict(asset=f"a{y}", query_id="q", seed=1, scores=r) for y, r in enumerate(rows)])}
    r = report.regimes(results)[0]
    assert r["gap"] == pytest.approx(r["utility"] - r["believed"]) and r["gap"] < 0 and r["tempering"] > 0


def test_a_changed_recording_stands_before_the_prepared_files():
    """The payloads of machines are read from disk one by one; replacing one of them must neither load nor change the others"""
    from wp13_evidence import data

    class OnDisk(data.Prepared):
        def __init__(self):
            self.rows = {"a": 1, "b": 2}

        def __getitem__(self, e):
            return self.rows[e]
    store = OnDisk()
    changed = store.with_changes({"a": 5})
    assert (changed["a"], changed["b"], store["a"]) == (5, 2, 1) and "b" in changed and "c" not in changed


def test_deletions_of_two_data_sets_are_two_rows():
    """A bearing of one test rig says nothing about the recordings of another; `replaced` belongs to the region that is named first"""
    row = lambda asset, w, v, instead: dict(arm="v5", task="fault.bearing", modality="vibration", asset=asset, event_id=f"{asset}/e", seed=17, where=dict(windows=[w, w + 1]), informativeness=v, random=0.5, uncertain=False, replaced=instead)
    rows = [row(f"{d}/{k}", w, v + s, i) for d, s in (("cwru", 0.0), ("xjtu", 2.0)) for k in "ab" for w, v, i in ((0, 1.0, 0.25), (1, 0.5, None))]
    cwru, xjtu = explanations.deletion_test(rows)
    assert [(r["dataset"], r["assets"], r["top"], r["improvement"], r["replaced"]) for r in (cwru, xjtu)] == [("cwru", 2, 1.0, 0.5, 0.25), ("xjtu", 2, 3.0, 2.5, 0.25)]
