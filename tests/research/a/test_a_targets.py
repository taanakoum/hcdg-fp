import numpy as np
import pytest
import torch

from p14_common.contracts import Asset, ContractError, Outcome
from wp12_research import matches, progression_targets as pt
from wp12_research.observations import SOURCES, Calibrator, ChangeBaseline


def test_the_nearest_reading_inside_the_window_wins_and_ties_go_to_the_earlier_one():
    s = np.array([0.0, 100, 190, 210, 395, 500, 760, 860])
    k = pt.choose(s)
    assert k[0].tolist() == [2, 4, 6]  # 190 and 210 are equally far from 200
    t = pt.make(s, 0.1 * s)
    assert t.gap[0].tolist() == [190, 395, 760] and np.allclose(t.change[0], [19, 39.5, 76])
    assert t.index[-1].tolist() == [-1, -1, -1] and set(t.reason[-1]) == {"record_ends"}
    assert pt.windows() == [(160, 240), (325, 475), (725, 875)]
    with pytest.raises(ContractError):
        pt.windows((200, 220))


def test_an_empty_window_is_missing_and_never_interpolated():
    t = pt.make([0.0, 300, 900, 1200], [0.0, 1, 2, 3])
    assert t.index[0].tolist() == [-1, -1, -1] and t.reason[0].tolist() == ["no_reading_in_window"] * 3 and np.isnan(t.change[0]).all()
    assert pt.support({"a": t})["200s"]["pairs"] == 0


def test_the_same_block_analysis_uses_the_same_place_only():
    s = np.arange(0, 2000, 50.0)
    b = np.arange(len(s)) % 4
    t = pt.make(s, s, b)
    ok = t.index >= 0
    assert ok.any() and (b[t.index[ok]] == np.repeat(b[:, None], 3, 1)[ok]).all()


def test_the_error_of_the_start_is_shared():
    C = pt.covariance([True, False, True], 3.0)
    assert C[0, 0] == 18 and C[0, 2] == 9 and np.isnan(C[1]).all()


def test_wear_changes_become_outcomes_with_their_real_gaps():
    a = Asset("nonastreda", "nonastreda/T1")
    raw = [Outcome(f"q{i}", a, "raw_wear", 0.1 * s, "um", at=s) for i, s in enumerate((0.0, 210.0, 420.0, 800.0))]
    out = pt.loader(lambda k, d: raw)("wear_change", "200s")
    assert [(o.query_id, o.at) for o in out] == [("q0", 210.0), ("q1", 420.0)] and abs(out[0].value - 21) < 1e-9


def test_the_diagnostics_use_exact_passes_and_the_same_block():
    a = Asset("nonastreda", "nonastreda/T1")
    raw = [Outcome(f"q{i}", a, "raw_wear", 0.1 * s, "um", at=s) for i, s in enumerate(np.arange(20) * 97.0)]
    other = [Outcome(f"other{i}", Asset("nonastreda", "nonastreda/T2"), "raw_wear", 1.0 * i, "um", at=97.0 * i) for i in range(20)]  # a tool whose blocks were not given
    get = pt.loader(lambda k, d: raw + other, {f"q{i}": f"B{i % 4 + 1}" for i in range(20)})
    ahead = {d: {o.query_id: o.at for o in get("wear_change", d) if o.asset == a} for d in (*pt.AHEAD, *pt.SAME)}
    assert ahead["8 passes"] == {f"q{i}": (i + 8) * 97.0 for i in range(12)} and len(ahead["16 passes"]) == 4
    assert ahead["400s, same block"] == {f"q{i}": (i + 4) * 97.0 for i in range(16)}  # 388 s later
    assert set(ahead["800s, same block"].values()) <= {(i + 8) * 97.0 for i in range(12)}
    plain = pt.loader(lambda k, d: raw)
    assert [(o.query_id, o.value, o.at) for o in plain("wear_change", "400s")] == [(o.query_id, o.value, o.at) for o in get("wear_change", "400s") if o.asset == a]


def test_repeatability_of_a_straight_line_is_its_noise():
    rng = np.random.default_rng(0)
    s = np.cumsum(rng.uniform(80, 110, 4000))
    assert abs(pt.repeatability(s, 0.03 * s + rng.normal(0, 4, 4000), None) - 4) < 0.25


def test_matches_join_different_training_tools_at_the_same_damage():
    y, tool = np.array([10.0, 12, 11, 60, 90, 24]), np.array(["a", "b", "a", "b", "a", "b"])
    one = np.ones(6)
    pos, neg, amb = matches.affinity(y, tool, one, one, 0.0, 10.0, allowed={"a", "b"})
    assert pos[0, 1] == 1 and pos[0, 2] == 0 and neg[0, 3] and amb[0, 5] and not (pos[amb] > 0).any()
    assert (pos == pos.T).all() and not (neg & (pos > 0)).any()
    soft = matches.affinity(y, tool, one, one, 5.0, 10.0)[0]
    assert 0.5 < soft[0, 1] < 1
    other = matches.affinity(y, tool, one, np.arange(6), 0.0, 10.0)
    assert not (other[0] > 0).any() and not other[1].any()
    with pytest.raises(ContractError):
        matches.affinity(y, tool, one, one, 0.0, 10.0, allowed={"a"})
    assert matches.tolerance() == (10.0, "exploratory") and matches.tolerance(5.0, 4.0) == (8.0, "measured")
    r = matches.report(y, tool, pos, neg, amb)
    assert r["positive_pairs"] == 2 and r["anchors_without_partner"] == 3


def test_the_contrastive_loss_pulls_matches_together_and_skips_the_unmatched():
    y, tool = np.array([10.0, 11, 80, 82, 400]), np.array([0, 1, 0, 1, 0])
    pos, neg, _ = (torch.tensor(v) for v in matches.affinity(y, tool, np.ones(5), np.ones(5), 0.0, 10.0))
    t = torch.tensor(tool)
    good = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1], [1, 1]], requires_grad=True)
    bad = torch.tensor([[1.0, 0], [0, 1], [0, 1], [1, 0], [1, 1]], requires_grad=True)
    a, n = matches.contrastive(good, pos, neg, t)
    b, _ = matches.contrastive(bad, pos, neg, t)
    # what is left in `a` is reading 4 at 45 degrees, a sure negative of both anchors of tool 1: log(1 + exp((0.7071 - 1) / 0.1)) / 2
    assert abs(float(a) - np.log1p(np.exp((0.5 ** 0.5 - 1) / 0.1)) / 2) < 1e-3 and float(b) > 5 and n == 4
    a.backward()
    assert float(good.grad[4].abs().sum()) == 0
    none, k = matches.contrastive(good, torch.zeros(5, 5), neg, t)
    assert k == 0 and float(none) == 0


def test_the_ranking_uses_only_pairs_that_differ_beyond_the_reading_error():
    pos = torch.ones(3, 3) - torch.eye(3)
    r, sd, tool = torch.tensor([0.0, 30.0, 1.0]), torch.full((3,), 5.0), torch.tensor([0, 1, 2])
    good, n = matches.ranking(torch.tensor([0.0, 30, 1]), r, sd, pos, tool, 10.0)
    bad, _ = matches.ranking(torch.tensor([30.0, 0, 29]), r, sd, pos, tool, 10.0)
    assert n == 2 and good < bad


def test_partners_for_the_exchange_come_from_where_they_should():
    rng = np.random.default_rng(0)
    y, tool = rng.uniform(0, 60, 60), np.repeat(np.arange(6), 10)
    pos = matches.affinity(y, tool, np.ones(60), np.ones(60), 0.0, 10.0)[0]
    j = matches.swap(rng, pos, tool)
    ok = j >= 0
    assert (tool[j[ok]] != tool[ok]).all() and (np.abs(y[j[ok]] - y[ok]) <= 10).all()
    phase = np.arange(60) % 4
    k = matches.rotate_within_tool(rng, tool, phase)
    assert (tool[k] == tool).all() and (phase[k] == phase).all() and (k != np.arange(60)).all()


def test_calibration_and_baseline_recover_known_laws():
    rng = np.random.default_rng(0)
    n, tool = 600, np.repeat(np.arange(6), 100)
    W, s = rng.uniform(10, 120, n), rng.uniform(0, 3, n)
    gap = np.tile([0.21, 0.4, 0.78], (n, 1))
    law = np.array([[2, 6, 0.5], [4, 12, 1], [8, 24, 2]])
    y = np.stack([np.column_stack([np.ones(n), W / 100, s]) @ law[j] * gap[:, j] / h for j, h in enumerate((0.2, 0.4, 0.8))], axis=1)
    b = ChangeBaseline().fit(W, s, gap, y + rng.normal(0, 0.5, y.shape), tool)
    assert np.abs(b(W, s) - np.column_stack([np.ones(n), W / 100, s]) @ law.T).max() < 0.6
    t = b(torch.tensor(W)[None], torch.zeros(1, 1, dtype=torch.float64))
    assert np.allclose(t[0].numpy(), b(W, np.zeros(n)))
    raw = np.column_stack([(W - 5) / 1.1, *(rng.normal(0, 5, (3, n)))])
    change = np.column_stack([0.8 * raw[:, 1], rng.normal(0, 5, n), np.full(n, np.nan)]) + rng.normal(0, 1, (n, 3))
    c = Calibrator().fit(np.zeros(n, int), tool, raw, W + rng.normal(0, 3, n), change, SOURCES["synthetic"]).table["force"]
    assert abs(c["slope"] - 1.1) < 0.02 and abs(c["intercept"] - 5) < 1 and abs(c["sd"][0] - 3) < 0.3
    assert abs(c["changes"][0] - 0.8) < 0.05 and c["changes"][1] < 0.15 and np.isnan(c["sd"][3])
