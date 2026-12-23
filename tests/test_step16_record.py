"""The complete record of the final model: same forecasts as sealed, one joint belief, honest warnings."""

import json

import numpy as np
import pytest
from scipy.special import gammainc

from scripts import forecast as command
from scripts.predict_outer import OUT
from wp10_hcdg import dynamics, record, train
from wp10_hcdg.adapters import source
from wp10_hcdg.dynamics import Process, clock
from wp10_hcdg.eval import BIN_EDGES
from wp10_hcdg.survival import SurvivalTable, reweight

FIELDS = {"query_id", "model", "cutoff", "limit_um", "state", "state_without_force", "remaining_life_s", "limit_reached_within",
          "survival_at_s", "built_up_from", "evidence", "not_used", "scenario", "alive", "flags", "total_life_s", "numerics", "compute_ms"}


@pytest.fixture(scope="module")
def run():
    """One tool of a fold without a tool photo, which is quick to rebuild."""
    hidden = set(train._HIDDEN)
    yield command.final("nonastreda/T3")
    train._HIDDEN.clear(), train._HIDDEN.update(hidden)
    for f in (train.series, train._end, train.head_rows, train._ridge, train.fit_head, train._life_ridge, train.fit_life):
        f.cache_clear()


def test_the_command_repeats_the_sealed_forecast(run):
    f, records = run
    old = next(d for d in (json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("fold-*.json")) if d["tool"] == "nonastreda/T3")
    for k in ("mean", "median", "lo", "hi", "survival", "wear", "rate"):
        assert np.allclose(f[k], old["models"]["final"][k], rtol=0, atol=1e-6), k
    assert [[[e["source"], *e["events"]] for e in r["evidence"]] for r in records] == [t["used"] for t in old["trace"]]


def test_every_record_is_complete_and_plain(run):
    for r in json.loads(json.dumps(run[1])):
        assert set(r) == FIELDS
        assert set(r["remaining_life_s"]) == {"mean", "q05", "q10", "q50", "q90", "q95"}
        q = [r["remaining_life_s"][k] for k in ("q05", "q10", "q50", "q90", "q95")]
        assert q == sorted(q)
        assert "nonastreda/T3" not in r["model"]["trained_on"] and len(r["model"]["trained_on"]) == 9
        roots = [x for e in r["evidence"] for x in e["roots"]]
        assert len(roots) == len(set(roots))  # each recording counts once
        for state in (r["state"], r["state_without_force"]):
            assert state["wear_um"]["q05"] <= state["wear_um"]["mean"] <= state["wear_um"]["q95"]
            assert -1 <= state["correlation"] <= 1


def test_records_use_only_what_was_released(run):
    order = {e["event_id"]: e["release_order"] for e in train.tool_events("nonastreda/T3")[0]}
    for r in run[1]:
        now = order[r["query_id"]]
        assert all(order[e] <= now for x in r["evidence"] for e in x["events"])
        assert all(order[e] <= now for e in r["not_used"])


def test_the_command_has_no_label_of_its_tool(run):
    assert "nonastreda/T3" in train._HIDDEN
    with pytest.raises(PermissionError):
        train._end(train.heads.Spec("force", (("force_abs", 0),)), "nonastreda/T3")


def belief(g, seed=1):
    """An arbitrary belief over rate and wear, partly above the limit."""
    r = np.random.default_rng(seed)
    p = np.exp(-0.5 * ((g.wear - 80) / 18) ** 2)[None] * np.exp(-0.5 * ((np.log(g.rate) - 3.5) / 0.4) ** 2)[:, None]
    p = p * r.uniform(0.7, 1.3, p.shape)
    return p / p.sum()


@pytest.mark.parametrize("c", [1.0, 1.5])
def test_force_updates_wear_and_rate_by_the_same_rule_as_the_curve(c):
    """Against a direct sum over crossing intervals for each wear and rate. What is left is the interpolation error of
    the survival table: it must be small and fall by about four when the table is twice as fine."""
    process, s0 = Process(c, 0.4, 6.0), 1500.0
    g = dynamics.grid(c)
    p = belief(g)
    log = -0.5 * ((s0 / 1000 + (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2000 - 2.4) / 0.35) ** 2
    crossed = -0.5 * ((s0 / 1000 - 2.4) / 0.35) ** 2
    rows, nodes = np.arange(0, len(g.rate), 6), np.arange(60, 219, 12)  # nodes below the limit
    d = clock((s0 + BIN_EDGES) / 1000, c) - clock(s0 / 1000, c)
    x = (110.0 - g.wear[nodes])[None] / (process.kappa * g.rate[rows][:, None])
    s = np.stack([np.ones_like(x) if v == 0 else gammainc(v / process.kappa, x) for v in d])
    mass = np.concatenate([-np.diff(s, axis=0), s[-1:]])
    direct = p[np.ix_(rows, nodes)] * np.tensordot(np.exp(np.append(log, log[-1])), mass, axes=(0, 0))
    error = []
    for knots in (120, 240):
        table = SurvivalTable(g, process, 110.0, train.LONGEST_S, knots)
        got = table.with_life(p, s0, BIN_EDGES, log, crossed)
        assert got.sum() == pytest.approx(1) and got.min() >= 0
        mine = got[np.ix_(rows, nodes)]
        error.append(np.abs(mine / mine.sum() - direct / direct.sum()).max())
        # both updates must agree on the probability that the limit is already reached
        below = got[:, :table.n] * table.f[0].reshape(len(g.rate), table.n)
        assert 1 - below.sum() == pytest.approx(1 - reweight(table(p, s0, BIN_EDGES), log, crossed)[0], abs=1e-3)
    assert error[0] < 5e-4 and error[1] < error[0] / 3


def test_uninformative_life_evidence_changes_nothing():
    process = Process(1.25, 0.4, 6.0)
    g = dynamics.grid(1.25)
    table, p = SurvivalTable(g, process, 110.0, train.LONGEST_S), belief(g)
    got = table.with_life(p, 900.0, BIN_EDGES, np.zeros(len(BIN_EDGES) - 1), 0.0)
    assert np.allclose(got, p, atol=1e-12)


def test_a_short_life_reading_means_more_wear_and_more_speed():
    process = Process(1.0, 0.4, 6.0)
    g = dynamics.grid(1.0)
    table, p, s0 = SurvivalTable(g, process, 110.0, train.LONGEST_S), belief(g), 1500.0
    ends = s0 / 1000 + (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2000

    def after(life):
        q = table.with_life(p, s0, BIN_EDGES, -0.5 * ((ends - life) / 0.3) ** 2, -0.5 * ((s0 / 1000 - life) / 0.3) ** 2)
        b = record.flt.belief(q, g, process, s0)
        return b["wear_um"]["mean"], b["speed_um_per_ks"]["mean"]
    short, long = after(1.8), after(3.5)
    assert short[0] > long[0] and short[1] > long[1]


def test_stored_check_covers_all_ten_tools():
    r = json.loads((source.ROOT / "docs/hcdg/results/step-16-reproduced.json").read_text(encoding="utf-8"))
    assert len(r["tools"]) == 10 and r["same_evidence"] and r["largest_difference"] < 1e-6
