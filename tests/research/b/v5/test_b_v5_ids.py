"""Whose recording a query belongs to is written down by whoever knows it, never read out of the query ID.

The IDs of Nonastreda are `nonastreda/T1R2B1/end`, its assets `nonastreda/T1`; every other data set happens to have the asset in the first two parts. A code that cut the asset out of the ID
dropped every gain label of Nonastreda without a word, and no test noticed, because the synthetic IDs have the simple form too. Here the same forecasts get IDs of the difficult form, and
nothing may change."""
import copy
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wp13_evidence import calibration, common, registry, teacher
from wp13_evidence import train as old
from wp13_evidence.v5 import teachers, train

ROOT = Path(__file__).resolve().parents[4]


def hard(q):
    """synthetic/W1/P3/end -> synthetic/W1R3B3/end"""
    return re.sub(r"^(\w+)/([^/]+)/P(\d+)/", r"\1/\2R\3B\3/", q)


@pytest.fixture(scope="module")
def renamed(shards, small):
    s = copy.copy(small.study.supervision)
    s.rows = {t: {hard(q): r for q, r in rows.items()} for t, rows in s.rows.items()}
    s.spans = {hard(q): v for q, v in s.spans.items()}
    s.brackets, s.entries = ({(name, hard(q)): v for (name, q), v in d.items()} for d in (s.brackets, s.entries))
    return [dict(v, rows=[dict(r, query=[hard(q) for q in r["query"]]) for r in v["rows"]]) for v in shards], s


def test_the_ids_are_of_the_difficult_form(renamed, shards):
    q, key = renamed[0][0]["rows"][0]["query"][0], shards[0]["rows"][0]["query"][0]
    assert q != key and "/".join(q.split("/")[:2]) not in {a for s in shards for a in s["about"]["excluded"] + s["about"]["fit"]}


def test_no_forecast_of_a_teacher_is_lost(renamed, small):
    scope = small.world.scope
    kept = teachers.legal(renamed[0], scope)
    offered = sum(r["asset"] in {a.key for a in scope.fit} for s in renamed[0] for r in s["rows"])
    assert sum(len(s["rows"]) for s in kept) == offered > 0


def test_a_row_about_an_asset_that_its_teacher_knew_is_refused(renamed, small):
    s = renamed[0][0]
    knew = [dict(s, rows=[dict(s["rows"][0], asset=s["about"]["fit"][0])])]
    for call in (lambda: teachers.legal(knew, small.world.scope), lambda: teacher.join(knew, renamed[1], {}, {})):
        with pytest.raises(common.contracts.ContractError, match="held out"):
            call()


def test_a_row_that_names_another_asset_than_its_outcomes_is_refused(renamed, small, facts, table):
    s = renamed[0][0]
    a, b = sorted({r["asset"] for r in s["rows"]})[:2]
    swapped = [dict(s, rows=[dict(r, asset=b) for r in s["rows"] if r["asset"] == a])]
    with pytest.raises(common.contracts.ContractError, match="belongs to"):
        teachers.join(swapped, renamed[1], table.reported, facts, 17, small.world.scope.digest, drawn=1)


def test_labels_and_means_do_not_depend_on_the_form_of_an_id(renamed, shards, small, facts, table):
    t = teachers.join(renamed[0], renamed[1], table.reported, facts, 17, small.world.scope.digest, drawn=3)
    assert {(hard(q), r) for q, r in table.rows} == set(t.rows) and {r.asset for r in t.rows.values()} == {a.key for a in small.world.scope.fit}
    n = len(table.reported["synthetic"])
    for (q, r), v in table.rows.items():  # the drawn horizons have their stream from the ID
        assert np.array_equal(v.gain[:, :n], t.rows[hard(q), r].gain[:, :n], equal_nan=True)
    assert np.allclose(t.means()["synthetic"], table.means()["synthetic"], equal_nan=True)
    for u in (t.shapley(), t.shuffled(17), t.single()):
        assert {k: v.asset for k, v in u.rows.items()} == {k: v.asset for k, v in t.rows.items()}


def test_the_table_of_v3_as_well(renamed, shards, small, table):
    asks = {"synthetic": small.net().plan("synthetic").asks}
    one, two = (teacher.join(s, y, asks, small.study.supervision.fits) for s, y in ((shards, small.study.supervision), renamed))
    assert len(one.rows) == len(two.rows) > 0 and np.allclose(one.means()["synthetic"], two.means()["synthetic"], equal_nan=True)
    assert {k: v.asset for k, v in two.shuffled(17).rows.items()} == {k: v.asset for k, v in two.rows.items()}


def test_the_weights_of_an_update(renamed, small, facts, table):
    """What the domain and the joint stage compute first"""
    t = teachers.join(renamed[0], renamed[1], table.reported, facts, 17, small.world.scope.digest, drawn=3)
    a = small.world.scope.fit[0]
    ids = [q.query_id for q in small.study.timeline(a).queries]
    study = lambda form, y: SimpleNamespace(timeline=lambda _: SimpleNamespace(queries=[SimpleNamespace(query_id=form(q)) for q in ids]), supervision=y)
    draws = [(a, list(range(len(ids))))]
    one, two = train._gain_weights(study(str, small.study.supervision), draws, table, [0]), train._gain_weights(study(hard, renamed[1]), draws, t, [0])
    assert one == two and one
    assert old.chosen_replay([(a, [hard(q) for q in ids])], [1]) == {hard(q): 1 for q in ids}


def test_calibration_weighs_the_real_assets(renamed, shards, small):
    for t in small.study.supervision.tasks:
        one, two = calibration.cross_fitted(shards, small.study.supervision, t), calibration.cross_fitted(*renamed, t)
        assert [v[0] for v in one] == [v[0] for v in two]


def test_a_data_set_without_a_label_stops_the_campaign(small, table):
    """An empty table has the same type as a full one. A data set whose queries have outcomes and whose teachers said nothing about them is a fault, never a result"""
    s = small.study
    count = teachers.covered(table, s.supervision, s.training)
    assert count["synthetic"]["queries"] > 0 and count["synthetic"]["assets"] == len(s.training)
    one = s.training[0].key
    for rows in ({}, {k: v for k, v in table.rows.items() if v.asset != one}):
        with pytest.raises(common.contracts.ContractError, match="no gain label"):
            teachers.covered(SimpleNamespace(rows=rows), s.supervision, s.training)


def test_nobody_reads_an_asset_out_of_an_id():
    """The rule itself, over the whole package"""
    found = [f"{p.name}:{i}" for p in (ROOT / "wp13_evidence").rglob("*.py") for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(r'split\("/"(, 2)?\)\[:2\]', line)]
    assert not found, found


def test_the_real_ids(request):
    """Every query of every real data set belongs to an asset of its own cohort; where the recordings are, on Ruche always"""
    from wp13_evidence.v5 import config, jobs
    try:
        world = jobs.world_of(config.load(ROOT / "configs/research/b/v5/full.yaml"))
        cohorts = dict(world.cohorts)
    except (FileNotFoundError, common.contracts.ContractError) as e:
        pytest.skip(f"no recordings here: {type(e).__name__}")
    assert set(cohorts) == {"nonastreda", "matwi", "nasa", "xjtu", "cwru"}
    assert "nonastreda/T1R" in common.queries(cohorts["nonastreda"].by_asset[sorted(cohorts["nonastreda"].by_asset, key=lambda a: a.key)[0]])[0].query_id
    for name, c in cohorts.items():
        for a, records in c.by_asset.items():
            assert {q.asset for q in common.queries(records)} == {a}, name
    assert registry.tasks_of("nonastreda")
