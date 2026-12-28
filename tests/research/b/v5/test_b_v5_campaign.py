"""The list of a campaign, the files that describe it, its command line and its reports. The numbers of the tiny networks mean nothing."""

import dataclasses
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from wp13_evidence import common, optim, run, scores
from wp13_evidence.v5 import cli, config, cost, design, jobs, model, objectives, report, scoring, teachers, tops, train

ROOT = Path(__file__).resolve().parents[4]
FILES = ROOT / "configs" / "research" / "b" / "v5"


@pytest.fixture(scope="module")
def tiny():
    """The registered campaign on synthetic assets, all arms"""
    c = config.load(FILES / "full.yaml")
    small = c.fixture(list(c.arms["run"]))
    world = jobs.world_of(small)
    return small, world, jobs.plan(small, world, "code:x")


# files

def test_every_campaign_file_is_complete_and_shares_the_tokens():
    """One token job serves them all, and no two campaigns write into the same folder"""
    from wp13_evidence import config as old
    tokens, names = old.load(FILES.parent / "tokens.yaml"), {}
    for path in sorted(FILES.glob("*.yaml")):
        if "version" not in yaml.safe_load(path.read_text(encoding="utf-8")):
            continue
        c = config.load(path)
        names[path.stem] = c.name
        assert c.data["datasets"] == ["synthetic"] or all(set(c.variants(k)) <= set(tokens.variants(k)) for k in ("signal", "image", "text")), path.name
        assert c.fixture().fixture_run and c.primary and c.losses["weights"] == objectives.WEIGHTS
    assert len(set(names.values())) == len(names) >= 9
    assert set(names) == {"full", "profile", "transfer", "setting", "device", "synthetic-task", "synthetic-redundant", "synthetic-xor", "synthetic-null"}
    v100 = yaml.safe_load((FILES / "hardware-v100.yaml").read_text(encoding="utf-8"))
    f = config.load(FILES / "full.yaml")
    other = config.Config({k: v for k, v in f.raw.items() if k not in config.PARTS}, dict({k: f.raw[k] for k in config.PARTS}, hardware=v100))
    assert other.digest != f.digest  # another precision is another campaign


def test_the_files_say_what_was_registered():
    c = config.load(FILES / "full.yaml")
    assert c.losses["weights"] == objectives.WEIGHTS and c.losses["rates"] == optim.RATES and {k: c.losses["epochs"][k] for k in train.EPOCHS} == train.EPOCHS
    assert {k: tuple(v) for k, v in c.losses["grid"].items()} == train.GRID and c.losses["patience"] == 8
    assert set(c.arms["run"]) == set(design.ARMS) and c.arms["waves"][0] == dict(seeds=[17, 43, 101], tiers=[1])
    assert c.folds["folds"] == 10 and c.folds["teachers"]["parts"] == 10 and c.primary == ["life.nonastreda", "wear.nonastreda", "wear.matwi", "damage.matwi", "fault.bearing"]
    p = config.load(FILES / "profile.yaml")
    assert p.losses["weights"] == objectives.WEIGHTS and p.digest != c.digest and p.name != c.name
    base = c.base(dict(signal=512, image=768, text=1024), None)
    for name in set(c.arms["run"]) & set(p.arms["run"]):  # the profile measures the networks of the campaign, not others
        if not design.ARMS[name].legacy and not design.ARMS[name].after:
            of = lambda k: [(s.stage, k.sized(s.model)) for s in design.chain(name, k.base(base["dims"], None), k.losses["weights"])]
            assert of(p) == of(c)


@pytest.mark.parametrize("part,change,message", [("losses", dict(weight=1), "unknown"), ("arms", dict(run=["v5", "v6"]), "unknown arm v6"), ("arms", dict(run=["impute-matching"]), "needs the arm v5"),
                                                 ("folds", dict(folds=5), "triples"), ("hardware", dict(partition="gpu"), "no bf16"), ("losses", dict(weights=dict(tasks=1.0, gains=1.0)), "gains")])
def test_a_wrong_file_is_refused(part, change, message):
    parts = {k: yaml.safe_load((FILES / f"{k}.yaml").read_text(encoding="utf-8")) for k in config.PARTS}
    main = yaml.safe_load((FILES / "full.yaml").read_text(encoding="utf-8"))
    config.Config(main, parts)
    with pytest.raises(ValueError, match=message):
        config.Config(main, dict(parts, **{part: dict(parts[part], **change)}))


def test_a_longer_list_or_another_machine_finds_the_finished_fits(tiny):
    c = config.load(FILES / "full.yaml")
    parts = {k: c.raw[k] for k in config.PARTS}
    main = {k: v for k, v in c.raw.items() if k not in config.PARTS}
    other = config.Config(dict(main, robustness=[]), dict(parts, arms=dict(parts["arms"], run=["v5"]), hardware=dict(parts["hardware"], gpus=1, workers=2)))
    assert other.digest == c.digest
    assert config.Config(main, dict(parts, hardware=dict(parts["hardware"], amp="off"))).digest != c.digest  # another precision gives other numbers
    assert config.Config(main, dict(parts, losses=dict(parts["losses"], patience=9))).digest != c.digest


# list

def test_every_pair_of_parts_is_left_out_by_two_teachers():
    for n, blocks in ((4, 4), (10, 30)):
        t = jobs.triples(n)
        pairs = Counter(p for b in t for p in combinations(b, 2))
        assert len(t) == blocks and all(len(set(b)) == 3 for b in t) and len(pairs) == n * (n - 1) // 2 and set(pairs.values()) == {2}
    with pytest.raises(ValueError):
        jobs.triples(7)


def test_no_teacher_knows_what_its_fold_holds_out(tiny):
    c, world, plan = tiny
    rows, folds = {r.run_id: r for r in plan.rows}, jobs.old.scopes(c, world.assets, None)
    labels = [r for r in plan.rows if r.stage == "labels"]
    assert labels and len(labels) == len({json.dumps(r.scope, sort_keys=True) for r in labels}) * len(c.arms["waves"][0]["seeds"])
    for r in labels:
        scope = jobs.old.to_scope(r.scope)
        out, told = {a.key for a in scope.predict}, Counter()
        for i in r.depends_on:
            t = jobs.old.to_scope(rows[i].scope)
            assert not out & {a.key for a in t.fit}
            for i2 in rows[i].depends_on:  # nor does the pretraining under a teacher
                assert not (out | {a.key for a in t.predict}) & {a.key for a in jobs.old.to_scope(rows[i2].scope).fit}
            told.update({a.key for a in t.predict} & {a.key for a in scope.fit})
        assert set(told) == {a.key for a in scope.fit} and set(told.values()) == {2 * 2}  # two populations, two families
    assert folds


def test_the_list_is_ordered_shared_and_complete(tiny):
    c, _, plan = tiny
    seen = set()
    for r in plan.rows:
        assert not set(r.depends_on) - seen, "a row comes before something that it needs"
        seen.add(r.run_id)
    assert len(seen) == len(plan.rows) == len({r.output for r in plan.rows})
    fits = Counter(r.stage for r in plan.rows)
    assert fits["ssl"] < fits["task"] < len(c.arms["run"])  # arms share what is the same for them
    named = {a["arm"] for a in plan.book["arms"]}
    assert named == set(c.arms["run"])
    v5 = next(a for a in plan.book["arms"] if a["arm"] == "v5")
    rows = {r.run_id: r for r in plan.rows}
    assert [rows[i].stage for i in v5["steps"]] == ["ssl", "task", "utility", "route", "domain", "joint"] and set(v5["predict"]) >= {"v5/natural", "v5-code/natural", "v5-draws64/natural"}
    assert plan.rows[0].stage == "ssl"
    seal = next(r for r in plan.rows if r.stage == "seal")
    assert set(seal.depends_on) == {r.run_id for r in plan.rows if r.stage == "predict"}
    assert next(r for r in plan.rows if r.stage == "score").depends_on == (seal.run_id,)


def test_ids_of_a_list_are_those_of_the_foundation(tiny, tmp_path):
    *_, plan = tiny
    path = plan.write(tmp_path, "jobs")
    again, plain = jobs.read(path), common.manifests.read_rows(path)
    assert [r.run_id for r in again] == [r.run_id for r in plain] == [r.run_id for r in plan.rows] and again[3].record() == plain[3].record()
    assert dataclasses.replace(again[3], seed=5).run_id != again[3].run_id  # a changed row is another one


def test_the_code_of_v5_is_part_of_the_identity(tmp_path, monkeypatch):
    before = run.code_digest()
    folder = tmp_path / "copy"
    for d in ("wp13_evidence", "p14_common"):
        for p in (run.ROOT / d).rglob("*.py"):
            q = folder / p.relative_to(run.ROOT)
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_bytes(p.read_bytes())
    monkeypatch.setattr(run, "ROOT", folder)
    assert run.code_digest() == before
    p = folder / "wp13_evidence" / "v5" / "experts.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# another network\n", encoding="utf-8")
    assert run.code_digest() != before


# weights of the step before

def test_nothing_that_was_learned_gets_lost(tiny):
    c, *_ = tiny
    facts = model.Registry({}, "scope")
    from b_small import World
    w = World("task")
    facts = train.facts_of(w.study, w.readers)
    size = dict(arm=design.SHARED, dims=dict(signal=32, image=16, text=16), dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale", draws=(1, 1), experts=2, graph=1)
    build = lambda seed, **more: model.build_model(dict(size, **more), facts, encoders=facts.features, seed=seed)
    a, b = build(1), build(2)
    state = {k: v for k, v in a.state_dict().items() if not k.startswith("router")}
    out = jobs.carry(b, state, ["backbone", "heads", "experts"], "s", "s")
    assert all(torch.equal(v, a.state_dict()[k]) for k, v in b.state_dict().items() if k in state) and any(k.startswith("router") for k in out["fresh"])
    with pytest.raises(model.Refused, match="missing"):
        jobs.carry(build(3), state, ["backbone", "router"], "s", "s")
    with pytest.raises(model.Refused):
        jobs.carry(build(3), state, ["backbone"], "s", "another scope")
    with pytest.raises(model.Refused, match="another shape"):
        jobs.carry(build(3, experts=3), dict(a.state_dict()), ["router"], "s", "s")


def test_the_matched_transformer_has_as_many_parameters_as_v5():
    """The dense control is no smaller than the candidate, or a gain could come from size alone"""
    from b_small import World
    w = World("task")
    facts = train.facts_of(w.study, w.readers)
    c = config.load(FILES / "full.yaml")
    base = c.base(dict(signal=512, image=768, text=1024), None)
    n = {}
    for arm in ("v5", "v5-dense", "v5-plain"):
        net = model.build_model(dict(design.NEUTRAL, **base, **design.ARMS[arm].model, arm=arm), facts, encoders=facts.features, seed=1)
        n[arm] = sum(p.numel() for p in net.parameters())
    assert n["v5-plain"] < n["v5"] and 0.95 < n["v5-dense"] / n["v5"] < 1.10, n


# command line

@pytest.mark.parametrize("argv,message", [(["--stage", "status", "--manifest", "x", "--device", "cuda"], "does not read --device"), (["--stage", "manifest", "--row", "1"], "does not read --row"),
                                          (["--stage", "train", "--manifest", "x"], "needs --row"), (["--stage", "train", "--manifest", "x", "--row", "0", "--out", "y"], "does not read --out"),
                                          (["--stage", "cost", "--manifest", "x"], "needs --profile"), (["--stage", "train", "--manifest", "x", "--row", "0", "--shard", "0/2"], "unrecognized")])
def test_an_option_that_does_nothing_is_an_error(argv, message, capsys):
    with pytest.raises(SystemExit) as e:
        run.main(["--config", str(FILES / "full.yaml"), *argv])
    assert e.value.code == 2 and message in capsys.readouterr().err


def test_old_configurations_keep_their_commands(capsys):
    with pytest.raises(SystemExit):
        run.main(["--config", str(FILES.parent / "fixture.yaml"), "--stage", "farm"])
    assert "invalid choice" in capsys.readouterr().err
    assert config.version(FILES.parent / "fixture.yaml") == "v3" and config.version(FILES / "full.yaml") == "v5"


def test_a_list_of_other_code_or_settings_is_refused(tiny, tmp_path, monkeypatch):
    c, _, plan = tiny
    path = plan.write(tmp_path, "jobs")
    monkeypatch.setattr(run, "code_digest", lambda: "code:x")
    l = cli.List(c, path)
    assert l.pick("0", ("ssl",)) == 0 and l.pick(l.rows[1].run_id, (l.rows[1].stage,)) == 1
    with pytest.raises(SystemExit, match="is a ssl job"):
        l.pick("0", ("score",))
    tier = l.some(tier=1)
    known = {r.run_id for r in tier}
    assert 0 < len(tier) < len(l.rows) and all(set(r.depends_on) <= known for r in tier)
    monkeypatch.setattr(run, "code_digest", lambda: "code:y")
    with pytest.raises(SystemExit, match="Write a new list"):
        cli.List(c, path)
    monkeypatch.setattr(run, "code_digest", lambda: "code:x")
    other = config.load(FILES / "full.yaml")
    with pytest.raises(SystemExit, match="another configuration"):
        cli.List(other, path)


# cost

def test_the_estimate_follows_the_measurements(tiny, tmp_path):
    c, _, plan = tiny
    rows = [r for r in plan.rows if r.stage not in ("seal", "score", "between")]
    one = dict(update=2.0, validation=5.0, whole=10, rest=3.0, peak=1.0)
    kinds = {cost.key_of(r): dict(one) if r.stage in cli.FITS else dict(update=0.0, validation=0.0, whole=0, rest=7.0, peak=1.0) for r in rows}
    m = cost.Model(dict(kinds=kinds, sizes={}, together={"1": 1.0, "4": 3.0}, gpu="test"), c)
    r = next(r for r in rows if r.stage == "joint")
    cap = c.losses["epochs"]["joint"]
    assert m.bounds(r) == (3 + min(cap, 9) * 25, 3 + cap * 25) and m.gain(6) == 3.0 and m.gain(2) == 1.0
    assert m.bounds(next(r for r in rows if r.stage == "predict")) == (7.0, 7.0)
    e = cost.estimate(m, rows, plan.book["about"], c, tmp_path)
    total = sum(m.bounds(r)[0] for r in rows) / 3600
    assert e["least"]["solo_hours"] == pytest.approx(total) and e["least"]["hours"] >= total / (e["gpus"] * e["gain"]) - 1e-9 and not e["unmeasured"]
    del m.kinds[cost.key_of(r)]
    assert cost.estimate(m, rows, plan.book["about"], c, tmp_path)["unmeasured"]  # said, never guessed
    common.status(tmp_path / r.output, "SUCCEEDED", run_id=r.run_id, seconds=60.0)
    m.learn(rows, tmp_path)
    assert m.seen[cost.key_of(r)] == 60.0


def test_time_on_the_wall_of_a_simple_list():
    @dataclasses.dataclass(frozen=True)
    class R:
        run_id: str
        depends_on: tuple = ()
    rows = [R("a"), R("b"), R("c", ("a",)), R("d", ("c",))]
    about, seconds = {r.run_id: dict(wave=0, tier=1) for r in rows}, dict(a=3600.0, b=3600.0, c=3600.0, d=3600.0)
    assert cost.makespan(rows, about, seconds, 1, 1, 1.0)["hours"] == pytest.approx(4) and cost.makespan(rows, about, seconds, 2, 1, 1.0)["hours"] == pytest.approx(3)
    assert cost.makespan(rows, about, seconds, 1, 2, 1.0)["hours"] == pytest.approx(6) and cost.makespan(rows, about, seconds, 1, 2, 2.0)["hours"] == pytest.approx(3)


# scores of gain laws

def test_one_score_for_all_laws_of_a_gain():
    edges = torch.tensor(scores.GAIN_CELLS, dtype=torch.float64)
    cdf = scores.normal_cells(torch.tensor(0.1), torch.tensor(np.log(0.04)))
    x = torch.distributions.Normal(0.1, 0.2)
    for g in (-7.0, -0.03, 0.0, 0.07, 0.25, 9.0):
        at = int(torch.searchsorted(edges, torch.tensor(g, dtype=torch.float64)))
        lo = x.cdf(edges[at - 1]) if at else torch.tensor(0.0)
        hi = x.cdf(edges[at]) if at < len(edges) else torch.tensor(1.0)
        want = -np.log((1 - scores.GAIN_FLOOR) * float(hi - lo) + scores.GAIN_FLOOR / 20)
        assert float(scores.gain_cells(cdf, torch.tensor(g))) == pytest.approx(want, rel=1e-5)
    # proper: the true law has the lowest mean score
    g = x.sample((40000,)).double()
    score = lambda m, s: float(scores.gain_cells(scores.normal_cells(torch.tensor(m), torch.tensor(2 * np.log(s))).expand(len(g), -1), g).mean())
    assert score(0.1, 0.2) < min(score(0.15, 0.2), score(0.1, 0.3), score(0.1, 0.14), score(0.05, 0.2))
    mass = torch.where(edges < 0, 0.0, 1.0).double()  # a point mass at zero lies in the cell that ends there
    assert float(scores.gain_cells(mass, torch.tensor(0.0))) < 1e-5 and float(scores.gain_cells(mass, torch.tensor(0.005))) > 10


def test_every_kind_of_law_writes_its_distribution(small):
    for law in ("mixture", "gaussian", "mse", "flow", "hurdle"):
        net = small.net(law=law, stir=0.05, draws=(1, 2)).eval()
        with torch.no_grad():
            p = net(small.pack([2, 5])).predicted
        assert p.cdf.shape == (*p.gain.shape, len(scores.GAIN_CELLS)) and bool((p.cdf[..., 1:] >= p.cdf[..., :-1] - 1e-6).all()) and bool(((p.cdf >= 0) & (p.cdf <= 1)).all())
        at = scores.GAIN_CELLS.index(0.1)
        assert torch.allclose(1 - p.cdf[..., at].double(), p.beyond10, atol=1e-6) and bool((p.beyond25 <= p.beyond10 + 1e-9).all() and (p.beyond10 <= p.positive + 1e-9).all())


# tables

def scored(task, arm, losses_, seed=17, views=None, chosen=None, expert=None):
    """Scores of one forecast per asset as `scoring` keeps them"""
    names, l = list(losses_), np.array(list(losses_.values()))
    every = lambda row: np.tile(np.array(row, float), (len(names), 1))
    t = dict(asset=np.array(names), query=np.array([f"{a}/1" for a in names]), seed=np.full(len(names), seed), failed=np.zeros(len(names), bool), loss=l, normalized=l,
             loss_view=every([(views or {}).get(k, np.nan) for k in range(8)])) | ({} if chosen is None else dict(chosen=np.full(len(names), chosen))) | ({} if expert is None else dict(expert=every(expert)))
    return scoring.Scored([dict(means=scoring.means(t), queries=len(names), failed=0, seed=seed, arm=arm)], [t])


def test_tables_compare_the_same_assets_and_sources():
    assets = [f"nonastreda/T{i}" for i in range(1, 9)]
    base = {a: 1.0 + 0.01 * i for i, a in enumerate(assets)}
    better = {a: v - 0.2 - 0.001 * i for i, (a, v) in enumerate(base.items())}
    t = "wear.nonastreda"
    results = {(t, "v5-free", "natural"): scored(t, "v5-free", base), (t, "v5", "natural"): scored(t, "v5", better, views={0: 0.5, 1: 0.9, 7: 0.8}, expert=(0.5, 0.5)),
               (t, "v5-plain", "natural"): scored(t, "v5-plain", {k: v for k, v in base.items() if k != assets[0]}), (t, "subset-loss", "natural"): scored(t, "subset-loss", base, chosen=1.0)}
    cells = report.same_cells(results, report.pairs())
    main = report.compared(cells, {t})
    r = next(r for r in main if r["control"] == "v5-free")
    assert r["improvement"] == pytest.approx(0.2035) and r["assets"] == 8 and r["better"] == 8 and r["holm"] == pytest.approx(2 / 2 ** 8) and not r["changes_sign_without_one"]
    r = next(r for r in main if r["control"] == "v5-plain")
    assert r["assets"] == 7 and r["not_compared"] == 1
    of = report.tables_of(results)
    use, table = of["experts"], {v["arm"]: v for v in of["routing"]}
    assert set(table) == {"v5"}  # without views of its own a forecast has no regret
    assert table["v5"]["regret_against_hindsight"] == pytest.approx(np.mean([better[a] - 0.5 for a in assets])) and table["v5"]["fewer_sources_were_better"] == 1.0
    assert table["v5"]["regret_against_plain"] == pytest.approx(np.mean([better[a] - base[a] for a in assets[1:]]))
    same = {v["arm"]: v for v in report.access(results)}
    assert same["v5"]["same_access"] == pytest.approx(0.9) and same["v5"]["sources"] == 1.0
    assert use[0]["in_use"] == pytest.approx(2.0)
    tested = report.hypotheses(main, [], [])
    assert next(v for v in tested if v["id"] == "V5-H1")["verdict"] == "holds"
    text = report.words(dict(name="x", code="c", config="d" * 20, fixture=True, synthetic=True, failed_jobs=0, missing_arms=[]), tested, main, {t})
    assert "say nothing" in text and "V5-H1" in text


def test_every_arm_is_compared_with_the_one_it_was_registered_against():
    p = report.pairs()
    assert len(p) == len(set(p)) and {a for a, _ in p} == (set(design.ARMS) - {"v5"}) | set(design.VARIANTS)
    for pairs_ in (v[1] for v in report.HYPOTHESES.values()):
        assert all(v in p for v in pairs_), pairs_


def test_chances_are_counted_in_classes():
    g, p = np.array([0.2, 0.3, -0.1, 0.05]), np.array([0.95, 0.95, 0.05, 0.05])
    rows = dict(asset=np.array(["a"] * 4), realized=g, positive=p, beyond10=p, beyond25=p, gain=0 * g)
    t = {(r["threshold"], r["group"]): r for r in report.exceedance(rows)}
    assert t[0.0, 9]["observed"] == 1.0 and t[0.0, 0]["observed"] == 0.5 and t[0.1, 0]["observed"] == 0.0 and t[0.25, 9]["observed"] == 0.5 and t[0.25, 9]["predicted"] == pytest.approx(0.95)


# labels that all folds share

def test_teachers_of_other_folds_are_refused_and_foreign_assets_left_out(small, shards):
    scope = small.world.scope
    keep = tuple(scope.fit[:-1])
    inner = common.splits.FitScope("nested", keep, (scope.fit[-1],), (), 0)
    gone = scope.fit[-1].key
    fine = [s for s in shards if gone in s["about"]["excluded"]]
    out = teachers.legal(fine, inner)
    assert out and all(s["about"]["parent"] == inner.digest and gone not in s["about"]["excluded"] for s in out)
    assert not any(r["query"][0].startswith(gone + "/") for s in out for r in s["rows"])
    with pytest.raises(common.contracts.ContractError, match="holds out"):
        teachers.legal([s for s in shards if gone in s["about"]["fit"]], inner)


def test_shares_of_shapley_add_up_to_the_whole_benefit(table):
    s = table.shapley()
    from wp13_evidence.views import EDGES
    checked = 0
    for k, r in table.rows.items():
        g, h = r.gain[0, 0], s.rows[k].gain[0, 0]
        full = [e for e, (_, b, a) in enumerate(EDGES) if np.isfinite(g[e])]
        if not full or not np.isfinite(h).any():
            continue
        # benefit of everything that arrived along one order
        there = max((EDGES[e][2] for e in full), key=lambda v: bin(v).count("1"))
        at, total = 0, 0.0
        for m in range(3):
            if there >> m & 1:
                e = next(e for e, (n, b, a) in enumerate(EDGES) if n == m and b == at)
                total, at = total + g[e], at | 1 << m
        parts = [next(h[e] for e, (n, *_) in enumerate(EDGES) if n == m and np.isfinite(h[e])) for m in range(3) if there >> m & 1]
        if np.isfinite(total):
            assert sum(parts) == pytest.approx(total, abs=1e-9)
            checked += 1
    assert checked


def test_mean_gains_weigh_assets_equally(table):
    m = table.means()["synthetic"]
    by = {}
    for (q, replay), r in table.rows.items():
        if replay == 0:
            by.setdefault("/".join(q.split("/")[:2]), []).append(np.nanmean(np.where(np.isfinite(r.gain[:, 0, 0]), r.gain[:, 0, 0], np.nan)) if np.isfinite(r.gain[:, 0, 0]).any() else np.nan)
    want = np.nanmean([np.nanmean(v) for v in by.values() if np.isfinite(v).any()])
    assert m[0, 0] == pytest.approx(want)


def test_the_same_teacher_has_no_domain_effect(table):
    found = teachers.between_domains(table, table)["synthetic"]
    assert found["domain"] == 0.0 and found["pairs"]


def test_registered_names():
    assert {n for n, a in design.ARMS.items() if a.after} == set(tops.NAMES) and set(cli.NEEDED) <= set(cli.OPTIONS) and all(set(v) <= set(cli.OPTIONS[k]) for k, v in cli.NEEDED.items())


# documents

def test_the_requirement_table_points_to_real_code_tests_and_arms():
    """A row that claims a test has that test, a row that names an arm has that arm, and what is open says what is missing"""
    import csv
    rows = list(csv.DictReader(open(ROOT / "docs/research/b/v5/requirements.csv", encoding="utf-8")))
    assert len({r["id"] for r in rows}) == len(rows) >= 60
    arms = {*design.ARMS, *design.VARIANTS}
    for r in rows:
        assert not r["module"] or (ROOT / r["module"]).exists(), r["id"]
        assert r["status"] in ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED"), r["id"]
        assert r["fixture"] or r["status"] != "FIXTURE_PASSED", r["id"]
        if r["fixture"]:
            file, name = r["fixture"].split("::")
            assert f"def {name}(" in (ROOT / "tests/research/b" / f"{file}.py").read_text(encoding="utf-8"), r["id"]
        for word in r["experiment"].replace(",", " ").split():
            assert not word.startswith(("v5-", "impute-", "single-")) or word in arms, (r["id"], word)


def test_the_runbook_names_only_what_exists():
    """Files, stages and options of the commands in the runbook for the cluster"""
    import re
    text = (ROOT / "docs/research/b/v5/RUNBOOK-RUCHE.md").read_text(encoding="utf-8")
    assert "@@" not in text
    for path in set(re.findall(r"(?<![\w/$])((?:configs|jobs|scripts|envs|docs)/[\w./-]+\.(?:yaml|sh|sbatch|py|ps1|txt|md))", text)):
        assert (ROOT / path).exists(), path
    for stage, rest in re.findall(r"wp13_evidence\.run --config \S+ --stage (\w+)([^\n`]*)", text):
        assert stage in cli.OPTIONS, stage
        for option in re.findall(r"--([a-z-]+)", rest.split("#")[0]):
            assert option.replace("-", "_") in cli.OPTIONS[stage], (stage, option)
    for arm in set(re.findall(r"`((?:v5|v4|impute|single|subset|life)-[a-z0-9-]+)`", text)):
        assert arm in {*design.ARMS, *design.VARIANTS} or (ROOT / "configs/research/b/v5" / f"{arm}.yaml").exists() or arm == "v5-p14", arm


def test_a_job_ends_when_the_cluster_says_so_and_not_before(monkeypatch):
    """Regression: an end that lay in the past, as a wrong clock or a copied variable gives it, sent the farm home before its first fit"""
    now = time.time()
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(now + 500)))
    assert cli.deadline(24) == int(now + 500)
    for said in ("0", "", str(int(now - 500))):
        monkeypatch.setenv("SLURM_JOB_END_TIME", said)
        assert now + 3600 <= cli.deadline(1) < now + 3700


def test_the_fixture_on_a_card_has_the_precision_of_the_campaign(monkeypatch):
    """Regression: it always ran in full precision, so the first job on Ruche would not have shown an operation that bf16 refuses"""
    whole, seen = config.load(ROOT / "configs/research/b/v5/full.yaml"), []

    class Stop(Exception):
        pass

    def out_of(small, a):
        seen.append(small.hardware["amp"])
        raise Stop
    monkeypatch.setattr(cli, "out_of", out_of)
    for device in ("cpu", "cuda", "cuda:0", None):
        with pytest.raises(Stop):
            cli.fixture(whole, SimpleNamespace(arms="v5", device=device))
    assert seen == ["off", "bf16", "bf16", "off"] and whole.hardware["amp"] == "bf16"
