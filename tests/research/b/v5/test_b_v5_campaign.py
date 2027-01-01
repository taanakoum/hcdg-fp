"""The list of a campaign, the files that describe it, its command line and its reports. The numbers of the tiny networks mean nothing."""

import dataclasses
import json
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from wp13_evidence import common, optim, run, scores
from wp13_evidence.v5 import cli, config, cost, design, farm, jobs, model, objectives, report, scoring, teachers, tops, train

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
    assert set(names) == {"full", "profile", "transfer", "setting", "device", "synthetic-task", "synthetic-redundant", "synthetic-xor", "synthetic-null", "rehearsal", "rehearsal-transfer"}
    v100 = yaml.safe_load((FILES / "hardware-v100.yaml").read_text(encoding="utf-8"))
    f = config.load(FILES / "full.yaml")
    other = config.Config({k: v for k, v in f.raw.items() if k not in config.PARTS}, dict({k: f.raw[k] for k in config.PARTS}, hardware=v100))
    assert other.digest != f.digest  # another precision is another campaign


def test_the_rehearsal_is_the_whole_campaign_in_small(tiny):
    """What check.sbatch runs on the cluster: the recordings, encoders, precision and objective of the campaign, every arm, one of each kind of disturbance"""
    c, whole = config.load(FILES / "rehearsal.yaml"), config.load(FILES / "full.yaml")
    assert c.fixture_run and set(c.arms["run"]) == set(design.ARMS) == set(whole.arms["run"]) and {t for w in c.arms["waves"] for t in w["tiers"]} == {a.tier for a in design.ARMS.values()}
    assert (c.data, c.encoders, c.losses["weights"], c.hardware["amp"], c.primary) == (whole.data, whole.encoders, whole.losses["weights"], whole.hardware["amp"], whole.primary)
    kinds = lambda v: {"_".join(s.split("_")[:2]) if s.startswith("corrupt") else s.split("_")[0] for s in v}
    assert kinds(c.robustness) == kinds(whole.robustness) and c.arms["audit"] and c.arms["explain"] and c.folds["teachers"]["domains"]
    plan = jobs.plan(c, tiny[1], "code:x")  # on a small world, for the shape of the list
    of, rows = {a["arm"]: a for a in plan.book["arms"]}, {r.run_id: r for r in plan.rows}
    assert rows[of["single-life-nonastreda"]["steps"][-1]].budget["tasks"] == ["life.nonastreda"]  # no synthetic stand-in on real recordings
    assert {r.stage for r in plan.rows} == {"pretrain", "ssl", "teacher", "labels", *jobs.STEPS, "train", "gain", "top", "predict", "audit", "explain", "seal", "score"}  # `between` needs several data sets
    small, moved = config.load(FILES / "rehearsal-transfer.yaml"), config.load(FILES / "transfer.yaml")
    assert small.fixture_run and small.arms["transfer"]["ways"] == moved.arms["transfer"]["ways"] and small.folds["by"] == moved.folds["by"] == "dataset"


def test_the_rehearsal_says_every_reason_and_fails(tiny, tmp_path, monkeypatch, capsys):
    """A failed row does not hide the ones after it: the seal, the scores and the tables are tried as well, and the command ends with all reasons"""
    c, world, plan = tiny
    rows = [r for r in plan.rows if r.stage in ("ssl", "seal", "score")]
    tried, states = [], ["ready"]

    class Job:
        def __init__(self, config, rows, row, *_):
            self.row = row

        def run(self):
            tried.append(self.row.stage)
            if self.row.stage == "seal":
                raise RuntimeError("a leak")
    monkeypatch.setattr(cli, "manifest", lambda *a, **k: "jobs.jsonl")
    monkeypatch.setattr(cli, "List", lambda *a: SimpleNamespace(rows=rows, about={}, root=tmp_path, folder=tmp_path))
    monkeypatch.setattr(cli, "supervise", lambda *a: (SimpleNamespace(board=None), dict(done=1)))
    monkeypatch.setattr(cli.farm, "status", lambda *a: ({}, dict(x="no gradient"), {}))
    monkeypatch.setattr(cli.farm, "states", lambda *a: {rows[0].run_id: states[0]})
    monkeypatch.setattr(jobs, "world_of", lambda *a: world)
    monkeypatch.setattr(jobs, "Job", Job)
    monkeypatch.setattr(report, "write", lambda *a: tried.append("report"))
    rehearsal = config.load(FILES / "rehearsal.yaml")
    a = SimpleNamespace(arms=None, device="cpu", out=str(tmp_path), retry=None, threads=1, require_cuda=None, workers=1)
    with pytest.raises(SystemExit, match="not finished"):
        cli.fixture(rehearsal, a)
    assert not tried
    states[0] = "failed"
    with pytest.raises(SystemExit) as e:
        cli.fixture(rehearsal, a)
    assert tried == ["seal", "score", "report"] and "no gradient" in str(e.value) and "a leak" in str(e.value) and str(e.value).startswith("2 rows failed")
    with pytest.raises(SystemExit, match="names its arms itself"):
        cli.fixture(rehearsal, SimpleNamespace(arms="v5"))


def test_the_files_say_what_was_registered():
    c = config.load(FILES / "full.yaml")
    assert c.losses["weights"] == objectives.WEIGHTS and c.losses["rates"] == optim.RATES and {k: c.losses["epochs"][k] for k in train.EPOCHS} == train.EPOCHS
    assert {k: tuple(v) for k, v in c.losses["grid"].items()} == train.GRID and c.losses["patience"] == 8
    assert set(c.arms["run"]) == set(design.ARMS) and c.arms["waves"][0] == dict(seeds=[17, 43, 101], tiers=[1], robustness=False)
    assert {(s, t) for w in c.arms["waves"][1:] if "only" not in w for s in w["seeds"] for t in w["tiers"]} == {(17, 1), (17, 2), (17, 3), (17, 4)}
    seeds = {n: {s for w in c.arms["waves"] if a.tier in w["tiers"] and n in w.get("only", [n]) for s in w["seeds"]} for n, a in design.ARMS.items()}
    assert all(seeds[n] == {17, 43, 101} for _, sides, _ in report.HYPOTHESES.values() for pair in sides for n in pair)  # no registered hypothesis rests on one seed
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

def test_the_teachers_of_a_fold_miss_the_part_that_judges_it():
    """A fold tests on part t and selects on its partner. Every other part is missed by two of the populations that miss both, so every training asset has labels"""
    blocks = jobs.blocks(10)
    assert len(blocks) == len(set(blocks)) == 30 and all(len(set(b)) == 4 for b in blocks) and set(Counter(p for b in blocks for p in b).values()) == {12}
    for t in range(10):
        own = [b for b in blocks if t in b and t ^ 1 in b]
        assert len(own) == 8 and Counter(p for b in own for p in b if p not in (t, t ^ 1)) == dict.fromkeys(set(range(10)) - {t, t ^ 1}, 2)
    assert all(Counter(p for b in jobs.blocks(4) if t in b and t ^ 1 in b for p in b if p not in (t, t ^ 1)) == dict.fromkeys(set(range(4)) - {t, t ^ 1}, 1) for t in range(4))
    with pytest.raises(ValueError):
        jobs.blocks(7)


def test_no_teacher_knows_what_its_fold_holds_out(tiny):
    c, world, plan = tiny
    rows, folds = {r.run_id: r for r in plan.rows}, jobs.old.scopes(c, world.assets, None)
    labels = [r for r in plan.rows if r.stage == "labels"]
    for weighted in ({}, dict(censoring=True)):  # one table of each kind per scope and seed
        own = [r for r in labels if r.budget == weighted]
        assert own and len(own) == len({json.dumps(r.scope, sort_keys=True) for r in own}) * len(c.arms["waves"][0]["seeds"])
    for r in labels:
        scope = jobs.old.to_scope(r.scope)
        judges = {a.key for a in jobs.validation_of(c, world.assets, scope, r.seed)}
        out, told = {a.key for a in scope.predict} | judges, Counter()
        for i in r.depends_on:
            t = jobs.old.to_scope(rows[i].scope)
            assert not out & {a.key for a in t.fit}
            for i2 in rows[i].depends_on:  # nor does the pretraining under a teacher
                assert not (out | {a.key for a in t.predict}) & {a.key for a in jobs.old.to_scope(rows[i2].scope).fit}
            told.update({a.key for a in t.predict} & {a.key for a in scope.fit})
        train = {k: n for k, n in told.items() if k not in judges}
        assert judges and set(train) == {a.key for a in scope.fit} - judges and set(train.values()) == {2}  # one population in a fixture, two families
        assert {told[k] for k in judges & {a.key for a in scope.fit}} == {len(r.depends_on)}  # every teacher speaks about the assets that judge, and nobody learns from that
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
    audits = [r for r in plan.rows if r.stage == "audit"]
    assert set(seal.depends_on) == {r.run_id for r in plan.rows if r.stage == "predict"} | {r.run_id for r in audits}
    assert Counter(r.candidate for r in audits) == Counter(c.arms["run"])  # every arm, also those of V3 and the small networks on a finished one
    assert next(r for r in plan.rows if r.stage == "score").depends_on == (seal.run_id,)


def test_nothing_is_sealed_while_an_audit_says_leak(tiny, tmp_path):
    """Regression: the audits ran beside the campaign, and a wave was sealed and scored whatever they had found"""
    from wp13_evidence.v5 import farm
    whole = config.load(FILES / "full.yaml")
    small = whole.fixture(["v5-plain"])
    small.values["output"] = str(tmp_path)
    plan = jobs.plan(small, tiny[1], "code:x")
    seal, audit = (next(r for r in plan.rows if r.stage == k) for k in ("seal", "audit"))
    board = farm.Board(tmp_path / small.name / "farm", "test")
    for r in plan.rows:
        if r.stage == "predict":
            board.fail(r.run_id, "code", "no forecast")
    job = jobs.Job(small, plan.rows, seal, tiny[1])
    with pytest.raises(RuntimeError, match="audit .* is waiting"):
        job.run_seal()
    said = tmp_path / audit.output / "gradient_audit.json"
    problem = dict(module="utility.head.weight", loss="tasks", stage="joint", verdict="leak")
    common.write(said, json.dumps(dict(problems=[problem])))
    board.fail(audit.run_id, "code", "FloatingPointError: 1 parts do not learn as intended")
    with pytest.raises(common.contracts.ContractError, match="1 leaks"):
        job.run_seal()
    assert not (job.folder / "index.json").exists()
    common.write(said, json.dumps(dict(problems=[dict(problem, verdict="no effect")])))  # any other finding is named and stops nobody
    assert job.run_seal()["failed_audits"] == 1
    index = json.loads((job.folder / "index.json").read_text(encoding="utf-8"))
    assert [(a["arm"], a["state"], a["problems"]) for a in index["audits"]] == [("v5-plain", "failed", 1)] and len(index["missing"]) == sum(r.stage == "predict" for r in plan.rows)


# what single arms change

def chains(*names):
    c = config.load(FILES / "full.yaml")
    base = c.base(dict(signal=256, image=384, text=1024), None)
    return [design.chain(n, base, c.losses["weights"]) for n in names]


def test_sparse_routing_comes_after_dense_routing():
    v5, *sparse = chains("v5", "v5-top2", "v5-top2-hard")
    for a, way in zip(sparse, ("top2", "top2-hard")):
        assert a[:-1] == v5[:-1] and [s.stage for s in a] == list(design.STAGES) and a[-1].model["weights"] == way


def test_an_arm_without_pretraining_never_sees_a_pretext_task(tiny):
    v5, bare, apart = chains("v5", "v5-nossl", "v5-ssl-apart")
    assert [s.stage for s in bare] == list(design.STAGES[1:]) and bare[-1].weights["ssl"] == 0 and v5[-1].weights["ssl"] == 0.2
    assert apart[0].more == dict(terms=["mask"], apart=True) and apart[0].model == v5[0].model and apart[-1].weights["ssl"] == 0.2
    c, world, plan = tiny
    rows, of = {r.run_id: r for r in plan.rows}, {a["arm"]: a for a in plan.book["arms"]}
    first = rows[of["v5-nossl"]["steps"][0]]
    assert first.stage == "task" and first.depends_on == () and jobs.Job(c, plan.rows, first, world).before() == ({}, dict(trained=[], steps=[], scope=jobs.old.to_scope(first.scope).digest))
    job = jobs.Job(c, plan.rows, rows[of["v5-nossl"]["steps"][-1]], world)
    assert job.pretext(None) is None
    assert not set(of["v5-ssl-apart"]["steps"]) & set(of["v5"]["steps"])
    terms = {n: job.terms(rows[of[n]["steps"][0]]) for n in ("v5", "v5-ssl-apart", "v5-ssl-shuffled", "v5-ssl-source0", "v5-ssl-source1", "v5-ssl-source2")}
    assert terms["v5"] == dict(terms=("mask", "retrieval", "next"), apart=False, sources=None, shuffled=False) and terms["v5-ssl-apart"] == dict(terms=("mask",), apart=True, sources=None, shuffled=False)
    assert terms["v5-ssl-shuffled"] == dict(terms["v5"], shuffled=True) and all(terms[f"v5-ssl-source{k}"]["sources"] == (k,) for k in range(3))
    assert len({of[n]["steps"][0] for n in terms}) == len(terms)  # six pretrainings


def test_an_arm_with_another_encoder_reads_with_it_and_its_teachers_do_not(tiny):
    """The files of the token cache do not say which encoder made them, so an exchanged encoder must never ask them"""
    c, plain, _ = tiny
    world, specs = jobs.world_of(c), jobs.specs(plain)
    world._readers = {k: jobs.Reader(specs[n], cache=object()) for k, n in dict(signal="mantis", image="dinov2", text="qwen3").items()}
    plan = jobs.plan(c, world, "code:x")
    rows, of = {r.run_id: r for r in plan.rows}, {a["arm"]: a for a in plan.book["arms"]}
    for arm, kind, name in (("v5-multiscale", "signal", "multiscale"), ("v5-patches", "image", "patches"), ("v5-words", "text", "words")):
        own = [rows[i] for i in (*of[arm]["steps"], *of[arm]["predict"].values())] + [r for r in plan.rows if r.stage == "audit" and r.candidate == arm]
        assert not {r.run_id for r in own} & set(of["v5"]["steps"]) and design.ARMS[arm].readers[kind] == (name, specs[name].dim)
        for r in own:
            job = jobs.Job(c, plan.rows, r, world)
            assert job.readers[kind].spec.name == name and job.readers[kind].cache is None and job.digests == r.inputs
            assert all(job.readers[k] is world.readers[k] for k in world.readers if k != kind)
            assert "model" not in r.budget or r.budget["model"]["dims"] == {**jobs.dims(world), kind: specs[name].dim} and (r.budget["model"]["native_signal"] == "multiscale") == (kind == "signal")
        labels = [i for i in rows[of[arm]["steps"][2]].depends_on if rows[i].stage == "labels"]
        assert labels == [i for i in rows[of["v5"]["steps"][2]].depends_on if rows[i].stage == "labels"] and rows[labels[0]].inputs == {k: r.spec.digest for k, r in world.readers.items()}


def test_an_arm_that_is_told_less_of_a_clause(tiny):
    """Clauses stand in for a lost feed, so the arms are looked at where one was lost, in their list as well as here"""
    from wp13_evidence import history
    c, world, _ = tiny
    c = config.load(FILES / "full.yaml").fixture(["v5", "v5-text-none", "v5-text-settings", "v5-text-numbers"])
    c.values["robustness"] = ["silent_2", *design.LOST]
    plan = jobs.plan(c, world, "code:x")
    rows, of, seen = {r.run_id: r for r in plan.rows}, {a["arm"]: a for a in plan.book["arms"]}, {}
    for arm, a in of.items():
        assert {k.split("/")[1] for k in a["predict"]} >= {"natural", *design.LOST} and ("silent_2" in str(a["predict"])) == (arm == "v5")
        for i in (a["steps"][0], a["steps"][-1], a["predict"][f"{arm}/{design.LOST[0]}"]):
            s = jobs.Job(c, plan.rows, rows[i], world).study()
            asset = s.training[0]
            j, variants = history.tested(world.cohorts[asset.dataset], asset, design.LOST[0])
            b = s.pack(s.reveals(asset, None, (design.LOST[0], j, variants, {})))
            text = [g for g in b.items if g.kind == "text"]
            now = (b.counts["text"] > 0, any(bool(g.valid.any()) for g in text), any(bool(g.numbers_valid.any()) for g in text), any(float(g.values.abs().sum()) > 0 for g in text), int(b.mask_valid.sum()))
            assert seen.setdefault(arm, now) == now
    assert seen["v5"][:4] == (True, True, True, True) and seen["v5-text-numbers"] == (True, False, True, False, seen["v5"][4]) and seen["v5-text-settings"] == (True, False, False, False, seen["v5"][4])
    assert seen["v5-text-none"][:4] == (False, False, False, False) and seen["v5-text-none"][4] < seen["v5"][4]  # a source that was there only as a clause is gone


def test_the_disturbances_wait_for_the_primary_answer(tiny):
    """Wave 0 holds the registered comparison alone; the scenarios of the same networks come with the comparisons, without a new fit"""
    c, world, _ = tiny
    parts = {k: c.raw[k] for k in config.PARTS}
    c = config.Config({k: v for k, v in c.raw.items() if k not in config.PARTS}, dict(parts, arms=dict(parts["arms"], run=["v5-plain", "v5-dense"], explain=None, waves=[dict(seeds=[17, 43], tiers=[1], robustness=False), dict(seeds=[17], tiers=[1])])))
    plan = jobs.plan(c, world, "code:x")
    late = [r for r in plan.rows if plan.book["about"][r.run_id]["wave"] == 1 and r.stage not in ("seal", "score")]
    assert {(r.stage, r.scenario, r.seed) for r in late} == {("predict", "silent_2", 17)} and len(late) == 2 and len(plan.book["arms"]) == 4
    assert {k for a in plan.book["arms"] if a["seed"] == 17 for k in a["predict"]} >= {"v5-plain/natural", "v5-plain/silent_2"}
    seals = [r for r in plan.rows if r.stage == "seal"]
    assert not {r.run_id for r in late} & set(seals[0].depends_on) and {r.run_id for r in late} <= set(seals[1].depends_on)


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


def test_the_other_matched_transformer_is_counted_and_never_guessed(tiny):
    """The dense control of equal operations: its depth comes from a count on real packs. Without the number a list says so, and no farm starts the wave"""
    c, world, plan = tiny
    whole = config.load(FILES / "full.yaml")
    assert whole.arms["flop_layers"] is None
    base = whole.base(dict(signal=256, image=384, text=1024), None)
    with pytest.raises(ValueError, match="flop_layers"):
        design.chain("v5-dense-flops", base)
    assert all(s.model["layers"] == 23 for s in design.chain("v5-dense-flops", base, layers=23)) and design.chain("v5-dense-flops", base, layers=17)[-1].model == design.chain("v5-dense", base)[-1].model
    about = dict(plan.book["about"], **{r.run_id: dict(size="base") for r in plan.rows if r.stage == "joint"})
    n = cost.matched(c, SimpleNamespace(rows=plan.rows, about=about), world)
    got = n["one_layer"] + (n["layers"] - 1) * n["each_more"]
    assert n["v5"] > n["one_layer"] > 0 and n["each_more"] > 0 and abs(got - n["v5"]) <= n["each_more"] / 2


def test_a_farm_does_not_start_a_wave_without_the_counted_arm(tiny, tmp_path, monkeypatch):
    c, world, _ = tiny
    parts = {k: c.raw[k] for k in config.PARTS}
    c = config.Config({k: v for k, v in c.raw.items() if k not in config.PARTS}, dict(parts, arms=dict(parts["arms"], run=["v5-plain", "v5-dense-flops"], flop_layers=None, explain=None, waves=[dict(seeds=[17], tiers=[1]), dict(seeds=[17], tiers=[2])])))
    plan = jobs.plan(c, world, "code:x")
    assert plan.book["uncounted"] == {"v5-dense-flops": 1} and {a["arm"] for a in plan.book["arms"]} == {"v5-plain"}
    monkeypatch.setattr(run, "code_digest", lambda: "code:x")
    monkeypatch.setattr(cli, "supervise", lambda *a, **more: (SimpleNamespace(sick=False), dict(done=1)))
    a = SimpleNamespace(manifest=plan.write(tmp_path, "jobs"), wave=0, tier=None, retry=None, profile=None, workers=1)
    assert cli.work(c, a) == dict(done=1)
    for wave in (1, None):
        a.wave = wave
        with pytest.raises(SystemExit, match="flop_layers"):
            cli.work(c, a)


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


def test_a_second_campaign_shares_the_gpu_and_what_was_read(tiny, tmp_path, monkeypatch):
    """`--also`: both lists go to one farm, each with its own settings, its own measured loads and its own estimates; the data are read once"""
    c, world, plan = tiny
    other = config.load(FILES / "setting.yaml").fixture(["v5-plain"])
    beside = jobs.world_of(other, world)
    assert beside.cohorts is world.cohorts and beside.readers is world.readers and beside.config is other
    changed = config.load(FILES / "full.yaml").fixture(["v5-plain"])
    changed.values["data"] = dict(changed.data, root="elsewhere")
    assert jobs.world_of(changed, world).cohorts is not world.cohorts
    beside.warm()  # what a farm does before it forks: the facts behind the scales are there for every asset
    assert all(set(k.raw_facts) == set(k.assets) for k in world.cohorts.values())
    monkeypatch.setattr(run, "code_digest", lambda: "code:x")
    first, second = plan.write(tmp_path / "one", "jobs"), jobs.plan(other, beside, "code:x").write(tmp_path / "two", "jobs")
    monkeypatch.setattr(config, "load", lambda path: other)
    row = next(r for r in plan.rows if r.stage == "joint")
    kind = dict(update=1.0, validation=1.0, whole=1, rest=1.0, peak=2.0, held=3.0)
    (tmp_path / "profile.json").write_text(json.dumps(dict(kinds={cost.key_of(row): kind}, sizes={}, together={"1": 1.0}, gpu="test", held={},
                                                           packs={cost.key_of(row): dict(stage="joint", size="base", gain={"1": 1.0, "4": 3.0})})), encoding="utf-8")
    got = {}

    def supervise(config, l, rows, world, a, workers, seconds=None, load=None, more=()):
        got.update(lists=[(config.name, l, rows, world), *((m[0].name, *m[1:]) for m in more)], workers=workers, seconds=seconds, load=load)
        return SimpleNamespace(sick=False), {}
    monkeypatch.setattr(cli, "supervise", supervise)
    a = cli.checked(["--config", "x", "--stage", "farm", "--manifest", str(first), "--also", "other.yaml", str(second), "--profile", str(tmp_path / "profile.json"), "--wave", "1"])
    cli.work(c, a)
    (n1, l1, rows1, w1), (n2, l2, rows2, w2) = got["lists"]
    assert (n1, n2) == (c.name, other.name) and n1 != n2 and l1.root != l2.root and rows1 and rows2 and w2.cohorts is w1.cohorts and w2.config is other
    assert got["workers"] == int(c.hardware["cpus"])  # with measured loads the cores are the limit and not a number from a file
    assert got["load"](row) == farm.Load(cost.key_of(row), cost.promise(3.0), 1 / 4, 4 / 3) and got["seconds"](row) > 0
    fit = next(r for r in rows2 if r.stage in cli.FITS and r.run_id not in {x.run_id for x in rows1})
    assert got["load"](fit).share == 1 / 4  # of the second list, answered with its own sizes
    with pytest.raises(SystemExit):
        cli.checked(["--config", "x", "--stage", "status", "--manifest", "y", "--also", "a", "b"])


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
    total, apart = sum(m.bounds(r)[0] for r in rows) / 3600, sum(m.bounds(r)[0] for r in rows if plan.book["about"][r.run_id]["size"] == "cpu") / 3600
    assert e["least"]["solo_hours"] == pytest.approx(total) and not e["unmeasured"] and 0 < apart < total / 50  # labels take a core and nothing of a GPU
    assert e["least"]["hours"] >= (total - apart) / (e["gpus"] * e["gain"]) - 1e-9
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


def test_a_full_gpu_is_planned_by_measured_loads():
    """Eight forecasts side by side take as long as the measured slowness says, and a large fit beside them waits for room"""
    from types import SimpleNamespace as Bag
    rows = [Bag(run_id=f"p{i}", depends_on=(), stage="predict") for i in range(16)] + [Bag(run_id="big", depends_on=(), stage="joint")]
    about, seconds = {r.run_id: dict(wave=0, tier=1, size="large" if r.run_id == "big" else "base") for r in rows}, {r.run_id: 3600.0 for r in rows}
    load = lambda r: farm.Load("big", 20.0, 1.0, 1.0) if r.run_id == "big" else farm.Load("p", 2.0, 1 / 8, 2.0)
    e = cost.makespan(rows, about, seconds, 1, 6, 3.0, load=load, memory=38.0)
    assert e["hours"] == pytest.approx(2 + 2 + 1) and e["filled"] == pytest.approx(1.0) and e["solo_hours"] == pytest.approx(17)
    assert cost.makespan(rows, about, seconds, 2, 6, 3.0, load=load, memory=38.0)["hours"] == pytest.approx(3)
    tight = cost.makespan(rows, about, seconds, 1, 6, 3.0, load=load, memory=8.0)  # memory for four forecasts only
    assert tight["hours"] == pytest.approx(4 * 2 + 1) and tight["filled"] < 1


def test_the_load_of_a_fit_comes_from_what_was_measured_nearest_to_it(tmp_path):
    from types import SimpleNamespace as Bag
    row = lambda i, stage, arm="v5", width=1: Bag(run_id=i, stage=stage, candidate=arm, budget=dict(model=dict(width=width)) if stage == "joint" else {}, output=f"x/{i}")
    joint, other, forecast, route, large = row("a", "joint"), row("b", "joint", width=2), row("c", "predict"), row("d", "route", "v4"), row("e", "joint", width=9)
    about = {r.run_id: dict(size="large" if r is large else "base") for r in (joint, other, forecast, route, large)}
    pack = lambda r, size, gain: {cost.key_of(r): dict(stage=r.stage, size=size, gain=gain)}
    said = dict(kinds={cost.key_of(joint): dict(peak=2.0, held=4.0)}, held={"joint/base": 6.0},
                packs=pack(joint, "base", {"1": 1.0, "2": 1.9, "3": 2.5, "4": 2.55}) | pack(forecast, "base", {"1": 1.0, "4": 3.5, "8": 5.0}))
    l = cost.Loads(said, about, 6)
    assert cost.best({"1": 1.0, "2": 1.9, "3": 2.5, "4": 2.55}) == (3, 2.5)  # the fourth fit brings nothing that is worth its memory
    assert l(joint) == farm.Load(cost.key_of(joint), cost.promise(4.0), 1 / 3, 3 / 2.5) and l(forecast).share == 1 / 8 and l(forecast).gigabytes is None
    assert l(other).gigabytes == cost.promise(6.0) and l(other).share == 1 / 3 and l(route).share == 1 / 3 == l(large).share
    assert cost.Loads(dict(said, packs={}), about, 6)(joint).share == 1 / 6
    common.status(tmp_path / other.output, "SUCCEEDED", run_id="b", held_bytes=9 * 2 ** 30, peak_bytes=2 ** 30)
    assert l.learn([other, route], tmp_path)(other).gigabytes == cost.promise(9.0)  # a whole campaign sees longer histories than a profile


def test_copies_of_a_fit_are_asked_until_more_of_them_do_worse(tmp_path):
    """k copies at once, each in its own folder; an answer is kept, so a profile that ran out of time goes on"""
    from types import SimpleNamespace as Bag

    @dataclasses.dataclass(frozen=True)
    class R:
        run_id: str = "a"
        stage: str = "joint"
        candidate: str = "v5"
        output: str = "x/a"
        budget: dict = dataclasses.field(default_factory=dict)
    begun, c, l = [], Bag(name="x"), Bag(rows=[R()], root=tmp_path, folder=tmp_path / "x")
    speed = {1: 2.0, 2: 1.5, 3: 1.1, 4: 0.6}

    def copies(monkey_rows):
        def begin(index, log):
            begun.append(index)
            return Bag(outcome=lambda: ("finished", None))
        return begin
    made, replace = [], dataclasses.replace
    cost_replace = lambda r, **k: made.append(replace(r, **k)) or made[-1]
    old, cost.dataclasses.replace = cost.dataclasses.replace, cost_replace
    rate, cost.rate = cost.rate, lambda folder: speed[int(folder.name.split("-")[1])]
    try:
        got = cost.together(c, l, None, R(), (1, 2, 3, 4, 6, 8), 5.0, Bag(device="cpu", threads=1), copy=copies(None))
        assert got == {"1": 2.0, "2": 3.0, "3": pytest.approx(3.3), "4": pytest.approx(2.4)} and len(begun) == 10 == len({m.output for m in made})  # six and eight at once were not asked
        assert begun[:3] == [1, 1, 2]  # behind the rows of the list
        assert cost.together(c, l, None, R(), (1, 2, 3, 4, 6, 8), 5.0, Bag(device="cpu", threads=1), copy=copies(None)) == got and len(begun) == 10
    finally:
        cost.dataclasses.replace, cost.rate = old, rate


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
    text = report.words(dict(name="x", code="c", config="d" * 20, fixture=True, synthetic=True, failed_jobs=0, unfinished_jobs=0, missing_arms=[]), tested, main, {t})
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
    proofs = {r["id"]: r["proof"] for r in csv.DictReader(open(ROOT / "docs/research/b/v5/conformance.csv", encoding="utf-8"))}
    for r in rows:
        for said in re.findall(r"\bP\d+\.\d+", r["evidence"]):  # a line of the plan that names the same test
            assert r["fixture"].replace("::", ".py::") in proofs[said], (r["id"], said)
        assert not r["module"] or (ROOT / r["module"]).exists(), r["id"]
        assert r["status"] in ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED"), r["id"]
        assert r["fixture"] or r["status"] != "FIXTURE_PASSED", r["id"]
        if r["fixture"]:
            file, name = r["fixture"].split("::")
            assert f"def {name}(" in (ROOT / "tests/research/b" / f"{file}.py").read_text(encoding="utf-8"), r["id"]
        for word in r["experiment"].replace(",", " ").split():
            assert not word.startswith(("v5-", "impute-", "single-")) or word in arms, (r["id"], word)


def test_the_runbook_counts_the_same_rows_everywhere():
    """The waves add up to the campaign, for rows, fits and forecasts, and the entry for the shared list of experiments has the same totals"""
    text, entry = ((ROOT / "docs/research/b" / f).read_text(encoding="utf-8") for f in ("v5/RUNBOOK-RUCHE.md", "integration/experiments.md"))
    number = lambda v: int(v.replace(",", ""))
    total = {name: [number(v) for v in n] for name, *n in re.findall(r"^\| [^|]+ \| `([\w{},-]+)\.yaml`[^|]* \| [^|]+ \| (?:[^|]*\. )?([\d,]+) rows: ([\d,]+) fits(?:, ([\d,]+) sets of forecasts)?", text, re.M)}
    waves = re.findall(r"^\| \d \| [^|]+ \| [^|]+ \| ([\d,]+) rows: ([\d,]+) fits(?:, ([\d,]+) sets of forecasts)? \|$", text, re.M)
    assert len(waves) == 5 and total["full"] == [sum(number(w[i] or "0") for w in waves) for i in range(3)]
    listed = {name: number(n) for name, n in re.findall(r"`v5/([\w*-]+)\.yaml` \| ([\d,]+)", entry)}
    for name in ("full", "transfer", "setting", "device", "profile"):
        assert listed[name] == total[name][0], name


def test_the_runbook_names_only_what_exists():
    """Files, stages and options of the commands in the runbook for the cluster"""
    text = (ROOT / "docs/research/b/v5/RUNBOOK-RUCHE.md").read_text(encoding="utf-8")
    assert "@@" not in text and not re.search(r"--(?:config|out|manifest|profile) +(?:--|\n)|`/(?:checks|reports|rehearsal)|OUT=/", text)  # a variable that got lost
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
