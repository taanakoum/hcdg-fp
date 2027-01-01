"""The list of fits of a V5 campaign and how each of them runs.

    pretrain   history encoder of V3 without labels: for the teachers and for the controls of V3
    ssl        history encoder of a V5 arm
    teacher    a plain network that never saw some assets, and its sealed forecasts of all views of them
    labels     the gains that the teachers really had, for the training assets of one fold
    task .. joint   the steps of `train`, shared between arms as `design.chain` says
    train, gain     plain network and arms of V3, run by the code of V3
    top        a small network on a finished one (imputation, choice of a subset, lifetimes by flow matching)
    predict    sealed forecasts of held-out assets
    adapt      the same after a few labelled assets of a new data set or device, in one of the ways of `transfer`
    embed      states of these assets for probes
    audit      which loss reaches which tensor, on the finished network
    seal, score     list of all seals of a wave, then the outcomes, in another process

A fit is identified by everything that can change its result, so a finished one is found again whatever list names it.
"""

import dataclasses
import json
import multiprocessing
import os
import pickle
import time
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from .. import common, controls, evaluate, explanations, history, optim, pretrain, registry, teacher
from .. import jobs as old
from .. import train as plain
from ..config import ARMS as OLD_ARMS
from ..encoders import Reader, on
from ..study import Study
from . import alerts, design, explain, model as models, native as encoders, scoring, teachers, train, transfer
from .config import Config

SMALL, BASE, LARGE = "small", "base", "large"
GPU = ("pretrain", "ssl", "teacher", "task", "utility", "warm", "route", "domain", "joint", "train", "gain", "top", "predict", "adapt", "embed", "audit", "explain")
SEALED = ("predict", "adapt", "embed")
STEPS = ("task", "utility", "warm", "route", "domain", "joint")


# splits

def blocks(parts):
    """Parts that a population of teachers leaves out. A fold tests on part t and selects on its partner t ^ 1, so a teacher may label for it only if it missed
    both. Among ten parts every other part is then left out by exactly two such populations, and one set of teachers serves all folds. Four parts are for fixtures:
    one population."""
    if parts == 4:
        return [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    if parts != 10:
        raise ValueError(f"no design for {parts} parts")
    pairs, out = [(2 * i, 2 * i + 1) for i in range(5)], []
    for i, p in enumerate(pairs):
        out += [(*p, *q) for q in pairs[i + 1:]]
        o = [pairs[(i + n) % 5] for n in range(1, 5)]
        out += [(*p, o[k][0], o[(k + 1) % 4][1]) for k in range(4)]
    return sorted(tuple(sorted(b)) for b in out)


def parts_of(assets, n):
    """Part of every asset: the n-th of each data set, as in the folds"""
    by, out = {}, {}
    for a in assets:
        by.setdefault(a.dataset, []).append(a)
    for v in by.values():
        out |= {a: i % n for i, a in enumerate(v)}
    return out


def validation_of(config, assets, scope, seed):
    """Assets of a scope that judge and never train. A fold by asset takes the partner of its test part, the same one for every seed and arm: the teachers of the fold
    have missed it as well. A data set that has no such part (fewer than ten assets), or fewer than two assets beside it, trains with all it has and is not judged
    in this fold. Other scopes, also those of the teachers themselves, draw their assets once per scope as V3 does."""
    t = config.folds["teachers"]
    if t["design"] == "nested" or scope.role == "nested" or scope.fold is None:
        return old.validation_of(config, scope, seed)
    of, by = parts_of(assets, t["parts"]), {}
    for a in scope.fit if config.folds["validation"] else ():
        by.setdefault(a.dataset, []).append(a)
    return tuple(a for v in by.values() if sum(of[a] != scope.fold ^ 1 for a in v) > 1 for a in v if of[a] == scope.fold ^ 1)


def populations(config, assets, scope):
    """[(number, FitScope)] of the teachers that may label the training assets of a scope. None of them knows an asset that the scope tests or selects on. With
    blocks the same scopes come out for every fold; nested ones are made for the training assets of one scope, and say what they think of its validation assets too."""
    t = config.folds["teachers"]
    if t["design"] == "nested":
        v = validation_of(config, assets, scope, 0)
        rest = common.splits.FitScope(scope.role, tuple(a for a in scope.fit if a not in v), scope.predict, scope.sealed, scope.fold)
        return [(k, common.splits.FitScope("nested", s.fit, tuple(a for a in scope.fit if a in s.predict or a in v), s.sealed, s.fold)) for k, s in enumerate(teacher.folds(rest, t["held"], t["groups"]))]
    of, out = parts_of(assets, t["parts"]), []
    for k, block in enumerate(blocks(t["parts"])):
        if scope is None or scope.fold in block and scope.fold ^ 1 in block:
            out.append((k, common.splits.FitScope("nested", tuple(a for a in assets if of[a] not in block), tuple(a for a in assets if of[a] in block), (), k)))
    return out


def world_of(config, like=None):
    """Cohorts and readers of the campaign. The numbered replays have one seed for all fits: teachers and students of every seed have to speak of the same ones.
    like: world of another campaign; what both read in the same way is not read twice"""
    w = old.World(config)
    w._cohorts = like.cohorts if like is not None and like.config.data == config.data else {k: dataclasses.replace(c, replay_seed=0) for k, c in w.cohorts.items()}
    if like is not None and like.config.encoders == config.encoders:
        w._readers = like.readers
    return w


def native(world):
    return "multiscale" if world.readers["signal"].spec.name == "multiscale" else None


def dims(world):
    d = {k: r.spec.dim for k, r in world.readers.items()}
    return dict(d, signal=(world.config.model["shrink"] or {}).get("dim", 256)) if native(world) else d


def specs(world):
    return registry.encoder_registry(old.ROOT / world.config.encoders["registry"])


# the list

class Row(common.manifests.RunRow):
    """A row of the foundation that computes its ID once: a list has thousands of rows, and planner and farm ask for their IDs all the time"""

    @cached_property
    def run_id(self):
        return super().run_id

    @classmethod
    def of(cls, row, run_id=None):
        out = cls(**{f.name: getattr(row, f.name) for f in dataclasses.fields(row)})
        if run_id is not None:
            out.__dict__["run_id"] = run_id
        return out


def read(path):
    """Rows of a list. The foundation has compared every row with its ID; the IDs are taken over."""
    rows = common.manifests.read_rows(path)
    ids = [json.loads(line)["run_id"] for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [Row.of(r, i) for r, i in zip(rows, ids, strict=True)]


@dataclasses.dataclass
class Plan:
    rows: list
    book: dict  # what a run ID means: {"arms": [...], "about": {run ID: [wave, tier, size]}}

    def write(self, folder, name):
        """The list and its book. The list is never changed; a longer one gets another name and finds the finished fits again"""
        rows = Path(folder) / f"{name}.jsonl"
        common.manifests.write_rows(rows, self.rows)
        common.write(rows.with_suffix(".book.json"), json.dumps(self.book, indent=1, sort_keys=True) + "\n")
        return rows


def plan(config, world, code):
    """All fits in an order in which each comes after what it needs. The first wave that asks for a fit owns it."""
    say, rows, about, arms, kept, places, uncounted = common.contracts.plain, {}, {}, [], {}, {}, {}
    assets, base, wave, tier = world.assets, config.base(dims(world), native(world)), 0, 0
    inputs, others = {k: r.spec.digest for k, r in world.readers.items()}, specs(world)
    f, t = config.folds, config.folds["teachers"]

    def add(stage, scope, seed, needs=(), candidate="", scenario="natural", size=BASE, reads=inputs, **budget):
        if scope not in places:
            places[scope] = say(scope)
        row = Row("b-v5", stage, config.digest, places[scope], int(seed), scenario, candidate, budget, reads, tuple(r.run_id for r in needs), code)
        if row.run_id not in rows:
            rows[row.run_id] = Row.of(dataclasses.replace(row, output=f"{config.name}/{stage}/{row.run_id}"), row.run_id)
            about[row.run_id] = dict(wave=wave, tier=tier, size=size)
        return rows[row.run_id]

    def pretrained(scope, seed):
        return [add("pretrain", scope, seed, size=SMALL)] if config.losses["epochs"]["ssl"] else []

    def taught(scope):
        """Teachers of a scope: attention with every seed, and the second family with the first ones, on the same pretraining"""
        if scope in kept:
            return kept[scope]
        out = kept[scope] = []
        for k, s in populations(config, assets, scope):
            for i, seed in enumerate(t["seeds"]):
                seed = common.manifests.stream_seed(seed, what="teacher") % 2 ** 31
                pre = pretrained(s, seed)
                out.append(add("teacher", s, seed, pre, size=SMALL, family="attention", number=i))
                if i < t["concat"]:
                    out.append(add("teacher", s, seed, pre, size=SMALL, family="concat", number=i))
        return out

    def here(more):
        """On synthetic assets the only task of an arm is the synthetic one of the same type"""
        if "tasks" in more and config.data["datasets"] == ["synthetic"]:
            more = dict(more, tasks=[t.name for t in registry.TASKS if t.covers("synthetic") and t.type in {registry.task(n).type for n in more["tasks"]}])
        return more

    groups = None if f["by"] == "asset" else old.group_of(world, f["by"])
    folds = old.scopes(config, assets, groups)
    for wave, w in enumerate(config.arms["waves"]):
        for tier in sorted(w["tiers"]):
            names = [n for n in config.arms["run"] if design.ARMS[n].tier == tier and n in w.get("only", config.arms["run"])]
            for n in [n for n in names if design.ARMS[n].matched and not config.arms["flop_layers"]]:  # said in the book, and no farm starts the wave without it
                uncounted.setdefault(n, wave), names.remove(n)
            for scope in folds:
                for seed in w["seeds"]:
                    last = {}
                    for name in names:
                        a = design.ARMS[name]
                        size = LARGE if a.model.get("dim", 0) >= 512 or a.matched and (config.arms["flop_layers"] or 0) > 17 or "native" in a.model or "signal" in a.readers else SMALL if a.legacy or a.model.get("dim", 384) <= 256 else BASE
                        text = dict(text=a.text) if a.text else {}
                        steps, reads = [], dict(inputs, **{k: others[n].digest for k, (n, _) in a.readers.items()})
                        if a.legacy:
                            network = add("train", scope, seed, pretrained(scope, seed), size=SMALL)
                            network = add("gain", scope, seed, (network, *(taught(scope) if a.legacy != "plain" else ())), a.legacy, size=SMALL)
                            steps = [network.run_id]
                        elif a.after:
                            under = last.get(a.after) or next(r for r in arms if (r["arm"], r["fold"], r["seed"]) == (a.after, scope.fold, seed))
                            table = add("labels", scope, seed, taught(scope), size="cpu")
                            network = add("top", scope, seed, (rows[under["steps"][-1]], table), name, size=SMALL)
                            steps = [*under["steps"], network.run_id]
                        else:
                            network = None
                            for s in design.chain(name, base, config.losses["weights"], config.arms["flop_layers"]):
                                needs = () if network is None else (network,)
                                needs += (add("labels", scope, seed, taught(scope), size="cpu", **(dict(censoring=True) if a.censoring else {})),) if s.labels else ()
                                network = add(s.stage, scope, seed, needs, size=size, reads=reads, model=say(config.sized(s.model)), labels=s.labels, weights=s.weights, **here(s.more))
                                steps.append(network.run_id)
                        scenarios = [*config.scenarios, *(v for v in config.robustness if v in a.scenarios or tier == 1 and w.get("robustness", True))]
                        few = dict(draws=4) if config.fixture_run else {}  # the number of draws is all that costs there
                        kinds = {name: {}, **{v: dict(o, **{k: n for k, n in few.items() if k in o}) for v, (of, o) in design.VARIANTS.items() if of == name}}
                        found = {}
                        for label, options in kinds.items():
                            for scenario in scenarios if label == name else ["natural"]:
                                found[f"{label}/{scenario}"] = add("predict", scope, seed, (network,), label, scenario, size=size, reads=reads, **options, **text)
                        if config.arms["audit"] and scope is folds[0] and seed == w["seeds"][0]:  # every arm, also those of V3 and the small networks on a finished one
                            add("audit", scope, seed, (network, *([rows[i] for i in network.depends_on if rows[i].stage == "labels"])), name, size=size, reads=reads, **text)
                        if config.arms["explain"] and name in config.arms["explain"]["arms"]:
                            add("explain", scope, seed, (network,), name, size=size, reads=reads, **{k: v for k, v in config.arms["explain"].items() if k != "arms"})
                        said = {k: r.run_id for k, r in found.items()}
                        before = next((r for r in arms if (r["arm"], r["fold"], r["seed"]) == (name, scope.fold, seed)), None)
                        if before is None:
                            arms.append(dict(arm=name, fold=scope.fold, seed=seed, steps=steps, predict=said, wave=wave, tier=tier))
                        else:  # an earlier wave has fitted it: only the forecasts are new
                            before["predict"] |= said
                        last[name] = before or arms[-1]
            if config.arms["transfer"]:
                o = config.arms["transfer"]
                for r in [r for r in arms if r["wave"] == wave and r["tier"] == tier and r["arm"] in o["arms"]]:
                    scope, network = folds[[s.fold for s in folds].index(r["fold"])], rows[r["steps"][-1]]
                    for d in sorted({a.dataset for a in scope.predict}):
                        held = tuple(a for a in scope.predict if a.dataset == d)
                        for way, draw, size, support, evaluation in transfer.plan(o, held) if len(held) > 1 else ():
                            target = common.splits.FitScope("transfer", support or scope.fit, evaluation, (), scope.fold)
                            more = dict(budgets=o["budgets"], draws=o["draws"]) if way == "embed" else dict(epochs=o["epochs"], steps=o["steps"])
                            add("embed" if way == "embed" else "adapt", target, r["seed"], (network,), f"{r['arm']}/{way}", size=about[network.run_id]["size"], way=way, draw=draw, support=size, **more)
        for scope in folds:
            for c in config.arms["controls"]:
                add("predict", scope, 0, (), c, size="cpu")
        done = [r for r in rows.values() if r.stage in SEALED or r.stage == "audit"]  # every wave scores all that is sealed by then, so that its tables compare all arms; a leak stops the seal
        everywhere = common.splits.FitScope("development", folds[0].fit, folds[0].predict, (), folds[0].fold)
        index = add("seal", everywhere, 0, done, f"wave {wave}", size="cpu")
        add("score", everywhere, 0, (index,), f"wave {wave}", size="cpu")
    if t["domains"] and t["design"] == "triples" and len(world.cohorts) > 1:
        without, wave, tier, seed = [], len(config.arms["waves"]), 3, common.manifests.stream_seed(t["seeds"][0], what="teacher") % 2 ** 31
        for k, s in populations(config, assets, None):  # the same teachers without one data set, in turn: how far does a gain depend on what else was learned from?
            gone = sorted(world.cohorts)[k % len(world.cohorts)]
            less = common.splits.FitScope("nested", tuple(a for a in s.fit if a.dataset != gone), tuple(a for a in s.predict if a.dataset != gone), (), k)
            without.append(add("teacher", less, seed, pretrained(less, seed), size=SMALL, family="attention", number=0, without=gone))
        everyone = common.splits.FitScope("development", assets, (), (), None)
        ordinary = [r for r in rows.values() if r.stage == "teacher" and r.budget["family"] == "attention" and not r.budget.get("without")]
        last = [r for r in rows.values() if r.stage == "score"][-1]  # it reads the outcomes of all assets, so every comparison comes before it
        add("between", everyone, 0, (last, *ordinary, *without), size="cpu")
    return Plan(list(rows.values()), dict(arms=arms, uncounted=uncounted, about=about, name=config.name, digest=config.digest, code=code, waves=[dict(w) for w in config.arms["waves"]]))


# what an arm is not told

class Muted:
    """A text encoder that says that there is a clause, but not what it says. numbers: these stay readable, with their units"""

    def __init__(self, reader, numbers):
        self.reader, self.spec, self.raw, self.numbers = reader, reader.spec, reader.raw, numbers

    def read(self, payload, variant="clean", hidden=None):
        n = self.reader.read(payload, variant, hidden)
        gone = {} if self.numbers or n.numbers is None else dict(numbers=np.zeros_like(n.numbers), numbers_valid=np.zeros_like(n.numbers_valid))
        return dataclasses.replace(n, values=np.zeros_like(n.values), valid=np.zeros_like(n.valid), hidden=np.zeros_like(n.hidden), **gone)


# one fit

def carry(net, state, trained, scope, said):
    """Weights of the step before. Every tensor of a part that has learned has to be there; the parts that are new keep their fresh weights, by name in the report."""
    own = net.state_dict()
    allowed = [n for n in own if n in state and state[n].shape == own[n].shape]
    have, of = set(allowed), {}
    for g, modules in net.groups().items():
        ids = {id(p) for m in modules for p in [*m.parameters(), *m.buffers()]}
        of[g] = [n for n, p in [*net.named_parameters(), *net.named_buffers()] if id(p) in ids and n in own]
    lost = [n for g in trained for n in of.get(g, []) if n not in have]
    if lost:
        raise models.Refused(f"the step before has learned {sorted(trained)}, but {lost[:3]} are missing or have another shape")
    return models.start_from(net, state, allowed, said, scope)


class Job(old.Job):
    """Runs one row. What a stage of V3 needs comes from `legacy`, the same campaign as V3 writes it down."""

    def __init__(self, config, rows, row, world, device="cpu", stop_after=None):
        super().__init__(config, rows, row, world, device, stop_after)
        self.legacy = None

    def about(self, **more):
        r = self.row
        return dict(track="b-v5", stage=r.stage, run_id=r.run_id, config_digest=r.config_digest, code=r.code, seed=r.seed, candidate=r.candidate, parents=list(r.depends_on), inputs=r.inputs, **(dict(scope=self.scope.digest, schema=common.contracts.SCHEMA_VERSION) | more))

    def _old(self):
        """The runner of V3 on the same row and folder"""
        c = self.config.legacy()
        world = old.World(c)
        world._cohorts, world._readers = self.world.cohorts, self.world.readers
        return _Old(c, self.rows.values(), self.row, world, self.device, self.stop_after, self)

    def study(self, scope=None, fitted=None, validation=None, native="frozen"):
        """native: how the network that reads this study treats its pretrained encoders"""
        c, scope, text, readers = self.config, scope or self.scope, self.row.budget.get("text"), encoders.readers(on(self.readers, self.device), native)
        v = validation_of(c, self.world.assets, scope, self.row.seed) if validation is None else validation
        if text in ("settings", "numbers"):
            readers = dict(readers, text=Muted(readers["text"], text == "numbers"))
        return Study(self.world.cohorts, scope, readers, self.row.budget.get("tasks") or c.tasks, v, fitted, "none" if text == "none" else c.data["derived"])

    def run(self):
        """A question that the data cannot answer is no failure of the code: it is written down as BLOCKED, with the reason"""
        try:
            return super().run()
        except common.contracts.Unsupported as e:
            common.status(self.folder, "BLOCKED", run_id=self.row.run_id, stage=self.row.stage, reason=str(e), device=self.device)
            return common.manifests.get_status(self.folder)

    @cached_property
    def readers(self):
        """The encoders that this row names. One that an arm exchanges works without the cache, whose files hold the tokens of the registered encoder."""
        found = dict(self.world.readers)
        for k, d in self.row.inputs.items():
            if d != found[k].spec.digest:
                found[k] = Reader(next(s for s in specs(self.world).values() if s.digest == d))
        return found

    @property
    def digests(self):
        return {k: r.spec.digest for k, r in self.readers.items()}

    def step_folder(self):
        return self.folder / "work" / self.row.stage

    def terms(self, row):
        """The pretext tasks of a pretraining, as `pretrain` wants them"""
        b = row.budget
        return dict(terms=tuple(b.get("terms", self.config.losses["terms"])), apart=b.get("apart", False), sources=tuple(b["sources"]) if "sources" in b else None, shuffled=b.get("shuffled", False))

    # history encoders

    def run_pretrain(self):
        return self._old().run_pretrain()

    def run_ssl(self):
        s, c = self.study(), self.config
        net = train.new_history(models.Config(arm=design.SHARED, **dict(self.row.budget["model"])), self.row.seed)
        found, result, support = pretrain.fit(s, net, c.schedule("ssl"), self.row.seed, self.step_folder(), device=self.device, stop_after=self.stop_after, patterns=c.losses["patterns"], literal=True, **self.terms(self.row), **c.batch)
        if result is None:
            return None
        blobs = {"weights.pt": plain.dump({f"backbone.{k}": v.cpu() for k, v in found.backbone.state_dict().items()}), "pretext.pt": plain.dump(old._cpu(found.state_dict()))}
        d = common.checkpoint(self.folder / "checkpoint", blobs, self.about(version="b-v5/1", scope=s.scope.digest, train_scope=s.train_scope.digest, schema=common.contracts.SCHEMA_VERSION,
                                                                            scales=plain._plain(s.fitted.record()), trained=["backbone"], model=self.row.budget["model"]))
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support))
        return dict(checkpoint=d, epoch=result.epoch, validation=result.best)

    # teachers

    def run_teacher(self):
        """A plain network of V3, of one of two families, and its forecasts of the assets that it never saw. No label of theirs is read."""
        o, b = self._old(), self.row.budget
        s = self.study()
        size = dict(o.world.size(), fusion=b["family"])
        c = o.config
        m, result, support = plain.plain(s, o.world.dims(), c.schedule("plain", c.teacher["epochs"]), self.row.seed, o.backbone_state(), c.plain["tune"], self.step_folder(), self.device, c.model["inputs"], size=size,
                                         stop_after=self.stop_after, mix=c.mix, **c.batch)
        if result is None:
            return None
        d = plain.save_model(self.folder / "checkpoint", m, s, self.about(scope_note="nested teacher", family=b["family"]))
        found = [x for a in self.scope.predict for x in teacher.forecast(m, s, a, 0, self.config.replays, device=self.device)]
        said = dict(parent=self.scope.digest, fit=[a.key for a in self.scope.fit], excluded=[a.key for a in self.scope.predict], checkpoint=d, seed=self.row.seed, number=b["number"], family=b["family"],
                    without=b.get("without"), code=self.row.code, config=self.row.config_digest)
        teacher.write_shard(self.folder / "shard", found, said, m.fits)
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support))
        return dict(checkpoint=d, epoch=result.epoch, validation=result.best, forecasts=sum(len(x["query"]) for x in found))

    def shards(self):
        """What the teachers of this row said about the training assets of its scope, checked asset by asset"""
        return teachers.legal([teacher.read_shard(p / "shard") for p in self.needs("teacher")], self.scope, validation_of(self.config, self.world.assets, self.scope, self.row.seed))

    def asks(self, facts):
        """{data set: what its queries are asked}. A held-out data set may share no task with the training assets; no teacher says anything about it"""
        return {d: models.asked(facts.fits, d) for d in self.world.cohorts if any(registry.task(t).covers(d) for t in facts.fits)}

    def run_labels(self):
        """Only here do the sealed forecasts of the teachers meet the outcomes of the training assets"""
        s = self.study()
        facts = train.facts_of(s, self.world.readers)
        t = teachers.join(self.shards(), s.supervision, self.asks(facts), facts, self.row.seed, self.scope.digest, self.config.losses["drawn"], self.row.budget.get("censoring", self.config.losses["censoring"]), s.training,
                          1 if self.config.fixture_run or self.config.folds["teachers"]["held"] == 1 and self.config.folds["teachers"]["design"] == "nested" else 2)  # the profile asks for one
        t.log["covered"] = teachers.covered(t, s.supervision, s.training)  # {data set: assets and queries with a label}; refuses an asset that lost all of them
        d = common.checkpoint(self.folder / "table", {"table.pkl": pickle.dumps(t, protocol=5)}, self.about(scope=self.scope.digest, log=plain._plain(t.log)))
        self.write("disagreement.json", t.spread())
        return dict(table=d, **{k: v for k, v in t.log.items() if isinstance(v, int)})

    def run_between(self):
        """How far a gain depends on the other data sets that a teacher learned from, beside the noise of a new start. A description, never a label."""
        rows = [self.rows[i] for i in self.row.depends_on if self.rows[i].stage == "teacher"]
        self.needs("teacher")
        s = self.study(validation=())
        facts = train.facts_of(s, self.world.readers)
        asks = self.asks(facts)
        say = lambda some: teachers.join(teachers.legal([teacher.read_shard(self.root / r.output / "shard") for r in some], self.scope), s.supervision, asks, facts, 0, self.scope.digest, self.config.losses["drawn"])
        found = teachers.between_domains(say([r for r in rows if not r.budget.get("without")]), say([r for r in rows if r.budget.get("without")]))
        self.write("between.json", found)
        return dict(datasets=len(found))

    def table(self, kind="teachers"):
        found = self.needs("labels")
        if not found:
            return None
        blobs, *_ = common.artifacts.load_checkpoint(found[0] / "table", dict(scope=self.scope.digest))
        t = pickle.loads(blobs["table.pkl"])  # written by `run_labels`; its digest was checked a line above
        if kind == "one":
            return t.single()
        if kind == "family":
            return t.only(lambda family, seed, part: family == "attention")
        return dict(teachers=lambda: t, shuffled=lambda: t.shuffled(self.row.seed), shapley=t.shapley)[kind]()

    # steps of a V5 arm

    def before(self):
        """(tensors, about) of the step that this one goes on from; nothing for the first step of an arm without pretraining"""
        for i in self.row.depends_on:
            r = self.rows[i]
            if r.stage in ("ssl", *STEPS):
                self.needs(r.stage)
                blobs, about, _ = common.artifacts.load_checkpoint(self.root / r.output / "checkpoint", dict(scope=self.scope.digest))
                return plain.undump(blobs["weights.pt"]), about
        if self.row.stage == "task":
            return {}, dict(trained=[], steps=[], scope=self.scope.digest)
        raise RuntimeError(f"row {self.row.run_id} has no step before it")

    def network(self, s):
        """The network of this step with everything that was learned before it"""
        state, about = self.before()
        c = dict(self.row.budget["model"], arm=design.SHARED, checkpointing=bool(self.config.hardware["checkpointing"]))
        if c["routing"] == "attention" and "route" in about["steps"]:  # V4 picked its router on the validation assets; the later steps keep it
            c |= {k: about["model"][k] for k in ("beta", "lam", "tau")}
        how = c.get("native", "frozen")
        net = models.build_model(dict(c, native="frozen"), train.facts_of(s, self.readers), encoders=self.digests, seed=self.row.seed)
        report = carry(net, state, about["trained"], self.scope.digest, about["scope"])
        if how != "frozen":  # every step before had them frozen
            encoders.attach(net, how, self.row.seed)
        return net.to(self.device), about, report

    def _step(self):
        stage, b, c, seed = self.row.stage, self.row.budget, self.config, self.row.seed
        s = self.study(native=b["model"].get("native", "frozen"))
        net, before, report = self.network(s)
        weights = dict(dict.fromkeys(train.objectives.WEIGHTS, 0.0), tasks=1.0, **{k: v for k, v in b["weights"].items() if k != "tasks"}) | dict(tasks=b["weights"].get("tasks", 1.0))
        more, log = dict(folder=self.step_folder(), device=self.device, weights=weights, stop_after=self.stop_after, **c.batch), {}
        t = self.table(b["labels"]) if b["labels"] else None
        replays, groups, scratch = tuple(c.replays), self.domains(), "backbone" not in before["trained"]  # without pretraining the history learns here
        if stage in ("task", "warm"):
            more |= dict(scratch=True) if scratch else {}
            result, support = getattr(train, stage)(net, s, c.schedule(stage), seed, mix=c.mix, **more)
        elif stage == "utility":
            result, support = train.utility(net, s, t, c.schedule(stage), seed, replays, **more)
        elif stage == "route":
            log["router"] = self.pick(net, s, weights)
            result, support = train.route(net, s, c.schedule(stage), seed, mix=c.mix, **more)
        elif stage == "domain":
            result, support = train.domain(net, s, c.schedule(stage), seed, groups, t, replays, **more)
        else:
            result, support = train.joint(net, s, t, c.schedule(stage), seed, replays, groups=groups, pretext=self.pretext(net) if b.get("tune") != "frozen" else None, tune=b.get("tune", "full"), **more)
        if result is None:
            return None
        learned = {k for k in net.groups() if k in train.LEARNS[stage]} | set(before["trained"]) | ({"backbone"} if scratch else set())
        d = train.save_model(self.folder / "checkpoint", net, s, self.about(trained=sorted(learned), steps=[*before.get("steps", []), stage], labels=b["labels"], weights=b["weights"]))
        if t is not None:
            self.write("means.json", {k: np.where(np.isfinite(v), v, 0.0).tolist() for k, v in t.means().items()})
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support, started=dict(copied=len(report["copied"]), fresh=report["fresh"]), labels=None if t is None else t.log, **log))
        return dict(checkpoint=d, epoch=result.epoch, validation=result.best)

    run_task = run_utility = run_warm = run_route = run_domain = run_joint = _step

    def pick(self, net, s, weights):
        """The choice of V4 is written down, so that a job that goes on keeps it"""
        done = self.step_folder() / "router.json"
        if not done.exists():
            c = self.config
            found = train.pick_modifier(net, s, self.device, c.losses["grid"], schedule=c.schedule("route"), seed=self.row.seed, folder=self.step_folder() / "router", mix=c.mix, weights=weights, **c.batch)
            common.write(done, json.dumps(plain._plain(found)) + "\n")
        found = json.loads(done.read_text(encoding="utf-8"))
        net.config = dataclasses.replace(net.config, beta=found["beta"], lam=found["lam"], tau=found["tau"])
        return found

    def domains(self):
        """{asset: domain} for the episodes: data set, machine or setting"""
        by = self.config.folds["domains"]
        return None if by == "dataset" else old.group_of(self.world, by)

    def pretext(self, net):
        """Heads of the pretext tasks as pretraining left them, for the share of these losses in the joint step"""
        row = self.row
        while row.stage != "ssl":
            if row.stage == "joint" and not row.budget["weights"]["ssl"]:
                return None
            row = next(self.rows[i] for i in row.depends_on if self.rows[i].stage in ("ssl", *STEPS))
        blobs, *_ = common.artifacts.load_checkpoint(self.root / row.output / "checkpoint", dict(scope=self.scope.digest))
        found = pretrain.Pretext(train.new_history(net.config, self.row.seed), **self.terms(row))
        found.load_state_dict(plain.undump(blobs["pretext.pt"]))
        return found.to(self.device)

    # controls of V3

    def run_train(self):
        return self._old().run_train()

    def run_gain(self):
        return self._old().run_gain()

    # small networks on a finished one

    def load(self):
        """(network, study, about, digest) of the finished step that this row stands on"""
        for i in self.row.depends_on:
            r = self.rows[i]
            if r.stage in STEPS:
                self.needs(r.stage)
                net, scales, about, digest = train.load_model(self.root / r.output / "checkpoint", dict(scope=self.scope.digest), self.device, self.digests)
                return net, self.study(fitted=scales, native=net.config.native), about, digest, self.root / r.output
        raise RuntimeError(f"row {self.row.run_id} stands on no network")

    def run_top(self):
        from . import tops
        net, s, about, digest, _ = self.load()
        made, log = tops.fit(self.row.candidate, net, s, self.table(), self)
        if made is None:
            return None
        d = common.checkpoint(self.folder / "checkpoint", {"weights.pt": plain.dump(old._cpu(made.state_dict()))}, self.about(version="b-v5-top/1", scope=self.scope.digest, under=digest, options=made.options))
        self.write("history.json", log)
        return dict(checkpoint=d, **{k: v for k, v in log.items() if isinstance(v, (int, float))})

    # forecasts

    def deployed(self):
        """(object that forecasts, study, digest, constants) of what this row names"""
        r = self.rows[self.row.depends_on[0]]
        if r.stage == "gain":
            under = Job(self.config, self.rows.values(), r, self.world, self.device)._old()
            net, scales, _, digest = plain.load_model(self.needs("gain")[0] / "checkpoint", dict(scope=self.scope.digest), self.device)
            return net, self.study(fitted=scales), digest, under.means()
        if r.stage == "top":
            from . import tops
            under = Job(self.config, self.rows.values(), r, self.world, self.device)
            self.needs("top")
            net, s, *_ = under.load()
            made, digest = tops.load(r.candidate, under, net, s)
            return made, s, digest, None
        net, s, _, digest, folder = self.load()
        o, means = self.row.budget, folder / "means.json"
        code = None
        if o.get("code") == "training":  # the assets of the same data set that the network was fitted on, as if they had been sent along with the new one
            own = {d: [a for a in s.training if a.dataset == d] for d in self.world.cohorts}
            with torch.no_grad():
                code = {d: train.support_code(net, s, v[:max(train.SIZES)], self.device) for d, v in own.items() if v}
        return Deployed(net, code, o.get("draws"), o.get("beta")), s, digest, json.loads(means.read_text(encoding="utf-8")) if means.exists() else None

    def run_predict(self):
        name, found, seconds = self.row.candidate, [], []
        if name in controls.KINDS:
            s = self.study(validation=())
            exposure = {q.query_id: history._exposure(q)[0] for a in self.scope.fit for q in s.timeline(a).queries}
            law = controls.Control(name, s.supervision, exposure)
            for a in self.compatible(law.fits):
                found += controls.predictions(law, s, a, self.scope, common.contracts.digest([name, self.scope.digest]), self.row.config_digest)
        else:
            net, s, digest, means = self.deployed()
            if self.row.scenario == "natural":  # what fixes the threshold of an alarm: other assets, and before any outcome is opened
                self.write("watch.json", alerts.watch(net, s, self.scope, self.row.seed, digest, self.row.config_digest, self.device))
            found, seconds = self.forecasts(net, s, digest, means)
        return self.sealed(found, seconds)

    def forecasts(self, net, s, digest, means=None):
        """([Prediction], seconds per forecast) of the held-out assets that the network has an output for"""
        found, seconds = [], []
        for a in self.compatible(net.fits):
            i, variants = history.tested(self.world.cohorts[a.dataset], a, self.row.scenario)
            f = evaluate.Frozen(net, s, self.scope, self.row.seed, digest, self.row.config_digest, a, (self.row.scenario, i, variants, {}), self.device, constant=means, streaming=history.streams(self.row.scenario))
            start = time.perf_counter()
            found += evaluate.forecast_asset(f, self.row.scenario, chunk=64 if self.device.startswith("cuda") else 16)
            seconds.append((time.perf_counter() - start) / max(len(f.timeline.queries), 1))
        return found, seconds

    def compatible(self, tasks):
        """Held-out assets that have at least one of the outputs. On a new data set there is none, and that is said instead of sealing empty forecasts."""
        out = [a for a in self.scope.predict if any(registry.task(n).covers(a.dataset) for n in tasks)]
        if not out:
            raise common.contracts.Unsupported("no_label_compatible_output", f"no output of {sorted(tasks)} exists for {sorted({a.dataset for a in self.scope.predict})}")
        return out

    def sealed(self, found, seconds, **more):
        common.seal(found, self.row, self.folder / "seal")
        return dict(forecasts=len(found), failed=sum(p.failed is not None for p in found), seconds_per_forecast=float(np.mean(seconds)) if seconds else None, **more)

    def run_explain(self):
        """What the forecasts of the held-out assets stood on. No outcome is read."""
        net, s, digest, means = self.deployed()
        found, regions = [], []
        for a in self.compatible(net.fits):
            f = evaluate.Frozen(net, s, self.scope, self.row.seed, digest, self.row.config_digest, a, None, self.device, constant=means)
            r, g = explain.explain(f, self.row, net.net.config.lam, self.row.budget)
            found, regions = found + r, regions + g
        for name, rows in dict(records=found, regions=regions).items():
            explanations.write(self.folder / f"{name}.jsonl", rows)
        return dict(records=len(found), abstained=sum(r["status"] != "supported" for r in found), regions=len(regions))

    # a new data set or device

    @cached_property
    def source(self):
        """Scope of the network that this row starts from"""
        return old.to_scope(self.rows[self.row.depends_on[0]].scope)

    def below(self):
        """(network, its scales, scope it says it was fitted on, digest). None of the assets of this row may have been seen by it."""
        r = self.rows[self.row.depends_on[0]]
        self.needs(r.stage)
        o = self.row.budget
        seen = {*self.source.fit} & {*self.scope.predict, *(self.scope.fit if o.get("support") else ())}
        if seen:
            raise common.contracts.ContractError([f"{a.key} belongs to the target, but the network has seen it" for a in sorted(seen, key=str)[:3]])
        net, scales, about, digest = train.load_model(self.root / r.output / "checkpoint", dict(scope=self.source.digest), self.device, self.digests)
        return net, scales, about["scope"], digest

    def run_adapt(self):
        """Forecasts of the target after its support, in one way. The labels of the evaluation assets cannot be reached from here."""
        base, scales, said, digest = self.below()
        way = self.row.budget["way"]
        if way == "zero":
            net, s, code, log = base, self.study(fitted=dataclasses.replace(scales, scope=self.scope.digest), validation=()), None, {}
        else:
            made = transfer.adapt(self, base, scales, transfer.WAYS[way], self.scope.fit, self.scope.predict, said)
            if made is None:
                return None
            net, s, code, log = made
        found, seconds = self.forecasts(Deployed(net, None if code is None else {self.scope.predict[0].dataset: code}), s, transfer.digest_of(net, digest, way))
        self.write("support.json", log)
        return self.sealed(found, seconds, epoch=log.get("epoch"), rank=log.get("rank"))

    def run_embed(self):
        """States of the target assets under the finished network and under the same one without training. Labels come in when the probes are scored."""
        base, scales, _, digest = self.below()
        blob = transfer.embeddings(self, base, self.study(fitted=dataclasses.replace(scales, scope=self.scope.digest), validation=()), self.scope.predict)
        d = common.checkpoint(self.folder / "checkpoint", {"states.pt": plain.dump(blob)}, self.about(under=digest))
        return dict(checkpoint=d, assets=len(self.scope.predict))

    def run_audit(self):
        """The finished network under the microscope: which loss reaches which tensor, what every part does to a forecast, and whether a new process repeats it"""
        from . import audit
        r, seed, above, where = self.rows[self.row.depends_on[0]], self.row.seed, None, dict(fold=str(self.scope.fold), device=self.device)
        under = Job(self.config, self.rows.values(), r, self.world, self.device)
        if r.stage == "gain":  # an arm of V3, with the labels of V3
            net, scales, about, _ = plain.load_model(self.needs("gain")[0] / "checkpoint", dict(scope=self.scope.digest), self.device)
            s = self.study(fitted=scales)
            rows, said = audit.old(net, audit.Fixture.of(s, None if r.candidate == "plain" else under._old().table(net, s), groups=self.domains()), **where)
        elif r.stage == "top":
            from . import tops
            self.needs("top")
            net, s, about, *_ = under.load()
            found = tops.load(r.candidate, under, net, s)[0]
            above = r.candidate, next(m for m in vars(found).values() if isinstance(m, tops.MADE[r.candidate][0]))
            rows, said = audit.top(*above, net, audit.Fixture.of(s, under.table(), groups=self.domains()), under, fold=where["fold"])
        else:
            net, s, about, *_ = self.load()
            last, tune, kind, pretext = about["steps"][-1], r.budget.get("tune", "full"), about.get("labels"), None
            if last == "joint" and tune != "frozen":
                pretext = self.pretext(net)
                if pretext is not None:
                    encoders.follow(pretext.teacher, net)
            still = () if last == "joint" else [n for n in ("backbone", *train.NEW) if n not in train.LEARNS[last]]
            with audit.tuned(net, tune, seed):
                rows, said = audit.audit(net, audit.Fixture.of(s, self.table(kind) if kind else None, groups=self.domains()), stage=last, pretext=pretext, frozen=still, tune=tune, **where)
        note = dict(said, arm=self.row.candidate, seed=seed, scope=self.scope.digest, about=about["run_id"])
        a = s.training[0]
        same, told = audit.reproduce(net, s, s.pack(s.reveals(a, [0, len(s.timeline(a).queries) - 1])).to(self.device), self.folder / "again", self.about(), None if r.stage == "gain" else self.digests, above)
        bad = said["problems"]
        audit.write(self.folder, rows, dict(note, reproduced=same, told=told))
        if bad or not same:
            raise FloatingPointError(f"{len(bad)} parts do not learn as intended, first {bad[0] if bad else None}; repeated by a new process: {same}")
        return dict(rows=len(rows), problems=0, reproduced=same)

    def audit_step(self):
        """The audit of any finished step, whether the list asks for one or not. For pretraining: what the pretext tasks reach."""
        from . import audit
        r = self.row
        if r.stage != "ssl":
            row = dataclasses.replace(r, stage="audit", depends_on=(r.run_id, *(i for i in r.depends_on if self.rows[i].stage == "labels")), output=f"{r.output}/audit")
            return Job(self.config, self.rows.values(), row, self.world, self.device).run_audit()
        blobs, about, _ = common.artifacts.load_checkpoint(self.folder / "checkpoint", dict(scope=self.scope.digest))
        s = self.study()
        net = models.build_model(dict(design.NEUTRAL, **r.budget["model"], arm=design.SHARED), train.facts_of(s, self.readers), encoders=self.digests, seed=r.seed)
        carry(net, plain.undump(blobs["weights.pt"]), about["trained"], self.scope.digest, about["scope"])
        heads = pretrain.Pretext(train.new_history(net.config, r.seed), **self.terms(r))
        heads.load_state_dict(plain.undump(blobs["pretext.pt"]))
        rows, said = audit.audit(net.to(self.device), audit.Fixture.of(s, None, groups=self.domains()), stage="ssl", fold=str(self.scope.fold), device=self.device, pretext=heads.to(self.device), frozen=train.NEW,
                                 only=[p for p in audit.pieces(net) if p.startswith("backbone.")])
        bad = said["problems"]
        audit.write(self.folder / "audit", rows, dict(said, arm=design.SHARED, seed=r.seed, scope=self.scope.digest, about=r.run_id))
        if bad:
            raise FloatingPointError(f"{len(bad)} parts of the history do not learn from the pretext tasks, first {bad[0]}")
        return dict(rows=len(rows), problems=0)

    def run_seal(self):
        """The list of all forecasts of a wave with their digests, written before any outcome is opened. What failed for good is named; what may still come is waited for.
        Nothing is sealed while an audit says that something learns from what it must not see: that is no failed job, but a wrong comparison."""
        from . import farm
        board = farm.Board(self.root / self.config.name / "farm", "seal")
        state, seals, missing, audits = farm.states(list(self.rows.values()), board, self.root), [], [], []
        for i in self.row.depends_on:
            r = self.rows[i]
            if r.stage == "audit" and state[i] in ("done", "failed", "blocked", "unsupported"):
                said = self.root / r.output / "gradient_audit.json"
                bad = json.loads(said.read_text(encoding="utf-8"))["problems"] if said.exists() else []
                leaks = [f"{r.candidate}, {p['stage']}: {p['module']} gets something from {p['loss']}" for p in bad if p["verdict"] == "leak"]
                if leaks:
                    raise common.contracts.ContractError([f"nothing is sealed: audit {i} found {len(leaks)} leaks", *leaks[:5]])
                if state[i] != "done":
                    audits.append(dict(run_id=i, arm=r.candidate, state=state[i], problems=len(bad), reason=farm.why(board, i) if (board.folder / "failed" / i).exists() else "it stands on a fit that has no result"))
            elif state[i] == "done":
                folder = self.root / r.output
                seals.append(dict(run_id=i, path=r.output, digest=common.artifacts.load_checkpoint(folder / "checkpoint")[2] if r.stage == "embed" else common.artifacts.open_seal(folder / "seal").digest))
            elif state[i] in ("failed", "blocked", "unsupported"):
                own = (board.folder / "failed" / i).exists()
                missing.append(dict(run_id=i, arm=r.candidate, seed=r.seed, fold=r.scope["fold"], scenario=r.scenario, state=state[i], reason=farm.why(board, i) if own else "it stands on a fit that has no result"))
            else:
                raise RuntimeError(f"{'audit' if r.stage == 'audit' else 'forecast'} {i} is {state[i]}: a wave is sealed when all of its forecasts and audits are there or cannot come any more")
        self.write("index.json", dict(seals=seals, digest=common.contracts.digest(seals), missing=missing, audits=audits))
        return dict(seals=len(seals), missing=len(missing), failed_audits=len(audits))

    def run_score(self):
        """Outcomes meet the forecasts of the list, once per seal. A later wave links the tables of an earlier one instead of opening the outcomes again."""
        folder = self.needs("seal")[0]
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if common.contracts.digest(index["seals"]) != index["digest"]:
            raise common.contracts.ContractError(["the list of seals was changed"])
        n, workers = 0, getattr(self, "workers", 1)
        if workers > 1 and hasattr(os, "fork"):
            self.world.cohorts, _SHARED.update(job=self)  # read once; the processes inherit both, nothing is sent to them but the entry of a seal
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for k in pool.imap_unordered(_score, index["seals"]):
                    n += k
        else:
            for r in index["seals"]:
                n += self.score_one(r)
        return dict(tables=n, seals=len(index["seals"]))

    def score_one(self, r):
        """Tables of one seal; 0 if it was scored before"""
        path, base = self.root / r["path"], self.root / self.config.name / "scores"
        row, done = self.rows[path.name], base / path.name / "done.json"
        if done.exists():
            if json.loads(done.read_text(encoding="utf-8"))["seal"] != r["digest"]:
                raise common.contracts.ContractError([f"{path} was scored as another forecast"])
            return 0
        about, scope = dict(arm=row.candidate, seed=row.seed, scenario=row.scenario, fold=row.scope["fold"], seal=r["digest"]), old.to_scope(row.scope)
        if row.stage == "embed":
            blobs, _, said = common.artifacts.load_checkpoint(path / "checkpoint")
            if said != r["digest"]:
                raise common.contracts.ContractError([f"{path} does not hold the states that were sealed"])
            found = transfer.probes(plain.undump(blobs["states.pt"]), self.world, scope.predict, row.budget)
            common.write(base / path.name / "probes.json", json.dumps([dict(v, arm=row.candidate, seed=row.seed, fold=row.scope["fold"]) for v in found]))
            common.write(done, json.dumps(dict(seal=r["digest"], arm=row.candidate, seed=row.seed, scenario=row.scenario, fold=row.scope["fold"])))
            return len(found)
        sealed = common.artifacts.open_seal(path / "seal")
        if sealed.digest != r["digest"]:
            raise common.contracts.ContractError([f"{path} is not the forecast that was sealed"])
        if row.stage == "adapt":
            about["adapt"] = {k: row.budget[k] for k in ("way", "draw", "support")} | dict(losses=json.loads((path / "support.json").read_text(encoding="utf-8")).get("support", {}))
        found = scoring.score_seal(self.world, sealed, scope, row.stage == "predict" and (row.scenario == "natural" or row.scenario.startswith("silent")))
        for name, (summary, table) in found.items():
            scoring.save(base / path.name, name, summary, table, **about)
        if (path / "watch.json").exists():
            said = alerts.judge(self.world, sealed, scope, json.loads((path / "watch.json").read_text(encoding="utf-8")))
            common.write(base / path.name / "alarms" / "rows.json", json.dumps([dict(v, arm=row.candidate, seed=row.seed, fold=row.scope["fold"]) for v in said]))
        common.write(done, json.dumps(dict(seal=r["digest"], arm=row.candidate, seed=row.seed, scenario=row.scenario, fold=row.scope["fold"])))
        return len(found)


_SHARED = {}


def _score(entry):
    return _SHARED["job"].score_one(entry)


class _Old(old.Job):
    """The code of V3 on a row of V5: another source of labels, everything else as it was registered"""

    def __init__(self, config, rows, row, world, device, stop_after, new):
        super().__init__(config, rows, row, world, device, stop_after)
        self.new = new

    def about(self, **more):
        return self.new.about(**more)

    def study(self, scope=None, fitted=None, validation=None):
        return self.new.study(scope, fitted, validation)

    def shards(self):
        return self.new.shards()

    def step_folder(self):
        return self.new.step_folder()


class Deployed:
    """A finished V5 network as the runner of the forecasts calls it: with a fixed code per data set, number of draws and strength of the router"""

    def __init__(self, net, code=None, draws=None, beta=None):
        self.net, self.code, self.draws, self.beta, self.fits = net.eval(), code, draws, beta, net.fits

    def eval(self):
        return self

    def plan(self, dataset):
        return self.net.plan(dataset)

    def __call__(self, batch, masks=None, beta=None, override=None):
        masks = torch.full((len(batch), 1), models.FULL) if masks is None else masks
        return models.sparing(self.net, batch, masks, code=None if self.code is None else self.code.get(batch.dataset), draws=self.draws, beta=self.beta)


assert set(OLD_ARMS) >= {a.legacy for a in design.ARMS.values() if a.legacy} and optim.SEEDS and registry.TASKS and Config
