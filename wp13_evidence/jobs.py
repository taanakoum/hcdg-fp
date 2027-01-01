"""The stages of a campaign. A stage reads the outputs of the jobs it depends on, writes one folder and leaves a machine-readable status in it.

    pretrain   a backbone without labels
    train      the plain model: queries, decoder, heads
    teacher    the same two steps without some assets, then sealed forecasts of all eight views of these assets
    gain       one arm: utility network from the teachers' labels (or from the task loss), then decoder and heads
    calibrate  corrections from the teachers' forecasts
    predict    sealed forecasts of the held-out assets
    seal       list of all seals of the campaign; nothing is scored before it exists
    score      outcomes are joined, in another process
"""

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import calibration, common, controls, data, encoders, evaluate, history, optim, packing, pretrain, registry, study, synthetic, teacher, train
from .backbone import Backbone
from .config import ARMS, TRAINING

ROOT = Path(__file__).resolve().parent.parent


# what a job works with

class World:
    """Cohorts and readers of a configuration, opened at first use"""

    def __init__(self, config):
        self.config, self._cohorts, self._readers = config, None, None

    @property
    def cohorts(self):
        if self._cohorts is None:
            d = self.config.data
            self._cohorts = {n: synthetic.cohort(d["world"], d["world_seed"], d["assets"], d["passes"], d["awkward"]) if n == "synthetic" else data.cohort(n, d["root"], d["measured"])
                             for n in d["datasets"]}
        return self._cohorts

    @property
    def readers(self):
        if self._readers is None:
            e = self.config.encoders
            specs = registry.encoder_registry(ROOT / e["registry"])
            cache = None if e["cache"] is None else encoders.TokenCache(e["cache"])
            self._readers = {k: encoders.Reader(specs[e[k]], cache) for k in ("signal", "image", "text")}
        return self._readers

    @property
    def assets(self):
        return tuple(a for c in self.cohorts.values() for a in c.assets)

    def warm(self):
        """Opens every prepared recording and every file of tokens once. Processes that are forked from this one share what it keeps: no fit opens, judges or fingerprints a recording again."""
        for r in self.readers.values():
            if r.cache is not None:
                r.cache.warm()
        for c in self.cohorts.values():
            for e in c.payloads.rows if isinstance(c.payloads, data.Prepared) else ():
                encoders.content_digest(c.payloads[e])
            for a in c.assets:
                packing.raw_facts(c, a)

    def dims(self):
        d = {k: r.spec.dim for k, r in self.readers.items()}
        return dict(d, signal=self.config.model["dim"]) if self.readers["signal"].spec.name == "multiscale" else d

    def size(self):
        m = {k: v for k, v in self.config.model.items() if k != "inputs"}
        return dict(m, native_signal="multiscale" if self.readers["signal"].spec.name == "multiscale" else None)

    def backbone(self, seed):
        torch.manual_seed(common.manifests.stream_seed(seed, stage="pretrain", what="initial weights"))
        m = self.config.model
        native = {"signal": encoders.MultiScale(m["dim"])} if self.readers["signal"].spec.name == "multiscale" else {}
        return Backbone(self.dims(), m["dim"], m["heads"], m["layers"], m["expansion"], m["slots"], m["dropout"], native, m["checkpointing"], m["inputs"])


def group_of(world, by):
    """{asset: name of the group that a split keeps together}. device: camera position, machine or rig; setting: `registry.SETTING`, or everything published;
    dataset. Groups that are the only one of their data set cannot be held out alone and are left out, and so is an asset whose condition is not published."""
    def setting(c, a):
        said = c.context.get(a, {})
        keys = registry.SETTING.get(c.dataset, sorted(said))
        return ", ".join(f"{k} {said[k]:g}" for k in keys) if keys and all(k in said for k in keys) else None
    named = dict(device=lambda c, a: c.device.get(a), dataset=lambda c, a: c.dataset, setting=setting)[by]
    out = {a: None if (g := named(c, a)) is None else g if by == "dataset" else f"{c.dataset}: {g}" for c in world.cohorts.values() for a in c.assets}
    several = {d for d in world.cohorts if len({g for a, g in out.items() if a.dataset == d}) > 1}
    return {a: g for a, g in out.items() if g is not None and (by == "dataset" or a.dataset in several)}


def scopes(config, assets, groups=None):
    """The splits of a campaign. Folds hold out one part of every data set at a time, so that every asset is forecast once by models that never saw it.
    groups: `group_of`, then every fold holds out one whole group."""
    by, s = {}, config.split
    if s["by"] != "asset":
        names = sorted(set(groups.values()))
        if len(names) < 2:
            raise common.contracts.Unsupported("no_second_group", f"nothing to hold out by {s['by']}")
        return [common.splits.FitScope(s["role"], tuple(a for a in assets if groups.get(a) != g), tuple(a for a in assets if groups.get(a) == g), (), f)
                for f, g in enumerate(names) if s["only"] is None or f in s["only"]]
    for a in assets:
        by.setdefault(a.dataset, []).append(a)
    if s["folds"] is None:
        held = [a for v in by.values() for a in v[len(v) - s["held"]:]]
        out = [common.splits.FitScope(s["role"], tuple(a for a in assets if a not in held), tuple(held))]
    else:
        n, out = s["folds"], []
        for f in range(n):
            held = [a for v in by.values() for i, a in enumerate(v) if i % n == f]
            if held:
                out.append(common.splits.FitScope(s["role"], tuple(a for a in assets if a not in held), tuple(held), (), f))
    return [v for v in out if s["only"] is None or v.fold in s["only"]]


def validation_of(config, scope, seed):
    """Assets of a scope that judge and never train: `validation` of every data set that has enough of them, drawn once per scope"""
    n, by, out = config.split["validation"], {}, []
    for a in scope.fit:
        by.setdefault(a.dataset, []).append(a)
    for d, v in sorted(by.items()):
        if n and len(v) >= n + 2:
            order = common.manifests.stream(0, what="validation assets", scope=scope.digest, dataset=d).permutation(len(v))
            out += [v[int(i)] for i in order[:n]]
    return tuple(out)


def to_scope(record):
    a = lambda rows: tuple(common.splits.asset(r["name"] if isinstance(r, dict) else r) for r in rows)
    return common.splits.FitScope(record["role"], a(record["fit"]), a(record["predict"]), a(record["sealed"]), record["fold"])


# the list of jobs

def plan(config, world, code):
    """All jobs of a campaign in an order in which every job comes after what it needs."""
    Row, plain, out = common.manifests.RunRow, common.contracts.plain, []

    def add(stage, scope, seed, needs=(), candidate="", scenario="natural", **budget):
        row = Row("b", stage, config.digest, plain(scope), seed, scenario, candidate, budget, {}, tuple(r.run_id for r in needs), code)
        row = dataclasses.replace(row, output=f"{config.name}/{stage}/{row.run_id}")
        out.append(row)
        return row
    seals = []
    for scope in scopes(config, world.assets, None if config.split["by"] == "asset" else group_of(world, config.split["by"])):
        for seed in config.seeds:
            pre = [] if not config.pretrain["epochs"] else [add("pretrain", scope, seed)]
            for c in config.pretrain["controls"]:
                add("pretrain", scope, seed, candidate=c)
            base = add("train", scope, seed, pre)
            labels = any(ARMS[a]["utility"] in ("v3", "field") and not ARMS[a].get("modifier_grad") or ARMS[a].get("joint") for a in config.arms)
            teachers = [add("teacher", scope, seed, budget_seed=s, part=i) for s in range(config.teacher["seeds"]) for i in range(len(teacher.folds(scope, config.teacher["held"], config.teacher["groups"])))] if labels or config.calibrate else []
            fix = [add("calibrate", scope, seed, (base, *teachers))] if config.calibrate else []
            for a in config.arms:
                own = ARMS[a]
                needs = (base, *(teachers if own["utility"] in ("v3", "field") and (not own.get("modifier_grad") or own.get("joint")) else ()), *fix)
                arm = add("gain", scope, seed, needs, a)
                for s in config.scenarios:
                    seals.append(add("predict", scope, seed, (arm,), a, s))
        for c in config.controls:
            seals.append(add("predict", scope, 0, (), c))
    whole = seals[0].scope
    index = add("seal", to_scope(whole), 0, seals)
    add("score", to_scope(whole), 0, (index,))
    return out


# running one of them

ONCE = ("checkpoint", "shard", "table", "seal", "again", "gradient_audit.json", "gradient_audit.parquet")  # results that are never replaced


class Job:
    def __init__(self, config, rows, row, world, device="cpu", stop_after=None):
        self.config, self.rows, self.row, self.world, self.device, self.stop_after = config, {r.run_id: r for r in rows}, row, world, device, stop_after
        self.root, self.folder = Path(config.output), Path(config.output) / row.output
        self.scope = to_scope(row.scope)

    def needs(self, stage):
        """Outputs of the finished jobs of one stage that this one depends on"""
        out = []
        for i in self.row.depends_on:
            r = self.rows[i]
            s = common.manifests.get_status(self.root / r.output)
            if s["status"] != "SUCCEEDED":
                raise RuntimeError(f"job {i} ({r.stage}) has to finish first; it is {s['status']}")
            if r.stage == stage:
                out.append(self.root / r.output)
        return out

    def about(self, **more):
        r = self.row
        return dict(track="b", stage=r.stage, run_id=r.run_id, config_digest=self.config.digest, code=r.code, seed=r.seed, candidate=r.candidate, **more)

    def study(self, scope=None, fitted=None, validation=None):
        c, scope = self.config, scope or self.scope
        v = validation_of(c, scope, self.row.seed) if validation is None else validation
        return study.Study(self.world.cohorts, scope, encoders.on(self.world.readers, self.device), c.tasks, v, fitted, c.data["derived"])

    def write(self, name, value):
        common.write(self.folder / name, json.dumps(train._plain(value), indent=1, allow_nan=False, default=float) + "\n")

    # fits

    def pretrain(self, scope=None, seed=None, folder=None, control=""):
        """control: timestamps, metadata, content, shuffled, source0..2, mask, next or retrieval alone"""
        c, s, seed = self.config, self.study(scope), self.row.seed if seed is None else seed
        inputs = dict(timestamps="clock", metadata="metadata", content="content").get(control)
        if inputs:
            m = dict(c.values, model=dict(c.model, inputs=inputs))
            backbone = _World(self.world, m).backbone(seed)
        else:
            backbone = self.world.backbone(seed)
        terms = (control,) if control in ("mask", "next", "retrieval") else tuple(c.pretrain["terms"])
        sources = (int(control[6:]),) if control.startswith("source") else None
        return s, *pretrain.fit(s, backbone, c.schedule("pretrain"), seed, folder, terms, control == "shuffled", sources, self.device, c.batch["assets"], c.batch["queries"], self.stop_after, c.pretrain["patterns"])

    def plain(self, s, state, seed, folder=None):
        c = self.config
        return train.plain(s, self.world.dims(), c.schedule("plain", c.teacher["epochs"] if folder is None else None), seed, state, c.plain["tune"], folder, self.device, c.model["inputs"], size=self.world.size(),
                           stop_after=self.stop_after, mix=c.mix, **c.batch)

    def run_pretrain(self):
        s, net, result, support = self.pretrain(folder=self.folder / "work", control=self.row.candidate)
        if result is None:
            return None
        blobs = {"backbone.pt": train.dump(_cpu(net.backbone.state_dict())), "pretext.pt": train.dump(_cpu(net.state_dict()))}
        d = common.checkpoint(self.folder / "checkpoint", blobs, self.about(scope=s.scope.digest, train_scope=s.train_scope.digest, schema=common.contracts.SCHEMA_VERSION,
                                             scales=train._plain(s.fitted.record())))
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support))
        return dict(checkpoint=d, epoch=result.epoch, validation=result.best)

    def backbone_state(self):
        found = self.needs("pretrain")
        if not found:
            return None
        blobs, *_ = common.artifacts.load_checkpoint(found[0] / "checkpoint", dict(scope=self.scope.digest))
        return train.undump(blobs["backbone.pt"])

    def run_train(self):
        s = self.study()
        model, result, support = self.plain(s, self.backbone_state(), self.row.seed, self.folder / "work")
        if result is None:
            return None
        d = train.save_model(self.folder / "checkpoint", model, s, self.about())
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support, study=study.describe(s)))
        return dict(checkpoint=d, epoch=result.epoch, validation=result.best)

    def run_teacher(self):
        """Everything again without the excluded assets: scales, pretraining, stopping and heads. Their labels are not read here at all."""
        c, b = self.config, self.row.budget
        scope = teacher.folds(self.scope, c.teacher["held"], c.teacher["groups"])[b["part"]]
        seed = common.manifests.stream_seed(self.row.seed, what="teacher", number=b["budget_seed"]) % 2 ** 31
        state = None
        if c.pretrain["epochs"]:
            _, net, _, _ = self.pretrain(scope, seed)
            state = _cpu(net.backbone.state_dict())
        s = self.study(scope)
        model, result, support = self.plain(s, state, seed)
        d = train.save_model(self.folder / "checkpoint", model, s, self.about(scope_note="nested teacher"))
        found = [f for a in scope.predict for f in teacher.forecast(model, s, a, self.row.seed, c.teacher["replays"], device=self.device)]
        about = dict(parent=self.scope.digest, fit=[a.key for a in scope.fit], excluded=[a.key for a in scope.predict], checkpoint=d, seed=seed, code=self.row.code, config=c.digest)
        teacher.write_shard(self.folder / "shard", found, about, model.fits)
        self.write("history.json", dict(result=dataclasses.asdict(result), support=support))
        return dict(checkpoint=d, forecasts=sum(len(f["query"]) for f in found))

    def shards(self):
        return [teacher.read_shard(p / "shard") for p in self.needs("teacher")]

    def table(self, model, s):
        """Labels of usefulness. Only here do the frozen forecasts meet the outcomes of the training assets."""
        asks = {d: train.asks_of(model, d) for d in self.world.cohorts}
        reference = {n: f for n, f in s.supervision.fits.items()}
        t = teacher.join(self.shards(), s.supervision, asks, reference, dict(parent=self.scope.digest))
        t.log["covered"] = teacher.covered(t, s.supervision, s.training)
        return t.shuffled(self.row.seed) if ARMS[self.row.candidate].get("shuffled") else t

    def run_gain(self):
        c, seed, own = self.config, self.row.seed, ARMS[self.row.candidate]
        base, scales, _, parent = train.load_model(self.needs("train")[0] / "checkpoint", dict(scope=self.scope.digest), self.device)
        s = self.study(fitted=scales)
        options = {k: v for k, v in own.items() if k not in (*TRAINING, "utility")}
        model, log = train.arm(base, seed, own["utility"], self.device, **options), {}
        decoder, work = [(model.router, "new"), (model.heads, "new")], self.folder / "work"
        supervised = own["utility"] in ("v3", "field") and not own.get("modifier_grad") or own.get("joint")
        if own.get("contextual"):
            decoder.append((model.queries, "new"))
        if supervised:
            t = self.table(model, s)
            self.write("means.json", {d: np.where(np.isfinite(v), v, 0.0).tolist() for d, v in t.means().items()})
            r, support = self._stage("gain", lambda folder: train.gain(model, s, t, c.schedule("gain"), seed, c.teacher["replays"], folder, self.device, **c.batch, squared=own.get("squared", False),
                                                                       stop_after=self.stop_after, about=dict(arm=self.row.candidate)), model, work)
            if r is None:
                return None
            log["gain"] = dict(result=r, support=support, labels=t.log)
        elif own["utility"] != "none":
            # the control gets as many updates of its utility network as the others, all from the task loss
            r, support = self._stage("warm", lambda folder: train.supervised(model, s, dataclasses.replace(c.schedule("gain")), seed, "warm", [(model.utility(), "new")], folder, self.device, c.mix, **c.batch,
                                                                             stop_after=self.stop_after), model, work)
            if r is None:
                return None
            log["warm"] = dict(result=r, support=support)
            decoder.append((model.utility(), "new"))
        if own["utility"] != "none" and c.routing["epochs"]:
            log["routing"] = self._routing(model, s, decoder, work)
        if own.get("joint"):
            r, support = self._stage("joint", lambda folder: train.joint(model, s, t, c.schedule("refine"), seed, c.teacher["replays"], folder, self.device, **c.batch, stop_after=self.stop_after), model, work)
        else:
            r, support = self._stage("refine", lambda folder: train.supervised(model, s, c.schedule("refine"), seed, "refine", decoder, folder, self.device, c.mix, **c.batch, stop_after=self.stop_after), model, work)
        if r is None:
            return None
        log["refine"] = dict(result=r, support=support)
        d = train.save_model(self.folder / "checkpoint", model, s, self.about(parent=parent, arm=self.row.candidate))
        for p in self.needs("calibrate"):
            numbers, log["calibration"] = calibration.accept(model, s, json.loads((p / "calibration.json").read_text(encoding="utf-8"))["numbers"], self.device)
            self.write("calibration.json", dict(numbers=numbers, checkpoint=d))
        self.write("history.json", log)
        return dict(checkpoint=d, epoch=r["epoch"], validation=r["best"])

    def _routing(self, model, s, trained, work):
        """The choice is written down, so that a resumed job goes on with the same router"""
        c, done = self.config, work / "routing.json"
        if not done.exists():
            found = train.select_routing(model, s, c.schedule("refine", c.routing["epochs"]), self.row.seed, trained, c.routing["betas"], c.routing["taus"], self.device, mix=c.mix, **c.batch)
            common.write(done, json.dumps(train._plain(found)) + "\n")
        found = json.loads(done.read_text(encoding="utf-8"))
        model.config = dataclasses.replace(model.config, beta=found["beta"], tau=found["tau"])
        return found

    def correction(self):
        """What the job of an arm accepted from the calibration: the deployed student, its ablations and its explanations all use the same numbers"""
        p = self.folder / "calibration.json"
        return json.loads(p.read_text(encoding="utf-8"))["numbers"] if p.exists() else None

    def means(self):
        """Mean gains of the training assets, for an arm that was fitted to gains"""
        p = self.folder / "means.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def alphas(self):
        """{task: {source: a}} from the calibration job of this arm"""
        found = self.needs("calibrate")
        return {t: {m: v["alpha"] for m, v in s.items()} for t, s in json.loads((found[0] / "calibration.json").read_text(encoding="utf-8"))["tempering"].items()} if found else None

    def _stage(self, name, fit, model, work):
        """One part of a job with several. A finished part leaves its weights, so a resumed job does not repeat it."""
        done = work / f"{name}.pt"
        if done.exists():
            state = torch.load(done, map_location=self.device, weights_only=False)
            model.load_state_dict(state["model"])
            return state["result"], state["support"]
        r, support = fit(work / name)
        if r is None:
            return None, None
        work.mkdir(parents=True, exist_ok=True)
        r = dataclasses.asdict(r)
        optim._atomic(dict(model=model.state_dict(), result=r, support=support), done)
        return r, support

    def run_calibrate(self):
        _, scales, _, _ = train.load_model(self.needs("train")[0] / "checkpoint", dict(scope=self.scope.digest))
        s, shards = self.study(fitted=scales), self.shards()
        numbers, log = calibration.fit(shards, s.supervision)
        alphas = {t.name: {str(m): v for m in range(3) if (v := calibration.fit_alpha(shards, s.supervision, t, m)) is not None} for t in s.supervision.tasks if t.head not in ("onset", "multilabel")}
        self.write("calibration.json", dict(numbers=numbers, log=log, tempering=alphas, scope=self.scope.digest))
        return dict(tasks=len(numbers))

    # forecasts

    def run_predict(self):
        c, name = self.config, self.row.candidate
        predictions, seconds = [], []
        if name in controls.KINDS:
            s = self.study(validation=())
            exposure = {q.query_id: history._exposure(q)[0] for a in self.scope.fit for q in s.timeline(a).queries}
            law = controls.Control(name, s.supervision, exposure)
            for a in self.scope.predict:
                predictions += controls.predictions(law, s, a, self.scope, common.contracts.digest([name, self.scope.digest]), c.digest)
        else:
            model, scales, _, digest = train.load_model(self.needs("gain")[0] / "checkpoint", dict(scope=self.scope.digest), self.device)
            s, arm = self.study(fitted=scales), Job(c, self.rows.values(), self.rows[self.needs("gain")[0].name], self.world, self.device)
            for a in self.scope.predict:
                i, variants = history.tested(self.world.cohorts[a.dataset], a, self.row.scenario)
                f = evaluate.Frozen(model, s, self.scope, self.row.seed, digest, c.digest, a, (self.row.scenario, i, variants, {}), self.device, calibration=arm.correction(), constant=arm.means(), alphas=arm.alphas(),
                                    streaming=history.streams(self.row.scenario))
                start = time.perf_counter()
                predictions += evaluate.forecast_asset(f, self.row.scenario)
                seconds.append((time.perf_counter() - start) / max(len(f.timeline.queries), 1))
        common.seal(predictions, self.row, self.folder / "seal")
        return dict(forecasts=len(predictions), failed=sum(p.failed is not None for p in predictions), seconds_per_forecast=float(np.mean(seconds)) if seconds else None)

    def run_seal(self):
        """Freeze the list of seals. The scorer opens outcomes only if every forecast of the campaign is on it."""
        rows = []
        for p in self.needs("predict"):
            s = common.artifacts.open_seal(p / "seal")
            rows.append(dict(path=p.relative_to(self.root).as_posix(), digest=s.digest, forecasts=len(s.predictions)))
        self.write("index.json", dict(seals=rows, digest=common.contracts.digest(rows)))
        return dict(seals=len(rows))

    def run_score(self):
        folder = self.needs("seal")[0]
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if common.contracts.digest(index["seals"]) != index["digest"]:
            raise common.contracts.ContractError(["the list of seals was changed"])
        n = 0
        for r in index["seals"]:
            path = self.root / r["path"]
            sealed = common.artifacts.open_seal(path / "seal")
            if sealed.digest != r["digest"]:
                raise common.contracts.ContractError([f"{path} is not the forecast that was sealed"])
            row = self.rows[path.name]
            for name, result in score_seal(self.world, sealed, path / "seal", to_scope(row.scope)).items():
                common.write(self.folder / "scores" / row.run_id / f"{name}.json", json.dumps(dict(result, arm=row.candidate, seed=row.seed, scenario=row.scenario, fold=row.scope["fold"], task=name)))
                n += 1
        return dict(tables=n)

    def clear(self):
        """Results of an earlier attempt that was killed before its last word, or failed, go into `left/<time>`. Nobody has read them, because the job never succeeded. The state of the training stays
        in `work`, and the new attempt goes on from there."""
        old = [self.folder / n for n in ONCE if (self.folder / n).exists()]
        if old:
            to = self.folder / "left" / str(time.time_ns())
            to.mkdir(parents=True)
            for p in old:
                common.patient(p.rename, to / p.name)

    def run(self):
        """Run the job once. A finished one is left alone; a failure is recorded with its reason and raised."""
        have = common.manifests.get_status(self.folder)
        if have["status"] == "SUCCEEDED":
            return have
        start = time.time()
        machine = dict(device=self.device, gpu=torch.cuda.get_device_name() if self.device.startswith("cuda") else None, threads=torch.get_num_threads())
        self.clear()
        common.status(self.folder, "RUNNING", run_id=self.row.run_id, stage=self.row.stage, **machine)
        try:
            out = getattr(self, f"run_{self.row.stage}")()
        except BaseException as e:
            common.status(self.folder, "FAILED", run_id=self.row.run_id, stage=self.row.stage, reason=f"{type(e).__name__}: {e}", **machine)
            raise
        if out is None:
            common.status(self.folder, "RUNNING", run_id=self.row.run_id, stage=self.row.stage, note="stopped after the wanted number of epochs; run it again to go on", **machine)
            return common.manifests.get_status(self.folder)
        peak, held = (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()) if self.device.startswith("cuda") else (None, None)
        common.status(self.folder, "SUCCEEDED", run_id=self.row.run_id, stage=self.row.stage, seconds=time.time() - start, peak_bytes=peak, held_bytes=held, versions=common.manifests.versions(), result=out, **machine)
        return common.manifests.get_status(self.folder)


class _World(World):
    """The same cohorts and readers under another model section"""

    def __init__(self, base, values):
        self.config = type("Values", (), values)
        self._cohorts, self._readers = base.cohorts, base.readers


def _cpu(state):
    return {k: v.detach().cpu() for k, v in state.items()}


def score_seal(world, sealed, path, scope):
    """{task: result of the foundation's score} for the tasks that both the forecasts and the outcomes support"""
    out, names = {}, {n[2:] for n in sealed.arrays(sealed.predictions[0]) if n.startswith("p/")}
    for p in sealed.predictions:
        names |= {n[2:] for n in sealed.arrays(p) if n.startswith("p/")}
    for name in sorted(names):
        t = registry.task(name)
        for d, c in world.cohorts.items():
            if not t.covers(d):
                continue
            mine = [a for a in scope.predict if a.dataset == d]
            store = c.outcomes(scope.predict)
            if t.head == "onset":
                loss = evaluate.onset_scores(sealed, store.open(sealed, t.kind, t.definition), t)
                out.setdefault(name, dict(rows=[], summary={}))["summary"]["loss"] = dict(per_asset=loss, assets=len(loss), mean=float(np.mean(list(loss.values()))) if loss else None)
                continue
            have = store.open(sealed, t.kind, t.definition)
            queries = tuple(q for q, o in have.items() if o.status != "unsupported")
            if not mine or not queries:
                continue
            protocol = dataclasses.replace(evaluate.protocol_of(t), eligible=queries)
            r = common.score(path, store, protocol)
            if name in out:
                r = dict(evaluate.merge([out[name], r]), protocol=r["protocol"], seal=r["seal"], run_id=r["run_id"])
            out[name] = r
    return out
