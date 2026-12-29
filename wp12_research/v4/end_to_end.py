"""The arm whose future scores reach the adapters and encoders (V4, II.6; V3.1, 4.2).

    1. the main arm up to its proposal
    2. encoders: low-rank maps in the last two blocks of the signal and photo encoders and the heads of the reader are trained together with the
       whole model under L_A (new neural blocks 1e-4, low-rank adapters 3e-5), then the native blocks themselves (stage `final`, 1e-5)
    3. every stage of V4 once more on what the tuned reader now says

Gradients. Future wear, event, residual, rank and alignment go through the released readings into heads and encoders. The density of the readings does
not: an encoder could raise it by saying the same of everything. The target of the next release group is the reading before any tuning.

Cross-fitting. Each part of the training tools is read by a copy that never saw it: its physical process, reader, scales and all of step 1 are
fitted without the part (pipeline.nested), not only its tuning. Copies come in four kinds, and those of the first two can be fitted side by side:

    watched-k   trained on the other tools and stopped by part k: finds numbers of epochs for `all`
    inner-k     trained without part k and without the part behind it, which stops it: finds numbers of epochs for applied-k
    applied-k   trained on the other tools for the numbers of inner-k: reads part k
    all         trained on all tools for the median of the watched copies: the reader of the tool to be forecast, and the numbers of epochs of step 3

The numbers of applied-k may not come from watched copies. Those that part k did not stop have trained on it, and through their stopping times its
labels would have a say in its own readings.
"""

import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from p14_common.contracts import ContractError, digest

from .. import encoders as en
from .. import joint, prepare, readers
from ..train import exported, groups_of, prepared
from . import pipeline, training

FROZEN = ("guess", "next", "hidden", "nuisance", "block", "phase", "corrupt")  # heads of the earlier stages, which no loss of this one reaches


class EndTrainer(training.Trainer):
    """The trainer of V4 with readings that carry a gradient. objective: joint.Objective, of which only the reading part is used."""

    def __init__(self, *args, objective, encoder, tails, **about):
        super().__init__(*args, **about)
        self.objective, self.encoder, self.tails = objective, encoder, tails
        self.whole = nn.ModuleDict(dict(model=self.model, encoder=encoder, tails=nn.ModuleDict(tails)))

    def now(self, T, picked, rng=None):
        """(the tools with the readings of the encoders as they are, the same readings as tensors). rng: chooses the ones that carry a gradient."""
        z, _ = self.objective.readings(self.encoder, picked, rng)
        px = list(T.proxies)
        for t, v in zip(picked, z):
            px[t] = replace(px[t], z=np.where(np.isfinite(px[t].z), v.detach().cpu().numpy(), np.nan))
        return replace(T, proxies=px), z

    def see(self, T, picked, rng=None, live=None):
        return super().see(self.now(T, picked)[0] if live is None else T, picked, rng, live)

    def terms(self, plan, T, picked, rng, *args, live=None, **about):
        T, live = self.now(T, picked, rng)
        return super().terms(plan, T, picked, rng, *args, live=live, **about)

    def groups(self, parts, lr):
        """Model as usual; adapters and heads with their own rate; the native blocks only in the last stage, with the lowest one."""
        out, s = super().groups(parts, lr), self.s
        self.encoder.eval()
        for n, p in self.encoder.named_parameters():
            p.requires_grad_(not n.startswith(FROZEN))
        maps, native = [], []
        for t in self.tails.values():
            for n, p in t.named_parameters():
                low = n.endswith((".up", ".down"))
                p.requires_grad_(low or self.native)
                (maps if low else native).append(p)
        rows = [([p for p in self.encoder.parameters() if p.requires_grad], lr), (maps, s["lr_adapter"]), (native if self.native else [], s["lr_native"])]
        return out + [dict(params=p, lr=v, top=v, weight_decay=s["weight_decay"]) for p, v in rows if p]

    def packaged(self):
        """The reader for new tools that this trainer holds."""
        data, L, first = self.objective.data, self.objective.losses, self.objective.data.fitted_reader["reader"]
        return joint.JointReader(self.encoder, first.describer, data.sources.names, None, L.center, L.spread, np.asarray(L.width), L.s.rate, first.shown, tails=dict(self.tails), grid=data.store.image_grid)

    @property
    def native(self):
        """Whether the pretrained blocks themselves learn: in the last stage only."""
        return self.stage == "final"


class Copies:
    """All copies of one split and seed. A copy is stored stage by stage, so any process can go on with it or read it."""

    def __init__(self, config, arm, settings, up, scope, seed, stages, store, device, log):
        self.arm, self.settings, self.up, self.scope, self.seed, self.stages, self.store, self.device, self.hardware = arm, settings, up, scope, seed, stages, store, device, config.hardware
        self.log, self.s = log, settings["losses"]
        self.parts = groups_of(len(up.data.assets), self.s["adapters"]["groups"])
        if len(self.parts) < 3:
            raise ContractError("the epochs of a copy are chosen without its part and one more; this needs at least three parts")
        if not isinstance(up.data.fitted_reader["reader"], readers.NeuralReader):
            raise ContractError("only a neural reader has encoders to tune")
        self.get = pipeline.getter(stages, dict(scope=scope.digest, config_digest=digest(settings), dataset=up.data.dataset, seed=seed), log, arm)
        self.done = {}

    @staticmethod
    def names(T, size):
        """(copies that find numbers of epochs, copies that use them)."""
        n = range(len(groups_of(T, size)))
        return [f"{kind}-{k}" for kind in ("watched", "inner") for k in n], [f"applied-{k}" for k in n] + ["all"]

    @staticmethod
    def needs(name, parts):
        """Copies whose numbers of epochs this one needs. parts: how many parts there are."""
        kind, _, k = name.partition("-")
        return [f"inner-{k}"] if kind == "applied" else [f"watched-{j}" for j in range(parts)] if kind == "all" else []

    @staticmethod
    def without(name, parts):
        """(tools that the copy never sees while its weights are fitted, those of them that stop it). parts: lists of tools."""
        kind, _, k = name.partition("-")
        if kind == "all":
            return [], []
        own = [int(v) for v in parts[int(k)]]
        stop = [int(v) for v in parts[(int(k) + 1) % len(parts)]] if kind == "inner" else own if kind == "watched" else []
        if kind == "inner":
            # Leave enough source tools for cross-fitted damage estimates inside this copy.
            capacity = sum(map(len, parts)) - len(own) - 4
            if capacity < 1:
                raise ContractError("inner stopping needs four fit tools plus separate monitor and prediction tools")
            stop = stop[:capacity]
        return sorted({*own, *stop}), stop

    def one(self, name):
        """dict(epochs, state, last, basis, make) of one copy after its last stage; fits what is not stored."""
        if name in self.done:
            return self.done[name]
        k = int(name.partition("-")[2] or len(self.parts))
        held, watch = self.without(name, self.parts)
        epochs = None if watch else median([self.one(n)["epochs"] for n in self.needs(name, len(self.parts))])
        b = pipeline.basis(name, self.settings, self.up, self.seed, self.store, self.hardware, held, watch)
        report = pipeline.staged(self.arm, self.settings, [b], self.up, self.scope, self.seed, self.stages, self.device, self.log, self.hardware, training.STAGES[:3], epochs)
        found, state, trainer = dict(report["epochs"]) if watch else dict(epochs), None, None
        last = digest([b.last, joint.trunk_digest(self.up.data)])
        begin = {n: v.detach().cpu().clone() for n, v in b.model.state_dict().items()}
        for stage in ("joint", "final"):
            def work(part=None, stage=stage):
                nonlocal trainer
                trainer = trainer or self.new(b, k, begin)
                if state is not None:
                    trainer.whole.load_state_dict(state)
                got = trainer.run(stage, b.round.train, b.round.left, None if watch else epochs[stage], part)
                return dict(state={n: v.detach().cpu().clone() for n, v in trainer.whole.state_dict().items()}, report=got)
            key = [last, stage, self.seed, k, training.key_of(self.settings, stage), {n: self.s[n] for n in ("adapters", "lr_adapter", "lr_native")}, None if watch else epochs[stage]]
            stored, last = self.get("v4-copies", key, work)
            state, found[stage] = stored["state"], stored["report"]["epochs"]
        self.done[name] = dict(epochs=found, state=state, last=last, make=lambda: self.new(b, k, begin))
        return self.done[name]

    def new(self, b, k, begin):
        """A trainer whose heads are trained as in the reader stage, on the tools of this copy alone, with untouched encoders and the model of step 1."""
        data, own, s, fit_on = b.up.data, (b.up.inner or b.up).data, self.s, b.round.train
        rd = data.fitted_reader
        ns = readers.NeuralSettings(**{f: v for f, v in own.reader_settings.items() if f in readers.NeuralSettings.__dataclass_fields__})
        mine, _, _, baseline, _ = prepared(own, own.reader_settings)
        rows = data.rows()  # all tools, so that a tool left out can be read; targets of the change only for those that train
        at, rows.residual = {n: i for i, n in enumerate(mine.ids)}, np.full((len(rows.ids), 3), np.nan)
        for i, n in enumerate(rows.ids):
            if n in at:
                rows.residual[i] = mine.residual[at[n]]
        torch.manual_seed(self.seed + k)
        c, spread, wd, base = readers.scales(rows, np.isin(rows.tool, fit_on))
        losses = readers.Losses(rows, ns, c, spread, wd, self.device, base)
        enc = copy.deepcopy(rd["reader"].describer).requires_grad_(True).to(self.device)
        readers.supervised(enc, readers.Tensors(rows, data.store, data.sources, self.device), losses, np.array(fit_on), None, ns, np.random.default_rng([self.seed, 3, k]), rd["report"]["epochs"])
        tails = {n: joint.Tail(prepare.ROUTES[n], "lora", s["adapters"]["rank"], self.device) for n in rd["reader"].encoder.sources if n in data.store.keys and n in prepare.ROUTES}
        batches = joint.Batches(rows, data.store, data.sources, self.device, tails)
        o = joint.Objective(data, b.tools.proxies, SimpleNamespace(baseline=baseline), rows, losses, batches, rd["calibrator"], s["adapters"], self.seed + k)
        model = b.round.make()
        model.load_state_dict(begin)
        return EndTrainer(model, b.tools, self.settings, self.seed + k, **{n: v for n, v in b.round.about.items() if n != "source"}, device=self.device, recompute=pipeline.recompute(self.hardware, self.device),
                          log=lambda m: self.log(f"{b.round.name}: {m}"), objective=o, encoder=enc, tails=tails)

    def ready(self, name):
        """The trainer of a finished copy, frozen."""
        got = self.one(name)
        t = got["make"]()
        t.whole.load_state_dict(got["state"])
        t.whole.requires_grad_(False).eval()
        return t

    def reader(self):
        """Content of a reader stage: the reader tuned on all tools, readings of every part by the copy that has not seen it, report."""
        data = self.up.data
        rd, names = data.fitted_reader, self.names(len(data.assets), self.s["adapters"]["groups"])
        rows, _, _, baseline, damage = prepared(data, data.reader_settings)
        raw, report = np.full((len(rows.ids), 4), np.nan), []
        z, sd = np.full_like(raw, np.nan), np.full_like(raw, np.nan)
        vec = np.zeros((len(rows.ids), en.SHARED + en.PRIVATE), np.float32)
        place = {event: i for i, event in enumerate(rows.ids)}
        for k, g in enumerate(self.parts):
            t, held = self.ready(f"applied-{k}"), np.flatnonzero(np.isin(rows.tool, g))
            if list(t.objective.rows.ids) != list(rows.ids):
                raise ContractError("the copies count the readings in another order")
            raw[held] = readers.predict(t.encoder, t.objective.batches, t.objective.losses, held)[0]
            z[held], sd[held] = t.objective.cal(rows.src[held], raw[held], data.sources)
            for index in g:
                events = data.events[index]
                vectors = t.objective.data.fitted_reader["vector"][events.asset]
                for i, event in enumerate(events.ids):
                    if event in place:
                        vec[place[event]] = vectors[i]
            report.append(dict(held=[int(v) for v in g], watched=self.one(f"watched-{k}")["epochs"], stopped_by=self.without(f"inner-{k}", self.parts)[1], used=self.one(f"applied-{k}")["epochs"]))
        t = self.ready("all")
        trained = sum(p.numel() for v in t.tails.values() for p in v.parameters())
        for m in (t.encoder, *t.tails.values()):
            m.to("cpu")
        reader = t.packaged()
        return exported(data, rows, raw, vec, reader, baseline, dict(epochs=rd["report"]["epochs"], damage_error_um=damage,
                                                                     joint=dict(mode="end_to_end", copies=report, epochs=self.one("all")["epochs"], native_parameters=trained)), calibrated=(z, sd))


def median(found):
    return {n: int(np.median([f[n] for f in found])) for n in found[0]}


def fit_end_to_end(config, arm, settings, up, scope, seed, stages, store, device, log, until=None):
    """until="copy:<name>": one copy; "copies": all of them, for the audit; "encoders": all of step 2; a stage of training.STAGES: stop after it in step 3."""
    if not any("trunk" in store[i] for i in up.data.events[0].ids if i in store):  # a plain feature store has none
        raise ContractError("the activations in front of the last blocks are not stored; run the cache stage and open the store with joint.TrunkStore")
    c = Copies(config, arm, settings, up, scope, seed, stages, store, device, log)
    data = copy.copy(up.data)  # the other arms keep the reader that they had
    up = replace(up, data=data)
    if until == "copies":
        return dict(copies=c)
    if until and until.startswith("copy:"):
        got = c.one(until.removeprefix("copy:"))
        return dict(epochs=got["epochs"], digest=got["last"])
    names = c.names(len(data.assets), settings["losses"]["adapters"]["groups"])[1]
    key = [data.reader_digest, [c.one(n)["last"] for n in names]]
    content, d = c.get("v4-encoders", key, c.reader)
    epochs = {k: v for k, v in content["report"]["joint"]["epochs"].items() if k != "final"}
    data.fitted_reader, data.reader_digest, data.baseline = content, digest([data.reader_digest, d]), content["baseline"]
    if until == "encoders":
        return content["report"]
    return pipeline.fit_staged(config, arm, settings, up, scope, seed, stages, store, device, log, until, epochs)
