"""What a network that never saw a data set (or a device) is worth there after 0, 1, 2, 4 or 8 labelled assets.

One row of a list is one way to use one support set. The support sets are drawn once for all ways, seeds and arms, and inside a draw every budget and way forecasts
the same evaluation assets, whose labels nobody here can read: the forecasts are sealed and scored like all others.

    zero      no support: the network as it is, where an output for the target exists; elsewhere there is no answer, and that is said
    shared    new queries and heads, everything else as the other data sets left it, the domain code is the prior
    code      the same with the code that the support assets give
    adapter   hypernetwork, gate and local correction learn along; inside the support the code of an asset comes from the others
    lora8, lora16, final, full    parts of the history learn along (`tuning`)
    lora      maps of low rank with as many new numbers as the parts that `adapter` trains
    local     new queries and heads on the untrained network: nothing is borrowed and little is learned
    twin      the same network trained on the support assets alone
    embed     states of all target assets, for prototypes, linear probes and the rejection of unknown faults

How long to train is found inside the support: from two assets on, each half judges a fit on the other half; the mean of the two best epochs is used for the fit
on all of them. The same losses decide, per task, whether to borrow at all (`choice` in the report). Neither ever sees an evaluation asset.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass

import torch

from .. import adaptation, common, registry
from ..optim import Schedule
from ..study import Sampler, Tally, microbatches
from . import model as models
from . import objectives, train, tuning

HEADS = ("queries", "heads")


@dataclass(frozen=True)
class Way:
    start: str = "source"  # or fresh: nothing is taken from the other data sets
    learns: tuple = HEADS
    tune: str = "frozen"
    code: bool = False
    rate: str = "adapter"  # of the history


WAYS = {
    "shared": Way(), "code": Way(code=True), "adapter": Way(learns=(*HEADS, "domain"), code=True),
    "lora8": Way(tune="lora8"), "lora16": Way(tune="lora16"), "lora": Way(tune="lora"), "final": Way(tune="final"), "full": Way(learns=train.NEW, tune="full"),
    "local": Way("fresh"), "twin": Way("fresh", train.NEW, "full", rate="new"),
}
NAMES = ("zero", *WAYS, "embed")
CHOICE = ("adapter", "twin")  # borrow or not
READABLE = ("covered", "covered_surely", "covered_perhaps", "width", "absolute_error", "correct", "brier_300", "brier_600", "brier_1800", "brier_3600")  # scores that stand beside the loss
MOST = 16  # queries per asset that judge an epoch


def plan(options, held, repeats=None):
    """[(way, draw, budget, support, evaluation)] of one target. The support sets depend on the target alone, so all seeds and arms see the same ones."""
    out = [("zero", None, 0, (), tuple(held)), ("embed", None, 0, (), tuple(held))]
    for d in adaptation.draws(list(held), 0, [b for b in options["budgets"] if b], options["draws"]):
        if d["supported"]:
            out += [(w, d["draw"], d["size"], tuple(d["assets"]), tuple(d["evaluation"])) for w in options["ways"] if w in WAYS]
    return [v for v in out if v[0] in options["ways"]]


def refused(options, held):
    """Budgets that the target cannot give"""
    return sorted({d["size"] for d in adaptation.draws(list(held), 0, [b for b in options["budgets"] if b], options["draws"]) if not d["supported"]})


def shown(study, assets):
    """{task: {class: support assets that show it}} of the tasks with named classes. A class that nobody shows has no support: what is said about it is borrowed or guessed."""
    from ..scores import findings
    out = {}
    for t in study.supervision.tasks:
        if t.head not in ("categorical", "ordinal", "multilabel"):
            continue
        by = {c: set() for c in t.classes}
        for a, _, value, *_ in study.supervision.rows[t.name].values():
            if a not in assets:
                continue
            seen = [t.classes[int(value)]] if t.head != "multilabel" else [c for c, b, k in zip(t.classes, *(v.tolist() for v in findings(torch.tensor(float(value)), len(t.classes)))) if b and k]
            for c in seen:
                by[c].add(a)
        out[t.name] = {c: len(v) for c, v in by.items()}
    return out


def study_on(job, scales, scope, validation=(), source=True):
    """A study of the target. Scales belong to the network that reads them: those of the source, with the clocks of the support where the source knew none"""
    own = job.study(scope, None, tuple(validation))
    if not source:
        return own
    return job.study(scope, dataclasses.replace(scales, scope=own.train_scope.digest, clock={**own.fitted.clock, **scales.clock}), tuple(validation))


def network(base, study, readers, way, seed, dataset, scope, said):
    """The network of the target: tasks of the support assets, weights as the way wants them. scope, said: what the checkpoint was fitted on, and what the list says"""
    try:
        facts = train.facts_of(study, readers)
    except ValueError as e:
        raise common.contracts.Unsupported("support_without_variation", str(e)) from None
    if way.start == "source":  # an output that both share keeps its scale and its classes
        both = [k for k in base.fits if registry.task(k).covers(dataset)]
        old = base.facts
        facts = dataclasses.replace(facts, fits=dict(facts.fits, **{k: old.fits[k] for k in both}), units=tuple(dict.fromkeys((*old.units, *facts.units))),
                                    ranges=dict(facts.ranges, **{k: v for k, v in old.ranges.items() if k in both}), references=dict(facts.references, **{k: v for k, v in old.references.items() if k in both}))
    if not facts.fits:
        raise common.contracts.Unsupported("no_support", "no labelled support asset")
    if (way.code or "domain" in way.learns and way.start == "source" and way.tune == "frozen") and base.domain is None:
        raise common.contracts.Unsupported("no_domain_code", f"the arm {base.config.arm} has no domain code")
    net = models.build_model(base.config, facts, encoders=facts.features, seed=seed)
    if way.start == "source":
        own, state = net.state_dict(), base.state_dict()
        allowed = [n for n in own if n in state and own[n].shape == state[n].shape]
        lost = [n for n in own if n not in set(allowed) and not n.startswith("heads.")]
        if lost:
            raise models.Refused(f"the network of the source does not fit: {lost[:3]}")
        models.start_from(net, state, allowed, said, scope)
    if set(way.learns) - set(HEADS):
        net.config = dataclasses.replace(net.config, faithful=False)  # there is no label of a gain on the target: utility and correction learn from the task loss
    return net


class Memory:
    """States of the support assets for the domain code. The history is frozen wherever a code is used, so they are computed once."""

    def __init__(self, net, study, device):
        self.net, self.study, self.device, self.rows = net, study, device, {}

    def __call__(self, assets):
        if self.net.domain is None:
            return None
        for a in assets:
            if a not in self.rows:
                with torch.no_grad():
                    self.rows[a] = train.support_row(self.net, self.study, a, self.device)
        found = [self.rows[a] for a in assets]
        return self.net.domain.infer(torch.stack([r for r, _ in found]), torch.stack([c for _, c in found]))


def fit(net, study, way, options, seed, amp="off", rates=None, fixed=None, folder=None, device="cpu", stop_after=None, assets=4, queries=8):
    """(Result, {task: loss on the validation assets}, rank) of one fit on the training assets of a study; Result is None if the job goes on later"""
    numbers = sum(p.numel() for m in net.groups().get("domain", []) for p in m.parameters())
    rank = tuning.prepare(net, way.tune, numbers, common.manifests.stream_seed(seed, what="maps of low rank"))
    net.to(device)
    memory, eligible = Memory(net, study, device), study.eligible(study.training)
    if not eligible:
        raise common.contracts.Unsupported("no_support", "no labelled support asset")
    sampler, tally = Sampler(eligible, assets, queries), Tally()

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        w = train._weights(study, draws)
        for a, b in microbatches(study, draws):
            code = memory([v for v in study.training if v != a] or [a]) if way.code else None  # what a forecast has as well: the others
            b = b.to(device)
            out = net(b, code=code)
            parts = dict(tasks=objectives.task_loss(net, out, b, study.supervision, w, tally))
            if parts["tasks"] is not None and "domain" in way.learns and way.code:
                parts["latent"] = objectives.latent_loss(out) / len(draws)
            yield objectives.total(parts, objectives.WEIGHTS, epoch)

    def judge(epoch, tally=None):
        """Loss of the validation assets on a few queries each, the same ones after every epoch"""
        draws = [(a, [q[int(i)] for i in sorted({round(v) for v in torch.linspace(0, len(q) - 1, min(MOST, len(q))).tolist()})]) for a, q in study.eligible(study.validation).items()]
        w, value = train._weights(study, draws), 0.0
        with torch.no_grad():
            code = memory(study.training) if way.code else None
            for _, b in microbatches(study, draws):
                b = b.to(device)
                v = objectives.task_loss(net, net(b, code=code), b, study.supervision, w, tally, cell=True)
                value += 0.0 if v is None else float(v)
        return value
    judges = bool(study.validation) and bool(study.eligible(study.validation))
    schedule = Schedule(epochs=options["epochs"], fixed=fixed, steps=options["steps"], amp=amp, rates=tuple((rates or {}).items()) or Schedule(1).rates)
    result = train.run(net, study, schedule, seed, "adapt", (*(("backbone",) if way.tune != "frozen" else ()), *way.learns), step, judge if judges and fixed is None else None, sampler.steps, folder, stop_after,
                       dict(way=dataclasses.asdict(way), rank=rank), tune=way.tune, rate=way.rate)
    if result is None:
        return None, None, rank
    tuning.merge(net)
    found = {}
    if judges:
        per = Tally()
        net.eval()
        judge(0, per)
        found = {t.name: per.mean(t.name) for t in study.supervision.tasks if per.rows.get(t.name) and per.rows[t.name][1]}
    return result, found, rank


def halves(assets):
    """The support in two parts, every other asset"""
    return [tuple(assets[i::2]) for i in (0, 1)]


def adapt(job, base, scales, way, support, evaluation, said):
    """(network, study, code, log) of one way after its support, or None if the job goes on later"""
    o, seed, d, c = job.row.budget, job.row.seed, evaluation[0].dataset, job.config
    scope = common.splits.FitScope("transfer", tuple(support), tuple(evaluation), (), job.scope.fold)
    more = dict(amp=c.hardware["amp"], rates=c.losses["rates"], device=job.device, stop_after=job.stop_after, **c.batch)
    make = lambda study: network(base, study, job.world.readers, way, seed, d, job.source.digest, said)
    epochs, losses, log = [], [], {}
    if len(support) >= 2:
        for i, half in enumerate(halves(support)):
            path = job.step_folder() / f"half{i}.json"
            if not path.exists():
                s = study_on(job, scales, scope, half, way.start == "source")
                result, found, _ = fit(make(s), s, way, o, seed, folder=job.step_folder() / f"half{i}", **more)
                if result is None:
                    return None
                common.write(path, json.dumps(dict(epoch=result.epoch, judged=result.best is not None, support=found)))
            r = json.loads(path.read_text(encoding="utf-8"))
            epochs += [r["epoch"]] * r["judged"]
            losses.append(r["support"])
    s = study_on(job, scales, scope, (), way.start == "source")
    net = make(s)
    fixed = max(1, round(sum(epochs) / len(epochs))) if epochs else o["epochs"]
    result, _, rank = fit(net, s, way, o, seed, fixed=fixed, folder=job.step_folder() / "all", **more)
    if result is None:
        return None
    with torch.no_grad():
        code = Memory(net.eval(), s, job.device)(support) if way.code else None
    both = [k for k in losses[0] if k in losses[1]] if len(losses) == 2 else []
    log = dict(epoch=fixed, chosen=bool(epochs), rank=rank, support={k: (losses[0][k] + losses[1][k]) / 2 for k in both}, tasks=sorted(net.fits), trained=result.timing["updates"], classes=shown(s, set(support)))
    return net, s, code, log


def digest_of(net, *more):
    h = hashlib.sha256()
    for k, v in sorted(net.state_dict().items()):
        h.update(k.encode()), h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return common.contracts.digest([h.hexdigest(), *more])


def embeddings(job, base, study, assets):
    """{asset: (query IDs, states)} of the trained network and of the same network before any training, the control of every probe"""
    fresh = models.build_model(base.config, base.facts, encoders=base.facts.features, seed=job.row.seed).to(job.device).eval()
    return {name: {a.key: (ids, x.float()) for a, (ids, x) in adaptation.embed(net, study, assets, job.device).items()} for name, net in (("trained", base), ("untrained", fresh))}


def probes(blob, study, assets, options):
    """Rows of prototypes and linear probes on frozen states, and of the rejection of a class that nobody showed. This opens labels: only the scoring process calls it."""
    from ..extras import _classes
    out, d = [], assets[0].dataset
    drawn = adaptation.draws(list(assets), 0, options["budgets"], options["draws"])
    for task, y in _classes(study, d, assets).items():
        for source, rows in blob.items():
            X = {a: (rows[a.key][0], rows[a.key][1].double()) for a in assets}
            out += [dict(r, dataset=d, task=task, features=source) for r in adaptation.few_shot(X, y, drawn, dict(prototypes=adaptation.Prototypes, linear=adaptation.LinearProbe))]
            out += [dict(r, dataset=d, task=task, features=source) for r in adaptation.unknowns(X, y, list(assets), 0, options["draws"])]
    return out


# tables

def choices(rows):
    """[row] of the way `choice`: for every task, draw and budget the forecasts of the borrowing or of the lonely network, by the losses inside the support alone.
    rows: one per (task, dataset, arm, seed, draw, budget, way) with `support` {task: loss} and `per_asset`."""
    from . import domain
    by, out = {}, []
    for r in rows:
        by.setdefault((r["task"], r["dataset"], r["arm"], r["seed"], r["draw"], r["budget"]), {})[r["way"]] = r
    for found in by.values():
        if set(CHOICE) <= set(found):
            shared, local = (found[w] for w in CHOICE)
            t = shared["task"]
            known = t in shared["support"] and t in local["support"]
            pick = domain.choose(dict(shared=shared["support"][t], local=local["support"][t])) if known else "shared"
            out.append(dict(found[CHOICE[0] if pick == "shared" else CHOICE[1]], way="choice", borrowed=pick == "shared"))
    return out


def table(rows, against="twin"):
    """Mean loss per target, task, budget and way over the evaluation assets, and the regret against learning from the support alone (positive: borrowing did harm).
    Draws and seeds are averaged inside an asset first."""
    import numpy as np

    from .scoring import interval
    rows = [*rows, *choices(rows)]
    cell, by = {}, {}
    for r in rows:
        for a, v in r["per_asset"].items():
            cell[r["dataset"], r["task"], r["arm"], r["budget"], r["way"], r["seed"], r["draw"], a] = v
            by.setdefault((r["dataset"], r["task"], r["arm"], r["budget"], r["way"]), {}).setdefault(a, []).append((r["seed"], r["draw"], v))
    out = []
    for (d, t, arm, n, way), per in sorted(by.items(), key=str):
        row = dict(dataset=d, task=t, arm=arm, budget=n, way=way, assets=len(per), loss=float(np.mean([np.mean([v for *_, v in x]) for x in per.values()])))
        both = {a: [v - cell[d, t, arm, n, against, s, k, a] for s, k, v in x if (d, t, arm, n, against, s, k, a) in cell] for a, x in per.items()}
        both = {a: float(np.mean(v)) for a, v in both.items() if v}
        if both and way != against:
            row |= {f"regret_{k}" if k in ("low", "high") else k: v for k, v in interval(both).items() if k in ("low", "high")} | dict(regret=float(np.mean(list(both.values()))), worse=sum(v > 0 for v in both.values()), compared=len(both))
        took = [r["borrowed"] for r in rows if r["way"] == way == "choice" and (r["dataset"], r["task"], r["arm"], r["budget"]) == (d, t, arm, n)]
        more = {}
        for r in rows:
            if (r["dataset"], r["task"], r["arm"], r["budget"], r["way"]) == (d, t, arm, n, way):
                for name, values in (r.get("readable") or {}).items():
                    for a, v in values.items():
                        more.setdefault(name, {}).setdefault(a, []).append(v)
        out.append(row | (dict(borrowed=float(np.mean(took))) if took else {}) | {name: float(np.mean([np.mean(v) for v in x.values()])) for name, x in more.items()})
    return out


def paired(rows, control, candidate):
    """[(target, task, arm, budget, {asset: loss of the control minus loss of the candidate})]"""
    import numpy as np
    at = lambda way: {(r["dataset"], r["task"], r["arm"], r["budget"], r["seed"], r["draw"]): r["per_asset"] for r in rows if r["way"] == way}
    a, b, by = at(control), at(candidate), {}
    for k in a.keys() & b.keys():
        for x in a[k].keys() & b[k].keys():
            by.setdefault(k[:4], {}).setdefault(x, []).append(a[k][x] - b[k][x])
    return [(*k, {x: float(np.mean(v)) for x, v in per.items()}) for k, per in sorted(by.items(), key=str)]


assert set(CHOICE) <= set(WAYS)
