"""Which tensors of a network really learn, from which loss, and whether anything learns that should not.

Every loss of the composite objective is differentiated alone against every tensor. A table (`reach`) states beforehand which parts a loss has to move. A tensor
that should learn and gets nothing is a failure, unless a rule with a written reason excuses it; so is a gradient into frozen or withheld information.
Then one real update is made and undone, every part is disturbed and restored, and a fresh process has to repeat the forecast of the saved weights.
"""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import torch

from .. import common, optim, pretrain, registry
from ..encoders import MultiScale
from ..study import Sampler
from ..views import MASKS
from . import model as models, objectives, train

COLUMNS = ("stage", "seed", "fold", "step", "fixture", "module", "part", "loss", "intended", "parameters", "optimizer", "finite", "gradient", "relative_update", "decay_update", "output_perturbation", "reason", "verdict")
BAD = ("missing", "leak", "not finite", "not in the optimizer", "not updated", "frozen but moved", "no effect")
LOSSES = ("tasks", "gain", "interaction", "reconstruction", "info", "variance", "ssl", "episode", "latent", "balance", "diversity")
UTILITY = ("utility.context", "utility.trunk", "lift")


def reach(c):
    """{loss: prefixes of the tensors it has to move} for one configuration, in the joint stage"""
    graph = ("graph",) if c.graph else ()
    film = ("domain.hyper",) if c.graph and c.domain else ()
    up = ("backbone", "ask") + graph + film  # what everything is read from
    one = c.signal == "gain"
    attention, single = c.routing != "experts", ("quality",) if c.signal in ("quality", "reliability") else ()
    learned = c.chooses
    choice = (("router", "domain.enter") if c.domain else ("router",)) if learned else ()  # the code reaches the router through a scale of its own
    used = one and (c.routing == "attention" or learned or c.routing == "experts" and c.keyed)  # does a forecast read the utility?
    open_ = () if c.faithful or not used else (*UTILITY, "utility.head", "utility.second") + (("effects",) if c.effects != "none" and not attention else ())
    memory = ("memory",) if c.graph and c.decoder > 2 else ()
    tasks = (*up, *memory, "attention" if attention else "experts", "heads", *choice, *(single if not attention else ()), *open_)
    if attention and not c.graph:
        tasks = tuple(t for t in tasks if t != "domain.hyper")
    out = dict(tasks=tasks, ssl=("backbone",))
    if attention:  # plain attention reads the source-local tokens; the graph speaks to it only through the utility
        out["tasks"] = tuple(t for t in tasks if t not in ("graph", "domain.hyper") or open_)
    if one:
        lift = UTILITY if c.graph else UTILITY[:2]
        more = ("evidence.posterior", "evidence.back") if c.evidence else ()  # the prior learns from the divergence alone
        out |= dict(gain=(*up, *lift, "utility.head", *more), info=(*up, *lift, "utility.second", *more), variance=(*up, *lift, "utility.second", *more))
        if c.effects != "none":
            nodes = ("graph.nodes", "graph.layers", "graph.norm") if c.graph else ()  # the effects read the nodes of a view, not the summary that joins them with the past
            out |= dict(interaction=("backbone", "ask", *nodes, *film, "effects"), reconstruction=(*up, *lift, "utility.head", *(("effects",) if c.effects == "readout" else ("effects.p", "effects.d", "effects.one")), *more))  # rank 16: its spread is a number of its own
    support = ("domain.context", "domain.asset", "domain.posterior")
    if c.domain:
        out["episode"] = tuple(dict.fromkeys((*out["tasks"], *out.get("gain", ()), *support, *(("local",) if c.local else ()))))
    if c.domain or c.evidence:
        out["latent"] = (("backbone", *support) if c.domain else ()) + ((*up, "lift", "evidence.posterior", "evidence.prior") if c.evidence else ())
    if learned:
        out["balance"] = (*up, *memory, *choice, *single, *open_)
    if c.routing == "experts" and c.experts > 1:
        out["diversity"] = (*up, *memory, "experts", *single, *open_)
    return out


def _within(name, prefixes):
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def excuse(net, name, loss, facts):
    """Why a tensor that a loss should move may get nothing in this update, or None. Every rule is checked against the batches that the loss really saw."""
    c, f = net.config, facts[PHASE.get(loss, "composite")]
    native = "backbone.local.native.signal."
    if name.startswith("heads."):
        task = next((t for t in net.names if f".{t.replace('.', '_')}." in name), None)
        if task not in f["tasks"]:
            return f"no labelled query of {task} in this update"
        return f"expert {name.split('.')[1]} is not among the two best for any labelled query of {task}" if c.weights == "top2" and (task, int(name.split(".")[1])) not in f["chosen"] else None
    if name.startswith(native + "maps."):
        key = name[len(native + "maps."):].rsplit(".", 1)[0]
        return None if key in f["maps"] else f"no visible patch of {key.split('-')[0]} at {key.split('-')[1]} Hz with {key.split('-')[2]} samples in this update"
    if name == native + "missing" and not f["hidden"]:
        return "nothing was hidden in this update"
    if name == "backbone.empty" and not f["unreadable"]:
        return "every recording of this update had something to read"
    if ".pool.text.numbers." in name and not f["numbers"]:
        return "no visible number in a clause: a clause with hidden words hides its numbers too"
    for k in registry.KINDS:
        if name.startswith("backbone.local.") and k not in f["kinds"] and f".{k}." in name:
            return f"no {k} recording in this update"
    if name == "graph.nodes.pooled" and not f["pooled"]:
        return f"no source has more than {c.latest} recordings, so none was pooled"
    if name.startswith("router.horizon") and not f["lifetimes"]:
        return "no lifetime in this update"
    return unknown(name, f)


SETTINGS = {"backbone.settings.weight": "recorded", "ask.settings.weight": "queried", "utility.context.weight": "queried", "domain.context.weight": "queried"}


def unknown(name, f):
    """A setting that nobody knows enters as zeros: the constant learns, the weight cannot"""
    return "no operating condition is known in these batches" if name in SETTINGS and not f[SETTINGS[name]] else None


NOISE = 1e-4  # of a GPU, in the units of the parameters of a forecast
PHASE = dict(ssl="ssl", episode="episode", latent="episode")


class Recorder:
    """A study that remembers the batches it packed"""

    def __init__(self, study):
        self._study, self.packs = study, []

    def __getattr__(self, name):
        return getattr(self._study, name)

    def pack(self, reveals, **more):
        b = self._study.pack(reveals, **more)
        self.packs.append((b, bool(more)))
        return b


def seen_in(packs, net, supervision):
    """What the batches of one loss can teach. Of a clean and a hidden copy only the hidden one reaches a trainable tensor."""
    copies = [b for b, changed in packs if changed]
    packs = copies or [b for b, _ in packs]
    tasks = {t for t, r in supervision.rows.items() if any(q in r for b in packs for q in b.query_ids)}
    maps, hidden, numbers, unreadable, most, own = set(), False, False, False, 0, isinstance(net.backbone.local.native["signal"] if "signal" in net.backbone.local.native else None, MultiScale)
    for b in packs:
        for g in b.items:
            hidden |= bool((g.hidden & g.valid).any()) if g.kind == "signal" and g.raw else False
            numbers |= g.numbers_valid is not None and bool(g.numbers_valid.any())
            if g.kind == "signal" and g.raw and own:  # another reader cuts its windows in another way
                i, w, c, n = g.values.shape
                shown = (g.valid & ~g.hidden).reshape(i, w, c, -1).any(0).any(0)  # [C, P]
                for j, (_, _, length) in enumerate(MultiScale.grid(g.rate, n)):
                    maps |= {MultiScale.key(registry.CHANNELS[int(ch)], g.rate, length) for k, ch in enumerate(g.channels) if bool(shown[k, j])}
        read = torch.zeros(len(b.ev_modality), dtype=torch.bool)
        for k, at in b.ev_item.items():
            ok = torch.zeros(max(b.counts[k], 1), dtype=torch.bool)
            for g in b.items:
                if g.kind == k:
                    ok[g.at] = g.valid.any(1) if g.numbers_valid is None else g.valid.any(1) | g.numbers_valid.any(1)
            read |= ((at >= 0) & ok[at.clamp(min=0)]).any(1) if at.numel() else False
        unreadable |= not bool(read.all())
        if bool((b.ev_source >= 0).any()):
            most = max(most, int(torch.bincount(b.ev_source[b.ev_source >= 0]).max()))
    latest = net.config.latest
    return dict(tasks=tasks, maps=maps, hidden=hidden, numbers=numbers, unreadable=unreadable, kinds={k for b in packs for k, n in b.counts.items() if n}, pooled=latest is not None and most > latest,
                recorded=any(bool(b.ev_context.any()) for b in packs), queried=any(bool(b.q_context.any()) for b in packs),
                lifetimes=any(registry.task(t).head == "survival" for t in tasks))


# what a fixture is

@dataclasses.dataclass
class Fixture:
    """One update of the joint objective with every random choice fixed, and one batch whose forecast is compared"""
    study: object
    table: object
    draws: list
    replays: tuple
    support: list  # assets behind the domain code
    batch: object
    held: object  # a batch of an asset that is never trained on, or None
    domains: dict
    seed: int = 17
    masks: tuple = (0, 1, 3, 7)

    @classmethod
    def of(cls, study, table=None, replays=(0,), seed=17, assets=3, queries=4, groups=None):
        source = study.eligible(study.training) if table is None else train.labelled(study, study.training, table, replays[:1]) or study.eligible(study.training)
        rng = common.manifests.stream(seed, what="gradient audit")
        draws = Sampler(source, min(assets, len(source)), queries).draw(rng)
        own = [a for a in study.training if a.dataset == draws[0][0].dataset and a != draws[0][0]][:2]
        batch = study.pack(study.reveals(draws[0][0], sorted(draws[0][1])[-2:]))
        held = study.validation[0] if study.validation else None
        held = None if held is None else study.pack(study.reveals(held, [len(study.timeline(held).queries) - 1]))
        return cls(study, table, draws, tuple(replays), own, batch, held, train.domains_of(study, groups)[0], seed)


def quiet(net, draws=2):
    """The configuration without anything random that a repeated call would draw anew"""
    return dataclasses.replace(net.config, draws=(draws, draws), expert_dropout=0.0, inputs_grad=True)


def losses(net, fixture, device="cpu", pretext=None):
    """({loss: scalar with its graph}, {phase: what its batches hold}), each loss the sum of its microbatches. Equal calls give equal numbers."""
    out, facts, draws, study, chosen = {}, {}, fixture.draws, Recorder(fixture.study), set()
    rows = fixture.study.supervision.rows

    def note(module, args, result):
        """(task, expert) pairs with any weight on a labelled query"""
        for d in result.draws if result.forecasts else ():
            on = torch.exp(d.log_weight.detach()).amax(1) > 1e-200  # [Q, T, K]
            for t, task in enumerate(result.forecasts):
                q = [i for i, name in enumerate(args[0].query_ids) if name in rows.get(task, ())]
                chosen.update((task, k) for k in range(on.shape[-1]) if q and bool(on[q, t, k].any()))
    hook = net.register_forward_hook(note)

    def close(phase):
        facts[phase] = dict(seen_in(study.packs, net, fixture.study.supervision), chosen=set(chosen)) if study.packs else None
        study.packs = []
        chosen.clear()
    stream = lambda part: common.manifests.stream(fixture.seed, what="gradient audit", part=part)
    for _, parts in train.composite(net, study, draws, fixture.table, fixture.replays[:1], fixture.seed, stream("views"), 10 ** 6, device, None, None, None, objectives.WEIGHTS):
        for k, v in parts.items():
            if v is not None:
                out[k] = v if k not in out else out[k] + v
    close("composite")
    if net.domain is not None:
        # an episode with support, or nothing could be said about the networks that read it
        sizes = (2,) if min(len(v) for v in fixture.domains.values()) > 2 else (1,)
        found, _ = train.episode(net, study, fixture.domains, stream("episode"), fixture.seed, fixture.table, fixture.replays[:1], queries=4, sizes=sizes, device=device)
        if found is not None:
            out["episode"] = found[0]
            kl = objectives.latent_loss(found[1])
            out["latent"] = kl if "latent" not in out else out["latent"] + kl
    close("episode")
    if facts["episode"] is None:
        facts["episode"] = facts["composite"]
    if pretext is not None:
        l = pretrain.pretext_loss(pretext, study, draws, stream("ssl"), train.Tally(), device)
        if l is not None:
            out["ssl"] = l
    close("ssl")
    hook.remove()
    return {k: v for k, v in out.items() if v.requires_grad}, facts


def forecast(net, batch, study, support, seed, device="cpu"):
    """Everything the network says about a batch, as one dictionary of tensors, with a code from the support assets"""
    with torch.no_grad():
        masks = torch.arange(MASKS).expand(len(batch), -1)
        code = train.support_code(net, study, support, device, limit=3) if net.domain is not None and support else None
        y = net(batch.to(device), masks, code=code)
        ok = batch.mask_valid.to(device)
        out = {k: torch.where(ok[..., None], v, torch.zeros_like(v)).double().cpu() for k, v in y.params.items()}
        if y.predicted is not None:
            out["said of the gains"] = y.predicted.gain.double().cpu()
            out["said of the teachers"] = torch.stack([y.predicted.inform, y.predicted.transfer]).double().cpu()
            if y.predicted.interaction is not None:
                out["said of the pairs"] = y.predicted.interaction.double().cpu()
    return out


def distance(a, b):
    """Largest mean absolute change of a forecast, in the units of its parameters"""
    return common.largest((a[k] - b[k]).abs().mean() for k in a)


# hard checks

def concealed(net, batch, study, device="cpu"):
    """Gradient of what is said under every view with respect to every recording that this view does not show. It has to be exactly zero, not small.
    All paths are open for this check, also those that training cuts: a leak through a detached path would be a leak all the same.

    Returns (largest gradient into a concealed recording, smallest total gradient into a visible one, views that were looked at)."""
    b, config = batch.to(device), net.config
    worst, least, looked = 0.0, float("inf"), 0
    last = len(b) - 1  # one query: what is fresh for it is no older history of another one
    b = study.pack(study.reveals(_asset(study, b.assets[last]), [_number(study, b, last)])).to(device)
    local = net.backbone.local(b)
    tokens, quality = local.tokens.detach().requires_grad_(True), b.ev_quality.detach().clone().requires_grad_(True)
    b = dataclasses.replace(b, ev_quality=quality)
    net.config = dataclasses.replace(config, faithful=False, inputs_grad=True)
    for s in range(MASKS):
        if not bool(b.mask_valid[0, s]):
            continue
        y = net(b, torch.tensor([[s]]), local=dataclasses.replace(local, tokens=tokens))
        g = torch.autograd.grad(sum(v.double().sum() for v in y.params.values()), [tokens, quality], allow_unused=True)
        size = sum(torch.zeros(len(tokens), dtype=torch.float64) if v is None else v.double().abs().flatten(1).sum(1).cpu() for v in g)
        shown = b.f_member[0, s].cpu()
        fresh, there = b.f_event[0].cpu(), b.f_event[0].cpu() >= 0
        hidden = fresh[there & ~shown]
        seen = fresh[there & shown]
        worst = common.largest([worst, *size[hidden]])
        least = min(least, float(size[seen].min()) if len(seen) else float("inf"))
        looked += 1
    net.config = config
    return worst, least, looked


def _asset(study, key):
    key = getattr(key, "key", key)
    return next(a for a in study.scope.fit if a.key == key)


def _number(study, batch, i):
    ids = [q.query_id for q in study.timeline(_asset(study, batch.assets[i])).queries]
    return ids.index(batch.query_ids[i])


# the audit

def audit(net, fixture, stage="joint", fold="", step=0, device="cpu", pretext=None, frozen=(), weights=None, schedule=None, perturb=True, tamper=None, only=None):
    """Rows of the audit table; the network is left exactly as it was.

    frozen: parts that the stage does not train. tamper(name, loss, gradient) -> gradient: only for the test that breaks a gradient on purpose. only: names of the pieces to disturb."""
    weights = weights or objectives.WEIGHTS
    before, config, mode, flags = {k: v.detach().clone() for k, v in net.state_dict().items()}, net.config, net.training, {k: p.requires_grad for k, p in net.named_parameters()}
    net.eval()
    net.config = quiet(net)
    parts = [n for n in ("backbone", *train.NEW) if n not in frozen]
    trained = train.freeze(net, parts)
    if pretext is not None:
        pretext.eval()
        pretext.backbone = net.backbone
    groups = optim.groups(trained)
    member = {id(p) for g in groups for p in g["params"]}
    names = [(n, p) for n, p in net.named_parameters()]
    learn = [(n, p) for n, p in names if p.requires_grad]
    want, rows, total = reach(net.config), [], {n: None for n, _ in learn}
    part_of = {id(p): k for k, v in net.groups().items() for m in v for p in m.parameters()}
    base = dict(stage=stage, seed=fixture.seed, fold=fold, step=step, fixture="training")
    found, facts = losses(net, fixture, device, pretext)
    for loss in LOSSES:
        if loss not in found:
            continue
        g = torch.autograd.grad(found[loss], [p for _, p in learn], retain_graph=True, allow_unused=True)
        got = {n: v for (n, _), v in zip(learn, g)}
        if tamper is not None:
            got = {n: tamper(n, loss, v) for n, v in got.items()}
        for n, p in names:
            v = got.get(n)
            size = 0.0 if v is None else float(v.double().norm())
            finite = 1.0 if v is None else float(torch.isfinite(v).double().mean())
            meant, reason, verdict = p.requires_grad and _within(n, want.get(loss, ())), "", "learns"
            if finite < 1:
                verdict = "not finite"
            elif meant and size == 0:
                reason = excuse(net, n, loss, facts) or ""
                verdict = "expected zero" if reason else "missing"
            elif not meant and size > 0:
                verdict = "leak"
            elif not meant:
                verdict, reason = "expected zero", "frozen in this stage" if not p.requires_grad else f"{loss} does not reach this part by design"
            rows.append(dict(base, module=n, part=part_of[id(p)], loss=loss, intended=meant, parameters=p.numel(), optimizer=id(p) in member, finite=finite, gradient=size, reason=reason, verdict=verdict))
            if v is not None and weights.get(loss):
                total[n] = weights[loss] * v if total[n] is None else total[n] + weights[loss] * v
    absent = [k for k in want if k not in found]
    del found
    rows += _update(net, names, total, groups, member, part_of, base, schedule)
    _restore(net, before)
    if perturb:
        rows += _disturb(net, fixture, base, part_of, device, only=only)
        _restore(net, before)
    worst, least, looked = concealed(net, fixture.batch, fixture.study, device)
    rows.append(dict(base, module="withheld recordings", part="", loss="forecast", intended=False, parameters=0, optimizer=False, finite=1.0, gradient=worst,
                     reason=f"{looked} views; the weakest visible recording has {least:.2e}", verdict="leak" if worst != 0 else "expected zero"))
    net.config = config
    net.train(mode)
    for k, p in net.named_parameters():
        p.requires_grad_(flags[k])
    rows = [{c: r.get(c) for c in COLUMNS} for r in rows]
    return rows, dict(absent=absent, facts={p: None if f is None else {k: sorted(v) if isinstance(v, set) else v for k, v in f.items()} for p, f in facts.items()}, problems=problems(rows))


def _restore(net, before):
    with torch.no_grad():
        for k, v in net.state_dict().items():
            v.copy_(before[k])
    if any(not torch.equal(v, before[k]) for k, v in net.state_dict().items()):
        raise RuntimeError("the network was not restored")


def _update(net, names, total, groups, member, part_of, base, schedule):
    """One clipped AdamW step with the weighted sum of all losses: who is in the optimizer, who moves, and what of it is only decay"""
    rows, old = [], {n: p.detach().clone() for n, p in names}
    for n, p in names:
        p.grad = None if total.get(n) is None else total[n].to(p.dtype)
    params = [p for g in groups for p in g["params"]]
    norm = float(torch.nn.utils.clip_grad_norm_(params, optim.CLIP if schedule is None else schedule.clip))
    opt = torch.optim.AdamW(groups, betas=optim.BETAS, eps=optim.EPS, foreach=False)
    rate = {id(p): (g["lr"], g["weight_decay"]) for g in groups for p in g["params"]}
    opt.step()
    for n, p in names:
        size = float(old[n].double().norm())
        lr, decay = rate.get(id(p), (0.0, 0.0))
        moved = (p.detach().double() - old[n].double())
        shrink = -lr * decay * old[n].double() if p.grad is not None else torch.zeros_like(moved)
        learned = float((moved - shrink).norm())
        gradient = 0.0 if p.grad is None else float(p.grad.double().norm())
        verdict = "learns"
        if not p.requires_grad:
            verdict = "frozen but moved" if float(moved.abs().max()) > 0 else "expected zero"
        elif id(p) not in member:
            verdict = "not in the optimizer"
        elif gradient > 0 and learned == 0:
            verdict = "not updated"
        elif gradient == 0:
            verdict = "expected zero"
        rows.append(dict(base, module=n, part=part_of[id(p)], loss="total", intended=p.requires_grad, parameters=p.numel(), optimizer=id(p) in member, finite=1.0, gradient=gradient,
                         relative_update=learned / max(size, 1e-12), decay_update=float(shrink.norm()) / max(size, 1e-12), verdict=verdict,
                         reason=f"norm before clipping {norm:.3g}" if verdict == "learns" else "frozen in this stage" if not p.requires_grad else "see the rows of the single losses"))
        p.grad = None
    return rows


def pieces(net):
    """{name: tensors} of the pieces that are disturbed one at a time: the children of every part"""
    out = {}
    for n, p in net.named_parameters():
        out.setdefault(".".join(n.split(".")[:3 if n.startswith(("backbone", "heads")) else 2]), []).append(p)
    return out


def _disturb(net, fixture, base, part_of, device, size=0.05, only=None):
    """Noise on one piece after the other. A piece that changes no forecast is dormant, whatever its gradient says."""
    rows, g = [], torch.Generator().manual_seed(fixture.seed)
    for name, batch in (("training", fixture.batch), ("held out", fixture.held)):
        if batch is None:
            continue
        say = lambda: forecast(net, batch, fixture.study, fixture.support, fixture.seed, device)
        start = say()
        noise = distance(start, say())
        if noise > limit(device):
            raise RuntimeError(f"two equal calls gave two forecasts, {noise} apart")
        reaches = _reads(net, batch)
        for piece, tensors in pieces(net).items():
            if only is not None and piece not in only:
                continue
            keep = [p.detach().clone() for p in tensors]
            with torch.no_grad():
                for p in tensors:
                    spread = float(p.double().pow(2).mean().sqrt())
                    p += (size * max(spread, 0.1) * torch.randn(p.shape, generator=g)).to(p)
                change = distance(start, say())
                change = change if change > 3 * noise else 0.0
                for p, k in zip(tensors, keep):
                    p.copy_(k)
            reason = "" if change > 0 else reaches(piece)
            rows.append(dict(base, fixture=name, module=piece, part=part_of[id(tensors[0])], loss="disturbed", intended=not reason, parameters=sum(p.numel() for p in tensors), optimizer=None, finite=1.0,
                             gradient=None, output_perturbation=change, reason=reason, verdict="learns" if change > 0 else "expected zero" if reason else "no effect"))
    return rows


class _NONE:
    rows = {}


def _reads(net, batch):
    """Why a piece cannot change the forecast of this batch, or an empty string"""
    kinds, f = {k for k, n in batch.counts.items() if n}, seen_in([(batch, False)], net, _NONE)
    survives = any(registry.task(t).head == "survival" and registry.task(t).covers(batch.dataset) for t in net.names)

    def why(piece):
        if piece.startswith("heads."):
            task = next((t for t in net.names if piece.endswith(t.replace(".", "_"))), None)
            return "" if task is None or registry.task(task).covers(batch.dataset) else f"{task} does not exist on this data set"
        for k in registry.KINDS:
            if piece.startswith("backbone.local") and piece.endswith(k) and k not in kinds:
                return f"no {k} recording in this batch"
        if piece == "backbone.local.native" and not kinds & set(net.backbone.local.native):
            return "nothing in this batch is read by an encoder that learns"
        if piece == "backbone.empty":
            return "every recording of this batch has something to read" if not f["unreadable"] else ""
        if piece.startswith("router.horizon") and not survives:
            return "no lifetime is forecast on this data set"
        return unknown(piece, f) or ""
    return why


def problems(rows):
    return [r for r in rows if r["verdict"] in BAD]


def write(folder, rows, note):
    """gradient_audit.parquet and a summary that a person can read"""
    import pandas

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    table = pandas.DataFrame(rows, columns=COLUMNS)
    path = folder / "gradient_audit.parquet"
    if path.exists():
        raise PermissionError(f"{path} exists; an audit is never replaced")
    part = path.with_suffix(".part")
    table.to_parquet(part, index=False)
    common.patient(part.replace, path)
    counts = table.groupby(["loss", "verdict"]).size().unstack(fill_value=0)
    common.write(folder / "gradient_audit.json", json.dumps(dict(note, rows=len(rows), verdicts={str(k): {str(a): int(b) for a, b in v.items()} for k, v in counts.to_dict("index").items()}), indent=1, default=str))
    return path


# a fresh process

def reproduce(net, study, batch, folder, about, encoders=None):
    """Save, start a new interpreter, load strictly, forecast the same batch. True if every number is identical; on a GPU, which promises less, within NOISE."""
    folder = Path(folder)
    digest = train.save_model(folder / "model", net, study, about)
    with torch.no_grad():
        y = net.eval()(batch)
    blob = dict(batch=batch, encoders=net.facts.features if encoders is None else encoders, arm=net.config.arm, threads=torch.get_num_threads(), device=str(batch.device), said={k: v.cpu() for k, v in y.params.items()})
    torch.save(blob, folder / "fixture.pt")
    run = subprocess.run([sys.executable, "-B", "-m", "wp13_evidence.v5.audit", str(folder)], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2])
    if run.returncode:
        raise RuntimeError(f"the fresh process failed: {run.stderr[-600:]}")
    told = json.loads(run.stdout.strip().splitlines()[-1])
    return repeated(told, batch.device), dict(checkpoint=digest, distance=told)


def repeated(distance, device):
    """A number that is not finite is no repetition"""
    return bool(distance) and common.largest(distance.values()) <= limit(device)


def limit(device):
    """How much two equal calls may differ"""
    return NOISE if torch.device(device).type == "cuda" else 0.0


def _again(folder):
    folder = Path(folder)
    blob = torch.load(folder / "fixture.pt", weights_only=False)  # written by the parent process a moment ago
    torch.set_num_threads(blob["threads"])
    net, *_ = train.load_model(folder / "model", encoders=blob["encoders"], arms=(blob["arm"],), device=blob["device"])
    with torch.no_grad():
        y = net(blob["batch"]).params
    if set(y) != set(blob["said"]):
        raise ValueError("other tasks than before")
    print(json.dumps({k: float((v.cpu().double() - blob["said"][k].double()).abs().max()) for k, v in y.items()}))


assert set(objectives.WEIGHTS) == set(LOSSES) and models.FULL is not None
if __name__ == "__main__":
    _again(sys.argv[1])
