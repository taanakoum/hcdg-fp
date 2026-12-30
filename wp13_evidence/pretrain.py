"""Self-supervision without any label: hidden parts, the next observation, and which recordings belong together.

L = L_mask + 0.5 L_retrieval + 0.5 L_next. The teacher is a moving average of the local encoder and reads uncorrupted recordings one at a time.
"""

import copy
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .encoders import CrossBlock
from .packing import PAD
from .registry import KINDS, MODALITIES

EMA, HEAT = 0.996, 0.1
ROOT = 0.2  # share of recordings that are hidden as a whole
WEIGHTS = dict(mask=1.0, retrieval=0.5, next=0.5)


class Pretext(nn.Module):
    """Heads of the three tasks around a Backbone. They are thrown away after pretraining."""

    def __init__(self, backbone, dropout=0.1, terms=("mask", "retrieval", "next"), apart=False, sources=None, shuffled=False):
        """apart: every history that is read holds the recordings of one source group only (control: each source for itself). sources: only these source groups are read.
        shuffled: the pairs are permuted. All three are kept, so that a control stays one wherever its pretext losses are used again."""
        super().__init__()
        d = backbone.dim
        self.backbone, self.terms, self.apart = backbone, tuple(terms), apart
        self.sources, self.shuffled = None if sources is None else tuple(sources), shuffled
        self.teacher = copy.deepcopy(backbone.local).requires_grad_(False)
        self.asks = nn.Parameter(torch.randn(len(KINDS), d) * 0.02)
        self.decode, self.out = CrossBlock(d, backbone.heads, 4 * d, dropout), nn.Linear(d, d)
        self.next, self.which = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)), nn.Embedding(len(MODALITIES), d)
        self.project = nn.Linear(d, d)

    @torch.no_grad()
    def average(self):
        for t, s in zip(self.teacher.parameters(), self.backbone.local.parameters()):
            t.lerp_(s.to(t.dtype), 1 - EMA)

    def forward(self, hidden, clean, drop, pairing, shuffle=None):
        """hidden, clean: batches of the same reveals, the first with occluded inputs. drop [V]: recordings hidden as a whole. pairing: `Pairs`.
        Returns {term: (loss, support, extra)} with only the terms that have support."""
        local = self.backbone.local(hidden)
        kept = local.mask & ~drop[:, None]
        local = type(local)(local.tokens * kept[..., None], kept, local.items)
        context = self.backbone(hidden, local)
        with torch.no_grad():
            features = {(g.kind, i): (f, g) for i, g in enumerate(clean.items) for f in [self.teacher.features(g)]}
            teacher = self.teacher(clean)
        out = {}
        if "mask" in self.terms:
            out["mask"] = self.masked(hidden, clean, drop, local, context, features)
        if "next" in self.terms:
            out["next"] = self.following(hidden, drop, context, teacher)
        if "retrieval" in self.terms:
            out["retrieval"] = self.retrieval(pairing, local, shuffle)
        return {k: v for k, v in out.items() if v is not None}

    def slots_of(self, batch, context):
        """Contextual slots of every event [V, s, d], from the first row that holds it"""
        s = self.backbone.slots
        v = len(context.events)
        row = torch.full((v,), -1, device=batch.device)
        place = torch.zeros_like(row)
        n, e = (batch.row_event >= 0).nonzero(as_tuple=True)
        at = batch.row_event[n, e].flip(0)
        row[at], place[at] = n.flip(0), e.flip(0)
        x = context.tokens[:, 1:].unflatten(1, (-1, s))
        return x[row.clamp(min=0), place], row >= 0

    def masked(self, hidden, clean, drop, local, context, features):
        """Every hidden position is asked for by a learned vector and its place, answered from its own event: what is left of its tokens and its contextual slots"""
        slots, there = self.slots_of(hidden, context)
        owner = {k: torch.full((max(hidden.counts[k], 1),), -1, device=hidden.device) for k in KINDS}
        for k in KINDS:
            v, r = (hidden.ev_item[k] >= 0).nonzero(as_tuple=True)
            owner[k][hidden.ev_item[k][v, r]] = v
        total, count = 0.0, 0
        for i, g in enumerate(hidden.items):
            target, c = features[g.kind, i]
            if not torch.equal(g.at, c.at):
                raise ValueError("the occluded and the clean batch list different recordings")
            event = owner[g.kind][g.at]
            want = (g.hidden | drop[event][:, None] & c.valid) & c.valid & there[event][:, None]  # hidden in the input and really there in the target
            some = want.any(1)
            if not bool(some.any()):
                continue
            pool = self.backbone.local.pool[g.kind]
            q = self.asks[KINDS.index(g.kind)] + pool.where(g.place, g.channel)[some]
            e = event[some]
            memory = torch.cat([local.tokens[e], slots[e]], 1)
            seen = torch.cat([local.mask[e], torch.ones(len(e), slots.shape[1], dtype=torch.bool, device=e.device)], 1)
            y = self.out(self.decode(q, memory, seen[:, None].expand(-1, q.shape[1], -1)))
            loss = 1 - F.cosine_similarity(y.float(), target[some].float(), -1)
            w = want[some]
            total, count = total + ((loss * w).sum(1) / w.sum(1)).sum(), count + int(some.sum())
        return (total / count, count, {}) if count else None

    def following(self, batch, drop, context, teacher):
        """The state after a release group foretells every recording of the next one: squared error of unit vectors"""
        s, x = self.backbone.slots, context.tokens
        target = (teacher.tokens * teacher.mask[..., None]).sum(1) / teacher.mask.sum(1, keepdim=True).clamp(min=1)
        guesses, truth = [], []
        for n in range(len(batch.row_event)):
            group, event = batch.row_group[n], batch.row_event[n]
            real = group[group != PAD].unique()  # the first group is foretold by the start token alone, which says nothing
            for before, now in zip(real[:-1].tolist(), real[1:].tolist()):
                last = context.group[n] == before
                state = x[n][last].mean(0)
                for v in event[group == now].tolist():
                    if bool(teacher.mask[v].any()):
                        guesses.append(self.next(state + self.which.weight[batch.ev_modality[v]]))
                        truth.append(target[v])
        if not guesses:
            return None
        g, t = F.normalize(torch.stack(guesses).float(), dim=-1), F.normalize(torch.stack(truth).float(), dim=-1)
        return ((g - t) ** 2).sum(-1).mean(), len(guesses), {}

    def embed(self, local):
        """One unit vector per event from its source-local tokens"""
        m = local.mask[..., None].to(local.tokens.dtype)
        return F.normalize(self.project((local.tokens * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1)

    def retrieval(self, pairs, local, shuffle=None):
        """Which recording belongs to this one? Candidates: the real partner and recordings of the partner's kind from other tools, nearest in setting and
        exposure. Both directions. shuffle: a permutation of the partners (control)."""
        if not len(pairs.a):
            return None
        z = self.embed(local)
        seen = local.mask.any(1)
        ok = seen[pairs.a] & seen[pairs.b]
        neg = pairs.negatives & seen[None]
        ok &= neg.any(1)
        if not bool(ok.any()):
            return None
        a, b, neg = pairs.a[ok], pairs.b[ok], neg[ok]
        if shuffle is not None:
            b = pairs.b[shuffle][ok]
        good = (z[a] * z[b]).sum(-1, keepdim=True) / HEAT
        logits = torch.cat([good, (z[a] @ z.T / HEAT).masked_fill(~neg, float("-inf"))], 1)
        rank = (logits[:, 1:] >= good).sum(1).float()
        return -torch.log_softmax(logits, 1)[:, 0].mean(), int(ok.sum()), dict(top1=float((rank == 0).float().mean()), candidates=float(neg.sum(1).float().mean() + 1))


@dataclass
class Pairs:
    """Verified pairs of a batch: both recordings were made at the same pass of the same tool. a, b [P]; negatives [P, V] for each a."""
    a: torch.Tensor
    b: torch.Tensor
    negatives: torch.Tensor
    log: dict = field(default_factory=dict)


def pairs(batch, study, hardest=32):
    """Partners come from the acquisition record, never from a class. Negatives: same kind as the partner, another tool, no equal content; the `hardest`
    ones are those with the same settings and the nearest exposure."""
    about = [study.acquisition(ids[0]) for ids in batch.event_ids]
    index = lambda values: torch.tensor([{k: i for i, k in enumerate(dict.fromkeys(values))}[v] for v in values])
    asset, own = index([a.asset.key for a in about]), index([(a.asset.key, a.pass_id) for a in about])
    content, modality = index([a.payload_digest for a in about]), batch.ev_modality.cpu()
    exposure, settings = batch.ev_time[:, 0].cpu(), batch.ev_context.cpu()
    a, b = ((own[:, None] == own) & (modality[:, None] != modality)).nonzero(as_tuple=True)
    allowed = (asset[:, None] != asset) & (modality[:, None] == modality) & (content[:, None] != content)  # [partner, candidate]
    alike = (settings[:, None] == settings).all(-1)
    far = (exposure[:, None] - exposure).abs() + 1e9 * ~alike
    order = far.masked_fill(~allowed, float("inf")).argsort(dim=1, stable=True)[:, :hardest]
    near = torch.zeros_like(allowed).scatter(1, order, True) & allowed
    some = near[b].any(1)
    d = batch.device
    return Pairs(a[some].to(d), b[some].to(d), near[b[some]].to(d), dict(pairs=int(some.sum()), skipped=int((~some).sum())))


def pretext_loss(net, study, draws, rng, tally, device="cpu", sources=None, shuffled=False, patterns=4):
    """The three pretext losses of one update; None if nothing can be asked. draws [(asset, query numbers)]: one row per asset, its history up to the latest of them"""
    sources, shuffled = net.sources if sources is None else sources, shuffled or net.shuffled
    reveals = [study.reveals(a, [max(q)])[0] for a, q in draws]
    if sources is not None:
        reveals = [only(r, sources) for r in reveals]
    if net.apart:
        there = [sorted({e.source for e in r.sight.events} - {None}) for r in reveals]
        reveals = [only(r, {s[int(rng.integers(len(s)))]} if s else set()) for r, s in zip(reveals, there)]
    variant = f"hide{1 + int(rng.integers(patterns))}"
    clean, hidden = study.pack(reveals).to(device), study.pack(reveals, variant_of=lambda e: variant).to(device)
    if not clean.event_ids[0]:  # nothing has arrived for any of these assets
        return None
    # whole recordings disappear with everything that was derived from them
    root = {r: rng.random() < ROOT for r in sorted({r for rs in clean.event_roots for r in rs})}
    drop = torch.tensor([any(root[r] for r in rs) for rs in clean.event_roots], device=device)
    p = pairs(clean, study)
    shuffle = torch.from_numpy(rng.permutation(len(p.a))).to(device) if shuffled else None
    out = net(hidden, clean, drop, p, shuffle)
    for k, (l, n, more) in out.items():
        tally.add(k, float(l.detach()), 1.0, n)
        for name, v in more.items():
            tally.add(f"{k}.{name}", v, 1.0, n)
    return sum(WEIGHTS[k] * l for k, (l, *_) in out.items()) if out else None


def fit(study, backbone, schedule, seed, folder=None, terms=("mask", "retrieval", "next"), shuffled=False, sources=None, device="cpu", assets=4, queries=8, stop_after=None, patterns=4, apart=False, literal=False):
    """Pretrain on every training asset of the study, without a label. Returns (Pretext, optim.Result, support).

    patterns: how many of the prepared hiding patterns per recording are used. shuffled: control whose pairs are permuted. sources: only these source groups are read (single-source control).
    apart: every source learns for itself, one drawn per history (`Pretext`); together with terms=("mask",) nothing passes from one source to another.
    literal: only biases and normalization are spared by the weight decay (`optim.groups`).
    """
    from . import common, optim
    from .study import Sampler, Tally
    net = Pretext(backbone, terms=terms, apart=apart, sources=sources, shuffled=shuffled).to(device)
    everything = {a: list(range(len(study.timeline(a).queries))) for a in study.training}
    sampler, tally = Sampler(everything, assets, queries), Tally()

    def run(draws, rng, tally):
        return pretext_loss(net, study, draws, rng, tally, device, patterns=patterns)

    def step(epoch, i, rng):
        yield run(sampler.draw(rng), rng, tally)

    judges = [a for a in study.validation if len(study.timeline(a).queries)]

    def validate(epoch):
        if not judges:
            return None
        rng, part = common.manifests.stream(seed, stage="pretrain", what="validation"), Tally()  # the same masks after every epoch
        need = max(assets - len(judges), 1)  # negatives need other tools; training assets may serve as those
        draws = [(a, [len(study.timeline(a).queries) - 1]) for a in (*judges, *study.training[:need])]
        with torch.no_grad():
            value = run(draws, rng, part)
        return None if value is None else float(value)

    parameters = optim.groups([(m, "new") for m in (net.backbone, net.decode, net.out, net.next, net.which, net.project)] + [(net, "new")], dict(schedule.rates), literal=literal)
    # queries, router and heads are not here: a backbone checkpoint knows no task
    result = optim.loop(net, parameters, step, validate, schedule, sampler.steps, seed, "pretrain", folder, after=net.average, trained=[m for m in net.children() if m is not net.teacher],
                        about=dict(scope=study.train_scope.digest, terms=list(terms), shuffled=shuffled, sources=sources, patterns=patterns, **{k: True for k, on in dict(apart=apart, literal=literal).items() if on}), stop_after=stop_after)
    return net, result, tally.record()


def only(reveal, sources):
    """A reveal without the recordings of the other source groups, in its whole history"""
    import dataclasses
    s = dataclasses.replace(reveal.sight, events=tuple(e for e in reveal.sight.events if e.source in sources))
    keep = {e.event_id for e in s.events}
    return dataclasses.replace(reveal, sight=s, present=0, members=tuple([tuple(i for i in reveal.members[0] or () if i in keep)] + [None] * (len(reveal.members) - 1)))


def surprise(net, batch):
    """Normal-only baseline: 1 - cosine between what the past foretold and what arrived, per event [V]; NaN where nothing came before"""
    with torch.no_grad():
        local = net.teacher(batch)
        context = net.backbone(batch)
        target = (local.tokens * local.mask[..., None]).sum(1) / local.mask.sum(1, keepdim=True).clamp(min=1)
        out = torch.full((len(target),), float("nan"), device=batch.device)
        for n in range(len(batch.row_event)):
            group, event = batch.row_group[n], batch.row_event[n]
            real = group[group != PAD].unique()
            for before, now in zip(real[:-1].tolist(), real[1:].tolist()):
                state = context.tokens[n][context.group[n] == before].mean(0)
                for v in event[group == now].tolist():
                    if bool(local.mask[v].any()):
                        out[v] = 1 - F.cosine_similarity(net.next(state + net.which.weight[batch.ev_modality[v]]), target[v], 0)
    return out
