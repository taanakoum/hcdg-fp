"""The whole network of one arm: event transformer, queries, utility, routing, heads.

What differs between arms is only how the utility of a source is learned and where it enters. Everything else, including the number of parameters
of the compared networks, is the same.
"""

import dataclasses
from dataclasses import dataclass

import torch
from torch import nn

from . import registry
from .backbone import TOKENS, Backbone
from .encoders import MultiScale, full
from .gains import EvidenceField, GainNet, PairNet, QualityGate, gather, modifier
from .heads import Heads
from .queries import Queries, plan
from .router import Joined, Router
from .views import MASKS, SOURCES

FULL = -1  # the view that holds everything that arrived
UTILITIES = ("none", "quality", "v3", "field")


@dataclass(frozen=True)
class ModelConfig:
    dims: dict  # kind -> width of the native tokens
    dim: int = 256
    heads: int = 8
    layers: int = 6
    expansion: int = 1024
    slots: int = 4
    dropout: float = 0.1
    native_signal: str | None = None  # `multiscale`: trained patches instead of cached Mantis tokens
    inputs: str = "full"
    utility: str = "none"
    modifier: str = "conditional"  # or `expansion`
    beta: float = 1.0
    tau: float = 1.0
    lam: float = 0.0  # weight of the transfer uncertainty in the router
    inform: float = 0.0  # weight of the informativeness in the router (ablation)
    contextual: bool = False  # control: the reveal is read after mixing with its history
    intercept: bool = False  # constant feature in the pair network
    modifier_grad: bool = False  # the task loss trains the utility network through the router (control without paired supervision)
    inputs_grad: bool = False  # utility losses reach the features the network reads (joint adaptation)
    checkpointing: bool = False
    fusion: str = "attention"  # or `concat`: the second family of teachers of V5, a plain model that joins one mean vector per source

    def __post_init__(self):
        if self.fusion not in ("attention", "concat") or self.fusion == "concat" and self.utility != "none":
            raise ValueError("another fusion exists for plain teachers only")
        if self.utility not in UTILITIES:
            raise ValueError(f"unknown utility {self.utility!r}")
        if self.utility != "field" and (self.lam or self.inform):
            raise ValueError("transfer uncertainty and informativeness exist in the evidence field only")
        if self.modifier == "expansion" and self.utility not in ("v3", "field"):
            raise ValueError("an expansion needs interactions")

    def record(self):
        return dataclasses.asdict(self)


@dataclass
class Output:
    """params {task: [Q, S, D]}; mass [Q, S, A, 5] of the three sources, other evidence and null."""
    params: dict
    mass: torch.Tensor
    masks: torch.Tensor  # [Q, S], FULL for everything that arrived
    context: object
    q: torch.Tensor  # [Q, A, d] after the first decoder layer
    predicted: object = None  # gains.Predicted over plan.gain
    utility: torch.Tensor | None = None  # [Q, S, A, 3] as the router used it
    evidence: object = None


def routes(p, continuous):
    """[A, G]: how the utility of every decoder query is read from the learned ones.

    V3: a survival bin takes the risk utility of exactly its horizon, otherwise that of the whole distribution. Continuous: linear between the
    horizons of the grid and constant beyond them.
    """
    w = torch.zeros(len(p.asks), len(p.gain))
    for i, a in enumerate(p.asks):
        own = [g for g, j in enumerate(p.gain) if j == i]
        if own:
            w[i, own[0]] = 1
            continue
        life = next(g for g, j in enumerate(p.gain) if (p.asks[j].type, p.asks[j].task) == ("life", a.task))
        grid = sorted((p.asks[j].horizon, g) for g, j in enumerate(p.gain) if p.asks[j].type == "risk" and p.asks[j].task == a.task)
        exact = [g for h, g in grid if h == a.horizon]
        if a.type == "crossed" or not grid or not (exact or continuous):
            w[i, life] = 1
        elif exact:
            w[i, exact[0]] = 1
        elif a.horizon <= grid[0][0] or a.horizon >= grid[-1][0]:
            w[i, grid[0][1] if a.horizon <= grid[0][0] else grid[-1][1]] = 1
        else:
            (h0, g0), (h1, g1) = next((x, y) for x, y in zip(grid, grid[1:]) if x[0] < a.horizon < y[0])
            w[i, g0], w[i, g1] = (h1 - a.horizon) / (h1 - h0), (a.horizon - h0) / (h1 - h0)
    return w


class Model(nn.Module):
    def __init__(self, config, fits, horizons=None):
        """fits: {task: TaskFit}. horizons: {survival task: seconds}, the grid on which the utility of a horizon is learned."""
        super().__init__()
        c = self.config = config
        self.fits, self.horizons = dict(fits), dict(horizons or {})
        native = {"signal": MultiScale(c.dims["signal"])} if c.native_signal == "multiscale" else {}
        self.backbone = Backbone(c.dims, c.dim, c.heads, c.layers, c.expansion, c.slots, c.dropout, native, c.checkpointing, c.inputs)
        self.queries, self.router = Queries(c.dim, c.heads, c.expansion, c.dropout, c.inputs), (Router if c.fusion == "attention" else Joined)(c.dim, c.heads, c.expansion, c.dropout)
        self.heads = Heads(fits, c.dim, c.dropout)
        self.gain = dict(none=lambda: None, quality=lambda: QualityGate(c.dim), v3=lambda: GainNet(c.dim), field=lambda: EvidenceField(c.dim))[c.utility]()
        self.pair = PairNet(c.dim, intercept=c.intercept) if c.utility == "v3" else None
        self._plans = {}

    def plan(self, dataset):
        if dataset not in self._plans:
            wanted = [t.name for t in registry.tasks_of(dataset) if t.name in self.fits]
            bins = {n: self.fits[n].bins for n in wanted if registry.task(n).head == "survival"}
            p = plan(dataset, bins, self.horizons, wanted)
            self._plans[dataset] = p, routes(p, self.config.utility == "field")
        return self._plans[dataset][0]

    # parts that are trained in different stages

    def extractor(self):
        """What the utility network reads: transformer and first decoder layer"""
        return nn.ModuleList([self.backbone, self.queries])

    def decoder(self):
        return nn.ModuleList([self.router, self.heads])

    def utility(self):
        return nn.ModuleList([m for m in (self.gain, self.pair) if m is not None])

    # forward

    def summaries(self, batch, context, masks):
        """h(S) for the wanted masks [Q, 8, d]; zero where a mask was not wanted or cannot occur (its result is never used)."""
        n = len(batch)
        h0 = self.backbone.summary(context, batch.q_row, batch.q_group)
        out = h0.new_zeros(n, MASKS, h0.shape[-1])
        out[:, 0] = h0
        want = batch.mask_valid.clone()
        want[:, [s for s in range(MASKS) if s not in masks or s == 0]] = False
        q, s = want.nonzero(as_tuple=True)
        if len(q):
            at = batch.f_event[q]
            member = batch.f_member[q, s]
            x = context.events[at.clamp(min=0)] * (at >= 0)[..., None, None]
            x = self.backbone.extend(context, batch.q_row[q], batch.q_group[q], x, member)
            h = self.backbone.summary(context, batch.q_row[q], batch.q_group[q], x, member)
            out = out.index_put((q, s), h.to(out.dtype))
        return out

    def evidence(self, batch, context, q, p):
        """Inputs of the utility network"""
        masks = (0,) if self.config.utility in ("field", "quality") else tuple(range(MASKS - 1))
        gain = torch.tensor(p.gain, device=batch.device)
        horizons = torch.tensor([p.asks[i].horizon if p.asks[i].horizon is not None else float("nan") for i in p.gain], device=batch.device, dtype=torch.float64)
        return gather(batch, context, q[:, gain], horizons, self.summaries(batch, context, masks))

    def predict_utility(self, evidence):
        with torch.autocast(evidence.q.device.type, enabled=False):
            evidence = evidence.full()
            out = self.gain(evidence)
            if self.pair is not None:
                out = dataclasses.replace(out, interaction=self.pair(evidence))
        return out

    def forward(self, batch, masks=None, context=None, override=None, beta=None, local=None):
        """masks [Q, S] of views, default: everything that arrived. override: gains.Predicted that replaces the network's own (shuffled gains,
        local adaptation, oracle). beta: 0 turns routing off without touching anything else."""
        c, p = self.config, self.plan(batch.dataset)
        w = self._plans[batch.dataset][1].to(batch.device)
        context = self.backbone(batch, local) if context is None else context
        q = self.queries(batch, context, p.asks)
        masks = torch.full((len(batch), 1), FULL, device=batch.device) if masks is None else masks.to(batch.device)
        whole = masks == FULL
        there = batch.f_event >= 0
        member = batch.f_member.gather(1, masks.clamp(min=0)[..., None].expand(-1, -1, there.shape[1])) & ~whole[..., None] | whole[..., None] & there[:, None]
        predicted = utility = evidence = None
        beta = c.beta if beta is None else beta
        if self.gain is not None:
            evidence = self.evidence(batch, context, q, p)
            evidence = evidence if c.inputs_grad else evidence.detach()
            predicted = self.predict_utility(evidence) if override is None else override
            u = modifier("conditional" if c.utility == "quality" else c.modifier, predicted, predicted.interaction, c.lam, c.inform)  # [Q, 8, G, 3]
            u = u if c.modifier_grad else u.detach()
            bits = (batch.f_source[..., None] == torch.arange(SOURCES, device=batch.device)).any(1)  # what arrived
            present = (bits * 2 ** torch.arange(SOURCES, device=batch.device)).sum(-1)
            view = torch.where(whole, present[:, None], masks)
            u = u.gather(1, view[..., None, None].expand(-1, -1, *u.shape[2:]))
            utility = torch.einsum("ag,qsgm->qsam", w.to(u.dtype), u)
        at = batch.f_event.clamp(min=0)
        if c.contextual:
            s = member.shape[1]
            x = (context.events[at] * there[..., None, None])[:, None].expand(-1, s, -1, -1, -1).flatten(0, 1)
            row, before = batch.q_row.repeat_interleave(s), batch.q_group.repeat_interleave(s)
            tokens = self.backbone.extend(context, row, before, x, member.flatten(0, 1)).unflatten(0, (-1, s))
            mask = there[..., None].expand(-1, -1, tokens.shape[-2])
        else:
            tokens, mask = context.local.tokens[at], context.local.mask[at] & there[..., None]
        x, mass = self.router(q, tokens, mask, batch.f_source, member, utility, beta, c.tau)
        with torch.autocast(x.device.type, enabled=False):
            params = self.heads(p, full(x))
        return Output(params, mass, masks, context, q, predicted, utility, evidence)

    def surviving(self, batch, masks):
        """Members of the views as [Q, S, F]"""
        return batch.f_member.gather(1, masks.clamp(min=0)[..., None].expand(-1, -1, batch.f_member.shape[-1]))


def count(module):
    return sum(p.numel() for p in module.parameters())


def subset(seed_rng, batch, extra=1):
    """[Q, 1 + extra] views for training: everything that arrived, and random valid parts of it (the simulated masks of a teacher)."""
    out = torch.full((len(batch), 1 + extra), FULL)
    valid = batch.mask_valid.cpu().numpy()
    for i in range(len(batch)):
        ok = valid[i].nonzero()[0]
        if len(ok) > 1:
            out[i, 1:] = torch.from_numpy(seed_rng.choice(ok[:-1], extra))  # the last one is everything that arrived
    return out


assert TOKENS == 32
