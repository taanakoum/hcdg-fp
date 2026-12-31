"""The networks of B V5: `encode` what is visible, forecast its utility, weigh the experts, mix their laws.

`build_model(config, registry)` is the only way in. It refuses an unknown arm, fits that lack a scale, clocks that no training asset had and native features
whose encoder is not the registered one. Nothing in this module can read an outcome.
"""

import dataclasses
import math
from dataclasses import dataclass, field

import torch
from torch import nn

from .. import common, registry
from ..backbone import clock_features
from ..encoders import CrossBlock, MultiScale, full
from ..gains import EDGE_OF, QualityGate, gather
from ..model import FULL
from ..queries import Ask, Plan
from ..router import Router as Attention
from ..scores import GAIN_CELLS
from ..views import EDGES, MASKS, SOURCES
from . import domain as domains
from . import evidence_graph as graphs
from . import experts, latent, lifetime, native, tasks, utility
from .backbone import HISTORIES, Ask as Asker
from .backbone import History
from .views import BLIND, LATEST, see, told

SURFACE = (0.0, 60.0, 300.0, 600.0)  # seconds; with eight quantiles of the fit grid the horizons on which a lifetime is routed
ROUTES = ("experts", "attention", "none")
SIGNALS = ("gain", "quality", "reliability", "none")
_BEFORE, _SOURCE = torch.tensor([e[1] for e in EDGES]), torch.tensor([e[0] for e in EDGES])
_IN = torch.tensor([[bool(s >> m & 1) for m in range(SOURCES)] for s in range(MASKS)])


@dataclass(frozen=True)
class Config:
    """One arm. The defaults are V5 Base."""
    arm: str
    dims: dict = field(default_factory=dict)  # kind -> width of the native tokens
    dim: int = 384
    heads: int = 8
    layers: int = 8
    expansion: int = 1536
    slots: int = 4
    dropout: float = 0.1
    native_signal: str | None = None
    inputs: str = "full"
    checkpointing: bool = False
    history: str = "continuous"
    decoder: int = 3  # common history, graph memory (decoder - 2 blocks), local evidence. Without a graph there is nothing for a block in between: 2
    graph: int = 3  # layers; 0: no graph
    latest: int | None = LATEST
    effects: str = "readout"  # rank16, none
    highest: int = 3  # largest coalition whose effect is learned
    signal: str = "gain"  # what is said about a source: learned law of the gain, `quality` (one number per task from the task loss), `reliability` (one for all tasks), none
    law: str = "mixture"
    routing: str = "experts"  # attention: bounded modifier of V4; none: plain attention
    experts: int = 4
    weights: str = "learned"  # equal, top2
    temperature: float = 1.0
    keyed: bool = True  # experts see the utility of a source in its keys
    expert_dropout: float = 0.1
    beta: float = 1.0
    lam: float = 0.25
    tau: float = 1.0
    inform: float = 0.0  # V4: informativeness as an extra input of the routing
    domain: bool = True
    local: bool = True
    evidence: bool = False  # stochastic evidence
    draws: tuple = (4, 32)  # training, evaluation; of the domain code and of the stochastic evidence together
    decoder_life: str = "hazard"
    wear: str = "student"  # flow: a spline flow per expert
    long_clock: bool = False  # hazard features at 10 to 10,000 s instead of 1 to 1000 s
    faithful: bool = True  # the task loss does not reach the utility networks
    inputs_grad: bool = False  # utility losses reach the features (joint stage)
    native: str = "frozen"  # how much of the pretrained signal and image encoders learns in the joint stage: `native.HOW`

    def __post_init__(self):
        rules = [(self.history in HISTORIES, "history"), (self.routing in ROUTES, "routing"), (self.signal in SIGNALS, "signal"), (self.law in utility.KINDS, "law"),
                 (self.effects in ("readout", "rank16", "none"), "effects"), (self.weights in experts.ROUTING, "weights"), (self.decoder_life in tasks.DECODERS, "decoder_life"), (self.wear in ("student", "flow"), "wear"),
                 (self.decoder == 2 or self.decoder > 2 and self.graph, "decoder"), (self.highest in (1, 2, 3), "highest"), (self.experts >= 1, "experts"), (self.native in native.HOW, "native"), (not self.dim % self.heads, "dim"),
                 (self.routing == "experts" or self.experts == 1, "one attention has one law: experts"), (self.signal == "gain" or not self.local, "a local correction needs a law of the gain: local")]
        wrong = [name for ok, name in rules if not ok]
        if wrong:
            raise ValueError(f"arm {self.arm!r}: impossible {', '.join(wrong)}")

    @property
    def chooses(self):
        """Does a router learn the weights of several experts?"""
        return self.routing == "experts" and self.experts > 1 and self.weights != "equal"

    def record(self):
        return dataclasses.asdict(self)


@dataclass
class Registry:
    """What was fitted on the training assets of one scope: the only numbers a network may be built from."""
    fits: dict  # task -> TaskFit
    scope: str
    units: tuple = registry.UNITS[:1]  # clocks of the training assets
    features: dict = field(default_factory=dict)  # kind -> digest of the encoder that made the native tokens
    ranges: dict = field(default_factory=dict)  # survival task -> (shortest, longest) horizon with a known status both ways
    references: dict = field(default_factory=dict)  # survival task -> [[horizon, loss of the reference law]]

    def record(self):
        return dict(scope=self.scope, units=list(self.units), features=dict(self.features), ranges={k: list(v) for k, v in self.ranges.items()}, references=self.references)


class Refused(ValueError):
    """A network that must not be built, with the reason"""


@dataclass
class State:
    """What was seen: `encode` makes it, and every later part reads only this."""
    batch: object
    context: object
    history: torch.Tensor  # [Q, 8, d] h(S)
    evidence: object  # gains.Evidence without queries: source means, quality, offsets
    seen: object


@dataclass
class Draw:
    """One draw of the latent variables"""
    law: object = None  # utility law [Q, G, 12]
    moments: torch.Tensor | None = None  # [Q, G, 12, 2]
    effects: torch.Tensor | None = None  # [Q, G, 8]
    effects_logvar: torch.Tensor | None = None
    stats: torch.Tensor | None = None  # [Q, G, 12, 7]
    log_weight: torch.Tensor | None = None  # [Q, S, T, K]
    residuals: torch.Tensor | None = None  # [Q, S, T, K, d]
    evidence_kl: torch.Tensor | None = None  # [Q, G, 12]
    strengths: torch.Tensor | None = None
    latent: dict | None = None
    vectors: torch.Tensor | None = None  # [Q, S, T, d], what the experts made of a query together


@dataclass
class Predicted:
    """Utility over the reported asks, in the form of `gains.Predicted` with what the mixture adds. All [Q, G, 12], interactions [Q, G, 6]."""
    gain: torch.Tensor
    logvar: torch.Tensor
    interaction: torch.Tensor | None = None
    inform: torch.Tensor | None = None
    transfer: torch.Tensor | None = None  # log variance between teachers
    positive: torch.Tensor | None = None
    adverse: torch.Tensor | None = None
    q10: torch.Tensor | None = None
    q50: torch.Tensor | None = None
    q90: torch.Tensor | None = None
    beyond10: torch.Tensor | None = None  # chance of a gain above 0.1 and 0.25 of the reference loss
    beyond25: torch.Tensor | None = None
    cdf: torch.Tensor | None = None  # [Q, G, 12, 19] at the common edges, for one score of all kinds of laws


@dataclass
class Output:
    forecasts: dict  # task -> tasks.Forecast
    params: dict  # task -> [Q, S, D] for the common scorers
    masks: torch.Tensor
    mass: torch.Tensor | None
    context: object
    draws: list
    predicted: Predicted | None
    code: object = None
    asks: tuple = ()
    vectors: dict | None = None  # task -> [Q, S, d], if somebody asked for them
    extra: dict = field(default_factory=dict)  # name -> [Q, ...], stored beside the forecasts


def asked(fits, dataset):
    """What every query of a data set is asked: one ask per task, then the reported risks. Labels of gains are made for the same list without a network."""
    own = [t for t in registry.TASKS if t.name in fits and t.covers(dataset)]
    if not own:
        raise ValueError(f"no supported task on {dataset}")
    return (*(Ask(t.type, t.name) for t in own), *(Ask("risk", t.name, float(h)) for t in own if t.head == "survival" for h in t.horizons if h < fits[t.name].bins * t.width))


def horizons_of(task, fit):
    """The twelve horizons on which the weights of a lifetime are averaged"""
    end = fit.bins * task.width
    return (*SURFACE, *(end * (i + 0.5) / 8 for i in range(8)))


class Model(nn.Module):
    def __init__(self, config, facts):
        super().__init__()
        c = self.config = config
        self.facts = facts
        self.fits = {k: dataclasses.replace(f, form="flow" if c.wear == "flow" and registry.task(k).head == "student" else "") for k, f in facts.fits.items()}
        d = c.dim
        own = {"signal": MultiScale(c.dims["signal"])} if c.native_signal == "multiscale" else {}
        self.backbone = History(c.dims, d, c.heads, c.layers, c.expansion, c.slots, c.dropout, own, c.checkpointing, c.inputs, c.history)
        self.ask = Asker(d, c.heads, c.expansion, c.dropout, c.inputs)
        self.graph = graphs.Graph(d, c.graph, c.heads, c.dropout) if c.graph else None
        self.lift = nn.Linear(d, d, bias=False) if c.graph and c.signal == "gain" else None
        if self.lift is not None:
            nn.init.zeros_(self.lift.weight)  # B5-003: a graph that says nothing changes nothing
        self.memory = nn.ModuleList(CrossBlock(d, c.heads, c.expansion, c.dropout) for _ in range(c.decoder - 2)) if c.graph else nn.ModuleList()
        self.utility = utility.Utility(d, c.law, len(registry.CONTEXT) * 2) if c.signal == "gain" else None
        self.quality = {"quality": lambda: nn.Sequential(nn.LayerNorm(d + 18), nn.Linear(d + 18, 256), nn.GELU(), nn.Linear(256, 1)), "reliability": lambda: QualityGate(d)}.get(c.signal, lambda: None)()
        self.effects = None if c.signal != "gain" or c.effects == "none" else graphs.Effects(d, c.highest) if c.effects == "readout" else graphs.Rank16(d)
        self.domain = domains.Domain(d, len(registry.CONTEXT) * 2, c.chooses, bool(c.graph), c.inputs not in ("clock", "content")) if c.domain else None
        self.local = domains.Local(utility.WIDTH[c.law]) if c.domain and c.local else None
        self.evidence = latent.Evidence(d) if c.evidence else None
        if c.routing == "experts":
            self.experts = nn.ModuleList(experts.Expert(d, c.heads, c.expansion, c.dropout, bool(c.graph), c.keyed and c.signal != "none") for _ in range(c.experts))
            self.router = experts.Router(d, c.experts, c.weights if c.experts > 1 else "equal", c.temperature)
        else:
            self.attention = Attention(d, c.heads, c.expansion, c.dropout)
        scales, parts = (lifetime.LONG, 1) if c.long_clock else (lifetime.SCALES, lifetime.PARTS)
        self.names = tuple(t.name for t in registry.TASKS if t.name in self.fits)
        self.heads = nn.ModuleList(nn.ModuleDict({tasks.key(registry.task(n)): tasks.Head(registry.task(n), self.fits[n], d, c.dropout, c.decoder_life, scales, parts, c.wear) for n in self.names})
                                   for _ in range(c.experts))
        self._plans = {}

    # what is asked

    def plan(self, dataset):
        """asks: one per task, then the reported risks, then the horizons that only the routing of a lifetime reads. `gain`: the first two groups."""
        if dataset not in self._plans:
            own = [registry.task(n) for n in self.names if registry.task(n).covers(dataset)]
            self._plans[dataset] = Asked(dataset, asked(self.fits, dataset), {t.name: self.fits[t.name].bins for t in own if t.head == "survival"}, len(own))
        return self._plans[dataset]

    def _asks(self, batch, p, floating=None, surface=True):
        """(all asks, horizons [Q, G], task of every ask [G], rows of the routing [T, G]). floating {task: seconds [Q, H]}: horizons that differ between queries"""
        own, n = [registry.task(a.task) for a in p.asks[:p.count]], len(batch)
        asks, seconds = list(p.asks), [torch.full((n,), math.nan if a.horizon is None else a.horizon, dtype=torch.float64) for a in p.asks]
        use = torch.zeros(p.count, 0)
        for i, t in enumerate(own):
            if t.head == "survival" and surface:
                for h in horizons_of(t, self.fits[t.name]):
                    asks.append(Ask("risk", t.name, h))
                    seconds.append(torch.full((n,), h, dtype=torch.float64))
        first = len(asks)
        for t in own:
            for v in (floating or {}).get(t.name, torch.zeros(n, 0, dtype=torch.float64)).T:
                asks.append(Ask("risk", t.name, None))
                seconds.append(v.cpu().double())
        of = torch.tensor([[t.name for t in own].index(a.task) for a in asks])
        use = torch.zeros(p.count, len(asks))
        for i, t in enumerate(own):
            at = [j for j in range(len(p.asks), first) if int(of[j]) == i] or [i]
            use[i, at] = 1 / len(at)
        return asks, torch.stack(seconds, 1).to(batch.device), of.to(batch.device), use.to(batch.device)

    # what is seen

    def encode(self, batch, context=None, local=None):
        c = self.config
        native.check(self, batch)
        context = self.backbone(batch, local) if context is None else context
        h0 = self.backbone.summary(context, batch.q_row, batch.q_group)
        out = h0.new_zeros(len(batch), MASKS, h0.shape[-1])
        out[:, 0] = h0
        want = batch.f_member.any(-1).clone()  # a view with nothing fresh is the common history
        q, s = want.nonzero(as_tuple=True)
        if len(q):
            at, member = batch.f_event[q], batch.f_member[q, s]
            x = context.events[at.clamp(min=0)] * (at >= 0)[..., None, None]
            more = {} if c.history == "release" else dict(clock=self.backbone.clock(batch, at))
            x = self.backbone.extend(context, batch.q_row[q], batch.q_group[q], x, member, **more)
            out = out.index_put((q, s), self.backbone.summary(context, batch.q_row[q], batch.q_group[q], x, member).to(out.dtype))
        same = ~want  # views whose fresh part is empty
        history = torch.where(same[..., None], h0[:, None], out)
        batch = told(batch, c.inputs)  # from here on everything reads what the control of the inputs leaves, as the history does
        if c.inputs in BLIND:
            context = dataclasses.replace(context, local=dataclasses.replace(context.local, tokens=torch.zeros_like(context.local.tokens), mask=torch.zeros_like(context.local.mask)))
        nothing = h0.new_zeros(len(batch), 1, 1)
        evidence = gather(batch, context, nothing, torch.full((1,), math.nan, dtype=torch.float64), history)
        if c.inputs in BLIND:  # that a source has delivered is no content: its gain can still be learned from the clocks or the settings
            evidence = dataclasses.replace(evidence, there=self.arrived(batch))
        seen = None
        if self.graph is not None:
            seen = see(batch, c.latest)
            m = context.local.mask.to(h0.dtype)
            seen.content, seen.quality = (context.local.tokens * m[..., None]).sum(1) / m.sum(1).clamp(min=1)[:, None], batch.ev_quality.to(h0.dtype)
        return State(batch, context, history, evidence, seen)

    def represent(self, state):
        """[Q, d]: mean legal representation of a query, for the support of a domain"""
        batch = state.batch
        present = self.present(batch)
        return state.history.gather(1, present[:, None, None].expand(-1, 1, state.history.shape[-1]))[:, 0]

    @staticmethod
    def present(batch):
        """Mask of what arrived: the view that holds everything"""
        return (Model.arrived(batch) * 2 ** torch.arange(SOURCES, device=batch.device)).sum(-1)

    @staticmethod
    def arrived(batch):
        """[Q, 3]: which sources have delivered"""
        return (batch.f_source[..., None] == torch.arange(SOURCES, device=batch.device)).any(1)

    # one draw of the latent variables

    def _times(self, state, seconds):
        """[Q, G, 3, 40]: age of the acquisition, age of the release, exposure since the last recording before the reveal, horizon"""
        b, x = state.batch, state.evidence
        q, g = seconds.shape
        ages, there = torch.expm1(x.offsets.double()), x.there & b.q_known[:, :1]
        since, known = b.q_time[:, 2], b.q_known[:, 2]
        value = torch.stack([ages[:, None, :, 1].expand(-1, g, -1), ages[:, None, :, 0].expand(-1, g, -1), since[:, None, None].expand(-1, g, 3),
                             torch.nan_to_num(seconds)[..., None].expand(-1, -1, 3)], -1)
        on = torch.stack([there[:, None].expand(-1, g, -1), there[:, None].expand(-1, g, -1), known[:, None, None].expand(-1, g, 3), torch.isfinite(seconds)[..., None].expand(-1, -1, 3)], -1)
        return clock_features(value, on).flatten(-2)

    def draw(self, state, p, q, asked, code, count, noise, masks, decode=True, beta=None, generator=None, fill=None):
        """Everything after the queries, for one domain code [32] (or None) and one draw of the evidence. fill(state, view) -> (tokens [Q, S, 3, d], which of them
        [Q, S, 3]): one draw of what a missing source might have said. Only the experts read it; for the utility, the graph and the router the source is missing."""
        c, batch, x = self.config, state.batch, state.evidence
        asks, seconds, of, use = asked
        out, n, g = Draw(), len(batch), q.shape[1]
        tq = q[:, :p.count]
        film = None if code is None or not c.graph else [self.domain.film(code)] * c.graph
        memory = None if self.graph is None else self.graph(state.seen, tq, batch.f_member, film)
        features = drawn_ = None
        if beta == 0 and decode:
            pass  # nothing is said about any source, so nothing has to be known
        elif c.signal == "gain":
            detach = (lambda v: v) if c.inputs_grad else (lambda v: v.detach())
            before, source = _BEFORE.to(q.device), _SOURCE.to(q.device)
            h = detach(state.history)[:, None].expand(-1, g, -1, -1)
            if memory is not None:
                with torch.autocast(q.device.type, enabled=False):
                    h = full(h) + self.lift(full(memory.summary))[:, of]
            uq, e = detach(q), detach(x.e)
            wide = lambda v: v[:, None].expand(-1, g, *v.shape[1:])
            es = wide(e[:, source])
            if self.evidence is not None:
                es, out.evidence_kl, out.latent = self.evidence(es, h[:, :, before], uq[:, :, None].expand(-1, -1, 12, -1), wide(x.there[:, source]), noise)
                drawn_ = out.latent.pop("change")  # [Q, G, 12, d] what the draw adds to a source, for every edge
            z = self.utility.features(uq[:, :, None].expand(-1, -1, 12, -1), es, h[:, :, before], wide(x.quality[:, source]), self._times(state, seconds)[:, :, source].to(q.dtype), wide(x.settings[:, None].expand(-1, 12, -1)))
            shift = None if self.local is None or code is None else self.local(z, code, count)
            out.law, out.moments = self.utility.law(z, shift), self.utility.moments(z)
            out.stats = utility.describe(out.law)
            if self.effects is not None:
                nodes = memory.source[:, of] if memory is not None else e[:, None, None].expand(-1, g, MASKS, -1, -1) * _IN.to(q.device)[None, None, :, :, None]
                out.effects, out.effects_logvar = self.effects(nodes, uq, detach(state.history)[:, 0])
            features = self.features(out, x.there)
            features = features.detach() if c.faithful else features
        elif c.signal == "quality":
            with torch.autocast(q.device.type, enabled=False):
                y = self.quality(torch.cat([full(q)[:, :, None].expand(-1, -1, 3, -1), x.quality[:, None].expand(-1, g, -1, -1), x.offsets[:, None].expand(-1, g, -1, -1)], -1))[..., 0]
            features = self._single(y, x.there)
        elif c.signal == "reliability":
            with torch.autocast(q.device.type, enabled=False):
                y = self.quality.net(torch.cat([x.quality, x.offsets], -1))[..., 0]
            features = self._single(y[:, None].expand(-1, g, -1), x.there)
        if not decode:
            return out, None, None, None
        view = torch.where(masks == FULL, self.present(batch)[:, None], masks)  # [Q, S]
        s = view.shape[1]
        take = lambda v: v.gather(1, view.reshape(n, s, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:]))
        member = take(batch.f_member)
        at, there = batch.f_event.clamp(min=0), batch.f_event >= 0
        tokens, ok = state.context.local.tokens[at], state.context.local.mask[at] & there[..., None]
        features = None if features is None else take(features.transpose(1, 2))  # [Q, S, G, 3, 14]
        dq = tq[:, None].expand(-1, s, -1, -1)
        summary = None if memory is None else take(memory.summary.transpose(1, 2))  # [Q, S, T, d]
        for block in self.memory:
            fresh = take(memory.new.transpose(1, 2))  # [Q, S, T, F, d]
            old = memory.old[:, None].expand(-1, s, -1, -1, -1)
            bank = torch.cat([dq[:, :, :, None], old, fresh], 3)  # the query itself is always there, so no row is empty
            see_ = torch.cat([torch.ones_like(view)[..., None].bool(), memory.old_there[:, None].expand(-1, s, -1), member], -1)
            t = dq.shape[2]
            dq = block(dq.flatten(0, 2)[:, None], bank.flatten(0, 2), see_[:, :, None].expand(-1, -1, t, -1).flatten(0, 2)[:, None]).reshape(n, s, t, -1)
        if c.routing != "experts":
            worth = None
            if c.routing == "attention" and features is not None:
                u = self._modifier(out, x.there)  # [Q, G, 8, 3]
                worth = take((u.detach() if c.faithful else u).transpose(1, 2))[:, :, :p.count].to(q.dtype)
            y, mass = self.attention(tq, tokens, ok, batch.f_source, member, worth, c.beta if beta is None else beta, c.tau)
            out.log_weight = torch.zeros(*y.shape[:3], 1, dtype=torch.float64, device=y.device)
            return out, [y], mass, view
        flat, visible = tokens.flatten(1, 2), _IN.to(q.device)[view] & x.there[:, None]
        seen = (member[..., None] & ok[:, None]).flatten(-2)
        group = torch.where(batch.f_source < 0, SOURCES, batch.f_source)[..., None].expand(-1, -1, tokens.shape[-2]).flatten(1)
        mixed = None if features is None else torch.einsum("tg,qsgmf->qstmf", use.to(features.dtype), features).to(q.dtype)
        nothing = ~seen.any(-1)
        if fill is not None:
            drawn, which = fill(state, view)
            flat = torch.cat([flat, drawn.flatten(1, 2).to(flat.dtype)], 1)  # one place per view and source, open to its own view only
            own = torch.eye(s, dtype=torch.bool, device=q.device)[None, :, :, None] & which[:, None]
            seen = torch.cat([seen, own.flatten(2)], -1)
            group = torch.cat([group, torch.arange(SOURCES, device=q.device).repeat(s).expand(n, -1)], 1)
        got = [e(dq, flat, seen, group, mixed, summary) for e in self.experts]
        drop = experts.dropped((n, s, p.count, c.experts), c.expert_dropout, generator, q.device) if self.training and c.expert_dropout and c.experts > 1 else None
        if self.router.mode == "equal" or beta == 0:
            logits = torch.zeros(n, s, p.count, c.experts, dtype=torch.float64, device=q.device)
            out.log_weight = torch.log_softmax(logits if drop is None else logits.masked_fill(drop, float("-inf")), -1)
        else:
            zero = q.new_zeros(n, s, g, SOURCES, experts.FEATURES) if features is None else features.to(q.dtype)
            own = x.e  # the source as the utility read it: with its draw, given the other members of the view
            if drawn_ is not None:
                own = own[:, None, None] + take((drawn_.detach() if c.faithful else drawn_)[:, :, EDGE_OF.to(q.device)].transpose(1, 2))
            pooled = self.router.inputs(own, zero, visible, clock_features(torch.nan_to_num(seconds), torch.isfinite(seconds)).to(q.dtype) * torch.isfinite(seconds)[..., None])
            pooled = torch.einsum("tg,qsgf->qstf", use.to(q.dtype), pooled)
            code_ = q.new_zeros(domains.SIZE) if code is None else code * self.domain.enter
            out.log_weight = self.router(pooled, dq, torch.zeros_like(dq) if summary is None else summary, code_, nothing, drop)
        out.residuals = torch.stack([y - dq for y, _ in got], 3)
        out.vectors = torch.einsum("qstk,qstkd->qstd", torch.exp(out.log_weight).to(q.dtype), out.residuals) + dq
        mass = torch.einsum("qstk,kqstm->qstm", torch.exp(out.log_weight.detach()).to(q.dtype), torch.stack([m for _, m in got]))
        return out, [y for y, _ in got], mass, view

    def features(self, d, there):
        """[Q, G, 8, 3, 14]: what the law of the gain says about every member of every view, given the other members"""
        at = EDGE_OF.to(there.device)  # [8, 3]
        s, m = d.stats[:, :, at], d.moments[:, :, at]
        inside = (_IN.to(there.device)[None] & there[:, None])[:, None]  # [Q, 1, 8, 3]
        zero = s.new_zeros(*s.shape[:4])
        pairs, triple, two, three = zero, zero, zero, zero
        if d.effects is not None:
            all_ = there.all(-1)
            rows = []
            for v in range(MASKS):
                members = [k for k in range(SOURCES) if v >> k & 1]
                rows.append(torch.stack([sum((d.effects[..., 1 << k | 1 << o] * there[:, None, o] for o in members if o != k), torch.zeros_like(d.effects[..., 0])) if k in members else torch.zeros_like(d.effects[..., 0])
                                         for k in range(SOURCES)], -1))
            pairs = torch.stack(rows, 2)
            triple = torch.zeros_like(pairs)
            triple[:, :, 7] = (d.effects[..., 7] * all_[:, None])[..., None]
            count = inside.sum(-1, keepdim=True)
            two, three = ((count >= n).expand_as(inside).expand(-1, s.shape[1], -1, -1).to(s) * (self.config.highest >= n) for n in (2, 3))  # an effect that is not learned is not supported
        support = inside.expand(-1, s.shape[1], -1, -1).to(s)
        x = torch.cat([s, m.flip(-1), torch.stack([pairs, triple, support, two, three], -1)], -1).clamp(-10, 10)
        return x * inside[..., None]

    def _single(self, y, there):
        """[Q, G, 8, 3, 14] of a control that gives one number per source"""
        x = y.new_zeros(*y.shape[:2], MASKS, SOURCES, experts.FEATURES)
        inside = (_IN.to(there.device)[None] & there[:, None])[:, None].to(y)
        x[..., 0], x[..., 11] = y[:, :, None] * inside, inside
        return x

    def _modifier(self, d, there):
        """V4: U - lambda sqrt(V) per view and source [Q, G, 8, 3], from the mean of the law and the predicted disagreement of the teachers"""
        at, c = EDGE_OF.to(there.device), self.config
        u = d.stats[..., 0] - c.lam * torch.sqrt(torch.expm1(d.moments[..., 0]).clamp(min=1e-12))
        return (u + c.inform * d.moments[..., 1])[:, :, at]

    # forward

    def innovations(self, n, batch, generator, code=True):
        """Random numbers of n draws, so that paired views and repeated calls can share them"""
        q = 1 if self.evidence is None else len(batch)
        e = torch.randn(n, domains.SIZE, generator=generator) if self.domain is not None and code else None
        return e, None if self.evidence is None else torch.randn(n, q, 1, 12, latent.SIZE, generator=generator)

    def forward(self, batch, masks=None, context=None, override=None, beta=None, local=None, code=None, draws=None, noise=None, floating=None, decode=True, generator=None, state=None, fill=None, vectors=False, shown=None):
        """masks [Q, S] of views, default everything that arrived. code: domains.Code from the support assets, None: the prior. noise: `innovations` to replay.
        shown [Q]: column of the view whose expert weights are reported, default the first.
        beta 0 takes the utility out: equal weights and plain attention. override is not supported here: a V5 utility is a law, not a table."""
        if override is not None:
            raise ValueError("a V5 network is steered through its code, not through a table of gains")
        c, p = self.config, self.plan(batch.dataset)
        state = self.encode(batch, context, local) if state is None else state
        asked = self._asks(batch, p, floating, surface=decode and beta != 0)
        kinds = torch.tensor([registry.QUERY_TYPES.index(a.type) for a in asked[0]], device=batch.device)
        names = [t.name for t in registry.TASKS]
        q = self.ask(batch, state.context, kinds, torch.tensor([names.index(a.task) for a in asked[0]], device=batch.device), asked[1])
        masks = torch.full((len(batch), 1), FULL, device=batch.device) if masks is None else masks.to(batch.device)
        if (fill is not None or vectors) and c.routing != "experts":
            raise ValueError("draws of a missing source and vectors of the experts need experts")
        random = self.domain is not None or self.evidence is not None or fill is not None
        n = (c.draws[0] if self.training else c.draws[1]) if draws is None else draws
        n = n if random else 1
        latent_ = self.domain is not None or self.evidence is not None
        prior = None if self.domain is None else self.domain.prior() if code is None else code
        if latent_ and noise is None:
            generator = generator or (None if self.training else torch.Generator().manual_seed(common.manifests.stream_seed(0, what="draws of a forecast")))
            noise = self.innovations(n, batch, generator)
        codes = None if prior is None else prior.draws(n, noise=noise[0])
        found, laws, masses = [], {t: [] for t in (a.task for a in p.asks[:p.count])}, []
        for i in range(n):
            e = None if self.evidence is None else noise[1][i].to(q)
            d, xs, mass, view = self.draw(state, p, q, asked, None if codes is None else codes[i], 0 if prior is None else prior.count, e, masks, decode, beta, generator if self.training else None, fill)
            found.append(d)
            if decode:
                masses.append(mass)
                with torch.autocast(q.device.type, enabled=False):
                    x = torch.stack([full(v) for v in xs], 3)  # [Q, S, T, K, d]
                    for t, a in enumerate(p.asks[:p.count]):
                        own = [h[tasks.key(registry.task(a.task))] for h in self.heads]
                        laws[a.task].append(tasks.forecast(own, x[:, :, t], d.log_weight[:, :, t], c.decoder_life))
        forecasts = {k: tasks.join(v) for k, v in laws.items()} if decode else {}
        params = Lazy(forecasts)
        mass = torch.stack(masses).mean(0) if masses else None
        extra = {}
        if decode and not self.training and c.experts > 1:
            row, column = torch.arange(len(batch), device=q.device), torch.zeros(len(batch), dtype=torch.long, device=q.device) if shown is None else shown
            extra = {f"experts/{t}": torch.stack([torch.exp(d.log_weight[row, column, i]) for d in found]).mean(0).float() for i, t in enumerate(laws)}
        if decode and not self.training and self.evidence is not None:  # is the draw used at all, and how much does a forecast of the gain depend on it?
            gains, on = torch.stack([d.stats[:, :len(p.asks), :, 0] for d in found]), batch.edge_valid[:, None].expand(-1, len(p.asks), -1)
            extra |= {"latent/nats": torch.stack([d.latent["active"] for d in found]).mean(0).float(), "latent/spread": ((gains.std(0, correction=0) * on).sum((1, 2)) / on.sum((1, 2)).clamp(min=1))[:, None].float()}
        return Output(forecasts, params, masks, mass, state.context, found, None if self.training else self.predicted(found, p), prior, tuple(asked[0]),
                      {a.task: torch.stack([d.vectors[:, :, t] for d in found]).mean(0) for t, a in enumerate(p.asks[:p.count])} if vectors else None, extra)

    @staticmethod
    def predicted(found, p):
        """The law of the gain over all draws, read at the reported asks. The draws form one law; its quantiles are not averages of quantiles."""
        if found[0].law is None:
            return None
        g = len(p.asks)
        with torch.no_grad():
            law = utility.join([utility.some(d.law, slice(0, g)) for d in found])
            stats = utility.describe(law)
            above = torch.stack([law.above(c) for c in GAIN_CELLS], -1)
        mean, var = stats[..., 0], (stats[..., 1] ** 2).clamp(min=1e-12)
        moments = torch.expm1(torch.stack([d.moments[:, :g] for d in found]).mean(0))
        pair = None if found[0].effects is None else graphs.faces_of(torch.stack([d.effects[:, :g] for d in found]).mean(0))
        return Predicted(mean, torch.log(var), pair, moments[..., 1], torch.log(moments[..., 0].clamp(min=1e-12)), stats[..., 2], stats[..., 3], *(stats[..., i] for i in (4, 5, 6)),
                         above[..., GAIN_CELLS.index(0.1)], above[..., GAIN_CELLS.index(0.25)], (1 - above).float())

    # parts that are trained in different stages

    def groups(self):
        """{name: modules} of the network, every trainable tensor in exactly one of them"""
        some = lambda *m: [v for v in m if v is not None]
        out = dict(backbone=[self.backbone], queries=[self.ask], graph=some(self.graph), utility=some(self.utility, self.lift, self.quality), effects=some(self.effects),
                   domain=some(self.domain, self.local), latent=some(self.evidence), memory=[self.memory] if len(self.memory) else [],
                   experts=[self.experts] if self.config.routing == "experts" else [self.attention], router=[self.router] if self.config.routing == "experts" and self.router.mode != "equal" else [],
                   heads=[self.heads])
        return {k: v for k, v in out.items() if v}


def sparing(net, batch, masks, **more):
    """The forecasts of many views, each different view computed once. A view that contains a source which never arrived is the view without it, and the view of
    everything is one of the others, so a data set with one source has two views and not nine."""
    present = net.present(batch)[:, None]
    view = torch.where(masks.to(present.device) == FULL, present, masks.to(present.device)) & present  # [Q, S]
    used, at = torch.unique(view, return_inverse=True)
    y = net(batch, used.expand(len(batch), -1), shown=at[:, 0], **more)
    pick = lambda v: v.gather(1, at.reshape(*at.shape, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:]))
    y.params = {k: pick(v) for k, v in y.params.items()}
    y.vectors = None if y.vectors is None else {k: pick(v) for k, v in y.vectors.items()}
    y.mass, y.masks, y.forecasts = pick(y.mass), masks, {}
    return y


class Lazy(dict):
    """{task: parameters for the common scorers}, computed when somebody asks: training never does"""

    def __init__(self, forecasts):
        super().__init__({k: None for k in forecasts})
        self._of, self._grad = forecasts, torch.is_grad_enabled()  # later is not another mode: a forecast without gradients stays one

    def __getitem__(self, k):
        v = super().__getitem__(k)
        if v is None:
            with torch.set_grad_enabled(self._grad):
                v = self._of[k].params()
            super().__setitem__(k, v)
        return v

    def items(self):
        return [(k, self[k]) for k in self]

    def values(self):
        return [self[k] for k in self]


@dataclass(frozen=True)
class Asked(Plan):
    count: int = 0  # the first asks, one per task, are decoded

    @property
    def gain(self):
        return tuple(range(len(self.asks)))


def count(model):
    """Parameters per part, trainable or not, for the log of an arm"""
    n = {k: sum(p.numel() for m in v for p in m.parameters()) for k, v in model.groups().items()}
    n["blocks"] = sum(p.numel() for p in model.backbone.blocks.parameters())
    return dict(n, total=sum(p.numel() for p in model.parameters()))


def build_model(config, facts, arms=None, encoders=None, seed=None):
    """config: Config or a dict of its fields. arms: names that may be built, by default the registered ones (`wp13_evidence.v5.design`).
    encoders {kind: digest} of the readers that will feed the network; they must be named whenever the scope was fitted with native features."""
    if arms is None:
        from .design import NAMES as arms
    raw = config.record() if isinstance(config, Config) else dict(config)
    unknown = sorted(set(raw) - {f.name for f in dataclasses.fields(Config)})
    if unknown:
        raise Refused(f"unknown settings {unknown}")
    if not raw.get("arm") or raw["arm"] not in arms:
        raise Refused(f"the arm {raw.get('arm')!r} is not registered")
    if not facts.fits:
        raise Refused("no task was fitted on this scope")
    broken = [n for n, f in facts.fits.items() if not f.reference > 0 or registry.task(n).head == "survival" and not f.bins or registry.task(n).head == "student" and not f.sd > 0]
    if broken:
        raise Refused(f"incomplete fits of {broken}")
    strange = [u for u in facts.units if u not in registry.UNITS]
    if strange:
        raise Refused(f"unknown clocks {strange}")
    if encoders is None and facts.features:
        raise Refused("nobody said which encoders made the native features")
    if dict(encoders or {}) != dict(facts.features):
        raise Refused(f"the native features come from other encoders: {dict(encoders)} instead of {dict(facts.features)}")
    if set(raw["dims"]) != set(registry.KINDS):
        raise Refused("the widths of the native tokens are missing")
    if seed is not None:
        torch.manual_seed(common.manifests.stream_seed(seed, stage="v5", what="initial weights", arm=raw["arm"]))
    net = Model(Config(**dict(raw, draws=tuple(raw["draws"])) if "draws" in raw else raw), facts)
    return net if net.config.native == "frozen" else native.attach(net, net.config.native)


def start_from(model, state, allowed, scope, expected_scope):
    """Initialize encoder tensors from an older checkpoint. allowed: names that may be copied; each must exist in both with the same shape. Returns the report.

    This is a transfer, not a resume: the optimizer starts anew, and every tensor that is not on the list keeps its fresh weights and is named.
    """
    if scope != expected_scope:
        raise Refused("the older checkpoint was fitted on other assets")
    own, report = model.state_dict(), dict(copied=[], fresh=[], refused=[])
    for name in allowed:
        if name not in state or name not in own or state[name].shape != own[name].shape:
            report["refused"].append(dict(name=name, old=list(state[name].shape) if name in state else None, new=list(own[name].shape) if name in own else None))
    if report["refused"]:
        raise Refused(f"these tensors do not fit: {report['refused'][:3]}")
    with torch.no_grad():
        for name in allowed:
            own[name].copy_(state[name])
    report["copied"], report["fresh"] = sorted(allowed), sorted(set(own) - set(allowed))
    return report
