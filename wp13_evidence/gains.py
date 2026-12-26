"""What a source is worth for a task: labels from frozen teachers, and the networks that predict them.

V3 (control): `GainNet` predicts one signed gain and its variance for one source given the others; `PairNet` a rank-16 interaction.
Evidence field (candidate): `EvidenceField` predicts the seven dividends of the reveal. The value of any subset is the sum of the dividends inside it,

    F(S) = sum of d(T) over nonempty T within S,      gain of m given S = F(S + m) - F(S),

so all twelve gains and six interactions come from one function and cannot contradict each other. Beside the gain it predicts its spread, the
informativeness I (how far the forecast will move) and the transfer variance V (how much the gain depends on who was trained on what).

Sizes: Q queries, G asked tasks and horizons, three sources, eight views, twelve edges, six faces.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import CLOCK, clock_features
from .encoders import full
from .registry import CONTEXT
from .scores import normal_quasi_nll
from .views import EDGES, FACES, MASKS, SOURCES, SUBSETS

LOW, HIGH = -6.0, 4.0  # bounds of a predicted log variance

E_SOURCE, E_BEFORE, E_AFTER = (torch.tensor(v) for v in zip(*EDGES))
F_BOTH = torch.tensor([[s, sm, sn, smn] for _, _, s, sm, sn, smn in FACES])
INSIDE = torch.tensor([[float(t & s == t) for t in SUBSETS] for s in range(MASKS)])  # [8, 7]: which dividends make up a view
EDGE_OF = torch.tensor([[EDGES.index((m, s & ~(1 << m), s | 1 << m)) for m in range(SOURCES)] for s in range(MASKS)])  # [8, 3]: edge that adds m last


# labels

def contrasts(losses, reference, valid_edges, valid_faces):
    """losses [Q, ..., 8] of a frozen forecaster -> gains [Q, ..., 12] and interactions [Q, ..., 6], NaN where a contrast cannot be formed.

    Both arms are divided by the one positive reference loss of the task. An interaction is positive if a source gains more once the other is there.
    """
    extra = losses.dim() - 2
    shape = lambda v: v.reshape(len(v), *[1] * extra, -1)
    l = losses / reference
    g = l[..., E_BEFORE] - l[..., E_AFTER]
    i = l[..., F_BOTH[:, 1]] + l[..., F_BOTH[:, 2]] - l[..., F_BOTH[:, 3]] - l[..., F_BOTH[:, 0]]
    nan = float("nan")
    return torch.where(shape(valid_edges), g, nan), torch.where(shape(valid_faces), i, nan)


def dividends(values):
    """d(T) from the value of every view [..., 8]: inclusion and exclusion. The inverse of `INSIDE`."""
    v = values - values[..., :1]
    out = []
    for t in SUBSETS:
        inside = [s for s in range(MASKS) if s & ~t == 0]
        out.append(sum((-1) ** (bin(t).count("1") - bin(s).count("1")) * v[..., s] for s in inside))
    return torch.stack(out, -1)


def third_order(interactions):
    """I_12(given 3) - I_12(alone) [...]: what no pair model can express"""
    alone, given = (next(i for i, (m, n, s, *_) in enumerate(FACES) if (m, n, s) == (0, 1, k)) for k in (0, 4))
    return interactions[..., given] - interactions[..., alone]


# inputs

@dataclass
class Evidence:
    """Everything a utility network may look at. No teacher output, label or identity is among it."""
    q: torch.Tensor  # [Q, G, d] queries that have read the common prefix
    horizon: torch.Tensor  # [G] seconds, NaN where the task has none
    e: torch.Tensor  # [Q, 3, d] mean source-local token of every source
    there: torch.Tensor  # [Q, 3]
    h: torch.Tensor  # [Q, 8, d] summary of the history under every view
    quality: torch.Tensor  # [Q, 3, 16]
    offsets: torch.Tensor  # [Q, 3, 2]
    recent: torch.Tensor  # [Q, R, d] mean local token of the latest older recordings
    recent_there: torch.Tensor  # [Q, R]
    recent_offsets: torch.Tensor  # [Q, R, 2]
    kin: torch.Tensor  # [Q, 3, 3 + R] shares a recording with it
    settings: torch.Tensor  # [Q, C]
    edge_valid: torch.Tensor  # [Q, 12]
    face_valid: torch.Tensor

    def detach(self):
        return Evidence(**{k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in vars(self).items()})

    def full(self):
        return Evidence(**{k: full(v) if isinstance(v, torch.Tensor) else v for k, v in vars(self).items()})


def gather(batch, context, q, horizons, h):
    """Evidence of a batch. q [Q, G, d] after the first decoder layer; h [Q, 8, d]."""
    local, one = context.local, F.one_hot(torch.where(batch.f_source < 0, SOURCES, batch.f_source), SOURCES + 1)[..., :SOURCES].to(q.dtype)
    one = one * (batch.f_event >= 0)[..., None]  # [Q, F, 3]
    m = local.mask.to(q.dtype)
    total, count = (local.tokens * m[..., None]).sum(1), m.sum(1)  # per event
    at = batch.f_event.clamp(min=0)
    n = torch.einsum("qf,qfs->qs", count[at], one)
    e = torch.einsum("qfd,qfs->qsd", total[at], one) / n.clamp(min=1)[..., None]
    share = one / one.sum(1, keepdim=True).clamp(min=1)
    old = batch.r_event.clamp(min=0)
    has = (batch.r_event >= 0) & (count[old] > 0)
    r = total[old] / count[old].clamp(min=1)[..., None] * has[..., None]
    f = batch.f_event.shape[1]
    kin = torch.cat([torch.einsum("qfg,qfs,qgt->qst", batch.f_root[..., :f].to(q.dtype), one, one), torch.einsum("qfr,qfs->qsr", batch.f_root[..., f:].to(q.dtype), one)], -1) > 0
    return Evidence(q, horizons, e, n > 0, h, torch.einsum("qfd,qfs->qsd", batch.ev_quality[at], share), torch.einsum("qfd,qfs->qsd", batch.f_offset, share), r, has,
                    batch.r_offset, kin, batch.q_context, batch.edge_valid, batch.face_valid)


@dataclass
class Predicted:
    """Predictions for all twelve edges [Q, G, 12]. inform and transfer are None for V3."""
    gain: torch.Tensor
    logvar: torch.Tensor
    interaction: torch.Tensor | None = None  # [Q, G, 6]
    inform: torch.Tensor | None = None
    transfer: torch.Tensor | None = None  # log variance of the mean gain between teachers and domains
    features: torch.Tensor | None = None  # [Q, G, 7, K] of the dividends, for the local adapter

    def detach(self):
        return Predicted(**{k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in vars(self).items()})


# V3

class GainNet(nn.Module):
    """[q, e_m, h(S), quality, offsets] = 3 d + 18 numbers -> 256 -> 128 -> mean and log variance of the gain of m given S"""

    def __init__(self, dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(3 * dim + 18), nn.Linear(3 * dim + 18, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x):
        """All twelve conditional gains [Q, G, 12]"""
        g, s, b = x.q.shape[1], E_SOURCE.to(x.q.device), E_BEFORE.to(x.q.device)
        fixed = torch.cat([x.e[:, s], x.h[:, b], x.quality[:, s], x.offsets[:, s]], -1)  # [Q, 12, 2 d + 18]
        y = self.net(torch.cat([x.q[:, :, None].expand(-1, -1, 12, -1), fixed[:, None].expand(-1, g, -1, -1)], -1))
        return Predicted(y[..., 0], y[..., 1].clamp(LOW, HIGH))


class PairNet(nn.Module):
    """Rank-16 interaction: sum(P e_m * P e_n * D [q, h(S)]) / 4, without bias. `intercept` adds a constant feature (XOR control)."""

    def __init__(self, dim=256, rank=16, intercept=False):
        super().__init__()
        self.intercept = intercept
        self.p, self.d = nn.Linear(dim + intercept, rank, bias=False), nn.Linear(2 * dim, rank, bias=False)

    def forward(self, x):
        """All six interactions [Q, G, 6]"""
        e = torch.cat([x.e, torch.ones_like(x.e[..., :1])], -1) if self.intercept else x.e
        p = self.p(e)
        m, n, s = (torch.tensor(v, device=e.device) for v in zip(*[(m, n, s) for m, n, s, *_ in FACES]))
        d = self.d(torch.cat([x.q[:, :, None].expand(-1, -1, 6, -1), x.h[:, s][:, None].expand(-1, x.q.shape[1], -1, -1)], -1))
        return ((p[:, m] * p[:, n])[:, None] * d).sum(-1) / 4


# evidence field

class EvidenceField(nn.Module):
    """Dividends of a reveal from an evidence graph.

    Nodes are the three fresh sources and the latest older recordings. Older ones are always present in a fresh reveal; they reach a dividend as
    messages, weighed by time distance, shared recording and disagreement. The horizon enters as a number, so one function covers all of them.
    """

    def __init__(self, dim=256, width=128, features=64):
        super().__init__()
        self.width = width
        self.node = nn.Sequential(nn.LayerNorm(dim + 18), nn.Linear(dim + 18, width), nn.GELU(), nn.Linear(width, width))
        self.old = nn.Sequential(nn.LayerNorm(dim + 2), nn.Linear(dim + 2, width), nn.GELU(), nn.Linear(width, width))
        self.source = nn.Embedding(SOURCES, width)
        self.ask = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, width))
        self.horizon, self.settings = nn.Linear(CLOCK, width), nn.Linear(2 * len(CONTEXT), width)
        self.edge = nn.Linear(4, width)  # time distance, kinship, cosine, distance of two nodes
        self.attend = nn.Sequential(nn.GELU(), nn.Linear(width, 1))
        self.message = nn.Linear(width, width)
        self.one, self.two, self.three = (nn.Sequential(nn.LayerNorm(k * width), nn.Linear(k * width, width), nn.GELU(), nn.Linear(width, features)) for k in (2, 4, 3))
        self.dividend = nn.Linear(features, 1, bias=False)
        self.rest = nn.Sequential(nn.LayerNorm(3 * width), nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 3))

    @staticmethod
    def relation(a, b, dt, kin):
        """[..., 4]: signed time distance, kinship, cosine similarity and distance (disagreement) of two embedded observations"""
        return torch.stack([dt, kin.to(a.dtype), F.cosine_similarity(a, b, -1), ((a - b).pow(2).mean(-1) + 1e-8).sqrt()], -1)  # a slope also where both are absent

    def forward(self, x):
        g = x.q.shape[1]
        ids = torch.arange(SOURCES, device=x.q.device)
        nodes = self.node(torch.cat([x.e, x.quality, x.offsets], -1)) + self.source(ids)  # [Q, 3, w]
        known = torch.isfinite(x.horizon)
        h0 = x.h[:, :1].expand(-1, g, -1)
        t = self.ask(torch.cat([x.q, h0], -1)) + self.settings(x.settings)[:, None] + self.horizon(clock_features(torch.nan_to_num(x.horizon), known)) * known[:, None]  # [Q, G, w]
        # what the past says about each fresh source
        r = x.recent.shape[1]
        old = self.old(torch.cat([x.recent, x.recent_offsets], -1))
        pair = lambda v: v[:, :, None].expand(-1, -1, r, -1)
        rel = self.relation(pair(x.e), x.recent[:, None].expand(-1, SOURCES, -1, -1), x.recent_offsets[:, None, :, 1] - x.offsets[:, :, None, 1], x.kin[..., SOURCES:])
        score = self.attend(pair(nodes)[:, None] + old[:, None, None] + self.edge(rel)[:, None] + t[:, :, None, None])[..., 0]  # [Q, G, 3, R]
        score = torch.cat([score.masked_fill(~x.recent_there[:, None, None], float("-inf")), torch.zeros_like(score[..., :1])], -1)  # or nothing
        n = nodes[:, None] + torch.einsum("qgsr,qrw->qgsw", torch.softmax(score, -1)[..., :-1], self.message(old))  # [Q, G, 3, w]
        ts = t[:, :, None].expand(-1, -1, SOURCES, -1)
        psi = {1 << m: v for m, v in enumerate(self.one(torch.cat([n, ts], -1)).unbind(2))}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            rel = self.edge(self.relation(x.e[:, a], x.e[:, b], x.offsets[:, a, 1] - x.offsets[:, b, 1], x.kin[:, a, b]))[:, None].expand(-1, g, -1)
            both = torch.cat([n[:, :, a] + n[:, :, b], n[:, :, a] * n[:, :, b], (n[:, :, a] - n[:, :, b]).abs() + rel, t], -1)
            psi[1 << a | 1 << b] = self.two(both)
        psi[7] = self.three(torch.cat([n.sum(2), n.prod(2), t], -1))
        psi = torch.stack([psi[s] for s in SUBSETS], 2)  # [Q, G, 7, K]
        value = self.value(self.dividend(psi)[..., 0])
        e, b = E_SOURCE.to(x.q.device), E_BEFORE.to(x.q.device)
        have = torch.tensor([[float(s >> m & 1) for m in range(SOURCES)] for s in range(MASKS)], device=x.q.device, dtype=n.dtype)
        rest = self.rest(torch.cat([n[:, :, e], torch.einsum("em,qgmw->qgew", have[b], n), t[:, :, None].expand(-1, -1, 12, -1)], -1))
        return Predicted(self.gain(value), rest[..., 0].clamp(LOW, HIGH), self.pairs(value), F.softplus(rest[..., 1]), rest[..., 2].clamp(-12, HIGH), psi)

    @staticmethod
    def value(d):
        """F(S) for all views [..., 8] from dividends [..., 7]"""
        return d @ INSIDE.to(d).T

    @staticmethod
    def gain(value):
        return value[..., E_AFTER.to(value.device)] - value[..., E_BEFORE.to(value.device)]

    @staticmethod
    def pairs(value):
        f = F_BOTH.to(value.device)
        return value[..., f[:, 3]] + value[..., f[:, 0]] - value[..., f[:, 1]] - value[..., f[:, 2]]


# controls that see no paired supervision

class QualityGate(nn.Module):
    """One reliability per source for all tasks alike, from measured quality and age only. Trained by the task loss."""

    def __init__(self, dim=256):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(18), nn.Linear(18, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        u = self.net(torch.cat([x.quality, x.offsets], -1))[..., 0]  # [Q, 3]
        u = u[:, None, E_SOURCE.to(u.device)].expand(-1, x.q.shape[1], -1)
        return Predicted(u, torch.zeros_like(u))


# from predictions to the router

def modifier(kind, p, pair=None, lam=0.0, inform=0.0, scale=None):
    """Utility [Q, 8, G, 3] that every view gives to its sources, from predictions per edge.

    conditional: the gain of m given the other members of the view. expansion: gain alone + half the interactions with the others (never both).
    lam: weight of the transfer uncertainty; inform: weight of I (ablation).
    """
    u = p.gain
    if lam:
        u = u - lam * torch.exp(0.5 * p.transfer)
    if inform:
        u = u + inform * p.inform
    at = EDGE_OF.to(u.device)
    if kind == "conditional":
        return u[..., at].permute(0, 2, 1, 3)
    if kind != "expansion":
        raise ValueError(f"unknown modifier {kind!r}")
    alone = u[..., EDGE_OF[0].to(u.device)]  # [Q, G, 3]
    out = alone[:, None].expand(-1, MASKS, -1, -1).clone()
    for f, (m, n, s, *_) in enumerate(FACES):
        if s == 0:
            for view in range(MASKS):
                if view >> m & 1 and view >> n & 1:
                    out[:, view, :, m] = out[:, view, :, m] + 0.5 * pair[..., f]
                    out[:, view, :, n] = out[:, view, :, n] + 0.5 * pair[..., f]
    return out


# losses

def _reduce(loss, ok, weight):
    """Mean over valid edges within a query and task, then the weighted sum over queries [Q, G]"""
    per = torch.where(ok, loss, torch.zeros_like(loss)).sum(-1) / ok.sum(-1).clamp(min=1)
    return (per * weight * ok.any(-1)).sum()


def utility_loss(p, gain, pair, inform=None, spread=None, weight=None, squared=False, pair_weight=0.25, gain_weight=1.0):
    """L_gain + 0.25 L_pair, and for the evidence field the auxiliary terms of I and V.

    gain [Q, G, 12], pair [Q, G, 6]: labels, NaN where invalid. inform [Q, G, 12]: KL of the teacher in the unit of the gain. spread: (variance
    [Q, G, 12], degrees of freedom) of the gain between teachers. weight [Q, G]: coefficients of the hierarchical mean, default: equal.
    squared: control without a predicted variance. Returns (loss or None if no gain is valid, parts).
    """
    ok = torch.isfinite(gain)
    if not bool(ok.any()):
        return None, {}
    if weight is None:
        weight = ok.any(-1).double() / ok.any(-1).sum()
    label = lambda v: torch.where(torch.isfinite(v), v, torch.zeros_like(v)).double()
    g, u = label(gain), p.gain.double()
    parts = dict(gain=_reduce((g - u) ** 2 if squared else normal_quasi_nll(g, u, p.logvar.double()), ok, weight))
    total = gain_weight * parts["gain"]
    if p.interaction is not None and pair is not None:
        parts["pair"] = _reduce((label(pair) - p.interaction.double()) ** 2, torch.isfinite(pair), weight)
        total = total + pair_weight * parts["pair"]
    if p.inform is not None and inform is not None:
        parts["inform"] = _reduce((torch.log1p(label(inform)) - torch.log1p(p.inform.double())) ** 2, torch.isfinite(inform), weight)
        total = total + 0.25 * gain_weight * parts["inform"]
    if p.transfer is not None and spread is not None and spread[1] > 0:
        v = p.transfer.double()  # the sample variance of df + 1 teachers is a scaled chi-square around exp(v)
        parts["transfer"] = _reduce(0.5 * spread[1] * (v + label(spread[0]) * torch.exp(-v)), torch.isfinite(spread[0]), weight)
        total = total + 0.1 * gain_weight * parts["transfer"]
    return total, {k: float(v.detach()) for k, v in parts.items()}


# transfer: shared utility plus what the support assets of a domain add

class LocalAdapter(nn.Module):
    """Ridge regression on the dividend features of the shared field: U = U_shared + U_local, U_local = 0 without support.

    It changes dividends, so gains stay consistent. `strength` is learned over episodes that hold out one domain at a time.
    """

    def __init__(self, tasks=64):
        super().__init__()
        self.log_strength = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def design(features):
        """Row of every edge [..., 12, K]: the features of the dividends that the edge adds"""
        w = INSIDE.to(features)
        return torch.einsum("et,...tk->...ek", w[E_AFTER.to(features.device)] - w[E_BEFORE.to(features.device)], features)

    def fit(self, features, residual, weight=None):
        """Coefficients [G, K] from support queries: features [Q, G, 7, K], residual gain [Q, G, 12] with NaN where invalid.

        weight [Q, G]: gives every support asset the same say. An empty support returns zeros.
        """
        k = features.shape[-1]
        if not len(features):
            return features.new_zeros(residual.shape[1], k)
        x = self.design(features).transpose(0, 1).flatten(1, 2).double()  # [G, 12 Q, K]
        y = residual.transpose(0, 1).flatten(1, 2).double()
        ok = torch.isfinite(y)
        w = ok.double() if weight is None else ok.double() * weight.double().T.repeat_interleave(residual.shape[2], 1)
        x, y = x * w[..., None].sqrt(), torch.nan_to_num(y) * w.sqrt()
        a = x.transpose(1, 2) @ x + torch.exp(self.log_strength.double()) * torch.eye(k, dtype=torch.float64, device=x.device)
        return torch.linalg.solve(a, (x.transpose(1, 2) @ y[..., None]))[..., 0].to(features.dtype)

    def apply(self, p, coefficients, share=1.0):
        """p with the local part added; share 0 borrows nothing from the shared field"""
        d = torch.einsum("qgtk,gk->qgt", p.features, coefficients)
        v = EvidenceField.value(d)
        return Predicted(share * p.gain + EvidenceField.gain(v), p.logvar, share * p.interaction + EvidenceField.pairs(v), p.inform, p.transfer, p.features)
