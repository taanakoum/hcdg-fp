"""The composite objective of V5 and its parts. Each part is a function of its own, so the gradient audit can ask every one of them alone.

    L = L_tasks + 0.5 L_g + 0.125 L_interaction + 0.1 L_reconstruction + 0.1 L_info + 0.1 L_variance + 0.2 L_SSL + 0.2 L_episode + 0.001 L_latent
        + 0.01 L_balance + 0.001 L_diversity

L_tasks is the likelihood of the labels, charged once. Everything else is an auxiliary score. Labels of gains are constants made by frozen teachers.
"""

import math

import torch
import torch.nn.functional as F

from ..study import view_valid
from . import evidence_graph as graphs
from . import latent, utility

WEIGHTS = dict(tasks=1.0, gain=0.5, interaction=0.125, reconstruction=0.1, info=0.1, variance=0.1, ssl=0.2, episode=0.2, latent=0.001, balance=0.01, diversity=0.001)
UTILITY = ("gain", "interaction", "reconstruction", "info", "variance")
SQUARE = 0.1  # share of the squared error beside the likelihood of an effect


# labels of the tasks

def task_loss(model, output, batch, supervision, weights, tally=None, cell=False, reduce=True):
    """Proper loss of every supported task, averaged over the views of a query and weighted by the ledger. cell: lifetimes by the chance of their 60 s bin, the
    score that all decoders share (validation, comparison); otherwise by their density. reduce False: {task: (loss per query, weight)}."""
    total, parts = None, {}
    tasks = [t for t in supervision.tasks if t.name in output.forecasts]
    found, valid = supervision.batch(batch.query_ids, tasks), view_valid(batch, output.masks)
    for t in tasks:
        y = found[t.name].to(batch.device)
        if not bool(y.known.any()):
            continue
        l = output.forecasts[t.name].loss(y, **(dict(cell=t.width) if cell and t.head == "survival" else {}))
        l = torch.where(valid, l, torch.full_like(l, math.nan))
        if bool(torch.isinf(l).any()):
            raise FloatingPointError(f"{t.name}: probability zero for something that happened")
        ok = torch.isfinite(l)
        per = torch.where(ok, l, torch.zeros_like(l)).sum(1) / ok.sum(1).clamp(min=1)
        w = torch.tensor([weights.get((t.name, a), 0.0) for a in batch.assets], dtype=torch.float64, device=batch.device) * ok.any(1)
        parts[t.name] = per, w
        part = (per * w).sum() / model.fits[t.name].reference
        total = part if total is None else total + part
        if tally is not None:
            n = int(ok.any(1).sum())
            tally.add(t.name, float(per.detach()[ok.any(1)].mean()) if n else 0.0, float(w.sum()), n)
    return total if reduce else parts


# labels of the gains

def _mean(x, ok, weight):
    """Mean over the last axis where ok, then the weighted sum over queries and asks [Q, G]"""
    per = torch.where(ok, x, torch.zeros_like(x)).sum(-1) / ok.sum(-1).clamp(min=1)
    return (per * weight * ok.any(-1)).sum()


def ask_weights(weights, batch, table, gain, censoring=None):
    """[Q, G]: the coefficient of a task and asset, shared by the asks of the task that have a gain for the query"""
    ok = torch.isfinite(gain).any(0).any(-1)  # [Q, G]
    out = torch.zeros_like(ok, dtype=torch.float64)
    for task in dict.fromkeys(a.task for a in table.reported[batch.dataset]):
        at = table.asks(batch.dataset, task)
        n = ok[:, at].sum(1, keepdim=True).clamp(min=1)
        w = torch.tensor([weights.get((task, a), 0.0) for a in batch.assets], dtype=torch.float64, device=gain.device)[:, None]
        out[:, at] = ok[:, at] * w / n
    return out if censoring is None else out * censoring


def places(output, table, dataset, count):
    """Positions of the labelled asks among all asks of the network: the reported ones in front, the drawn ones at the end"""
    first, total = len(table.reported[dataset]), len(output.asks)
    return torch.tensor([*range(first), *range(total - (count - first), total)])


def utility_losses(model, output, batch, table, replay, weights, tally=None, squared=None):
    """{part: loss} of the utility network against the labels of the frozen teachers. The teachers may have read a source that this network does not get; what it
    was worth to them is no label here."""
    gain, effect, inform, tie, censor = table.batch(batch.dataset, batch.query_ids, replay, batch.device)
    there = batch.edge_valid[:, None]
    gain, inform, tie = gain.masked_fill(~there, math.nan), inform.masked_fill(~there, math.nan), tie & there
    effect = effect.masked_fill(~torch.stack([batch.edge_valid[:, [k for k, (_, _, after) in enumerate(graphs.EDGES) if not after & ~t]].all(-1) for t in range(8)], -1)[:, None], math.nan)
    if not bool(torch.isfinite(gain).any()):
        return {}
    at = places(output, table, batch.dataset, gain.shape[2]).to(batch.device)
    w, kind, out = ask_weights(weights, batch, table, gain, censor), model.config.law, {}
    # every teacher is one observation of a query, with the same weight; the draws of the latent variables form one mixture
    scores = []
    for d in output.draws:
        law = utility.some(d.law, at)
        scores.append(utility.nll(law, kind, gain, tie if kind == "hurdle" else None))  # [J, Q, G, 12]
    s = scores[0] if len(scores) == 1 or kind == "mse" else -(torch.logsumexp(-torch.stack(scores), 0) - math.log(len(scores)))
    if kind == "mse" and len(scores) > 1:
        s = torch.stack(scores).mean(0)
    ok = torch.isfinite(s)
    per_teacher = torch.where(ok, s, torch.zeros_like(s)).sum(0) / ok.sum(0).clamp(min=1)
    out["gain"] = _mean(per_teacher, ok.any(0), w)
    n = torch.isfinite(gain).sum(0)  # teachers behind an edge
    mean = lambda x: torch.nan_to_num(x).sum(0) / torch.isfinite(x).sum(0).clamp(min=1)
    moments = torch.stack([d.moments[:, at] for d in output.draws]).mean(0)
    out["info"] = _mean((moments[..., 1] - torch.log1p(mean(inform).clamp(min=0))) ** 2, torch.isfinite(inform).any(0), w)
    if bool((n > 1).any()):  # one teacher says nothing about disagreement
        v = (torch.nan_to_num(gain - mean(gain)) ** 2).sum(0) / (n - 1).clamp(min=1)
        out["variance"] = _mean((moments[..., 0] - torch.log1p(v)) ** 2, n > 1, w)
    if output.draws[0].effects is not None:
        c, spread = (torch.stack([getattr(d, k)[:, at] for d in output.draws]).mean(0) for k in ("effects", "effects_logvar"))
        limit = torch.tensor([bin(t).count("1") <= model.config.highest for t in range(8)], device=c.device)
        have = torch.isfinite(effect) & limit
        z = torch.nan_to_num(effect) - c
        l = 0.5 * (torch.exp(-spread) * z ** 2 + spread) + SQUARE * z ** 2
        per = torch.where(have, l, torch.zeros_like(l)).sum(0) / have.sum(0).clamp(min=1)
        faces = graphs.faces_of(torch.nan_to_num(effect))  # needs c of the pair, and of the triple where the third source is there
        full = torch.stack([torch.isfinite(effect[..., p]) & (torch.isfinite(effect[..., 7]) | (s == 0)) for p, s in _FACES], -1)
        f = (faces - graphs.faces_of(c)) ** 2
        face = torch.where(full, f, torch.zeros_like(f)).sum(0) / full.sum(0).clamp(min=1)
        out["interaction"] = _mean(per, have.any(0), w) + SQUARE * _mean(face, full.any(0), w)
        views = batch.mask_valid[:, None].expand(-1, len(at), -1)
        expected = torch.stack([d.stats[:, at, :, 0] for d in output.draws]).mean(0)
        out["reconstruction"] = _mean((graphs.rebuild(c) - graphs.benefits_of_gains(expected)) ** 2, views, w)
    if tally is not None:
        for k, v in out.items():
            tally.add(k, float(v.detach()), float(w.sum()), int(torch.isfinite(gain).sum()))
    return out


_FACES = [((1 << m | 1 << n), s) for m, n, s, *_ in graphs.FACES]


# regularization

class Balance:
    """K times the squared distance between the mean weights of a whole update and equal shares. Zero for one expert.

    The mean goes over all queries of the update, so an expert may serve one data set alone; only one that is hardly ever used costs something. The assets are
    differentiated one after the other, and the square holds products of two assets. The later one of a pair carries the gradient of both, twice as large. The assets
    come in random order (`mixed_up`), so the expected gradient is that of the square, and the values add up to it exactly.
    """

    def __init__(self, queries):
        self.queries, self.past = queries, 0.0

    def __call__(self, output):
        p = torch.cat([torch.exp(d.log_weight).flatten(0, -2) for d in output.draws]).mean(0)
        own = output.draws[0].log_weight.shape[0] / self.queries * (p - 1 / len(p))
        value = len(p) * (own ** 2 + 2 * self.past * (2 * own - own.detach())).sum()
        self.past = self.past + own.detach()
        return value


def mixed_up(draws, rng):
    """The assets of an update in random order"""
    return [draws[int(i)] for i in rng.permutation(len(draws))]


def diversity(output):
    """Mean squared cosine between the residuals of two different experts: they need not disagree, but should not all do the same thing"""
    total, k = 0.0, output.draws[0].log_weight.shape[-1]
    if k < 2:
        return torch.zeros((), dtype=torch.float64)
    for d in output.draws:
        z = F.normalize(d.residuals.double(), dim=-1, eps=1e-6)
        c = torch.einsum("...kd,...ld->...kl", z, z) ** 2
        total = total + (c.sum((-1, -2)) - c.diagonal(dim1=-2, dim2=-1).sum(-1)).mean() / (k * (k - 1))
    return total / len(output.draws)


def latent_loss(output, evidence=True):
    """Divergence of the domain code and, if there is one, of the stochastic evidence, in nats. The ramp is applied once, by `total`. evidence False: the code alone,
    for an episode beside assets that have paid for the evidence already."""
    out = output.code.kl() if output.code is not None and output.code.count else torch.zeros((), dtype=torch.float64)
    found = [d.evidence_kl for d in output.draws if evidence and d.evidence_kl is not None]
    if found:
        x = torch.stack(found)
        out = out + x.sum() / (x != 0).sum().clamp(min=1)
    return out


def total(parts, weights, epoch=10 ** 6):
    """Weighted sum of the parts that exist. The divergence has its own ramp: 0 to its weight over ten epochs"""
    out = None
    for k, v in parts.items():
        if v is None or not weights[k]:
            continue
        w = latent.ramp(epoch, weights[k]) if k == "latent" else weights[k]
        out = w * v if out is None else out + w * v
    return out
