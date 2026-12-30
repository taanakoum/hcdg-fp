"""An adaptation of COVA-MTL, not a reproduction: decide which sources to read before any of them is encoded.

From what is cheap (quality numbers of a recording, how old it is, which sources arrived, operating conditions, the history so far) a small network predicts, for
every task and every subset, how much worse the forecast from this subset is than the forecast from everything. The smallest subset whose predicted loss stays
within a tolerance is used. Its labels are the losses of the teachers, which never knew the asset. The tolerance is the largest one that the validation assets
allow. The forecast then comes from an ordinary network that sees the chosen subset and nothing else, and it is compared with others under the same access: the
seal says which subset was chosen, and every seal holds the forecasts of all subsets.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import common, optim, registry
from ..model import FULL
from ..heads import losses
from ..study import replay_of
from ..views import EDGES, MASKS, SOURCES

TOLERANCES = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)  # of the reference loss of a task
ALLOWED = 0.01  # the mean validation loss may grow by this share of the reference loss
_SIZE = torch.tensor([bin(s).count("1") for s in range(MASKS)])
_EDGE = {(b, a): k for k, (_, b, a) in enumerate(EDGES)}


def preview(batch, evidence, history):
    """[Q, N]: nothing in here needs an encoder of the new recordings. history [Q, d] is the summary of everything before them."""
    there = evidence.there.to(history.dtype)
    return torch.cat([history, evidence.quality.flatten(1).to(history), evidence.offsets.flatten(1).to(history), there, batch.q_context.to(history)], -1)


def excess(gain, present):
    """Loss of every subset minus the loss of everything that arrived, in units of the reference. gain [..., Q, G, 12], present [Q] masks -> [..., Q, G, 8].
    Benefits add up along any order of the sources; a subset with a missing contrast on the way is NaN, and so is one with something that did not arrive."""
    out = torch.full((*gain.shape[:-1], MASKS), math.nan, dtype=gain.dtype, device=gain.device)
    for p in range(MASKS):
        q = (present == p).nonzero()[:, 0]
        for s in range(MASKS) if len(q) else ():
            if s & ~p:
                continue
            total, at = torch.zeros_like(gain[..., q, :, 0]), s
            for m in range(SOURCES):
                if p >> m & 1 and not s >> m & 1:
                    total = total + gain[..., q, :, _EDGE[at, at | 1 << m]]
                    at |= 1 << m
            out[..., q, :, s] = total
    return out


class SubsetLoss(nn.Module):
    """[preview, task] -> 256 -> 128 -> predicted excess loss of the eight subsets"""

    def __init__(self, width, names):
        super().__init__()
        self.names, self.options = tuple(names), dict(width=width, names=list(names))
        self.norm = nn.LayerNorm(width)
        self.task = nn.Embedding(len(names), 32)
        self.net = nn.Sequential(nn.Linear(width + 32, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, MASKS))
        self.register_buffer("tolerance", torch.zeros((), dtype=torch.float64))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, names):
        """[Q, T, 8]"""
        t = self.task(torch.tensor([self.names.index(n) for n in names], device=x.device))
        return self.net(torch.cat([self.norm(x)[:, None].expand(-1, len(t), -1), t[None].expand(len(x), -1, -1)], -1))


def choose(predicted, view, tolerance, valid=None):
    """[Q, S, T]: the smallest subset of what a view [Q, S] offers whose predicted loss is at most `tolerance` above that of the whole view; among equally small
    ones the best. The view itself always qualifies. predicted [Q, T, 8]; valid [Q, 8]: views that can occur."""
    masks = torch.arange(MASKS, device=view.device)
    inside = (masks & ~view[..., None]) == 0  # [Q, S, 8]
    if valid is not None:
        inside = inside & (valid[:, None] | (masks == view[..., None]))
    whole = predicted[:, None].expand(-1, view.shape[1], -1, -1).gather(-1, view[:, :, None, None].expand(-1, -1, predicted.shape[1], 1))
    over = predicted[:, None] - whole
    ok = inside[:, :, None] & ((over <= tolerance) | (masks == view[..., None])[:, :, None])
    rank = _SIZE.to(view.device).double() * 1e6 + over.double().clamp(-1e5, 1e5)
    return torch.where(ok, rank, torch.full_like(rank, math.inf)).argmin(-1)


def _state(net, batch):
    s = net.encode(batch)
    return s, preview(batch, s.evidence, s.history[:, 0]).float()


def fit_subset(net, study, table, schedule, seed, replays, folder=None, device="cpu", stop_after=None, size=256):
    names, rows = net.names, []
    net.eval()
    with torch.no_grad():  # the network is finished, so its previews are computed once
        for a in study.training:
            for r in replays:
                script = replay_of(study.cohorts[a.dataset], a, seed, r)
                reveals = study.reveals(a, None, script)
                for i in range(0, len(reveals), 16):
                    b = study.pack(reveals[i:i + 16]).to(device)
                    gain = table.batch(a.dataset, b.query_ids, r, device)[0]
                    s, x = _state(net, b)
                    p = net.plan(a.dataset)
                    g = gain[:, :, :p.count]
                    ok = torch.isfinite(g)
                    g = torch.where(ok.any(0), torch.where(ok, g, 0.0).sum(0) / ok.sum(0).clamp(min=1), math.nan)
                    y = excess(g, net.present(b))
                    for t, ask in enumerate(p.asks[:p.count]):
                        keep = torch.isfinite(y[:, t]).sum(-1) > 1  # the whole view alone says nothing
                        rows += [(names.index(ask.task), a.key, x[k], y[k, t].float()) for k in keep.nonzero()[:, 0].tolist()]
    if not rows:
        raise common.contracts.Unsupported("no_paired_gain", "no training query has a loss for two subsets")
    torch.manual_seed(common.manifests.stream_seed(seed, stage="subset loss", what="initial weights"))
    made = SubsetLoss(len(rows[0][2]), names).to(device)
    task, x, y = torch.tensor([r[0] for r in rows], device=device), torch.stack([r[2] for r in rows]), torch.stack([r[3] for r in rows])
    cell = {}
    for r in rows:
        cell[r[:2]] = cell.get(r[:2], 0) + 1
    chance = torch.tensor([1 / cell[r[:2]] for r in rows], dtype=torch.float64, device=device)  # every asset of every task with the same weight

    def step(epoch, i, rng):
        g = torch.Generator(device=device).manual_seed(int(rng.integers(2 ** 62)))
        at = torch.multinomial(chance, min(size, len(rows)), replacement=True, generator=g)
        z = made(x[at], names).gather(1, task[at][:, None, None].expand(-1, 1, MASKS))[:, 0]
        ok = torch.isfinite(y[at])
        yield F.smooth_l1_loss(z[ok], y[at][ok].clamp(-5, 5))

    judged = judge(net, study, device) if study.validation else None

    def validate(epoch):
        """Loss of the forecasts from the chosen subsets, with no tolerance at all"""
        return outcome(made, judged, 0.0)[0]
    r = optim.loop(made, optim.groups([(made, "new")], dict(schedule.rates), literal=True), step, validate if judged else None, schedule, max(1, -(-len(rows) // size)), seed, "subset loss", folder, stop_after=stop_after,
                   about=dict(scope=study.train_scope.digest))
    if r is None:
        return None, None
    curve = {}
    if judged:
        everything = outcome(None, judged, 0.0)[0]
        for t in TOLERANCES:
            loss, count = outcome(made, judged, t)
            curve[str(t)] = dict(loss=loss, sources=count)
            if loss <= everything + ALLOWED:
                made.tolerance.fill_(t)
        curve["everything"] = dict(loss=everything)
    return made, dict(epoch=r.epoch, validation=r.best, labels=len(rows), tolerance=float(made.tolerance), curve=curve, history=r.history, note="adapted from COVA-MTL, not reproduced")


def judge(net, study, device):
    """[(task, asset, preview, view that arrived, valid, normalized loss of all views)] of the validation assets"""
    out = []
    with torch.no_grad():
        for a in study.validation:
            reveals = study.reveals(a)
            for i in range(0, len(reveals), 16):
                b = study.pack(reveals[i:i + 16]).to(device)
                s, x = _state(net, b)
                y = net(b, torch.arange(MASKS).expand(len(b), -1), state=s)
                for n, target in study.supervision.batch(b.query_ids, [registry.task(k) for k in y.params]).items():
                    l = losses(registry.task(n), net.fits[n], y.params[n], target.to(device)) / net.fits[n].reference
                    keep = target.known.to(device)
                    if bool(keep.any()):
                        out.append((n, a.key, x[keep], net.present(b)[keep], b.mask_valid[keep], l[keep]))
    return out


def outcome(made, judged, tolerance):
    """(loss, number of sources read) as means over queries, assets, then tasks. Without a network: everything that arrived"""
    by = {}
    with torch.no_grad():
        for n, a, x, present, valid, l in judged:
            view = present[:, None]
            s = view[..., None] if made is None else choose(made(x, [n]), view, tolerance, valid)
            got = l.gather(1, s[:, 0])[:, 0]
            by.setdefault(n, {}).setdefault(a, []).append((got.sum(), _SIZE.to(s.device)[s].sum(), len(x)))
    mean = lambda i: float(sum(sum(sum(float(v[i]) for v in q) / sum(v[2] for v in q) for q in assets.values()) / len(assets) for assets in by.values()) / len(by))
    return (mean(0), mean(1)) if by else (None, None)


class Chosen:
    """The network under the access that the selector allows itself, separately for every task"""

    def __init__(self, net, selector):
        self.net, self.selector, self.fits = net.eval(), selector.eval(), net.fits

    def eval(self):
        return self

    def plan(self, dataset):
        return self.net.plan(dataset)

    def __call__(self, batch, masks=None, beta=None, override=None):
        n, dev = len(batch), batch.device
        masks = torch.full((n, 1), FULL, device=dev) if masks is None else masks.to(dev)
        state, x = _state(self.net, batch)
        view = torch.where(masks == FULL, self.net.present(batch)[:, None], masks)
        p = self.net.plan(batch.dataset)
        names = [a.task for a in p.asks[:p.count]]
        s = choose(self.selector(x, names), view, float(self.selector.tolerance), batch.mask_valid)  # [Q, S, T]
        y = self.net(batch, torch.arange(MASKS, device=dev).expand(n, -1), state=state)
        params = dict(y.params.items())
        for t, k in enumerate(names):
            params[k] = params[k].gather(1, s[:, :, t][..., None].expand(-1, -1, params[k].shape[-1]))
        y.params, y.masks, y.forecasts = params, masks, {}
        at = s[..., None].expand(-1, -1, -1, y.mass.shape[-1])
        y.mass = y.mass.gather(1, at)
        y.extra = {f"chosen/{k}": s[:, :, t] for t, k in enumerate(names)}
        return y


