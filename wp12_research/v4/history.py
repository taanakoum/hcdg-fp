"""What was released, group by group, and what earlier releases say about it (V4, II.1 and II.2).

The directed graph, its eligibility rules and the 8/8/4 source pooling are those of V3.1 (graph.py, encoders.py). Here its two summaries are put
into release groups: h- of a group comes from groups released before it and may condition the measurement law; h+ has seen the group and may only
steer the proposal. Two other encoders can stand in for h+: a causal neural CDE and a GRU-D, both read at the same release boundaries.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from p14_common.contracts import digest

from .. import histories
from ..observations import SOURCES
from .emissions import EACH
from .memory import CDEHistory
from .splines import mlp
from .state import HISTORY

ENCODERS = ("graph", "graph_shuffled", "transformer", "late_fusion")  # the transformer sees the same readings without relations, places or overlaps
GUIDES = ("graph", "cde", "gru_d")
WIDTH = 28  # numbers per reading beside its description: four proxies, their presence and spread, sixteen of metadata


@dataclass(frozen=True)
class Released:
    """Release groups of N histories at positions 0..G; position 0 is the unused tool. Up to S groups per position, in the order of their release."""
    s: torch.Tensor  # [N, G+1] ks
    C: torch.Tensor  # [N, G+1, contexts], nan where a value is not known
    y: torch.Tensor  # [N, G+1, S, 4 F] um
    there: torch.Tensor  # [N, G+1, S, 4 F]
    view: torch.Tensor  # [N, G+1, S, F] source of every family, -1 where none
    early: torch.Tensor  # [N, G+1, S] whether the group is there when the forecast of its position is made
    h_minus: torch.Tensor | None  # [N, G+1, S, 128]
    h_plus: torch.Tensor | None  # [N, G+1, 128]
    first: torch.Tensor | None  # [N, 128] h+ at the first position with a reading
    grade: torch.Tensor  # [N, G+1] um, on training tools and in the measured regime only
    graded: torch.Tensor
    keys: tuple = ()

    @property
    def fresh(self):
        """[N, G+1] whether any reading lies at a position."""
        return self.there.any(-1).any(-1)

    def hide(self, coordinates):
        keep = torch.tensor([i % EACH not in coordinates for i in range(self.y.shape[-1])], device=self.y.device)
        return replace(self, there=self.there & keep)

    def to(self, device):
        return replace(self, **{k: v.to(device) for k, v in vars(self).items() if torch.is_tensor(v)})


def group(events, proxies, h_minus, h_plus, sources, grades=None, key="", device="cpu", live=None):
    """Released of several tools from compiled events, calibrated proxies and per-reading contexts [T, E, 128]. live: [T, E, 4] um, the same
    proxies as tensors that carry a gradient; what is absent in `proxies` stays absent."""
    F, N, G = max(sources.families) + 1, len(events), max(len(e.s) for e in events)
    slots = []
    for e in events:  # (position, release) opens a group; two readings of one family in one delivery stand in two groups, the second after the first
        count, taken, own = {}, {}, []
        for i in np.lexsort((e.src, e.release, e.at)):
            g, f, group_ = int(e.at[i]), sources.families[e.src[i]], None
            for n, (r, fams) in enumerate(taken.get(g, [])):
                if r == e.release[i] and f not in fams:
                    group_ = n
                    fams.add(f)
                    break
            if group_ is None:
                taken.setdefault(g, []).append((e.release[i], {f}))
                group_ = len(taken[g]) - 1
            own.append((i, g, group_, f))
        slots.append(own)
    S = max(1, *(o[2] + 1 for own in slots for o in own)) if any(slots) else 1
    y, view, early = np.full((N, G, S, F * EACH), np.nan), np.full((N, G, S, F), -1), np.zeros((N, G, S), bool)
    for t, (e, own) in enumerate(zip(events, slots)):
        for i, g, n, f in own:
            y[t, g, n, f * EACH:(f + 1) * EACH], view[t, g, n, f], early[t, g, n] = proxies[t].z[i], e.src[i], e.early[i]
    lo = hi = first = None
    if h_minus is not None:
        at = [torch.tensor([[t, g, n, i] for t, own in enumerate(slots) for i, g, n, _ in own], device=device, dtype=torch.long).reshape(-1, 4)][0]
        flat, one = at[:, 0] * G * S + at[:, 1] * S + at[:, 2], torch.ones(len(at), device=device)
        n = torch.zeros(N * G * S, device=device).index_add(0, flat, one).clamp_min(1)
        lo = torch.zeros(N * G * S, HISTORY, device=device, dtype=h_minus.dtype).index_add(0, flat, h_minus[at[:, 0], at[:, 3]] / n[flat].to(h_minus.dtype)[:, None]).view(N, G, S, HISTORY)
        flat = at[:, 0] * G + at[:, 1]
        n = torch.zeros(N * G, device=device).index_add(0, flat, one).clamp_min(1)
        hi = torch.zeros(N * G, HISTORY, device=device, dtype=h_plus.dtype).index_add(0, flat, h_plus[at[:, 0], at[:, 3]] / n[flat].to(h_plus.dtype)[:, None]).view(N, G, HISTORY)
        start = torch.tensor([min((g for _, g, _, _ in own), default=0) for own in slots], device=device)
        first = hi[torch.arange(N, device=device), start]
    s = np.stack([np.concatenate([e.s, np.full(G - len(e.s), e.s[-1])]) for e in events])
    grade = np.full((N, G), np.nan)
    for t, some in enumerate(grades or []):
        for g, v in some.items():
            grade[t, g] = v
    f64 = lambda a: torch.as_tensor(np.nan_to_num(a), dtype=torch.float64, device=device)
    flag = lambda a: torch.as_tensor(a, device=device)
    C = torch.as_tensor(np.stack([np.tile(e.context, (G, 1)) for e in events]), dtype=torch.float64, device=device).reshape(N, G, -1)
    keys = ()
    if N == 1:  # the start of the filter looks at the first reading, so its identity holds that reading too
        e = events[0]
        lead = e.key(int(e.at.min())) if len(e.at) else ()
        keys = tuple(digest([key, e.asset, k, float(e.s[k]), e.key(k), lead if k == 0 else ()]) for k in range(len(e.s)))
    there, values = flag(np.isfinite(y)), f64(y)
    if live is not None and any(slots):
        at = torch.tensor([[t, g, n, i, f] for t, own in enumerate(slots) for i, g, n, f in own], device=device)
        put = torch.zeros_like(values).view(N, G, S, F, EACH).index_put(tuple(at[:, [0, 1, 2, 4]].T), live[at[:, 0], at[:, 3]].double())
        values = torch.where(there, put.flatten(-2), values)
    return Released(f64(s), C, values, there, flag(view), flag(early), lo, hi, first, f64(grade), flag(np.isfinite(grade)), keys)


@dataclass(frozen=True)
class Inputs:
    """Padded readings of several tools as the history encoders take them. features [T, E, 28 + D]: proxies, their presence, their spread,
    16 numbers of metadata and the label-free description. Built once per set of tools; `with_readings` puts live proxies in."""
    events: tuple
    features: torch.Tensor
    meta: torch.Tensor
    context: torch.Tensor
    real: torch.Tensor  # [T, E]

    @staticmethod
    def of(events, proxies, scaler, scale, device="cpu", dtype=torch.float32):
        from ..evaluate import graph_features
        E = max(1, *(len(e.ids) for e in events))
        f = [graph_features(e, p, scaler, np.asarray(scale)) for e, p in zip(events, proxies)]
        pad = lambda a: np.concatenate([a, np.zeros((E - len(a), a.shape[1]), np.float32)])
        t = lambda a: torch.as_tensor(np.stack(a), dtype=dtype, device=device)
        return Inputs(tuple(events), t([pad(a) for a in f]), t([pad(scaler(e.meta).astype(np.float32)) for e in events]), t([e.context for e in events]).reshape(len(events), -1),
                      torch.as_tensor(np.stack([np.arange(E) < len(e.ids) for e in events]), device=device))

    def with_readings(self, z, vector, scale):
        """The same with proxies z [T, E, 4] um and descriptions [T, E, D] that carry a gradient. What was absent stays absent."""
        there = self.features[..., 4:8] > 0
        a = torch.where(there, z.to(self.features.dtype) / torch.as_tensor(scale, dtype=self.features.dtype, device=z.device), torch.zeros_like(self.features[..., :4]))
        d = self.features[..., 28:] if vector is None else vector.to(self.features.dtype) * self.real[..., None]
        return replace(self, features=torch.cat([a, self.features[..., 4:28], d], -1))


class Branches(nn.Module):
    """What the history is asked for beside the forecast, each part by its own loss: 32 numbers of damage, 32 of progression given damage and
    exposure, and three pretexts: the features of a hidden reading (fill), which readings of two sources belong together (match), and the next
    release group from the context before it (guess). They train the graph; no forecast reads them."""

    def __init__(self, size, features=4, families=4):
        """size: numbers of a release group. features: of the description of one reading, its four numbers included."""
        super().__init__()
        self.damage = nn.Linear(HISTORY, 32)
        self.progression, self.change = mlp(HISTORY + 2, 64, 32, last=1.0), nn.Linear(32, 6)
        self.guess = mlp(HISTORY, 128, size, last=0.1)
        self.fill = mlp(HISTORY, 128, features, last=1.0)
        self.match = nn.ModuleList(nn.Linear(HISTORY, 64) for _ in range(families))
        with torch.no_grad():
            self.change.weight.mul_(0.1)
            self.change.bias.zero_()

    def forward(self, h_plus, level, s):
        """(damage [.., 32], change [.., 6]) of readings with context h_plus [.., 128], level um and exposure ks [..]."""
        a = torch.stack([level / 100, s / 5], -1).to(h_plus.dtype)
        return self.damage(h_plus), self.change(torch.nn.functional.silu(self.progression(torch.cat([h_plus, a], -1))))


class History(nn.Module):
    """(h-, h+) [T, E, 128] of every reading. guide: the network whose h+ the proposal reads in place of this one (II.2). Nothing else reads it, so the
    arms with another guide change the proposal and leave the branches, the emission and the masked readings on the same history as the main arm."""

    def __init__(self, dataset, features, contexts=0, encoder="graph", guide="graph", window=16, dropout=0.1, levels_only=False):
        """levels_only: the control without rate evidence. Whatever a reading says beyond the present wear is zero before any network sees it."""
        super().__init__()
        self.levels_only = levels_only
        if encoder not in ENCODERS or guide not in GUIDES:
            raise ValueError(f"unknown history encoder {encoder!r} or guide {guide!r}")
        n = len(SOURCES[dataset].names)
        self.encoder, self.guide = histories.make(encoder, n, features, contexts, window, dropout), guide
        self.other = dict(graph=lambda: None, cde=CDEHistory, gru_d=lambda: histories.make("gru_d", n, features, contexts, window, dropout))[guide]()

    def admitted(self, x):
        """Inputs as this arm may read them. Every way into the history goes through here."""
        from ..evaluate import levels_alone
        return replace(x, **dict(zip(("features", "meta"), levels_alone(x.features, x.meta)))) if self.levels_only else x

    def forward(self, events, features=None, meta=None, context=None):
        """events: Inputs, or compiled events with features, metadata and context."""
        x = self.admitted(events if isinstance(events, Inputs) else Inputs(tuple(events), features, meta, context, None))
        return self.encoder(list(x.events), x.features, x.meta, x.context)

    def guided(self, x, hi):
        """What the proposal reads after every reading. x: Inputs; hi: h+ of the encoder on them."""
        if self.guide == "gru_d":
            x = self.admitted(x)
            return self.other(list(x.events), x.features, x.meta, x.context)[1]
        return self.follow(list(x.events), hi) if self.guide == "cde" else hi

    def follow(self, events, h):
        """The CDE over the release groups of every tool; each reading gets the state right after its own group."""
        steps = [np.unique(e.release) for e in events]
        G, T, E = max(1, *(len(r) for r in steps)), len(events), h.shape[1]
        own = np.zeros((T, E), int)
        s, clock, there = np.zeros((T, G)), np.zeros((T, G)), np.zeros((T, G), bool)
        for t, (e, r) in enumerate(zip(events, steps)):
            if len(r):
                k = np.searchsorted(r, e.release)
                own[t, :len(k)] = k
                top = np.maximum.accumulate([e.s[e.at[k == j]].max() for j in range(len(r))])  # exposure never runs back at a late delivery
                s[t, :len(r)], s[t, len(r):], clock[t, :len(r)], clock[t, len(r):], there[t, :len(r)] = top, top[-1], r / 50, r[-1] / 50, True
        own = torch.as_tensor(own, device=h.device)
        real = torch.as_tensor(np.stack([np.arange(E) < len(e.ids) for e in events]), device=h.device).to(h.dtype)[..., None]
        n = torch.zeros(T, G, 1, dtype=h.dtype, device=h.device).scatter_add(1, own[..., None], real).clamp_min(1)
        mean = torch.zeros(T, G, HISTORY, dtype=h.dtype, device=h.device).scatter_add(1, own[..., None].expand(T, E, HISTORY), h * real) / n
        f = lambda a: torch.as_tensor(a, device=h.device)
        H = self.other(mean, f(there), f(s), f(clock))
        return torch.gather(H, 1, own[..., None].expand(T, E, HISTORY))
