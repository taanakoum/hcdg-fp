"""What the evidence graph may look at: older observations before the reveal, the fresh ones of every view, and how two observations relate.

Everything is read from a batch that was packed from causal prefixes. The views themselves (deletion of roots with their descendants) are those of
`wp13_evidence.views`; `exact` rebuilds each of them from the event tables and is the reference.
"""

import dataclasses
from collections import defaultdict
from dataclasses import dataclass

import torch

from .. import common
from ..backbone import clock_features
from ..views import MASKS, SOURCES, exact, reveal  # noqa: F401  (the public names of this module)

BLIND = ("clock", "metadata")  # controls that never read what a recording says
LATEST = 16  # older nodes per source; what is older still enters as one pooled node per source
RELATION = 24  # 10 numbers for the exposure gap, 10 for the release gap, same source, same kind of sensor, overlap, shared origin


@dataclass
class Seen:
    """P older and F fresh nodes per query. An edge [i, j] is legal if j was available when i was."""
    weight: torch.Tensor  # [Q, P, V] mean over the events of an older node
    old_source: torch.Tensor  # [Q, P] 0..3
    old_pooled: torch.Tensor  # [Q, P]
    old_there: torch.Tensor
    old_edge: torch.Tensor  # [Q, P, P]
    old_relation: torch.Tensor  # [Q, P, P, 24]
    fresh_event: torch.Tensor  # [Q, F]
    fresh_source: torch.Tensor  # [Q, F] -1 outside the source groups
    fresh_edge: torch.Tensor  # [Q, F, F]
    fresh_relation: torch.Tensor
    cross_edge: torch.Tensor  # [Q, F, P]
    cross_relation: torch.Tensor
    content: torch.Tensor | None = None  # [V, d], set by the model
    quality: torch.Tensor | None = None  # [V, 16]

    def old_node(self, nodes):
        w = self.weight.to(self.content.dtype)
        return nodes(torch.einsum("qpv,vd->qpd", w, self.content), torch.einsum("qpv,vd->qpd", w, self.quality), self.old_source, self.old_pooled.to(self.content.dtype)) * self.old_there[..., None]

    def fresh_node(self, nodes):
        at = self.fresh_event.clamp(min=0)
        there = (self.fresh_event >= 0)[..., None]
        source = torch.where(self.fresh_source < 0, SOURCES, self.fresh_source)
        return nodes(self.content[at], self.quality[at], source, torch.zeros(at.shape, dtype=self.content.dtype, device=at.device)) * there


def told(batch, inputs):
    """The batch as a control of the inputs may read it. The history has switches of its own; without this one, graph, utility, router and domain would read past them.
    clock and content: no quality, no settings. metadata and content: no clock and no age. no_exposure: not how far an asset is; how old a recording is stays known."""
    more, none = {}, lambda *names: {k: torch.zeros_like(getattr(batch, k)) for k in names}
    if inputs in ("clock", "content"):
        more |= none("ev_quality", "q_context")
    if inputs in ("metadata", "content"):
        more |= none("ev_known", "q_known", "f_offset", "r_offset")
    if inputs == "metadata":  # of its four times only the length of a recording is no clock
        more["ev_meta"] = batch.ev_meta * torch.tensor([1, 0, 0, 0, 1, 0, 0, 0] + [1] * 8, device=batch.device).to(batch.ev_meta)
    if inputs == "no_exposure":
        more["ev_known"] = batch.ev_known & torch.tensor([False, True, True], device=batch.device)
    return dataclasses.replace(batch, **more) if more else batch


def see(batch, latest=LATEST):
    """Seen of a batch. latest None: every older observation is a node of its own (the exact reference)."""
    cpu = {k: getattr(batch, k).cpu() for k in ("row_event", "row_group", "q_row", "q_group", "f_event", "f_source", "ev_source", "ev_modality", "ev_time", "ev_known", "ev_start")}
    n, v = len(batch), len(cpu["ev_source"])
    source = torch.where(cpu["ev_source"] < 0, SOURCES, cpu["ev_source"])
    lists, groups = [], []
    for i in range(n):
        row, group = cpu["row_event"][cpu["q_row"][i]].tolist(), cpu["row_group"][cpu["q_row"][i]].tolist()
        by = defaultdict(list)
        for e, g in zip(row, group):
            if e >= 0 and g < int(cpu["q_group"][i]):
                by[int(source[e])].append((g, e))
        own = []
        for k, rows in sorted(by.items()):  # rows are in the order of release
            cut = 0 if latest is None else max(len(rows) - latest, 0)
            if cut:
                own.append((k, rows[:cut]))
            own += [(k, [r]) for r in rows[cut:]]
        lists.append(own)
    p, f = max([len(o) for o in lists] + [1]), cpu["f_event"].shape[1]
    weight, kind, pooled = torch.zeros(n, p, v, dtype=torch.float32), torch.full((n, p), SOURCES), torch.zeros(n, p, dtype=torch.bool)
    when = torch.full((n, p + f), -1)
    for i, own in enumerate(lists):
        for j, (k, rows) in enumerate(own):
            weight[i, j, [e for _, e in rows]] = 1 / len(rows)
            kind[i, j], pooled[i, j], when[i, j] = k, len(rows) > 1, max(g for g, _ in rows)  # a pooled node is as late as its latest member
    fe = cpu["f_event"]
    fresh = fe >= 0
    when[:, p:] = torch.where(fresh, cpu["q_group"][:, None].expand(-1, f), -1)
    there = when >= 0
    # one table of nodes: older ones as means of events, fresh ones as single events
    w = torch.cat([weight, torch.zeros(n, f, v, dtype=torch.float32).scatter_(2, fe.clamp(min=0)[..., None], 1.0) * fresh[..., None]], 1)
    hold = (w > 0).to(torch.float32)
    last = torch.stack([torch.where(there[i], w[i].argmax(-1), 0) if not pooled[i].any() else torch.tensor([_latest(w[i, j], cpu["ev_time"][:, 0]) for j in range(p + f)]) for i in range(n)])
    many = torch.cat([pooled, torch.zeros(n, f, dtype=torch.bool)], 1)
    src = torch.cat([kind, torch.where(cpu["f_source"] < 0, SOURCES, cpu["f_source"])], 1)
    table, known, start = cpu["ev_time"][last], cpu["ev_known"][last], cpu["ev_start"][last]
    gap = lambda c: ((table[:, :, None, c] - table[:, None, :, c]).abs(), known[:, :, None, c] & known[:, None, :, c])
    device_ = cpu["ev_modality"][last]
    alone = ~many[:, :, None] & ~many[:, None, :]
    same = lambda x: x[:, :, None] == x[:, None, :]
    overlap = (start[:, :, None] < table[:, None, :, 0]) & (start[:, None, :] < table[:, :, None, 0]) & alone & known[:, :, None, 0]
    origin = torch.einsum("qiv,vw,qjw->qij", hold, _kin(batch.event_roots, v), hold) > 0
    bits = torch.stack([same(src) & (src[:, :, None] < SOURCES), same(device_) & alone, overlap, origin], -1).float()
    relation = torch.cat([clock_features(*gap(0)), clock_features(*gap(1)), bits.to(torch.get_default_dtype())], -1)
    legal = there[:, :, None] & there[:, None, :] & (when[:, None, :] <= when[:, :, None]) & ~torch.eye(p + f, dtype=torch.bool)
    to = lambda x: x.to(batch.device)
    return Seen(to(weight), to(kind), to(pooled), to(there[:, :p]), to(legal[:, :p, :p]), to(relation[:, :p, :p]), batch.f_event, batch.f_source, to(legal[:, p:, p:]),
                to(relation[:, p:, p:]), to(legal[:, p:, :p]), to(relation[:, p:, :p]))


def _latest(weight, exposure):
    at = weight.nonzero()[:, 0]
    return int(at[exposure[at].argmax()]) if len(at) else 0


def _kin(roots, v):
    """[V, V]: two events that share an original recording"""
    index = {r: i for i, r in enumerate(sorted({r for rs in roots for r in rs}))}
    m = torch.zeros(v, max(len(index), 1), dtype=torch.float32)
    for i, rs in enumerate(roots):
        for r in rs:
            m[i, index[r]] = 1
    return (m @ m.T > 0).float() * (1 - torch.eye(v, dtype=torch.float32))


def effective(reveal_):
    """[8]: number of the first view with the same surviving evidence, -1 where the view cannot occur. Identical histories are one observation, not several."""
    first, out = {}, []
    for s in range(MASKS):
        m = reveal_.members[s]
        out.append(-1 if m is None or not reveal_.valid(s) else first.setdefault(m, s))
    return tuple(out)


def independent_groups(reveal_):
    """Number of source groups whose fresh recordings share no origin: a report made from a force recording is not a second witness of it."""
    of = defaultdict(set)
    for e in reveal_.fresh:
        if e.source is not None:
            of[e.source] |= set(e.roots)
    groups = list(of.values())
    left = [set(g) for g in groups]
    changed = True
    while changed:
        changed = False
        for i in range(len(left)):
            for j in range(i + 1, len(left)):
                if left[i] & left[j]:
                    left[i] |= left.pop(j)
                    changed = True
                    break
            if changed:
                break
    return len(left)


def drawn_horizons(task, fit, seed, query_ids, ends, count=8):
    """[Q, count] seconds: uniform over the range in which training queries have a known status both ways, drawn once per fit, task and query."""
    lo, hi = ends
    return torch.tensor([sorted(float(x) for x in common.manifests.stream(seed, what="utility horizons", task=task.name, query=q).uniform(lo, hi, count)) for q in query_ids], dtype=torch.float64)
