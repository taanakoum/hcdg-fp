"""What frozen teachers really gained from every source: one row per teacher, at the reported horizons and at horizons drawn for each query.

Teachers are the plain models of V3 (three seeds) and a second family that joins the sources without attention. Each is fitted without the assets it labels, all
the way down to its pretraining, and its forecasts were sealed before anybody read a label (`wp13_evidence.teacher`). Only `join` brings the two together.

    g_jm(S) = [l_j(S) - l_j(S + m)] / R,   U = mean over j,   V = sample variance over j (two teachers or more),   I_j = KL(p_j with m || p_j without m) in nats
"""

import dataclasses
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .. import common, registry, scores
from ..heads import divergence, law, losses
from ..scores import discrete_kl
from ..teacher import covered
from ..targets import CENSORED, NONE, reference_losses
from ..views import EDGES, FACES, MASKS
from . import evidence_graph as graphs
from .views import drawn_horizons

FAMILIES = ("attention", "concat")
DRAWN, FLOOR, CAP = 8, 0.1, 10.0  # horizons per query; least share of the largest reference; largest censoring weight
_BEFORE, _AFTER = (torch.tensor([e[i] for e in EDGES]) for i in (1, 2))


# facts about horizons, from the training assets

def horizon_facts(supervision, training):
    """({survival task: (shortest, longest)}, {survival task: [[seconds, loss of the reference law]]}). The range ends where the training queries no longer hold
    both answers; the reference is cross-fitted over assets like that of the whole law, and never below a tenth of its largest value."""
    ranges, references, keep = {}, {}, set(training)
    for t in supervision.tasks:
        if t.head != "survival":
            continue
        rows = [r for r in supervision.rows[t.name].values() if r[0] in keep]
        bins = supervision.fits[t.name].bins
        grid = [t.width * (i + 1) for i in range(bins)]
        both = [h for h in grid if any(r[4] <= h for r in rows) and any(r[3] >= h for r in rows)]
        if not both:
            continue
        ranges[t.name] = (min(t.width / 2, both[0]), max(both[-1], t.width))
        by = defaultdict(list)
        for r in rows:
            by[r[0]].append(r)
        per = defaultdict(list)
        for a, own in by.items():
            rest = [r for b, v in by.items() if b != a for r in v] or own
            for h, l in reference_losses(t, rest, own, bins, tuple(both))[1].items():
                if l:
                    per[h].append(float(np.mean(l)))
        table = [[h, float(np.mean(per[h]))] for h in both if per[h]]
        top = max(v for _, v in table)
        references[t.name] = [[h, max(v, FLOOR * top)] for h, v in table]
    return ranges, references


def reference_at(table, seconds):
    """Linear between the horizons of the table, constant beyond them. seconds [...]"""
    x, y = np.array(table, float).T
    return torch.from_numpy(np.interp(seconds.double().cpu().numpy(), x, y))


def horizon_losses(task, fit, p, target, seconds):
    """Binary log score [N, 8] of the event by a horizon [N] that differs between queries; NaN where nobody knows whether it had happened"""
    s = law(task, fit, p).log_survival(seconds[:, None, None].expand(*p.shape[:2], 1))[..., 0]
    happened, not_yet = (target.upper <= seconds)[:, None], (target.lower >= seconds)[:, None]
    known = target.known[:, None]
    p1 = -torch.log(-torch.expm1(torch.where(happened, s, torch.full_like(s, -1.0))))
    return torch.where(known & happened, p1, torch.where(known & not_yet, -s, torch.full_like(s, torch.nan)))


def horizon_divergence(task, fit, plus, minus, seconds):
    """KL [N, E] between the chances of the event by a horizon [N]"""
    s = lambda p: law(task, fit, p).log_survival(seconds[:, None, None].expand(*p.shape[:2], 1))[..., 0].clamp(max=-1e-300)
    two = lambda v: torch.stack([v, torch.log(-torch.expm1(v))], -1)
    return discrete_kl(two(s(plus)), two(s(minus)))


class Censoring:
    """Chance to stay under observation, from the training assets (Kaplan-Meier with the roles of event and censoring exchanged). Weights 1 / G, at most 10:
    a sensitivity analysis beside the unweighted result, never a replacement of it."""

    def __init__(self, rows):
        """rows (asset, code, value, lower, upper) of the training assets"""
        time = np.array([r[3] if r[1] == CENSORED else r[4] for r in rows], float)
        left = np.array([r[1] == CENSORED for r in rows])
        self.at, self.value, g = [0.0], [1.0], 1.0
        for t in sorted(set(time[left])):
            g *= 1 - (left & (time == t)).sum() / (time >= t).sum()
            self.at.append(float(t)), self.value.append(float(g))

    def weight(self, target, seconds):
        """[N]: 1 / G just before the event or at the horizon, whichever comes first"""
        t = torch.minimum(torch.where(target.code == CENSORED, torch.full_like(target.upper, np.inf), target.upper), seconds).cpu().numpy()
        g = np.array(self.value)[np.maximum(np.searchsorted(self.at, t, side="left") - 1, 0)]
        return torch.from_numpy(np.minimum(1 / np.maximum(g, 1e-9), CAP))


# table

@dataclass
class Labels:
    """One query under one replay. J teachers, G asks (reported ones first, then drawn horizons). NaN where a contrast cannot be formed."""
    gain: np.ndarray  # [J, G, 12]
    effect: np.ndarray  # [J, G, 8] coefficients c(T)
    inform: np.ndarray  # [J, G, 12]
    tie: np.ndarray  # [J, G, 12] the two effective forecasts were the same
    seconds: np.ndarray  # [F] drawn horizons, all survival tasks one after the other
    weight: np.ndarray  # [G] 1 / chance of still being observed, at most 10; the training reads it only if the table is `weighted`
    teachers: tuple  # (family, seed, excluded part) of every row
    loss: np.ndarray | None = None  # [J, G, 8] raw score of every view in the unit of the task, before the division; None for a control that has no scores of its own
    scale: np.ndarray | None = None  # [G] the common divisor R of an ask
    asset: str = ""  # whose recording this is; an ID does not say it in the same way for every data set


@dataclass
class Table:
    """reported {data set: asks}; drawn {data set: ((task, count), ...)}"""
    reported: dict
    drawn: dict
    rows: dict  # {(query, replay): Labels}
    log: dict
    weighted: bool = False  # sensitivity analysis: labels at a horizon count by the inverse chance of still being observed

    def floating(self, dataset, ids, replay):
        """{task: seconds [Q, H]} for the forward pass. A query without labels asks at one second and is not counted."""
        out, at = {}, 0
        for name, n in self.drawn.get(dataset, ()):
            blank = np.full(n, 1.0)
            out[name] = torch.from_numpy(np.stack([self.rows[q, replay].seconds[at:at + n] if (q, replay) in self.rows else blank for q in ids]))
            at += n
        return out

    def batch(self, dataset, ids, replay, device="cpu"):
        """gain [J, Q, G, 12], effect [J, Q, G, 8], inform, tie, weight [Q, G]; J is the largest number of teachers of a query"""
        g = len(self.reported[dataset]) + sum(n for _, n in self.drawn.get(dataset, ()))
        r = [self.rows.get((q, replay)) for q in ids]
        j = max([len(v.gain) for v in r if v is not None], default=1)

        def stack(name, width, fill, kind=float):
            out = np.full((j, len(ids), g, width), fill, kind)
            for i, v in enumerate(r):
                if v is not None:
                    out[:len(v.gain), i] = getattr(v, name)
            return torch.from_numpy(out).to(device)
        w = np.stack([np.ones(g) if v is None or not self.weighted else v.weight for v in r])
        return stack("gain", 12, np.nan), stack("effect", MASKS, np.nan), stack("inform", 12, np.nan), stack("tie", 12, False, bool), torch.from_numpy(w).to(device)

    def known(self, task, query, replay):
        r = self.rows.get((query, replay))
        if r is None:
            return False
        at = self.asks(query.split("/")[0], task)
        return bool(at) and bool(np.isfinite(r.gain[:, at]).any())

    def asks(self, dataset, task):
        """Positions of the asks of one task"""
        at = [i for i, a in enumerate(self.reported[dataset]) if a.task == task]
        first = len(self.reported[dataset])
        for name, n in self.drawn.get(dataset, ()):
            at += list(range(first, first + n)) if name == task else []
            first += n
        return at

    def only(self, wanted):
        """Labels of some teachers, for example of one family. wanted(family, seed, part) -> bool"""
        return self._pick(lambda who: [i for i, t in enumerate(who) if wanted(*t)])

    def single(self):
        """Control: one teacher instead of several. Every query keeps one attention teacher, that of the first seed and the first population that miss its asset, so
        nothing is averaged and nothing is known about disagreement."""
        def first(who):
            own = [i for i, t in enumerate(who) if t[0] == FAMILIES[0]]
            return [min(own, key=lambda i: who[i][1:])] if own else []
        return self._pick(first)

    def _pick(self, which):
        rows = {}
        for k, r in self.rows.items():
            at = which(r.teachers)
            if at:
                rows[k] = dataclasses.replace(r, teachers=tuple(r.teachers[i] for i in at), **{n: getattr(r, n)[at] for n in ("gain", "effect", "inform", "tie", "loss") if getattr(r, n) is not None})
        return dataclasses.replace(self, rows=rows, log=dict(self.log, selected=len(rows), teachers=max((len(r.gain) for r in rows.values()), default=0)))

    def means(self):
        """{data set: [G, 12]} mean gain of what really happened over the reported asks, assets and teachers with the same weight: what somebody would guess who sees no recording"""
        by = defaultdict(lambda: defaultdict(list))
        for (q, replay), r in self.rows.items():
            if replay == 0:
                by[q.split("/")[0]][r.asset].append(_mean(r.gain[:, :len(self.reported[q.split("/")[0]])]))
        return {d: _mean(np.stack([_mean(np.stack(v)) for v in own.values()])) if (own := by.get(d)) else np.full((len(a), 12), np.nan) for d, a in self.reported.items()}

    def shapley(self):
        """Control: a source is worth the same whatever else is there, its Shapley share of the benefit of everything that arrived. The label of every edge of a
        source is this share; terms of pairs are not defined for it. A query whose whole reveal cannot be taken apart has none."""
        rows = {}
        sources = np.array([e[0] for e in EDGES])
        for k, r in self.rows.items():
            whole = np.isfinite(r.gain)
            gain = np.full_like(r.gain, np.nan)
            for m in range(3):
                here = whole & (sources == m)
                at = [e for e, (n, _, _) in enumerate(EDGES) if n == m]
                g, size = r.gain[..., at], np.array([bin(EDGES[e][1]).count("1") for e in at])
                other = np.stack([whole[..., [e for e, (n, _, _) in enumerate(EDGES) if n == o]].any(-1) for o in range(3) if o != m], -1).sum(-1)  # how many others arrived
                weight = np.array([[1.0, 0, 0], [0.5, 0.5, 0], [1 / 3, 1 / 6, 1 / 3]])[other][..., size]  # chance of a set of this size to stand before m
                share = np.where(np.isfinite(g), g * weight, 0.0).sum(-1)
                complete = np.where(np.isfinite(g), weight, 0.0).sum(-1) > 1 - 1e-9
                gain = np.where(here & complete[..., None], share[..., None], gain)
            rows[k] = Labels(gain, np.full_like(r.effect, np.nan), r.inform, np.zeros_like(r.tie), r.seconds, r.weight, r.teachers, asset=r.asset)
        return dataclasses.replace(self, rows=rows, log=dict(self.log, shapley=True))

    def shuffled(self, seed):
        """Control: every ask of a data set gets the labels of another query. What a query looks like then says nothing about its gains."""
        out = {k: Labels(r.gain.copy(), r.effect.copy(), r.inform.copy(), r.tie.copy(), r.seconds, r.weight.copy(), r.teachers, asset=r.asset) for k, r in self.rows.items()}
        by = defaultdict(list)
        for k in sorted(self.rows):
            by[k[0].split("/")[0], len(self.rows[k].gain)].append(k)
        for (d, j), keys in by.items():
            for g in range(self.rows[keys[0]].gain.shape[1]):
                order = common.manifests.stream(seed, what="shuffled gains", dataset=d, ask=g, teachers=j).permutation(len(keys))
                for k, o in zip(keys, order):
                    for name in ("gain", "effect", "inform", "tie"):
                        getattr(out[k], name)[:, g] = getattr(self.rows[keys[o]], name)[:, g]
        return dataclasses.replace(self, rows=out, log=dict(self.log, shuffled=True))

    def spread(self):
        """Where disagreement comes from, per task: total variance of the gain, the part between training populations (seeds averaged first) and the part between
        seeds (and families) of one population. The two are different questions: how stable is a fit, and how far does a gain carry to other machines."""
        out = {}
        for d, asks in self.reported.items():
            for g, a in enumerate(asks):
                total, between, within = [], [], []
                for (q, _), r in self.rows.items():
                    if q.split("/")[0] != d or len(r.gain) < 2:
                        continue
                    x = r.gain[:, g]
                    parts = defaultdict(list)
                    for i, (_, _, part) in enumerate(r.teachers):
                        parts[part].append(x[i])
                    total.append(np.nanmean(x.var(0, ddof=1)) if np.isfinite(x).any() else np.nan)
                    if len(parts) > 1:
                        between.append(np.nanmean(np.stack([np.mean(v, 0) for v in parts.values()]).var(0, ddof=1)) if np.isfinite(x).any() else np.nan)
                    many = [np.stack(v).var(0, ddof=1) for v in parts.values() if len(v) > 1]
                    if many and np.isfinite(x).any():
                        within.append(np.nanmean(many))
                m = lambda v: float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else None
                out[f"{a.task}@{a.horizon or 0:g}"] = dict(total=m(total), between_populations=m(between), between_seeds=m(within), queries=len(total))
        return out

    def horizons(self, supervision):
        """{task@horizon: how many queries say what had happened by then and how many do not, and the mean gain without and with weights against censoring}. What
        really happened only; every asset has the same weight. The horizons that were drawn for single queries stand together under `drawn`."""
        out = {}
        for d, own in self.drawn.items():
            first = len(self.reported[d])
            for name, _ in own:
                known = supervision.rows[name]
                for g in self.asks(d, name):
                    h = self.reported[d][g].horizon if g < first else None
                    if g < first and h is None:
                        continue  # the score of the whole law needs no horizon and drops no censored query
                    r = out.setdefault(f"{name}@{'drawn' if h is None else format(h, 'g')}", dict(known=0, unknown=0, largest=1.0, by=defaultdict(list)))
                    for (q, replay), v in self.rows.items():
                        if replay or q not in known:
                            continue
                        at, (asset, code, _, lower, upper) = v.seconds[g - first] if h is None else h, known[q]
                        told = bool(code != NONE and (upper <= at or lower >= at))
                        r["known"], r["unknown"] = r["known"] + told, r["unknown"] + (not told)
                        x = v.gain[:, g]
                        if told and np.isfinite(x).any():
                            r["by"][asset].append((float(np.nanmean(x)), float(v.weight[g])))
                            r["largest"] = max(r["largest"], float(v.weight[g]))
        for r in out.values():
            by = [np.array(v).T for v in r.pop("by").values()]
            r |= dict(assets=len(by), gain=float(np.mean([x.mean() for x, _ in by])) if by else None, gain_weighted=float(np.mean([(x * w).sum() / w.sum() for x, w in by])) if by else None)
        return out


def legal(shards, scope, validation=()):
    """What a set of teachers may tell a student of `scope`. The teachers are shared by all folds: one that knew an asset outside the training population of this
    fold has no say here, and neither has one that knew a validation asset, because its labels would carry that asset into the choice of epochs and settings.
    What it said about the held-out assets is left out. Returns shards of this scope, for `join` of V3 and of V5."""
    fit, judges, out = {a.key for a in scope.fit}, {a.key for a in validation}, []
    for s in shards:
        about = s["about"]
        known, held = set(about["fit"]), set(about["excluded"])
        if known & held:
            raise common.contracts.ContractError(["a teacher labels an asset that it was trained on"])
        if known - fit:
            raise common.contracts.ContractError([f"teacher {about['checkpoint'][:12]} has seen {sorted(known - fit)[0]}, which this fold holds out"])
        if known & judges:
            raise common.contracts.ContractError([f"teacher {about['checkpoint'][:12]} has seen {sorted(known & judges)[0]}, which validates this fold"])
        lost = [r["asset"] for r in s["rows"] if r["asset"] not in held]
        if lost:
            raise common.contracts.ContractError([f"{lost[0]} was not held out from the teacher that forecasts it"])
        rows = [r for r in s["rows"] if r["asset"] in fit]
        if rows:
            out.append(dict(s, rows=rows, about=dict(about, parent=scope.digest, excluded=sorted(held & fit), population=",".join(sorted(held)))))
    return out


def _mean(x):
    """Over the first axis, without the missing"""
    ok = np.isfinite(x)
    return np.where(ok.any(0), np.where(ok, x, 0.0).sum(0) / np.maximum(ok.sum(0), 1), np.nan)


def between_domains(full, without):
    """How far a gain depends on the other data sets that a teacher has learned from, apart from the noise of another start.

    full: table of the ordinary teachers, without: of teachers that miss one data set, on the same populations. Half the mean squared difference is the
    variance that such a change causes; between two seeds of one population it is the noise that any new fit causes. {data set: {domain, seed, excess, pairs}}
    """
    out = defaultdict(lambda: dict(domain=[], seed=[]))
    for k, r in without.rows.items():
        base, d = full.rows.get(k), k[0].split("/")[0]
        if base is None:
            continue
        n = len(full.reported[d])
        for i, (family, seed, part) in enumerate(r.teachers):
            peers = {s: j for j, (f, s, p) in enumerate(base.teachers) if f == family and p == part}  # another family is another change
            if seed not in peers:
                continue
            x = base.gain[peers[seed], :n]
            out[d]["domain"].append(np.nanmean((r.gain[i, :n] - x) ** 2) / 2 if np.isfinite(x).any() else np.nan)
            out[d]["seed"] += [np.nanmean((base.gain[j, :n] - x) ** 2) / 2 for s, j in peers.items() if s != seed and np.isfinite(x).any()]
    m = lambda v: float(np.nanmean(v)) if len(v) and np.isfinite(v).any() else None
    return {d: dict(domain=m(v["domain"]), seed=m(v["seed"]), excess=None if m(v["domain"]) is None or m(v["seed"]) is None else m(v["domain"]) - m(v["seed"]), pairs=len(v["domain"])) for d, v in out.items()}


def join(shards, supervision, reported, facts, seed, parent=None, drawn=DRAWN, censoring=False, training=None, least=1):
    """Sealed forecasts + labels of the parent scope -> Table. A teacher that knew the asset, a shard of another scope and a second copy are refused, and so is a
    query that some teachers of its asset forecast and others do not. training: the assets behind the censoring weights, default all of the scope. censoring: the
    training uses these weights; they are reported in any case. least: populations that have to stand behind every labelled query. A task may still have fewer, where the assets of
    a population have no label of it: `alone` counts these queries per task."""
    found, seen, ids_of, whose = defaultdict(list), set(), defaultdict(set), {}
    owner = {q: r[0].key for rows in supervision.rows.values() for q, r in rows.items()}
    survival = {d: [t for t in registry.tasks_of(d, tuple(facts.fits)) if t.head == "survival" and t.name in facts.ranges] for d in reported}
    left = {t.name: Censoring([r for r in supervision.rows[t.name].values() if training is None or r[0] in training]) for ts in survival.values() for t in ts}
    whole, worst, inexact = 0, 0.0, defaultdict(list)
    for s in shards:
        about = s["about"]
        if parent is not None and about["parent"] != parent:
            raise common.contracts.ContractError([f"a shard of parent {about['parent'][:12]} cannot supervise {parent[:12]}"])
        if set(about["excluded"]) & set(about["fit"]):
            raise common.contracts.ContractError(["a teacher labels an asset that it was trained on"])
        who = (about.get("family", FAMILIES[0]), about["seed"], about.get("population") or ",".join(sorted(about["excluded"])))
        for row in s["rows"]:
            asset, ids = row["asset"], row["query"]
            if any(len(v) != len(ids) for k, v in row.items() if k.startswith("params/") or k in ("edge_valid", "mask_valid")):
                raise common.contracts.ContractError([f"{about['checkpoint'][:12]}: a row of {asset} holds another number of forecasts than of queries"])
            if asset not in about["excluded"]:
                raise common.contracts.ContractError([f"{asset} was not held out from the teacher that forecasts it"])
            other = next((q for q in ids if owner.get(q, asset) != asset), None)
            if other:
                raise common.contracts.ContractError([f"{other} belongs to {owner[other]}, not to {asset}"])
            key = (about["checkpoint"], asset, row["replay"])
            if key in seen:
                raise common.contracts.ContractError([f"two shards hold the same forecast {key}"])
            seen.add(key)
            ids_of[asset, row["replay"]].add(tuple(ids))
            made, (complete, gap), off = _label(row, ids, s["fits"], supervision, reported[asset.split("/")[0]], survival[asset.split("/")[0]], facts, seed, drawn, left)
            if gap > 1e-9:
                raise common.contracts.ContractError([f"{about['checkpoint'][:12]}: the gains of {asset} do not add up, by {gap:.2g} of the largest benefit"])
            whole, worst = whole + complete, max(worst, gap)
            for name, v in off.items():
                inexact[name].append(v)
            for n, labels in enumerate(made):
                if labels is not None:
                    found[ids[n], row["replay"]].append((who, labels))
                    whose[ids[n]] = asset
    torn = [k for k, v in ids_of.items() if len(v) > 1]
    if torn:
        raise common.contracts.ContractError([f"the teachers of {torn[0][0]} forecast different queries: a paired record is missing"])
    parts = lambda who: len({p for _, _, p in who})
    few = [k for k, v in found.items() if parts(w for w, _ in v) < least]
    if few:
        raise common.contracts.ContractError([f"{few[0][0]} has labels of fewer than {least} training populations"])
    rows = {}
    for k, v in found.items():
        stack = lambda i: np.stack([x[i] for _, x in v])
        rows[k] = Labels(stack(0), stack(1), stack(2), stack(3), v[0][1][4], v[0][1][5], tuple(w for w, _ in v), stack(6), v[0][1][7], whose[k[0]])
    log = dict(shards=len(shards), labelled=len(rows), teachers=max((len(r.gain) for r in rows.values()), default=0), families=sorted({t[0] for r in rows.values() for t in r.teachers}),
               ties=int(sum(r.tie.sum() for r in rows.values())), edges=int(sum(np.isfinite(r.gain).sum() for r in rows.values())), weighted=bool(censoring), complete=whole, identities=worst,
               integration={k: dict(mean=float(np.concatenate(v).mean()), largest=float(np.concatenate(v).max())) for k, v in inexact.items() if sum(map(len, v))})
    out = Table({d: tuple(a) for d, a in reported.items()}, {d: tuple((t.name, drawn + 1) for t in ts) for d, ts in survival.items()}, rows, log, bool(censoring))
    log["censoring"], log["alone"] = out.horizons(supervision), {}
    for (q, _), r in rows.items():
        for name in {a.task for a in out.reported[q.split("/")[0]]}:
            told = np.isfinite(r.gain[:, out.asks(q.split("/")[0], name)]).any((1, 2))
            log["alone"][name] = log["alone"].get(name, 0) + int(parts(w for w, ok in zip(r.teachers, told) if ok) == 1)
    return out


def identities(f, g, c):
    """(queries with all eight views, twelve additions and seven coefficients; largest violation among them as a share of the largest benefit). The gains along any
    order of the sources have to add up to the benefit, the coefficients as well, and each of the six conditional pair effects has to be the same from both."""
    ok = torch.isfinite(f).all(-1) & torch.isfinite(g).all(-1) & torch.isfinite(c[:, 1:]).all(-1)
    if not bool(ok.any()):
        return 0, 0.0
    f, g, c = f[ok], g[ok], torch.nan_to_num(c[ok])
    order = torch.stack([g[:, EDGES.index((m, s, sm))] + g[:, EDGES.index((n, sm, smn))] - g[:, EDGES.index((n, s, sn))] - g[:, EDGES.index((m, sn, smn))] for m, n, s, sm, sn, smn in FACES], -1)
    size = f.abs().amax(-1, keepdim=True).clamp(min=1)
    return int(ok.sum()), max(float((v.abs() / size).max()) for v in (graphs.benefits_of_gains(g) - f, graphs.rebuild(c) - f, graphs.faces_of(c) - graphs.faces(f), order))


def _label(row, ids, fits, supervision, reported, survival, facts, seed, drawn, left):
    """([per query (gain [G, 12], effect [G, 8], inform [G, 12], tie, seconds [F], weight [G], loss [G, 8], scale [G]) of one teacher, None without a finite gain],
    `identities` over all asks, {task: error of the integral behind the informativeness [edges]})"""
    y, n = supervision.batch(ids), len(ids)
    edges, valid = torch.from_numpy(row["edge_valid"]), torch.from_numpy(row["mask_valid"])
    asks = [(registry.task(a.task), None if a.horizon is None else torch.full((n,), float(a.horizon), dtype=torch.float64)) for a in reported]
    seconds = []
    for t in survival:
        look = torch.nan_to_num(y[t.name].span if t.name in y else torch.full((n,), torch.nan, dtype=torch.float64), nan=facts.ranges[t.name][0]).clamp(*facts.ranges[t.name])
        h = torch.cat([look[:, None], drawn_horizons(t, None, seed, ids, facts.ranges[t.name], drawn)], 1)  # when the tool is looked at next, and eight others
        seconds.append(h)
        asks += [(t, v) for v in h.T]
    out, complete, gap, off = [], 0, 0.0, {}
    for t, h in asks:
        name = f"params/{t.name}"
        if name not in row or t.name not in y or t.name not in facts.fits or h is not None and t.name not in facts.references:
            no = lambda *w: torch.full((n, *w), torch.nan, dtype=torch.float64)
            out.append((no(12), no(MASKS), no(12), torch.zeros(n, 12, dtype=torch.bool), torch.ones(n, dtype=torch.float64), no(MASKS), no()))
            continue
        fit, p, target = fits[t.name], torch.from_numpy(row[name]), y[t.name]
        plus, minus = p[:, _AFTER], p[:, _BEFORE]
        if h is None:
            l, scale = losses(t, fit, p, target), torch.full((n,), facts.fits[t.name].reference, dtype=torch.float64)
            kl = divergence(t, fit, plus, minus, None, target.span[:, None].expand(-1, 12))
            weight = torch.ones(n, dtype=torch.float64)
        else:
            l, scale, kl = horizon_losses(t, fit, p, target, h), reference_at(facts.references[t.name], h), horizon_divergence(t, fit, plus, minus, h)
            weight = left[t.name].weight(target, h) if t.name in left else torch.ones(n, dtype=torch.float64)
        l = torch.where(valid, l, torch.full_like(l, torch.nan))
        f = graphs.benefit(l, scale[:, None])
        g = torch.where(edges, graphs.edges(f), torch.full((n, 12), torch.nan, dtype=torch.float64))
        c = _effects(f, valid, edges)
        found, wrong = identities(f, g, c)
        complete, gap = complete + found, max(gap, wrong)
        if t.head == "student":  # the only divergence here that is a sum over points and not exact: the same with four times as many
            at = torch.isfinite(g)
            off[t.name] = (kl - scores.student_mixture_kl(plus, minus, 1024))[at].abs().numpy()
        same = (plus == minus).all(-1)  # the same forecast to the last bit: the source changed nothing that this teacher reads. A small gain is no tie
        out.append((g, c, torch.where(torch.isfinite(g), kl, torch.nan), same & torch.isfinite(g), weight, l, scale))
    g, c, i, tie, w, raw, r = (torch.stack([v[k] for v in out], 1).numpy() for k in range(7))
    f = torch.cat(seconds, 1).numpy() if seconds else np.zeros((n, 0))
    return [(g[k], c[k], i[k], tie[k], f[k], w[k], raw[k], r[k]) if np.isfinite(g[k]).any() else None for k in range(n)], (complete, gap), off


def _effects(f, valid, edges):
    """c(T) [N, 8], NaN unless every view inside T can occur and every source of T changes what is seen"""
    whole = graphs.coefficients(torch.nan_to_num(f))
    out = torch.full_like(whole, torch.nan)
    for t in range(1, MASKS):
        ok = torch.isfinite(f[:, [s for s in range(MASKS) if s & t == s]]).all(-1) & valid[:, t]
        for k, (m, s, after) in enumerate(EDGES):
            if after & ~t == 0:
                ok = ok & edges[:, k]
        out[ok, t] = whole[ok, t]
    return out
