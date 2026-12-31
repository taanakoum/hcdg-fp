"""Frozen teachers and the labels made from them.

A teacher is a plain model that never saw the assets it forecasts: not in pretraining, scales, stopping or heads. It forecasts all eight views of every
query of them. These forecasts are sealed as a shard before a label is read; the join comes later and in another function.
"""

import dataclasses
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import common, registry
from .gains import contrasts
from .heads import divergence, losses
from .study import replay_of
from .targets import NONE, TaskFit
from .views import EDGES, FACES, MASKS


def folds(scope, held=1, groups=None):
    """Scopes that leave out every part of the training assets once (held=1), or every pair of parts once (held=2). A part is one asset; with `groups`
    it is every groups-th asset of each data set. Pairs give each asset several teachers with different training populations; the spread of their gains
    is the transfer variance."""
    if groups is None:
        parts = [(a,) for a in scope.fit]
    else:
        by = defaultdict(list)
        for a in scope.fit:
            by[a.dataset].append(a)
        parts = [p for g in range(groups) if (p := tuple(a for v in by.values() for a in v[g::groups]))]
    if held not in (1, 2) or len(parts) < held + 1:
        raise ValueError("teachers leave out one part of at least two, or two of at least three")
    out = [(p,) for p in parts] if held == 1 else [(parts[i], parts[j]) for i in range(len(parts)) for j in range(i + 1, len(parts))]
    out = [tuple(a for a in scope.fit if any(a in p for p in part)) for part in out]
    return [common.splits.FitScope("nested", tuple(a for a in scope.fit if a not in part), part, (*scope.predict, *scope.sealed), scope.fold) for part in out]


def forecast(model, study, asset, seed, replays=(0,), numbers=None, device="cpu", chunk=16, beta=None, override=None, modify=None):
    """Parameters of all eight views of every query of one asset: {task: [N, 8, D]} with validity, for each replay. Reads no label."""
    out, masks = [], torch.arange(MASKS)
    model.eval()
    with torch.no_grad(), common.labels.inference():
        for r in replays:
            replay = replay_of(study.cohorts[asset.dataset], asset, seed, r)
            if modify is not None:
                replay = modify(replay)
            reveals = study.reveals(asset, numbers, replay)
            parts = defaultdict(list)
            for i in range(0, len(reveals), chunk):
                b = study.pack(reveals[i:i + chunk]).to(device)
                y = model(b, masks.expand(len(b), -1), beta=beta, override=override)
                for k, v in y.params.items():
                    parts["params/" + k].append(v.double().cpu().numpy())
                for k in ("mask_valid", "edge_valid", "face_valid"):
                    parts[k].append(getattr(b, k).cpu().numpy())
                parts["query"] += b.query_ids
            out.append(dict({k: v if k == "query" else np.concatenate(v) for k, v in parts.items()}, asset=asset.key, replay=r, scenario=replay[0]))
    return out


# shards

def write_shard(folder, forecasts, about, fits):
    """about: parent scope, excluded assets, checkpoint digest, seed, code. Written once; its digest covers the numbers and what they belong to."""
    folder = Path(folder)
    if folder.exists():
        raise PermissionError(f"{folder} exists; a teacher shard is never replaced")
    part = folder.with_name(folder.name + ".part")
    part.mkdir(parents=True, exist_ok=True)
    arrays, rows = {}, []
    for i, f in enumerate(forecasts):
        arrays |= {f"{i}/{k}": v for k, v in f.items() if isinstance(v, np.ndarray)}
        rows.append(dict(asset=f["asset"], query=f["query"], replay=f["replay"], scenario=f["scenario"]))
    np.savez_compressed(part / "forecasts.npz", **arrays)
    body = dict(about=about, rows=rows, fits={k: dataclasses.asdict(v) for k, v in fits.items()}, boundary="fresh release group", forecasts=common.manifests.file_digest(part / "forecasts.npz"))
    body = json.loads(json.dumps(body, allow_nan=False))
    common.write(part / "about.json", json.dumps(dict(body, digest=common.contracts.digest(body)), indent=1))
    part.rename(folder)
    return folder


def read_shard(folder):
    folder = Path(folder)
    head = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in head.items() if k != "digest"}
    if common.contracts.digest(body) != head["digest"] or common.manifests.file_digest(folder / "forecasts.npz") != head["forecasts"]:
        raise common.contracts.ContractError([f"{folder} was changed after it was written"])
    z = np.load(folder / "forecasts.npz")
    head["fits"] = {k: TaskFit(**dict(v, counts=tuple(v["counts"]), horizon_reference={float(h): x for h, x in v["horizon_reference"].items()})) for k, v in head["fits"].items()}
    head["rows"] = [dict(r, **{k.split("/", 1)[1]: z[k] for k in z.files if k.split("/", 1)[0] == str(i)}) for i, r in enumerate(head["rows"])]
    return head


# labels

@dataclass
class Row:
    """Labels of one query under one replay, averaged over its teachers. gain, inform, spread [G, 12]; pair [G, 6]; NaN where invalid."""
    gain: np.ndarray
    pair: np.ndarray
    inform: np.ndarray
    spread: np.ndarray
    df: int
    asset: str = ""  # whose recording this is; an ID does not say it in the same way for every data set


def owner(row):
    """The asset of a row of labels. Rows that did not name theirs would count as one asset together, and the equal weight of assets would be gone without a word"""
    if not row.asset:
        raise ValueError("a row of labels does not name its asset")
    return row.asset


@dataclass
class GainTable:
    """{data set: gain asks}, {(query ID, replay): Row}"""
    asks: dict
    rows: dict
    log: dict

    def batch(self, dataset, query_ids, replays, device="cpu"):
        """gain, pair, inform, spread as tensors [Q, G, .] and the degrees of freedom of the spread"""
        g = len(self.asks[dataset])
        empty = Row(np.full((g, len(EDGES)), np.nan), np.full((g, len(FACES)), np.nan), np.full((g, len(EDGES)), np.nan), np.full((g, len(EDGES)), np.nan), 0)
        r = [self.rows.get((q, k), empty) for q, k in zip(query_ids, replays)]
        t = lambda name: torch.from_numpy(np.stack([getattr(v, name) for v in r])).to(device)
        return t("gain"), t("pair"), t("inform"), t("spread"), max([v.df for v in r], default=0)

    def means(self):
        """{data set: [G, 12]} mean gain of what really happened, every asset with the same weight: the best guess of somebody who sees no recording. NaN without a label."""
        by, out = defaultdict(lambda: defaultdict(list)), {}
        for (q, replay), r in self.rows.items():
            if replay == 0:
                by[q.split("/")[0]][owner(r)].append(r.gain)
        mean = lambda x: np.nansum(x, 0) / np.where(np.isfinite(x).any(0), np.isfinite(x).sum(0), np.nan)
        for d, assets in by.items():
            out[d] = mean(np.stack([mean(np.stack(v)) for _, v in sorted(assets.items())]))
        return out

    def shuffled(self, seed):
        """Control: labels permuted among the queries of a data set, task and horizon. Validity patterns move with them."""
        out, by = {}, defaultdict(list)
        for k in sorted(self.rows):
            by[k[0].split("/")[0]].append(k)
        for d, keys in by.items():
            g = self.rows[keys[0]].gain.shape[0]
            new = {k: Row(*(getattr(self.rows[k], n).copy() for n in ("gain", "pair", "inform", "spread")), self.rows[k].df, self.rows[k].asset) for k in keys}
            for j in range(g):
                order = common.manifests.stream(seed, what="shuffled gains", dataset=d, ask=j).permutation(len(keys))
                for k, o in zip(keys, order):
                    for n in ("gain", "pair", "inform", "spread"):
                        getattr(new[k], n)[j] = getattr(self.rows[keys[o]], n)[j]
            out |= new
        return GainTable(self.asks, out, dict(self.log, shuffled=True))


def score_views(task, fit, params, target, horizon=None):
    """Loss [N, 8] of stored parameters"""
    return losses(task, fit, torch.as_tensor(params), target, horizon)


def join(shards, supervision, asks, reference, expected=None):
    """Forecasts of the teachers + labels of the parent scope -> GainTable.

    asks: {data set: gain asks of the student's plan}; reference: {task: TaskFit of the parent}: one positive scale per task for both arms.
    expected: {"parent": digest of the parent scope}. A forecast of an asset that its teacher was trained on is refused, and so is a duplicate.
    """
    found, seen, whose, log = defaultdict(list), set(), {}, dict(shards=len(shards), invalid_edges=0, valid_edges=0)
    for s in shards:
        about = s["about"]
        if expected and about["parent"] != expected["parent"]:
            raise common.contracts.ContractError([f"a shard of parent {about['parent'][:12]} cannot supervise {expected['parent'][:12]}"])
        if set(about["excluded"]) & set(about["fit"]):
            raise common.contracts.ContractError(["a teacher labels an asset that it was trained on"])
        for row in s["rows"]:
            asset = row["asset"]
            if asset not in about["excluded"]:
                raise common.contracts.ContractError([f"{asset} was not held out from the teacher that forecasts it"])
            key = (about["checkpoint"], asset, row["replay"])
            if key in seen:
                raise common.contracts.ContractError([f"two shards hold the same forecast {key}"])
            seen.add(key)
            dataset = asset.split("/")[0]
            y = supervision.batch(row["query"])
            edges, faces = torch.from_numpy(row["edge_valid"]), torch.from_numpy(row["face_valid"])
            gain, pair, inform = ([] for _ in range(3))
            for a in asks[dataset]:
                t, name = registry.task(a.task), "params/" + a.task
                h = a.horizon if a.type == "risk" else None
                scale = None if a.task not in reference else reference[a.task].reference if h is None else reference[a.task].horizon_reference.get(h)
                if name not in row or a.task not in y or scale is None:
                    n = len(row["query"])
                    gain.append(torch.full((n, 12), torch.nan)), pair.append(torch.full((n, 6), torch.nan)), inform.append(torch.full((n, 12), torch.nan))
                    continue
                fit, p = s["fits"][a.task], torch.from_numpy(row[name])
                g, i = contrasts(score_views(t, fit, p, y[a.task], h), scale, edges, faces)
                before, after = (torch.tensor(v) for v in list(zip(*EDGES))[1:])
                span = y[a.task].span[:, None].expand(-1, 12)
                kl = divergence(t, fit, p[:, after], p[:, before], h, span) / scale
                gain.append(g), pair.append(i), inform.append(torch.where(torch.isfinite(g), kl, torch.nan))
            gain, pair, inform = (torch.stack([v.double() for v in x], 1).numpy() for x in (gain, pair, inform))
            log["valid_edges"], log["invalid_edges"] = log["valid_edges"] + int(edges.sum()), log["invalid_edges"] + int((~edges).sum())
            for n, q in enumerate(row["query"]):
                if np.isfinite(gain[n]).any():
                    found[q, row["replay"]].append((gain[n], pair[n], inform[n]))
                    whose[q] = asset
    rows = {}
    for k, v in found.items():
        g, p, i = (np.stack(x) for x in zip(*v))
        df = len(v) - 1
        rows[k] = Row(g.mean(0), p.mean(0), i.mean(0), g.var(0, ddof=1) if df else np.full_like(g[0], np.nan), df, whose[k[0]])
    return GainTable({d: tuple(a) for d, a in asks.items()}, rows, dict(log, labelled=len(rows), teachers={k: len(v) for k, v in found.items()} and max(len(v) for v in found.values())))


def covered(table, supervision, training):
    """{data set: {assets, queries}} with a gain label. An empty table looks like a full one to every later stage, so a training asset whose outcomes are known and about which no
    teacher said anything stops the campaign here. For the tables of V3 and of V5."""
    told, out = defaultdict(set), defaultdict(lambda: dict(assets=0, queries=0))
    for (q, _), r in table.rows.items():
        if np.isfinite(r.gain).any():
            told[owner(r)].add(q)
    wanted = {r[0].key for rows in supervision.rows.values() for r in rows.values() if r[1] != NONE} & {a.key for a in training}
    lost = sorted(wanted - set(told))
    if lost:
        raise common.contracts.ContractError([f"no gain label for {len(lost)} of {len(wanted)} training assets with outcomes: {', '.join(lost[:6])}"])
    for a in sorted(wanted):
        d = out[a.split("/")[0]]
        d["assets"], d["queries"] = d["assets"] + 1, d["queries"] + len(told[a])
    return dict(out)
