"""What a source changed, as records that can be checked.

A record states what the model does with and without a recording. It names no cause: `limitations` says so in every record, and the realized gain
belongs to a later table that needs outcomes.
"""

import json
import math

import numpy as np
import torch

from . import common, history, registry
from .encoders import Mantis
from .evaluate import summary
from .heads import divergence
from .model import FULL
from .registry import KIND
from .views import EDGES, FACES

RANDOM = 32  # matched random deletions per example
LIMITS = ("change of this model's forecast, not a cause of damage", "accuracy can only be judged after the outcome is known")


def headline(task):
    """The number whose change is shown"""
    return dict(survival="restricted_mean", student="mean", status="p_abnormal", onset="rate_per_minute").get(task.head)


def _number(task, fit, p):
    v = summary(task, fit, p[None])
    return v[headline(task)] if headline(task) else v


def _change(a, b):
    return {k: a[k] - b[k] for k in a} if isinstance(a, dict) else None if None in (a, b) else a - b


def records(frozen, number, table_gap=None, lam=0.0):
    """One record per (task, fresh source) of a query. frozen: evaluate.Frozen. table_gap {(task, source): E[U] - E[I] on training assets}."""
    with common.labels.inference():
        frozen.compute([number])
        arrays, info = frozen._ready.pop(number)
    prefix, sight = frozen.timeline.prefix(number), frozen.timeline.sight(number)
    out, model, q = [], frozen.model, prefix.query
    base = dict(query_id=q.query_id, asset=q.asset.key, at=dict(value=q.exposure, unit=q.unit), scenario=prefix.intervention, model=frozen.digest)
    if info["evidence"] == 0:
        return [dict(base, status="abstained", reason="insufficient_evidence", limitations=list(LIMITS))]
    present = [m for m in range(3) if info["present"] >> m & 1]
    whole = info["present"]
    for name in model.fits:
        task, key = registry.task(name), f"p/{name}"
        if key not in arrays:
            continue
        fit, p = model.fits[name], torch.from_numpy(arrays[key])
        full = _number(task, fit, p[0])
        for m in present:
            events = [e for e in sight.fresh if e.source == m]
            rest = whole & ~(1 << m)
            row = dict(base, task=name, evidence=task.evidence, source=[e.modality for e in events], event_ids=[e.event_id for e in events], origin=[[e.exposure - e.duration, e.exposure] for e in events],
                       released=[e.released for e in events], forecast=full, given=[k for k in range(3) if rest >> k & 1], limitations=list(LIMITS))
            edge = EDGES.index((m, rest, whole))
            if not arrays["edge"][edge]:
                out.append(dict(row, status="abstained", reason=info["problem"] or "removing_it_changes_nothing_that_is_seen"))
                continue
            without = _number(task, fit, p[1 + rest])
            row |= dict(status="supported", concealed=without, change=_change(full, without), informativeness=float(divergence(task, fit, p[1 + whole], p[1 + rest], span=60.0)),
                        interval=[summary(task, fit, p[:1]).get(k) for k in ("q05", "q95")])
            if f"u/{name}/gain" in arrays:
                g = list(arrays[f"ask/{name}"]).index(0.0)
                u, v = float(arrays[f"u/{name}/gain"][g, edge]), float(math.exp(arrays[f"u/{name}/logvar"][g, edge]))
                row |= dict(predicted_gain=u, gain_variance=v)
                t, i = arrays.get(f"u/{name}/transfer"), arrays.get(f"u/{name}/inform")
                if t is not None:
                    row |= dict(transfer_sd=float(math.exp(0.5 * t[g, edge])), use=trust(u, float(i[g, edge]), float(math.exp(0.5 * t[g, edge])), lam))
                pair = arrays.get(f"u/{name}/interaction")
                if pair is not None:
                    row["depends_on"] = {str(n if m == a else a): float(pair[g, f]) for f, (a, n, s, *_) in enumerate(FACES) if m in (a, n) and s == 0 and whole >> a & 1 and whole >> n & 1}
            out.append(row)
    return out


def older(frozen, number, rng, limit=4):
    """Records of single older recordings: what the forecast loses if one of them had never been made while everything newer stays"""
    from . import evaluate, views
    sight, prefix, model = frozen.timeline.sight(number), frozen.timeline.prefix(number), frozen.model
    found = views.single_deletions(frozen.timeline, number, rng, limit)
    if not found:
        return []

    def params(i):
        t = history.Timeline(frozen.timeline.cohort, frozen.timeline.asset, i, frozen.timeline.derived, frozen.timeline.variants)
        with common.labels.inference(), torch.no_grad():
            p = model(frozen.study.pack([views.reveal(t, number, frozen.streaming)]).to(frozen.device), torch.tensor([[FULL]]), beta=frozen.beta).params
        return {k: evaluate.correct(registry.task(k), v, frozen.calibration.get(k, ()), frozen.model.fits[k])[0, 0].double().cpu() for k, v in p.items()}
    whole, out, q = params(frozen.timeline.intervention), [], prefix.query
    for e, i in found:
        less = params(i)
        for name, p in whole.items():
            t, fit = registry.task(name), model.fits[name]
            full, without = _number(t, fit, p), _number(t, fit, less[name])
            out.append(dict(query_id=q.query_id, asset=q.asset.key, at=dict(value=q.exposure, unit=q.unit), scenario=prefix.intervention, model=frozen.digest, status="supported", task=name, evidence=t.evidence,
                            source=[e.modality], event_ids=[e.event_id], origin=[[e.exposure - e.duration, e.exposure]], released=[e.released], age=sight.exposure - e.released, forecast=full, concealed=without,
                            change=_change(full, without), informativeness=float(divergence(t, fit, p, less[name], span=60.0)), limitations=[*LIMITS, "one older recording removed; newer ones may repeat what it showed"]))
    return out


def trust(gain, inform, sd, lam=0.0):
    """The three regimes of the amendment, from predicted utility and informativeness. A band of one transfer standard deviation counts as undecided."""
    u = gain - lam * sd
    if u < -sd:
        return "misleads_this_forecaster"
    if u + sd < inform:
        return "used_too_strongly"
    if u - sd > inform:
        return "used_too_weakly"
    return "in_line_with_its_own_expectation"


# localization: which part of a recording matters

def regions(payload, rng, size=0.125):
    """Candidate deletions of one native encoder: a span of a signal, a block of an image or one sentence of a clause; all of equal size within a kind"""
    if payload.kind == "signal":
        w = len(payload.starts)
        n, out = max(1, round(size * w)), []
        for s in range(0, w - n + 1, n):
            h = np.zeros((w, Mantis.GROUPS), bool)
            h[s:s + n] = True
            out.append((dict(windows=[s, s + n], start=float(payload.starts[s])), h))
        return out
    if payload.kind == "image":
        side, out = payload.valid.shape, []
        n = max(1, round(side[0] * math.sqrt(size)))
        for r in range(0, side[0] - n + 1, n):
            for c in range(0, side[1] - n + 1, n):
                h = np.zeros(side, bool)
                h[r:r + n, c:c + n] = True
                if payload.valid[h].any():
                    out.append((dict(rows=[r, r + n], columns=[c, c + n]), h))
        return out
    return []


def matched(payload, hidden, rng, draws=RANDOM):
    """Random deletions of the same number of visible places: circular shifts of the span, or blocks of the same shape elsewhere"""
    out, want = [], int((hidden & payload.valid).sum()) if payload.kind == "image" else int(hidden.sum())
    for _ in range(50 * draws):
        if len(out) == draws:
            break
        if payload.kind == "signal":
            h = np.roll(hidden, int(rng.integers(len(hidden))), 0)
        else:
            h = np.roll(np.roll(hidden, int(rng.integers(hidden.shape[0])), 0), int(rng.integers(hidden.shape[1])), 1)
        if (h & payload.valid).sum() == want if payload.kind == "image" else True:
            out.append(h)
    return out


def localize(frozen, number, event_id, names, rng, draws=RANDOM):
    """Deletes one region at a time before the encoder reads the recording, and compares each change with random deletions of equal size.
    names: a task or several; a deletion is read once and answers for all of them.

    Returns regions with the informativeness of what they hold (KL of the full forecast from the one without) and the share of random deletions that
    moved it as much. A region is uncertain if that share exceeds 0.05.
    """
    from . import views
    names, model = (names,) if isinstance(names, str) else tuple(names), frozen.model
    reveal = views.reveal(frozen.timeline, number)
    event = next(e for e in reveal.sight.events if e.event_id == event_id)
    payload = reveal.sight.prefix.payload(frozen.study.cohorts[event_id.split("/")[0]].payloads, event_id)
    found = regions(payload, rng)
    if not found:
        return []
    with common.labels.inference(), torch.no_grad():
        def run(hiddens):
            out = {n: [] for n in names}
            for h in hiddens:  # one packed batch per deletion: the same event cannot have two contents in one batch
                b = frozen.study.pack([reveal], hidden=None if h is None else {event_id: h}).to(frozen.device)
                params = model(b, torch.tensor([[FULL]])).params
                for n in names:
                    out[n].append(params[n][0].double().cpu())
            return {n: torch.cat(v) for n, v in out.items()}
        base, single = run([None]), run([h for _, h in found])
        random = run(matched(payload, found[0][1], rng, draws))
    out = []
    for n in names:
        task, fit, full = registry.task(n), model.fits[n], base[n]
        kl = lambda p: divergence(task, fit, full.expand(len(p), -1), p, span=60.0).numpy()
        noise, rows = kl(random[n]), []
        by_chance = expected_largest(noise, len(found))
        for (where, _), v, p in zip(found, kl(single[n]), single[n]):
            share = float((1 + (noise >= v).sum()) / (1 + len(noise)))
            rows.append(dict(event_id=event_id, modality=event.modality, kind=KIND[event.modality], where=where, informativeness=float(v), random_share=share, random=by_chance, uncertain=share > 0.05,
                             change=_change(_number(task, fit, full[0]), _number(task, fit, p)), task=n))
        out += sorted(rows, key=lambda r: -r["informativeness"])
    return out


def expected_largest(noise, k):
    """Mean of the largest of k values drawn without replacement from `noise`: what the top one of k regions reaches by chance"""
    x, n = np.sort(np.asarray(noise, float)), len(noise)
    k = min(k, n)
    return float(sum(math.comb(i, k - 1) * v for i, v in enumerate(x)) / math.comb(n, k))


def deletion_test(rows):
    """Do the regions named first matter more than random ones? Every recording is compared with the best of as many random deletions as it has regions,
    because the first of several is large by chance alone. Recordings are averaged within an asset.

    -> [dict(arm, task, modality, assets, top, random, improvement, low, high, better, uncertain, stable)]. stable: Spearman correlation of the ranking between seeds
    """
    from scipy.stats import spearmanr
    from .report import interval
    by, places = {}, {}
    for r in rows:
        by.setdefault((r["arm"], r["task"], r["modality"]), {}).setdefault((r["asset"], r["event_id"], r["seed"]), []).append(r)
    out = []
    for (arm, task, modality), events in sorted(by.items()):
        assets, seeds = {}, {}
        for (a, e, seed), v in events.items():
            top = max(r["informativeness"] for r in v)
            assets.setdefault(a, []).append((top, v[0]["random"], float(np.mean([r["uncertain"] for r in v]))))
            seeds.setdefault((a, e), []).append([r["informativeness"] for r in sorted(v, key=lambda r: json.dumps(r["where"], sort_keys=True))])
        m = {a: np.mean(v, 0) for a, v in assets.items()}
        rho = [spearmanr(x, y).statistic for v in seeds.values() for i, x in enumerate(v) for y in v[i + 1:] if len(x) > 2 and len(x) == len(y) and np.std(x) > 0 and np.std(y) > 0]
        out.append(dict(arm=arm, task=task, modality=modality, assets=len(m), top=float(np.mean([v[0] for v in m.values()])), random=float(np.mean([v[1] for v in m.values()])),
                        **interval({a: float(v[0] - v[1]) for a, v in m.items()}), uncertain=float(np.mean([v[2] for v in m.values()])), stable=float(np.mean(rho)) if rho else None))
    return out


def write(path, rows):
    common.write(path, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def schema():
    """JSON schema of an evidence record, shipped with the model card"""
    number, text = {"type": ["number", "null"]}, {"type": "string"}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "evidence record", "type": "object",
            "required": ["query_id", "asset", "at", "scenario", "model", "status", "limitations"],
            "properties": dict(arm=text, seed={"type": "integer"}, query_id=text, asset=text, at={"type": "object"}, scenario=text, model=text, status={"enum": ["supported", "abstained"]}, reason=text, task=text, evidence=text,
                               source={"type": "array", "items": text}, event_ids={"type": "array", "items": text}, origin={"type": "array"}, released={"type": "array", "items": number},
                               forecast={"type": ["number", "object", "null"]}, concealed={"type": ["number", "object", "null"]}, change={"type": ["number", "object", "null"]},
                               given={"type": "array", "items": {"type": "integer"}}, informativeness=number, interval={"type": "array", "items": number}, predicted_gain=number, gain_variance=number,
                               transfer_sd=number, use=text, age=number, depends_on={"type": "object"}, limitations={"type": "array", "items": text}), "additionalProperties": False}
