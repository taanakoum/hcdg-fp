"""Alarms: when does a warning signal of a running machine cross a threshold that was fixed on other machines?

Signals, each read at a query and from the past of that query alone:
    status     probability that the state is abnormal now
    onset      risk that the abnormal state has begun since the last verified reset, from the hazards of the looks before
    surprise   control that knows no fault: how badly the pretrained network foretold what just arrived, in standard deviations of normal recordings

The threshold keeps the false alarms of the validation assets within one per ten cutting hours. A delay is claimed only where an onset interval was
annotated independently; it is an interval as well, and a negative end means that the alarm may have come before the onset.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import common, evaluate, pretrain, registry, scores, train
from .targets import CENSORED, INTERVAL, OBSERVED

BUDGET = 0.1  # false alarms per cutting hour


def onset_risk(z, seconds, start):
    """[n] risk since look `start`: the hazard of a look counts from the next one on. z, seconds [n] of one episode's asset"""
    t = torch.as_tensor(np.asarray(seconds, float)[start:])
    A = scores.onset_log_survival(torch.as_tensor(np.asarray(z, float)[start:-1]), t.diff())
    return np.concatenate([np.full(start, np.nan), -np.expm1(A.numpy())])


def separation(times, values, onset):
    """Probability that a look after the onset interval has a higher signal than one before it (ties count half); None if one side is empty. Needs no threshold."""
    v, t = np.asarray(values, float), np.asarray(times, float)
    if onset is None:
        return None
    a, b = v[(t >= onset[1] - 1e-6) & np.isfinite(v)], v[(t <= onset[0] + 1e-6) & np.isfinite(v)]
    return float(((a[:, None] > b) + 0.5 * (a[:, None] == b)).mean()) if len(a) and len(b) else None


# the control that knows no fault

class Surprise:
    """Residual of the next-event prediction, standardized per modality with recordings of verified normal looks of the training assets"""

    def __init__(self, net, study, normal, device="cpu"):
        """normal {asset: set of query numbers verified normal}"""
        self.net, self.study, self.device = net.eval(), study, device
        found = defaultdict(list)
        for a, looks in normal.items():
            for number, modality, value in self.raw(a):
                if number in looks:
                    found[modality].append(value)
        self.scale = {m: (float(np.mean(v)), max(float(np.std(v)), 1e-6)) for m, v in found.items() if len(v) > 1}

    def raw(self, asset):
        """[(query number at which it arrived, modality, 1 - cosine)]. One pass over the whole history: every residual uses earlier groups only."""
        t = self.study.timeline(asset)
        last = self.study.reveals(asset, [len(t.queries) - 1])
        batch = self.study.pack(last).to(self.device)
        at = {e.event_id: e.group for e in last[0].sight.events}
        return [(at[ids[0]], int(m), float(v)) for ids, m, v in zip(batch.event_ids, batch.ev_modality.tolist(), pretrain.surprise(self.net, batch).tolist()) if ids and math.isfinite(v)]

    def __call__(self, asset):
        """[n]: the largest standardized residual among what arrived at each query; NaN where nothing arrived that could be foretold"""
        out = np.full(len(self.study.timeline(asset).queries), np.nan)
        for number, m, v in self.raw(asset):
            if m in self.scale:
                z = (v - self.scale[m][0]) / self.scale[m][1]
                out[number] = z if math.isnan(out[number]) else max(out[number], z)
        return out


def load_pretext(world, folder, scope, seed, device="cpu"):
    blobs, *_ = common.artifacts.load_checkpoint(folder / "checkpoint", dict(scope=scope))
    net = pretrain.Pretext(world.backbone(seed), terms=tuple(world.config.pretrain["terms"]))
    net.load_state_dict(train.undump(blobs["pretext.pt"]))
    return net.to(device)


# looks of one asset

def looks(study, asset):
    q = study.timeline(asset).queries
    return [v.query_id for v in q], [v.exposure * registry.SECONDS.get(v.unit, 1.0) for v in q]


def _bracket(row):
    """Bracket of a scoped training label (asset, code, value, lower, upper)"""
    if row is not None and row[1] == OBSERVED and row[2] > 0:
        return row[2], row[2]
    return None if row is None or row[1] not in (INTERVAL, CENSORED) else (row[3], math.inf if row[1] == CENSORED else row[4])


def cases(times, brackets, values, risk=None):
    """One case per episode: (looks since its start, signal, onset interval or None). risk: hazard logits, for the signal that starts again at every reset"""
    out = []
    for i, e in enumerate(evaluate.episodes(times, brackets)):
        origin, k = 0.0 if i == 0 else times[e["start"]], slice(e["start"], e["end"])
        v = values if risk is None else onset_risk(risk[:e["end"]], times[:e["end"]], e["start"])
        out.append((np.asarray(times[k]) - origin, np.asarray(v, float)[k], None if math.isinf(e["upper"]) else (e["lower"] - origin, e["upper"] - origin)))
    return out


def judge(validation, tests, budget=BUDGET):
    """Threshold from the validation episodes, then every test episode once. validation [case], tests [(asset, case)] -> (rows, validation curve, test curve)"""
    c, curve = evaluate.threshold_for(validation, budget)
    rows = []
    for a, (t, v, onset) in tests:
        r = evaluate.alarms(t, v, c, onset)
        low, high = r["delay"] or (None, None)
        rows.append(dict(asset=a, threshold=c, alarm=r["alarm"], false=r["false"], missed=r["missed"], delay_low=low, delay_high=high, perhaps_early=bool(low is not None and low < 0 < high),
                         normal_hours=(t[-1] if onset is None else min(t[-1], onset[0])) / 3600, onset=onset is not None, separation=separation(t, v, onset)))
    return rows, curve, evaluate.threshold_for([v for _, v in tests], budget)[1]


def summarize(rows):
    """Per signal and arm: assets with equal weight, their episodes and seeds first; false alarms per observed normal hour"""
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"], r["signal"], r["arm"]].append(r)
    out = []
    for (d, s, arm), v in sorted(by.items()):
        assets = defaultdict(list)
        for r in v:
            assets[r["asset"]].append(r)

        def mean(name, use=lambda r: True):
            x = [np.mean([float(r[name]) for r in rs if use(r) and r[name] is not None]) for rs in assets.values() if any(use(r) and r[name] is not None for r in rs)]
            return float(np.mean(x)) if x else None
        hours = sum(r["normal_hours"] for r in v)
        out.append(dict(dataset=d, signal=s, arm=arm, assets=len(assets), false_per_hour=sum(r["false"] for r in v) / hours if hours else None, normal_hours=hours,
                        missed=mean("missed", lambda r: r["onset"]), delay_low=mean("delay_low"), delay_high=mean("delay_high"), separation=mean("separation")))
    return out


def detect(config, rows, world, args):
    """Alarms of every finished arm and of the surprise control on the held-out assets. Runs after scoring: nothing here chooses a model."""
    from . import extras, report
    base, out, curves = Path(config.output) / config.name / f"detect-{config.digest[:8]}", [], []
    extras.scored_first(config, rows)
    finished = {r.run_id: r for r in rows if common.manifests.get_status(Path(config.output) / r.output)["status"] == "SUCCEEDED"}
    for d, cohort in world.cohorts.items():
        named = {t.head: t for t in registry.tasks_of(d) if t.head in ("status", "onset")}
        if "onset" not in named:  # a recording can still be judged as a snapshot: that is the log score of its status; a delay is never claimed
            out.append(dict(dataset=d, status="unsupported", reason=registry.reason(d, "onset")))
            continue
        done = set()
        for row in (r for r in finished.values() if r.stage == "predict" and r.scenario == "natural" and r.depends_on):
            arm = finished[row.depends_on[0]]
            model, s, job, digest = extras.load(config, rows, arm, world, args.device)
            held, judges, labels = [a for a in job.scope.predict if a.dataset == d], [a for a in s.validation if a.dataset == d], s.supervision.rows.get(named["onset"].name, {})
            where = dict(dataset=d, seed=row.seed, fold=row.scope["fold"])
            if not held or not judges:
                out.append(dict(where, arm=row.candidate, status="unsupported", reason="no_validation_asset_for_a_threshold" if held else "no_held_out_asset"))
                continue
            sealed = common.artifacts.open_seal(Path(config.output) / row.output / "seal")
            truth = cohort.outcomes(job.scope.predict).open(sealed, named["onset"].kind, named["onset"].definition)
            by, kept = {a: looks(s, a) for a in held + judges}, {p["query_id"]: sealed.arrays(p) for p in sealed.predictions}
            brackets = {a: [evaluate.bracket(truth.get(q)) for q in by[a][0]] if a in held else [_bracket(labels.get(q)) for q in by[a][0]] for a in by}
            for a in judges:
                f = evaluate.Frozen(model, s, job.scope, row.seed, digest, config.digest, a, None, args.device, calibration=job.correction())
                with common.labels.inference():
                    f.compute(range(len(f.timeline.queries)))
                kept |= {q: f._ready[i][0] for i, q in enumerate(by[a][0])}

            def judged(signal, arm, make):
                part = {a: make(a) for a in by}
                if not any(part[a] for a in judges):
                    out.append(dict(where, arm=arm, signal=signal, status="unsupported", reason="no_labelled_validation_episode"))
                    return
                found, curve, test = judge([c for a in judges for c in part[a]], [(a.key, c) for a in held for c in part[a]])
                out.extend(dict(where, arm=arm, signal=signal, status="scored", **r) for r in found)
                finite = lambda points: [{k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in p.items()} for p in points]  # threshold null: never an alarm
                curves.append(dict(where, arm=arm, signal=signal, validation=finite(curve), test=finite(test)))
            logit = lambda a, head: [float(kept[q][f"p/{named[head].name}"][0, 0]) for q in by[a][0]]
            if "status" in named and named["status"].name in model.fits:
                judged("status", row.candidate, lambda a: cases(by[a][1], brackets[a], 1 / (1 + np.exp(-np.array(logit(a, "status"))))))
            if named["onset"].name in model.fits:
                judged("onset", row.candidate, lambda a: cases(by[a][1], brackets[a], None, logit(a, "onset")))
            source = next((r for r in finished.values() if r.stage == "pretrain" and not r.candidate and r.seed == row.seed and r.scope == row.scope), None)
            if source and (row.seed, row.scope["fold"]) not in done:
                done.add((row.seed, row.scope["fold"]))
                normal = {a: {i for i, q in enumerate(looks(s, a)[0]) if labels.get(q) is not None} for a in s.training if a.dataset == d}
                score = Surprise(load_pretext(world, Path(config.output) / source.output, job.scope.digest, row.seed, args.device), s, normal, args.device)
                judged("surprise", "surprise", lambda a: cases(by[a][1], brackets[a], score(a)))
    scored = [r for r in out if r["status"] == "scored"]
    common.write(base / "alarms.csv", report.table(out))
    common.write(base / "summary.csv", report.table(summarize(scored)))
    common.write(base / "curves.jsonl", "".join(json.dumps(c, allow_nan=False) + "\n" for c in curves))
    print(json.dumps(dict(episodes=len(scored), unsupported=len(out) - len(scored), folder=str(base))))
    return base
