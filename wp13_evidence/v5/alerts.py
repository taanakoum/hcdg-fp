"""Alarms of a finished arm: false alarms, missed events and the delay of a warning, with a threshold that other machines fixed.

`watch` runs with the network and reads no label: the signals of the validation assets, look by look. `judge` runs in the scorer: it fixes the threshold of every signal on these assets so
that they keep the budget of false alarms (`detection.BUDGET` per cutting hour), and then reads every episode of the held-out assets once. The signals are the chance of an abnormal state
now, and the risk that an event has begun since the last verified reset. No data set of recordings has an annotated onset, so for them the answer is the reason, never a number.
"""

import numpy as np

from .. import common, detection, evaluate, registry, targets

HEADS = ("status", "onset")


def named(dataset, fits=None):
    """{status, onset: task} of a data set, those with an output if `fits` is given"""
    return {t.head: t for t in registry.tasks_of(dataset) if t.head in HEADS and (fits is None or t.name in fits)}


def watch(net, study, scope, seed, digest, config_digest, device="cpu", chunk=16):
    """{validation asset: {query, seconds, status, onset}}: logits of the whole reveal"""
    out = {}
    for a in study.validation:
        have = named(a.dataset, net.fits)
        if "onset" not in have:
            continue
        f, (ids, seconds) = evaluate.Frozen(net, study, scope, seed, digest, config_digest, a, None, device), detection.looks(study, a)
        with common.labels.inference():
            for i in range(0, len(ids), chunk):
                f.compute(range(i, min(i + chunk, len(ids))))
        out[a.key] = dict(query=ids, seconds=seconds, **{h: [float(f._ready[i][0][f"p/{t.name}"][0, 0]) for i in range(len(ids))] for h, t in have.items()})
    return dict(assets=out, digest=common.contracts.digest(out))


def held(sealed, tasks):
    """The same record of the sealed forecasts"""
    by = {}
    for p in sorted(sealed.predictions, key=lambda p: (p["asset"], p["exposure"])):
        x = sealed.arrays(p)
        if any(f"p/{t.name}" not in x for t in tasks.values()):
            continue
        r = by.setdefault(p["asset"], dict(query=[], seconds=[], **{h: [] for h in tasks}))
        r["query"].append(p["query_id"]), r["seconds"].append(p["exposure"] * registry.SECONDS.get(p["unit"], 1.0))
        for h, t in tasks.items():
            r[h].append(float(x[f"p/{t.name}"][0, 0]))
    return by


def judge(world, sealed, scope, watched, budget=detection.BUDGET):
    """One row per signal and held-out episode, and for a data set without an answer one row with the reason"""
    if common.contracts.digest(watched["assets"]) != watched["digest"]:
        raise common.contracts.ContractError(["the signals of the validation assets were changed"])
    out = []
    for d, c in world.cohorts.items():
        if not any(a.dataset == d for a in scope.predict):
            continue
        blank, tasks = lambda why: out.append(dict(dataset=d, status="unsupported", reason=why)), named(d)
        if "onset" not in tasks:
            blank(registry.reason(d, "onset"))
            continue
        judges = {a: r for a, r in watched["assets"].items() if a.split("/")[0] == d}
        tasks = {h: t for h, t in tasks.items() if all(h in r for r in judges.values())}
        tests = {a: r for a, r in held(sealed, tasks).items() if a.split("/")[0] == d}
        if not judges or not tests:
            blank("no_validation_asset_for_a_threshold" if tests else "no_forecast_of_a_held_out_asset")
            continue
        onset = tasks["onset"]
        labels, truth = targets.rows_of(c, scope, onset), c.outcomes(scope.predict).open(sealed, onset.kind, onset.definition)
        brackets = {a: [detection._bracket(labels.get(q)) for q in r["query"]] for a, r in judges.items()} | {a: [evaluate.bracket(truth.get(q)) for q in r["query"]] for a, r in tests.items()}
        for h in tasks:
            def cases(a, r):
                x = np.array(r[h], float)
                return detection.cases(r["seconds"], brackets[a], None if h == "onset" else 1 / (1 + np.exp(-x)), x if h == "onset" else None)
            before = [v for a, r in judges.items() for v in cases(a, r)]
            if not before:
                out.append(dict(dataset=d, signal=h, status="unsupported", reason="no_labelled_validation_episode"))
                continue
            found, *_ = detection.judge(before, [(a, v) for a, r in tests.items() for v in cases(a, r)], budget)
            out += [dict(dataset=d, signal=h, status="scored", validation_episodes=len(before), budget=budget, **r) for r in found]
    return out


def table(rows):
    """Per data set, signal and arm; below them the data sets without an answer"""
    scored, open_ = [r for r in rows if r["status"] == "scored"], {}
    for r in rows:
        if r["status"] != "scored":
            open_[r["dataset"], r.get("signal", ""), r["reason"]] = open_.get((r["dataset"], r.get("signal", ""), r["reason"]), 0) + 1
    return [dict(r, budget=detection.BUDGET, reason="") for r in detection.summarize(scored)] + [dict(dataset=d, signal=s, arm="", reason=why) for d, s, why in sorted(open_)]
