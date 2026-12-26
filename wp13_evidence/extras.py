"""Stages after the main comparison: ablations of a finished student, transfer with a few target assets, explanations and the report.

They read finished jobs and write below `<output>/<campaign>/`; none of them changes a model that was scored.
"""

import dataclasses
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from . import adaptation, common, evaluate, explanations, gains, jobs, registry, train
from .config import ARMS

SWITCHES = ("beta0", "shuffled_utility", "mean_utility")


def _finished(config, rows, stage):
    return [r for r in rows if r.stage == stage and common.manifests.get_status(Path(config.output) / r.output)["status"] == "SUCCEEDED"]


def _job(config, rows, row, world, device):
    return jobs.Job(config, rows, row, world, device)


def _load(config, rows, row, world, device):
    """(model, study, job, digest) of a finished arm"""
    job = _job(config, rows, row, world, device)
    model, scales, _, digest = train.load_model(job.folder / "checkpoint", dict(scope=job.scope.digest), device)
    return model, job.study(fitted=scales), job, digest


def report(config, rows, world, args):
    from . import report as tables
    out = tables.write(config, rows, config.output, Path(config.output) / config.name / f"report-{config.digest[:8]}")
    print(out)
    return out


# switches of a finished student: what does the router itself do?

def _override(kind, batch_seed):
    def replace(batch, model):
        p = model.plan(batch.dataset)
        with torch.no_grad():
            context = model.backbone(batch)
            q = model.queries(batch, context, p.asks)
            u = model.predict_utility(model.evidence(batch, context, q, p))
        if kind == "mean_utility":  # one number per task, horizon and edge for all queries: what is left of the utility without its input
            f = lambda v: None if v is None else v.mean(0, keepdim=True).expand_as(v)
        else:
            order = torch.from_numpy(common.manifests.stream(batch_seed, what="shuffled utility", first=batch.query_ids[0]).permutation(len(batch)))
            f = lambda v: None if v is None else v[order.to(v.device)]
        return gains.Predicted(**{k.name: f(getattr(u, k.name)) for k in dataclasses.fields(u)})
    return replace


def ablate(config, rows, world, args):
    """Seals and scores every routed student again with its router switched off, with utilities of other queries and with their mean.

    Regret of routing = loss as deployed minus loss with beta = 0, per asset.
    """
    base, out = Path(config.output) / config.name / f"ablate-{config.digest[:8]}", []
    score = next(r for r in rows if r.stage == "score")
    if common.manifests.get_status(Path(config.output) / score.output)["status"] != "SUCCEEDED":
        raise SystemExit("the campaign has to be scored first: ablations never come before the sealed comparison")
    for row in _finished(config, rows, "gain"):
        if ARMS[row.candidate]["utility"] == "none":
            continue
        model, s, job, digest = _load(config, rows, row, world, args.device)
        for kind in SWITCHES:
            new = dataclasses.replace(row, stage="ablate", budget=dict(row.budget, switch=kind), depends_on=(row.run_id,), output="")
            folder = base / new.run_id
            if not (folder / "seal").exists():
                found = []
                for a in job.scope.predict:
                    f = evaluate.Frozen(model, s, job.scope, row.seed, digest, config.digest, a, None, args.device, beta=0.0 if kind == "beta0" else None,
                                        override=None if kind == "beta0" else _override(kind, row.seed), calibration=job.correction())
                    found += evaluate.forecast_asset(f, kind, chunk=len(f.timeline.queries))
                common.seal(found, new, folder / "seal")
            for name, r in jobs.score_seal(world, common.artifacts.open_seal(folder / "seal"), folder / "seal", job.scope).items():
                out.append(dict(r, task=name, arm=row.candidate, switch=kind, seed=row.seed, fold=row.scope["fold"]))
    from . import report as tables
    whole, by = tables.collect(Path(config.output) / score.output), defaultdict(list)
    for r in out:
        by[r["task"], r["arm"], r["switch"]].append(r)
    lines = []
    for (task, arm, switch), parts in sorted(by.items()):
        merged = evaluate.merge(parts) if parts[0]["rows"] else tables._episodes(parts)
        c = evaluate.compare(merged, whole[task, arm, "natural"])
        lines.append(dict(task=task, arm=arm, switch=switch, improvement=c["improvement"], low=c["interval"][0], high=c["interval"][1], better=c["improved"], assets=c["assets"]))
    common.manifests.write_atomic(base / "switches.csv", tables.table(lines))
    print(base / "switches.csv")
    return lines


# explanations

def explain(config, rows, world, args):
    """Evidence records for a few queries of every held-out asset, and deletions of single regions where the task is named with --task"""
    base, written = Path(config.output) / config.name / f"explain-{config.digest[:8]}", 0
    for row in _finished(config, rows, "gain"):
        if ARMS[row.candidate]["utility"] not in ("v3", "field"):
            continue
        model, s, job, digest = _load(config, rows, row, world, args.device)
        found, regions = [], []
        for a in job.scope.predict:
            f = evaluate.Frozen(model, s, job.scope, row.seed, digest, config.digest, a, None, args.device, calibration=job.correction())
            n = len(f.timeline.queries)
            picked = sorted({int(v) for v in np.linspace(0, n - 1, min(config.explain["queries"], n))})
            for k in picked:
                found += explanations.records(f, k, lam=model.config.lam)
            if args.task and args.task in model.fits and registry.task(args.task).covers(a.dataset):
                rng = common.manifests.stream(row.seed, what="matched deletions", asset=a.key)
                for e in f.timeline.sight(picked[-1]).fresh:
                    if e.modality != "text":
                        regions += [dict(r, query_id=f.timeline.queries[picked[-1]].query_id, task=args.task) for r in explanations.localize(f, picked[-1], e.event_id, args.task, rng, config.explain["random"])]
        folder = base / row.candidate / f"{row.run_id}"
        explanations.write(folder / "records.jsonl", found)
        if regions:
            explanations.write(folder / "regions.jsonl", regions)
        written += len(found)
    common.manifests.write_atomic(base / "schema.json", json.dumps(explanations.schema(), indent=1) + "\n")
    print(json.dumps(dict(records=written, folder=str(base))))
    return base


# transfer

def _classes(study, dataset, assets):
    """{task: {asset: {query ID: class}}} for tasks with classes; a combination of coexisting faults is its own class. Reads labels: only for the target's
    own protocol, where support and evaluation assets are both named before anything is fitted."""
    out = {}
    for t in registry.tasks_of(dataset):
        if t.head in ("categorical", "multilabel", "ordinal", "status"):
            y = defaultdict(dict)
            for o in study.cohorts[dataset].labels().outcomes(common.splits.FitScope("transfer", tuple(assets), ()), t.kind, t.definition):
                if o.status == "observed":
                    y[o.asset][o.query_id] = int(o.value)
            out[t.name] = dict(y)
    return out


def transfer(config, rows, world, args):
    """The backbone of every fold on assets it never saw, with 0 to 8 labelled target assets.

    Support comes from the held-out assets of the fold, so it never touched the backbone. Controls: the same architecture without training. The local
    part of the utility is tested in the same draws if an arm with an evidence field exists.
    """
    base, t = Path(config.output) / config.name / f"transfer-{config.digest[:8]}", config.transfer
    methods = dict(prototypes=adaptation.Prototypes, linear=adaptation.LinearProbe)
    out = []
    for row in _finished(config, rows, "train"):
        model, s, job, digest = _load(config, rows, row, world, args.device)
        torch.manual_seed(common.manifests.stream_seed(row.seed, what="random features"))
        random = train.Model(model.config, model.fits, model.horizons).to(args.device).eval()
        for d in t["targets"] or world.cohorts:
            held = [a for a in job.scope.predict if a.dataset == d]
            if len(held) < 2:
                out.append(dict(dataset=d, fold=row.scope["fold"], seed=row.seed, status="unsupported", reason="fewer_than_two_target_assets"))
                continue
            order = common.manifests.stream(row.seed, what="target evaluation", dataset=d).permutation(len(held))
            evaluation = [held[int(i)] for i in order[:max(1, len(held) // 2)]]
            X, R = adaptation.embed(model, s, held, args.device), adaptation.embed(random, s, held, args.device)
            for name, y in _classes(s, d, held).items():
                for features, source in ((X, "pretrained"), (R, "random")):
                    for r in adaptation.few_shot(features, y, held, evaluation, row.seed, {m: methods[m] for m in t["methods"]}, t["budgets"], t["draws"]):
                        out.append(dict(r, dataset=d, task=name, features=source, fold=row.scope["fold"], seed=row.seed, checkpoint=digest))
    common.manifests.write_atomic(base / "few_shot.jsonl", "".join(json.dumps(r) + "\n" for r in out))
    local = utility_transfer(config, rows, world, args)
    common.manifests.write_atomic(base / "utility.jsonl", "".join(json.dumps(r) + "\n" for r in local))
    print(json.dumps(dict(few_shot=len(out), utility=len(local), folder=str(base))))
    return base


def utility_transfer(config, rows, world, args):
    """Does a little local evidence help to predict what a source is worth on a new asset? Labels: the student's own paired losses are not needed; the
    teachers' gains of the training assets fit the strength of the adapter, the target's gains come from the sealed teacher of its fold."""
    out = []
    for row in _finished(config, rows, "gain"):
        if row.candidate != "field":
            continue
        model, s, job, _ = _load(config, rows, row, world, args.device)
        table = job.table(model, s)
        fitted_on, judges = list(s.training), list(s.validation)
        data = adaptation.utility_data(model, s, table, judges or fitted_on, row.seed, (0,), args.device)
        domains = {a: world.cohorts[a.dataset].device.get(a, a.dataset) for a in data}
        if len(data) < 2:
            out.append(dict(fold=row.scope["fold"], seed=row.seed, status="unsupported", reason="fewer_than_two_assets_outside_the_field"))
            continue
        adapter = gains.LocalAdapter()
        evaluation = sorted(data, key=lambda a: a.key)[: max(1, len(data) // 2)]
        for r in adaptation.utility_transfer(adapter, data, sorted(data, key=lambda a: a.key), evaluation, row.seed, config.transfer["budgets"], config.transfer["draws"]):
            out.append(dict(r, fold=row.scope["fold"], seed=row.seed, domains=sorted(set(domains.values()))))
    return out
