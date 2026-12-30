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


def load(config, rows, row, world, device):
    """(model, study, job, digest) of a finished arm"""
    job = _job(config, rows, row, world, device)
    model, scales, _, digest = train.load_model(job.folder / "checkpoint", dict(scope=job.scope.digest), device)
    return model, job.study(fitted=scales), job, digest


def scored_first(config, rows):
    """Diagnostics open the outcomes of held-out assets, so they never come before the sealed comparison"""
    score = next(r for r in rows if r.stage == "score")
    if common.manifests.get_status(Path(config.output) / score.output)["status"] != "SUCCEEDED":
        raise SystemExit("the campaign has to be scored first: diagnostics never come before the sealed comparison")
    return score


def detect(config, rows, world, args):
    from . import detection
    return detection.detect(config, rows, world, args)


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
    score = scored_first(config, rows)
    for row in _finished(config, rows, "gain"):
        if ARMS[row.candidate]["utility"] == "none":
            continue
        model, s, job, digest = load(config, rows, row, world, args.device)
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
    common.write(base / "switches.csv", tables.table(lines))
    print(base / "switches.csv")
    return lines


# explanations

def explain(config, rows, world, args):
    """Evidence records for a few queries of every held-out asset, and deletions of single regions where the task is named with --task"""
    base, written, deleted = Path(config.output) / config.name / f"explain-{config.digest[:8]}", 0, []
    for row in _finished(config, rows, "gain"):
        if ARMS[row.candidate]["utility"] not in ("v3", "field"):
            continue
        model, s, job, digest = load(config, rows, row, world, args.device)
        found, regions = [], []
        for a in job.scope.predict:
            f = evaluate.Frozen(model, s, job.scope, row.seed, digest, config.digest, a, None, args.device, calibration=job.correction())
            n = len(f.timeline.queries)
            picked = sorted({int(v) for v in np.linspace(0, n - 1, min(config.explain["queries"], n))})
            for k in picked:
                found += explanations.records(f, k, lam=model.config.lam)
                found += explanations.older(f, k, common.manifests.stream(row.seed, what="older recordings", asset=a.key, number=k), config.explain["older"])
            if args.task and args.task in model.fits and registry.task(args.task).covers(a.dataset):
                rng = common.manifests.stream(row.seed, what="matched deletions", asset=a.key)
                for e in f.timeline.sight(picked[-1]).fresh:
                    if e.modality != "text":
                        regions += [dict(r, arm=row.candidate, seed=row.seed, asset=a.key, query_id=f.timeline.queries[picked[-1]].query_id, task=args.task) for r in explanations.localize(f, picked[-1], e.event_id, args.task, rng, config.explain["random"])]
        folder = base / row.candidate / f"{row.run_id}"
        explanations.write(folder / "records.jsonl", found)
        if regions:
            explanations.write(folder / "regions.jsonl", regions)
            deleted += regions
        written += len(found)
    if deleted:
        from . import report as tables
        common.write(base / "deletions.csv", tables.table(explanations.deletion_test(deleted)))
    common.write(base / "schema.json", json.dumps(explanations.schema(), indent=1) + "\n")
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

    Support comes from the held-out assets of the fold, so it never touched the backbone. Probes read frozen embeddings (control: the same architecture without
    training); `transfer.tuned` adapts the whole model (controls: from scratch on the same support assets, and heads on a random backbone). The local part of the
    utility is tested in the same way if an arm with an evidence field exists. Every fold leaves its own file, so an interrupted stage goes on where it stopped.
    """
    base, t = Path(config.output) / config.name / f"transfer-{config.digest[:8]}", config.transfer
    todo = _finished(config, rows, "train")
    if args.shard:
        part, whole = (int(v) for v in args.shard.split("/"))
        todo = todo[part::whole]
    for row in todo:
        path = base / "folds" / f"{row.run_id}.jsonl"
        if not path.exists():
            common.write(path, "".join(json.dumps(r) + "\n" for r in _transfer(config, rows, row, world, args)))
    out = [json.loads(v) for p in sorted((base / "folds").glob("*.jsonl")) for v in p.read_text(encoding="utf-8").splitlines()]
    common.write(base / "few_shot.jsonl", "".join(json.dumps(r) + "\n" for r in out))
    from . import report as tables
    common.write(base / "summary.csv", tables.table(tables.transfers(out)))
    common.write(base / "unknown.csv", tables.table(tables.rejections(out)))
    if not args.shard:
        local = utility_transfer(config, rows, world, args)
        common.write(base / "utility.jsonl", "".join(json.dumps(r) + "\n" for r in local))
        common.write(base / "utility.csv", tables.table(tables.local_utility(local)))
    print(json.dumps(dict(few_shot=len(out), folds=len(todo), folder=str(base))))
    return base


def _transfer(config, rows, row, world, args):
    t, out = config.transfer, []
    methods = dict(prototypes=adaptation.Prototypes, linear=adaptation.LinearProbe)
    model, s, job, digest = load(config, rows, row, world, args.device)
    torch.manual_seed(common.manifests.stream_seed(row.seed, what="random features"))
    random = train.Model(model.config, model.fits, model.horizons).to(args.device).eval()
    for d in t["targets"] or world.cohorts:
        held, about = [a for a in job.scope.predict if a.dataset == d], dict(dataset=d, fold=row.scope["fold"], seed=row.seed, checkpoint=digest)
        if len(held) < 2:
            out.append(dict(about, status="unsupported", reason="fewer_than_two_target_assets"))
            continue
        drawn = adaptation.draws(held, row.seed, t["budgets"], t["draws"])
        X, R = adaptation.embed(model, s, held, args.device), adaptation.embed(random, s, held, args.device)
        for name, y in _classes(s, d, held).items():
            for features, source in ((X, "pretrained"), (R, "random")):
                out += [dict(r, **about, task=name, features=source) for r in adaptation.few_shot(features, y, drawn, {m: methods[m] for m in t["methods"]})]
                out += [dict(r, **about, task=name, features=source) for r in adaptation.unknowns(features, y, held, row.seed, t["draws"])]
        if t["tuned"]:
            out += [dict(r, **about) for r in adaptation.few_shot_tuned(model, s.fitted, s, drawn, t["tuned"], config.schedule("plain", t["epochs"]), row.seed, config.tasks, args.device, **config.batch)]
    return out


def utility_transfer(config, rows, world, args):
    """Does a little local evidence help to predict what a source is worth on a new asset? Labels: the teachers' cross-fitted gains; the student's own paired losses are not needed.

    One data set at a time is the target: its validation assets, or all of its assets where fewer than two of them validate (`target_seen`: the field was then fitted on them). The strength of
    the correction is learned over episodes on the training assets that are no target (`adaptation.learned`, with its limits) and reported beside the default strength.
    """
    out = []
    for row in _finished(config, rows, "gain"):
        if row.candidate != "field":
            continue
        model, s, job, _ = load(config, rows, row, world, args.device)
        data = adaptation.utility_data(model, s, job.table(model, s), [*s.validation, *s.training], row.seed, (0,), args.device)
        data = {a: v for a, v in data.items() if bool(torch.isfinite(v[1]).any())}  # an asset without a gain can neither teach nor judge
        domain = {a: (a.dataset, world.cohorts[a.dataset].device.get(a, "")) for a in data}
        for d in sorted({a.dataset for a in data}):
            judges, everyone = ([a for a in v if a in data and a.dataset == d] for v in (s.validation, s.scope.fit))
            target, about = sorted(judges if len(judges) > 1 else everyone, key=lambda a: a.key), dict(dataset=d, fold=row.scope["fold"], seed=row.seed)
            if len(target) < 2:
                out.append(dict(about, status="unsupported", reason="fewer_than_two_assets_with_a_gain"))
                continue
            adapter, how = adaptation.learned(data, s.training, target, domain, row.seed)
            for name, a in (("default", gains.LocalAdapter()), *([("learned", adapter)] if how["learned"] else [])):
                about |= dict(strength=name, value=float(a.log_strength.detach().exp()), target_seen=len(judges) < 2, episodes=how)
                out += [dict(r, **about) for r in adaptation.utility_transfer(a, data, target, row.seed, config.transfer["budgets"], config.transfer["draws"])]
    return out
