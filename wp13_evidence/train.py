"""The supervised stages of one fit, in their order:

    plain    queries, decoder and heads by the task losses, under the scenario mix and simulated masks. This is the teacher's architecture as well
    gain     the utility network on the features of the frozen plain model, against labels from teachers that never saw the asset
    refine   decoder and heads again, now routed by the frozen utility. A control trains its utility network here by the task loss instead
    joint    everything together, the labels of the frozen teachers replayed (separate comparison)
"""

import dataclasses
import io

import numpy as np
import torch

from . import common, history, optim, registry
from .gains import utility_loss
from .model import Model, ModelConfig, subset
from .packing import FitTransform
from .study import Sampler, Tally, ledger, microbatches, replay_of, supervised_loss
from .targets import TaskFit

GRID = dict(survival=(120.0, 300.0, 600.0, 1200.0, 2400.0))  # horizons in seconds on which the evidence field learns; V3 has the reported ones


def horizons_of(fits, continuous):
    """{survival task: horizons}. The grid is cut where no training query has a known status any more."""
    out = {}
    for name, fit in fits.items():
        t = registry.task(name)
        if t.head == "survival":
            grid = [h * t.width / 60 for h in GRID["survival"]] if continuous else list(t.horizons)
            out[name] = tuple(sorted({h for h in (*grid, *t.horizons) if h < fit.bins * t.width}))
    return out


# parts of a model

def freeze(net, trained):
    """Only `trained` modules learn. Returns them as a list."""
    net.requires_grad_(False)
    for m in trained:
        m.requires_grad_(True)
    return list(trained)


def load_backbone(model, state):
    """A pretrained backbone. Every tensor must fit; nothing is skipped quietly."""
    model.backbone.load_state_dict(state, strict=True)


def _scenarios(study, draws, rng, mix):
    return [history.draw(study.cohorts[a.dataset], a, rng, mix) for a, _ in draws]


def _ids(study, draws):
    return [(a, [study.timeline(a).queries[k].query_id for k in numbers]) for a, numbers in draws]


def _weights(study, draws, known=None):
    s = study.supervision
    known = known or (lambda t, q: q in s.rows[t.name])
    return ledger(_ids(study, draws), s.tasks, known)


def validation(model, study, device, tally=None):
    """Hierarchical loss of the full view over all labelled queries of the validation assets, as it really happened"""
    eligible = study.eligible(study.validation)
    if not eligible:
        return None
    draws = list(eligible.items())
    w, total = _weights(study, draws), 0.0
    model.eval()
    with torch.no_grad():
        for _, b in microbatches(study, draws):
            b = b.to(device)
            v = supervised_loss(model, model(b), b, study.supervision, w, tally)
            total += 0.0 if v is None else float(v)
    return total


# stage: plain and refine

def supervised(model, study, schedule, seed, stage, trained, folder=None, device="cpu", mix=None, assets=4, queries=8, masks=1, stop_after=None, about=None):
    """Task losses only. trained: [(module, rate name)]. Everything else is frozen and in evaluation mode."""
    parts = freeze(model, [m for m, _ in trained])
    sampler, tally = Sampler(study.eligible(study.training), assets, queries), Tally()

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        w, replays = _weights(study, draws), _scenarios(study, draws, rng, mix)
        for _, b in microbatches(study, draws, replays):
            m = subset(rng, b, masks) if masks else None
            b = b.to(device)
            yield supervised_loss(model, model(b, m), b, study.supervision, w, tally)

    judge = (lambda epoch: validation(model, study, device)) if study.validation else None
    result = optim.loop(model, optim.groups(trained, dict(schedule.rates)), step, judge, schedule, sampler.steps, seed, stage, folder, trained=parts, stop_after=stop_after,
                        about=dict(scope=study.train_scope.digest, **(about or {})))
    return result, tally.record()


def select_routing(model, study, schedule, seed, trained, betas, taus, device="cpu", **more):
    """Strength beta and scale tau of the router: every pair of the registered grid is refined from the same weights for a few epochs, and the lowest
    validation loss wins. Ties go to the weaker router. The weights are put back; only the configuration of the model changes. Returns the log."""
    if not study.validation:
        return dict(beta=model.config.beta, tau=model.config.tau, reason="no validation asset: the configured values stay", losses=[])
    start, rows = {k: v.detach().clone() for k, v in model.state_dict().items()}, []
    for b, t in [(0.0, model.config.tau)] * (0 in betas) + [(b, t) for b in sorted(betas) if b for t in sorted(taus, reverse=True)]:
        model.load_state_dict(start)
        model.config = dataclasses.replace(model.config, beta=float(b), tau=float(t))
        r, _ = supervised(model, study, schedule, seed, "routing", trained, None, device, **more)
        rows.append(dict(beta=float(b), tau=float(t), validation=r.best, epoch=r.epoch))
    best = min(rows, key=lambda r: r["validation"])  # the first of equals, and the list starts with the weakest router
    model.load_state_dict(start)
    model.config = dataclasses.replace(model.config, beta=best["beta"], tau=best["tau"])
    return dict(beta=best["beta"], tau=best["tau"], reason="lowest validation loss", losses=rows)


def plain(study, dims, schedule, seed, backbone=None, tune="frozen", folder=None, device="cpu", inputs="full", contextual=False, stop_after=None, size=None, **more):
    """Queries, decoder and heads on a pretrained backbone. backbone None: random start, trained along (control without pretraining).

    tune: frozen, full (the whole backbone at the adapter rate)
    """
    fits = study.supervision.fits
    torch.manual_seed(common.manifests.stream_seed(seed, stage="plain", what="initial weights"))
    model = Model(ModelConfig(dims=dims, inputs=inputs, contextual=contextual, **(size or {})), fits, horizons_of(fits, True)).to(device)
    if backbone is not None:
        load_backbone(model, backbone)
    trained = [(model.queries, "new"), (model.router, "new"), (model.heads, "new")]
    if backbone is None or tune == "full":
        trained.append((model.backbone, "new" if backbone is None else "adapter"))
    elif tune != "frozen":
        raise ValueError(f"unknown tuning {tune!r}")
    result, tally = supervised(model, study, schedule, seed, "plain", trained, folder, device, stop_after=stop_after, about=dict(tune=tune, pretrained=backbone is not None), **more)
    return model, result, tally


def arm(base, seed, utility, device="cpu", **options):
    """A model with the weights of a plain one and a new utility network. The compared networks start from the same extractor, decoder and heads."""
    config = dataclasses.replace(base.config, utility=utility, **options)
    torch.manual_seed(common.manifests.stream_seed(seed, stage="gain", what="initial weights", utility=utility))
    model = Model(config, base.fits, horizons_of(base.fits, utility != "v3")).to(device)
    state = {k: v for k, v in base.state_dict().items() if not k.startswith(("gain.", "pair."))}
    missing = model.load_state_dict(state, strict=False)
    if missing.unexpected_keys or any(not k.startswith(("gain.", "pair.")) for k in missing.missing_keys):
        raise ValueError(f"the plain model does not fit: {missing}")
    return model


# stage: gain

def asks_of(model, dataset):
    p = model.plan(dataset)
    return tuple(p.asks[i] for i in p.gain)


def spread_weights(weights, batch, asks, gain):
    """[Q, G]: the coefficient of a task and asset, shared by its asks that have a valid gain for the query"""
    ok = torch.isfinite(gain).any(-1)  # [Q, G]
    task = {n: i for i, n in enumerate(dict.fromkeys(a.task for a in asks))}
    one = torch.zeros(len(asks), len(task), dtype=torch.float64, device=gain.device)
    one[torch.arange(len(asks)), torch.tensor([task[a.task] for a in asks])] = 1
    n = ok.double() @ one  # valid asks per query and task
    w = torch.tensor([[weights.get((t, a), 0.0) for t in task] for a in batch.assets], dtype=torch.float64, device=gain.device)
    return ok * ((w / n.clamp(min=1)) @ one.T)


def gain_known(table, dataset_asks):
    """labelled(task, query, replay) from a GainTable"""
    index = {d: {n: [i for i, a in enumerate(asks) if a.task == n] for n in {a.task for a in asks}} for d, asks in dataset_asks.items()}

    def known(t, q, replay):
        r = table.rows.get((q, replay))
        i = index[q.split("/")[0]].get(t.name)
        return r is not None and i is not None and bool(np.isfinite(r.gain[i]).any())
    return known


def gain_loss(model, output, batch, table, replay, weights, tally=None, squared=False, share=(1.0, 0.25), variance=True):
    asks = asks_of(model, batch.dataset)
    gain, pair, inform, spread, df = table.batch(batch.dataset, batch.query_ids, [replay] * len(batch), batch.device)
    w = spread_weights(weights, batch, asks, gain)
    total, parts = utility_loss(output.predicted, gain, pair, inform, (spread, df), w, squared, share[1], share[0])
    if tally is not None and total is not None:
        for k, v in parts.items():
            tally.add(k, v, float(w.sum()), int(torch.isfinite(gain).sum()))
    return total


def utility_only(model, batch):
    """Utility predictions without running the decoder: the inputs come from a frozen extractor."""
    p = model.plan(batch.dataset)
    with torch.set_grad_enabled(torch.is_grad_enabled() and model.config.inputs_grad):
        context = model.backbone(batch)
        q = model.queries(batch, context, p.asks)
        evidence = model.evidence(batch, context, q, p)
    out = model.predict_utility(evidence)

    class Seen:
        predicted = out
        inputs = evidence
    return Seen


def gain(model, study, table, schedule, seed, replays=(0,), folder=None, device="cpu", assets=4, queries=8, squared=False, stop_after=None, about=None):
    """Fit the utility network on cross-fitted labels. The extractor is frozen and in evaluation mode."""
    parts = freeze(model, [model.gain] + ([model.pair] if model.pair is not None else []))
    known = gain_known(table, table.asks)
    s, tally = study.supervision, Tally()

    def eligible(group):
        out = {}
        for a in group:
            ids = [q.query_id for q in study.timeline(a).queries]
            keep = [i for i, q in enumerate(ids) if any(known(t, q, r) for t in s.tasks for r in replays)]
            if keep:
                out[a] = keep
        return out
    sampler = Sampler(eligible(study.training), assets, queries)

    def losses(draws, chosen, tally):
        for (a, numbers), r in zip(draws, chosen):
            at = chosen_replay(_ids(study, draws), chosen)
            w = ledger(_ids(study, draws), s.tasks, lambda t, q: known(t, q, at[q]))
            reveals = study.reveals(a, numbers, replay_of(study.cohorts[a.dataset], a, seed, r))
            b = study.pack(reveals).to(device)
            yield gain_loss(model, utility_only(model, b), b, table, r, w, tally, squared)

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        yield from losses(draws, [replays[int(rng.integers(len(replays)))] for _ in draws], tally)

    judges = eligible(study.validation)

    def validate(epoch):
        model.eval()
        total = 0.0
        with torch.no_grad():
            for r in replays:
                total += sum(float(v) for v in losses(list(judges.items()), [r] * len(judges), None) if v is not None) / len(replays)
        return total
    result = optim.loop(model, optim.groups([(m, "new") for m in parts], dict(schedule.rates)), step, validate if judges else None, schedule, sampler.steps, seed, "gain", folder,
                        trained=parts, stop_after=stop_after, about=dict(scope=study.train_scope.digest, squared=squared, **(about or {})))
    return result, tally.record()


def chosen_replay(ids, replays):
    """{query: replay that was drawn for its asset}. ids: [(asset, its queries)]"""
    return {q: r for (_, own), r in zip(ids, replays) for q in own}


# stage: joint adaptation

def joint(model, study, table, schedule, seed, replays=(0,), folder=None, device="cpu", assets=4, queries=8, backbone_rate="adapter", stop_after=None):
    """L_supervised + 0.5 L_gain + 0.125 L_pair. The labels stay those of the frozen teachers. Whether the task loss reaches the utility network is a
    setting of the model (`modifier_grad`); by default it does not."""
    parts = freeze(model, [model])
    s, tally, known = study.supervision, Tally(), gain_known(table, table.asks)
    sampler = Sampler(study.eligible(study.training), assets, queries)

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        w = _weights(study, draws)
        g = ledger(_ids(study, draws), s.tasks, lambda t, q: known(t, q, 0))
        for _, b in microbatches(study, draws):
            m = subset(rng, b)
            b = b.to(device)
            out = model(b, m)
            loss = supervised_loss(model, out, b, s, w, tally)
            more = gain_loss(model, out, b, table, 0, g, tally, share=(0.5, 0.125))
            yield loss if more is None else more if loss is None else loss + more
    judge = (lambda epoch: validation(model, study, device)) if study.validation else None
    trained = [(model.queries, "new"), (model.router, "new"), (model.heads, "new"), (model.utility(), "new"), (model.backbone, backbone_rate)]
    result = optim.loop(model, optim.groups(trained, dict(schedule.rates)), step, judge, schedule, sampler.steps, seed, "joint", folder, trained=parts, stop_after=stop_after,
                        about=dict(scope=study.train_scope.digest))
    return result, tally.record()


# checkpoints

def dump(state):
    f = io.BytesIO()
    torch.save(state, f)
    return f.getvalue()


def undump(blob):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def save_model(path, model, study, about):
    """Weights, configuration, fitted numbers of every task and the feature scales, in one immutable checkpoint"""
    fits = {k: dataclasses.asdict(v) for k, v in model.fits.items()}
    about = dict(about, scope=study.scope.digest, train_scope=study.train_scope.digest, schema=common.contracts.SCHEMA_VERSION, model=model.config.record(), fits=_plain(fits),
                 horizons=_plain(model.horizons), scales=_plain(study.fitted.record()))
    return common.checkpoint(path, {"weights.pt": dump({k: v.cpu() for k, v in model.state_dict().items()})}, about)


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return [_plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def load_model(path, expect=None, device="cpu"):
    """(model, FitTransform, about, digest)"""
    blobs, about, digest = common.artifacts.load_checkpoint(path, expect)
    fits = {k: TaskFit(**dict(v, counts=tuple(v["counts"]), horizon_reference={float(h): x for h, x in v["horizon_reference"].items()})) for k, v in about["fits"].items()}
    model = Model(ModelConfig(**about["model"]), fits, {k: tuple(v) for k, v in about["horizons"].items()})
    model.load_state_dict(undump(blobs["weights.pt"]))
    return model.to(device).eval(), FitTransform(**about["scales"]), about, digest
