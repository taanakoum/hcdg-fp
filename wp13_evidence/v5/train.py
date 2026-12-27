"""The stages of one V5 fit, in their order. Every stage freezes what it does not train and keeps the epoch with the lowest validation loss.

    ssl       history encoder without a label (`wp13_evidence.pretrain`)
    task      queries, graph, memory, experts and heads by the task losses, all experts with the same weight and nothing said about any source
    utility   graph, laws of the gain, effects and stochastic evidence, against labels of teachers that never saw the asset; the features they read are frozen
    route     memory, experts, router and heads with the utility frozen: the faithful study. V4 first picks beta, lambda and tau on the validation assets
    domain    code, hypernetwork and local correction, by episodes that hold a domain out and see only its support
    joint     everything with the composite objective; the labels stay those of the frozen teachers

A control without gain labels gets the same stages and the same number of updates; its utility learns from the task loss alone.
"""

import dataclasses
from collections import defaultdict

import torch

from .. import common, history, optim, pretrain, registry
from ..model import subset
from ..packing import FitTransform
from ..study import Sampler, Tally, ledger, microbatches, replay_of
from ..targets import TaskFit
from ..train import _plain, dump, undump
from . import experts, model as models, native, objectives, teachers, tuning
from .backbone import History

EPOCHS = dict(ssl=100, task=40, utility=30, route=20, joint=30, domain=20)
SIZES = (0, 1, 2, 4, 8)  # support assets of an episode
GRID = dict(beta=(0.0, 0.5, 1.0, 2.0), lam=(0.0, 0.25, 1.0), tau=(0.25, 1.0, 2.0))
NEW = ("queries", "graph", "utility", "effects", "domain", "latent", "memory", "experts", "router", "heads")
LEARNS = dict(task=("queries", "memory", "experts", "heads", "graph", "router"), utility=("graph", "utility", "effects", "latent"), warm=("graph", "utility", "effects", "latent"),
              route=("memory", "experts", "router", "heads"), domain=("domain",), joint=("backbone", *NEW))  # parts that a step may leave changed; the next one has to take them over


def facts_of(study, readers):
    """What a network of this scope may be built from, from the training assets only"""
    ranges, references = teachers.horizon_facts(study.supervision, study.training)
    units = tuple(dict.fromkeys(q.unit for a in study.training for q in study.timeline(a).queries))
    return models.Registry(study.supervision.fits, study.scope.digest, units, {k: r.spec.digest for k, r in readers.items()}, ranges, references)


def new_history(config, seed):
    """An untrained history encoder of an arm. The seed does not depend on the arm, so arms of one size start alike"""
    torch.manual_seed(common.manifests.stream_seed(seed, stage="v5 ssl", what="initial weights"))
    c = config
    own = {"signal": models.MultiScale(c.dims["signal"])} if c.native_signal == "multiscale" else {}
    return History(c.dims, c.dim, c.heads, c.layers, c.expansion, c.slots, c.dropout, own, c.checkpointing, c.inputs, c.history)


def freeze(model, names, tune="full", rate="adapter"):
    """Only the named parts learn. Returns [(module, name of the rate)]. tune, rate: how much of the history does, if it is named, and how fast"""
    model.requires_grad_(False)
    parts, out = model.groups(), []
    for n in names:
        if n == "backbone":
            out += tuning.parts(model, tune, rate)
            continue
        for m in parts.get(n, []):
            m.requires_grad_(True)
            out.append((m, "new"))
    if not out:
        raise ValueError(f"none of {names} exists in the arm {model.config.arm}")
    return out


def _ids(study, draws):
    return [(a, [study.timeline(a).queries[k].query_id for k in numbers]) for a, numbers in draws]


def _weights(study, draws, known=None):
    s = study.supervision
    return ledger(_ids(study, draws), s.tasks, known or (lambda t, q: q in s.rows[t.name]))


def _gain_weights(study, draws, table, replays):
    of = {a: r for (a, _), r in zip(draws, replays)}
    return ledger(_ids(study, draws), study.supervision.tasks, lambda t, q: table.known(t.name, q, of[common.splits.asset("/".join(q.split("/")[:2]))]))


def _replayed(study, draws, seed, numbers):
    return [replay_of(study.cohorts[a.dataset], a, seed, r) for (a, _), r in zip(draws, numbers)]


def labelled(study, assets, table, replays):
    """{asset: query numbers with a gain label under one of the replays}"""
    out = {}
    for a in assets:
        ids = [q.query_id for q in study.timeline(a).queries]
        keep = [i for i, q in enumerate(ids) if any(table.known(t.name, q, r) for t in study.supervision.tasks for r in replays)]
        if keep:
            out[a] = keep
    return out


def validation(model, study, device, code=None, beta=None, assets=None):
    """Hierarchical loss of the whole reveal over all labelled queries of the validation assets, lifetimes by the chance of their bin"""
    eligible = study.eligible(study.validation if assets is None else assets)
    if not eligible:
        return None
    draws = list(eligible.items())
    w, value = _weights(study, draws), 0.0
    model.eval()
    with torch.no_grad():
        for a, b in microbatches(study, draws):
            b = b.to(device)
            v = objectives.task_loss(model, model(b, beta=beta, code=None if code is None else code(a)), b, study.supervision, w, cell=True)
            value += 0.0 if v is None else float(v)
    return value


def run(model, study, schedule, seed, stage, names, step, judge, steps, folder=None, stop_after=None, about=None, after=None, extra=(), tune="full", rate="adapter", kept=()):
    """extra: modules outside the network that learn with it. kept: modules that only follow, but belong to what a stopped fit leaves behind."""
    trained = freeze(model, names, tune, rate) + list(extra)
    return optim.loop(model if not extra else torch.nn.ModuleList([model, *[m for m, _ in extra], *kept]), optim.groups(trained, dict(schedule.rates)), step, judge, schedule, steps, seed, stage, folder,
                      trained=[m for m, _ in trained], stop_after=stop_after, after=after, about=dict(scope=study.train_scope.digest, arm=model.config.arm, **(about or {})))


# stages by the task losses

def supervised(model, study, schedule, seed, stage, names, folder=None, device="cpu", mix=None, assets=4, queries=8, plain=False, weights=None, stop_after=None):
    """Task losses under the scenario mix and simulated views. plain: nothing is said about the sources and every expert has the same weight."""
    sampler, tally, weights = Sampler(study.eligible(study.training), assets, queries), Tally(), weights or objectives.WEIGHTS

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        w, replays = _weights(study, draws), [history.draw(study.cohorts[a.dataset], a, rng, mix) for a, _ in draws]
        for _, b in microbatches(study, draws, replays):
            views = subset(rng, b)
            b = b.to(device)
            out = model(b, views, beta=0 if plain else None)
            parts = dict(tasks=objectives.task_loss(model, out, b, study.supervision, w, tally))
            if parts["tasks"] is not None and not plain and model.config.experts > 1 and model.config.weights != "equal":
                parts |= dict(balance=objectives.balance(out) / len(draws), diversity=objectives.diversity(out) / len(draws))
            yield objectives.total(parts, weights, epoch)
    judge = (lambda epoch: validation(model, study, device, beta=0 if plain else None)) if study.validation else None
    return run(model, study, schedule, seed, stage, names, step, judge, sampler.steps, folder, stop_after), tally.record()


def task(model, study, schedule, seed, **more):
    """Experts before any routing. A control in which nothing is ever said about a source trains its router here as well."""
    silent = model.config.signal == "none"
    names = ("queries", "memory", "experts", "heads") + (("graph",) if len(model.memory) or model.config.routing == "experts" else ()) + (("router",) if silent else ())
    return supervised(model, study, schedule, seed, "task", names, plain=not silent, **more)


def warm(model, study, schedule, seed, **more):
    """The control's utility stage: the same networks, as many updates, no gain label"""
    return supervised(model, study, schedule, seed, "warm", ("graph", "utility", "effects", "latent"), **more)


def route(model, study, schedule, seed, **more):
    return supervised(model, study, schedule, seed, "route", ("memory", "experts", "router", "heads") + (() if model.config.faithful else ("utility", "effects")), **more)


def pick_modifier(model, study, device="cpu", grid=GRID):
    """V4: beta, lambda and tau with the lowest validation loss; ties go to the weaker router. Only the configuration changes."""
    if model.config.routing != "attention" or not study.validation or model.config.signal != "gain":
        return dict(beta=model.config.beta, lam=model.config.lam, tau=model.config.tau, reason="kept", losses=[])
    rows, start = [], model.config
    cells = [(0.0, start.lam, start.tau)] * (0.0 in grid["beta"]) + [(b, l, t) for b in sorted(grid["beta"]) if b for t in sorted(grid["tau"], reverse=True) for l in sorted(grid["lam"], reverse=True)]
    for b, l, t in cells:
        model.config = dataclasses.replace(start, beta=float(b), lam=float(l), tau=float(t))
        rows.append(dict(beta=float(b), lam=float(l), tau=float(t), validation=validation(model, study, device)))
    best = min(rows, key=lambda r: r["validation"])
    model.config = dataclasses.replace(start, beta=best["beta"], lam=best["lam"], tau=best["tau"])
    return dict(beta=best["beta"], lam=best["lam"], tau=best["tau"], reason="lowest validation loss", losses=rows)


# stage: utility

def utility(model, study, table, schedule, seed, replays=(0,), folder=None, device="cpu", assets=4, queries=8, weights=None, stop_after=None):
    """Laws of the gain, disagreement, informativeness and effects. The history and the queries are frozen, and so is everything that decodes."""
    sampler, tally = Sampler(labelled(study, study.training, table, replays), assets, queries), Tally()
    weights = {k: v for k, v in (weights or objectives.WEIGHTS).items()}
    judges = labelled(study, study.validation, table, replays)

    def losses(draws, chosen, tally, epoch):
        w = _gain_weights(study, draws, table, chosen)
        for (a, numbers), r, replay in zip(draws, chosen, _replayed(study, draws, seed, chosen)):
            b = study.pack(study.reveals(a, numbers, replay)).to(device)
            out = model(b, floating=table.floating(b.dataset, b.query_ids, r), decode=False)
            parts = objectives.utility_losses(model, out, b, table, r, w, tally)
            if parts and model.evidence is not None:
                parts["latent"] = objectives.latent_loss(out) / len(draws)
            yield objectives.total(parts, weights, epoch) if parts else None

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        yield from losses(draws, [int(replays[int(rng.integers(len(replays)))]) for _ in draws], tally, epoch)

    def judge(epoch):
        """The score of the gains alone: what the stage is for"""
        model.eval()
        value = 0.0
        with torch.no_grad():
            for r in replays:
                part, w = list(judges.items()), None
                w = _gain_weights(study, part, table, [r] * len(part))
                for (a, numbers), replay in zip(part, _replayed(study, part, seed, [r] * len(part))):
                    b = study.pack(study.reveals(a, numbers, replay)).to(device)
                    found = objectives.utility_losses(model, model(b, floating=table.floating(b.dataset, b.query_ids, r), decode=False), b, table, r, w)
                    value += float(found["gain"]) / len(replays) if found else 0.0
        return value
    result = run(model, study, schedule, seed, "utility", ("graph", "utility", "effects", "latent"), step, judge if judges else None, sampler.steps, folder, stop_after,
                 dict(teachers=table.log.get("teachers"), judged=len(judges)))
    if result is not None and model.config.law == "mse":
        model.utility.spread.fill_(max(residual(model, study, table, seed, replays, device), 1e-3))
    return result, tally.record()


def residual(model, study, table, seed, replays, device):
    """Root mean square error of the point forecast on the validation assets (training assets if there are none): the only spread that such a control has"""
    draws = list((labelled(study, study.validation, table, replays) or labelled(study, study.training, table, replays)).items())
    total_, n = 0.0, 0
    with torch.no_grad():
        for a, numbers in draws:
            b = study.pack(study.reveals(a, numbers, replay_of(study.cohorts[a.dataset], a, seed, replays[0]))).to(device)
            gain, *_ = table.batch(b.dataset, b.query_ids, replays[0], device)
            out = model.eval()(b, floating=table.floating(b.dataset, b.query_ids, replays[0]), decode=False)
            at = objectives.places(out, table, b.dataset, gain.shape[2]).to(device)
            e = gain - out.draws[0].law.mu[:, at, :, 0]
            ok = torch.isfinite(e)
            total_, n = total_ + float((e[ok] ** 2).sum()), n + int(ok.sum())
    return (total_ / max(n, 1)) ** 0.5


# stage: domain

def support_row(model, study, asset, device="cpu", limit=8, replay=None):
    """(mean state [d], mean settings) of one support asset, from a few looks spread over what is known of it. No label is read."""
    n = len(study.timeline(asset).queries)
    b = study.pack(study.reveals(asset, sorted({int(i) for i in torch.linspace(0, n - 1, min(limit, n)).round()}), replay)).to(device)
    state = model.represent(model.encode(b)).mean(0)
    return state, b.q_context.to(state.dtype).mean(0)


def support_code(model, study, assets, device="cpu", limit=8, replay=None):
    """Code of a set of support assets from their visible histories and settings. No label is read; an empty set is the prior."""
    if model.domain is None:
        return None
    rows, settings = zip(*(support_row(model, study, a, device, limit, replay) for a in assets)) if len(assets) else ((), ())
    d = model.config.dim
    return model.domain.infer(torch.stack(rows) if rows else torch.zeros(0, d, device=device), torch.stack(settings) if settings else torch.zeros(0, 2 * len(registry.CONTEXT), device=device))


def domains_of(study, groups, least=2):
    """({domain: its training assets}, note). Without two domains of two assets there is no domain to hold out, and episodes run over assets."""
    by = defaultdict(list)
    for a in study.training:
        by[(groups or {}).get(a, a.dataset)].append(a)
    good = {k: v for k, v in by.items() if len(v) >= least}
    if len(good) >= 2:
        return dict(good), dict(kind="domain", domains={str(k): len(v) for k, v in good.items()})
    return {"all": list(study.training)}, dict(kind="asset", domains={str(k): len(v) for k, v in by.items()}, gate="fewer than two domains with two assets: no claim about new domains")


def episode(model, study, domains, rng, seed, table=None, replays=(0,), queries=8, sizes=SIZES, device="cpu", tally=None, weights=None):
    """(loss, domain): one domain, some of its assets as support, others as the query. The loss belongs to the query assets and the code to the support alone."""
    weights = weights or objectives.WEIGHTS
    names = sorted(domains, key=str)
    name = names[int(rng.integers(len(names)))]
    own = [domains[name][int(i)] for i in rng.permutation(len(domains[name]))]
    open_ = [n for n in sizes if n < len(own)]
    n = int(open_[int(rng.integers(len(open_)))])
    support, asked = own[:n], study.eligible(own[n:])
    if not asked:
        return None, name
    a = sorted(asked, key=lambda v: v.key)[int(rng.integers(len(asked)))]
    numbers = sorted(int(asked[a][i]) for i in rng.choice(len(asked[a]), min(queries, len(asked[a])), replace=False))
    r = int(replays[int(rng.integers(len(replays)))])
    draws, code = [(a, numbers)], support_code(model, study, support, device)
    b = study.pack(study.reveals(a, numbers, replay_of(study.cohorts[a.dataset], a, seed, r))).to(device)
    floating = None if table is None else table.floating(b.dataset, b.query_ids, r)
    out = model(b, code=code, floating=floating)
    loss = objectives.task_loss(model, out, b, study.supervision, _weights(study, draws), tally)
    if table is not None:
        more = objectives.utility_losses(model, out, b, table, r, _gain_weights(study, draws, table, [r]))
        if "gain" in more:
            loss = weights["gain"] * more["gain"] if loss is None else loss + weights["gain"] * more["gain"]
    if tally is not None:
        tally.add(f"episodes of size {n}", 0.0 if loss is None else float(loss.detach()), 1.0, 1)
    return (None if loss is None else (loss, out)), name


def domain(model, study, schedule, seed, groups=None, table=None, replays=(0,), folder=None, device="cpu", assets=4, queries=8, weights=None, stop_after=None):
    """The hypernetwork and the local correction learn through the query loss of episodes; everything they steer stays frozen."""
    domains, note = domains_of(study, groups)
    tally, weights = Tally(), weights or objectives.WEIGHTS

    def step(epoch, i, rng):
        for _ in range(assets):
            found, _ = episode(model, study, domains, rng, seed, table, replays, queries, device=device, tally=tally, weights=weights)
            if found is not None:
                loss, out = found
                yield objectives.total(dict(tasks=loss, latent=objectives.latent_loss(out)), weights, epoch) / assets
    steps = Sampler(study.eligible(study.training), assets, queries).steps

    def judge(epoch):
        """Mean over no support and two support assets of the same domain"""
        def code(a):
            own = [v for v in study.training if (groups or {}).get(v, v.dataset) == (groups or {}).get(a, a.dataset)]
            return support_code(model, study, own[:2], device)
        with torch.no_grad():
            model.eval()
            return 0.5 * (validation(model, study, device) + validation(model, study, device, code))
    result = run(model, study, schedule, seed, "domain", ("domain",), step, judge if study.eligible(study.validation) else None, steps, folder, stop_after, dict(episodes=note["kind"]))
    return result, dict(tally.record(), note=note)


# stage: joint

def composite(model, study, draws, table, replays, seed, rng, epoch, device="cpu", tally=None, domains=None, pretext=None, weights=None, terms=None):
    """Yields (name of the asset or part, {part: loss}) of one update. Parts are means over the drawn assets, so their sum is the objective."""
    weights, s, n = weights or objectives.WEIGHTS, study.supervision, len(draws)
    want = lambda k: weights[k] and (terms is None or k in terms)
    chosen = [int(replays[int(rng.integers(len(replays)))]) for _ in draws]
    w = _weights(study, draws)
    g = None if table is None else _gain_weights(study, draws, table, chosen)
    for (a, numbers), r, replay in zip(draws, chosen, _replayed(study, draws, seed, chosen)):
        b = study.pack(study.reveals(a, numbers, replay))
        views = subset(rng, b)
        b = b.to(device)
        out = model(b, views, floating=None if table is None else table.floating(b.dataset, b.query_ids, r))
        parts = dict(tasks=objectives.task_loss(model, out, b, s, w, tally)) if want("tasks") else {}
        if table is not None:
            parts |= {k: v for k, v in objectives.utility_losses(model, out, b, table, r, g, tally).items() if want(k)}
        if model.config.experts > 1 and model.config.weights != "equal":
            parts |= {k: f(out) / n for k, f in (("balance", objectives.balance), ("diversity", objectives.diversity)) if want(k)}
        if want("latent") and model.evidence is not None:
            parts["latent"] = objectives.latent_loss(out) / n
        yield a.key, parts
    if domains is not None and model.domain is not None and want("episode"):
        found, name = episode(model, study, domains, rng, seed, table, replays, device=device, tally=tally, weights=weights)
        if found is not None:
            yield f"episode {name}", dict(episode=found[0], latent=objectives.latent_loss(found[1]))
    if pretext is not None and want("ssl"):
        yield "ssl", dict(ssl=pretrain.pretext_loss(pretext, study, draws, rng, tally or Tally(), device))


def joint(model, study, table, schedule, seed, replays=(0,), folder=None, device="cpu", assets=4, queries=8, groups=None, pretext=None, weights=None, stop_after=None, tune="full"):
    """End to end, the encoder at its smaller rates. Domains rotate: the assets of the domain of an episode do not enter the shared part of that update.
    tune: how much of the history may still change (`tuning.HOW`)."""
    tuning.prepare(model, tune, seed=common.manifests.stream_seed(seed, stage="v5 joint", what="maps of low rank"))
    model.config = dataclasses.replace(model.config, inputs_grad=True)
    domains, note = domains_of(study, groups) if model.domain is not None else (None, dict(kind="none"))
    tally, weights, eligible = Tally(), weights or objectives.WEIGHTS, study.eligible(study.training)
    sampler = Sampler(eligible, assets, queries)
    if pretext is not None:
        pretext.backbone = model.backbone  # the same tensors, so the pretext losses reach the encoder of the student
        native.follow(pretext.teacher, model)

    def step(epoch, i, rng):
        shown, out_ = domains, None
        if note["kind"] == "domain":
            names = sorted(domains, key=str)
            out_ = names[(epoch * sampler.steps + i) % len(names)]
            shown = {out_: domains[out_]}
        rest = {a: q for a, q in eligible.items() if out_ is None or a not in domains[out_]}
        draws = Sampler(rest or eligible, assets, queries).draw(rng)
        for _, parts in composite(model, study, draws, table, replays, seed, rng, epoch, device, tally, shown, pretext, weights):
            yield objectives.total(parts, weights, epoch)
    names = NEW if tune == "frozen" else ("backbone", *NEW)
    # the hands of the pretext heads: they learn with the encoder and are thrown away
    extra = [] if pretext is None else [(m, "new") for m in (pretext.decode, pretext.out, pretext.next, pretext.which, pretext.project)]
    judge = (lambda epoch: validation(model, study, device)) if study.validation else None
    result = run(model, study, schedule, seed, "joint", names, step, judge, sampler.steps, folder, stop_after, dict(episodes=note["kind"], ssl=pretext is not None),
                 None if pretext is None else pretext.average, extra, tune, kept=() if pretext is None else (pretext.teacher,))
    if result is not None:
        tuning.merge(model)
    return result, dict(tally.record(), note=note, tune=tune)


# checkpoints

def save_model(path, model, study, about):
    fits = {k: dataclasses.asdict(v) for k, v in model.fits.items()}
    about = dict(about, version="b-v5/1", scope=study.scope.digest, train_scope=study.train_scope.digest, schema=common.contracts.SCHEMA_VERSION, model=_plain(model.config.record()), fits=_plain(fits),
                 facts=_plain(model.facts.record()), scales=_plain(study.fitted.record()), parameters=models.count(model))
    return common.checkpoint(path, {"weights.pt": dump({k: v.cpu() for k, v in model.state_dict().items()})}, about)


def load_model(path, expect=None, device="cpu", encoders=None, arms=None):
    """(model, FitTransform, about, digest). Strict: a resume or a forecast needs every tensor; a transfer goes through `model.start_from`."""
    blobs, about, digest = common.artifacts.load_checkpoint(path, expect)
    if about.get("version") != "b-v5/1":
        raise models.Refused("this checkpoint is not one of V5")
    fits = {k: TaskFit(**dict(v, counts=tuple(v["counts"]), horizon_reference={float(h): x for h, x in v["horizon_reference"].items()})) for k, v in about["fits"].items()}
    f = about["facts"]
    facts = models.Registry(fits, f["scope"], tuple(f["units"]), f["features"], {k: tuple(v) for k, v in f["ranges"].items()}, f["references"])
    net = models.build_model(about["model"], facts, arms, encoders)
    state = undump(blobs["weights.pt"])
    if set(state) != set(net.state_dict()):
        raise models.Refused(f"a partial checkpoint: {sorted(set(net.state_dict()) ^ set(state))[:3]}")
    net.load_state_dict(state)
    return net.to(device).eval(), FitTransform(**about["scales"]), about, digest


assert experts.FEATURES == 14
