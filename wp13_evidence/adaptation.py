"""Transfer: low-rank adapters, final-block tuning, support prototypes, probes, unknown rejection and local utility.

Every method gets the same support assets of a draw and is judged on the same evaluation assets. A budget is counted in physical assets.
"""

import dataclasses
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import common, optim, registry

BUDGETS, DRAWS, HEAT = (0, 1, 2, 4, 8), 10, 0.1
RANKS = (8, 16)


# parameter-efficient tuning

class LoRA(nn.Module):
    """A frozen linear map plus a map of low rank that starts at zero: before training the network is exactly the pretrained one."""

    def __init__(self, base, rank, alpha=None, dropout=0.0):
        super().__init__()
        self.base, self.scale, self.dropout = base, (alpha or rank) / rank, nn.Dropout(dropout)
        self.down, self.up = nn.Parameter(torch.empty(rank, base.in_features)), nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        for p in base.parameters():
            p.requires_grad_(False)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.down), self.up) * self.scale


def add_lora(module, rank, wanted=lambda name: True):
    """Wrap every wanted linear map inside `module`. Returns the number of wrapped maps; everything else is frozen."""
    if rank not in RANKS:
        raise ValueError(f"rank {rank} is not one of the registered {RANKS}")
    module.requires_grad_(False)
    n = 0
    for name, parent in list(module.named_modules()):
        for key, child in list(parent.named_children()):
            if type(child) is nn.Linear and wanted(f"{name}.{key}".strip(".")):
                setattr(parent, key, LoRA(child, rank))
                n += 1
    if not n:
        raise ValueError("no linear map was selected for an adapter")
    for m in module.modules():
        if isinstance(m, LoRA):
            m.down.requires_grad_(True), m.up.requires_grad_(True)
    return n


def attention_only(name):
    """The maps of attention, in our blocks and in the pretrained encoders"""
    last = name.replace("to_out.0", "to_out").split(".")[-1]  # Mantis keeps its output map in a list
    return last in ("q", "kv", "out", "query", "key", "value", "to_qkv", "to_out", "qkv", "dense", "q_proj", "k_proj", "v_proj", "o_proj") and "mlp" not in name


def final_blocks(module, blocks, n=1):
    """Unfreeze the last n blocks of a list of blocks and nothing else"""
    module.requires_grad_(False)
    for b in list(blocks)[-n:]:
        b.requires_grad_(True)
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def native_blocks(net):
    """The transformer blocks of a pretrained encoder"""
    from .encoders import Dino, Mantis, Qwen
    if isinstance(net, Dino):
        return net.net.encoder.layer
    if isinstance(net, Mantis):
        t = net.net.vit_unit.transformer
        return getattr(t, "layers", t)
    if isinstance(net, Qwen):
        return net.net.layers
    raise ValueError(f"unknown native encoder {type(net).__name__}")


def tuned(model, method, rank=8, last=1, rate="adapter"):
    """Prepare a model for one tuning method. Returns [(module, name of the learning rate)] for `optim.groups`.

    frozen: only queries, decoder and heads. lora: adapters in the attention of the event transformer and of live native encoders.
    final: the last transformer block, and the last native block at its own smaller rate. full: the whole backbone.
    """
    new, b = [(model.queries, "new"), (model.router, "new"), (model.heads, "new")], model.backbone
    if method == "frozen":
        b.requires_grad_(False)
        return new
    if method == "lora":
        add_lora(b, rank, attention_only)
        return [*new, (b, "adapter")]
    if method == "final":
        b.requires_grad_(False)
        b.blocks[-last:].requires_grad_(True), b.norm.requires_grad_(True)
        out = [*new, (b.blocks[-last:], "adapter"), (b.norm, "adapter")]
        for net in b.local.native.values():
            if not hasattr(net, "maps"):  # pretrained outside; the multiscale patches were trained here and count as part of the backbone
                final_blocks(net, native_blocks(net), last)
                out.append((native_blocks(net)[-last:], "native"))
        return out
    if method == "full":
        b.requires_grad_(True)
        return [*new, (b, rate)]
    raise ValueError(f"unknown tuning {method!r}")


def tune(model, study, schedule, seed, method, rank=8, folder=None, device="cpu", **more):
    """Supervised fit of a prepared model on the support assets of a study. rate: learning rate of a whole backbone that is trained along (`full`)"""
    from .study import Sampler, Tally, microbatches, supervised_loss
    from .train import _weights, validation
    trained, tally = tuned(model, method, rank, rate=more.pop("rate", "adapter")), Tally()
    model.to(device)
    sampler = Sampler(study.eligible(study.training), more.get("assets", 4), more.get("queries", 8))

    def step(epoch, i, rng):
        draws = sampler.draw(rng)
        w = _weights(study, draws)
        for _, b in microbatches(study, draws):
            b = b.to(device)
            yield supervised_loss(model, model(b), b, study.supervision, w, tally)
    judge = (lambda epoch: validation(model, study, device)) if study.validation else None
    parts = [m for m, _ in trained]
    result = optim.loop(model, optim.groups(trained, dict(schedule.rates)), step, judge, schedule, sampler.steps, seed, f"tune-{method}", folder, trained=parts,
                        about=dict(scope=study.train_scope.digest, method=method, rank=rank))
    return result, tally.record()


# embeddings of a frozen checkpoint

def embed(model, study, assets, device="cpu", chunk=32):
    """{asset: (query IDs, [n, d])}: the state of the history with everything that arrived. It depends on no task head and no label."""
    out = {}
    model.eval()
    with torch.no_grad(), common.labels.inference():
        for a in assets:
            reveals, ids, rows = study.reveals(a), [], []
            for i in range(0, len(reveals), chunk):
                b = study.pack(reveals[i:i + chunk]).to(device)
                context = model.backbone(b)
                rows.append(model.backbone.summary(context, b.q_row, b.q_group + 1).double().cpu())
                ids += b.query_ids
            out[a] = (ids, torch.cat(rows))
    return out


# support classification. y {asset: {query ID: class}}

def _class_means(X, y, assets):
    """{class: unit vector}: queries averaged within an asset and class, then equal weight per asset"""
    by = defaultdict(list)
    for a in assets:
        ids, x = X[a]
        x = F.normalize(x, dim=-1)
        for c in sorted({y[a][q] for q in ids if q in y.get(a, {})}):
            by[c].append(F.normalize(x[[q in y[a] and y[a][q] == c for q in ids]].mean(0), dim=0))
    return {c: F.normalize(torch.stack(v).mean(0), dim=0) for c, v in sorted(by.items())}


class Prototypes:
    def __init__(self, X, y, support):
        self.means = _class_means(X, y, support)
        self.classes = tuple(self.means)
        if not self.classes:
            raise common.contracts.Unsupported("no_support", "no labelled support asset")
        self.P = torch.stack([self.means[c] for c in self.classes])

    def similarity(self, x):
        return F.normalize(x.double(), dim=-1) @ self.P.double().T

    def log_probs(self, x):
        return torch.log_softmax(self.similarity(x) / HEAT, -1)

    def unknown_score(self, x):
        return 1 - self.similarity(x).max(-1).values


class LinearProbe:
    """Multinomial logistic regression with an L2 penalty, every asset with the same weight. The penalty is fixed in advance."""

    def __init__(self, X, y, support, penalty=1e-2):
        rows = [(x, y[a][q], 1 / sum(v in y[a] for v in X[a][0])) for a in support for q, x in zip(*X[a]) if q in y.get(a, {})]
        if not rows:
            raise common.contracts.Unsupported("no_support", "no labelled support asset")
        self.classes = tuple(sorted({c for _, c, _ in rows}))
        x, t, w = torch.stack([r[0] for r in rows]).double(), torch.tensor([self.classes.index(r[1]) for r in rows]), torch.tensor([r[2] for r in rows], dtype=torch.float64)
        self.mean, self.sd = x.mean(0), x.std(0, unbiased=False).clamp(min=1e-6)
        x = (x - self.mean) / self.sd
        W = torch.zeros(len(self.classes), x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (w * F.cross_entropy(x @ W[:, 1:].T + W[:, 0], t, reduction="none")).sum() / w.sum() + penalty * W[:, 1:].pow(2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.W = W.detach()

    def log_probs(self, x):
        return torch.log_softmax((x.double() - self.mean) / self.sd @ self.W[:, 1:].T + self.W[:, 0], -1)


def classify(rule, X, y, assets):
    """Per asset: mean log loss and accuracy on classes with support; queries of other classes are counted, never scored as errors of a class nobody showed"""
    out = {}
    for a in assets:
        ids, x = X[a]
        known = [i for i, q in enumerate(ids) if q in y.get(a, {})]
        ok = [i for i in known if y[a][ids[i]] in rule.classes]
        row = dict(queries=len(known), unsupported=len(known) - len(ok), loss=None, correct=None)
        if ok:
            l, t = rule.log_probs(x[ok]), torch.tensor([rule.classes.index(y[a][ids[i]]) for i in ok])
            row |= dict(loss=float(-l.gather(1, t[:, None]).mean()), correct=float((l.argmax(1) == t).double().mean()))
        out[a.key] = row
    return out


def rejection(rule, X, validation_known, test_known, test_unknown, share=0.95):
    """Unknown rejection. The threshold is the 95th percentile of the known validation scores; a score above it is `unknown`, never a new named failure.

    Arguments are lists of (asset, positions of its queries). Assets have the same weight. The realized false rejection is reported with its ties.
    """
    score = lambda groups: [rule.unknown_score(X[a][1][i]) for a, i in groups]
    v = torch.cat(score(validation_known))
    c = float(torch.quantile(v, share))
    rate = lambda groups: float(np.mean([float((s > c).double().mean()) for s in score(groups)])) if groups else None
    ties = [float((s == c).double().mean()) for s in score(test_known)]
    return dict(threshold=c, false_rejection=rate(test_known), ties=float(np.mean(ties)) if ties else None, unknown_recall=rate(test_unknown), validation_scores=len(v))


def unknowns(X, y, assets, seed, repeats=DRAWS):
    """Every class in turn is the one that nobody showed: prototypes of the other classes from a third of their assets, the threshold from another third, and
    the last third with all assets of the missing class as the test. An asset belongs to the class of most of its queries. A class with fewer than three assets
    can be the unknown one, not a known one."""
    main, out = {}, []
    for a in assets:
        own = [y[a][q] for q in X[a][0] if q in y.get(a, {})]
        if own:
            main[a] = max(sorted(set(own)), key=own.count)
    by = {c: [a for a in assets if main.get(a) == c] for c in sorted(set(main.values()))}
    for c in by:
        known = {k: v for k, v in by.items() if k != c and len(v) >= 3}
        if len(known) < 2:
            out.append(dict(unknown=str(c), status="unsupported", reason="fewer_than_two_known_classes_with_three_assets"))
            continue
        for d in range(repeats):
            parts = [[], [], []]
            for k, v in known.items():
                order = common.manifests.stream(seed, what="unknown class", hidden=c, known=k, draw=d).permutation(len(v))
                for i, j in enumerate(order):
                    parts[i % 3].append(v[int(j)])
            at = lambda group, keep: [(a, i) for a in group if (i := [n for n, q in enumerate(X[a][0]) if keep(y.get(a, {}).get(q))])]
            rule = Prototypes(X, {a: {q: k for q, k in y[a].items() if k in known} for a in parts[0]}, parts[0])
            seen = lambda k: k in rule.classes
            r = rejection(rule, X, at(parts[1], seen), at(parts[2], seen), at(by[c], lambda k: k == c))
            out.append(dict(r, unknown=str(c), draw=d, known=[str(k) for k in rule.classes], assets=[len(p) for p in parts] + [len(by[c])], status="rejection"))
    return out


# few-shot protocol

def draws(assets, seed, budgets=BUDGETS, repeats=DRAWS):
    """Nested support sets per draw, with the assets that judge them. A budget that the pool cannot give is reported as unsupported.

    Every draw judges on another part of the target assets, so that all of them are forecast; within a draw every budget and method sees the same ones. A part
    is as large as the largest budget allows, at most half of the assets.
    """
    n = len(assets)
    size = max(1, min(n // 2, n - max(budgets)))
    order = [assets[int(i)] for i in common.manifests.stream(seed, what="target evaluation", dataset=assets[0].dataset).permutation(n)]
    parts, out = [order[i:i + size] for i in range(0, n - size + 1, size)], []
    for d in range(repeats):
        held = parts[d % len(parts)]
        rng = common.manifests.stream(seed, what="support draws", dataset=assets[0].dataset, draw=d)
        out += [dict(v, draw=d, evaluation=tuple(held)) for v in common.splits.support_draws(list(assets), list(budgets), 1, rng, set(held))]
    return out


def few_shot(X, y, drawn, methods):
    """methods {name: function(X, y, support) -> rule}. drawn: `draws`. Rows for every draw, budget and method on identical support and evaluation assets"""
    out = []
    for d in drawn:
        for name, make in methods.items():
            row = dict(draw=d["draw"], budget=d["size"], method=name, support=None if d["assets"] is None else [a.key for a in d["assets"]])
            if not d["supported"]:
                out.append(dict(row, status="unsupported", reason="pool_exhausted"))
                continue
            if d["size"] == 0:
                out.append(dict(row, status="unsupported", reason="no_label_compatible_output"))
                continue
            try:
                rule = make(X, y, d["assets"])
            except common.contracts.Unsupported as e:
                out.append(dict(row, status="unsupported", reason=e.code))
                continue
            shown = defaultdict(set)
            for a in d["assets"]:
                for c in set(y.get(a, {}).values()):
                    shown[c].add(a.key)
            out.append(dict(row, status="scored", classes={str(c): len(v) for c, v in sorted(shown.items())}, per_asset=classify(rule, X, y, d["evaluation"])))
    return out


def adapt(base, scales, study, support, evaluation, method, schedule, seed, tasks=None, device="cpu", **more):
    """A model for the target after its labelled support assets, by one way of `config.TUNED`: (model, study of the target). No validation: the number of
    epochs is fixed beforehand. Without support the pretrained model answers as it is.

    Heads that the source shares with the target start from their fitted weights; the others are new, with bins and scales from the support assets.
    """
    from .config import TUNED
    from .study import Study
    from .train import Model, horizons_of
    how, rank, start = TUNED[method]
    d = evaluation[0].dataset
    if not support:
        if start == "scratch":
            raise common.contracts.Unsupported("no_support", "nothing to learn from")
        scope = common.splits.FitScope("transfer", study.train_scope.fit, tuple(evaluation))  # everything it knows comes from the source
        return base, Study({d: study.cohorts[d]}, scope, study.readers, tasks, (), dataclasses.replace(scales, scope=scope.digest), study.derived)
    scope = common.splits.FitScope("transfer", tuple(support), tuple(evaluation))
    own = Study({d: study.cohorts[d]}, scope, study.readers, tasks, (), None, study.derived)
    if start == "pretrained":  # scales belong to the checkpoint; only a clock that it never saw comes from the support assets
        fitted = dataclasses.replace(scales, scope=scope.digest, clock={**own.fitted.clock, **scales.clock})
        own = Study(own.cohorts, scope, study.readers, tasks, (), fitted, study.derived)
    try:
        fits = dict(own.supervision.fits)
    except ValueError as e:
        raise common.contracts.Unsupported("support_without_variation", str(e))
    if not fits:
        raise common.contracts.Unsupported("no_support", "no labelled support asset")
    if start == "pretrained":
        fits |= {k: f for k, f in base.fits.items() if registry.task(k).covers(d)}
    torch.manual_seed(common.manifests.stream_seed(seed, what="target model", start=start))
    model = Model(base.config, fits, horizons_of(fits, True))
    if start == "pretrained":
        mine = model.state_dict()
        model.load_state_dict({k: v for k, v in base.state_dict().items() if k in mine and mine[k].shape == v.shape}, strict=False)
        lost = [k for k in mine if k.startswith(("backbone.", "queries.", "router.")) and (k not in base.state_dict() or base.state_dict()[k].shape != mine[k].shape)]
        if lost:
            raise ValueError(f"the checkpoint does not fit the target model: {lost[:3]}")
    tune(model, own, schedule, seed, how, rank or 8, None, device, rate="new" if start == "scratch" else "adapter", **more)
    return model, own


def judged(model, study, device="cpu", chunk=32):
    """{task: {asset: mean proper loss}} of the forecasts of the evaluation assets. All forecasts are made before a label is read."""
    from .heads import losses
    from .targets import Supervision
    found, out = [], defaultdict(dict)
    model.eval()
    with torch.no_grad(), common.labels.inference():
        for a in study.scope.predict:
            reveals = study.reveals(a)
            for i in range(0, len(reveals), chunk):
                b = study.pack(reveals[i:i + chunk]).to(device)
                found.append((a, b.query_ids, {k: v.double().cpu() for k, v in model(b).params.items()}))
    labels, by = Supervision(common.splits.FitScope("transfer", study.scope.predict, ()), study.cohorts.values(), study.tasks, ()), defaultdict(list)
    for a, ids, params in found:
        for k, p in params.items():
            t = registry.task(k)
            if k in labels.rows:
                l = losses(t, model.fits[k], p, labels.batch(ids, [t])[k])[:, 0]
                by[k, a.key] += l[torch.isfinite(l)].tolist()
    for (k, a), v in by.items():
        if v:
            out[k][a] = float(np.mean(v))
    return dict(out)


def few_shot_tuned(base, scales, study, drawn, methods, schedule, seed, tasks=None, device="cpu", **more):
    """The same protocol as `few_shot` for every task of the target, with the ways of `config.TUNED`"""
    from .config import TUNED
    out = []
    for d in drawn:
        done = None
        for name in methods:
            row = dict(draw=d["draw"], budget=d["size"], method=name, support=None if d["assets"] is None else [a.key for a in d["assets"]])
            if not d["supported"]:
                out.append(dict(row, status="unsupported", reason="pool_exhausted"))
                continue
            try:
                if d["size"] or TUNED[name][2] == "scratch":
                    found = judged(*adapt(base, scales, study, d["assets"], d["evaluation"], name, schedule, seed, tasks, device, **more), device)
                else:  # nothing to tune on: all pretrained ways are the same model
                    found = done = done or judged(*adapt(base, scales, study, (), d["evaluation"], name, schedule, seed, tasks, device), device)
            except common.contracts.Unsupported as e:
                out.append(dict(row, status="unsupported", reason=e.code))
                continue
            if not found:
                out.append(dict(row, status="unsupported", reason="no_label_compatible_output"))
            out += [dict(row, status="scored", task=t, per_asset={a: dict(loss=v) for a, v in per.items()}) for t, per in sorted(found.items())]
    return out


# shared and local utility

CHOICES = ("shared", "local", "both", "none")


def utility_data(model, study, table, assets, seed, replays=(0,), device="cpu", chunk=16):
    """{asset: (Predicted of the frozen shared field, realized gains [N, G, 12])} for the queries with a label"""
    from .study import replay_of
    from .train import utility_only
    out = {}
    with torch.no_grad():
        for a in assets:
            parts = []
            for r in replays:
                reveals = study.reveals(a, None, replay_of(study.cohorts[a.dataset], a, seed, r))
                keep = [i for i, v in enumerate(reveals) if (v.sight.query_id, r) in table.rows]
                for i in range(0, len(keep), chunk):
                    b = study.pack([reveals[j] for j in keep[i:i + chunk]]).to(device)
                    p = utility_only(model, b).predicted
                    parts.append((p, table.batch(a.dataset, b.query_ids, [r] * len(b), device)[0]))
            if parts:
                cat = lambda name: torch.cat([getattr(p, name) for p, _ in parts])
                out[a] = (dataclasses.replace(parts[0][0], **{f.name: cat(f.name) for f in dataclasses.fields(parts[0][0]) if getattr(parts[0][0], f.name) is not None}), torch.cat([g for _, g in parts]))
    return out


def _stack(data, assets):
    """Support of a ridge fit: features, residuals, one equal weight per asset"""
    f = torch.cat([data[a][0].features for a in assets])
    residual = lambda shared: torch.cat([data[a][1] - shared * data[a][0].gain.double() for a in assets])
    w = torch.cat([torch.full(data[a][1].shape[:2], 1.0 / len(data[a][1]), dtype=torch.float64, device=f.device) for a in assets])
    return f, residual, w


def adapted(adapter, data, support, choice):
    """Function Predicted -> Predicted for one choice of borrowing"""
    if choice not in CHOICES:
        raise ValueError(choice)
    share = 0.0 if choice in ("local", "none") else 1.0
    if choice in ("shared", "none") or not support:
        return lambda p: adapter.apply(p, p.features.new_zeros(p.features.shape[1], p.features.shape[-1]), share)
    f, residual, w = _stack(data, support)
    c = adapter.fit(f, residual(share), w)
    return lambda p: adapter.apply(p, c, share)


def utility_error(p, gain):
    """Mean squared error of the gain over its valid edges, equal weight per ask"""
    ok = torch.isfinite(gain)
    e = torch.where(ok, (torch.where(ok, gain, torch.zeros_like(gain)) - p.gain.double()) ** 2, torch.zeros_like(gain))
    n = ok.sum((0, 2))
    return (e.sum((0, 2)) / n.clamp(min=1))[n > 0].mean()


def choose(adapter, data, support):
    """How much to borrow, decided on the support assets alone by leaving one of them out. Fewer than two: the shared utility. Ties: the first of CHOICES."""
    if len(support) < 2:
        return "shared", {}
    with torch.no_grad():
        score = {c: float(np.mean([float(utility_error(adapted(adapter, data, [b for b in support if b != a], c)(data[a][0]), data[a][1])) for a in support])) for c in CHOICES}
    return min(CHOICES, key=lambda c: (score[c], CHOICES.index(c))), score


def episodes(adapter, data, domain, seed, steps=200, budgets=(1, 2, 4), rate=0.05):
    """Learn the strength of the ridge over episodes: hold one domain out, adapt on a few of its assets, judge on its others.

    data as from `utility_data` with a field that was fitted without the assets; domain {asset: name}. Returns the history of the loss.
    """
    by = defaultdict(list)
    for a in data:
        by[domain[a]].append(a)
    usable = {d: sorted(v, key=lambda a: a.key) for d, v in by.items() if len(v) >= 2}
    if not usable:
        raise common.contracts.Unsupported("no_domain_with_two_assets")
    opt, out = torch.optim.Adam(adapter.parameters(), lr=rate), []
    for i in range(steps):
        rng = common.manifests.stream(seed, what="episode", number=i)
        d = sorted(usable)[int(rng.integers(len(usable)))]
        order = [usable[d][int(j)] for j in rng.permutation(len(usable[d]))]
        n = min(int(rng.choice(budgets)), len(order) - 1)
        rule = adapted(adapter, data, order[:n], "both")
        loss = torch.stack([utility_error(rule(data[a][0]), data[a][1]) for a in order[n:]]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        out.append(float(loss.detach()))
    return out


def learned(data, source, target, domain, seed, **more):
    """(a LocalAdapter, how it was made). Its strength is learned over episodes on the assets of `source` alone; an asset of the target never takes part, nor do its labels. Without a
    source domain of two assets the default strength stays, and the record says why.

    The field below is the one of the campaign: it was fitted on the source assets too. What it leaves over there is smaller than on a new asset, so the correction may look less useful
    than it is and come out too weak (a large strength of the ridge). A field without the episode's assets would need new fits. The default strength is therefore reported beside it.
    """
    from .gains import LocalAdapter
    adapter, mine = LocalAdapter(), {a: data[a] for a in source if a in data and a not in set(target)}
    try:
        course = episodes(adapter, mine, domain, seed, **more)
    except common.contracts.Unsupported as e:
        return LocalAdapter(), dict(learned=False, reason=e.code)
    mean = lambda v: float(np.mean(v)) if v else None
    return adapter, dict(learned=True, source=len(mine), source_domains=len({domain[a] for a in mine}), episodes=len(course), first=mean(course[:20]), last=mean(course[-20:]), seen_by_the_field=True)


def utility_transfer(adapter, data, assets, seed, budgets=BUDGETS, repeats=DRAWS):
    """Error of the utility on evaluation assets for every budget and way of borrowing, and what the automatic choice would have taken"""
    out = []
    for d in draws(assets, seed, budgets, repeats):
        evaluation = d["evaluation"]
        if not d["supported"]:
            out.append(dict(draw=d["draw"], budget=d["size"], status="unsupported", reason="pool_exhausted"))
            continue
        support = [a for a in d["assets"] if a in data]
        with torch.no_grad():
            errors = {c: {a.key: float(utility_error(adapted(adapter, data, support, c)(data[a][0]), data[a][1])) for a in evaluation if a in data} for c in CHOICES}
        picked, score = choose(adapter, data, support)
        out.append(dict(draw=d["draw"], budget=d["size"], status="scored", errors=errors, chosen=picked, support_score=score))
    return out
