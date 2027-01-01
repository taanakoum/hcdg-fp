"""From one scope to a fitted arm, and from a visible prefix to its forecast (V4, I.1).

Records go through the immutable prefix builder, the frozen reader and the calibrator of V3.1; V4 starts at the readings. An arm needs
the stages `static`, `relaxation`, `dynamics` and `reader` of V3.1 for the same scope and seed, and names them by digest. Nothing here opens the
outcome store: the labels of the training tools come in through the scoped registry that V3.1 uses, those of the forecast tool never do.

The training tools that choose the numbers of epochs are left out of everything in that round, V3.1 included: the stages above are fitted a second
time without them (`nested`), and their readings come from that reader as those of any tool it has not seen.
"""

import copy
import dataclasses
import hashlib
import math
import os
from dataclasses import dataclass, field, replace

import numpy as np
import torch

from p14_common.contracts import ContractError, EvidenceLineage, Prediction, TaskSupport, digest
from p14_common.splits import FitScope

from .. import readers, train
from ..evaluate import GRID, LIMITS, QUANTILES, Parts, disagreement, proxies, supported
from ..observations import SOURCES, compile_events
from ..path_scores import student
from ..process import LIMIT, Noise, NumericsError
from ..smc import log_grade
from ..survival import EDGES, EndpointBridge, summary, survival_from_hits
from . import training
from .emissions import SCALE
from .filter import Session, sizes
from .history import WIDTH, Inputs, group
from .model import FitRegistry, build_model
from .paths import draws, rollout
from .state import Latent, Scales, conditioned, strata
from .tools import Errors, real

VERSIONS = dict(synthetic=4, observation=4, proposal=3, joint=5, final=5, bridge=1)  # raised when the code of a stage changes its result; sources.py catches what this forgets
LIFE = 2  # paths simulated for the life curve per path that is stored
MORE = (1, 2, 4, 8)  # times as many particles, one after the other, while strata of the matched regime are empty
HORIZON = 15.0  # ks


# before V4

@dataclass
class Upstream:
    """What V3.1 gives: training data with a fitted reader, and the physical process of the raw readings."""
    data: train.TrainingData
    dynamics: dict
    process: object
    report: dict
    config: dict
    again: object = None  # FitScope -> the same for another split of the same tools
    inner: object = None  # of a nested one: the fit without the tools left out, as it is
    nests: dict = field(default_factory=dict)  # the nested ones that were asked for
    used: tuple = ()  # (stage, digest) of the checkpoints behind it
    asked: set = field(default_factory=set)  # those of `nests` that the present arm needs

    def registry(self, store):
        return registry(self.inner or self, store)


def upstream(scope, config, seed, stages, dataset, store, labels, records=None, links=None, log=print):
    before = len(stages.used)
    got = train.fit(scope, config, seed, stages, dataset, store, labels, records, links, log, until="reader")
    dyn, *_ = train.fit_dynamic_stages(scope, got.data, config, seed, stages, lambda m: None)
    d = got.data
    d.baseline, d.reader_settings = d.fitted_reader["baseline"], config["reader"]
    if isinstance(d.fitted_reader["reader"], readers.NeuralReader):
        d.fitted_reader["reader"].scaler = d.scaler
    return Upstream(d, dyn, train.process_of(dyn).requires_grad_(False), got.report, config, lambda other: upstream(other, config, seed, stages, dataset, store, labels, records, links, log), used=tuple(stages.used[before:]))


def inner_scope(scope, held):
    """The split in which the training tools with the numbers `held` are left out: predicted, never fitted."""
    return FitScope("nested", tuple(a for i, a in enumerate(scope.fit) if i not in held), tuple(scope.fit[i] for i in held), (*scope.predict, *scope.sealed), scope.fold)


def nested(up, held):
    """Upstream over the same tools in the same order, but with every fitted thing from the tools outside `held`: physical process, reader, calibration,
    references and scales. A tool left out is read by the finished reader of the others, as a tool to be forecast is."""
    if up.data.offsets is not None:
        raise ContractError("offsets of the places are not built for the nested fits of V4")
    if tuple(held) not in up.nests:
        up.nests[tuple(held)] = _nested(up, held)
    up.asked.add(tuple(held))
    return up.nests[tuple(held)]


def _nested(up, held):
    inner = up.again(inner_scope(up.data.scope, held))
    own, d = inner.data, copy.copy(up.data)
    parts = Parts(own.scope, own.dataset, None, None, own.fitted_reader["reader"], own.baseline, own.fitted_reader["calibrator"], own.scaler)
    rd = {k: dict(own.fitted_reader[k]) for k in ("z", "sd", "vector")}
    for t in held:
        e = d.events[t]
        p = proxies(parts, e, {i: d.store[i] for i in e.ids})
        rd["z"][e.asset], rd["sd"][e.asset], rd["vector"][e.asset] = p.z, p.sd, p.vector
    d.fitted_reader = dict(own.fitted_reader, **rd)
    d.scope, d.scaler, d.sigma, d.scale, d.baseline, d.reader_digest, d.life = own.scope, own.scaler, own.sigma, own.scale, own.baseline, own.reader_digest, None
    return Upstream(d, inner.dynamics, inner.process, inner.report, inner.config, inner.again, inner, used=inner.used)


def registry(up, store):
    """References and scales of the training tools. The dispersion of A4.1 is that of V3.1 at the median rate; a jump is as large at first."""
    p, d = up.process, up.data
    rate = float(torch.exp(p.mu.detach()))
    w0, sd = float(p.w0_mean), float(p.w0_sd)
    kappa = max(p.spec.kappa * (rate if p.spec.dispersion == "rate" else 1.0), 0.05)
    baseline = tuple(tuple(float(v) for v in row) for row in d.baseline.weights)
    positive_wear = [v[np.isfinite(v) & (v > 0)] for v in d.grades]
    if not any(len(v) for v in positive_wear):
        raise ContractError("the fit contains no positive wear for the network scale")
    wear_ref = float(np.median([np.quantile(v, 0.9) for v in positive_wear if len(v)]))
    width = WIDTH + next(iter(d.fitted_reader["vector"].values())).shape[1]
    return FitRegistry(d.dataset, d.scope.digest, tuple(a.key for a in d.assets), d.reader_digest, getattr(store, "digest", ""), width, len(d.events[0].context),
                       Scales(wear_ref, rate, kappa, max(kappa, 1.0), max(w0, 5.0)), (w0, sd), (float(d.sigma), 5.0), baseline)


class Exchange:
    """Predicted changes of another tool at the same predicted damage (arm `shuffled_rate`): right in distribution, wrong in content. use: numbers of
    the tools that may lend theirs."""

    def __init__(self, tools, use):
        self.bank = {}
        for t in use:
            e, p = tools.events[t], tools.proxies[t]
            for i in np.flatnonzero(np.isfinite(p.z).all(1)):
                self.bank.setdefault(int(e.src[i]), []).append((t, p.z[i], p.sd[i]))

    def __call__(self, e, p, own=None):
        z, sd = p.z.copy(), p.sd.copy()
        for i in range(len(e.ids)):
            rows = [r for r in self.bank.get(int(e.src[i]), ()) if r[0] != own]
            if not rows or not np.isfinite(z[i]).all():
                continue
            near = sorted(rows, key=lambda r: abs(r[1][0] - z[i, 0]))[:5]
            pick = near[int(hashlib.sha256(e.ids[i].encode()).hexdigest(), 16) % len(near)]
            z[i, 1:], sd[i, 1:] = pick[1][1:], pick[2][1:]
        return replace(p, z=z, sd=sd)


# fit

@dataclass
class Fitted:
    """A fitted arm with everything a forecast needs, all of it from the training tools."""
    model: object
    parts: Parts  # reader, baseline, calibrator, scaler, bridge and the identity of the result
    report: dict
    up: Upstream
    tools: object
    exchange: object = None
    support: object = None  # [tools, 128] of the training tools, for the arm with a support adapter
    rival: object = None  # (kind, network)
    held: tuple = ()  # numbers of the tools that this fit has not seen; empty for the one that forecasts
    watched: object = None  # Fitted of the round without the tools that choose the epochs, for models that are trained on top of this one

    @property
    def train(self):
        return [t for t in range(len(self.tools.events)) if t not in self.held]

    def forecaster(self, store, **about):
        return Forecaster(self, store, **about)


@torch.enable_grad()  # a study may ask for an arm that is not fitted yet, from inside its own no_grad
def fit_arm(config, arm, scope, seed, stages, v31, dataset, store, labels, records=None, links=None, device="cpu", log=print, epochs=None, until=None, known=None):
    """config: config.Config. arm: a name of arms.yaml with version 4. v31: settings of the V3.1 candidate behind the readings. epochs: caps per
    stage that replace those of losses.yaml, for fixtures only; they enter the identity. until: a stage of training.STAGES, a copy of the
    end-to-end arm, "encoders" or "rival"; everything up to it is stored and its report is returned, so that a job can stop there. known: a
    dictionary in which a process keeps the last two upstream fits, for the next arm on the same split."""
    settings = config.arm(arm)
    if settings["version"] != "4":
        raise ContractError(f"{arm} is an arm of version {settings['version']} and runs through the code of V3.1")
    if epochs:
        settings["losses"]["stages"] = {k: dict(v, epochs=epochs.get(k, v["epochs"])) for k, v in settings["losses"]["stages"].items()}
    known, key = {} if known is None else known, (dataset, scope.digest, seed, getattr(store, "digest", ""), type(store).__name__)
    if key not in known:
        while len(known) > 1:
            known.pop(next(iter(known)))
        known[key] = upstream(scope, v31, seed, stages, dataset, store, labels, records, links, log)
    up = known[key]
    up.asked.clear()
    if "rival" in settings:
        out = fit_against(config, arm, settings, scope, seed, stages, v31, dataset, store, labels, records, links, device, log, epochs, known)
        out = out.report["rival"] if until else out
    elif settings["route"] == "end_to_end":
        from .end_to_end import fit_end_to_end
        out = fit_end_to_end(config, arm, settings, up, scope, seed, stages, store, device, log, until)
    else:
        out = fit_staged(config, arm, settings, up, scope, seed, stages, store, device, log, until)
    (out if until else out.report)["checkpoints"] = made_from(up, stages)
    return out


def made_from(up, stages):
    """{stage: digests} of every checkpoint behind an arm: physical processes and readers of its rounds, its own stages, and those of the arms it stands on."""
    out = {}
    for name, d in dict.fromkeys([*up.used, *(v for h in sorted(up.asked) for v in up.nests[h].used), *stages.used]):
        out.setdefault(name, []).append(d)
    return out


def fit_against(config, arm, settings, scope, seed, stages, v31, dataset, store, labels, records, links, device, log, epochs, known):
    """A rival: first the main arm it stands on and the arm that imputes its training paths, then its own stages."""
    from . import rivals
    fitted = lambda name: fit_arm(config, name, scope, seed, stages, v31, dataset, store, labels, records, links, device, log, epochs, None, known)
    base, by = fitted(config.main), settings["rival"].get("imputer", config.main)
    imputer = None if settings["rival"]["kind"] == "direct_survival" or by is None else base if by == config.main else fitted(by)
    if epochs:
        settings["losses"]["rival"] = dict(settings["losses"]["rival"], epochs={k: epochs.get(k, v) for k, v in settings["losses"]["rival"]["epochs"].items()}, updates=epochs.get("updates", settings["losses"]["rival"]["updates"]))
    about = dict(scope=scope.digest, config_digest=digest(settings), dataset=dataset, seed=seed, fit=sorted(a.key for a in scope.fit), units=base.model.fit_registry.units, parents=[base.parts.digest])
    return rivals.fit_rival(base, imputer, settings, arm, seed, getter(stages, about, log, arm), device, lambda m: log(f"{arm} seed {seed}: {m}"))


def getter(stages, about, log, arm):
    def get(name, key, work):
        stage = name.removeprefix("v4-")
        content, d, seconds = stages.get(name, digest([name, VERSIONS.get(stage, 1), key]), dict(about, arm=arm), work)
        log(f"{arm} {name} {seconds} s")
        return content, d
    return get


@dataclass
class Basis:
    """One round of an arm: what it was trained on, and what came out."""
    up: Upstream
    tools: object
    exchange: object
    round: training.Round
    model: object = None
    last: str = ""


def basis(name, settings, up, seed, store, hardware, held=(), watch=True):
    """The round `name` with the tools `held` left out of everything that was fitted before it. watch: they choose the numbers of epochs; or a list of those of
    them that do."""
    mine, train_on = nested(up, held) if held else up, [t for t in range(len(up.data.assets)) if t not in held]
    d, target, shuffled = mine.data, settings["losses"]["event_target"], settings["emission"]["shuffled_rate"]
    tools = real(d, mine.process, seed, target)
    exchange = Exchange(tools, train_on) if shuffled else None
    if exchange:
        tools.proxies = [exchange(e, p, t) for t, (e, p) in enumerate(zip(tools.events, tools.proxies))]
    fit, dtype = mine.registry(store), torch.float64 if hardware["networks"] == "float64" else torch.float32
    about = dict(baseline=d.baseline, scaler=d.scaler, width=d.scale, sigma=d.sigma, limit=d.limit, source=(Errors.of(tools, d.baseline, train_on), mine.process))
    r = training.Round(name, lambda: build_model(settings, fit, d.reader_digest, d.scope.digest, seed, dtype), tools, train_on, list(held) if watch is True else list(watch or ()), about, [fit.digest, hardware["networks"], shuffled, target])
    return Basis(mine, tools, exchange, r)


def rounds_of(settings, up, seed, store, hardware):
    """The round that finds the numbers of epochs and the one that uses them on all tools. Without tools to spare, the caps are used."""
    held = training.held_out(len(up.data.assets), settings["cross"]["monitor"], seed)
    first = [basis("watched", settings, up, seed, store, hardware, held)] if held else []
    return first + ([basis("refit", settings, up, seed, store, hardware)] if settings["cross"]["refit"] or not held else [])


def staged(arm, settings, bases, up, scope, seed, stages, device, log, hardware, order, epochs=None):
    """The stages in `order` for every Basis, whose model and last digest are filled in. Returns the report."""
    data = up.data
    about = dict(scope=scope.digest, config_digest=digest(settings), dataset=data.dataset, seed=seed, fit=sorted(a.key for a in scope.fit), units=bases[-1].round.make().fit_registry.units, parents=[b.up.data.reader_digest for b in bases])
    out, report = training.fit([b.round for b in bases], settings, seed, getter(stages, about, log, arm), lambda m: log(f"{arm} seed {seed}: {m}"), order, epochs, device=device, recompute=recompute(hardware, device))
    for b in bases:
        b.model, b.last = out[b.round.name]
    return report


def recompute(hardware, device):
    """What the backward pass computes again instead of keeping it: 0 nothing, 1 every step, 2 only the walks to the end of a life, which take most of the
    memory. All three give the same numbers; the more is kept, the faster it is. P14_RECOMPUTE says which, as the pilot measured it on this card."""
    how = os.environ.get("P14_RECOMPUTE", "1")
    if how not in ("0", "1", "2"):
        raise ContractError(f"P14_RECOMPUTE is 0, 1 or 2, not {how!r}")
    return int(how) if hardware["checkpoint_gradients"] and str(device) != "cpu" else 0


def fit_staged(config, arm, settings, up, scope, seed, stages, store, device, log, until=None, epochs=None):
    """epochs: known numbers of epochs per stage; then no tools are left out (the end-to-end arm, whose copies have found them)."""
    order = training.STAGES[:4] if until is None else training.STAGES[:training.STAGES.index(until) + 1]
    bases = rounds_of(settings, up, seed, store, config.hardware) if epochs is None else [basis("refit", settings, up, seed, store, config.hardware)]
    report = staged(arm, settings, bases, up, scope, seed, stages, device, log, config.hardware, order, epochs)
    if until is not None:
        return report
    out = assembled(settings, arm, bases[-1], scope, seed, report, device)
    if len(bases) > 1:
        out.watched = assembled(settings, arm, bases[0], bases[0].up.data.scope, seed, report, device)
    data = up.data
    if any(data.remaining()):
        get = getter(stages, dict(scope=scope.digest, config_digest=digest(settings), dataset=data.dataset, seed=seed), log, arm)
        content, d = get("v4-bridge", [bases[-1].last, out.parts.digest, "bridge"], lambda: fit_bridge(out, seed, device))
        out.parts.bridge = content["bridge"]
        out.parts.digest = digest([out.parts.digest, d])
        out.report["bridge"] = content["numbers"]
    return out


def assembled(settings, arm, basis, scope, seed, report, device="cpu"):
    up, model, data = basis.up, basis.model, basis.up.data
    rd, name = data.fitted_reader, digest(settings)
    if isinstance(rd["reader"], readers.NeuralReader):
        rd["reader"].scaler = data.scaler
    parts = Parts(scope, data.dataset, None, None, rd["reader"], data.baseline, rd["calibrator"], data.scaler, grade_sigma=data.sigma, grade_nu=5.0, seed=seed, config_digest=name,
                  digest=digest([scope.digest, name, seed, arm, basis.last, data.reader_digest]), name=arm, offsets=data.offsets)
    parts.path_scale = data.scale
    out = Fitted(model.to(device), parts, dict(up.report, v4=report, parameters=model.count(), registry=dataclasses.asdict(model.fit_registry), arm=arm), up, basis.tools, basis.exchange, held=tuple(basis.round.left))
    if model.dynamics.adapter is not None:
        out.support = embedding(model, basis.tools, out.train, data.scaler, device)
    return out


@torch.no_grad()
def embedding(model, tools, chosen, scaler, device):
    """[tools, 128]: the context after the last reading of every support tool."""
    ev, px = [tools.events[t] for t in chosen], [tools.proxies[t] for t in chosen]
    _, hi = model.history(Inputs.of(ev, px, scaler, SCALE, device, model.dynamics.dtype))
    return torch.stack([hi[a, max(len(e.ids) - 1, 0)] for a, e in enumerate(ev)])


@torch.no_grad()
def fit_bridge(fitted, seed, device, paths=256):
    """The monotone map from the physical passage to the registered smoothed endpoint, on forecasts of the training tools (V3.1, 4.4)."""
    data, tools, model, rows, curves = fitted.up.data, fitted.tools, fitted.model, [], []
    for t, life in enumerate(data.remaining()):
        if not life:
            continue
        e, p = tools.events[t], tools.proxies[t]
        x = Inputs.of([e], [p], data.scaler, SCALE, device, model.dynamics.dtype)
        lo, hi = model.history(x)
        tl = group([e], [p], lo, model.history.guided(x, hi), model.sources, device=device)
        at, noise = {k: int(e.passes[k]) for k in life}, Noise(seed, device, stage="v4-bridge", tool=t)
        out = model.final(128).run(tl, noise, wanted=sorted(set(at.values())))
        states = [draws(replace(out.early[g][0], bias=None), out.early[g][1], paths, noise.at(use="pick", position=g))[0] for g in at.values()]
        x, s = Latent.cat(states), tl.s[0, list(at.values())][:, None]
        u = rollout(model.dynamics, x, model.dynamics.context(tl.C[0, list(at.values())].to(model.dynamics.dtype)), s, [HORIZON], noise.at(use="life"), (data.limit,), None, False, True)
        curves.append(survival_from_hits(u.low[0], u.high[0]).cpu())
        rows += [(t, y) for y in life.values()]
    with torch.enable_grad():
        b = EndpointBridge().fit(torch.cat(curves), np.array([y for _, y in rows]), readers._equal(np.array([t for t, _ in rows])), EDGES)
    return dict(bridge=b.requires_grad_(False), numbers=[round(float(v), 4) for v in b.raw])


# forecast

class Forecaster:
    """The interface of p14_common: `forecast(prefix, scenario, rng)`. No outcome is within its reach: labels of the forecast tool enter only as
    `anchors`, one measured wear per query in the measured regime, told to every competitor."""

    def __init__(self, fitted, store, quality=None, draws=2048, anchors=None, device=None, fresh=False, adjust=None, chunk=4096, memo=None, damage=None, match=None, steps=None):
        """adjust: (prefix, events, proxies) -> events and proxies as a circumstance changes them (circumstances.py). memo: shared by forecasters
        of one model. damage, match: another Forecaster, the same for all arms, whose draws of the present wear after the shared anchor replace those
        of this one, and dict(step=um, rate=bool): the matched regime, see `matched`. steps: reverse steps of the diffusion rival."""
        self.fitted, self.model, self.parts, self.store, self.quality = fitted, fitted.model, fitted.parts, store, quality or {}
        self.draws, self.anchors, self.fresh, self.change, self.chunk, self.sessions, self.memo = draws, anchors, fresh, adjust, chunk, {}, memo
        self.device, self.damage, self.match, self.steps = device or next(fitted.model.parameters()).device, damage, dict(match or dict(step=0.5, rate=False)), steps
        self.scope, self.digest, self.config_digest, self.seed = fitted.parts.scope, fitted.parts.digest, fitted.parts.config_digest, fitted.parts.seed

    def timeline(self, prefix):
        """encode: the visible prefix as compiled events, calibrated readings and release groups."""
        p, dyn = self.parts, self.model.dynamics
        events = compile_events(prefix, SOURCES[p.dataset], self.quality, p.context)
        prox = proxies(p, events, {i: prefix.payload(self.store, i) for i in events.ids})
        if self.change is not None:
            events, prox = self.change(prefix, events, prox)
        if self.fitted.exchange is not None:
            prox = self.fitted.exchange(events, prox)
        x = Inputs.of([events], [prox], p.scaler, SCALE, self.device, dyn.dtype)
        lo, hi = self.model.history(x)
        return events, prox, group([events], [prox], lo, self.model.history.guided(x, hi), self.model.sources, key=p.digest, device=self.device)

    def state(self, prefix, more=1):
        """(result of the filter, timeline, events, proxies) at the cutoff. more: times as many particles as usual."""
        events, prox, tl = self.timeline(prefix)
        key = prefix.query.asset.key, more
        known = (self.digest, *key, tl.keys)
        if self.memo is not None and known in self.memo:
            return self.memo[known], tl, events, prox
        self.model.dynamics.adapt(self.fitted.support)
        s = self.sessions.get(key)
        if s is None or self.fresh:
            s = self.sessions[key] = Session(self.model.final(more * self.model.settings["filter"]["particles"]), Noise(self.seed, self.device, asset=key[0], stage="v4-filter"))
        out = s.advance(tl)
        if self.memo is not None:
            self.memo[known] = replace(out, checkpoints={}, gains=[], lefts=[], discrete=[])
        return out, tl, events, prox

    def present(self, prefix):
        """(weighted states [1, P], log weights, equal draws of them, anchor, the rest of `state`) at the cutoff. In the matched regime the draws stand
        for the weighted states too, since those have another distribution of the wear."""
        q = prefix.query
        out, tl, events, prox = self.state(prefix)
        x, lw, noise = replace(out.last.x, bias=None), out.last.logw, Noise(self.seed, self.device, query=q.query_id, stage="v4-forecast")
        anchor = None if self.anchors is None else self.anchors.get(q.query_id)
        if self.anchors is not None and anchor is None:
            raise NumericsError("no reading of the present wear")
        if anchor is not None:
            lw = lw + log_grade(torch.full((1, 1), float(anchor), dtype=lw.dtype, device=lw.device), x.W[..., 0], self.parts.grade_sigma, self.parts.grade_nu)
            lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        if self.damage is not None:
            y = self.matched(prefix, noise)
            return y, torch.full(y.k.shape, -math.log(y.k.shape[1]), dtype=lw.dtype, device=lw.device), y, anchor, (out, tl, events, prox)
        y, _ = draws(x, lw, LIFE * self.draws, noise.at(use="pick"))
        return x, lw, y, anchor, (out, tl, events, prox)

    def matched(self, prefix, noise):
        """Draws whose wear is that of `damage`, number by number, and whose other coordinates are drawn from this arm given that wear (V4, II.2).

        The anchor reads the wear alone, so within a stratum the weights before it are the right ones: it is conditioned on once, by the draws.
        While strata that hold draws are empty, or too many draws hang on few particles, the filter runs again with more. What is still empty then takes the nearest particle, is
        counted in `self.overlap` and makes the forecast unsupported for this comparison; its probability is never given to other strata."""
        _, _, base, _, (_, tl, *_) = self.damage.present(prefix)
        host = lambda v: v.detach().double().cpu().numpy()
        wear, uniform = host(base.W[0, :, 0]), host(noise.at(use="matched").uniform((1, base.k.shape[1])))[0]
        data, speed = self.damage.fitted.up.data, lambda model, x, tl: host(model.dynamics.speed(model.dynamics.heads(x, model.dynamics.context(tl.C[:, -1].to(model.dynamics.dtype)))))[0]
        edges, more = strata(max(float(np.nanmax(w)) for w in data.wear), self.match["step"]), {}
        if self.match["rate"]:
            rates = speed(self.damage.model, base, tl)
            inner = np.quantile(rates, np.arange(1, 8) / 8)
            more = dict(rates=rates, rate_edges=np.concatenate([[0.0], np.maximum.accumulate(inner) + 1e-9 * np.arange(7), [np.inf]]))
        for times in MORE:
            out, tl, *_ = self.state(prefix, times)
            x, w = replace(out.last.x, bias=None), host(torch.exp(out.last.logw))[0]
            if more:
                more["rate"] = speed(self.model, x, tl)
            W = host(x.W[0, :, 0])
            m = conditioned(W, w, wear, edges, uniform, **more)
            if not len(m.empty) and m.thin <= 0.05:
                break
        index = m.index.copy()
        for j in np.flatnonzero(index < 0):
            index[j] = np.argmin(np.where(w > 0, np.abs(W - wear[j]), np.inf))
        self.overlap = dict(lost=round(m.lost, 5), thin=round(m.thin, 5), least=round(m.least, 2), particles=times * self.model.settings["filter"]["particles"], strata=len(np.unique(m.stratum)), empty=len(m.empty), **self.match)
        i = torch.as_tensor(index, device=self.device)[None]
        y = x.map(lambda t: torch.gather(t, 1, i.reshape(1, -1, *[1] * (t.dim() - 2)).expand(1, -1, *t.shape[2:])))
        return y.at_wear(base.W.to(y.W))

    def future(self, y, tl, noise, dwell=None):
        """(wear at GRID[1:] [paths, G - 1], first passage brackets [limit, paths]) after the cutoff, from the generative law alone."""
        dyn, s, ctx = self.model.dynamics, tl.s[:, -1:], self.model.dynamics.context(tl.C[:, -1].to(self.model.dynamics.dtype))
        near, paths, low, high = GRID[-1] / 1000, [], [], []
        for c in range(0, y.shape[1], self.chunk):
            part, n = y.map(lambda t: t[:, c:c + self.chunk]), noise.at(chunk=c)
            a = rollout(dyn, part, ctx, s, GRID[1:] / 1000, n.at(use="path"), LIMITS, dwell=dwell)
            b = rollout(dyn, a.end, ctx, s + near, [HORIZON - near], n.at(use="life"), LIMITS, until_passed=True)
            seen = torch.isfinite(a.high)
            paths.append(a.wear[0])
            low.append(torch.where(seen, a.low, near + b.low)[:, 0])
            high.append(torch.where(seen, a.high, near + b.high)[:, 0])
        return torch.cat(paths), torch.cat(low, 1), torch.cat(high, 1)

    def outlook(self, x, lw, y, tl, noise, dwell=None):
        """(times in s, wear at all of them but the first [paths, G - 1], survival at EDGES per limit, what is not supported)."""
        if self.fitted.rival is not None:
            from .rivals import outlook
            return outlook(self.fitted, y, lw, x, tl, noise, self.steps)
        path, low, high = self.future(y, tl, noise, dwell)
        return GRID, path, dict(zip(LIMITS, survival_from_hits(low, high))), ()

    @torch.no_grad()
    def forecast(self, prefix, scenario, rng):
        q, p, dyn = prefix.query, self.parts, self.model.dynamics
        x, lw, y, anchor, (out, tl, events, prox) = self.present(prefix)
        noise = Noise(p.seed, self.device, query=q.query_id, stage="v4-forecast")
        dwell = torch.zeros(dyn.design.regimes, 2, dtype=torch.float64, device=self.device) if self.fitted.rival is None else None
        grid, path, curves, missing = self.outlook(x, lw, y, tl, noise, dwell)
        W0 = y.W[0, :, 0]
        e = student(noise.at(use="later"), (self.draws, 3), p.grade_nu) * p.grade_sigma
        if anchor is None:
            e = e - student(noise.at(use="now"), (self.draws, 1), p.grade_nu) * p.grade_sigma
        curve = curves[LIMIT].cpu().numpy()
        arrays = dict(survival=curve, survival_edges=EDGES, wear_quantiles=torch.quantile(W0, torch.tensor(QUANTILES, dtype=W0.dtype, device=W0.device)).cpu().numpy(),
                      reading_error=np.array([p.grade_sigma, p.grade_nu, float(anchor is not None)])) | {f"survival_{b:g}": v.cpu().numpy()[::5] for b, v in curves.items() if b != LIMIT}
        if path is not None:
            change = (torch.cat([W0[:, None], path], 1) - (W0[:, None] if anchor is None else float(anchor)))[::LIFE]
            arrays |= dict(grid=grid, change=np.round(change.cpu().numpy(), 2), noise=np.round(e.cpu().numpy(), 2))
        if p.bridge is not None:
            arrays["survival_registered"] = p.bridge(torch.as_tensor(curve)[None])[0].detach().numpy()
        w, ctx = torch.exp(lw), dyn.context(tl.C[:, -1].to(dyn.dtype))
        h = dyn.heads(x, ctx)
        mean = lambda v: float((w * v).sum())
        now = dict(wear=mean(x.W[..., 0]), rate=mean(dyn.speed(h)))
        now["wear_sd"] = math.sqrt(max(mean((x.W[..., 0] - now["wear"]) ** 2), 0.0))
        now["jumps_per_ks"] = mean(h.intensity) if h.intensity is not None else 0.0
        life = summary(curve)
        point = dict(life | now, mean_identified=life["mean"] is not None, mean=life["restricted_mean"], onset=None)
        seen = bool(tl.there.any())
        support = (*supported(point), *missing, TaskSupport("evidence", seen, None if seen else "no_valid_measurement"))  # without a reading the forecast is that of the prior and the clock
        if self.damage is not None:
            support += (TaskSupport("matched", self.overlap["empty"] == 0, None if self.overlap["empty"] == 0 else "no_overlap"),)
        d = sizes(out) | (dict(overlap=self.overlap) if self.damage is not None else {}) | dict(recomputed=out.recomputed, regimes=[round(mean(x.k == j), 4) for j in range(dyn.design.regimes)], disagreement=disagreement(events, prox), first_passage_kept_apart=True)
        if dwell is not None:
            d["regime_dwell"] = [dict(exposure_ks=t, exits=int(n), ks_per_exit=t / n if n else None) for t, n in dwell.tolist()]
        return Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, self.digest, self.config_digest, p.scope.digest, p.seed, scenario, point, support,
                          EvidenceLineage(prefix.lineage.used, prefix.lineage.excluded, prefix.lineage.sources), q.clock_quality, arrays, d)


# the three calls of I.1

def encode(fitted, prefix, store, **about):
    """model.encode(visible): the release groups and both summaries of the history."""
    return Forecaster(fitted, store, **about).timeline(prefix)[2]


def predict(fitted, prefix, store, scenario="natural", rng=None, **about):
    """model.predict(visible, scenario, rng): one immutable distribution record. Labels cannot be read while it runs."""
    from p14_common import api
    return api.predict(prefix, Forecaster(fitted, store, **about), scenario, rng)

