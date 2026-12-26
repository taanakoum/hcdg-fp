"""From one scope to a fitted arm, and from a visible prefix to its forecast (V4, I.1).

Records go through the immutable prefix builder, the frozen reader and the calibrator of V3.1; V4 starts at the readings. An arm needs
the stages `static`, `relaxation`, `dynamics` and `reader` of V3.1 for the same scope and seed, and names them by digest. Nothing here opens the
outcome store: the labels of the training tools come in through the scoped registry that V3.1 uses, those of the forecast tool never do.
"""

import dataclasses
import hashlib
import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from p14_common.contracts import ContractError, EvidenceLineage, Prediction, TaskSupport, digest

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
from .history import Inputs, group
from .model import FitRegistry, build_model
from .paths import draws, rollout
from .state import Latent, Scales
from .tools import Errors, real

VERSIONS = dict(synthetic=1, observation=1, proposal=1, joint=1, final=1, bridge=1)  # raised when the code of a stage changes its result
WIDTH = 28  # numbers per reading beside its description
LIFE = 2  # paths simulated for the life curve per path that is stored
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


def upstream(scope, config, seed, stages, dataset, store, labels, records=None, links=None, log=print):
    got = train.fit(scope, config, seed, stages, dataset, store, labels, records, links, log, until="reader")
    dyn, *_ = train.fit_dynamic_stages(scope, got.data, config, seed, stages, lambda m: None)
    got.data.baseline = got.data.fitted_reader["baseline"]
    return Upstream(got.data, dyn, train.process_of(dyn).requires_grad_(False), got.report, config)


def registry(up, store):
    """References and scales of the training tools. The dispersion of A4.1 is that of V3.1 at the median rate; a jump is as large at first."""
    p, d = up.process, up.data
    rate = float(torch.exp(p.mu.detach()))
    w0, sd = float(p.w0_mean), float(p.w0_sd)
    kappa = max(p.spec.kappa * (rate if p.spec.dispersion == "rate" else 1.0), 0.05)
    baseline = tuple(tuple(float(v) for v in row) for row in d.baseline.weights)
    width = WIDTH + next(iter(d.fitted_reader["vector"].values())).shape[1]
    return FitRegistry(d.dataset, d.scope.digest, tuple(a.key for a in d.assets), d.reader_digest, getattr(store, "digest", ""), width, len(d.events[0].context),
                       Scales(100.0, rate, kappa, max(kappa, 1.0), max(w0, 5.0)), (w0, sd), (float(d.sigma), 5.0), baseline)


class Exchange:
    """Predicted changes of another tool at the same predicted damage (arm `shuffled_rate`): right in distribution, wrong in content."""

    def __init__(self, tools):
        self.bank = {}
        for t, (e, p) in enumerate(zip(tools.events, tools.proxies)):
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

    def forecaster(self, store, **about):
        return Forecaster(self, store, **about)


def fit_arm(config, arm, scope, seed, stages, v31, dataset, store, labels, records=None, links=None, device="cpu", log=print, epochs=None):
    """config: config.Config. arm: a name of arms.yaml with version 4. v31: settings of the V3.1 candidate behind the readings. epochs: caps per
    stage that replace those of losses.yaml, for fixtures only; they enter the identity."""
    settings = config.arm(arm)
    if settings["version"] != "4":
        raise ContractError(f"{arm} is an arm of version {settings['version']} and runs through the code of V3.1")
    if epochs:
        settings["losses"]["stages"] = {k: dict(v, epochs=epochs.get(k, v["epochs"])) for k, v in settings["losses"]["stages"].items()}
    up = upstream(scope, v31, seed, stages, dataset, store, labels, records, links, log)
    if settings["route"] == "end_to_end":
        from .end_to_end import fit_end_to_end
        return fit_end_to_end(config, arm, settings, up, scope, seed, stages, store, device, log)
    return fit_staged(config, arm, settings, up, scope, seed, stages, store, device, log)


def getter(stages, about, log, arm):
    def get(name, key, work):
        stage = name.removeprefix("v4-")
        content, d, seconds = stages.get(name, digest([name, VERSIONS[stage], key]), dict(about, arm=arm), work)
        log(f"{arm} {name} {seconds} s")
        return content, d
    return get


def fit_staged(config, arm, settings, up, scope, seed, stages, store, device, log, order=training.STAGES[:4], tools=None):
    data, hardware = up.data, config.hardware
    tools = tools or real(data, up.process, seed)
    exchange = Exchange(tools) if settings["emission"]["shuffled_rate"] else None
    if exchange:
        tools.proxies = [exchange(e, p, t) for t, (e, p) in enumerate(zip(tools.events, tools.proxies))]
    fit = registry(up, store)
    dtype = torch.float64 if hardware["networks"] == "float64" else torch.float32
    make = lambda: build_model(settings, fit, data.reader_digest, scope.digest, seed, dtype)
    about = dict(scope=scope.digest, config_digest=digest(settings), dataset=data.dataset, seed=seed, fit=sorted(a.key for a in scope.fit), units=fit.units, parents=[data.reader_digest])
    get = getter(stages, about, log, arm)
    base = [fit.digest, hardware["networks"], settings["emission"]["shuffled_rate"]]
    model, report, last = training.fit(make, tools, settings, settings["cross"], seed, lambda n, k, w: get(n, [*base, *k], w), lambda m: log(f"{arm} seed {seed}: {m}"), order,
                                       baseline=data.baseline, scaler=data.scaler, width=data.scale, sigma=data.sigma, limit=data.limit,
                                       source=(Errors.of(tools, data.baseline), up.process), device=device, recompute=hardware["checkpoint_gradients"] and str(device) != "cpu")
    out = assembled(settings, arm, model, up, tools, scope, seed, report, last, exchange, device)
    if any(data.remaining()):
        content, d = get("v4-bridge", [*base, last, "bridge"], lambda: fit_bridge(out, seed, device))
        out.parts.bridge = content["bridge"]
        out.parts.digest = digest([out.parts.digest, d])
        out.report["bridge"] = content["numbers"]
    return out


def assembled(settings, arm, model, up, tools, scope, seed, report, last, exchange=None, device="cpu"):
    data, rd = up.data, up.data.fitted_reader
    reader = rd["reader"]
    if isinstance(reader, readers.NeuralReader):
        reader.scaler = data.scaler
    name = digest(settings)
    parts = Parts(scope, data.dataset, None, None, reader, data.baseline, rd["calibrator"], data.scaler, grade_sigma=data.sigma, grade_nu=5.0, seed=seed, config_digest=name,
                  digest=digest([scope.digest, name, seed, arm, last, data.reader_digest]), name=arm, offsets=data.offsets)
    parts.path_scale = data.scale
    out = Fitted(model.to(device), parts, dict(up.report, v4=report, parameters=model.count(), registry=dataclasses.asdict(model.fit_registry), arm=arm), up, tools, exchange)
    if model.dynamics.adapter is not None:
        out.support = embedding(model, tools, range(len(tools.events)), data.scaler, device)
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
        lo, hi = model.history(Inputs.of([e], [p], data.scaler, SCALE, device, model.dynamics.dtype))
        tl = group([e], [p], lo, hi, model.sources, device=device)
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

    def __init__(self, fitted, store, quality=None, draws=2048, anchors=None, device=None, fresh=False, adjust=None, chunk=4096, memo=None):
        """adjust: (events, proxies) -> the same as a circumstance changes them (circumstances.py). memo: shared by forecasters of one model."""
        self.fitted, self.model, self.parts, self.store, self.quality = fitted, fitted.model, fitted.parts, store, quality or {}
        self.draws, self.anchors, self.fresh, self.change, self.chunk, self.sessions, self.memo = draws, anchors, fresh, adjust, chunk, {}, memo
        self.device = device or next(fitted.model.parameters()).device
        self.scope, self.digest, self.config_digest, self.seed = fitted.parts.scope, fitted.parts.digest, fitted.parts.config_digest, fitted.parts.seed

    def timeline(self, prefix):
        """encode: the visible prefix as compiled events, calibrated readings and release groups."""
        p, dyn = self.parts, self.model.dynamics
        events = compile_events(prefix, SOURCES[p.dataset], self.quality, p.context)
        prox = proxies(p, events, {i: prefix.payload(self.store, i) for i in events.ids})
        if self.change is not None:
            events, prox = self.change(events, prox)
        if self.fitted.exchange is not None:
            prox = self.fitted.exchange(events, prox)
        lo, hi = self.model.history(Inputs.of([events], [prox], p.scaler, SCALE, self.device, dyn.dtype))
        return events, prox, group([events], [prox], lo, hi, self.model.sources, key=p.digest, device=self.device)

    def state(self, prefix):
        """(result of the filter, timeline, events, proxies) at the cutoff."""
        events, prox, tl = self.timeline(prefix)
        key = prefix.query.asset.key
        known = (self.digest, key, tl.keys)
        if self.memo is not None and known in self.memo:
            return self.memo[known], tl, events, prox
        self.model.dynamics.adapt(self.fitted.support)
        s = self.sessions.get(key)
        if s is None or self.fresh:
            s = self.sessions[key] = Session(self.model.final(), Noise(self.seed, self.device, asset=key, stage="v4-filter"))
        out = s.advance(tl)
        if self.memo is not None:
            self.memo[known] = replace(out, checkpoints={}, gains=[], lefts=[], discrete=[])
        return out, tl, events, prox

    def present(self, prefix):
        """(weighted states [1, P], log weights, equal draws of them, anchor, the rest of `state`) at the cutoff."""
        q = prefix.query
        out, tl, events, prox = self.state(prefix)
        x, lw, noise = replace(out.last.x, bias=None), out.last.logw, Noise(self.seed, self.device, query=q.query_id, stage="v4-forecast")
        anchor = None if self.anchors is None else self.anchors.get(q.query_id)
        if self.anchors is not None and anchor is None:
            raise NumericsError("no reading of the present wear")
        if anchor is not None:
            lw = lw + log_grade(torch.full((1, 1), float(anchor), dtype=lw.dtype, device=lw.device), x.W[..., 0], self.parts.grade_sigma, self.parts.grade_nu)
            lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        y, _ = draws(x, lw, LIFE * self.draws, noise.at(use="pick"))
        return x, lw, y, anchor, (out, tl, events, prox)

    def future(self, y, tl, noise):
        """(wear at GRID[1:] [paths, G - 1], first passage brackets [limit, paths]) after the cutoff, from the generative law alone."""
        dyn, s, ctx = self.model.dynamics, tl.s[:, -1:], self.model.dynamics.context(tl.C[:, -1].to(self.model.dynamics.dtype))
        near, paths, low, high = GRID[-1] / 1000, [], [], []
        for c in range(0, y.shape[1], self.chunk):
            part, n = y.map(lambda t: t[:, c:c + self.chunk]), noise.at(chunk=c)
            a = rollout(dyn, part, ctx, s, GRID[1:] / 1000, n.at(use="path"), LIMITS)
            b = rollout(dyn, a.end, ctx, s + near, [HORIZON - near], n.at(use="life"), LIMITS, until_passed=True)
            seen = torch.isfinite(a.high)
            paths.append(a.wear[0])
            low.append(torch.where(seen, a.low, near + b.low)[:, 0])
            high.append(torch.where(seen, a.high, near + b.high)[:, 0])
        return torch.cat(paths), torch.cat(low, 1), torch.cat(high, 1)

    @torch.no_grad()
    def forecast(self, prefix, scenario, rng):
        q, p, dyn = prefix.query, self.parts, self.model.dynamics
        x, lw, y, anchor, (out, tl, events, prox) = self.present(prefix)
        noise = Noise(p.seed, self.device, query=q.query_id, stage="v4-forecast")
        path, low, high = self.future(y, tl, noise)
        W0 = y.W[0, :, 0]
        change = (torch.cat([W0[:, None], path], 1) - (W0[:, None] if anchor is None else float(anchor)))[::LIFE]
        e = student(noise.at(use="later"), (self.draws, 3), p.grade_nu) * p.grade_sigma
        if anchor is None:
            e = e - student(noise.at(use="now"), (self.draws, 1), p.grade_nu) * p.grade_sigma
        curves = survival_from_hits(low, high)
        curve = curves[LIMITS.index(LIMIT)].cpu().numpy()
        arrays = dict(survival=curve, survival_edges=EDGES, grid=GRID, change=np.round(change.cpu().numpy(), 2), noise=np.round(e.cpu().numpy(), 2), survival_90=curves[0].cpu().numpy()[::5],
                      survival_130=curves[2].cpu().numpy()[::5], wear_quantiles=torch.quantile(W0, torch.tensor(QUANTILES, dtype=W0.dtype, device=W0.device)).cpu().numpy(),
                      reading_error=np.array([p.grade_sigma, p.grade_nu, float(anchor is not None)]))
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
        support = (*supported(point), TaskSupport("evidence", seen, None if seen else "no_valid_measurement"))  # without a reading the forecast is that of the prior and the clock
        d = sizes(out) | dict(recomputed=out.recomputed, regimes=[round(mean(x.k == j), 4) for j in range(dyn.design.regimes)], disagreement=disagreement(events, prox), first_passage_kept_apart=True)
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

