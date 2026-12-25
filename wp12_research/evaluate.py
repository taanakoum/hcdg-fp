"""Forecasts from a frozen model, their seal, and the paired comparison after independent scoring (V3.1, 2.4 and 5)."""

from dataclasses import dataclass, field

import numpy as np
import torch

from p14_common.contracts import EvidenceLineage, Prediction, TaskSupport, digest

from . import progression_targets as targets
from .observations import SOURCES, Calibrator, ChangeBaseline, Proxies, Scaler, build_timeline, compile_events
from .path_scores import student
from .process import LIMIT, Noise, NumericsError
from .replay import Session
from .smc import Filter, Settings, diagnostics, joined, pick
from .survival import EDGES, crossings, grid_paths, summary, survival_from_hits

GRID = np.array([0.0, 125, 160, 200, 240, 275, 325, 400, 475, 725, 800, 875])  # s; every allowed gap lies between two of these
LIMITS = (90.0, 110.0, 130.0)
QUANTILES = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)


@dataclass
class Parts:
    """Everything a forecast needs, fitted on `scope.fit` only."""
    scope: object
    dataset: str
    process: object
    observation: object
    reader: object  # (events, tokens) -> (raw [E, 4], vector [E, D])
    baseline: ChangeBaseline
    calibrator: Calibrator
    scaler: Scaler
    graph: object = None
    proposal: object = None
    bridge: object = None
    grade_sigma: float = 8.0
    grade_nu: float = 5.0
    context: tuple = ()
    hidden: tuple = ()  # coordinates never used by this candidate, by index: (1, 2, 3) hides progression
    settings: Settings = field(default_factory=lambda: Settings(particles=1024, nodes=15))
    seed: int = 17
    config_digest: str = ""
    digest: str = ""
    name: str = "full"


def proxies(parts, events, tokens):
    raw, vector = parts.reader(events, tokens)
    z, sd = parts.calibrator(events.src, raw, SOURCES[parts.dataset])
    return Proxies(z, sd, vector)


def graph_features(events, prox, scaler, z_scale):
    """[E, 4 + 4 + 4 + 16 + D] inputs of the graph: proxies, their presence, their spread, metadata, description."""
    ok = np.isfinite(prox.z)
    return np.concatenate([np.where(ok, prox.z, 0) / z_scale, ok, np.where(np.isfinite(prox.sd), np.log(np.maximum(prox.sd, 1e-3)), 0) / 3, scaler(events.meta), prox.vector], axis=1).astype(np.float32)


def contexts(graph, events, prox, scaler, z_scale, device="cpu"):
    """(h_minus, h_plus) [T, E, 128] for a list of tools."""
    if graph is None:
        return None, None
    E = max(1, *(len(e.ids) for e in events))
    f = [graph_features(e, p, scaler, z_scale) for e, p in zip(events, prox)]
    pad = lambda a, w: np.concatenate([a, np.zeros((E - len(a), w), np.float32)])
    F = torch.as_tensor(np.stack([pad(a, a.shape[1]) for a in f]), device=device)
    M = torch.as_tensor(np.stack([pad(scaler(e.meta).astype(np.float32), 16) for e in events]), device=device)
    C = torch.as_tensor(np.stack([e.context for e in events]).astype(np.float32), device=device)
    return graph(events, F, M, C)


class Forecaster:
    """The six-call interface of p14_common: `forecast(prefix, scenario, rng)`. One session per tool only saves time; see test_a_replay."""

    def __init__(self, parts, store, quality=None, draws=1024, fresh=False, anchors=None, horizon=15.0, device="cpu"):
        """store: event ID -> model input of the reading. anchors: {query ID: um}, wear measured right now and told to every competitor."""
        self.parts, self.store, self.quality, self.draws, self.fresh, self.anchors = parts, store, quality or {}, draws, fresh, anchors
        self.horizon, self.device, self.sessions = horizon, device, {}
        self.scope, self.digest, self.config_digest, self.seed = parts.scope, parts.digest, parts.config_digest, parts.seed

    def timeline(self, prefix):
        p = self.parts
        events = compile_events(prefix, SOURCES[p.dataset], self.quality, p.context)
        prox = proxies(p, events, {i: prefix.payload(self.store, i) for i in events.ids})
        with torch.no_grad():
            lo, hi = contexts(p.graph, [events], [prox], p.scaler, p.observation.scale.cpu().numpy(), self.device) if p.observation is not None else (None, None)
        tl = build_timeline([events], [prox], lo, hi, device=self.device, key=p.digest)
        return events, prox, tl.without(p.hidden) if p.hidden else tl

    def filter(self):
        p = self.parts
        return Filter(p.process, p.observation, p.proposal, p.settings, p.grade_sigma, p.baseline)

    def state(self, prefix):
        """(result of the filter, timeline) at the cutoff."""
        events, prox, tl = self.timeline(prefix)
        key = prefix.query.asset.key
        s = self.sessions.get(key)
        if s is None or self.fresh:
            s = self.sessions[key] = Session(self.filter(), Noise(self.parts.seed, self.device, asset=key, stage="filter"))
        return s.advance(tl), tl, events, prox

    @torch.no_grad()
    def forecast(self, prefix, scenario, rng):
        q, p = prefix.query, self.parts
        out, tl, events, prox = self.state(prefix)
        c, noise = out.last, Noise(p.seed, self.device, query=q.query_id, stage="forecast")
        x, lw = joined(c.x, 1), Filter.combine(c.logw, c.log_z, out.quadrature, 1)
        anchor = None if self.anchors is None else self.anchors.get(q.query_id)
        if self.anchors is not None and anchor is None:
            raise NumericsError("no reading of the present wear")
        if anchor is not None:
            from .smc import log_grade
            lw = lw + log_grade(torch.full((1, 1), float(anchor), dtype=lw.dtype), x.W, p.grade_sigma, p.grade_nu)
            lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        y, _ = pick(x, lw, self.draws, noise.at(what="pick"))
        s, C = tl.s[:, -1:], tl.C[:, -1]
        path = grid_paths(p.process, y, s, torch.as_tensor(GRID[1:] / 1000), noise.at(what="path"), C)[0]
        W0 = y.W[0]
        change = torch.cat([W0[:, None], path], dim=1) - (W0[:, None] if anchor is None else float(anchor))
        e = student(noise.at(what="later"), (self.draws, 3), p.grade_nu) * p.grade_sigma
        if anchor is None:
            e = e - student(noise.at(what="now"), (self.draws, 1), p.grade_nu) * p.grade_sigma
        low, high = crossings(p.process, y, s, self.horizon, noise.at(what="life"), LIMITS, C, longest=max(p.process.spec.max_step, 0.1))
        curves = survival_from_hits(low, high)[:, 0]
        curve = curves[LIMITS.index(LIMIT)].cpu().numpy()
        life = summary(curve)
        arrays = dict(survival=curve, survival_edges=EDGES, grid=GRID, change=np.round(change.cpu().numpy(), 2), noise=np.round(e.cpu().numpy(), 2),
                      survival_90=curves[0].cpu().numpy()[::5], survival_130=curves[2].cpu().numpy()[::5],
                      wear_quantiles=torch.quantile(y.W[0], torch.tensor(QUANTILES, dtype=y.W.dtype, device=y.W.device)).cpu().numpy())
        if p.bridge is not None:
            arrays["survival_registered"] = p.bridge(torch.as_tensor(curve)[None])[0].detach().numpy()
        w = torch.exp(lw)
        rate = p.process.rate(x.u, x.v, C)
        now = dict(wear=float((w * x.W).sum()), rate=float((w * rate).sum()), log_rate_offset=float((w * x.u).sum()), transient=float((w * x.v).sum()))
        now["wear_sd"] = float(torch.sqrt((w * (x.W - now["wear"]) ** 2).sum()))
        point = {k: v for k, v in (life | now).items()}
        point["mean_identified"], point["mean"], point["onset"] = life["mean"] is not None, life["restricted_mean"], None
        d = diagnostics(out) | dict(recomputed=out.recomputed, floored=0)
        lineage = EvidenceLineage(prefix.lineage.used, prefix.lineage.excluded, prefix.lineage.sources)
        support = (TaskSupport("onset", False, "no_independent_annotation"), TaskSupport("mean", life["mean"] is not None, None if life["mean"] is not None else "mass_beyond_the_grid"))
        return Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, self.digest, self.config_digest, p.scope.digest, p.seed, scenario, point, support, lineage,
                          q.clock_quality, arrays, d)


def model_digest(parts, state):
    """Identity of a fitted model from its scope, configuration, seed and numbers."""
    return digest([parts.scope.digest, parts.config_digest, parts.seed, parts.name, state])


def path_protocol(scale, eligible=None):
    from p14_common.artifacts import Protocol
    return Protocol("future wear at 200, 400 and 800 s", "wear_change", targets.NAMES, "path", eligible, tuple(scale))


def event_protocol(eligible=None, kind="retrospective_rul", definition="power-110"):
    from p14_common.artifacts import Protocol
    return Protocol("registered endpoint at 110 um", kind, (definition,), "event", eligible)
