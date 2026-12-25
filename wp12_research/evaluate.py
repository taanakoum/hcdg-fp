"""Forecasts from a frozen model, their seal, and the paired comparison after independent scoring (V3.1, 2.4 and 5)."""

from dataclasses import dataclass, field, replace

import numpy as np
import torch

from p14_common.contracts import EvidenceLineage, Prediction, TaskSupport, digest

from . import progression_targets as targets
from .observations import SOURCES, Calibrator, ChangeBaseline, Proxies, Scaler, build_timeline, compile_events
from .path_scores import student
from .process import LIMIT, Noise, NumericsError
from .replay import Session
from .smc import Filter, Settings, diagnostics, joined, log_grade, pick
from .survival import EDGES, crossings, grid_paths, summary, survival_from_hits

GRID = np.array([0.0, 125, 160, 200, 240, 275, 325, 400, 475, 725, 800, 875,  # s; every allowed gap lies between two of these
                 1000, 1300, 1550, 1800, 2000, 2400, 3200])  # and these reach 16 passes ahead, a diagnostic only
LIMITS = (90.0, 110.0, 130.0)
MORE = 8  # paths simulated for every path that is stored: a life curve in bins of 60 s needs more of them than a score of wear changes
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
    absent: tuple = ()  # source indices that this candidate never uses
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

    def __init__(self, parts, store, quality=None, draws=1024, fresh=False, anchors=None, horizon=15.0, device="cpu", damage=None, memo=None):
        """store: event ID -> model input of the reading. anchors: {query ID: um}, wear measured right now and told to every competitor.
        damage: another Forecaster whose distribution of present wear is used in place of this one's, so that only the rate can differ.
        memo: a dict that several forecasters share. Scenarios that see the same readings then filter them once."""
        self.parts, self.store, self.quality, self.draws, self.fresh, self.anchors = parts, store, quality or {}, draws, fresh, anchors
        self.horizon, self.device, self.sessions, self.damage, self.paths, self.memo = horizon, device, {}, damage, MORE * draws, memo
        self.scope, self.digest, self.config_digest, self.seed = parts.scope, parts.digest, parts.config_digest, parts.seed

    def timeline(self, prefix):
        p = self.parts
        events = compile_events(prefix, SOURCES[p.dataset], self.quality, p.context)
        tokens = {i: prefix.payload(self.store, i) for i in events.ids}
        prox = proxies(p, events, tokens)
        self.whole = events, prox, tokens  # what the rival mechanisms read; nothing outside the prefix
        if p.absent:
            events, keep = events.without(p.absent)
            prox = prox.take(keep)
        events, prox = self.adjust(events, prox)
        with torch.no_grad():
            lo, hi = contexts(p.graph, [events], [prox], p.scaler, p.observation.scale.cpu().numpy(), self.device) if p.observation is not None else (None, None)
        tl = build_timeline([events], [prox], lo, hi, device=self.device, key=p.digest)
        return events, prox, tl.without(p.hidden) if p.hidden else tl

    def adjust(self, events, prox):
        return events, prox

    def filter(self):
        p = self.parts
        return Filter(p.process, p.observation, p.proposal, p.settings, p.grade_sigma, p.baseline)

    def state(self, prefix):
        """(result of the filter, timeline) at the cutoff."""
        events, prox, tl = self.timeline(prefix)
        key, p = prefix.query.asset.key, self.parts
        known = (p.digest, p.seed, repr(p.settings), key, tl.keys)
        if self.memo is not None and known in self.memo:
            return self.memo[known], tl, events, prox
        s = self.sessions.get(key)
        if s is None or self.fresh:
            s = self.sessions[key] = Session(self.filter(), Noise(p.seed, self.device, asset=key, stage="filter"))
        out = s.advance(tl)
        if self.memo is not None:  # what a forecast needs of the result, without the statistics that only the next reading needs
            self.memo[known] = replace(out, early={}, checkpoints={}, last=replace(out.last, x=replace(out.last.x, b=None), path=(), moves=()))
        return out, tl, events, prox

    def present(self, prefix):
        """(weighted states [1, N], log weights, equal draws of them, anchor, the rest of `state`) at the cutoff."""
        q, p = prefix.query, self.parts
        out, tl, events, prox = self.state(prefix)
        c, noise = out.last, Noise(p.seed, self.device, query=q.query_id, stage="forecast")
        x, lw = joined(replace(c.x, b=None), 1), Filter.combine(c.logw, c.log_z, out.quadrature, 1)
        anchor = None if self.anchors is None else self.anchors.get(q.query_id)
        if self.anchors is not None and anchor is None:
            raise NumericsError("no reading of the present wear")
        if anchor is not None:
            lw = lw + log_grade(torch.full((1, 1), float(anchor), dtype=lw.dtype), x.W, p.grade_sigma, p.grade_nu)
            lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        y, _ = pick(x, lw, self.paths, noise.at(what="pick"))
        if self.damage is not None:  # same ranks, other values: the dependence of wear and rate stays this model's own
            other = self.damage.present(prefix)[2].W
            y = replace(y, W=torch.sort(other, 1).values.gather(1, torch.argsort(torch.argsort(y.W, 1), 1)))
        return x, lw, y, anchor, (out, tl, events, prox)

    def future(self, y, tl, noise):
        """(states, wear at GRID[1:] [paths, G - 1], first passage brackets) after the cutoff."""
        p, s, C = self.parts, tl.s[:, -1:], tl.C[:, -1]
        path = grid_paths(p.process, y, s, torch.as_tensor(GRID[1:] / 1000), noise.at(what="path"), C)[0]
        return y, path, *crossings(p.process, y, s, self.horizon, noise.at(what="life"), LIMITS, C, longest=max(p.process.spec.max_step, 0.1))

    def curves(self, survival, s):
        """Survival [limit, edge] as reported; a rival may know the curve of the limit itself."""
        return survival

    @torch.no_grad()
    def forecast(self, prefix, scenario, rng):
        q, p = prefix.query, self.parts
        x, lw, y, anchor, (out, tl, events, prox) = self.present(prefix)
        noise, C = Noise(p.seed, self.device, query=q.query_id, stage="forecast"), tl.C[:, -1]
        y, path, low, high = self.future(y, tl, noise)
        W0 = y.W[0]
        change = (torch.cat([W0[:, None], path], dim=1) - (W0[:, None] if anchor is None else float(anchor)))[::MORE]  # in the order of the systematic draw
        e = student(noise.at(what="later"), (self.draws, 3), p.grade_nu) * p.grade_sigma
        if anchor is None:
            e = e - student(noise.at(what="now"), (self.draws, 1), p.grade_nu) * p.grade_sigma
        curves = self.curves(survival_from_hits(low, high)[:, 0], float(tl.s[0, -1]))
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
        support = supported(point)
        return Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, self.digest, self.config_digest, p.scope.digest, p.seed, scenario, point, support, lineage,
                          q.clock_quality, arrays, d)


def supported(point):
    """Why a quantity of the forecast is missing. The mean is given as a restricted mean where the grid does not hold all of it."""
    return tuple(TaskSupport(k, False, "no_independent_annotation" if k == "onset" else "mass_beyond_the_grid") for k, v in point.items() if v is None) + (
        TaskSupport("full_mean", point["mean_identified"], None if point["mean_identified"] else "mass_beyond_the_grid"),)


def model_digest(parts, state):
    """Identity of a fitted model from its scope, configuration, seed and numbers."""
    return digest([parts.scope.digest, parts.config_digest, parts.seed, parts.name, state])


def path_protocol(scale, eligible=None):
    from p14_common.artifacts import Protocol
    return Protocol("future wear at 200, 400 and 800 s", "wear_change", targets.NAMES, "path", eligible, tuple(scale))


def registered_metric(p, arrays, outcome, protocol):
    """The event scores of the curve that the bridge has mapped from the latent passage to the registered smoothed endpoint."""
    from p14_common.artifacts import event_metric
    s = summary(arrays["survival_registered"])
    point = dict(s, mean=s["restricted_mean"])
    return event_metric(dict(p, point=point), dict(arrays, survival=arrays["survival_registered"]), outcome, protocol)


def event_protocol(eligible=None, kind="retrospective_rul", definition="power-110"):
    from p14_common.artifacts import Protocol
    return Protocol("latent passage of 110 um against the registered endpoint", kind, (definition,), "event", eligible)


def bridged_protocol(eligible=None, kind="retrospective_rul", definition="power-110"):
    from p14_common.artifacts import Protocol
    return Protocol("registered endpoint at 110 um through the bridge", kind, (definition,), registered_metric, eligible)
