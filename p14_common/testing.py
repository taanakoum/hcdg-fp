"""A plain forecast of the synthetic tools, to test the whole path from events to scores. It is no model of either track.

`use_speed=False` gives every tool the fleet's mean speed of wear; True reads the speed off the 60 Hz line of the force signal, which only
helps where the cohort really hides a speed there.
"""

import dataclasses
import tempfile
from pathlib import Path

import numpy as np

from .api import predict, seal, training_targets, visible_prefix
from .artifacts import Protocol, score
from .contracts import EvidenceLineage, Prediction, TaskSupport, digest
from .labels import LabelRegistry, OutcomeStore
from .manifests import RunRow, stream
from .metrics import paired
from .replay import queries
from .splits import FitScope
from .synthetic import FS, LIMIT, REGISTRY, cohort

GRID = np.arange(0.0, 1001.0, 50.0)
EDGES = np.arange(0.0, 6001.0, 60.0)
KAPPA, NOISE = 0.1, 2.0
CONFIG = digest("reference-1")


@dataclasses.dataclass(frozen=True)
class Reference:
    scope: FitScope
    payloads: dict
    fleet: float  # um per 1,000 s, from the training tools
    start: float  # um
    use_speed: bool
    seed: int = 17
    draws: int = 200

    @property
    def digest(self):
        return digest([self.scope.digest, round(self.fleet, 9), round(self.start, 9), self.use_speed])

    config_digest = CONFIG

    def forecast(self, prefix, scenario, rng):
        q = prefix.query
        seen = [r for r in prefix.active if r.acquisition.modality == "tool_photo"]
        speeds = [_speed(prefix.payload(self.payloads, r.event_id)) for r in prefix.active if r.acquisition.modality == "force"]
        rate = float(np.mean(speeds)) if self.use_speed and speeds else self.fleet
        s, wear = (seen[-1].acquisition.origin.end, _band(prefix.payload(self.payloads, seen[-1].event_id))) if seen else (0.0, self.start)
        gap = (q.exposure - s) / 1000
        now = wear + (rng.gamma(gap / KAPPA, KAPPA * rate, self.draws) if gap else np.zeros(self.draws))
        steps = np.diff(np.union1d(GRID, EDGES)) / 1000
        path = now[:, None] + np.concatenate([np.zeros((self.draws, 1)), np.cumsum(rng.gamma(steps / KAPPA, KAPPA * rate, (self.draws, len(steps))), axis=1)], axis=1)
        at = np.union1d(GRID, EDGES)
        survival = (path[:, np.searchsorted(at, EDGES)] < LIMIT).mean(axis=0)
        life = np.array([np.interp(LIMIT, p, at) if p[-1] >= LIMIT else at[-1] for p in path])
        noise = rng.normal(0, NOISE, (self.draws, 3)) - rng.normal(0, NOISE, (self.draws, 1))
        lo, mid, hi = np.quantile(life, [0.05, 0.5, 0.95])
        return Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, self.digest, self.config_digest, self.scope.digest, self.seed, scenario,
                          dict(mean=float(life.mean()), median=float(mid), q05=float(lo), q95=float(hi), onset=None),
                          (TaskSupport("onset", False, "no_independent_annotation"),), EvidenceLineage(prefix.lineage.used, prefix.lineage.excluded, prefix.lineage.sources),
                          q.clock_quality, dict(survival=survival, survival_edges=EDGES, grid=GRID, change=path[:, np.searchsorted(at, GRID)] - now[:, None], noise=noise))


def _band(image):
    """Height of the bright band in um: 0.25 pixels per um, contrast 0.5."""
    row = image.mean(axis=(1, 2))
    return float((np.clip((row - row[-10:].mean()) / 0.5, 0, 1)).sum() / 0.25)


def _speed(x):
    t = np.arange(x.shape[1]) / FS
    return float(2 * abs(np.mean(x[0] * np.exp(-2j * np.pi * 60 * t))) / 0.12)


def fit(c, scope, use_speed, seed=17):
    """Mean speed and first wear of the training tools, through the scoped label loader."""
    labels = LabelRegistry(c.load)
    speeds, starts = [], []
    for a in scope.fit:
        ids = [q.query_id for q in queries(c.records, a)]
        t = training_targets(scope, ids, labels)
        s = np.array([q.exposure for q in queries(c.records, a)]) / 1000
        speeds.append(np.polyfit(s, t.value, 1)[0])
        starts.append(t.value[0])
    return Reference(scope, c.payloads, float(np.mean(speeds)), float(np.mean(starts)), use_speed, seed)


def forecasts(c, use_speed, seed=17, intervention=None):
    """Leave-one-tool-out forecasts of every pass end of every tool."""
    out = []
    for a in c.assets:
        scope = FitScope("development", tuple(b for b in c.assets if b != a), (a,))
        model = fit(c, scope, use_speed, seed)
        for q in queries(c.records, a):
            p = visible_prefix(c.records, c.links, q, intervention, REGISTRY)
            # the same exogenous draws for both variants: the comparison is paired
            out.append(predict(p, model, p.intervention, stream(seed, stage="forecast", query=q.query_id)))
    return out


def path_protocol(eligible=None):
    return Protocol("future wear at 200, 400 and 800 s", "wear_change", ("200s", "400s", "800s"), "path", eligible, (10.0, 20.0, 40.0))


def event_protocol():
    return Protocol("crossing of 110 um", "latent_crossing", ("limit-110",), "event")


def reference_run(effect, folder=None):
    """Seal and score both variants; the improvement of `use_speed` in energy score, positive if the speed helps."""
    c, scores = cohort(effect), {}
    with tempfile.TemporaryDirectory() as tmp:
        for use in (False, True):
            row = RunRow("common", "fixture", Reference.config_digest, {}, 17, candidate=f"use_speed={use}")
            path = seal(forecasts(c, use), row, Path(folder or tmp) / f"{effect}-{use}")
            store = OutcomeStore(c.load, c.assets)
            scores[use] = dict(path=score(path, store, path_protocol()), event=score(path, store, event_protocol()))
    a, b = (scores[u]["path"]["summary"]["energy"]["per_asset"] for u in (False, True))
    d = paired(a, b)
    return dict(energy_fleet=round(float(np.mean(list(a.values()))), 6), energy_speed=round(float(np.mean(list(b.values()))), 6), improvement=round(d.improvement, 6),
                interval=[round(v, 6) for v in d.interval], improved=d.improved, tools=d.assets, queries=scores[True]["path"]["queries"],
                log_score_fleet=round(scores[False]["event"]["summary"]["log_score"]["mean"], 6), log_score_speed=round(scores[True]["event"]["summary"]["log_score"]["mean"], 6))
