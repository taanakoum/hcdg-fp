"""The complete record of every forecast (handbook sections 8 and 20). It explains a forecast; it never changes one."""

import time

import numpy as np

from . import filter as flt
from . import train
from .eval import BIN_EDGES
from .survival import summary

RECENT = 5  # passes; evidence older than this counts as old (D-127)
HORIZONS = (300, 600, 1200, 1800, 2400, 3600, 5400)
SCENARIO = "cutting goes on under the same conditions; this tool keeps its own speed of wear"


class Recorded(train.Online):
    """`Online`, keeping one record per forecast in `records`. The forecasts are those of `Online`."""

    def __init__(self, engine, prior, fitted, tool, life=None, about=None, limit=train.LIMIT, **more):
        super().__init__(engine, prior, fitted, tool, life=life, **more)
        self.about, self.limit, self.records, self.blind = about or {}, limit, [], engine(prior, tool)
        self.lives = [1000 * train._end(life.spec, t) for t in life.fit] if life else None
        self.released = {e["event_id"]: e["release_event_id"] for e in self.events}

    def _forecast(self, k):
        start = time.perf_counter()
        row = super()._forecast(k)
        ms = 1000 * (time.perf_counter() - start)
        s0, trace, table = self.exposure[k], self.trace[-1], self.engine.table
        p = self.replay.after[-1]
        before = p.reshape(-1, *p.shape[-2:]).sum(axis=0)
        after, force = before, None
        if self.life:
            m, x, _ = self.readings
            at = sorted(self.index[f.origin] for f in trace.factors if f.source == "life")
            if at:
                law, ends = self.life.calibration, x[k] + (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2000
                after = table.with_life(before, s0, BIN_EDGES, law.loglik(m[at], x[at], ends), float(law.loglik(m[at], x[at], x[k])))
                force = 1000 * law.estimate(m[at], x[at])
        photos = table(before, s0, BIN_EDGES)
        total = s0 + row["mean"]
        self.records.append(dict(
            query_id=self.names[k], model=self.about, cutoff=dict(
                current_s=s0, passes=k + 1, released_with=self.released[self.names[k]],
                information="force and log of this pass, photos of the passes before it"),
            limit_um=self.limit,
            state=flt.belief(after, self.engine.grid, self.engine.process, s0),
            state_without_force=flt.belief(before, self.engine.grid, self.engine.process, s0),
            remaining_life_s=_life(row), limit_reached_within={h: float(1 - row["survival"][h // 60]) for h in (300, 600)},
            survival_at_s={h: float(row["survival"][h // 60]) for h in HORIZONS},
            built_up_from=dict(cutting_time_only=_life(_at(self.blind, k)),
                               with_photos=_life(summary(BIN_EDGES, photos)), with_photos_and_force=_life(row)),
            evidence=[dict(source=f.source, origin_s=f.origin, events=list(f.events), roots=list(f.roots),
                           released_with=sorted({self.released[e] for e in f.events})) for f in trace.factors],
            not_used=trace.excluded, scenario=SCENARIO,
            alive=dict(verified=False, probability_already_at_limit=float(1 - row["survival"][0])),
            flags=self._flags(k, total, force), total_life_s=dict(forecast=total, force_alone=force,
                                                                  training_tools=[min(self.lives), max(self.lives)] if self.lives else None),
            numerics=dict(mass_beyond_last_horizon=row["tail_mass"], mass_in_top_node=row["overflow"]), compute_ms=ms))
        return row

    def _flags(self, k, total, force):
        """Reasons to trust this forecast less. None of them needs a label of the tool."""
        t = self.trace[-1]
        newest = max((self.index[f.origin] for f in t.factors), default=None)
        masked = [e for e, why in t.excluded.items() if why.startswith("outside the range")]
        recent = {self.names[i].rsplit("/", 1)[0] for i in range(max(0, k - 3), k + 1)}
        out = []
        if newest is None:
            out.append("no evidence yet")
        elif k - newest > RECENT:
            out.append("no recent evidence")
        if any(e.rsplit("/", 1)[0] in recent for e in masked):
            out.append("recent reading outside the training range")
        if self.lives:
            low, high = min(self.lives), max(self.lives)
            if not low <= total <= high:
                out.append("forecast life outside the lives of the training tools")
            if force is not None and not low <= force <= high:
                out.append("force points outside the lives of the training tools")
        return out


def _at(f, k):
    return dict(mean=f["mean"][k], quantiles={0.05: f["lo"][k], 0.5: f["median"][k], 0.95: f["hi"][k]})


def _life(row):
    q = row["quantiles"]
    return dict(mean=float(row["mean"]), **{f"q{round(100 * u):02d}": float(v) for u, v in q.items()})
