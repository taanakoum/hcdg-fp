"""Changes to the wear side of the model, each with and without the life evidence (D-062).

    .venv/Scripts/python.exe -B -m scripts.run_structure

G3: wear feeds back on its own rate. Tool photo: a second wear reading with its own persistent error.
Writes docs/hcdg/results/step-09-structure.json.
"""

import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.diagnose_gate import KEEP, one_tool
from scripts.run_combinations import EXTRA, add, axis, flat
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE, compare, show
from scripts.run_robustness import chosen
from wp10_hcdg import dynamics, train
from wp10_hcdg.dynamics import Process
from wp10_hcdg.numerics import FeedbackGrid, Grid
from wp10_hcdg.survival import SurvivalTable

FEEDBACK = [(1.0, 0.5), (1.0, 1.0), (1.0, 2.0), (None, 0.5)]  # (clock, g); None: the clock selected for the fold
WORKERS = 3


def feedback_grid(c, g):
    base = dynamics.grid(c)
    top = 100 * np.log1p(g * base.top / 100) / g
    return FeedbackGrid(0.5, round(top * 2) / 2, base.rates, g)


def tables(job):
    """Likelihood of one tool's grades for every dispersion and noise on the feedback scale; cached."""
    tool, c, g = job
    path = KEEP / f"grades-{tool.split('/')[1]}-{c}-{g}.npy"
    if not path.exists():
        grid, s = feedback_grid(c, g), train.series(tool)
        n = int((grid.wear <= dynamics.W0_TOP).sum())
        out = []
        for kappa in train.KAPPAS:
            t = dynamics.grade_tables(s["grade"], s["exposure_s"], c, [kappa], train.NOISES, grid)
            out += [t[kappa, v][:n] for v in train.NOISES]
        part = path.with_name(f"{path.stem}.{os.getpid()}.npy")  # never visible half-written
        np.save(part, np.stack(out))
        os.replace(part, path)
    return path


class Engine(train.Forecaster):
    def __init__(self, process, g):
        super().__init__(process, spacing=4.0)
        self.grid = feedback_grid(process.c, g)
        plain = Grid(self.grid.spacing, self.grid.top, self.grid.rates)
        self.table = SurvivalTable(plain, process, float(self.grid.scale(train.LIMIT)), train.LONGEST_S)
        self.table.grid = self.grid  # wear is reported in micrometres


def forecasts(tool):
    path = KEEP / f"structure-{tool.split('/')[1]}.pkl"
    if path.exists():
        return tool, pickle.loads(path.read_bytes())
    out, pick = {}, chosen()
    mine = [s for s in train.splits("inner") if s.predict == tool]
    engines = {}
    for s in mine:
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine = engines.setdefault(process, train.Forecaster(process))
        head, photo = train.fit_head(spec, s.fit), train.fit_head(EXTRA["tool photo"], s.fit)
        after = add(axis(train.evidence(head, tool, engine.grid.wear), True), axis(train.evidence(photo, tool, engine.grid.wear), False))
        out["tool photo", s.fold] = slim(flat(engine, prior, tool, None, after, np.multiply.outer(head.calibration.weights, photo.calibration.weights)))
    for fixed, g in FEEDBACK:
        engines = {}
        for s in mine:
            spec, own = pick[s.fold]
            c = fixed or own
            grid = feedback_grid(c, g)
            t = {u: np.load(tables((u, c, g))) for u in s.fit}
            pairs = [(k, n) for k in train.KAPPAS for n in train.NOISES]
            fits = [dynamics.fit_prior([t[u][i] for u in s.fit], Process(c, *p), grid) for i, p in enumerate(pairs)]
            best = max(range(len(pairs)), key=lambda i: fits[i].log_evidence)
            process = Process(c, *pairs[best])
            engine = engines.setdefault(process, Engine(process, g))
            head = train.fit_head(spec, s.fit)
            f = engine(fits[best], tool, after=train.evidence(head, tool, grid.wear), scenarios=head.calibration.weights)
            out[f"G3, g={g:g}, clock {fixed or 'selected'}", s.fold] = slim(f)
    path.write_bytes(pickle.dumps(out))
    return tool, out


def slim(f):
    return dict(f, survival=np.asarray(f["survival"], np.float32))


if __name__ == "__main__":
    tools = sorted({s.predict for s in train.splits("inner")})
    clocks = {c for _, c in chosen().values()}
    with ProcessPoolExecutor(WORKERS) as pool:
        list(pool.map(tables, sorted({(t, c, g) for t in tools for f, g in FEEDBACK for c in ({f} if f else clocks)})))
        done = dict(pool.map(forecasts, tools))
    fit = {(s.fold, s.predict): s.fit for s in train.splits("inner")}
    out = {"main": {k: one_tool(k[1])[1][k[0]]["model"] for k in fit}}
    for name in dict.fromkeys(n for n, _ in done[tools[0]]):
        out[name] = {k: done[k[1]][name, k[0]] for k in fit}
    result = {n: {k: train.add_life(f, fit[k], k[1], FORCE) for k, f in v.items()} for n, v in out.items()}
    r = compare({**{f"{n} + life": v for n, v in result.items()}, **out}, "main + life")
    (RESULTS / "step-09-structure.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    show(r)
