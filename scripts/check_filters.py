"""The production grid filter against a log-space reference and against sequential Monte Carlo, on real tools.

    .venv/Scripts/python.exe -B -m scripts.check_filters

Writes docs/hcdg/results/step-09-filters.json.
"""

import json
import time

import numpy as np

from scripts.run_heads import RESULTS
from scripts.run_robustness import chosen
from wp10_hcdg import filter as flt
from wp10_hcdg import train
from wp10_hcdg.dynamics import clock
from wp10_hcdg.eval import BIN_EDGES
from wp10_hcdg.numerics import increment_kernel
from wp10_hcdg.survival import summary, survival

SIZES, SEEDS, EVERY = (500, 2000, 8000), 5, 5


def curve(w, r, p, process, s0):
    """First-passage curve averaged over weighted particles."""
    from scipy.special import gammainc
    d = clock((s0 + BIN_EDGES) / 1000, process.c) - clock(s0 / 1000, process.c)
    room = np.maximum(train.LIMIT - w, 0) / (process.kappa * r)
    return np.array([(p * (gammainc(max(x, 1e-12) / process.kappa, room) if x else (room > 0))).sum() for x in d])


def run():
    rows, logs = [], []
    for tool in ("nonastreda/T5", "nonastreda/T8", "nonastreda/T10"):
        s = next(x for x in train.splits("inner") if x.predict == tool)
        spec, c = chosen()[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine, head = train.Forecaster(process), train.fit_head(spec, s.fit)
        g, w = engine.grid, head.calibration.weights
        after = train.evidence(head, tool, g.wear)
        start = prior.p * np.asarray(w)[:, None, None]
        exposure = train.pass_ends(tool)[1]
        edges = np.array([0.0, *exposure]) / 1000
        shapes = np.diff(clock(edges, c)) / process.kappa
        t = time.perf_counter()
        grid = flt.run(start, engine.steps(tool), after)
        seconds = time.perf_counter() - t
        # the log-space reference on a coarser grid of the same span, against the FFT filter on that same grid
        small = train.Forecaster(process, spacing=4.0)
        gs = small.grid
        rough = prior.p[:, ::8] / prior.p[:, ::8].sum()
        tables = {k: v[0] for k, v in train.evidence(head, tool, gs.wear).items()}
        kernels = [increment_kernel(a, process.kappa * gs.rate, gs.spacing, len(gs.wear)) for a in shapes]
        with np.errstate(divide="ignore"):
            exact = flt.run_log(np.log(rough), kernels, tables)
        fast = flt.run(rough, small.steps(tool), tables)
        logs.append(float(max(abs(np.exp(a) - b).max() for a, b in zip(exact, fast))))
        reference = {k: summary(BIN_EDGES, survival(p.sum(axis=0), g, process, train.LIMIT, exposure[k], BIN_EDGES)) |
                     dict(s=survival(p.sum(axis=0), g, process, train.LIMIT, exposure[k], BIN_EDGES))
                     for k, p in enumerate(grid) if k % EVERY == 0}
        for n in SIZES:
            for seed in range(SEEDS):
                t = time.perf_counter()
                out, low = flt.particles(np.random.default_rng(seed), n, start, g, shapes, process.kappa, after)
                took = time.perf_counter() - t
                gap, rul = [], []
                for k, ref in reference.items():
                    s_k = curve(*out[k], process, exposure[k])
                    gap.append(abs(s_k - ref["s"]).max())
                    rul.append(abs(summary(BIN_EDGES, s_k)["mean"] - ref["mean"]))
                rows.append(dict(tool=tool, n=n, seed=seed, largest_survival_gap=float(max(gap)), mean_rul_gap_s=float(np.mean(rul)),
                                 worst_rul_gap_s=float(max(rul)), lowest_ess_share=float(low), seconds=took, grid_seconds=seconds))
    table = {n: {k: float(np.mean([r[k] for r in rows if r["n"] == n])) for k in
                 ("largest_survival_gap", "mean_rul_gap_s", "worst_rul_gap_s", "lowest_ess_share", "seconds", "grid_seconds")} for n in SIZES}
    return dict(log_space_largest_probability_difference=max(logs), particles=table, runs=rows)


if __name__ == "__main__":
    r = run()
    (RESULTS / "step-09-filters.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("log-space against FFT:", r["log_space_largest_probability_difference"])
    for n, v in r["particles"].items():
        print(n, {k: round(x, 3) for k, x in v.items()})
