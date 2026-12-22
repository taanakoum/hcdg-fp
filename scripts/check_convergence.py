"""How much forecasts change when the wear and rate grids are refined (gate G1).

    .venv/Scripts/python.exe -B -m scripts.check_convergence

Uses real exposure schedules of three training tools of fold 0 and a prior fitted on all nine. Two beliefs are checked:
without evidence, and after every grade up to the query, which is far narrower than any sensor would give.
Writes docs/hcdg/results/step-05-convergence.json.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wp10_hcdg import dynamics, train
from wp10_hcdg import filter as flt
from wp10_hcdg.adapters import source
from wp10_hcdg.dynamics import Process
from wp10_hcdg.eval import BIN_EDGES
from wp10_hcdg.numerics import student_t
from wp10_hcdg.survival import summary, survival

OUT = source.ROOT / "docs/hcdg/results/step-05-convergence.json"
PROCESSES = [Process(1.0, 0.02, 8.0), Process(1.0, 0.2, 8.0), Process(1.5, 0.02, 8.0), Process(1.5, 0.2, 8.0),
             Process(1.5, 0.8, 8.0), Process(2.0, 1.6, 6.0)]
GRIDS = {"2 um, 49 rates": (2.0, 49), "1 um, 25 rates": (1.0, 25), "1 um, 49 rates": (1.0, 49),
         "1 um, 97 rates": (1.0, 97), "0.5 um, 49 rates": (0.5, 49), "reference: 0.25 um, 97 rates": (0.25, 97)}
HORIZONS = BIN_EDGES[::5]


def forecasts(job):
    process, (spacing, rates) = job
    g = dynamics.grid(process.c, spacing, rates=rates)
    tools = [train.series(t) for t in train.splits("outer")[0].fit]
    # one tool's transitions at a time: a fine grid needs about 200 MB per tool
    prior = dynamics.fit_prior(
        [dynamics.grade_table(t["grade"], dynamics.transitions(t["exposure_s"], process, g), process, g)
         for t in tools], process, g)
    out = {}
    for t in tools[::4]:
        s = dynamics.transitions(t["exposure_s"], process, g)
        grades = {k: student_t(y - g.wear, process.noise)[None] for k, y in enumerate(t["grade"]) if y is not None}
        for name, evidence in (("no evidence", None), ("all grades", grades)):
            for k, p in enumerate(flt.run(prior.p, s, evidence)):
                if t["exposure_s"][k] < t["endpoint_s"] and k % 6 == 5:
                    out[name, t["tool"], k] = survival(p, g, process, 110.0, t["exposure_s"][k], HORIZONS)
    return out


def run():
    jobs = [(p, v) for p in PROCESSES for v in GRIDS.values()]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(forecasts, jobs, chunksize=1))
    out = []
    for i, process in enumerate(PROCESSES):
        block = results[i * len(GRIDS):(i + 1) * len(GRIDS)]
        ref = block[-1]
        for name, r in list(zip(GRIDS, block))[:-1]:
            for kind in ("no evidence", "all grades"):
                keys = [k for k in ref if k[0] == kind]
                ds = [abs(r[k] - ref[k]).max() for k in keys]
                dm = [abs(summary(HORIZONS, r[k])["quantiles"][0.5] - summary(HORIZONS, ref[k])["quantiles"][0.5])
                      for k in keys]
                out.append(dict(c=process.c, kappa=process.kappa, grid=name, belief=kind, queries=len(keys),
                                worst_survival_change=round(float(max(ds)), 5),
                                median_rul_change_s=round(float(np.median(dm)), 2),
                                worst_rul_change_s=round(float(max(dm)), 2)))
    return out


if __name__ == "__main__":
    rows = run()
    OUT.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    for r in rows:
        print(*r.values(), sep=" | ")
