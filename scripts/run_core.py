"""The selected label-free model, event by event through the ledger, on all inner splits (step 8).

    .venv/Scripts/python.exe -B -m scripts.run_core

Checks that it reproduces the batch scores of step 7, applies the stop rule against exposure-only, and records run
time and memory. Writes docs/hcdg/results/step-08-core.json.
"""

import ctypes
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.run_heads import RESULTS, clocks
from scripts.run_robustness import chosen
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines

OUT = RESULTS / "step-08-core.json"


def peak_memory_mb():
    """Peak working set of this process (Windows)."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in "abcdefgh"]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()),
                                             ctypes.byref(c), c.cb)
    return c.a / 2 ** 20


def one_tool(tool):
    truth, pick, base, engines, out = ev.truth()[tool], chosen(), clocks(), {}, []
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        row = dict(fold=s.fold)
        spec, c = pick[s.fold]
        t = time.perf_counter()
        process, prior = train.fit_process(s.fit, c, "all passes")
        head = train.fit_head(spec, s.fit)
        row["fit_s"] = time.perf_counter() - t
        engine = engines.setdefault(process, train.Forecaster(process))
        engine.steps(tool)
        run = train.Online(engine, prior, [head], tool)
        t = time.perf_counter()
        f = run.run()
        row["query_ms"] = 1000 * (time.perf_counter() - t) / len(f["events"])
        batch = engine(prior, tool, after=train.evidence(head, tool, engine.grid.wear), scenarios=head.calibration.weights)
        row["difference"] = float(max(abs(batch["survival"] - f["survival"]).max(), np.abs(np.subtract(batch["mean"], f["mean"])).max()))
        row["sensor"] = ev.tool_scores(f, truth)
        p, pr = train.fit_process(s.fit, *base[s.fold])
        row["exposure"] = ev.tool_scores(engines.setdefault(p, train.Forecaster(p))(pr, tool), truth)
        out.append(row)
    return tool, out, peak_memory_mb()


def run():
    tools = sorted({s.predict for s in train.splits("inner")})
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(one_tool, tools))
    rows = {(r["fold"], t): r for t, rs, _ in done for r in rs}
    sensor, exposure = (ev.equal_tool({k: r[n] for k, r in rows.items()}) for n in ("sensor", "exposure"))
    stored = baselines.stored("A1rwWF")
    near = {k: r["sensor"] for k, r in rows.items() if k in stored}
    paired = {m: ev.paired(sensor, exposure, m) for m in ("log_score", "mae", "mae_median", "interval_score")}
    return dict(scope="all 90 inner splits", sensor=sensor, exposure_only=exposure, sensor_minus_exposure=paired,
                stop_rule=dict(rule="continue only if the label-free model beats exposure-only on the log score",
                               passed=sensor["log_score"] < exposure["log_score"] - train.TOLERANCE),
                against_A1rwWF_on_40_pairs=dict(sensor=ev.equal_tool(near), A1rwWF=ev.evaluate(stored),
                                                difference=ev.paired(ev.equal_tool(near), ev.evaluate(stored), "mae")),
                largest_online_batch_difference=max(r["difference"] for r in rows.values()),
                runtime=dict(fit_s_median=float(np.median([r["fit_s"] for r in rows.values()])),
                             query_ms_median=float(np.median([r["query_ms"] for r in rows.values()])),
                             query_ms_max=float(max(r["query_ms"] for r in rows.values())),
                             peak_memory_mb=float(max(m for _, _, m in done)), processes=4, threads=1))


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    show = lambda d: {k: round(v, 3) for k, v in d.items() if isinstance(v, float)}  # noqa: E731
    print(show(r["sensor"]), show(r["exposure_only"]), r["stop_rule"], r["runtime"], r["largest_online_batch_difference"], sep="\n")
    for k, v in r["sensor_minus_exposure"].items():
        print(k, v["mean_s"], v["ci95_s"], v["improved"])
    d = r["against_A1rwWF_on_40_pairs"]
    print(show(d["sensor"]), show(d["A1rwWF"]), {k: d["difference"][k] for k in ("mean_s", "ci95_s", "improved")}, sep="\n")
