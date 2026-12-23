"""Why gate G3 fails: where the main model loses to A1rwWF on inner tools, and to what its error is due.

    .venv/Scripts/python.exe -B -m scripts.diagnose_gate

Writes docs/hcdg/results/step-09-diagnosis.json; forecasts are kept in artifacts/cache/diagnosis.
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.run_heads import RESULTS
from scripts.run_robustness import chosen
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines, source
from wp10_hcdg.numerics import student_t

KEEP = source.ROOT / "artifacts/cache/diagnosis"


def one_tool(tool):
    """Main model, exposure-only, and the model given the true grades of past passes, for every inner split."""
    path = KEEP / f"{tool.split('/')[1]}.pkl"
    if path.exists():
        return tool, pickle.loads(path.read_bytes())
    pick, engines, out = chosen(), {}, {}
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine = engines.setdefault(process, train.Forecaster(process))
        head = train.fit_head(spec, s.fit)
        names, exposure = train.pass_ends(tool)
        out[s.fold] = dict(
            model=engine(prior, tool, after=train.evidence(head, tool, engine.grid.wear), scenarios=head.calibration.weights),
            exposure_only=engine(prior, tool), proxies=head.proxies(train.head_rows(spec, tool)[0]),
            process=process, spec=spec.name, calibration=head.calibration.record(), exposure=exposure, events=names)
        for f in ("model", "exposure_only"):
            out[s.fold][f]["survival"] = np.asarray(out[s.fold][f]["survival"], np.float32)
    path.write_bytes(pickle.dumps(out))
    return tool, out


def collect(workers=2):
    with ProcessPoolExecutor(workers) as pool:
        return dict(pool.map(one_tool, sorted({s.predict for s in train.splits("inner")})))


BANDS = {"0-600 s": (0, 600), "600-1200 s": (600, 1200), "1200-2400 s": (1200, 2400), "above 2400 s": (2400, np.inf)}


def true_grades(pair):
    """The same process and clock given the measured grades of past passes instead of photos: errors at sensing removed."""
    fold, tool = pair
    s = next(s for s in train.splits("inner") if (s.fold, s.predict) == pair)
    process, prior = train.fit_process(s.fit, chosen()[fold][1], "all passes")
    engine = train.Forecaster(process)
    past = {k: student_t(y - engine.grid.wear, process.noise)[None] for k, y in enumerate(train.series(tool)["grade"]) if y is not None}
    f = engine(prior, tool, after=past)
    return pair, {n: f[n] for n in ("events", "mean")}


def by_band(forecasts, y):
    """Equal-tool absolute and signed error of the mean, by true remaining life."""
    out = {}
    for name, (low, high) in {"all": (0, np.inf), **BANDS}.items():
        tools = {}
        for (_, tool), f in forecasts.items():
            e = [m - y[tool][q] for q, m in zip(f["events"], f["mean"]) if q in y[tool] and low < y[tool][q] <= high]
            if e:
                tools.setdefault(tool, []).append((np.mean(np.abs(e)), np.mean(e)))
        a = np.mean([np.mean(v, axis=0) for v in tools.values()], axis=0)
        out[name] = dict(mae=float(a[0]), bias=float(a[1]), tools=len(tools))
    return out


if __name__ == "__main__":
    done, stored, y = collect(), baselines.stored("A1rwWF"), ev.truth()
    with ProcessPoolExecutor(2) as pool:
        ceiling = dict(pool.map(true_grades, sorted(stored)))
    main_ = {k: done[k[1]][k[0]]["model"] for k in stored}
    r = {"A1rwWF": stored, "main model of step 8": main_, "its median": {k: dict(f, mean=f["median"]) for k, f in main_.items()},
         "exposure only": {k: done[k[1]][k[0]]["exposure_only"] for k in stored}, "true past grades": ceiling}
    r = dict(scope="40 inner splits with stored WP09 forecasts; error of the forecast by true remaining life", models={n: by_band(f, y) for n, f in r.items()})
    (RESULTS / "step-09-diagnosis.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    for n, v in r["models"].items():
        print(f"{n:22s}", {b: (round(x["mae"]), round(x["bias"])) for b, x in v.items()})
