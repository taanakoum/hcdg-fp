"""Outer-test forecasts of the frozen model, written and sealed before any outcome is opened (step 10).

    .venv/Scripts/python.exe -B -m scripts.predict_outer

One process per outer fold. Its first act is to hide the grades and the endpoint of the test tool. Everything the model
is made of comes from configs/wp10_hcdg.json. Writes data/predictions/<fold>.json and SEAL.json.
"""

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from scripts.run_core import peak_memory_mb
from scripts.run_outages import PHOTO_VIEWS, VIEWS, replay, with_force
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import source
from wp10_hcdg.heads import Spec

CONFIG = source.ROOT / "configs/wp10_hcdg.json"
OUT = source.ROOT / "data/predictions"


def spec(d):
    return Spec(**dict(d, sources=tuple(map(tuple, d["sources"])), masked=tuple(d.get("masked", ()))))


def model(config, fold):
    """(clock, wear heads in order of preference, life evidence or None) of one outer fold."""
    f = config["folds"][str(fold)]
    heads = [spec(config["heads"][n]) for n in f["heads"]]
    return f["clock"], heads, spec(config["heads"][f["life"]]) if f["life"] else None


def plain(f):
    """A forecast dict as plain lists."""
    out = {k: [float(v) for v in f[k]] for k in ("mean", "median", "lo", "hi", "wear", "wear_sd", "rate", "tail_mass", "overflow") if k in f}
    return dict(events=list(f["events"]), **out, survival=np.round(np.asarray(f["survival"], float), 9).tolist())


def forecast(split, config, outages=True):
    """All forecasts for the split's tool, with what is needed to trace the main one."""
    clock, specs, life = model(config, split.fold)
    process, prior = train.fit_process(split.fit, clock, config["process"]["grade_rows"])
    fitted, models = [train.fit_head(h, split.fit) for h in specs], {}
    for limit in (train.LIMIT, *config["score"]["other_limits_um"]):
        engine = train.Forecaster(process, limit=limit)
        engine.steps(split.predict)
        evidence = train.fit_life(replace(life, limit=limit), split.fit) if life else None
        run = train.Online(engine, prior, fitted, split.predict, life=evidence)
        start = time.perf_counter()
        f = run.run()
        seconds = time.perf_counter() - start
        if limit == train.LIMIT:
            models["final"], main, fitted_life = plain(f), run, evidence
            ms = 1000 * seconds / len(f["events"])
            models["without force"] = plain(train.Online(engine, prior, fitted, split.predict).run())
            wear = {v: replay(engine, prior, fitted, split.predict, v) for v in PHOTO_VIEWS if outages}
            models["exposure-only"] = plain(engine(prior, split.predict))
        else:
            models[f"final, {limit:g} um"] = plain(f)
    for name, d in config["comparators"].items():
        models[name] = plain(train.direct(split, spec(d)))
    views = {}
    if outages:
        views = with_force(split, wear, life)[0] if life else {v: wear[w] for v, (w, _) in VIEWS.items()}
    trace = [dict(event=e, used=[[x.source, *x.events] for x in t.factors], excluded=t.excluded) for e, t in zip(main.names, main.trace)]
    return dict(
        fold=split.fold, tool=split.predict, fit=list(split.fit), exposure_s=main.exposure, models=models, trace=trace,
        views={v: {k: [round(float(x), 3) for x in f[k]] for k in ("mean", "median", "lo", "hi")} for v, f in views.items()}, query_ms=ms, peak_memory_mb=peak_memory_mb(),
        process=dict(clock=process.c, dispersion=process.kappa, noise_um=process.noise, **prior.summary),
        calibration={h.spec.name: dict(h.calibration.record(), penalty=h.alpha, rows=h.rows, reach=h.reach) for h in fitted}
        | ({"life": dict(vars(fitted_life.calibration), penalty=fitted_life.alpha, reach=fitted_life.reach)} if life else {}))


def one_fold(split):
    train.hide(split.predict)
    out = forecast(split, json.loads(CONFIG.read_text(encoding="utf-8")))
    (OUT / f"fold-{split.fold}.json").write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
    return split.fold, len(out["exposure_s"])


if __name__ == "__main__":
    def git(*a):
        return subprocess.run(["git", *a], cwd=source.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain"):
        raise SystemExit("commit everything first: the seal names the commit that made the forecasts")
    if (OUT / "SEAL.json").exists():
        raise SystemExit("already sealed; outer forecasts are made once")
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4, max_tasks_per_child=1) as pool:
        print(list(pool.map(one_fold, train.splits("outer"))))
    files = ev.seal(OUT, commit=git("rev-parse", "HEAD"), config_sha256=ev.digest(CONFIG),
                    folds_sha256=ev.digest(source.ROOT / "data/folds.json"), sealed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    print("sealed", files)
