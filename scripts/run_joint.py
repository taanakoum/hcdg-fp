"""Surface and tool-photo readings as one joint factor with correlated errors (candidate N-10, D-068).

    .venv/Scripts/python.exe -B -m scripts.run_joint

Writes docs/hcdg/results/step-09-joint.json.
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.diagnose_gate import KEEP, one_tool
from scripts.run_combinations import EXTRA, flat
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE, compare, show
from scripts.run_robustness import chosen
from scripts.run_structure import forecasts, slim
from wp10_hcdg import train
from wp10_hcdg.calibration import NODES
from wp10_hcdg.numerics import multivariate_t, student_t


def left_out_errors(head, fit):
    """{(tool, pass): error of the left-out proxy around its calibration line, tool mean removed}."""
    out = {}
    for t in fit:
        ridge = train._ridge(head.spec, tuple(u for u in fit if u != t), head.rows)
        blocks, valid, grade, early, _ = train.head_rows(head.spec, t)
        use = np.flatnonzero(valid & np.isfinite(grade) & early)
        e = ridge.predict([b[use] for b in blocks], head.alpha) - head.calibration.slope * grade[use]
        out |= {(t, k): v for k, v in zip(use, e - e.mean())}
    return out


def tables(a, b, tool, wear, corr):
    """{pass: log likelihood [tool error of a, tool error of b, 1, wear]}; one reading alone keeps its own law."""
    ra, rb = (train.head_rows(h.spec, tool) for h in (a, b))
    za, zb = a.proxies(ra[0]), b.proxies(rb[0])
    ca, cb = a.calibration, b.calibration
    cov = np.array([[ca.scale ** 2, corr * ca.scale * cb.scale], [corr * ca.scale * cb.scale, cb.scale ** 2]])
    shift = [NODES * c.tool_sd for c in (ca, cb)]
    out = {}
    for k in range(len(za)):
        ea = za[k] - ca.intercept - ca.slope * wear[None] - shift[0][:, None]
        eb = zb[k] - cb.intercept - cb.slope * wear[None] - shift[1][:, None]
        if ra[1][k] and rb[1][k]:
            e = np.stack(np.broadcast_arrays(ea[:, None], eb[None]), axis=-1)
            out[k] = (min(ca.power, cb.power) * multivariate_t(e, cov))[:, :, None]
        elif ra[1][k]:
            out[k] = ca.power * np.broadcast_to(student_t(ea, ca.scale)[:, None, None], (7, 7, 1, len(wear)))
        elif rb[1][k]:
            out[k] = cb.power * np.broadcast_to(student_t(eb, cb.scale)[None, :, None], (7, 7, 1, len(wear)))
    return out


def joint(tool):
    path = KEEP / f"joint-{tool.split('/')[1]}.pkl"
    if path.exists():
        return tool, pickle.loads(path.read_bytes())
    pick, engines, out = chosen(), {}, {}
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine = engines.setdefault(process, train.Forecaster(process))
        a, b = train.fit_head(spec, s.fit), train.fit_head(EXTRA["tool photo"], s.fit)
        ea, eb = left_out_errors(a, s.fit), left_out_errors(b, s.fit)
        both = sorted(set(ea) & set(eb))
        corr = 0.5 * float(np.corrcoef([ea[k] for k in both], [eb[k] for k in both])[0, 1])
        f = flat(engine, prior, tool, None, tables(a, b, tool, engine.grid.wear, corr),
                 np.multiply.outer(a.calibration.weights, b.calibration.weights))
        out[s.fold] = dict(slim(f), corr=corr)
    path.write_bytes(pickle.dumps(out))
    return tool, out


if __name__ == "__main__":
    tools = sorted({s.predict for s in train.splits("inner")})
    with ProcessPoolExecutor(3) as pool:
        done = dict(pool.map(joint, tools))
    fit = {(s.fold, s.predict): s.fit for s in train.splits("inner")}
    out = {"main": {k: one_tool(k[1])[1][k[0]]["model"] for k in fit},
           "two factors": {k: forecasts(k[1])[1]["tool photo", k[0]] for k in fit}, "joint factor": {k: done[k[1]][k[0]] for k in fit}}
    out |= {f"{n} + life": {k: train.add_life(f, fit[k], k[1], FORCE) for k, f in v.items()} for n, v in out.items()}
    r = compare(out, "main + life")
    r["correlation"] = sorted(round(v["corr"], 3) for d in done.values() for v in d.values())
    (RESULTS / "step-09-joint.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    show(r)
    print("shrunk correlations", r["correlation"][::15])
