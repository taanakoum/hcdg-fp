"""Are B1 to B4 cutting edges with uneven load? (D-091, D-092)

    .venv/Scripts/python.exe -B -m scripts.run_edges [photos|harmonics|tables|edges|power|low-noise|worst]

photos: contact sheet for E1. harmonics: E2 and the load index. edges: E3 to E5. power: how
often E3 would hold for a known spread. worst: forecasts of the first edge to
reach the limit, from measured wear. Writes docs/hcdg/results/step-12-<part>.json.

Model of one tool: log r_u ~ N(mu, sd_u^2); edge rates log r_e ~ N(log r_u, sd_v^2); edge starting wear ~ N(m, s^2);
each edge a Gamma process that runs with every pass. Given r_u the edges are independent. sd_v = 0 is the model with
one common rate, in which edges differ only by their starting wear.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import rankdata

from scripts.run_heads import RESULTS
from wp10_hcdg import dynamics, train
from wp10_hcdg import eval as ev
from wp10_hcdg.adapters import source
from wp10_hcdg.dynamics import Process, clock
from wp10_hcdg.numerics import student_t
from wp10_hcdg.rate import log_rate
from wp10_hcdg.survival import SurvivalTable, summary
from wp11_fleet.data import crossing

WORKERS, SPACING, LIMIT = 2, 1.0, 110.0
CS, KAPPAS, NOISES = (1.0, 1.25, 1.5), (0.02, 0.05, 0.1, 0.2, 0.4), (3.0, 4.5, 6.0, 8.0, 11.0)
STARTS = tuple(product((10.0, 18.0, 26.0, 34.0), (4.0, 8.0, 12.0, 18.0)))
MU, SD_U = np.log(np.geomspace(40, 240, 15)), (0.1, 0.2, 0.3, 0.45, 0.65)
SD_V = (0.0, 0.05, 0.1, 0.2, 0.3, 0.45)
CACHE = source.ROOT / "artifacts/cache/edges"


def tools():
    return sorted(ev.truth(), key=lambda t: int(t.split("T")[1]))


@lru_cache(maxsize=None)
def grades(tool):
    """[(edge 0-3, exposure in s, grade)] in pass order, and the registered endpoint in s."""
    s = train.series(tool)
    rows = [(int(e.rsplit("/", 1)[0][-1]) - 1, t, y) for e, t, y in zip(s["events"], s["exposure_s"], s["grade"]) if y is not None]
    return rows, s["endpoint_s"]


def edge_table(rows, c):
    """Likelihood of one edge's grades as log [kappa, noise, start, rate]; rows: [(exposure s, grade)]."""
    g = dynamics.grid(c, SPACING)
    n = int(dynamics.W0_TOP / SPACING) + 1
    if not rows:
        return np.zeros((len(KAPPAS), len(NOISES), n, len(g.rate)))
    out = []
    for kappa in KAPPAS:
        b, log = np.ones((len(NOISES), len(g.rate), len(g.wear))), np.zeros(len(NOISES))
        for (_, y), step in reversed(list(zip(rows, dynamics.transitions([t for t, _ in rows], Process(c, kappa), g)))):
            b = step.backward(b * np.stack([np.exp(student_t(y - g.wear, q, dynamics.NU)) for q in NOISES])[:, None])
            top = b.max(axis=(1, 2))
            b, log = b / top[:, None, None], log + np.log(top)
        with np.errstate(divide="ignore"):
            out.append(np.log(b[:, :, :n].transpose(0, 2, 1)) + log[:, None, None])
    return np.stack(out)


@lru_cache(maxsize=None)
def tables(tool, part):
    """[c][edge] -> edge_table of the grades before the limit; part: "all" or "first" half of them."""
    path = CACHE / f"{tool.split('/')[1]}-{part}.npy"
    if not path.exists():
        rows, end = grades(tool)
        rows = [r for r in rows if r[1] <= end]
        rows = rows if part == "all" else rows[:len(rows) // 2]
        x = np.array([[edge_table([(t, y) for e, t, y in rows if e == k], c) for k in range(4)] for c in CS], dtype=np.float32)
        CACHE.mkdir(parents=True, exist_ok=True)
        own = path.with_suffix(f".{os.getpid()}.npy")
        np.save(own, x)
        os.replace(own, path)
    return np.load(path, mmap_mode="r")


def build(tool):
    for part in ("all", "first"):
        tables(tool, part)


def normal(x, mean, sd):
    d = np.exp(-0.5 * ((x[:, None] - np.asarray(mean)) / np.asarray(sd)) ** 2)
    return d / d.sum(axis=0)


def spread_kernel(x, sd):
    """[tool rate, edge rate]"""
    return np.eye(len(x)) if sd == 0 else normal(x, x, sd).T


@lru_cache(maxsize=None)
def edge_likelihood(tool, part):
    """log [c, kappa, noise, start setting, sd_v, tool rate]: product over edges of p(grades | tool rate)."""
    t = tables(tool, part)
    w = normal(np.arange(t.shape[4]) * SPACING, *zip(*STARTS))  # [start, setting]
    out = np.zeros((len(CS), len(KAPPAS), len(NOISES), len(STARTS), len(SD_V), t.shape[5]))
    for i, c in enumerate(CS):
        x = log_rate(dynamics.grid(c, SPACING).rate, c)
        k = np.stack([spread_kernel(x, v) for v in SD_V])
        for e in range(4):
            log = np.asarray(t[i, e], float)
            top = log.max(axis=(2, 3), keepdims=True)
            p = np.einsum("knsr,sm,vur->knmvu", np.exp(log - top), w, k, optimize=True)
            out[i] += np.log(np.maximum(p, 1e-300)) + top[:, :, 0, 0, None, None, None]
    return out


def evidence(tool, part):
    """log p(grades) as [c, kappa, noise, start, sd_v, mu, sd_u]."""
    log = edge_likelihood(tool, part)
    x = log_rate(dynamics.grid(1.0, SPACING).rate, 1.0)  # the same nodes for every c
    m, s = (v.ravel() for v in np.meshgrid(MU, SD_U, indexing="ij"))
    prior, top = normal(x, m, s), log.max(axis=-1, keepdims=True)
    return (np.log(np.exp(log - top) @ prior) + top).reshape(*log.shape[:-1], len(MU), len(SD_U))


def best(total, edge_rates):
    """Index of the largest evidence; without edge rates sd_v is held at zero."""
    x = total.copy()
    if not edge_rates:
        x[:, :, :, :, 1:] = -np.inf
    return np.unravel_index(x.argmax(), x.shape)


def names(i):
    return dict(c=CS[i[0]], kappa=KAPPAS[i[1]], noise=NOISES[i[2]], start=STARTS[i[3]], sd_v=SD_V[i[4]], rate=float(np.exp(MU[i[5]])), sd_u=SD_U[i[6]])


def edge_rates(tool, i):
    """Posterior mean log rate of each edge with a wide spread between edges, given the grades before the limit."""
    x, t = log_rate(dynamics.grid(CS[i[0]], SPACING).rate, CS[i[0]]), tables(tool, "all")[i[0]]
    w, prior = normal(np.arange(t.shape[3]) * SPACING, *STARTS[i[3]])[:, 0], normal(x, [MU[i[5]]], [0.6])[:, 0]
    out = []
    for e in range(4):
        log = np.asarray(t[e, i[1], i[2]], float)
        p = (w @ np.exp(log - log.max())) * prior
        out.append(float(p @ x / p.sum()))
    return out


def spearman(a, b, sign, draws=100000):
    """Rank correlation and one-sided permutation p value for the predicted sign."""
    ra, rb = rankdata(a), rankdata(b)
    r = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(0)
    z = (ra - ra.mean()) / ra.std()
    null = np.array([z[rng.permutation(len(z))] for _ in range(draws)]) @ ((rb - rb.mean()) / rb.std()) / len(z)
    return dict(rho=r, p=float((1 + (sign * null >= sign * r - 1e-12).sum()) / (1 + draws)))


def second_half():
    """E3: log density of the second half of each tool's grades given the first, settings fitted to the other tools."""
    t = tools()
    full, first = ({u: evidence(u, part) for u in t} for part in ("all", "first"))
    total, rows = sum(full.values()), {}
    for u in t:
        a, b = best(total - full[u], False), best(total - full[u], True)
        rows[u] = dict(common=float(full[u][a] - first[u][a]), edge=float(full[u][b] - first[u][b]), common_setting=names(a), edge_setting=names(b), at=a)
    gain = {u: r["edge"] - r["common"] for u, r in rows.items()}
    out = dict(gain_per_tool=gain, mean=float(np.mean(list(gain.values()))), better=sum(v > 0 for v in gain.values()))
    return out | dict(holds=out["mean"] > 0 and out["better"] >= 7, total=total, rows=rows)


def edges():
    t, e3 = tools(), second_half()
    total, rows = e3.pop("total"), e3.pop("rows")
    for u in t:
        rows[u]["edge_log_rates"] = edge_rates(u, rows[u].pop("at"))
    h = json.loads((RESULTS / "step-12-harmonics.json").read_text(encoding="utf-8"))["index"]
    index = [h[u] for u in t]
    spread = [float(np.std(rows[u]["edge_log_rates"], ddof=1)) for u in t]
    life = [grades(u)[1] for u in t]
    e4, e5 = spearman(index, spread, 1), spearman(index, life, -1)
    e4["holds"] = e4["p"] < 0.05
    profile = {str(v): float(total[:, :, :, :, i].max() - total.max()) for i, v in enumerate(SD_V)}
    return dict(E3=e3, E4=e4, E5=e5, tie_force_to_edges=bool(e3["holds"] and e4["holds"]), log_evidence_by_sd_v=profile,
                spread_against_life=spearman(spread, life, -1), index=dict(zip(t, index)), spread=dict(zip(t, spread)), life_s=dict(zip(t, life)), tools=rows)


def harmonics():
    """Power of Fx + Fy at the first seven harmonics of the spindle line, per recording, over the whole pass."""
    from scipy.io import loadmat
    from scipy.signal import welch

    from scripts.extract_features import events
    from wp10_hcdg.adapters import hmm
    wave_hash = hmm.module("wp01.acquire").wave_hash
    stored = loadmat(source.raw_root() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    where = {Path(str(r[0])).stem: r[3] for r in stored}
    grid, out = np.arange(65.0, 68.5, 0.02), {}
    for e in events("force"):
        rid, span = e["payload_ref"].split("#")[1].rstrip("]").split("[")
        a, b = map(int, span.split(":"))
        if wave_hash(where[rid].T) != e["payload_digest"]:
            raise ValueError(f"{rid} differs from the registered recording")
        f, p = welch(np.asarray(where[rid][:2, a:b], float), fs=1000.0, nperseg=8192, axis=1)
        p = p.sum(axis=0)
        power = lambda x: p[abs(f - x) <= 0.4].sum()
        base = grid[np.argmax([sum(np.log(p[abs(f - k * x).argmin()]) for k in range(1, 8)) for x in grid])]
        out[e["event_id"]] = dict(spindle=float(base), power=[float(power(k * base)) for k in range(1, 8)], end=e["origin_end"], tool=e["tool_id"])
    index, shares, fourth = {}, {}, {}
    for t in tools():
        v = [np.array(r["power"]) for r in out.values() if r["tool"] == t and r["end"] <= grades(t)[1]]
        index[t] = float(np.mean([np.log(x[:3].sum() / x[3]) for x in v]))
        shares[t] = np.mean([x / x.sum() for x in v], axis=0).tolist()
        fourth[t] = float(np.mean([x.argmax() == 3 for x in v]))
    return dict(index=index, mean_share_of_harmonics=shares, share_of_passes_with_fourth_largest=fourth,
                tools_with_fourth_largest=int(sum(np.argmax(v) == 3 for v in shares.values())),
                spindle_hz=[float(np.quantile([r["spindle"] for r in out.values()], q)) for q in (0, 0.5, 1)], recordings=out)


def planted(job):
    """E3 on ten simulated tools with the real pass times and photo order, and a known spread of edge rates (D-093)."""
    sd_v, seed, i = job
    global SPACING, CS, KAPPAS, NOISES, STARTS, grades, CACHE
    from tempfile import TemporaryDirectory
    real = {t: grades(t) for t in tools()}
    c, kappa, noise, start = CS[i[0]], KAPPAS[i[1]], NOISES[i[2]], STARTS[i[3]]
    CS, KAPPAS, NOISES, STARTS, SPACING = (c,), (kappa,), (noise,), (start,), 2.0
    rng, made = np.random.default_rng([12, seed, round(100 * sd_v)]), {}
    for t, (rows, _) in real.items():
        s = np.array([x[1] for x in rows])
        r = np.exp(rng.normal(MU[i[5]], SD_U[i[6]]) + sd_v * rng.standard_normal(4)) / clock(dynamics.S_REF, c)
        w = np.clip(rng.normal(*start, 4), 0, None)[:, None] + np.cumsum(
            rng.gamma(np.diff(clock(np.append(0, s) / 1000, c)) / kappa, kappa * r[:, None], (4, len(s))), axis=1)
        end = s[np.argmax(w.mean(axis=0) >= LIMIT)] if w[:, -1].mean() >= LIMIT else s[-1]
        made[t] = [(e, x, float(w[e, k] + noise * rng.standard_t(dynamics.NU))) for k, (e, x, _) in enumerate(rows)], float(end)
    grades = made.__getitem__
    [f.cache_clear() for f in (tables, edge_likelihood, engine)]
    with TemporaryDirectory(ignore_cleanup_errors=True) as d:
        CACHE = Path(d)
        r = second_half()
        tables.cache_clear()
    return dict(sd_v=sd_v, seed=seed, **{k: r[k] for k in ("mean", "better", "holds")})


def power(replicates=8):
    """How often E3 holds when the edges' rates truly spread by sd_v, at the settings fitted to all ten tools."""
    i = best(sum(evidence(t, "all") for t in tools()), False)
    jobs = [(v, k, i) for v in (0.0, 0.2, 0.4) for k in range(replicates)]
    with ProcessPoolExecutor(WORKERS, max_tasks_per_child=1) as pool:
        rows = list(pool.map(planted, jobs))
    return dict(setting=names(i), replicates=replicates, share_that_hold={str(v): float(np.mean([r["holds"] for r in rows if r["sd_v"] == v])) for v in (0.0, 0.2, 0.4)}, rows=rows)


def low_noise_grid():
    global CS, NOISES, CACHE
    CS, NOISES, CACHE = (1.0,), (1.0, 1.5, 2.0, 3.0), CACHE.with_name("edges-low-noise")
    [f.cache_clear() for f in (tables, edge_likelihood)]


def low_noise():
    """E3 with reading noise allowed below 3 um, the edge of the grid at which the fit settled; c = 1 as fitted."""
    with ProcessPoolExecutor(WORKERS, initializer=low_noise_grid) as pool:
        list(pool.map(build, tools()))
    low_noise_grid()
    r = second_half()
    total = r.pop("total")
    r["rows"] = {t: {k: v for k, v in x.items() if k != "at"} for t, x in r["rows"].items()}
    return r | dict(fitted_to_all=dict(common=names(best(total, False)), edges=names(best(total, True))),
                    log_evidence_by_sd_v={str(v): float(total[:, :, :, :, i].max() - total.max()) for i, v in enumerate(SD_V)})


def worst_end(tool):
    """Exposure in s at which the first edge reaches the limit, and that edge (0-3)."""
    rows, _ = grades(tool)
    ends = [crossing([t for e, t, _ in rows if e == k], [y for e, _, y in rows if e == k], LIMIT) for k in range(4)]
    return min((v, k) for k, v in enumerate(ends) if v is not None)


@lru_cache(maxsize=2)
def engine(c, kappa):
    g = dynamics.grid(c, SPACING)
    return g, SurvivalTable(g, Process(c, kappa), LIMIT, train.LONGEST_S, knots=100)


def worst_forecast(tool, i):
    """Forecast at every pass end before the first edge reaches the limit, from grades of earlier passes."""
    c, kappa, noise = CS[i[0]], KAPPAS[i[1]], NOISES[i[2]]
    g, table = engine(c, kappa)
    x, (end, _) = log_rate(g.rate, c), worst_end(tool)
    seen, exposure = {t: (e, y) for e, t, y in grades(tool)[0]}, [t for t in train.series(tool)["exposure_s"] if t < end]
    n = int(dynamics.W0_TOP / SPACING) + 1
    p = np.zeros((4, len(g.rate), len(g.wear)))
    p[:, :, :n] = normal(g.wear[:n], *STARTS[i[3]])[:, 0]
    k, prior = spread_kernel(x, SD_V[i[4]]), normal(x, [MU[i[5]]], [SD_U[i[6]]])[:, 0]
    f, rows = table.f.reshape(len(table.d), len(g.rate), -1), []
    for s, step in zip(exposure, dynamics.transitions(exposure, Process(c, kappa), g)):
        p = step.forward(p)
        alive = np.einsum("krw,erw->ekr", f, p[:, :, :table.n], optimize=True) @ k.T  # [edge, knot, tool rate]
        mass = p.sum(axis=2) @ k.T
        q = np.minimum.accumulate(alive.prod(axis=0) @ prior / (mass.prod(axis=0) @ prior))
        d = clock((s + ev.BIN_EDGES) / 1000, c) - clock(s / 1000, c)
        with np.errstate(over="ignore"):
            rows.append(summary(ev.BIN_EDGES, PchipInterpolator(np.sqrt(table.d), q)(np.sqrt(d))))
        if s in seen:
            e, y = seen[s]
            p[e] *= np.exp(student_t(y - g.wear, noise, dynamics.NU) - student_t(0.0, noise, dynamics.NU))
    left = end - np.array(exposure)
    mean, lo, hi = np.array([r["mean"] for r in rows]), *(np.array([r["quantiles"][q] for r in rows]) for q in (0.05, 0.95))
    miss = np.maximum(lo - left, 0) + np.maximum(left - hi, 0)
    return dict(mae=float(abs(mean - left).mean()), bias=float((mean - left).mean()), coverage90=float(((lo <= left) & (left <= hi)).mean()),
                width=float((hi - lo).mean()), interval_score=float((hi - lo + 20 * miss).mean()), n=len(left))


def worst_one(job):
    return worst_forecast(*job)


def worst():
    t = tools()
    full = {u: evidence(u, "all") for u in t}
    splits = train.splits("inner")
    pick = {(s.fold, s.predict): {n: best(sum(full[u] for u in s.fit), n == "edge rates") for n in ("common rate", "edge rates")} for s in splits}
    jobs = sorted({(k[1], v[n]) for k, v in pick.items() for n in v}, key=lambda j: (j[1], j[0]))
    with ProcessPoolExecutor(WORKERS) as pool:
        done = dict(zip(jobs, pool.map(worst_one, jobs, chunksize=4)))
    scores = {n: {k: done[k[1], v[n]] for k, v in pick.items()} for n in ("common rate", "edge rates")}
    ends = {u: worst_end(u) for u in t}
    scores["elapsed life"] = {}
    for s in splits:
        e, life = ends[s.predict][0], np.mean([ends[u][0] for u in s.fit])
        at = np.array([x for x in train.series(s.predict)["exposure_s"] if x < e])
        d = np.maximum(life - at, 0) - (e - at)
        scores["elapsed life"][s.fold, s.predict] = dict(mae=float(abs(d).mean()), bias=float(d.mean()), n=len(at))
    models = {n: ev.equal_tool(v) for n, v in scores.items()}
    return dict(task="first edge to reach 110 um, isotonic per edge; forecasts from earlier measured wear", models=models,
                edge_minus_common={m: ev.paired(models["edge rates"], models["common rate"], m) for m in ("mae", "interval_score")},
                worst_edge={u: dict(end_s=ends[u][0], edge=f"B{ends[u][1] + 1}", registered_end_s=grades(u)[1]) for u in t},
                settings={f"{k[0]}/{k[1]}": names(v["edge rates"]) for k, v in pick.items()})


def photos():
    """The four tool photos of each tool's middle run, one row per tool (E1)."""
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (4 * 390, 10 * 140), "white")
    draw = ImageDraw.Draw(sheet)
    for i, t in enumerate(tools()):
        runs = sorted({int(e.split("R")[1].split("B")[0]) for e in train.series(t)["events"]})
        r = runs[len(runs) // 2]
        for b in range(4):
            name = f"{t.split('/')[1]}R{r}B{b + 1}"
            sheet.paste(Image.open(source.raw_root() / "tool" / f"{name}.jpg").resize((380, 122)), (b * 390, i * 140 + 16))
            draw.text((b * 390 + 4, i * 140 + 2), name, fill="black")
    sheet.save(source.ROOT / "docs/hcdg/audits/edges.jpg", quality=80)


if __name__ == "__main__":
    for part in sys.argv[1:] or ("photos", "harmonics", "tables", "edges", "power", "low-noise", "worst"):
        if part == "tables":
            with ProcessPoolExecutor(WORKERS) as pool:
                list(pool.map(build, tools()))
            continue
        r = dict(photos=photos, harmonics=harmonics, edges=edges, power=power, worst=worst, **{"low-noise": low_noise})[part]()
        if r:
            (RESULTS / f"step-12-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
            print(json.dumps({k: v for k, v in r.items() if k not in ("recordings", "tools", "settings", "rows")}, indent=1)[:6000])
