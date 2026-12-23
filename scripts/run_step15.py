"""Trust in readings, measured wear bands and synthetic tools (D-119 to D-122).

    .venv/Scripts/python.exe -B -m scripts.run_step15 [trust|synthetic|develop|measure|transfer ...]

Writes docs/hcdg/results/step-15-<part>.json.
"""

import dataclasses
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from scripts import extract_common, extract_patches, run_fleet
from scripts.run_heads import RESULTS
from scripts.run_step13 import MARGIN, MOST, between, compare, full_name, life_by_tool, reference_fit, source_errors, source_tools
from wp11_fleet import bands, data, life, model, sensors, synthetic
from wp11_fleet.data import DATASETS

WORKERS = 3
KS = (2, 4, 8)
FOREIGN = 2.0  # weight of all tools of other datasets in the error law, in tools (D-120)
READERS = {"three": ("three", FOREIGN), "three, old law": ("three", None), "all + look": ("all + look", FOREIGN)}


def write(part, r):
    (RESULTS / f"step-15-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


def error_law(pairs, target, foreign):
    """pairs: (tool, left-out readings)."""
    z, y, tool, dataset = [], [], [], []
    for t, v in pairs:
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            z.append(v[ok])
            y.append(np.array(t.wear)[ok] * data.LIMIT_UM[t.dataset] / 100)
            tool += [full_name(t)] * ok.sum()
            dataset += [t.dataset] * ok.sum()
    return life.calibrate(np.concatenate(z), np.concatenate(y), np.array(tool), np.array(dataset), target, foreign)


def references(dataset, index, k):
    """The reference tools of steps 11 and 13 with their fitted wear model, one draw at a time."""
    everything = data.load(dataset)
    pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
    for d in range(run_fleet.DRAWS[k]):
        pick = np.random.default_rng([13, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)
        chosen = [pool[i] for i in pick]
        yield d, chosen, reference_fit(dataset, index, k, d, chosen)


def trust_tool(job):
    dataset, index, errors = job
    rows, y = sensors.load()
    t, g = data.load(dataset)[index], model.grid()
    n = sum(s < t.endpoint for s in t.exposure)
    s, fits, evidences, keys, laws = t.exposure[:n], [], [], [], []
    for k in KS:
        for d, chosen, fit in references(dataset, index, k):
            fits.append(fit), evidences.append(None), keys.append((k, d, "none"))
            readings = {}
            for arm, (inputs, foreign) in READERS.items():
                if inputs not in readings:
                    readings[inputs] = sensors.read(rows, y, inputs, "own", dataset, [full_name(c) for c in chosen], ())
                r = readings[inputs]
                law = error_law([(c, between(rows, c, r.left_out)) for c in chosen] + errors[inputs], dataset, foreign)
                laws.append(dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **law.record()))
                fits.append(fit), evidences.append(life.evidence(law, between(rows, t, r.log_wear, n), dataset, g.wear)), keys.append((k, d, arm))
    hidden = dataclasses.replace(t, exposure=(), wear=(), endpoint=None)
    out = [dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **run_fleet.scores(v, s, t.endpoint))
           for (k, d, arm), v in zip(keys, life.forecast(hidden, fits, s, evidences))]
    return out, laws


def source_alpha(job):
    rows, y = sensors.load()
    return sensors.choose_source_alpha(rows, y, job[1], source_tools(job[0]))


def trust():
    """Gate N: life forecasts with an error law that listens to the dataset's own tools."""
    pairs = [(d, i) for d in DATASETS for i in dict.fromkeys(v[0] for v in READERS.values())]
    with ProcessPoolExecutor(WORKERS) as pool:
        alphas = dict(zip(pairs, pool.map(source_alpha, pairs)))
        errors = dict(zip(pairs, (v for _, v in pool.map(source_errors, [(d, alphas[d, i], i) for d, i in pairs]))))
        jobs = [(d, i, {k[1]: v for k, v in errors.items() if k[0] == d}) for d in DATASETS for i, t in enumerate(data.load(d)) if t.testable]
        done = list(pool.map(trust_tool, jobs, chunksize=1))
    rows, s = [r for v, _ in done for r in v], {}
    for d in DATASETS:
        for k in KS:
            b = s[f"{d}, {k}"] = {}
            for arm in ("none", *READERS):
                cover = life_by_tool(rows, d, k, arm, "coverage")
                b[arm] = {w: float(np.mean(list(life_by_tool(rows, d, k, arm, w).values()))) for w in ("error", "bias", "coverage", "width", "interval_score")}
                b[arm] |= dict(worst_coverage=min(cover.values()), worst_tool=min(cover, key=cover.get))
            for arm in READERS:
                b[f"{arm} against none"] = compare(life_by_tool(rows, d, k, arm), life_by_tool(rows, d, k, "none"))
            b["three against three, old law"] = compare(life_by_tool(rows, d, k, "three"), life_by_tool(rows, d, k, "three, old law"))
            b["three against all + look"] = compare(life_by_tool(rows, d, k, "three"), life_by_tool(rows, d, k, "all + look"))
    checks = {}
    for key, b in s.items():
        c = b["three against none"]
        checks[key] = bool(c["ratio"] <= 1 - MARGIN and c["better"] >= MOST and b["three"]["worst_coverage"] >= 0.5) if key.startswith("nonastreda") else bool(c["ratio"] <= 1.02)
    return dict(gate=dict(N=all(checks.values()), checks=checks), summary=s, rows=rows, error_laws=[v for _, u in done for v in u])


MADE, WEIGHTS = 50, (0, 1, 2, 4, 8, 16)  # synthetic tools and the total weight they may get, in real tools (D-122)
ARMS = ("real", "real + synthetic", "synthetic only", "real + C-Mixup", "real + broken")
BLOCKS = (*sensors.INPUTS["three"], *sensors.OWN["three"])


def wear_fit(tools):
    """Step 11's wear model for any set of reference tools, kept on disk."""
    names = sorted(t.name for t in tools)
    key = hashlib.sha256(repr(names).encode()).hexdigest()[:16]
    path = model.CACHE / f"step15-{key}.npz"
    if not path.exists():
        r = model.fit(sorted(tools, key=lambda t: t.name), run_fleet.population("nonastreda", True), np.random.default_rng([17, int(key[:8], 16)]))
        np.savez(path, names=names, theta=r["theta"], life=r["life"])
    with np.load(path) as f:
        assert f["names"].tolist() == names
        return f["theta"], float(f["life"])


def passes(rows, tools, scored, life):
    """Features of `tools` and of the left-out tool, with every transform fitted on `tools`; exposure in units of life."""
    y = np.ones(len(rows.tool))
    train = sensors.labelled(rows, y, [full_name(t) for t in tools])
    z = [sensors.design(rows, (b,), train) for b in BLOCKS]
    has = [rows.has[b] if b in sensors.TOKENS else np.isfinite(rows.plain[b]).any(axis=1) for b in BLOCKS]
    keep = [i for i, v in enumerate(z) if v.shape[1]]
    out = []
    for t in (*tools, scored):
        i = np.flatnonzero(rows.tool == full_name(t))
        n = sum(s < t.endpoint for s in t.exposure)
        i = i[:n]
        assert np.allclose(rows.exposure[i], t.exposure[:n])  # Nonastreda has a grade after every pass
        out.append(synthetic.Passes(t.name, np.array(t.exposure[:n]) / life, np.array(t.wear[:n]), tuple(z[b][i] for b in keep),
                                    tuple(has[b][i] for b in keep), t.endpoint / life))
    return out[:-1], out[-1]


def extras(rng, tools, theta, target):
    """Rows to add for every arm; synthetic tools depend on `tools` only."""
    g = synthetic.Generator(tools, theta)
    made = {b: [g.draw(rng, f"s{i}", b) for i in range(MADE)] for b in (False, True)}
    return {"real + synthetic": synthetic.rows(made[False], target)[:3], "real + broken": synthetic.rows(made[True], target)[:3],
            "real + C-Mixup": synthetic.mixed(rng, tools, target)}, made[False]


def scaled(part, weight):
    return part[0], part[1], part[2] * weight / part[2].sum()


def errors_of(log, tool, target):
    """Mean absolute error for each penalty: remaining life as a share of life, or log wear."""
    if target == "wear":
        return np.abs(log - np.log(np.maximum(tool.wear, synthetic.FLOOR))).mean(axis=1)
    return np.abs(np.maximum(np.exp(log), tool.exposure) - tool.life).mean(axis=1) / tool.life


def synthetic_tool(job):
    index, k = job
    rows, _ = sensors.load()
    everything, out, fidelity = data.load("nonastreda"), [], []
    t = everything[index]
    pool = [r for i, r in enumerate(everything) if i != index]
    for d in range(run_fleet.DRAWS[k]):
        pick = np.random.default_rng([13, DATASETS.index("nonastreda"), index, k, d]).choice(len(pool), k, replace=False)  # as in step 11
        chosen = [pool[i] for i in pick]
        theta, life = wear_fit(chosen)
        tools, new = passes(rows, chosen, t, life)
        folds = []
        for j, left in enumerate(chosen):  # everything is made again without the left-out tool, the generator too
            rest = [c for c in chosen if c is not left]
            th, unit = wear_fit(rest)
            folds.append((passes(rows, rest, left, unit), th, j))
        for target in ("life", "wear"):
            rng = lambda *v: np.random.default_rng([17, index, k, d, *v])
            inner = {a: np.zeros((len(WEIGHTS), len(sensors.ALPHAS))) for a in ARMS}
            for (a, b), th, j in folds:
                real, more = synthetic.rows(a, target)[:3], extras(rng(j + 1), a, th, target)[0]
                x = synthetic.rows([b], target)[0]
                for arm in more:
                    for w, weight in enumerate(WEIGHTS):
                        inner[arm][w] += errors_of(synthetic.ridge([real, scaled(more[arm], weight)], sensors.ALPHAS)(x), b, target)
                inner["synthetic only"][:] += errors_of(synthetic.ridge([more["real + synthetic"]], sensors.ALPHAS)(x), b, target)
            inner["real"][:] = inner["real + synthetic"][0]
            real, (more, made) = synthetic.rows(tools, target)[:3], extras(rng(0), tools, theta, target)
            x = synthetic.rows([new], target)[0]
            for arm in ARMS:
                w, q = np.unravel_index(inner[arm].argmin(), inner[arm].shape)
                parts = [real] if arm == "real" else [more["real + synthetic"]] if arm == "synthetic only" else [real, scaled(more[arm], WEIGHTS[w])]
                error = errors_of(synthetic.ridge(parts, sensors.ALPHAS)(x), new, target)[q]
                out.append(dict(tool=t.name, k=k, draw=d, target=target, arm=arm, error=float(error), weight=0 if arm == "real" else WEIGHTS[w], alpha=float(sensors.ALPHAS[q])))
        g, r = synthetic.Generator(tools, theta), rng(99)
        lives = np.sort([g.draw(r, "s").life for _ in range(200)])
        fidelity.append(dict(tool=t.name, k=k, draw=d, rank=float((lives < new.life).mean()), inside90=bool(lives[10] <= new.life <= lives[-11]),
                             spread=float(np.log(lives[-11] / lives[10]))))
    return out, fidelity


def synthetic_tools():
    """Gate S: do synthetic tools make up for real ones?"""
    jobs = [(i, k) for k in KS[::-1] for i in range(len(data.load("nonastreda")))]
    with ProcessPoolExecutor(WORKERS) as pool:
        done = list(pool.map(synthetic_tool, jobs, chunksize=1))
    rows, fidelity = [r for v, _ in done for r in v], [r for _, v in done for r in v]
    mean = lambda k, target, arm, what="error": {n: float(np.mean([r[what] for r in rows if (r["tool"], r["k"], r["target"], r["arm"]) == (n, k, target, arm)]))
                                                 for n in dict.fromkeys(r["tool"] for r in rows)}
    s = {}
    for target in ("life", "wear"):
        for k in KS:
            b = s[f"{target}, {k}"] = {arm: dict(error=float(np.mean(list(mean(k, target, arm).values()))), weight=float(np.mean(list(mean(k, target, arm, "weight").values())))) for arm in ARMS}
            for a, o in (("real + synthetic", "real"), ("synthetic only", "real"), ("real + C-Mixup", "real"), ("real + broken", "real"), ("real + synthetic", "real + C-Mixup")):
                b[f"{a} against {o}"] = compare(mean(k, target, a), mean(k, target, o))
    c = {k: s[f"life, {k}"] for k in KS}
    checks = {f"better with {k}": bool(c[k]["real + synthetic against real"]["ratio"] <= 1 - MARGIN and c[k]["real + synthetic against real"]["better"] >= MOST) for k in (2, 4)}
    checks["no harm with 8"] = bool(c[8]["real + synthetic against real"]["ratio"] <= 1.02)
    checks["better than C-Mixup"] = bool(all(c[k]["real + synthetic against real + C-Mixup"]["ratio"] < 1 for k in (2, 4)))
    f = {k: dict(inside90=float(np.mean([v["inside90"] for v in fidelity if v["k"] == k])), mean_rank=float(np.mean([v["rank"] for v in fidelity if v["k"] == k])),
                 log_spread=float(np.median([v["spread"] for v in fidelity if v["k"] == k]))) for k in KS}
    return dict(gate=dict(S=all(checks.values()), checks=checks), fidelity=f, summary=s, rows=rows, fidelity_rows=fidelity)


DEVELOPMENT = [f"matwi/set{k}" for k in extract_patches.DEVELOPMENT]


def photos(dataset):
    """(tokens on disk, index of the encoded photos, tool, row in sensors.load(), graded wear in um)"""
    rows, y = sensors.load()
    tokens = np.load(extract_common.OUT / f"{dataset}-patches.npy", mmap_mode="r")
    with np.load(extract_common.OUT / f"{dataset}-patches-rows.npz") as f:
        tool, name = np.char.add(dataset + "/", f["tool"]), f["name"]
    names = extract_common.load(dataset, "series")["name"]
    at = {(t, str(n)): i for i, t, n in zip(np.flatnonzero(rows.dataset == dataset), rows.tool[rows.dataset == dataset], names)}
    index = np.array([i for i in range(len(tokens)) if tokens[i, 0, 0].any()])
    row = np.array([at[tool[i], str(name[i])] for i in index])
    keep = np.isfinite(y[row])
    return tokens, index[keep], tool[index[keep]], row[keep], y[row[keep]]


def log_errors(value, wear, tool):
    """{tool: mean absolute error, mean error} of log wear."""
    e = np.log(value) - np.log(wear)
    return {str(t): (float(np.abs(e[tool == t]).mean()), float(e[tool == t].mean())) for t in dict.fromkeys(tool)}


def step13_reader(tools, inputs="all + look"):
    """The reader of step 13 on the same labelled tools, for all rows."""
    rows, y = sensors.load()
    return np.exp(sensors.read(rows, y, inputs, "own", tools[0].split("/")[0], tools, ()).log_wear)


def heights(dataset):
    """Band height in tokens for all rows of sensors.load(), measured without any wear label; NaN without an encoded photo."""
    from PIL import Image
    rows, _ = sensors.load()
    cache = extract_common.OUT / f"{dataset}-bands.npz"
    tokens = np.load(extract_common.OUT / f"{dataset}-patches.npy", mmap_mode="r")
    known = np.flatnonzero(tokens[:, 0, 0, :4].any(axis=1))
    if cache.exists():
        with np.load(cache) as f:
            if np.array_equal(f["known"], known):
                return f["height"]
    jobs = extract_patches.photo_files(dataset)
    names = extract_common.load(dataset, "series")["name"]
    at = {(t, str(n)): i for i, t, n in zip(np.flatnonzero(rows.dataset == dataset), rows.tool[rows.dataset == dataset], names)}
    row = np.array([at[f"{dataset}/{jobs[i][0]}", str(jobs[i][1])] for i in known])
    out = np.full(len(rows.tool), np.nan)
    for t in dict.fromkeys(rows.tool[row]):
        mine = known[rows.tool[row] == t]
        r = row[rows.tool[row] == t]
        lines = [bands.edge_line(extract_patches.gray(dataset, jobs[i][2])) for i in mine]
        d = np.stack([bands.depth(v, *tokens.shape[1:3]) for v in lines])
        first = rows.order[r] < extract_common.FIRST[dataset]
        if not first.any():  # its first photos are not encoded yet, or were never taken
            continue
        bank = bands.own_flank(np.stack([tokens[i] for i in mine[first]]), d[first])
        out[r] = [bands.band_height(np.array(tokens[i]), v, bank) for i, v in zip(mine, d)]
    np.savez(cache, known=known, height=out)
    return out


def compared(tools, tested, dataset="matwi"):
    """Log wear errors of all readers trained on `tools`, on the encoded photos of `tested` after the first passes."""
    rows, y = sensors.load()
    h = heights(dataset)
    i = np.flatnonzero(np.isfinite(h) & np.isfinite(y) & np.isin(rows.tool, tested) & (rows.order >= extract_common.FIRST[dataset]))
    alone, corrected = sensors.read_measured(rows, y, "three", sensors.carried_forward(rows, h), tools)
    train = sensors.labelled(rows, y, tools)
    level = np.average(np.log(y[train]), weights=bands.weights(rows.tool[train]))
    readers = {"measured": alone.log_wear, "measured, corrected by three": corrected.log_wear, "step 13": np.log(step13_reader(tools)),
               "step 13, three": np.log(step13_reader(tools, "three")), "constant": np.full(len(y), level)}
    return {a: log_errors(np.exp(v[i]), y[i], rows.tool[i]) for a, v in readers.items()}, float(corrected.alpha)


def one_development(left):
    rows, y = sensors.load()
    rest = [t for t in DEVELOPMENT if t != left]
    out, alpha = compared(rest, [left])
    tokens, index, tool, row, wear = photos("matwi")
    a, b = np.isin(tool, rest), tool == left
    m = bands.fit(tokens[index[a]], wear[a], tool[a], ["matwi"] * a.sum(), penalty=0.1)
    out["band layer learned from grades"] = log_errors(m.read(tokens[index[b]], "matwi"), wear[b], tool[b])
    i = np.flatnonzero((rows.tool == left) & np.isfinite(heights("matwi")) & np.isfinite(y))
    return left, {k: v[left] for k, v in out.items()}, alpha, float(spearmanr(heights("matwi")[i], y[i])[0])


def develop():
    """The six sets that were looked at, each left out in turn. For design only."""
    heights("matwi")
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(one_development, DEVELOPMENT))
    names = list(done[0][1])
    return dict(gate={}, summary={a: dict(error=float(np.mean([v[a][0] for _, v, _, _ in done])), tool_level=float(np.mean([abs(v[a][1]) for _, v, _, _ in done]))) for a in names},
                rank_with_wear={t: r for t, _, _, r in done}, alpha={t: a for t, _, a, _ in done}, tools={t: v for t, v, _, _ in done})


def judged(errors, best):
    """Means over tools and comparisons of one reader with the others."""
    e = {a: {t: v[0] for t, v in b.items()} for a, b in errors.items()}
    return dict(summary={a: dict(error=float(np.mean(list(v.values()))), tool_level=float(np.mean([abs(q[1]) for q in errors[a].values()]))) for a, v in e.items()},
                comparisons={f"{best} against {a}": compare(e[best], e[a]) for a in e if a != best}, tools=errors)


def measure():
    """Gate M: trained on the six development sets, scored once on the other eleven."""
    rows, _ = sensors.load()
    others = [t for t in dict.fromkeys(rows.tool[rows.dataset == "matwi"]) if t not in DEVELOPMENT]
    errors, alpha = compared(DEVELOPMENT, others)
    r = judged(errors, BEST)
    c = r["comparisons"][f"{BEST} against step 13"]
    return dict(gate=dict(M=bool(c["ratio"] <= 0.8 and c["better"] >= MOST)), alpha=alpha, **r)


BEST = "measured"
PARTS = dict(trust=trust, synthetic=synthetic_tools, develop=develop, measure=measure)


def show_synthetic(r):
    print(json.dumps(r["gate"]), json.dumps(r["fidelity"]))
    for key, b in r["summary"].items():
        print(key, {a: (round(v["error"], 3), round(v["weight"], 1)) for a, v in b.items() if "against" not in a})
        print("   ", {a: (round(v["ratio"], 2), [round(x, 2) for x in v["interval"]], round(v["better"], 2)) for a, v in b.items() if "against" in a})


def show(part, r):
    if part in ("develop", "measure"):
        return print(json.dumps(r, indent=1))
    if part == "synthetic":
        return show_synthetic(r)
    print(json.dumps(r["gate"]))
    for key, b in r["summary"].items():
        print(key, {a: (round(v["error"], 3), round(v["coverage"], 2), round(v["worst_coverage"], 2)) for a, v in b.items() if "against" not in a})
        print("   ", {a: (round(v["ratio"], 2), [round(x, 2) for x in v["interval"]], round(v["better"], 2)) for a, v in b.items() if "against" in a})


if __name__ == "__main__":
    for part in sys.argv[1:]:
        r = PARTS[part]()
        write(part, r)
        show(part, r)
