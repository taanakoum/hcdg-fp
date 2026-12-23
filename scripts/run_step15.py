"""Trust in readings, measured wear bands and synthetic tools (D-119 to D-122).

    .venv/Scripts/python.exe -B -m scripts.run_step15 [trust|weights|synthetic|fidelity|direct|develop|measure|transfer|life ...]

Writes docs/hcdg/results/step-15-<part>.json.
"""

import dataclasses
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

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
    dataset, index, errors, readers = job
    rows, y = sensors.load()
    t, g = data.load(dataset)[index], model.grid()
    n = sum(s < t.endpoint for s in t.exposure)
    s, fits, evidences, keys, laws = t.exposure[:n], [], [], [], []
    for k in KS:
        for d, chosen, fit in references(dataset, index, k):
            fits.append(fit), evidences.append(None), keys.append((k, d, "none"))
            readings = {}
            for arm, (inputs, foreign) in readers.items():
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


def foreign_weight():
    """Sensitivity of gate N to the weight of the other datasets in the error law (D-120), Nonastreda only."""
    readers = {f"weight {w:g}": ("three", w) for w in (1.0, 2.0, 4.0)}
    errors = {"three": source_errors(("nonastreda", source_alpha(("nonastreda", "three")), "three"))[1]}
    with ProcessPoolExecutor(2) as pool:
        rows = [r for v, _ in pool.map(trust_tool, [("nonastreda", i, errors, readers) for i in range(len(data.load("nonastreda")))], chunksize=1) for r in v]
    s, at = {}, lambda k, arm, what="error": life_by_tool(rows, "nonastreda", k, arm, what)
    for k in KS:
        s[k] = {arm: dict(error=float(np.mean(list(at(k, arm).values()))), worst_coverage=min(at(k, arm, "coverage").values()), against_none=compare(at(k, arm), at(k, "none"))) for arm in readers}
    return dict(gate={}, summary=s, rows=rows)


def trust():
    """Gate N: life forecasts with an error law that listens to the dataset's own tools."""
    pairs = [(d, i) for d in DATASETS for i in dict.fromkeys(v[0] for v in READERS.values())]
    with ProcessPoolExecutor(WORKERS) as pool:
        alphas = dict(zip(pairs, pool.map(source_alpha, pairs)))
        errors = dict(zip(pairs, (v for _, v in pool.map(source_errors, [(d, alphas[d, i], i) for d, i in pairs]))))
        jobs = [(d, i, {k[1]: v for k, v in errors.items() if k[0] == d}, READERS) for d in DATASETS for i, t in enumerate(data.load(d)) if t.testable]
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


def direct():
    """Afterwards, from stored scores only: life read directly from all three modalities (arm "real" of the synthetic part) against the wear model."""
    read = lambda part: json.loads((RESULTS / f"step-15-{part}.json").read_text(encoding="utf-8"))["rows"]
    trust_rows = [r for r in read("trust") if r["dataset"] == "nonastreda"]
    direct_rows = [dict(r, dataset="nonastreda") for r in read("synthetic") if r["target"] == "life" and r["arm"] == "real"]
    keys = lambda rows, arm: {(r["tool"], r["k"], r["draw"]) for r in rows if r["arm"] == arm}
    assert keys(trust_rows, "three") == keys(direct_rows, "real")  # same tools, same reference tools
    s = {}
    for k in KS:
        a = {"direct, three": life_by_tool(direct_rows, "nonastreda", k, "real")} | {arm: life_by_tool(trust_rows, "nonastreda", k, arm) for arm in ("none", "three")}
        s[k] = {n: dict(error=float(np.mean(list(v.values()))), worst=max(v.values())) for n, v in a.items()}
        s[k] |= {f"direct, three against {n}": compare(a["direct, three"], a[n]) for n in ("none", "three")}
    return dict(gate={}, summary=s)


def area(score, real):
    """Share of pairs (real pass, synthetic pass) that are put in the right order; 0.5 is chance."""
    a, b = score[real], score[~real]
    return float((np.sum(a[:, None] > b) + 0.5 * np.sum(a[:, None] == b)) / (len(a) * len(b)))


def told_apart(job):
    """Can a classifier tell passes of an unseen real tool from synthetic ones? Trained on the generator's real tools against synthetic tools."""
    index, broken = job
    rows, _ = sensors.load()
    everything = data.load("nonastreda")
    chosen = [r for i, r in enumerate(everything) if i != index]
    pick = np.random.default_rng([13, DATASETS.index("nonastreda"), index, 8, 0]).choice(len(chosen), 8, replace=False)
    chosen = [chosen[i] for i in pick]
    theta, unit = wear_fit(chosen)
    tools, new = passes(rows, chosen, everything[index], unit)
    rng, g = np.random.default_rng([19, index, broken]), synthetic.Generator(tools, theta)
    made = [g.draw(rng, f"s{i}", broken) for i in range(24)]

    def features(group):
        x, wear, _, _ = synthetic.rows(group, "wear")
        x = np.concatenate([x, wear[:, None]], axis=1)  # wear is given: do the features fit it?
        return np.concatenate([x, x * wear[:, None]], axis=1)
    x = [features(v) for v in (tools, made[:16], [new], made[16:])]
    w = [bands.weights(np.concatenate([np.full(len(t.wear), i) for i, t in enumerate(v)])) for v in (tools, made[:16])]
    score = synthetic.ridge([(x[0], np.ones(len(x[0])), w[0]), (x[1], np.zeros(len(x[1])), w[1] / 2)], np.array([1.0]))
    return area(score(np.concatenate(x[2:]))[0], np.arange(len(x[2]) + len(x[3])) < len(x[2]))


def fidelity():
    """The check promised in D-122, for the generator and for the broken one. either_way: areas below one half also mean that a tool stands out."""
    n = len(data.load("nonastreda"))
    with ProcessPoolExecutor(2) as pool:
        a = list(pool.map(told_apart, [(i, b) for b in (False, True) for i in range(n)]))
    return dict(gate={}, summary={name: dict(area=float(np.mean(v)), either_way=float(np.mean(np.maximum(v, 1 - np.array(v)))), tools=v) for name, v in (("synthetic", a[:n]), ("broken", a[n:]))})


PENALTY = 0.1  # of the learned layer
DEVELOPMENT = [f"matwi/set{k}" for k in extract_patches.DEVELOPMENT]


@lru_cache(maxsize=None)
def encoded(dataset):
    """(tokens on disk, index of the encoded photos, [their (tool, pass, loader)], row of each in sensors.load())"""
    rows, _ = sensors.load()
    tokens = np.load(extract_common.OUT / f"{dataset}-patches.npy", mmap_mode="r")
    jobs, names = extract_patches.photo_files(dataset), extract_common.load(dataset, "series")["name"]
    at = {(t, str(n)): i for i, t, n in zip(np.flatnonzero(rows.dataset == dataset), rows.tool[rows.dataset == dataset], names)}
    index = np.flatnonzero(tokens[:, 0, 0, :4].any(axis=1))
    return tokens, index, [jobs[i] for i in index], np.array([at[f"{dataset}/{jobs[i][0]}", str(jobs[i][1])] for i in index])


def learned_layer(job):
    """The layer learned from the graded photos of `tools`, kept on disk."""
    dataset, tools = job
    rows, y = sensors.load()
    tokens, index, _, row = encoded(dataset)
    i = np.flatnonzero(np.isin(rows.tool[row], tools) & np.isfinite(y[row]))
    path = model.CACHE.parent / f"bands/layer-{hashlib.sha256(repr((dataset, sorted(tools), index[i].tolist(), PENALTY)).encode()).hexdigest()[:16]}.npz"
    if not path.exists():
        m = bands.fit(tokens[index[i]], y[row[i]], rows.tool[row[i]], [dataset] * len(i), penalty=PENALTY)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=m.mean, basis=m.basis, w=m.w, b=m.b, scale=m.um_per_token[dataset])
    with np.load(path) as f:
        return bands.Band(f["mean"], f["basis"], f["w"], float(f["b"]), {dataset: float(f["scale"])})


def layer_reading(dataset, tools, camera=None):
    """Log readings of that layer for all rows, NaN without an encoded photo. camera: another dataset whose photos are read, in tokens instead of um."""
    rows, _ = sensors.load()
    m, (tokens, index, _, row) = learned_layer((dataset, tuple(tools))), encoded(camera or dataset)
    out = np.full(len(rows.tool), np.nan)
    h = np.concatenate([m.height(np.asarray(tokens[index[i:i + 32]], np.float32)) for i in range(0, len(index), 32)])
    out[row] = np.log(h + 1e-3) + (0.0 if camera else np.log(m.um_per_token[dataset]))
    return out


def log_errors(value, wear, tool):
    """{tool: mean absolute error, mean error} of log wear."""
    e = np.log(value) - np.log(wear)
    return {str(t): (float(np.abs(e[tool == t]).mean()), float(e[tool == t].mean())) for t in dict.fromkeys(tool)}


def step13_reader(tools, inputs="all + look"):
    """The reader of step 13 on the same labelled tools, for all rows."""
    rows, y = sensors.load()
    return np.exp(sensors.read(rows, y, inputs, "own", tools[0].split("/")[0], tools, ()).log_wear)


def tool_heights(job):
    """Band heights of the encoded photos of one tool, in the order of its passes, kept on disk. NaN until its first photos are complete."""
    dataset, name, index, items = job
    path = model.CACHE.parent / f"bands/{dataset}-{name}.npz"
    if path.exists():
        with np.load(path) as f:
            if np.array_equal(f["index"], index):
                return f["height"]
    tokens = np.load(extract_common.OUT / f"{dataset}-patches.npy", mmap_mode="r")
    d = np.stack([bands.depth(bands.edge_line(extract_patches.gray(dataset, i)), *tokens.shape[1:3]) for i in items])
    n = extract_common.FIRST[dataset]
    out = np.full(len(index), np.nan)
    if len(index) >= n:
        bank = bands.own_flank(np.stack([tokens[i] for i in index[:n]]), d[:n])
        out[n - 1:] = [bands.band_height(np.array(tokens[i]), v, bank) for i, v in zip(index[n - 1:], d[n - 1:])]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, index=index, height=out)
    return out


@lru_cache(maxsize=None)
def heights(dataset):
    """Band height in tokens for all rows of sensors.load(), measured without any wear label; NaN without an encoded photo."""
    rows, _ = sensors.load()
    _, index, jobs, row = encoded(dataset)
    out, names = np.full(len(rows.tool), np.nan), np.array([j[0] for j in jobs])
    for t in dict.fromkeys(names):
        i = np.flatnonzero(names == t)
        i = i[np.argsort(rows.order[row[i]], kind="stable")]
        out[row[i]] = tool_heights((dataset, t, index[i], [jobs[k][2] for k in i]))
    return out


def compared(tools, tested, dataset="matwi"):
    """Log wear errors of all readers trained on `tools`, on the encoded photos of `tested` from the fifth on."""
    rows, y = sensors.load()
    h, seen = heights(dataset), {}
    i = np.flatnonzero(np.isfinite(h) & np.isfinite(y) & np.isin(rows.tool, tested) & (rows.order >= extract_common.FIRST[dataset]))

    def layer(names):
        if tuple(names) not in seen:
            seen[tuple(names)] = layer_reading(dataset, names)
        return seen[tuple(names)]
    alone, corrected = sensors.read_measured(rows, y, "three", sensors.photo_reading(rows, y, h, layer), tools)
    train = sensors.labelled(rows, y, tools)
    readers = {"photo": alone.log_wear, "photo, corrected by three": corrected.log_wear, "measured only": sensors.photo_reading(rows, y, h)(tools), "learned only": layer(tools),
               "step 13": np.log(step13_reader(tools)), "step 13, three": np.log(step13_reader(tools, "three")),
               "constant": np.full(len(y), np.average(np.log(y[train]), weights=bands.weights(rows.tool[train])))}
    return {a: log_errors(np.exp(v[i]), y[i], rows.tool[i]) for a, v in readers.items()}, corrected.alpha


def one_development(left):
    rows, y = sensors.load()
    out, alpha = compared([t for t in DEVELOPMENT if t != left], [left])
    i = np.flatnonzero((rows.tool == left) & np.isfinite(heights("matwi")) & np.isfinite(y))
    return left, {k: v[left] for k, v in out.items()}, alpha, float(spearmanr(heights("matwi")[i], y[i])[0])


def prepared(dataset, sets):
    """Fit all layers that will be needed, side by side."""
    heights(dataset)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(learned_layer, [(dataset, s) for s in dict.fromkeys(sets)], chunksize=1))


def develop():
    """The six sets that were looked at, each left out in turn. For design only."""
    without = lambda *left: tuple(t for t in DEVELOPMENT if t not in left)
    prepared("matwi", [without(t) for t in DEVELOPMENT] + [without(t, u) for t in DEVELOPMENT for u in DEVELOPMENT if t < u])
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


def transferred(y, height, layer, tools):
    """Log wear of new photos when only the size of a token is learned, from `tools`: one constant for each of the two readings (D-123)."""
    rows, _ = sensors.load()
    i = sensors.labelled(rows, y, tools)
    i = i[np.isfinite(height[i])]
    w, v = bands.weights(rows.number[i]), []
    for x in (np.log(height + bands.OFFSET), layer):
        v.append(x + np.average(np.log(y[i]) - x[i], weights=w))
    return sensors.carried_forward(rows, bands.together(*v, rows.number, rows.order))


def transfer_tool(index):
    rows, y = sensors.load()
    name, tools = "nonastreda", data.load("nonastreda")
    t, pool = tools[index], [r for i, r in enumerate(tools) if i != index]
    h, layer, out = heights(name), layer_reading("matwi", DEVELOPMENT, name), []
    i = np.flatnonzero((rows.tool == full_name(t)) & np.isfinite(h) & np.isfinite(y) & (rows.order >= extract_common.FIRST[name]))
    for k in (1, 2):
        for d in range(TRANSFER_DRAWS):
            chosen = [full_name(pool[q]) for q in np.random.default_rng([15, index, k, d]).choice(len(pool), k, replace=False)]
            train = sensors.labelled(rows, y, chosen)
            readers = {"band from matwi": transferred(y, h, layer, chosen), "own": np.log(step13_reader(chosen)), "own, three": np.log(step13_reader(chosen, "three")),
                       "constant": np.full(len(y), np.average(np.log(y[train]), weights=bands.weights(rows.number[train])))}
            out += [dict(tool=t.name, k=k, draw=d, arm=a, error=float(np.abs(v[i] - np.log(y[i])).mean()), bias=float((v[i] - np.log(y[i])).mean())) for a, v in readers.items()]
    return out, float(spearmanr(h[i], y[i])[0]), float(spearmanr(layer[i], y[i])[0])


TRANSFER_DRAWS = 5


def transfer():
    """Gate M2: the band learned on MATWI, with only the size of a token learned from one or two labelled Nonastreda tools."""
    heights("nonastreda")
    learned_layer(("matwi", tuple(DEVELOPMENT)))
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(transfer_tool, range(len(data.load("nonastreda")))))
    rows, s = [r for v, _, _ in done for r in v], {}
    names = list(dict.fromkeys(r["tool"] for r in rows))
    by_tool = lambda k, a, what="error": {t: float(np.mean([r[what] for r in rows if (r["tool"], r["k"], r["arm"]) == (t, k, a)])) for t in names}
    for k in (1, 2):
        s[k] = {a: dict(error=float(np.mean(list(by_tool(k, a).values()))), tool_level=float(np.mean(np.abs(list(by_tool(k, a, "bias").values()))))) for a in dict.fromkeys(r["arm"] for r in rows)}
        s[k] |= {f"band from matwi against {a}": compare(by_tool(k, "band from matwi"), by_tool(k, a)) for a in ("own", "own, three", "constant")}
    return dict(gate=dict(M2=all(s[k]["band from matwi against own"]["ratio"] <= 1 - MARGIN for k in (1, 2))), summary=s,
                rank_with_wear={t: dict(measured=a, learned=b) for t, (_, a, b) in zip(names, done)}, rows=rows)


def unseen_layer(tool, dataset="matwi"):
    """Log readings of all rows, every tool read by a layer that was trained without it and without `tool`."""
    rows, _ = sensors.load()
    out = layer_reading(dataset, [u for u in DEVELOPMENT if u != tool])
    for r in DEVELOPMENT:
        if r != tool:
            i = rows.tool == r
            out[i] = layer_reading(dataset, [u for u in DEVELOPMENT if u not in (tool, r)])[i]
    return out


def life_tool(job):
    index, errors = job
    rows, y = sensors.load()
    dataset, g = "matwi", model.grid()
    t = data.load(dataset)[index]
    n = sum(s < t.endpoint for s in t.exposure)
    layer, s, fits, evidences, keys = unseen_layer(full_name(t)), t.exposure[:n], [], [], []
    for k in KS:
        for d, chosen, fit in references(dataset, index, k):
            names = [full_name(c) for c in chosen]
            readers = {"none": None, "three": sensors.read(rows, y, "three", "own", dataset, names, ())}
            readers["photo"], readers["photo + three"] = sensors.read_measured(rows, y, "three", sensors.photo_reading(rows, y, heights(dataset), lambda _: layer), names)
            for arm, r in readers.items():
                law = r and error_law([(c, between(rows, c, r.left_out)) for c in chosen] + errors, dataset, FOREIGN)
                fits.append(fit), keys.append((k, d, arm)), evidences.append(r and life.evidence(law, between(rows, t, r.log_wear, n), dataset, g.wear))
    hidden = dataclasses.replace(t, exposure=(), wear=(), endpoint=None)
    return [dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **run_fleet.scores(v, s, t.endpoint)) for (k, d, arm), v in zip(keys, life.forecast(hidden, fits, s, evidences))]


def life_with_photo():
    """Gate L: does the measured band also make life forecasts in MATWI better?"""
    heights("matwi")
    alpha = source_alpha(("matwi", "three"))
    errors = source_errors(("matwi", alpha, "three"))[1]
    with ProcessPoolExecutor(2) as pool:
        rows = [r for v in pool.map(life_tool, [(i, errors) for i, t in enumerate(data.load("matwi")) if t.testable], chunksize=1) for r in v]
    s, checks, arms = {}, {}, ("none", "three", "photo", "photo + three")
    for k in KS:
        b = s[f"matwi, {k}"] = {}
        for arm in arms:
            cover = life_by_tool(rows, "matwi", k, arm, "coverage")
            b[arm] = {w: float(np.mean(list(life_by_tool(rows, "matwi", k, arm, w).values()))) for w in ("error", "bias", "coverage", "width", "interval_score")}
            b[arm] |= dict(worst_coverage=min(cover.values()), worst_tool=min(cover, key=cover.get))
        for arm in arms[1:]:
            b[f"{arm} against none"] = compare(life_by_tool(rows, "matwi", k, arm), life_by_tool(rows, "matwi", k, "none"))
        b["photo + three against three"] = compare(life_by_tool(rows, "matwi", k, "photo + three"), life_by_tool(rows, "matwi", k, "three"))
        c = b["photo + three against none"]
        checks[k] = bool(c["ratio"] <= 1.02) if k == 2 else bool(c["ratio"] <= 1 - MARGIN and c["better"] >= MOST)
    return dict(gate=dict(L=all(checks.values()), checks=checks), summary=s, rows=rows)


BEST = "photo"
PARTS = dict(trust=trust, weights=foreign_weight, synthetic=synthetic_tools, fidelity=fidelity, direct=direct, develop=develop, measure=measure, transfer=transfer, life=life_with_photo)


def show_synthetic(r):
    print(json.dumps(r["gate"]), json.dumps(r["fidelity"]))
    for key, b in r["summary"].items():
        print(key, {a: (round(v["error"], 3), round(v["weight"], 1)) for a, v in b.items() if "against" not in a})
        print("   ", {a: (round(v["ratio"], 2), [round(x, 2) for x in v["interval"]], round(v["better"], 2)) for a, v in b.items() if "against" in a})


def show(part, r):
    if part in ("develop", "measure", "transfer", "weights", "fidelity", "direct"):
        return print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "tools")}, indent=1))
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
