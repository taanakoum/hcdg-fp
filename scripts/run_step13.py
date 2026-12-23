"""Three modalities across datasets (D-101 to D-108, D-113 to D-117).

    .venv/Scripts/python.exe -B -m scripts.run_step13 [audit|read|gate|forecast|read-2|gate-2|forecast-2|reading-error|text|mantis ...]

Writes docs/hcdg/results/step-13-<part>.json.
"""

import dataclasses
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import spearmanr

from scripts import extract_common, run_fleet
from scripts.run_heads import RESULTS
from wp10_hcdg.adapters import source
from wp11_fleet import data, life, model, sensors, signals
from wp11_fleet.data import DATASETS

WORKERS = 3
DRAWS = {1: 4, 2: 4, 4: 4, 8: 2}  # labelled tools of the target dataset: draws
ARMS = ("own", "zero", "pooled", "shared")
EVIDENCE = ("series", "vision", "all")
TEXT, MANTIS = ("text", "all", "all + text"), ("series", "series + mantis")
VISUAL = ("nonastreda", "matwi")  # datasets with all three modalities
MARGIN, MOST = 0.05, 0.6


def write(part, r):
    (RESULTS / f"step-13-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


def tools_of(dataset):
    """Tools with at least three grades after their first passes."""
    rows, y = sensors.load()
    names = list(dict.fromkeys(rows.tool[rows.dataset == dataset]))
    return [t for t in names if len(sensors.labelled(rows, y, [t])) >= 3]


def audit():
    """What each dataset offers. Counts only."""
    rows, y = sensors.load()
    out = {}
    for d in DATASETS:
        i = rows.dataset == d
        s = rows.plain["series"][i].reshape(i.sum(), len(signals.ROLES), -1)
        names = [t for t in dict.fromkeys(rows.tool[i])]
        out[d] = dict(tools=len(names), passes=int(i.sum()), graded=int(np.isfinite(y[i]).sum()), scored=int((rows.use[i] & np.isfinite(y[i])).sum()),
                      tools_scored=len(tools_of(d)), text=float(rows.has["text"][i].mean()), tool_photo=float(rows.has["vision"][i].mean()),
                      surfaces=float(np.isfinite(rows.plain["surfaces"][i]).all(axis=1).mean()), mantis=float(rows.has["mantis"][i].mean()),
                      series={r: float(np.isfinite(s[:, k, 0]).mean()) for k, r in enumerate(signals.ROLES)},
                      no_load=[t for t in names if not np.isfinite(s[rows.tool[i] == t, 0, 0]).any()],
                      no_thrust=[t for t in names if not np.isfinite(s[rows.tool[i] == t, 1, 0]).any()],
                      wear_um=[float(v) for v in np.nanquantile(y[i], [0, 0.5, 1])])
    limit = {}
    for k in dict.fromkeys(rows.tool[rows.dataset == "matwi"]):
        v = y[(rows.tool == k) & np.isfinite(y)]
        limit[k] = [bool(v.max() >= q) for q in (150, 200)]
    out["files"] = {f.name: source.sha256(f) for f in sorted(extract_common.OUT.glob("*.npz"))}  # rebuildable, not in git
    out["matwi_reaching"] = {"150 um": sum(v[0] for v in limit.values()), "200 um": sum(v[1] for v in limit.values()), "tools": len(limit)}
    return out


def scores(log_wear, y, i):
    e = log_wear[i] - np.log(y[i])
    rank = spearmanr(log_wear[i], y[i])[0] if np.std(log_wear[i]) > 1e-9 and np.std(y[i]) > 0 else np.nan
    return dict(error=float(np.abs(e).mean()), bias=float(e.mean()), um=float(np.abs(np.exp(log_wear[i]) - y[i]).mean()),
                rank=None if np.isnan(rank) else float(rank))


def source_tools(target):
    return tuple(t for d in DATASETS if d != target for t in tools_of(d))


def source_alpha(job):
    target, inputs = job
    rows, y = sensors.load()
    return job, sensors.choose_source_alpha(rows, y, inputs, source_tools(target))


def swapped(rows, y, inputs, tools, test, donor):
    """The *own* head of these tools, fed with the donor's evidence at the same pass."""
    rest = np.flatnonzero(rows.tool == donor)
    r = sensors.read(rows, y, inputs, "own", test.split("/")[0], tools, ())
    i = np.flatnonzero(rows.tool == test)
    out = np.full(len(rows.tool), np.nan)
    out[i] = r.log_wear[rest[np.minimum(np.arange(len(i)), len(rest) - 1)]]
    return out


def one_tool(job):
    dataset, test, alphas, kinds, arms = job
    rows, y = sensors.load()
    names = tools_of(dataset)
    pool, sources, index = [t for t in names if t != test], source_tools(dataset), names.index(test)
    i, out = sensors.labelled(rows, y, [test]), []
    add = lambda k, d, inputs, arm, log_wear, **more: out.append(dict(dataset=dataset, tool=test, k=k, draw=d, inputs=inputs, arm=arm, **scores(log_wear, y, i), **more))
    for inputs in kinds:
        add(0, 0, inputs, "zero", sensors.read(rows, y, inputs, "zero", dataset, (), sources, alphas[dataset, inputs]).log_wear)
    for k, draws in DRAWS.items():
        for d in range(draws):
            chosen = [pool[j] for j in np.random.default_rng([16, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)]
            level = np.mean([np.log(y[sensors.labelled(rows, y, [t])]).mean() for t in chosen])
            add(k, d, "constant", "own", np.full(len(y), level))
            add(k, d, "exposure", "own", sensors.read(rows, y, "exposure", "own", dataset, chosen, ()).log_wear)
            for inputs in kinds:
                for arm in arms:
                    r = sensors.read(rows, y, inputs, arm, dataset, chosen, sources, alphas[dataset, inputs])
                    add(k, d, inputs, arm, r.log_wear, alpha=r.alpha)
            if k == 8 and kinds[-1] in ("all", "all + look"):
                donor = pool[index % len(pool)]
                add(k, d, f"{kinds[-1]}, swapped", "own", swapped(rows, y, kinds[-1], chosen, test, donor), donor=donor)
    return out


def added(kinds, more, base, targets):
    """What an extra input brings, for the parts that need the slower encoders."""
    assert all((extract_common.OUT / f"{d}-{more.split()[-1]}.npz").exists() for d in targets)
    r, out = read(kinds, targets), {}
    e = lambda *key: by_tool(r["rows"], *key)
    for d in targets:
        for k in (2, 4, 8):
            for arm in ("own", "shared"):
                out[f"{d}, {k}, {arm}"] = compare(e(d, k, more, arm), e(d, k, base, arm))
    return dict(with_against_without=out, **r)


def text():
    """Text alone, and text added to its own sources."""
    return added(TEXT, "all + text", "all", DATASETS)


def mantis():
    """The force tokens of handbook 5.1 next to the descriptors, in the datasets that have force."""
    return added(MANTIS, "series + mantis", "series", VISUAL)


def read(kinds=EVIDENCE, targets=DATASETS, arms=("own", "pooled", "shared")):
    with ProcessPoolExecutor(WORKERS) as pool:
        alphas = dict(pool.map(source_alpha, [(d, i) for d in targets for i in kinds]))
        jobs = [(d, t, alphas, kinds, arms) for d in targets for t in tools_of(d)]
        rows = [r for v in pool.map(one_tool, jobs, chunksize=1) for r in v]
    return dict(source_alpha={f"{d}, {i}": a for (d, i), a in alphas.items()}, summary=summarise(rows), rows=rows)


def by_tool(rows, dataset, k, inputs, arm, what="error"):
    out = {}
    for r in rows:
        if (r["dataset"], r["k"], r["inputs"], r["arm"]) == (dataset, k, inputs, arm) and r[what] is not None:
            out.setdefault(r["tool"], []).append(r[what])
    return {t: float(np.mean(v)) for t, v in out.items()}


def summarise(rows):
    """Mean over draws, then over tools."""
    out = {}
    for key in dict.fromkeys((r["dataset"], r["k"], r["inputs"], r["arm"]) for r in rows):
        out[", ".join(map(str, key))] = {w: float(np.mean(list(v.values()))) if (v := by_tool(rows, *key, w)) else None for w in ("error", "bias", "um", "rank")}
    return out


def compare(a, b):
    """a against b, both {tool: error}: ratio of means, share of tools improved, bootstrap interval of the ratio."""
    names = sorted(a)
    x, y = np.array([a[t] for t in names]), np.array([b[t] for t in names])
    i = np.random.default_rng(0).integers(len(x), size=(4000, len(x)))
    return dict(ratio=float(x.mean() / y.mean()), better=float((x < y).mean()), tools=len(x),
                interval=np.quantile(x[i].mean(axis=1) / y[i].mean(axis=1), [0.05, 0.95]).tolist())


def read_2():
    """Round two: absolute look in the own part, and the guard."""
    return read(("all + look",), arms=("own", "pooled", "shared", "guarded"))


def gate_2():
    return gate("read-2", "all + look", "guarded")


def gate(part="read", inputs="all", arm="shared"):
    rows, out = json.loads((RESULTS / f"step-13-{part}.json").read_text(encoding="utf-8"))["rows"], {}
    e = lambda *key: by_tool(rows, *key)
    good = lambda c: c["ratio"] <= 1 - MARGIN and c["better"] >= MOST
    for d in DATASETS:
        a = compare(e(d, 8, inputs, "own"), e(d, 8, "exposure", "own"))
        swap = compare(e(d, 8, inputs, "own"), e(d, 8, f"{inputs}, swapped", "own"))
        out[d] = dict(information=a, against_swapped=swap, H3a=good(a), transfer={})
        for k in (1, 2, 4, 8):
            own, erm = (compare(e(d, k, inputs, arm), e(d, k, inputs, other)) for other in ("own", "pooled"))
            clock = compare(e(d, k, inputs, arm), e(d, k, "exposure", "own"))
            out[d]["transfer"][k] = dict(against_own=own, against_pooled=erm, against_exposure=clock, passed=good(own) and erm["ratio"] <= 1)
        out[d]["H3b"] = all(out[d]["transfer"][k]["passed"] for k in (2, 4))
    return dict(H3a=all(out[d]["H3a"] for d in VISUAL), H3b=all(out[d]["H3b"] for d in VISUAL), datasets=out)


def full_name(tool):
    return tool.name if "/" in tool.name else f"{tool.dataset}/{tool.name}"


def between(rows, tool, log_wear, n=None):
    """Sensor readings of a tool at its first n wear readings: the median over the passes since the previous one."""
    i = np.flatnonzero((rows.tool == full_name(tool)) & rows.use)
    s = np.asarray(tool.exposure[:n])
    slot = np.searchsorted(s, rows.exposure[i] - 1e-9 * s[-1])
    return np.array([np.median(v) if len(v := log_wear[i[slot == j]]) else np.nan for j in range(len(s))])


def source_errors(job):
    """Readings of every source tool by a head that did not see it, for the error law."""
    target, alpha, inputs = job
    rows, y = sensors.load()
    sources, out = source_tools(target), []
    fleet = {full_name(t): t for d in DATASETS if d != target for t in data.load(d)}
    a = int(np.abs(sensors.ALPHAS - alpha).argmin())
    for name in sources:
        if name in fleet:
            train = sensors.labelled(rows, y, [u for u in sources if u != name])
            out.append((fleet[name], between(rows, fleet[name], sensors.fit_predict(rows, y, inputs, train)[a])))
    return target, out


def error_law(pairs, target):
    """pairs: (tool, left-out readings)."""
    z, y, tool, dataset = [], [], [], []
    for t, v in pairs:
        ok = np.isfinite(v)
        if ok.sum() >= 2:
            z.append(v[ok])
            y.append(np.array(t.wear)[ok] * data.LIMIT_UM[t.dataset] / 100)
            tool += [full_name(t)] * ok.sum()
            dataset += [t.dataset] * ok.sum()
    return life.calibrate(np.concatenate(z), np.concatenate(y), np.array(tool), np.array(dataset), target)


def reference_fit(dataset, index, k, d, chosen):
    """Step 11's fit for one draw of reference tools, kept on disk: both rounds need the same ones."""
    seed = [13, DATASETS.index(dataset), index, k, d]
    path = model.CACHE / f"step13-{dataset}-{index}-{k}-{d}.npz"
    if not path.exists():
        r = model.fit(chosen, run_fleet.population(dataset, True), np.random.default_rng(seed))
        np.savez(path, names=[c.name for c in chosen], theta=r["theta"], life=r["life"], z_ref=r["z_ref"])
    with np.load(path) as f:
        assert f["names"].tolist() == [c.name for c in chosen]
        return dict(theta=f["theta"], life=float(f["life"]), z_ref=f["z_ref"])


def life_tool(job):
    dataset, index, alpha, errors, inputs, borrowed = job
    rows, y = sensors.load()
    everything = data.load(dataset)
    t = everything[index]
    pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
    n = sum(s < t.endpoint for s in t.exposure)
    s, g = t.exposure[:n], model.grid()
    donor = pool[index % len(pool)]
    fits, evidences, keys, laws = [], [], [], []
    for k in (2, 4):
        for d in range(run_fleet.DRAWS[k]):
            seed = [13, DATASETS.index(dataset), index, k, d]  # the draws of step 11
            chosen = [pool[i] for i in np.random.default_rng(seed).choice(len(pool), min(k, len(pool)), replace=False)]
            fit = reference_fit(dataset, index, k, d, chosen)
            for arm in ("none", "own", borrowed):
                if arm == "none":
                    fits.append(fit), evidences.append(None), keys.append((k, d, "none"))
                    continue
                r = sensors.read(rows, y, inputs, arm, dataset, [full_name(c) for c in chosen], source_tools(dataset), alpha)
                law = error_law([(c, between(rows, c, r.left_out)) for c in chosen] + errors, dataset)
                laws.append(dict(k=k, draw=d, arm=arm, **law.record()))
                fits.append(fit), evidences.append(life.evidence(law, between(rows, t, r.log_wear, n), dataset, g.wear)), keys.append((k, d, arm))
                if arm == borrowed:
                    v = between(rows, donor, r.log_wear)
                    v = np.concatenate([v, np.full(max(n - len(v), 0), np.nan)])[:n]
                    fits.append(fit), evidences.append(life.evidence(law, v, dataset, g.wear)), keys.append((k, d, "swapped"))
    hidden = dataclasses.replace(t, exposure=(), wear=(), endpoint=None)
    # equal evidence on the same fit gives the same forecast (guarded is often own), so it is computed once
    same = [next(j for j in range(i + 1) if fits[j] is fits[i] and (evidences[j] is evidences[i] or evidences[j] is not None and evidences[i] is not None
                 and np.array_equal(evidences[j], evidences[i]))) for i in range(len(fits))]
    once = sorted(set(same))
    done = dict(zip(once, life.forecast(hidden, [fits[i] for i in once], s, [evidences[i] for i in once])))
    out = [dict(dataset=dataset, tool=t.name, k=k, draw=d, arm=arm, **run_fleet.scores(done[j], s, t.endpoint)) for (k, d, arm), j in zip(keys, same)]
    plain = [(f, key) for f, key in zip(fits, keys) if key[2] == "none"]
    for (_, (k, d, _)), v in zip(plain, model.forecast(hidden, [f for f, _ in plain], s, t.wear[:n])):
        out.append(dict(dataset=dataset, tool=t.name, k=k, draw=d, arm="measured", **run_fleet.scores(v, s, t.endpoint)))
    return out, [dict(dataset=dataset, tool=t.name, **v) for v in laws]


def forecast(part="read", inputs="all", arm="shared"):
    alphas = json.loads((RESULTS / f"step-13-{part}.json").read_text(encoding="utf-8"))["source_alpha"]
    with ProcessPoolExecutor(WORKERS) as pool:
        errors = dict(pool.map(source_errors, [(d, alphas[f"{d}, {inputs}"], inputs) for d in DATASETS]))
        jobs = [(d, i, alphas[f"{d}, {inputs}"], errors[d], inputs, arm) for d in DATASETS for i, t in enumerate(data.load(d)) if t.testable]
        done = list(pool.map(life_tool, jobs, chunksize=1))
    rows = [r for v, _ in done for r in v]
    return dict(summary=life_summary(rows, arm), gate=life_gate(rows, arm), rows=rows, error_laws=[r for _, v in done for r in v])


def forecast_2():
    return forecast("read-2", "all + look", "guarded")


def reading_error():
    """Diagnosis after round two: the error per tool that the forecasts assumed, against the one that the readings had (log units)."""
    read, life_rows = (json.loads((RESULTS / f"step-13-{p}.json").read_text(encoding="utf-8")) for p in ("read-2", "forecast-2"))
    out = {}
    for d in DATASETS:
        for k in (2, 4):
            actual = by_tool([dict(r, square=r["bias"] ** 2) for r in read["rows"]], d, k, "all + look", "own", "square")
            assumed = [r["shift_sd"] for r in life_rows["error_laws"] if (r["dataset"], r["k"], r["arm"]) == (d, k, "own")]
            out[f"{d}, {k}"] = dict(assumed=float(np.median(assumed)), actual=float(np.sqrt(np.mean(list(actual.values())))), tools=len(actual))
    return out


def life_by_tool(rows, dataset, k, arm, what="error"):
    out = {}
    for r in rows:
        if (r["dataset"], r["k"], r["arm"]) == (dataset, k, arm):
            out.setdefault(r["tool"], []).append(r[what])
    return {t: float(np.mean(v)) for t, v in out.items()}


def life_summary(rows, main="shared"):
    out = {}
    for d in DATASETS:
        for k in (2, 4):
            b = out[f"{d}, {k}"] = {}
            for arm in ("none", "own", main, "swapped", "measured"):
                cover = life_by_tool(rows, d, k, arm, "coverage")
                b[arm] = {w: float(np.mean(list(life_by_tool(rows, d, k, arm, w).values()))) for w in ("error", "bias", "coverage", "width", "interval_score")}
                b[arm] |= dict(worst_coverage=min(cover.values()), worst_tool=min(cover, key=cover.get))
            for other in ("none", "own", "swapped", "measured"):
                b[f"{main} against {other}"] = compare(life_by_tool(rows, d, k, main), life_by_tool(rows, d, k, other))
    return out


def life_gate(rows, main="shared"):
    s, out = life_summary(rows, main), {}
    for d in DATASETS:
        for k in (2, 4):
            b = s[f"{d}, {k}"]
            out[f"{d}, {k}"] = dict(better=b[f"{main} against none"]["ratio"] <= 1 - MARGIN, coverage=b[main]["worst_coverage"] >= 0.5)
    return dict(H3c=all(all(out[f"{d}, {k}"].values()) for d in VISUAL for k in (2, 4)), checks=out)


def show(part, r):
    part = part.removesuffix("-2")
    if "with_against_without" in r:
        print(json.dumps({k: (round(v["ratio"], 3), round(v["better"], 2)) for k, v in r["with_against_without"].items()}))
        part = "read"
    if part == "forecast":
        for key, b in r["summary"].items():
            print(key, {a: {w: v if isinstance(v, str) else round(v, 3) for w, v in b[a].items()} for a in b if " against " not in a})
            print("   ", {a: (round(v["ratio"], 3), f"{v['better']:.0%} of {v['tools']}") for a, v in b.items() if " against " in a})
        print(json.dumps(r["gate"]))
    elif part == "read":
        for d in DATASETS:
            print(d)
            for k in (0, *DRAWS):
                print("  k", k, {f"{key.split(', ', 2)[2]}": round(v["error"], 3) for key, v in r["summary"].items() if key.startswith(f"{d}, {k}, ")})
    else:
        print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "summary", "source_alpha")}, indent=1))


if __name__ == "__main__":
    for part in sys.argv[1:] or ("audit", "read", "gate"):
        r = globals()[part.replace("-", "_")]()
        write(part, r)
        show(part, r)
