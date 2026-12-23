"""Causes learned where settings vary, used where they do not (D-109, D-110).

    .venv/Scripts/python.exe -B -m scripts.run_step14 [effects|transport ...]

Writes docs/hcdg/results/step-14-<part>.json. The search for graphs (H4d) is in scripts/run_discovery.py, which no forecast imports.
"""

import json
import sys
from functools import lru_cache

import numpy as np

from scripts import extract_common, run_fleet
from scripts.run_heads import RESULTS
from scripts.run_step13 import MARGIN, MOST, compare, full_name
from wp11_fleet import causes, data
from wp11_fleet.data import DATASETS

KIENZLE = dict(depth=float(np.log(2)), feed=float(0.75 * np.log(2)))  # force ~ depth x feed^0.75, per doubling


def write(part, r):
    (RESULTS / f"step-14-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")


@lru_cache(maxsize=None)
def table(dataset):
    """One row per tool: name, settings, log load at the start, log wear rate, log life (NaN if unknown)."""
    s = extract_common.load(dataset, "series")
    out = []
    for t in data.load(dataset):
        v = s["values"][s["tool"] == full_name(t).split("/")[1]][:, 0, 0]
        v = v[np.isfinite(v)]
        rate = causes.wear_rate(t)
        if rate is not None:
            out.append((t.name, *t.x, np.median(v[:extract_common.FIRST[dataset]]) if len(v) else np.nan, rate, np.log(t.endpoint) if t.endpoint else np.nan))
    names = [r[0] for r in out]
    a = np.array([r[1:] for r in out], float)
    return dict(names=names, x=a[:, :4], load=a[:, 4], rate=a[:, 5], log_life=a[:, 6])


def settings_effects(dataset):
    """{setting: (effect on log wear rate, variance, degrees of freedom)} for the settings that vary."""
    t = table(dataset)
    use = [j for j in range(4) if np.ptp(t["x"][:, j]) > 0]
    b, cov, sd, df = causes.regress(t["rate"], [t["x"][:, j] for j in use])
    return {causes.SETTINGS[j]: (float(b[i]), float(cov[i, i]), df) for i, j in enumerate(use)}


def load_effect(dataset):
    """Effect of log load on log wear rate with steel as covariate where it varies."""
    t = table(dataset)
    ok = np.isfinite(t["load"])
    columns = [t["load"][ok]] + ([t["x"][ok, 3]] if np.ptp(t["x"][ok, 3]) > 0 else [])
    b, cov, sd, df = causes.regress(t["rate"][ok], columns)
    return float(b[0]), float(cov[0, 0]), df


def effects():
    t, out = table("nasa"), dict(tools=len(table("nasa")["names"]))
    f = t["x"][:, [0, 1, 3]]
    names = ("depth", "feed", "steel")
    nasa, matwi = settings_effects("nasa"), settings_effects("matwi")
    for j, n in enumerate(names):
        d, p, count = causes.permutation_test(t["rate"], f, j)
        b, v, df = nasa[n]
        m, mv, mdf = matwi[n]
        low, high = causes.interval(b, v, df)
        out[n] = dict(difference=d, p=p, permutations=count, cause=p < 0.05, nasa=b, nasa_interval=[low, high], matwi=m, matwi_interval=causes.interval(m, mv, mdf),
                      replicated=bool(m * b > 0 and low <= m <= high))
    out["speed"] = dict(matwi=matwi["speed"][0], matwi_interval=causes.interval(*matwi["speed"]), note="constant in NASA, no planned test")
    out["settings_on_load"] = {}
    for d, use in (("nasa", (0, 1, 3)), ("matwi", (0, 1, 2, 3))):
        t = table(d)
        ok = np.isfinite(t["load"])
        b, cov, _, df = causes.regress(t["load"][ok], [t["x"][ok, j] for j in use])
        out["settings_on_load"][d] = {causes.SETTINGS[j]: dict(effect=float(b[i]), interval=causes.interval(b[i], cov[i, i], df)) for i, j in enumerate(use)}
    out["kienzle"] = KIENZLE
    out["load_on_rate"] = {d: dict(effect=(e := load_effect(d))[0], interval=causes.interval(*e), tools=int(np.isfinite(table(d)["load"]).sum()),
                                   load_spread=float(np.nanstd(table(d)["load"], ddof=1)), rate_spread=float(np.std(table(d)["rate"], ddof=1))) for d in DATASETS}
    return out


def draws(dataset):
    """(tool index, k, draw, reference indices) with the reference tools of step 11."""
    everything, names = data.load(dataset), table(dataset)["names"]
    for index, t in enumerate(everything):
        if not t.testable or t.name not in names:
            continue
        pool = [r for i, r in enumerate(everything) if i != index and r.endpoint is not None]
        for k in (2, 4):
            for d in range(run_fleet.DRAWS[k]):
                pick = np.random.default_rng([13, DATASETS.index(dataset), index, k, d]).choice(len(pool), min(k, len(pool)), replace=False)
                yield names.index(t.name), k, d, [names.index(pool[i].name) for i in pick if pool[i].name in names]


def transport():
    out = {}
    for target in DATASETS:
        t, others = table(target), [d for d in DATASETS if d != target]
        forms = {}
        varied = [d for d in others if d != "nonastreda"]  # the load effect of Nonastreda itself may serve the others
        e = {d: load_effect(d) for d in (varied if target == "nonastreda" else others)}
        b, v = causes.average([x[0] for x in e.values()], [x[1] for x in e.values()])
        forms["load"] = dict(columns=t["load"][:, None], effect=[b], variance=[v], sources=list(e))
        if target != "nonastreda":
            s = settings_effects(varied[0])
            shared = [n for n in ("depth", "feed", "steel") if n in s]
            forms["settings"] = dict(columns=t["x"][:, [causes.SETTINGS.index(n) for n in shared]], effect=[s[n][0] for n in shared],
                                     variance=[s[n][1] for n in shared], sources=varied)
        for form, f in forms.items():
            rows = []
            for i, k, d, refs in draws(target):
                refs = [r for r in refs if np.isfinite(f["columns"][r]).all()]
                if not refs or not np.isfinite(f["columns"][i]).all():
                    continue
                base, moved = causes.transport(t["log_life"], f["columns"], f["effect"], refs, i)
                rows.append(dict(tool=t["names"][i], k=k, draw=d, without=abs(base - t["log_life"][i]), borrowed=abs(moved - t["log_life"][i])))
            mean = lambda k, w: {n: float(np.mean([r[w] for r in rows if r["tool"] == n and r["k"] == k])) for n in {r["tool"] for r in rows}}
            c = {k: compare(mean(k, "borrowed"), mean(k, "without")) | dict(without=float(np.mean(list(mean(k, "without").values())))) for k in (2, 4)}
            out[f"{target}, {form}"] = dict(effect=f["effect"], variance=f["variance"], sources=f["sources"], scores=c,
                                            passed=all(v["ratio"] <= 1 - MARGIN and v["better"] >= MOST for v in c.values()), rows=rows)
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ("effects", "transport"):
        r = globals()[part]()
        write(part, r)
        print(part, json.dumps({k: {a: b for a, b in v.items() if a != "rows"} if isinstance(v, dict) else v for k, v in r.items()}, indent=1), flush=True)
