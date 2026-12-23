"""The model of step 9 under lost, late and corrupted photos and force, on the 40 paired inner splits (gate G4, D-071).

    .venv/Scripts/python.exe -B -m scripts.run_outages

The wear side runs through the ledger for every photo view; force enters afterwards as evidence on total life, so
force views need no new wear forecast. Wear forecasts are kept in artifacts/cache/outages. Writes
docs/hcdg/results/step-09-outages.json.
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.diagnose_gate import one_tool
from scripts.run_combinations import EXTRA
from scripts.run_heads import RESULTS
from scripts.run_life import FORCE
from scripts.run_robustness import STORE, chosen, fallbacks, ids, random
from scripts.run_structure import slim
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import baselines, source
from wp10_hcdg.lineage import Outage

KEEP = source.ROOT / "artifacts/cache/outages"
PHOTOS = ("chip_photo", "work_photo", "tool_photo")
CORRUPTED, NEVER = "corrupted after pass 10", np.inf
# view -> (wear view, force view)
VIEWS = {"clean": ("clean", "clean")}
VIEWS |= {f"photos: {v}": (v, "clean") for v in (
    "workpiece feed lost", "chip feed lost", "tool feed lost", "all feeds lost", "never recorded", "30% never recorded", "50% never recorded",
    "70% never recorded", "10 passes in a row lost", "nothing after pass 10", "3 passes late", "5 passes late", "1-5 passes late", CORRUPTED)}
VIEWS |= {f"force: {v}": ("clean", v) for v in (
    "never recorded", "30% never recorded", "50% never recorded", "70% never recorded", "10 passes in a row lost", "nothing after pass 10",
    "3 passes late", "5 passes late", CORRUPTED, CORRUPTED + ", no guard")}
VIEWS |= {f"both: {v}": (v, v) for v in ("never recorded", "50% never recorded", "nothing after pass 10", CORRUPTED)}
PHOTO_VIEWS = tuple(dict.fromkeys(w for w, _ in VIEWS.values()))


def lost(tool, view, n):
    """Pass indices whose recordings are missing in a view; the draws depend on tool and view only."""
    start = int(random(tool, "burst").integers(4, max(5, n - 14)))
    if view.endswith("% never recorded"):
        share = int(view.split("%")[0]) / 100
        return set(np.flatnonzero(random(tool, f"random {share}").random(n) < share).tolist())
    return {"never recorded": set(range(n)), "all feeds lost": set(range(n)), "10 passes in a row lost": set(range(start, min(n, start + 10))),
            "nothing after pass 10": set(range(10, n))}.get(view, set())


def photo_view(tool, view):
    """(outage, delays) of the photo events."""
    at = ids(tool, *PHOTOS)
    gone = frozenset(e for k in lost(tool, view, len(at)) for e in at[k])
    single = {"workpiece feed lost": "work_photo", "chip feed lost": "chip_photo", "tool feed lost": "tool_photo"}
    if view in single:
        return Outage(feeds=frozenset(sum(ids(tool, single[view]).values(), []))), None
    if view == "all feeds lost":
        return Outage(feeds=gone), None
    if view.endswith("late"):
        r = random(tool, "late 1-5")
        by = {k: int(r.integers(1, 6)) if view.startswith("1-5") else int(view[0]) for k in sorted(at)}
        return Outage(), {e: by[k] for k, events in at.items() for e in events}
    return Outage(recordings=gone), None


def force_view(tool, view, n):
    """Per pass, the pass end from which its force reading is available."""
    first = np.arange(n, dtype=float)
    if view.endswith("late"):
        return first + int(view[0])
    first[sorted(lost(tool, view, n))] = NEVER
    return first


def replay(engine, prior, fitted, tool, view):
    """Forecasts without force under one photo view, event by event."""
    return train.Online(engine, prior, fitted, tool, *photo_view(tool, view), STORE if view == CORRUPTED else None).run()


def with_force(split, wear, life):
    """{view: forecast} from {photo view: forecast without force} and the life evidence. Also the share of queries that have some."""
    n, out, share = len(train.pass_ends(split.predict)[0]), {}, {}
    for view, (photos, force) in VIEWS.items():
        guard = not force.endswith(", no guard")
        force = force.replace(", no guard", "")
        store = STORE if force == CORRUPTED else None
        at = force_view(split.predict, force, n)
        out[view] = train.add_life(wear[photos], split.fit, split.predict, life, at, store, guard)
        use = train.fit_life(life, split.fit).readings(split.predict, store, guard)[2]
        share[view] = float(np.mean([(use & (at <= q)).any() for q in range(n)]))
    return out, share


def wear_side(job):
    """Wear forecasts of one inner split for every photo view, kept between runs."""
    fold, tool, surface_only = job
    path = KEEP / f"{fold}-{tool.split('/')[1]}.pkl"
    out = pickle.loads(path.read_bytes()) if path.exists() else {}
    split = next(s for s in train.splits("inner") if (s.fold, s.predict) == (fold, tool))
    spec, c = chosen()[fold]
    process, prior = train.fit_process(split.fit, c, "all passes")
    engine = train.Forecaster(process)
    fitted = [train.fit_head(h, split.fit) for h in [*fallbacks(spec), *([] if surface_only else [EXTRA["tool photo"]])]]
    for view in PHOTO_VIEWS:
        if view not in out:
            out[view] = slim(replay(engine, prior, fitted, tool, view))
    path.write_bytes(pickle.dumps(out))
    return (fold, tool), out


def run():
    KEEP.mkdir(parents=True, exist_ok=True)
    picks = {int(k): v for k, v in json.loads((RESULTS / "step-09-final.json").read_text(encoding="utf-8"))["chosen_by_fold"].items()}
    splits, y = train.splits("inner", True), ev.truth()
    with ProcessPoolExecutor(4) as pool:
        wear = dict(pool.map(wear_side, [(s.fold, s.predict, picks[s.fold] == "main + life") for s in splits]))
    scores, seen = {v: {} for v in VIEWS}, {}
    for s in splits:
        k = s.fold, s.predict
        forecasts, share = with_force(s, wear[k], FORCE)
        for view, f in forecasts.items():
            scores[view][k] = ev.tool_scores(f, y[s.predict])
            seen.setdefault(view, []).append(share[view])
    models = {v: ev.equal_tool(d) for v, d in scores.items()}
    nothing = {(s.fold, s.predict): ev.tool_scores(one_tool(s.predict)[1][s.fold]["exposure_only"], y[s.predict]) for s in splits}
    control = ev.equal_tool({(s.fold, s.predict): ev.tool_scores(ev.controls(s)["elapsed"], y[s.predict]) for s in splits})
    return dict(scope="40 inner splits with stored WP09 forecasts", chosen_by_fold=picks, views=models,
                queries_with_force_evidence={v: float(np.mean(x)) for v, x in seen.items()},
                minus_clean={v: {m: ev.paired(models[v], models["clean"], m) for m in ("mae", "log_score")} for v in VIEWS if v != "clean"},
                minus_elapsed={v: ev.paired(models[v], control, "mae") for v in VIEWS},
                exposure_only=ev.equal_tool(nothing), elapsed_life=control, A1rwWF=ev.evaluate(baselines.stored("A1rwWF")))


if __name__ == "__main__":
    r = run()
    (RESULTS / "step-09-outages.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
    for v, m in {**r["views"], "exposure-only": r["exposure_only"], "elapsed life": r["elapsed_life"], "A1rwWF": r["A1rwWF"]}.items():
        d = r["minus_clean"].get(v, {}).get("mae")
        print(f"{v:42s}", {k: round(m[k], 2) for k in ("log_score", "mae", "bias", "near_end_mae", "coverage90", "width") if m.get(k) is not None},
              f"force {r['queries_with_force_evidence'].get(v, 0):.2f}", d and (round(d["mean_s"]), [round(x) for x in d["ci95_s"]]), flush=True)
