"""Forecasts under lost, late and corrupted evidence, on all inner splits (step 9, gate G4).

    .venv/Scripts/python.exe -B -m scripts.run_robustness [separate|copies ...]

separate: the main head alone and with separate fallback heads. copies: with copies of the main head that do without
one photo source, trained with and without the D-036 mix, on the views where the options differ. Every model sees the same views: the random draws depend on
tool and view only. Writes docs/hcdg/results/step-09-robustness-<part>.json.
"""

import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from scripts.run_heads import CHIP_PHOTO, CHIP_WORK, RESULTS
from wp10_hcdg import eval as ev
from wp10_hcdg import train
from wp10_hcdg.adapters import source
from wp10_hcdg.heads import Spec
from wp10_hcdg.lineage import Outage

PARTS = ("separate", "copies")
CORRUPTED = "photos dark and blurred after pass 10"
SINGLE = ("work_photo", "chip_photo")
DIFFERENT = ("clean", "workpiece photo feed lost", "chip photo feed lost", "both photo feeds lost", CORRUPTED)  # D-073
FALLBACKS = [Spec("work numbers", (("work", 0),), 2.0), Spec("chip photo", (CHIP_PHOTO, ("chip", 0)), 2.0),
             Spec("log work", (("log_work", 0),), 2.0), Spec("log chip", (("log_chip", 0),), 2.0)]


STORE = source.ROOT / "data/corrupted"
CORRUPT_FROM = 10  # passes whose data stay clean there


def ids(tool, *modalities):
    """{pass index: event ids} of the given modalities, by the pass they were taken in."""
    at = {e: k for k, e in enumerate(train.pass_ends(tool)[0])}
    out = {}
    for e in train.tool_events(tool)[0]:
        if e["modality"] in modalities:
            out.setdefault(at[e["event_id"].rsplit("/", 1)[0] + "/end"], []).append(e["event_id"])
    return out


def random(tool, view):
    """Random draws that depend on the tool and the view only."""
    return np.random.default_rng(zlib.crc32(f"{tool}/{view}".encode()))


def views(tool):
    """{view: (outage, delays)}."""
    photos = ids(tool, "chip_photo", "work_photo")
    n = len(photos)

    def pick(passes):
        return frozenset(e for k in passes for e in photos[k])

    def some(view, share):
        return pick(np.flatnonzero(random(tool, view).random(n) < share))
    start = int(random(tool, "burst").integers(4, max(5, n - 14)))
    late = {f"late {d}": {e: d for v in photos.values() for e in v} for d in (3, 5)}
    r = random(tool, "late 1-5")
    late["late 1-5, random"] = {e: int(d) for v in photos.values() for d in [r.integers(1, 6)] for e in v}
    return {
        "clean": (Outage(), None),
        "workpiece photo feed lost": (Outage(feeds=frozenset(sum(ids(tool, "work_photo").values(), []))), None),
        "chip photo feed lost": (Outage(feeds=frozenset(sum(ids(tool, "chip_photo").values(), []))), None),
        "both photo feeds lost": (Outage(feeds=pick(photos)), None),
        "both never recorded": (Outage(recordings=pick(photos)), None),
        **{f"{int(100 * s)}% of passes never recorded": (Outage(recordings=some(f"random {s}", s)), None)
           for s in (0.3, 0.5, 0.7)},
        "10 passes in a row never recorded": (Outage(recordings=pick(range(start, min(n, start + 10)))), None),
        "nothing recorded after pass 10": (Outage(recordings=pick(range(10, n))), None),
        **{k: (Outage(), v) for k, v in late.items()}, CORRUPTED: (Outage(), None)}


def chosen():
    """{fold: (spec, clock)} from the step 7 selection."""
    from scripts.run_heads import SHORTLIST
    picks = json.loads((RESULTS / "step-07-shortlist.json").read_text(encoding="utf-8"))["chosen_by_fold"]
    specs = {s.name: s for s in SHORTLIST}
    return {int(f): (specs[v.rsplit(", c=", 1)[0]], float(v.rsplit("=", 1)[1])) for f, v in picks.items()}


def copies(spec, mix):
    """The main head and what stands in for it when a photo source is lost; with mix, all trained on the D-036 mix."""
    label = " (mix)" if mix else ""
    return [replace(spec, name=spec.name + label, dropout=mix)] + [
        replace(spec, name=f"{spec.name} without {m}{label}", masked=(m,), dropout=mix) for m in SINGLE]


def fallbacks(spec):
    """The main head and its stand-ins as chosen in D-075."""
    return copies(spec, False) + FALLBACKS[2:]


def one_tool(job):
    tool, part = job
    truth, pick, engines, out = ev.truth()[tool], chosen(), {}, []
    for s in train.splits("inner"):
        if s.predict != tool:
            continue
        spec, c = pick[s.fold]
        process, prior = train.fit_process(s.fit, c, "all passes")
        engine = engines.setdefault(process, train.Forecaster(process))
        out.append(("exposure-only", "clean", s.fold, ev.tool_scores(engine(prior, tool), truth), 0))
        if part == "separate":
            models = {"core": [spec], "core + fallbacks": [spec, *FALLBACKS]}
        else:
            models = {"core": [spec], "core + copies": copies(spec, False) + FALLBACKS[2:],
                      "core + copies, mix": copies(spec, True) + FALLBACKS[2:], "core + fallbacks": [spec, *FALLBACKS]}
        for view, (outage, delay) in views(tool).items():
            if part == "copies" and view not in DIFFERENT:
                continue
            for name, specs in models.items():
                fitted = [train.fit_head(f, s.fit) for f in specs]
                run = train.Online(engine, prior, fitted, tool, outage, delay, STORE if view == CORRUPTED else None, guard=False)
                score = ev.tool_scores(run.run(), truth)
                out.append((name, view, s.fold, score, len(run.trace[len(truth) - 1].factors) / len(truth)))
    return tool, out


def run(part):
    tools = sorted({s.predict for s in train.splits("inner")})
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(one_tool, [(t, part) for t in tools]))
    scores, used = {}, {}
    for tool, rows in done:
        for name, view, fold, score, share in rows:
            scores.setdefault((name, view), {})[fold, tool] = score
            used.setdefault((name, view), []).append(share)
    summary = {k: ev.equal_tool(v) for k, v in scores.items()}
    return {name: {view: dict(v, evidence_per_query=float(np.mean(used[n, view])))
                   for (n, view), v in summary.items() if n == name} for name in dict.fromkeys(n for n, _ in summary)}


if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        r = run(part)
        (RESULTS / f"step-09-robustness-{part}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8",
                                                                 newline="\n")
        for name, view, v in [(n, w, v) for n, block in r.items() for w, v in block.items()]:
            print(f"{name:18s} {view:38s}", {k: round(v[k], 3) for k in (
                "log_score", "mae", "bias", "coverage90", "width", "interval_score", "evidence_per_query")}, flush=True)
