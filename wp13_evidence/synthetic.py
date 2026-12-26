"""SYNTHETIC worlds with a known answer. No number made here says anything about a real machine.

    task       force shows heavy passes, the photo shows the wear so far, vibration what is wrong in this pass: one observation helps some tasks and not others
    redundant  force and photo both show the wear before the pass: either is useful, the second adds nothing (negative interaction)
    xor        a sign in the vibration and a mark in the photo decide the mechanism together; each alone says nothing (positive interaction)
    null       no recording says anything about any outcome

Every pass adds wear by chance, partly seen in the force and partly not, and the mechanism is drawn anew at every pass. So the history never gives away what a
fresh recording says, and `truth` states what each source is worth to a reader who knows the rules of the world. Every world has a missing first force
recording, clauses that repeat recordings, one unusable photo, one late photo and one silent sensor; every third asset has none of these troubles.
"""

import numpy as np

from . import common
from .data import Cohort, Payload, Store, image_quality, signal_quality, text_quality

WORLDS = ("task", "redundant", "xor", "null")
FS, WINDOWS, SAMPLES, SIDE = 500.0, 2, 128, 56
LIMIT = 100.0
START, STEP, SCALE, HAZARD = 10.0, 14.0, 0.25, 0.2  # first wear, size of one addition (um), pixels per um, chance per pass that the trouble begins (from the third pass on)


def modalities():
    m = common.replay.Modality
    return common.replay.Registry("synthetic", (
        m("clock", "clock", "clock", "cutting_s", use=False), m("force", "raw", "signal", "synthetic"), m("vibration", "raw", "signal", "synthetic"),
        m("tool_photo", "raw", "image", "image", "after_pass"), m("text_force", "clause", "clause", "text"), m("text_photo", "clause", "clause", "text"),
        m("text_clock", "clause", "clause", "text", use=False, refuse="states_the_clock")), absent=("sound", "current", "chip_photo", "work_photo"))


def wave(rng, channel, slow, fast):
    """Two lines at 40 and 120 Hz with the given sizes in noise."""
    t = np.arange(SAMPLES) / FS
    x = np.stack([slow * np.sin(2 * np.pi * 40 * t + rng.uniform(0, 6.3)) + fast * np.sin(2 * np.pi * 120 * t + rng.uniform(0, 6.3)) + rng.normal(0, 0.1, SAMPLES)
                  for _ in range(WINDOWS)])[:, None].astype(np.float32)
    return Payload("signal", x, *signal_quality(x), FS, np.arange(WINDOWS, dtype=np.float32), (channel,), np.ones(1, bool))


def picture(rng, band, mark):
    """A bright band of `band` pixels from the top; `mark` lightens the lower left corner."""
    x = rng.normal(60, 6, (3, SIDE, SIDE))
    x += 120 * np.clip(band - np.arange(SIDE), 0, 1)[None, :, None]
    x[:, SIDE // 2:, :SIDE // 2] += 70 * mark
    x = np.clip(np.round(x), 0, 255).astype(np.uint8)
    return Payload("image", x, *image_quality(x.mean(0)), valid=np.ones((SIDE // 14, SIDE // 14), bool))


def course(world, seed, number, passes):
    """What really happens to one asset, pass by pass. Sensors, labels and `truth` all follow from this."""
    rng, n = common.manifests.stream(seed, world=world, asset=number, what="course"), passes + number % 3
    heavy, chipped = rng.integers(0, 2, n), rng.integers(0, 2, n)  # both add wear; in the world `task` the force shows the first
    end = np.round(np.cumsum(np.where(np.arange(n) % 4 == 3, 60.0, 100.0) + rng.uniform(-5, 5, n)), 3)
    a, b = int(rng.integers(0, 2)), int(rng.integers(0, 2))
    begin = 1 + int(rng.geometric(HAZARD))  # first pass that ends abnormal, never one of the first two; beyond the last one: never seen
    bits = rng.integers(0, 2, (n, 2))
    kind = bits[:, 0] ^ bits[:, 1] if world == "xor" else np.where(np.arange(n) < begin, 0, 1 + bits[:, 0])
    return dict(n=n, heavy=heavy, wear=START + STEP * np.cumsum(heavy + chipped), end=end, a=a, b=b, begin=begin, bits=bits, kind=kind)


def cohort(world="task", seed=17, assets=8, passes=10, awkward=True):
    """Assets that wear, become abnormal at a random moment and change their mechanism. Labels are exact except where a sensor grid makes intervals."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    c, manifests = common.contracts, common.manifests
    records, links, payloads, rows = [], [], {}, {k: [] for k in ("wear", "grade", "status", "onset", "mechanism", "faults", "limit")}
    for i in range(assets):
        name, rng = f"synthetic/W{i + 1}", manifests.stream(seed, world=world, asset=i, what="sensors")
        asset, own = c.Asset("synthetic", name), course(world, seed, i, passes)
        n, wear, end, bits, a, b, begin = (own[k] for k in ("n", "wear", "end", "bits", "a", "b", "begin"))
        told = lambda v, typical: typical if world == "null" else v
        odd = awkward and i % 3 < 2  # every third asset is one on which evidence only accumulates

        def add(event, modality, view, k, order, tie, origin, payload=None, roots=None, quality=None):
            e = f"{name}/P{k + 1}/{event}"
            if payload is not None:
                payloads[e] = payload
            digest = None if payload is None else c.digest(payload.values) if isinstance(payload.values, str) else c.array_digest(payload.values)
            # passes start 900 s apart on the wall; photos take two minutes to arrive, vibration eight seconds, the rest five
            wall = None if view != "raw" else 900.0 * k + origin[1]
            records.append(c.Record(
                c.Acquisition(e, asset, modality, view, c.Interval(*map(float, origin)), f"P{k + 1}", (f"P{k + 1}",), roots or (e,), payload_digest=digest,
                              payload_unit=None if view == "clock" else "synthetic", quality=quality or c.Quality(True, True), clock_quality="recorded" if view == "clock" else None,
                              imputed_gap=0.0 if view == "clock" else None, acquired_at=wall, wall_unit=None if wall is None else "s", version="synthetic-b3"),
                c.Release(e, order, tie, f"{name}/{order}", None if wall is None else wall + (120.0 if "photo" in modality else 8.0 if modality == "vibration" else 5.0), "ordinal" if wall is None else "delivery_log")))
            return e

        photos = {}
        for k in range(n):
            start, stop = (end[k - 1] if k else 0.0), end[k]
            clock = add("end", "clock", "clock", k, 2 * k, 0, (start, stop))
            if not (odd and k in (0, 4)):
                size = 0.3 + own["heavy"][k] if world == "task" else 0.2 + 0.012 * (wear[k - 1] if k else START) if world == "redundant" else 0.6
                f = add("force", "force", "raw", k, 2 * k, 1, (start, stop), wave(rng, "synthetic_a", 1.0 + 0.6 * a * (world == "task"), size))
                t = f"Measured line at 120 Hz {size:.2f} V."
                e = add("log_force", "text_force", "clause", k, 2 * k, 2, (start, stop), Payload("text", t, *text_quality(t)), (f,))
                links.append(c.Link(e, f, "content"))
                t = f"Pass {k + 1}, cumulative cutting time {stop:.0f} s."
                e = add("log_clock", "text_clock", "clause", k, 2 * k, 2, (start, stop), Payload("text", t, *text_quality(t)), (clock,))
                links += [c.Link(e, clock, "content"), c.Link(e, f, "condition")]
            if not (awkward and i == 1 and k >= n - 2):
                line = dict(task=0.3 + 0.6 * own["kind"][k], xor=0.4 + 1.0 * bits[k, 0])
                add("vibration", "vibration", "raw", k, 2 * k, 1, (start, stop), wave(rng, "synthetic_b", 1.0 + 0.6 * b * (world == "task"), line.get(world, 0.6)))
            if k and k - 1 in photos:
                t = f"Band {told(SCALE * wear[k - 1], 14.0):.1f} pixels in the photo."
                e = add("log_photo", "text_photo", "clause", k, 2 * k, 2, (end[k - 1], end[k - 1]), Payload("text", t, *text_quality(t)), (photos[k - 1],))
                links.append(c.Link(e, photos[k - 1], "content"))
            late = 4 if odd and k == 5 else 0
            # the mark that the photo of pass k shows belongs to the pass after it, so that it is fresh when that one is judged
            mark = bits[min(k + 1, n - 1), 1] if world == "xor" else 0.0
            photos[k] = add("photo", "tool_photo", "raw", k, min(2 * k + 1 + late, 2 * n), 0, (stop, stop), picture(rng, told(SCALE * wear[k], 14.0), mark),
                            quality=c.Quality(not (odd and k == 7), True))
        ids, out = [f"{name}/P{k + 1}/end" for k in range(n)], c.Outcome
        for k, q in enumerate(ids):
            rows["wear"].append(out(q, asset, "raw_wear", float(wear[k]), "um", at=float(end[k])))
            rows["grade"].append(out(q, asset, "severity", float(np.searchsorted([35.0, 65.0], wear[k], side="right")), None, definition="grade"))
            rows["status"].append(out(q, asset, "event_type", float(k >= begin), None, definition="status"))
            rows["mechanism"].append(out(q, asset, "event_type", float(own["kind"][k]), None, definition="mechanism"))
            rows["faults"].append(out(q, asset, "event_type", float(a + 2 * b), None, definition="faults"))
            if k < begin:  # event-free so far; onset lies between two looks
                if begin < n:
                    rows["onset"].append(out(q, asset, "independent_onset", None, "cutting_s", float(end[begin - 1] - end[k]), float(end[begin] - end[k]), "interval", "onset"))
                elif k < n - 1:
                    rows["onset"].append(out(q, asset, "independent_onset", None, "cutting_s", float(end[-1] - end[k]), None, "right_censored", "onset"))
        from .data import crossing
        rows["limit"] += crossing(asset, ids, [float(v) for v in end], [float(v) for v in wear], LIMIT, "limit")
    where = {("raw_wear", ""): "wear", ("severity", "grade"): "grade", ("event_type", "status"): "status", ("independent_onset", "onset"): "onset",
             ("event_type", "mechanism"): "mechanism", ("event_type", "faults"): "faults", ("latent_crossing", "limit"): "limit"}

    def load(kind, definition):
        common.labels.refuse_during_inference(f"label {kind}")
        return tuple(rows[where[kind, definition]])
    names = sorted({r.acquisition.asset for r in records}, key=lambda v: v.key)
    context = {v: dict(cutting_speed=100.0 + 10 * (j % 2)) for j, v in enumerate(names)}
    return Cohort("synthetic", tuple(records), tuple(links), modalities(), Store(payloads), load, context, {v: f"rig{j % 2}" for j, v in enumerate(names)})


def reader(world, seed, passes, cohort, asset, view):
    """Forecasts of somebody who knows the rules of the world, for the eight views of one `views.Reveal`: [{wear: (mean, variance), damage: chances}], None where
    a view cannot occur. It reads what the visible recordings show and nothing else."""
    from . import views
    number, last = int(asset.name.rsplit("W", 1)[1]) - 1, view.sight.number
    own = course(world, seed, number, passes)
    usable = {r.event_id for r in cohort.records if r.acquisition.quality.usable}
    laws = []
    for s in range(views.MASKS):
        if not view.valid(s):
            laws.append(None)
            continue
        told = {root for e in (*(e.event_id for e in view.common), *view.members[s]) for root in _roots(view, e) if root in usable}
        seen = {m: {int(e.split("/")[2][1:]) - 1 for e in told if e.endswith("/" + m)} for m in ("force", "vibration", "photo")}
        laws.append(dict(wear=_wear(world, own, seen, last), damage=_mechanism(world, own, seen, last)))
    return laws


def truth(world, seed, passes, cohort, asset, view):
    """What `reader` expects from each source: {task: (gain [12] in nats, uncertainty of the full view in nats)}.

    The gain of an edge is the divergence of the forecast after it from the one before it. That is its expected gain, because the reader is right about the
    mean and the variance of the wear and about the chances of the mechanisms. NaN where an edge changes nothing.
    """
    from . import views
    laws, out = reader(world, seed, passes, cohort, asset, view), {}
    for task, gain, spread in (("wear", _normal_gain, lambda v: 0.5 * np.log(2 * np.pi * np.e * v[1])), ("damage", _class_gain, lambda p: -sum(x * np.log(x) for x in p if x > 0))):
        out[f"{task}.synthetic"] = (np.array([gain(laws[b][task], laws[a][task]) if view.edge((m, b, a)) else np.nan for m, b, a in views.EDGES]),
                                    float(spread(next(v for v in reversed(laws) if v)[task])))
    return out


def known(world, seed, passes, cohort, assets):
    """{task: {query ID: (gain [12], uncertainty)}} of `truth` for every query of some assets"""
    from . import history, views
    out = {}
    for a in assets:
        t = history.Timeline(cohort, a)
        for n, q in enumerate(t.queries):
            for task, v in truth(world, seed, passes, cohort, a, views.reveal(t, n)).items():
                out.setdefault(task, {})[q.query_id] = v
    return out


def _roots(view, event):
    return next(e.roots for e in view.sight.events if e.event_id == event)


def _wear(world, own, seen, last):
    """Mean and variance of the wear after pass `last`. Every addition nobody saw is a fair coin worth STEP."""
    known = {-1: START} if world == "null" else {-1: START, **{j: own["wear"][j] for j in seen["photo"]}}
    if world == "redundant":
        known |= {i - 1: own["wear"][i - 1] for i in seen["force"] if i}
    j = max(known)
    mean, variance = known[j], 0.0
    for i in range(j + 1, last + 1):
        told = world == "task" and i in seen["force"]
        mean += STEP * (0.5 + (own["heavy"][i] if told else 0.5))
        variance += STEP ** 2 * (0.25 if told else 0.5)
    return mean, variance


def _mechanism(world, own, seen, last):
    if world == "xor":
        sure = last in seen["vibration"] and last - 1 in seen["photo"]
        return tuple(np.eye(3)[own["kind"][last]]) if sure else (0.5, 0.5, 0.0)
    looks = seen["vibration"] if world == "task" else ()
    if last in looks:
        return tuple(np.eye(3)[own["kind"][last]])
    begun = any(own["kind"][i] for i in looks)
    quiet = max([1, *looks])  # the first two passes are always normal
    p = 1.0 if begun else 1 - (1 - HAZARD) ** max(last - quiet, 0)
    return 1 - p, p / 2, p / 2


def _normal_gain(before, after):
    return 0.5 * (np.log(before[1] / after[1]) + (after[1] + (after[0] - before[0]) ** 2) / before[1] - 1)


def _class_gain(before, after):
    return sum(q * np.log(q / p) for p, q in zip(before, after) if q > 0)
