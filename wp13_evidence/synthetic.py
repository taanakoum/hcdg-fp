"""SYNTHETIC worlds with a known answer. No number made here says anything about a real machine.

    task       force shows how fast an asset wears, the photo how worn it is, vibration what is wrong: one observation helps some tasks and not others
    redundant  force and photo both show the present wear: either is useful, the second adds little (negative interaction)
    xor        a sign in the vibration and a mark in the photo decide the mechanism together; each alone says nothing (positive interaction)
    null       no recording says anything about any outcome

Every world has a missing first force recording, clauses that repeat recordings, one unusable photo, one late photo and one silent sensor.
"""

import numpy as np

from . import common
from .data import Cohort, Payload, Store, image_quality, signal_quality, text_quality

WORLDS = ("task", "redundant", "xor", "null")
FS, WINDOWS, SAMPLES, SIDE = 500.0, 2, 128, 56
LIMIT = 100.0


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


def cohort(world="task", seed=17, assets=8, passes=10, awkward=True):
    """Assets that wear, become abnormal at a random moment and carry a mechanism. Labels are exact except where a sensor grid makes intervals."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    c, manifests = common.contracts, common.manifests
    records, links, payloads, rows = [], [], {}, {k: [] for k in ("wear", "grade", "status", "onset", "mechanism", "faults", "limit")}
    for i in range(assets):
        name, rng = f"synthetic/W{i + 1}", manifests.stream(seed, world=world, asset=i)
        asset, n = c.Asset("synthetic", name), passes + i % 3
        speed = float(np.exp(0.5 * rng.normal()))
        bits = rng.integers(0, 2, (n, 2))  # drawn anew at every pass, so that the past does not give them away
        a, b = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        end = np.round(np.cumsum(np.where(np.arange(n) % 4 == 3, 60.0, 100.0) + rng.uniform(-5, 5, n)), 3)
        wear = np.round(10 + 0.09 * speed * end + np.cumsum(rng.normal(0, 0.5, n)), 3)
        begin = int(rng.integers(2, n + 3))  # first pass that ends abnormal; beyond the last one: never seen
        told = lambda v, typical: typical if world == "null" else v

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
                              imputed_gap=0.0 if view == "clock" else None, acquired_at=wall, wall_unit=None if wall is None else "s", version="synthetic-b2"),
                c.Release(e, order, tie, f"{name}/{order}", None if wall is None else wall + (120.0 if "photo" in modality else 8.0 if modality == "vibration" else 5.0), "ordinal" if wall is None else "delivery_log")))
            return e

        photos = {}
        for k in range(n):
            start, stop = (end[k - 1] if k else 0.0), end[k]
            clock = add("end", "clock", "clock", k, 2 * k, 0, (start, stop))
            abnormal = k >= begin
            if not (awkward and k in (0, 4)):
                size = 0.6 * speed if world == "task" else 0.02 * wear[k] if world == "redundant" else 0.6
                f = add("force", "force", "raw", k, 2 * k, 1, (start, stop), wave(rng, "synthetic_a", 1.0, told(size, 0.6)))
                t = f"Measured line at 120 Hz {told(size, 0.6):.2f} V."
                e = add("log_force", "text_force", "clause", k, 2 * k, 2, (start, stop), Payload("text", t, *text_quality(t)), (f,))
                links.append(c.Link(e, f, "content"))
                t = f"Pass {k + 1}, cumulative cutting time {stop:.0f} s."
                e = add("log_clock", "text_clock", "clause", k, 2 * k, 2, (start, stop), Payload("text", t, *text_quality(t)), (clock,))
                links += [c.Link(e, clock, "content"), c.Link(e, f, "condition")]
            if not (awkward and i == 1 and k >= n - 2):
                line = dict(task=0.3 + 0.9 * abnormal + 0.5 * a, xor=0.4 + 1.0 * bits[k, 0])
                add("vibration", "vibration", "raw", k, 2 * k, 1, (start, stop), wave(rng, "synthetic_b", 1.0 + 0.6 * (b if world == "task" else 0), line.get(world, 0.6)))
            if k and k - 1 in photos:
                t = f"Band {told(0.35 * wear[k - 1], 14.0):.1f} pixels in the photo."
                e = add("log_photo", "text_photo", "clause", k, 2 * k, 2, (end[k - 1], end[k - 1]), Payload("text", t, *text_quality(t)), (photos[k - 1],))
                links.append(c.Link(e, photos[k - 1], "content"))
            late = 4 if awkward and k == 5 else 0
            # the mark that the photo of pass k shows belongs to the pass after it, so that it is fresh when that one is judged
            mark = bits[min(k + 1, n - 1), 1] if world == "xor" else 0.0
            photos[k] = add("photo", "tool_photo", "raw", k, min(2 * k + 1 + late, 2 * n), 0, (stop, stop), picture(rng, told(0.35 * wear[k], 14.0), mark),
                            quality=c.Quality(not (awkward and k == 7), True))
        ids, out = [f"{name}/P{k + 1}/end" for k in range(n)], c.Outcome
        for k, q in enumerate(ids):
            rows["wear"].append(out(q, asset, "raw_wear", float(wear[k]), "um", at=float(end[k])))
            rows["grade"].append(out(q, asset, "severity", float(np.searchsorted([35.0, 65.0], wear[k], side="right")), None, definition="grade"))
            rows["status"].append(out(q, asset, "event_type", float(k >= begin), None, definition="status"))
            kind = int(bits[k, 0] ^ bits[k, 1]) if world == "xor" else 0 if k < begin else 1 + a
            rows["mechanism"].append(out(q, asset, "event_type", float(kind), None, definition="mechanism"))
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
