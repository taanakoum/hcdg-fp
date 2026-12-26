"""SYNTHETIC tools with known truth, for tests only. No number made here is evidence about a real tool.

    null       the history says nothing about progression beyond the present wear: every tool wears at the same expected speed
    positive   tools wear at different speeds and the force signal shows the speed

Every cohort contains the awkward cases: a missing first force recording, a force recording shared by two passes, an inspection that
arrives late, a clause that repeats a photo, a clause that states the clock, an unusable photo, a copied clock and a replaced photo.
"""

from dataclasses import dataclass

import numpy as np

from .contracts import Acquisition, Asset, Interval, Link, Outcome, Quality, Record, Release, array_digest, digest
from .manifests import stream
from .replay import Modality, Registry

DATASET = "synthetic"
FS = 500.0  # Hz of the toy force signal
LIMIT = 110.0
REGISTRY = Registry(DATASET, (
    Modality("clock", "clock", "clock", "cutting_s", use=False),
    Modality("force", "raw", "signal", f"N at {FS:g} Hz"),
    Modality("tool_photo", "raw", "image", "image", "after_pass"),
    Modality("text_force", "clause", "clause", "text"),
    Modality("text_photo", "clause", "clause", "text"),
    Modality("text_clock", "clause", "clause", "text", use=False, refuse="states_the_clock")), absent=("vibration",))


@dataclass(frozen=True, eq=False)
class Cohort:
    effect: str
    records: tuple
    links: tuple
    payloads: dict  # event ID -> signal [3, sample], image [row, column, 3] or text
    outcomes: dict  # (kind, definition) -> tuple of Outcome
    truth: dict  # tool -> dict(rate, wear at every pass end); for tests only

    @property
    def assets(self):
        return tuple(sorted({r.acquisition.asset for r in self.records}, key=lambda a: a.key))

    def load(self, kind, definition):
        return self.outcomes.get((kind, definition), ())

    @property
    def digest(self):
        """Payloads are rounded when they are made and enter through the digests in the records; labels are rounded here."""
        return digest(dict(records=self.records, links=self.links,
                           outcomes=[[*k, [[o.query_id, o.status, *(None if x is None else round(x, 6) for x in (o.value, o.lower, o.upper, o.at))] for o in v]]
                                     for k, v in sorted(self.outcomes.items())]))


def force_signal(rng, wear, rate, samples=512):
    """Three axes whose level grows with wear and whose 60 Hz share grows with the speed of wear."""
    t = np.arange(samples) / FS
    out = []
    for gain in (1.0, 0.7, 0.4):
        slow, fast = np.sin(2 * np.pi * 20 * t + rng.uniform(0, 6)), np.sin(2 * np.pi * 60 * t + rng.uniform(0, 6))
        out.append(gain * ((5 + 0.05 * wear) * slow + 0.12 * rate * fast) + rng.normal(0, 0.3, samples))
    return np.round(np.array(out), 6)


def photo(rng, wear, size=56):
    """Dark tool with a bright band whose height is the wear: 0.25 pixels per um."""
    x = rng.normal(0.25, 0.02, (size, size, 3))
    h = 0.25 * wear
    rows = np.clip(h - np.arange(size), 0, 1)
    x += 0.5 * rows[:, None, None]
    return np.round(np.clip(x, 0, 1), 6)


def cohort(effect="positive", seed=17, tools=6, passes=14, noise=2.0):
    """Tools whose wear follows a Gamma process in cutting time (c = 1, dispersion 0.1)."""
    if effect not in ("null", "positive"):
        raise ValueError(f"unknown effect {effect!r}")
    records, links, payloads, wear_rows, rul, changes, truth = [], [], {}, [], [], {h: [] for h in (200, 400, 800)}, {}
    kappa = 0.1
    for i in range(tools):
        name, rng = f"{DATASET}/S{i + 1}", stream(seed, effect=effect, tool=i)
        asset, spread = Asset(DATASET, name), rng.normal()
        rate = 75.0 * np.exp(0.4 * spread if effect == "positive" else 0.0)  # um per 1,000 s
        n = passes + i % 3
        duration = np.where(np.arange(n) % 5 == 3, 60.0, 100.0) + np.round(rng.uniform(-5, 5, n), 3)
        end = np.round(np.cumsum(duration), 3)
        wear = 15 + np.cumsum(rng.gamma(duration / 1000 / kappa, kappa * rate))
        grade = np.round(wear + rng.normal(0, noise, n), 2)
        truth[name] = dict(rate=float(rate), wear=wear.tolist(), exposure=end.tolist())

        def add(event, modality, view, k, order, tie, origin, payload=None, roots=None, covered=None, quality=Quality(True, True), **more):
            e = f"{name}/{event}"
            if payload is not None:
                payloads[e] = payload
            d = None if payload is None else digest(payload) if isinstance(payload, str) else array_digest(payload)
            records.append(Record(
                Acquisition(e, asset, modality, view, Interval(*map(float, origin)), f"P{k + 1}", covered or (f"P{k + 1}",), roots or (e,), block=f"B{k % 4 + 1}",
                            payload_digest=d, payload_unit=REGISTRY.get(modality).unit if view != "clock" else None, quality=quality, version="synthetic-1", **more),
                Release(e, order, tie, f"{name}/{order}")))
            return e

        photos = {}
        for k in range(n):
            start, stop = (end[k - 1] if k else 0.0), end[k]
            now = 2 * k
            clock = add(f"P{k + 1}/end", "clock", "clock", k, now, 0, (start, stop), clock_quality="copied" if k == 0 else "recorded", imputed_gap=0.0)
            shared = k == 3  # one recording covers passes 3 and 4 and arrives with the later one
            if k not in (0, 2):
                force = add(f"P{k + 1}/force", "force", "raw", k, now, 1, (end[1] if shared else start, stop), force_signal(rng, wear[k], rate),
                            covered=("P3", "P4") if shared else None)
                c = add(f"P{k + 1}/log_force", "text_force", "clause", k, now, 2, (end[1] if shared else start, stop),
                        f"Measured force level {5 + 0.05 * wear[k]:.1f}.", roots=(force,), covered=("P3", "P4") if shared else None)
                links.append(Link(c, force, "content"))
                c = add(f"P{k + 1}/log_clock", "text_clock", "clause", k, now, 2, (start, stop), f"Pass {k + 1}, cumulative cutting time {stop:.0f} s.", roots=(clock,))
                links += [Link(c, clock, "content"), Link(c, force, "condition")]
                if k - 1 in photos:
                    c = add(f"P{k + 1}/log_photo", "text_photo", "clause", k, now, 2, (end[k - 1], end[k - 1]), f"Band height {0.25 * wear[k - 1]:.1f} pixels in the previous photo.",
                            roots=(photos[k - 1],), covered=(f"P{k}",))
                    links += [Link(c, photos[k - 1], "content"), Link(c, photos[0], "reference"), Link(c, force, "condition")]
            late = 4 if k == 5 else 0  # this inspection arrives two passes later than the others
            photos[k] = add(f"P{k + 1}/photo", "tool_photo", "raw", k, min(now + 1 + late, 2 * n), 0, (stop, stop), photo(rng, wear[k]),
                            quality=Quality(k != 7, True, blur=0.9 if k == 7 else 0.1))
            if k == 6:
                add(f"P{k + 1}/photo-2", "tool_photo", "raw", k, now + 5, 1, (stop, stop), photo(rng, wear[k]), supersedes=photos[k])
        q = [f"{name}/P{k + 1}/end" for k in range(n)]
        wear_rows += [Outcome(q[k], asset, "raw_wear", float(grade[k]), "um", at=float(end[k])) for k in range(n)]
        for h, rows in changes.items():
            tolerance = min(0.2 * h, 75.0)
            for k in range(n):
                j = [m for m in range(k + 1, n) if abs(end[m] - end[k] - h) <= tolerance]
                if j:
                    m = min(j, key=lambda m: (abs(end[m] - end[k] - h), m))
                    rows.append(Outcome(q[k], asset, "wear_change", float(round(grade[m] - grade[k], 2)), "um", definition=f"{h}s", at=float(end[m])))
        hit = np.flatnonzero(wear >= LIMIT)
        for k in range(n):
            if len(hit) and hit[0] > k:
                rul.append(Outcome(q[k], asset, "latent_crossing", None, "cutting_s", float(end[hit[0] - 1] - end[k]), float(end[hit[0]] - end[k]), "interval", "limit-110"))
            elif not len(hit) and k < n - 1:
                rul.append(Outcome(q[k], asset, "latent_crossing", None, "cutting_s", float(end[-1] - end[k]), None, "right_censored", "limit-110"))
    outcomes = {("raw_wear", ""): tuple(wear_rows), ("latent_crossing", "limit-110"): tuple(rul)}
    outcomes |= {("wear_change", f"{h}s"): tuple(v) for h, v in changes.items()}
    return Cohort(effect, tuple(records), tuple(links), payloads, outcomes, truth)
