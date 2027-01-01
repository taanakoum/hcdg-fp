"""Cohorts: event records, payloads, settings and scoped labels of every data set, in one form.

Raw industrial files are only read. `prepare` turns every recording into one payload in the state folder: signals as 16 windows of 512 samples
at their native rate, photos as letterboxed 224 x 224 pixels, clauses as text. No label is read there. A payload never holds a label or an ID.
"""

import csv
import io
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from . import common, registry

WINDOWS, SAMPLES, PIXELS, PATCH = 16, 512, 224, 14
QUALITY = ("valid_share", "clipped_share", "signal_to_noise", "blur", "saturated_share", "parsed_share", "calibrated", "acquisition")
EXTRACTED = Path(os.environ.get("P14_EXTRACTED", "D:/Project14/data/extracted"))
WINDOWED = Path(os.environ.get("P14_WINDOWS", "D:/Project14/data/interim/windows"))
FRAMES = Path(os.environ.get("P14_COMMON_CACHE", "D:/Project14/hcdg-fp/data/common"))


@dataclass(frozen=True, eq=False)
class Payload:
    """What one recording gives to the encoders."""
    kind: str
    values: object  # signal [16, C, 512] in recorded units; image uint8 [3, 224, 224]; text str
    quality: np.ndarray = field(default_factory=lambda: np.zeros(8, np.float32))
    known: np.ndarray = field(default_factory=lambda: np.zeros(8, bool))
    rate: float | None = None  # Hz
    starts: np.ndarray | None = None  # second of every window within the recording
    channels: tuple = ()  # names in registry.CHANNELS
    valid: np.ndarray | None = None  # signal [C] usable channels; image [16, 16] patches that show the photo
    measured: dict = field(default_factory=dict)  # registry.CONTEXT field -> value read from this recording alone


class Store:
    """Payloads by event ID. Forecasts read them only through a visible prefix."""

    def __init__(self, payloads):
        self._p = payloads

    def __getitem__(self, event_id):
        return self._p[event_id]

    def __contains__(self, event_id):
        return event_id in self._p

    def with_changes(self, changes):
        """A store in which some payloads were replaced; the original is untouched."""
        return Store({**self._p, **changes}) if isinstance(getattr(self, "_p", None), dict) else _Changed(self, changes)  # prepared files are not held in memory


class _Changed(Store):
    def __init__(self, base, changes):
        self.base, self.changes = base, dict(changes)

    def __getitem__(self, e):
        return self.changes[e] if e in self.changes else self.base[e]

    def __contains__(self, e):
        return e in self.changes or e in self.base


@dataclass(frozen=True, eq=False)
class Cohort:
    dataset: str
    records: tuple
    links: tuple
    registry: object  # the foundation's modality registry
    payloads: object
    load: object  # (kind, definition) -> Outcomes; reached only through LabelRegistry or OutcomeStore
    context: dict  # asset -> {registry.CONTEXT field: number}
    device: dict = field(default_factory=dict)  # asset -> camera, machine or rig, for held-device splits; never an input
    replay_seed: int | None = None  # seed of the numbered replays where several fits have to see the same ones (teachers shared by all students); None: that of the fit

    @cached_property
    def by_asset(self):
        out = defaultdict(list)
        for r in self.records:
            out[r.acquisition.asset].append(r)
        return dict(out)

    @cached_property
    def links_of(self):
        owner = {r.event_id: r.acquisition.asset for r in self.records}
        out = defaultdict(list)
        for k in self.links:
            out[owner[k.child]].append(k)
        return dict(out)

    @cached_property
    def assets(self):
        return tuple(sorted(self.by_asset, key=lambda a: (len(a.key), a.key)))

    @property
    def tasks(self):
        return registry.tasks_of(self.dataset)

    @property
    def sources(self):
        return registry.SOURCES[self.dataset]

    def labels(self):
        return common.labels.LabelRegistry(self.load)

    def outcomes(self, allowed):
        return common.labels.OutcomeStore(self.load, allowed)


def modality(record):
    """Name in registry.MODALITIES. All clauses are one kind of input; their numbers and wording say what they are about."""
    m = record.acquisition.modality
    return "text" if record.acquisition.view == "clause" else m


# quality from the payload itself

def signal_quality(x, usable=None):
    """x [window, channel, sample] in recorded units; usable [channel]. A channel without a sensor lowers the first number and enters no other."""
    q, k = np.zeros(8, np.float32), np.zeros(8, bool)
    q[0], k[0] = np.isfinite(x).mean() if usable is None else np.mean(usable), True
    x = x if usable is None else x[:, np.asarray(usable, bool)]
    if not x.shape[1]:
        return q, k
    flat = np.moveaxis(x, 1, 0).reshape(x.shape[1], -1)
    ends = [np.mean((c == c.min()) | (c == c.max())) if np.ptp(c) > 0 else 1.0 for c in np.nan_to_num(flat)]
    q[1], k[1] = max(ends), True
    spectrum = np.abs(np.fft.rfft(np.nan_to_num(x) * np.hanning(x.shape[2]), axis=2)) ** 2
    level = spectrum[:, :, 1:].mean(axis=(0, 1))
    q[2], k[2] = np.log10(level.max() / max(np.median(level), 1e-20) + 1e-12), bool(level.max() > 0)  # strongest line over the median line
    return q, k


def image_quality(gray):
    """gray [height, width] in 0..255 at camera resolution (at most 1,000 pixels wide)"""
    q, k = np.zeros(8, np.float32), np.zeros(8, bool)
    q[0], k[0] = 1.0, True
    g = gray.astype(np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    q[3], k[3] = -np.log10(lap.var() + 1e-3), True  # larger is blurrier
    q[4], k[4] = np.mean((g <= 1) | (g >= 254)), True
    return q, k


def letterbox(im, side=PIXELS):
    """Photo scaled to fit a square, and which 14-pixel patches show it."""
    from PIL import Image
    s = side / max(im.size)
    w, h = max(1, round(im.width * s)), max(1, round(im.height * s))
    left, top = (side - w) // 2, (side - h) // 2
    out = Image.new("RGB", (side, side))
    out.paste(im.convert("RGB").resize((w, h), Image.Resampling.BICUBIC), (left, top))
    rows = np.arange(side // PATCH) * PATCH
    inside = lambda start, size: (rows + PATCH > start) & (rows < start + size)
    return np.asarray(out, np.uint8).transpose(2, 0, 1), np.outer(inside(top, h), inside(left, w))


def photo_payload(im):
    pixels, valid = letterbox(im)
    gray = im.convert("L")
    if gray.width > 1000:
        gray = gray.reduce(int(np.ceil(gray.width / 1000)))
    return pixels, valid, *image_quality(np.asarray(gray))


# prepared payloads on disk

class Prepared(Store):
    """Memory-mapped payloads written by `prepare`. A recording is opened once and nobody can change it, so all batches of all fits that share this process's memory use the same one."""

    def __init__(self, folder, measured=True):
        """measured: False hides the conditions that were read from the recordings (ablation)"""
        self.folder, self.measured = Path(folder), measured
        head = json.loads((self.folder / "items.json").read_text(encoding="utf-8"))
        self.rows, self.about = head["items"], head["about"]
        self._maps, self._made = {}, {}

    def _map(self, name):
        if name not in self._maps:
            self._maps[name] = np.load(self.folder / f"{name}.npy", mmap_mode="r")
        return self._maps[name]

    def __contains__(self, e):
        return e in self.rows

    def __getitem__(self, e):
        if e not in self._made:
            p = self._made[e] = self._read(e)
            for x in (p.values, p.quality, p.known, p.starts, p.valid):
                if isinstance(x, np.ndarray):
                    x.flags.writeable = False
            p.__dict__["fixed"] = {}  # room for its fingerprint; a changed copy of a payload does not inherit it
        return self._made[e]

    def _read(self, e):
        r = self.rows[e]
        q, k = np.array(r["quality"], np.float32), np.array(r["known"], bool)
        if r["kind"] == "text":
            return Payload("text", r["text"], q, k)
        x = np.asarray(self._map(r["file"])[r["row"]])
        if r["kind"] == "image":  # stays on the disk until somebody looks at the pixels
            return Payload("image", x, q, k, valid=np.array(r["valid"], bool))
        x, ok = np.array(x)[:, r["columns"]], np.array(r["valid"], bool)
        if not ok.all():  # what stands in an unusable channel (up to 1e34 in NASA) reaches no network and no quality number
            x[:, ~ok] = 0
            q, k = signal_quality(x, ok)
        return Payload("signal", x, q, k, r["rate"], np.array(r["starts"], np.float32), tuple(r["channels"]), ok,
                       r.get("measured", {}) if self.measured else {})


def _write(folder, arrays, items, about):
    folder = Path(folder)
    if (folder / "items.json").exists():
        raise PermissionError(f"{folder} is prepared already")
    folder.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        if v is not None:
            np.save(folder / f"{k}.npy", v)
    digests = {f"{k}.npy": common.manifests.file_digest(folder / f"{k}.npy") for k in arrays}
    common.write(folder / "items.json", json.dumps(dict(about=dict(about, files=digests), items=items), allow_nan=False))


def _numbers(x):
    return [float(v) for v in np.nan_to_num(x)]


def _row(kind, q, k, **more):
    return dict(kind=kind, quality=_numbers(q), known=[bool(v) for v in k], **more)


def _photos(folder, name, jobs):
    """jobs: [(event ID, function that opens the photo)] -> rows; pixels go to a memory map"""
    out = np.lib.format.open_memmap(Path(folder) / f"{name}.npy", "w+", np.uint8, (len(jobs), 3, PIXELS, PIXELS))
    rows = {}
    for i, (e, read) in enumerate(jobs):
        out[i], valid, q, k = photo_payload(read())
        rows[e] = _row("image", q, k, file=name, row=i, valid=valid.tolist())
        if i % 200 == 0:
            print(f"{name}: {i} of {len(jobs)} photos", flush=True)
    out.flush()
    return rows


def measure(x, fs, correction=1.0):
    """Conditions of one recorded cut [channel, sample]: its length, and the spindle speed where the lines are clear enough.

    On MATWI, whose speeds are published, a contrast of 1.5 decades and agreement of 60% of the segments separate right from wrong estimates.
    """
    from . import conditions
    out = dict(stroke_seconds=float(x.shape[1] / fs))
    try:
        r = conditions.rotation(x, fs)
    except ValueError:
        return out
    if r.contrast >= 1.5 and r.share >= 0.6:
        out["rotation"] = r.hertz * 60 * correction
    return out


def _clip_starts(seconds):
    return np.linspace(0, max(seconds - SAMPLES / 1000, 0), WINDOWS)


def prepare_nonastreda(folder):
    """Force: step 13's windows at 1 kHz below 400 Hz, already made from the registered recordings. Photos: digest checked at the read."""
    from PIL import Image
    records, _ = common.adapters.nonastreda()
    Path(folder).mkdir(parents=True, exist_ok=True)
    raw = common.adapters.NonastredaPayloads(records)
    frames, at = np.load(FRAMES / "nonastreda-frames.npy"), np.load(FRAMES / "nonastreda-frames-rows.npy")
    with np.load(FRAMES / "nonastreda-series.npz") as f:
        names, axes = [str(v) for v in f["name"]], f["axes"]
    where = {names[r]: (i, axes[r]) for i, r in enumerate(at)}
    items = {}
    for r in records:
        a = r.acquisition
        if a.modality == "force":
            i, ok = where[a.pass_id]
            q, k = signal_quality(frames[i], ok)
            seconds = _force_seconds(a.payload_ref)
            whole = raw[r.event_id]
            conditions = measure(whole[:, whole.shape[1] // 6:-(whole.shape[1] // 6)], 1000.0) | dict(stroke_seconds=seconds)
            items[r.event_id] = _row("signal", q, k, file="signals", row=i, columns=[0, 1, 2], rate=1000.0, starts=_numbers(_clip_starts(seconds)),
                                     channels=["force_x", "force_y", "force_z"], valid=[bool(v) for v in ok], measured=conditions)
        elif a.view == "clause" and a.modality != "text_clock":
            items[r.event_id] = _row("text", *text_quality(raw[r.event_id]), text=raw[r.event_id])
    for m in ("tool_photo", "chip_photo", "work_photo"):
        items |= _photos(folder, m, [(r.event_id, lambda e=r.event_id: Image.open(io.BytesIO(raw[e]))) for r in records if r.acquisition.modality == m])
    np.save(Path(folder) / "signals.npy", frames)
    _write(folder, dict(signals=None, tool_photo=None, chip_photo=None, work_photo=None), items,
           dict(dataset="nonastreda", force="windows of step 13 (400 Hz low-pass, 1 kHz)", rate_note="1000 Hz as stated by the publisher"))


def _force_seconds(ref):
    start, stop = map(int, ref.split("[")[1].rstrip("]").split(":"))
    return (stop - start) / 1000.0


def text_quality(text):
    q, k = np.zeros(8, np.float32), np.zeros(8, bool)
    from .encoders import parse_numbers
    found, words = parse_numbers(text), max(len(text.split()), 1)
    q[0], k[0] = float(bool(text.strip())), True
    q[5], k[5] = min(1.0, len(found) / words * 4), True
    return q, k


def _matwi_signal(job):
    """Windows of all five channels of one recording, at 1 kHz below 400 Hz."""
    import pandas as pd

    from wp11_fleet import signals
    path = EXTRACTED / "matwi" / job
    raw = path.read_bytes()
    x = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(5), dtype=np.float32).to_numpy()
    ends = [np.datetime64(line.rsplit(b",", 1)[1].decode().strip().replace(" ", "T")) for line in (raw[:400].split(b"\n")[0], raw.rstrip()[-400:].split(b"\n")[-1])]
    fs = (len(x) - 1) / ((ends[1] - ends[0]) / np.timedelta64(1, "s"))
    cut = signals.cutting(x, fs)
    ok, at, w = signals.usable(x, fs, cut), np.flatnonzero(cut), int(round(fs))
    y = x[at[0] * w:(at[-1] + 1) * w].T
    lively = [j for j in (0, 2, 3) if ok[j]] or [0]
    # time stamps make the recorder 1.2% slower than ten sets whose spindle speed is published: MATWI_CLOCK
    return signals.frames(x, fs), ok, len(x) / fs, measure(y[lively], fs, MATWI_CLOCK)


MATWI_CLOCK = 3705.0 / 3660.0


def prepare_matwi(folder):
    from PIL import Image
    records, _ = common.adapters.matwi()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    refs = sorted({r.acquisition.payload_ref for r in records if r.acquisition.modality in ("force", "vibration", "sound")})
    at = {v: i for i, v in enumerate(refs)}
    frames = np.lib.format.open_memmap(folder / "signals.npy", "w+", np.float32, (len(refs), WINDOWS, 5, SAMPLES))
    about = {}
    for i, ref in enumerate(refs):
        frames[i], ok, seconds, conditions = _matwi_signal(ref)
        about[ref] = ([bool(v) for v in ok], seconds, conditions)
        if i % 100 == 0:
            print(f"matwi: {i} of {len(refs)} recordings", flush=True)
    frames.flush()
    columns = dict(vibration=([0], ["vibration"]), sound=([1], ["sound"]), force=([2, 3, 4], ["force_x", "force_y", "force_z"]))
    items = {}
    for r in records:
        a = r.acquisition
        if a.modality in columns:
            c, names = columns[a.modality]
            ok, seconds, conditions = about[a.payload_ref]
            ok = [ok[j] for j in c]
            x = frames[at[a.payload_ref]][:, c]
            items[r.event_id] = _row("signal", *signal_quality(x, ok), file="signals", row=at[a.payload_ref], columns=c, rate=1000.0, starts=_numbers(_clip_starts(seconds)),
                                     channels=names, valid=ok, measured=conditions)
    crops = _matwi_crops()

    def tool(r):
        im = Image.open(EXTRACTED / "matwi" / r.acquisition.payload_ref)
        return im.crop(crops[r.acquisition.asset.name.split("/")[1]])
    items |= _photos(folder, "tool_photo", [(r.event_id, lambda r=r: tool(r)) for r in records if r.acquisition.modality == "tool_photo"])
    items |= _generated("matwi", records)
    _write(folder, dict(signals=None, tool_photo=None), items, dict(dataset="matwi", photo="published crop region of each set", rate_note="rate measured from the time stamps of each file"))


def _generated(dataset, records):
    """Generated sentences of step 13. They describe recordings and never count beside them."""
    with np.load(FRAMES / f"{dataset}-text.npz") as f, np.load(FRAMES / f"{dataset}-series.npz") as s:
        texts = {f"{t}/{n}": str(x) for t, n, x in zip(s["tool"], s["name"], f["text"])}
    out = {}
    for r in records:
        if r.acquisition.view == "clause":
            t = texts.get(r.acquisition.payload_ref.split("#")[1], "")
            if t.strip():
                out[r.event_id] = _row("text", *text_quality(t), text=t)
    return out


@lru_cache(maxsize=1)
def _matwi_sets():
    with open(EXTRACTED / "matwi/sets.csv", encoding="utf-8-sig") as f:
        return {int(r[""].split()[1]): r for r in csv.DictReader(f)}


def _matwi_crops():
    return {f"set{k}": tuple(int(v) for v in r["crop"].split(",")) for k, r in _matwi_sets().items()}


def _usable(x, frames, limit=10.5):
    """[bool] per channel of one recording [sample, channel] and its windows [W, channel, sample]. The channels share one recorder: where one leaves its +-10 V the whole recording is broken
    (in NASA's case12/P1 the third channel stays in range and is more than ten times weaker than in any other intact run). A channel that never moves says nothing about the others."""
    broken = np.abs(x).max() > limit
    return [bool(not broken and np.ptp(frames[:, c]) > 0) for c in range(x.shape[1])]


def prepare_nasa(folder):
    """250 Hz recordings stay at 250 Hz: 16 windows of 512 samples over the cut."""
    from wp11_fleet import signals
    records, _ = common.adapters.nasa()
    runs = _nasa_runs()
    refs = sorted({r.acquisition.payload_ref for r in records if r.acquisition.view == "raw"}, key=lambda v: int(v.split("#")[1]))
    at, frames, starts, good = {v: i for i, v in enumerate(refs)}, np.zeros((len(refs), WINDOWS, 3, SAMPLES), np.float32), [], []
    for i, ref in enumerate(refs):
        r = runs[int(ref.split("#")[1])]
        x = np.concatenate([r[c].astype(float) for c in ("smcAC", "vib_table", "AE_table")], axis=1)
        cut = np.flatnonzero(signals.cutting(x[:, :1], 250.0))
        lo, hi = cut[0] * 250, (cut[-1] + 1) * 250
        s = np.linspace(lo, max(hi - SAMPLES, lo), WINDOWS).astype(int)
        frames[i] = np.stack([np.pad(x[j:j + SAMPLES].T, ((0, 0), (0, SAMPLES - len(x[j:j + SAMPLES])))) for j in s])
        starts.append((s - lo) / 250.0)
        good.append(_usable(x, frames[i]))
    if not np.isfinite(frames).all():
        raise ValueError("a NASA recording is not finite")
    names, items = dict(current=(0, "current"), vibration=(1, "vibration_level"), sound=(2, "sound_level")), {}
    for r in records:
        a = r.acquisition
        if a.modality in names:
            c, name = names[a.modality]
            i = at[a.payload_ref]
            items[r.event_id] = _row("signal", *signal_quality(frames[i][:, [c]], [good[i][c]]), file="signals", row=i, columns=[c], rate=250.0, starts=_numbers(starts[i]),
                                     channels=[name], valid=[good[i][c]])
    items |= _generated("nasa", records)
    _write(folder, dict(signals=frames), items, dict(dataset="nasa", rate_note="250 Hz native, not resampled"))


@lru_cache(maxsize=1)
def _nasa_runs():
    from scipy.io import loadmat
    return loadmat(EXTRACTED / "nasa_milling/3. Milling/mill.mat")["mill"][0]


# bearings: the windows of step EDA at 12 kHz, below 5 kHz, in recorded units

@lru_cache(maxsize=4)
def _windows(name):
    with open(WINDOWED / name / "manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows, np.memmap(WINDOWED / name / "signals.f32", np.float32, "r").reshape(len(rows), 2, 12288)


def schedule(minutes):
    """Recordings that are kept, by operating time alone: every 4 minutes up to two hours, then every 15. It does not know the life."""
    return [m for m in minutes if (m <= 120 and m % 4 == 0) or (m > 120 and m % 15 == 0)]


def _bearing_registry(dataset, unit):
    r = common.replay
    return r.Registry(dataset, (r.Modality("clock", "clock", "clock", unit, use=False), r.Modality("vibration", "raw", "signal", "g at 12000 Hz")), "cutting_s",
                      ("force", "sound", "current", "tool_photo", "chip_photo", "work_photo"))


@lru_cache(maxsize=2)
def bearing_events(dataset):
    """(records, window rows by event). xjtu: one recording per scheduled minute. cwru: one per motor load of a bearing, in the order of the loads."""
    c, rows = common.contracts, _windows(dict(xjtu="xjtu_sy", cwru="cwru")[dataset])[0]
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["unit"]][int(r["meta_minute"]) if dataset == "xjtu" else int(r["load_hp"])].append(int(r["row"]))
    records, windows = [], {}
    for unit in sorted(groups):
        asset, now = common.splits.asset(f"{dataset}/{unit}"), 0.0
        keys = schedule(sorted(groups[unit])) if dataset == "xjtu" else sorted(groups[unit])
        for k, key in enumerate(keys):
            end = key * 60.0 if dataset == "xjtu" else now + 1.024 * len(groups[unit][key])  # operating seconds
            name, origin = f"{asset.key}/P{key}", c.Interval(now, end)
            records.append(c.Record(c.Acquisition(f"{name}/end", asset, "clock", "clock", origin, f"P{key}", (f"P{key}",), (f"{name}/end",), clock_quality="recorded", imputed_gap=0.0,
                                                  version="p14-b1"), c.Release(f"{name}/end", 2 * k, 0, f"{name}/end")))
            e, ref = f"{name}/vibration", f"{dataset}-windows#{groups[unit][key][0]}+{len(groups[unit][key])}"
            records.append(c.Record(c.Acquisition(e, asset, "vibration", "raw", origin, f"P{key}", (f"P{key}",), (e,), payload_ref=ref, payload_digest=f"unverified:{ref}",
                                                  payload_unit="g at 12000 Hz", version="p14-b1"), c.Release(e, 2 * k, 1, f"{name}/end")))
            windows[e], now = groups[unit][key], end
    return tuple(records), windows


def prepare_bearings(dataset, folder):
    records, windows = bearing_events(dataset)
    x, names = _windows(dict(xjtu="xjtu_sy", cwru="cwru")[dataset])[1], dict(xjtu=["vibration_h", "vibration_v"], cwru=["vibration_de", "vibration_fe"])[dataset]
    frames, items = np.zeros((len(windows), WINDOWS, 2, SAMPLES), np.float32), {}
    for i, (e, rows) in enumerate(windows.items()):
        at = np.linspace(0, len(rows) * 12288 - SAMPLES, WINDOWS).astype(int)
        at = [(a // 12288, min(a % 12288, 12288 - SAMPLES)) for a in at]  # a window never spans two recordings
        frames[i] = np.stack([x[rows[r], :, s:s + SAMPLES] for r, s in at])
        items[e] = _row("signal", *signal_quality(frames[i]), file="signals", row=i, columns=[0, 1], rate=12000.0, starts=[r * 1.024 + s / 12000 for r, s in at], channels=names, valid=[True, True])
    _write(folder, dict(signals=frames), items, dict(dataset=dataset, rate_note="12 kHz windows with a common band below 5 kHz"))


PREPARE = dict(nonastreda=prepare_nonastreda, matwi=prepare_matwi, nasa=prepare_nasa, xjtu=lambda f: prepare_bearings("xjtu", f), cwru=lambda f: prepare_bearings("cwru", f))


# labels. Every reader refuses while a forecast is made

def crossing(asset, ids, ends, readings, limit, definition):
    """First reading at or above a limit, as an interval seen from every query at which no earlier reading had reached it. readings: None where missing."""
    Outcome, out = common.contracts.Outcome, []
    known = [(i, v) for i, v in enumerate(readings) if v is not None and np.isfinite(v)]
    hit = next((i for i, v in known if v >= limit), None)
    below = [i for i, v in known if hit is None or i < hit]
    if not known:
        return out
    last = below[-1] if below else None
    for k, q in enumerate(ids):
        if hit is None:
            if k <= last and ends[last] > ends[k]:
                out.append(Outcome(q, asset, "latent_crossing", None, "cutting_s", ends[last] - ends[k], None, "right_censored", definition))
        elif k <= hit:
            lower = (ends[last] if last is not None else 0.0) - ends[k]
            if k == 0 and last is None:
                lower = -ends[k]
            out.append(Outcome(q, asset, "latent_crossing", None, "cutting_s", lower, ends[hit] - ends[k], "interval", definition))
    return out


def _clock(records):
    """{asset: ([query IDs], [exposure in seconds])}"""
    out = defaultdict(lambda: ([], []))
    for q in common.queries(records):
        f = registry.SECONDS.get(q.unit)
        out[q.asset][0].append(q.query_id)
        out[q.asset][1].append(q.exposure * f if f else q.exposure)
    return out


def _guard(kind):
    common.labels.refuse_during_inference(f"label {kind}")


def nonastreda_load(kind, definition):
    _guard(kind)
    c = common.contracts
    if kind in ("raw_wear", "retrospective_rul"):
        return common.adapters._nonastreda_outcomes(kind, definition)
    records = common.adapters.nonastreda()[0]
    if kind == "severity" and definition == "image_label":
        from wp10_hcdg.adapters import source
        with open(source.raw_root() / "labels.csv", encoding="utf-8-sig") as f:
            grade = {r["id"]: ("sharp", "used", "dulled").index(r["image_label"]) for r in csv.DictReader(f)}
        return [c.Outcome(q.query_id, q.asset, kind, float(grade[q.query_id.split("/")[1]]), None, definition=definition) for q in common.queries(records)]
    if kind == "latent_crossing" and definition == "first-reading-110":
        wear, out = {o.query_id: o.value for o in common.adapters._nonastreda_outcomes("raw_wear", "")}, []
        for asset, (ids, ends) in _clock(records).items():
            out += crossing(asset, ids, ends, [wear.get(q) for q in ids], 110.0, definition)
        return out
    raise c.ContractError(f"no {kind} {definition} on nonastreda")


@lru_cache(maxsize=1)
def _matwi_table():
    """{photo path: (wear, type)}"""
    with open(EXTRACTED / "matwi/labels.csv", encoding="utf-8-sig") as f:
        return {r["ImageFile"].removeprefix("MATWI/"): (r["wear"], r["type"]) for r in csv.DictReader(f) if r["ImageFile"]}


def matwi_load(kind, definition):
    """Labels of the first photo of the pass that ends at the query. The photo is delivered after the query."""
    _guard(kind)
    c, out, table, seen = common.contracts, [], _matwi_table(), set()
    if (kind, definition) not in (("raw_wear", ""), ("event_type", "wear-type")):
        raise c.ContractError(f"no {kind} {definition} on matwi")
    for r in sorted(common.adapters.matwi()[0], key=lambda r: r.event_id):
        a = r.acquisition
        if a.modality != "tool_photo":
            continue
        q = r.event_id.rsplit("/", 1)[0] + "/end"
        wear, type_ = table[a.payload_ref]
        if q in seen or not wear or not type_:
            continue
        seen.add(q)
        if kind == "raw_wear":
            out.append(c.Outcome(q, a.asset, kind, float(wear), "um"))
        else:
            out.append(c.Outcome(q, a.asset, kind, float(("flank_wear" in type_) + 2 * ("adhesion" in type_)), None, definition=definition))
    return out


def nasa_load(kind, definition):
    _guard(kind)
    c, out, runs, records = common.contracts, [], _nasa_runs(), common.adapters.nasa()[0]
    vb = {r.event_id.rsplit("/", 1)[0] + "/end": float(runs[int(r.acquisition.payload_ref.split("#")[1])]["VB"].squeeze()) * 1000 for r in records if r.acquisition.modality == "current"}
    if kind == "raw_wear" and not definition:
        assets = {q.query_id: q.asset for q in common.queries(records)}
        return [c.Outcome(q, assets[q], kind, v, "um") for q, v in vb.items() if np.isfinite(v)]
    if kind == "latent_crossing" and definition == "first-reading-300":
        for asset, (ids, ends) in _clock(records).items():
            out += crossing(asset, ids, ends, [vb.get(q) for q in ids], 300.0, definition)
        return out
    raise c.ContractError(f"no {kind} {definition} on nasa")


FAULTS = ("inner_race", "outer_race", "ball", "cage")


def bearing_load(dataset, kind, definition):
    """Fault type as a bit mask over FAULTS. xjtu: only the last two kept recordings carry the damage that was found afterwards."""
    _guard(kind)
    c, out = common.contracts, []
    records, windows = bearing_events(dataset)
    rows = _windows(dict(xjtu="xjtu_sy", cwru="cwru")[dataset])[0]
    by = defaultdict(list)
    for r in records:
        if r.acquisition.modality == "vibration":
            by[r.acquisition.asset].append(r)
    for asset, mine in by.items():
        for i, r in enumerate(mine):
            row, q = rows[windows[r.event_id][0]], r.event_id.rsplit("/", 1)[0] + "/end"
            if kind == "event_type" and definition == "bearing-fault":
                text = row["label"] if dataset == "cwru" else row["meta_failure"].replace(" ", "_")
                if dataset == "cwru" or i >= len(mine) - 2:
                    out.append(c.Outcome(q, asset, kind, float(sum(2 ** j for j, f in enumerate(FAULTS) if f in text)), None, definition=definition))
            elif kind == "retrospective_rul" and definition == "end-of-test" and dataset == "xjtu":
                left = float(row["meta_lifetime_min"]) * 60 - r.acquisition.origin.end
                if left > 0:
                    out.append(c.Outcome(q, asset, kind, left, "cutting_s", definition=definition))
            else:
                raise c.ContractError(f"no {kind} {definition} on {dataset}")
    return out


# settings that are published for an asset

def _number(text):
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return None


def _settings(dataset, assets):
    out = {}
    for a in assets:
        name, c = a.key.split("/")[1], {}
        if dataset == "matwi":
            r = _matwi_sets()[int(name[3:])]
            c = dict(cutting_speed=_number(r["Vc"]), rotation=_number(r["n"]), feed_per_tooth=_number(r["fz"]), feed_rate=_number(r["Vf"]), radial_depth=_number(r["Ae"]),
                     axial_depth=_number(r["Ap"]), teeth=_number(r["z"]), steel=float(r["material"].startswith("CK")), stainless=float(r["material"].startswith("RVS")), cast_iron=0.0)
        elif dataset == "nasa":
            r = next(r for r in _nasa_runs() if int(r["case"].squeeze()) == int(name[4:]))  # speed is constant in this experiment and not stored
            iron = int(r["material"].squeeze()) == 1
            c = dict(axial_depth=float(r["DOC"].squeeze()), feed_rate=float(r["feed"].squeeze()), cast_iron=float(iron), steel=float(not iron), stainless=0.0)
        elif dataset == "xjtu":
            speed, load = {"1": (2100.0, 12.0), "2": (2250.0, 11.0), "3": (2400.0, 10.0)}[name.removeprefix("Bearing")[0]]
            c = dict(rotation=speed, load=load)
        elif dataset == "nonastreda":  # C45 according to the data paper; speed and stroke are measured per recording; depth is not identifiable
            c = dict(steel=1.0, stainless=0.0, cast_iron=0.0)
        out[a] = {k: v for k, v in c.items() if v is not None}
    return out


def _devices(dataset, assets):
    """Rig or camera position, for held-device splits. matwi: the published crop differs where the camera was moved. The three groups of xjtu are loads of one
    rig, so they are settings and no devices."""
    if dataset == "matwi":
        crops = _matwi_crops()
        return {a: str(crops[a.key.split("/")[1]]) for a in assets}
    return {a: dataset for a in assets}


def cohort(dataset, root, measured=True):
    """A real data set with its prepared payloads below `root`."""
    if dataset in ("nonastreda", "matwi", "nasa"):
        records, links = common.adapters.records_of(dataset)
        reg = common.adapters.REGISTRIES[dataset]
        load = dict(nonastreda=nonastreda_load, matwi=matwi_load, nasa=nasa_load)[dataset]
    elif dataset in ("xjtu", "cwru"):
        (records, _), links, reg = bearing_events(dataset), (), _bearing_registry(dataset, "cutting_s")
        load = lambda kind, definition: bearing_load(dataset, kind, definition)
    else:
        raise KeyError(f"unknown data set {dataset}")
    folder = Path(root) / dataset
    if not (folder / "items.json").exists():
        raise FileNotFoundError(f"{folder} is not prepared; run --stage prepare first")
    payloads = Prepared(folder, measured)
    usable = tuple(r for r in records if r.acquisition.view == "clock" or r.event_id in payloads)
    kept = {r.event_id for r in usable}
    links = tuple(k for k in links if k.child in kept and k.parent in kept)
    assets = {r.acquisition.asset for r in usable}
    return Cohort(dataset, usable, links, reg, payloads, load, _settings(dataset, assets), _devices(dataset, assets))
