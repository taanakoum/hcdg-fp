"""The existing data, code and scorer behind the shared contract. Reads only; nothing is copied or changed.

wp10_hcdg and wp11_fleet are imported inside the functions, so that the rest of this package works without them.
"""

import csv
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contracts import Acquisition, ContractError, Interval, Link, Outcome, Quality, Record, Release
from .labels import LabelRegistry, OutcomeStore, refuse_during_inference
from .lineage import Ancestry
from .replay import Modality, Registry
from .splits import FitScope, asset

NONASTREDA = Registry("nonastreda", (
    Modality("clock", "clock", "clock", "cutting_s", use=False),
    Modality("force", "raw", "signal", "N at 1000 Hz"),
    Modality("chip_photo", "raw", "image", "image", "after_pass"),
    Modality("work_photo", "raw", "image", "image", "after_pass"),
    Modality("tool_photo", "raw", "image", "image", "after_pass"),
    Modality("text_force", "clause", "clause", "text"),
    Modality("text_chip", "clause", "clause", "text"),
    Modality("text_work", "clause", "clause", "text"),
    Modality("text_clock", "clause", "clause", "text", use=False, refuse="states_the_clock")),
    absent=("vibration", "sound", "current"))
MATWI = Registry("matwi", (
    Modality("clock", "clock", "clock", "sensor_megasamples", use=False),
    Modality("force", "raw", "signal", "recorder units, axes x y z"),
    Modality("vibration", "raw", "signal", "recorder units"),
    Modality("sound", "raw", "signal", "recorder units"),
    Modality("tool_photo", "raw", "image", "image", "after_pass"),
    Modality("text_series", "clause", "clause", "text")), "sensor_megasamples", absent=("chip_photo", "work_photo", "current"), max_roots=3)
NASA = Registry("nasa", (
    Modality("clock", "clock", "clock", "cutting_min", use=False),
    Modality("current", "raw", "signal", "V, AC spindle current"),
    Modality("vibration", "raw", "signal", "smoothed level"),
    Modality("sound", "raw", "signal", "smoothed level"),
    Modality("text_series", "clause", "clause", "text")), "cutting_min", absent=("force", "tool_photo", "chip_photo", "work_photo"), max_roots=3)
REGISTRIES = dict(nonastreda=NONASTREDA, matwi=MATWI, nasa=NASA)


# Nonastreda: the released event tables

def _record(r, roots):
    """`roots` follow content links only. The stored root_ids also follow reference links, which would make every clause that names the first
    passes a mixture of their photos; references are kept as links instead."""
    kind = dict(pass_end="clock", acquisition="raw", derived="clause")[r["kind"]]
    return Record(
        Acquisition(r["event_id"], asset(r["tool_id"]), r["modality"], kind, Interval(r["origin_start"], r["origin_end"], r["exposure_unit"]), r["pass_id"],
                    tuple(r["covered_pass_ids"]), roots, r["unit_id"], None, r["acquired_end"], r["time_unit"], r["payload_ref"], r["payload_digest"],
                    r["payload_unit"], Quality(r["acquisition_quality"] == "usable", False), r["clock_quality"], r["imputed_gap"], None, r["version"]),
        Release(r["event_id"], r["release_order"], 0 if r["kind"] == "pass_end" else 1, r["release_event_id"], r["available_at"], r["availability_basis"]))


@lru_cache(maxsize=1)
def nonastreda():
    """(records, links) of data/events."""
    from wp10_hcdg import contracts as wp10
    from wp10_hcdg.adapters import source
    events = wp10.read(source.ROOT / "data/events/events.parquet", wp10.EVENTS)
    parents = wp10.read(source.ROOT / "data/events/parents.parquet", wp10.PARENTS)
    links = tuple(Link(p["child_id"], p["parent_id"], p["role"]) for p in parents)
    ancestry = Ancestry(links)
    return tuple(_record(r, tuple(sorted(ancestry.roots(r["event_id"])))) for r in events), links


def scopes(role):
    """The historical splits. role: outer (10), inner (90) or registered_inner (40). For inner splits the fold's test tool is sealed."""
    from wp10_hcdg import train
    test = {f["fold"]: f["test"] for f in train.folds()}
    rows = train.splits("outer") if role == "outer" else train.splits("inner", registered_only=role == "registered_inner")
    if role not in ("outer", "inner", "registered_inner"):
        raise ContractError(f"unknown role {role!r}")
    return [FitScope(role, tuple(asset(t) for t in s.fit), (asset(s.predict),), () if role == "outer" else (asset(test[s.fold]),), s.fold) for s in rows]


def _nonastreda_outcomes(kind, definition):
    refuse_during_inference(f"outcome {kind}")
    from wp10_hcdg.adapters import outcomes
    ends = {r["event_id"].rsplit("/", 1)[0]: r for r in outcomes.read_store("targets")}
    if kind == "raw_wear":
        rows = outcomes.read_store("wear")
        return [Outcome(ends[r["event_id"].rsplit("/", 1)[0]]["event_id"], asset(r["tool_id"]), kind, r["wear_um"], "um", at=r["exposure_s"]) for r in rows]
    if kind == "retrospective_rul":
        return [Outcome(q["event_id"], asset(q["tool_id"]), kind, q["rul_s"], "cutting_s", definition=definition, at=q["exposure_s"])
                for q in outcomes.read_store("queries") if q["protocol"] == definition]
    raise ContractError(f"no {kind} in the stored outcomes of nonastreda")


def nonastreda_labels():
    return LabelRegistry(_nonastreda_outcomes)


def nonastreda_outcomes(allowed):
    """Scoring store for the given assets. Outcomes that the project keeps sealed must not be in `allowed`."""
    return OutcomeStore(_nonastreda_outcomes, allowed)


class NonastredaPayloads:
    """Raw recordings by event ID, checked against the registered digest at the first read. The raw folder is never written to."""

    def __init__(self, records, root=None):
        from wp10_hcdg.adapters import source
        self.root = Path(root) if root else source.raw_root()
        self.events = {r.event_id: r.acquisition for r in records}
        self._waves = None

    def _wave(self, recording):
        if self._waves is None:
            from scipy.io import loadmat
            stored = loadmat(self.root / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)
            self._waves = {Path(str(r[0])).stem: r[3] for r in stored["baseDatastore"]}
        return self._waves[recording]

    def __getitem__(self, event_id):
        """Force as [3, sample] in N at 1 kHz over the registered cut, photos as the bytes of their file, clauses as text."""
        a = self.events[event_id]
        if a.view == "clause":
            return clause_texts()[event_id]
        if a.modality == "force":
            from wp10_hcdg.adapters import hmm
            recording, span = a.payload_ref.split("#")[1].rstrip("]").split("[")
            x = self._wave(recording)
            if hmm.module("wp01.acquire").wave_hash(x.T) != a.payload_digest:
                raise ContractError(f"{recording} differs from the registered recording")
            start, stop = map(int, span.split(":"))
            return np.asarray(x[:, start:stop], float)
        from .manifests import file_digest
        path = self.root / a.payload_ref
        if file_digest(path) != a.payload_digest:
            raise ContractError(f"{path} differs from the registered photo")
        return path.read_bytes()


@lru_cache(maxsize=1)
def clause_texts():
    """{event ID of a clause: its sentence}. Clauses are released with a later pass than the photo they describe."""
    from wp10_hcdg.adapters import source
    records, _ = nonastreda()
    by = {}
    for name in ("force", "chip", "work"):
        with np.load(source.ROOT / f"data/features/log_{name}.npz") as f:
            by[name] = {str(r).rsplit("/", 1)[0]: str(t) for r, t in zip(f["released"], f["text"])}
    out = {}
    for r in records:
        a = r.acquisition
        if a.modality in ("text_force", "text_chip", "text_work"):
            out[a.event_id] = by[a.modality[5:]][a.event_id.rsplit("/", 1)[0]]
    return out


# MATWI and NASA: passes, sensors and photos of the earlier steps, in the same records

def raw_other():
    return Path(os.environ.get("P14_EXTRACTED", "D:/Project14/data/extracted"))


def _passes(dataset, rows, first):
    """Records from rows (tool, pass name, exposure at its end, {modality: [(payload ref, wall time or None)]}). Pass ends and photos alternate as in
    Nonastreda. The channels of one pass are one recording each; the generated sentence repeats all of them and names the first passes."""
    reg, records, links, now, count, start_of = REGISTRIES[dataset], [], [], {}, {}, {}
    unit = reg.exposure_unit
    for tool, name, end, sources in rows:
        key, k = f"{dataset}/{tool}", count.get(tool, 0)
        a, p, start = asset(key), f"{tool}P{name}", now.get(tool, 0.0)
        if end <= start:
            raise ContractError(f"{key} pass {name}: exposure does not advance")
        now[tool], count[tool], signals = end, k + 1, []

        def add(what, modality, view, origin, late=0, ref=None, wall=None, roots=None):
            e = f"{key}/P{name}/{what}"
            records.append(Record(
                Acquisition(e, a, modality, view, Interval(*origin, unit), p, (p,), roots or (e,), acquired_at=wall, wall_unit=None if wall is None else "s", payload_ref=ref,
                            payload_digest=None if ref is None else f"unverified:{ref}", payload_unit=None if ref is None else reg.get(modality).unit,
                            clock_quality="recorded" if view == "clock" else None, imputed_gap=0.0 if view == "clock" else None, version="p14-1"),
                Release(e, 2 * k + late, 0 if view == "clock" else 1, f"{key}/P{name}/{'photo' if late else 'end'}", wall, "capture_time" if wall is not None else "ordinal")))
            return e
        add("end", "clock", "clock", (start, end))
        for m in reg.modalities:
            if m.name in sources:
                late = m.dated == "after_pass"
                for i, payload in enumerate(sources[m.name]):
                    e = add(m.name + (f"-{i + 1}" if i else ""), m.name, m.view, (end if late else start, end), late, *payload)
                    if m.kind == "signal":
                        signals.append(e)
        if signals:
            begin = start_of.setdefault(tool, [])
            if len(begin) < first:
                begin.append(signals)
            text = add("text", "text_series", "clause", (start, end), ref=f"{dataset}-text.npz#{tool}/{name}", roots=tuple(signals))
            links += [Link(text, e, "content") for e in signals] + [Link(text, e, "reference") for b in begin for e in b]
    return tuple(records), tuple(links)


@lru_cache(maxsize=1)
def matwi_rows():
    """(rows for `_passes`, photos taken before the first recording of their set).

    Recordings and photos have separate counters in labels.csv. A photo without a recording belongs to the last pass that began before it was
    taken; its own number must not be read as a pass number. Exposure as in step 11: pass number times the usual number of samples.
    """
    from datetime import datetime, timezone

    from wp11_fleet import data

    def seconds(text):
        return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()
    with open(raw_other() / "matwi/labels.csv", encoding="utf-8-sig") as f:  # the wear column is not looked at
        table = [(int(r["Set"]), r["SensorID"], r["SensorFile"].removeprefix("MATWI/"), r["SensorDateTime"], r["ImageFile"].removeprefix("MATWI/"), r["ImageDateTime"])
                 for r in csv.DictReader(f)]
    samples = {int(k): v["samples"] / 1e6 for k, v in json.loads(data.PASSES.read_text(encoding="utf-8")).items()}
    passes, orphans = {}, []
    for k, n, sensor, sensed, _, _ in table:
        if n and sensor:
            passes.setdefault(k, {})[int(float(n))] = (sensor, seconds(sensed), [])
    for k, n, sensor, _, image, seen in table:
        if not image:
            continue
        own = int(float(n)) if n and sensor else max((m for m, p in passes[k].items() if p[1] <= seconds(seen)), key=lambda m: passes[k][m][1], default=None)
        if own is None:
            orphans.append((k, image))
        elif (image, seconds(seen)) not in passes[k][own][2]:
            passes[k][own][2].append((image, seconds(seen)))
    rows = []
    for k in sorted(passes):
        for n in sorted(passes[k]):
            sensor, sensed, photos = passes[k][n]
            sources = {m: [(sensor, sensed)] for m in ("force", "vibration", "sound")}
            rows.append((f"set{k}", str(n), (n + 1) * samples[k], sources | (dict(tool_photo=sorted(photos, key=lambda p: p[1])) if photos else {})))
    return tuple(rows), tuple(orphans)


@lru_cache(maxsize=1)
def matwi():
    """(records, links) of MATWI. Exposure is counted in million sensor samples: the cutting seconds of a pass are not published. Photos and
    recordings carry the moment of capture; when they were delivered is not known."""
    return _passes("matwi", matwi_rows()[0], 5)


@lru_cache(maxsize=1)
def nasa():
    """(records, links) of NASA milling. A run whose time does not advance has no exposure of its own and is left out."""
    from scipy.io import loadmat
    out, last = [], {}
    for i, r in enumerate(loadmat(raw_other() / "nasa_milling/3. Milling/mill.mat")["mill"][0]):
        case, run, t = int(r["case"].squeeze()), int(r["run"].squeeze()), float(r["time"].squeeze())
        if t > last.get(case, 0.0):
            last[case] = t
            out.append((f"case{case}", str(run), t, {m: [(f"mill.mat#{i}", None)] for m in ("current", "vibration", "sound")}))
    return _passes("nasa", sorted(out, key=lambda v: (int(v[0][4:]), v[2])), 2)


def records_of(dataset):
    return dict(nonastreda=nonastreda, matwi=matwi, nasa=nasa)[dataset]()


# existing functions under the names used by both tracks

def historical_scores(forecasts, protocol="power-110"):
    """The unchanged evaluator of steps 4 to 16. forecasts: {(fold, tool): dict of lists}."""
    from wp10_hcdg import eval as wp10
    refuse_during_inference("the historical scorer")
    return wp10.evaluate(forecasts, protocol)


def historical_edges():
    from wp10_hcdg.eval import BIN_EDGES
    return BIN_EDGES


def describe_signal(x, fs, roles, **more):
    """Step 13's description of a recording [sample, channel] in physical bands."""
    from wp11_fleet import signals
    return signals.describe(x, fs, roles, **more)


def common_frames(x, fs):
    """Step 13's 16 frames at 1 kHz after a 400 Hz low-pass. Refused where the recording cannot support them."""
    from wp11_fleet import signals
    if fs < 2 * signals.CUTOFF:
        raise ContractError(f"{fs} Hz cannot carry the common band up to {signals.CUTOFF} Hz")
    return signals.frames(x, fs)


def relative_to_start(values, tool, first):
    from wp11_fleet import signals
    return signals.relative(values, tool, first)


def band_height(tokens, depths, bank):
    from wp11_fleet import bands
    return bands.band_height(tokens, depths, bank)


def open_photo(data, dataset="nonastreda"):
    """[height, width, 3] in 0..1, edge on top."""
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        if dataset == "nonastreda":
            im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return np.asarray(im, np.float32) / 255
