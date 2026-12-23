"""The same description of time series, photos and text for every dataset (D-102). Nothing here is fitted.

    .venv/Scripts/python.exe -B -m scripts.extract_common [series|mantis|photos|text ...] [dataset ...]

Writes data/common/<dataset>-<part>.npz. Rows are passes in order; labels are not read into these files.
"""

import csv
import io
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from wp10_hcdg.adapters import hmm, source
from wp11_fleet import signals

RAW = Path("D:/Project14/data/extracted")
OUT = source.ROOT / "data/common"
DATASETS = ("nonastreda", "nasa", "matwi")
FIRST = dict(nonastreda=4, nasa=2, matwi=5)  # passes that define a tool's own starting point
WORKERS = 3


def save(dataset, part, **arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{dataset}-{part}.npz", **arrays)
    print(dataset, part, {k: v.shape for k, v in arrays.items()}, flush=True)


def load(dataset, part):
    with np.load(OUT / f"{dataset}-{part}.npz") as f:
        return {k: f[k] for k in f.files}


# passes of each dataset, in order: (tool, pass number, where its files are)

@lru_cache(maxsize=None)
def matwi_settings():
    with open(RAW / "matwi/sets.csv", encoding="utf-8-sig") as f:
        return {int(r[""].split()[1]): r for r in csv.DictReader(f)}


@lru_cache(maxsize=None)
def matwi_passes():
    """One row per label row with a pass number. The wear column is not looked at."""
    out = []
    with open(RAW / "matwi/labels.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            number = r["SensorID"] or r["ImageID"]
            if number:
                out.append((int(r["Set"]), int(float(number)), r["SensorFile"].removeprefix("MATWI/"), r["ImageFile"].removeprefix("MATWI/")))
    return sorted(out)


@lru_cache(maxsize=None)
def nasa_runs():
    from scipy.io import loadmat
    out = defaultdict(list)
    for r in loadmat(RAW / "nasa_milling/3. Milling/mill.mat")["mill"][0]:
        out[int(r["case"].squeeze())].append(r)
    return [(case, int(r["run"].squeeze()), r) for case in sorted(out) for r in out[case]]


@lru_cache(maxsize=None)
def nonastreda_passes():
    from scripts.extract_features import events
    ends = sorted(events("force") + events("tool_photo"), key=lambda e: e["release_order"])
    seen = {}
    for e in ends:
        seen.setdefault(e["event_id"].rsplit("/", 1)[0], {})[e["modality"]] = e
    order = lambda p: (source.tool_order(p.split("/")[1].split("R")[0]), *map(int, re.findall(r"R(\d+)B(\d+)", p)[0]))
    return [(p, seen[p]) for p in sorted(seen, key=order)]


def keys(dataset):
    """(tool names, pass names) of all rows of a dataset."""
    if dataset == "matwi":
        v = [(f"set{k}", str(n)) for k, n, _, _ in matwi_passes()]
    elif dataset == "nasa":
        v = [(f"case{c}", str(n)) for c, n, _ in nasa_runs()]
    else:
        v = [(p.split("/")[1].split("R")[0], p.split("/")[1]) for p, _ in nonastreda_passes()]
    return np.array([a for a, _ in v]), np.array([b for _, b in v])


# time series

def matwi_series(path):
    import pandas as pd
    raw = (RAW / "matwi" / path).read_bytes()
    x = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(5), dtype=np.float32).to_numpy()
    ends = [np.datetime64(line.rsplit(b",", 1)[1].decode().strip().replace(" ", "T")) for line in (raw[:400].split(b"\n")[0], raw.rstrip()[-400:].split(b"\n")[-1])]
    fs = (len(x) - 1) / ((ends[1] - ends[0]) / np.timedelta64(1, "s"))
    ok = signals.usable(x, fs, signals.cutting(x, fs))
    v = signals.describe(x, fs, dict(load=(2, 3), thrust=(4,), vibration=(0,), sound=(1,)), ok=ok)
    return v, signals.frames(x, fs)[:, 2:5], ok[2:5], fs


def nasa_series(r):
    """Load from the AC spindle current; the DC current sits at its 10 V ceiling late in half of the cases (D-107)."""
    x, fs = np.concatenate([r[c].astype(float) for c in ("smcAC", "vib_table", "AE_table")], axis=1), 250.0
    if np.abs(x).max() > 10.5:  # outside the +-10 V recorder: a corrupt file
        return np.full((len(signals.ROLES), len(signals.FEATURES)), np.nan)
    cut = signals.cutting(x[:, :1], fs)
    ok, mean, v = signals.usable(x, fs, cut), signals.seconds(x, fs).mean(axis=1), signals.seconds(x, fs)[cut].reshape(-1, 3)
    # a smoothed level is usable if cutting raises it by a fifth and it does not sit at its ceiling
    ok[1:] = (mean[cut].mean(axis=0) > 1.2 * np.maximum(mean.min(axis=0), 0))[1:] & ((v == v.max(axis=0)).mean(axis=0) <= signals.CLIPPED)[1:]
    return signals.describe(x, fs, dict(load=(0,), vibration=(1,), sound=(2,)), levels=("vibration", "sound"), ok=ok, cut=cut)


def nonastreda_series():
    from scipy.io import loadmat
    wave_hash = hmm.module("wp01.acquire").wave_hash
    stored = loadmat(source.raw_root() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)
    waves = {Path(str(r[0])).stem: r[3] for r in stored["baseDatastore"]}
    for _, e in nonastreda_passes():
        if "force" not in e:
            yield None
            continue
        rid, span = e["force"]["payload_ref"].split("#")[1].rstrip("]").split("[")
        x = waves[rid].T
        if wave_hash(x) != e["force"]["payload_digest"]:
            raise ValueError(f"{rid} differs from the registered recording")
        start, stop = map(int, span.split(":"))
        x = x[start:stop]
        ok = signals.usable(x, 1000.0, signals.cutting(x, 1000.0))
        yield signals.describe(x, 1000.0, dict(load=(0, 1), thrust=(2,)), ok=ok), signals.frames(x, 1000.0), ok, 1000.0


def series(dataset):
    shape = (len(signals.ROLES), len(signals.FEATURES))
    if dataset == "nasa":
        values = [(nasa_series(r), None, np.zeros(3, bool), 250.0) for _, _, r in nasa_runs()]
    elif dataset == "nonastreda":
        values = list(nonastreda_series())
    else:
        paths = [p for _, _, p, _ in matwi_passes()]
        with ProcessPoolExecutor(WORKERS) as pool:
            done = iter(pool.map(matwi_series, [p for p in paths if p], chunksize=8))
            values = [next(done) if p else None for p in paths]
    tool, name = keys(dataset)
    save(dataset, "series", tool=tool, name=name, values=np.stack([v[0] if v else np.full(shape, np.nan) for v in values]),
         axes=np.stack([v[2] if v else np.zeros(3, bool) for v in values]), fs=np.array([v[3] if v else np.nan for v in values]))
    if dataset != "nasa":
        has = np.array([v is not None for v in values])
        np.save(OUT / f"{dataset}-frames.npy", np.stack([v[1] for v in values if v]).astype(np.float32))
        np.save(OUT / f"{dataset}-frames-rows.npy", np.flatnonzero(has))


# frozen encoders

def mantis(dataset):
    """[row, axis, quarter of the cut, 256] force tokens; NaN where an axis is missing. Fz is not encoded for MATWI: it is
    clipped in several sets and no head uses it (D-106 f)."""
    import json

    import torch
    from huggingface_hub import snapshot_download
    from mantis.architecture.version1 import Mantis8M
    from safetensors.torch import load_file
    if dataset == "nasa":
        return  # no force
    torch.set_num_threads(4)
    spec = json.loads((source.ROOT / "manifest.json").read_text(encoding="utf-8"))["encoders"]["force"]
    folder = Path(snapshot_download(spec["repo"], revision=spec["revision"], local_files_only=True))
    for name, digest in spec["files"].items():
        if source.sha256(folder / name) != digest:
            raise ValueError(f"{name} of {spec['repo']} differs from manifest.json")
    cfg = json.loads((folder / "config.json").read_bytes())
    cfg.pop("debugging", None)
    model, state = Mantis8M(**cfg), load_file(str(folder / "model.safetensors"))
    for i in (0, 1):  # fixed constants that the older checkpoint does not carry, as in wp04.encoders
        state.setdefault(f"tokgen_unit.scalar_encoders.{i}.scales", torch.tensor(cfg["scalar_scales"] or [10.0 ** k for k in range(-4, 5)]))
    model.load_state_dict(state, strict=True)
    model.eval()
    x, rows, axes = np.load(OUT / f"{dataset}-frames.npy", mmap_mode="r"), np.load(OUT / f"{dataset}-frames-rows.npy"), load(dataset, "series")["axes"]
    out, c = np.full((len(axes), 3, 4, 256), np.nan, np.float16), 2 if dataset == "matwi" else 3
    with torch.inference_mode():
        for i in range(0, len(rows), 8):
            v = torch.from_numpy(np.array(x[i:i + 8, :, :c]))
            n = len(v)
            z = model(v.reshape(-1, 1, signals.FRAME)).reshape(n, 4, signals.FRAMES // 4, c, 256).mean(2)
            out[rows[i:i + 8], :c] = z.transpose(1, 2).numpy()
    out[~axes] = np.nan
    save(dataset, "mantis", tokens=out)


def matwi_pixels(row):
    from PIL import Image
    number, _, _, path = row
    crop = tuple(int(v) for v in matwi_settings()[number]["crop"].split(","))
    with Image.open(RAW / "matwi" / path) as im:
        return hmm.module("wp04.encoders").image_transform(im, crop)[0].numpy().astype(np.float16)


def nonastreda_pixels(e):
    from PIL import Image

    from scripts.extract_features import verified
    with Image.open(io.BytesIO(verified(e).read_bytes())) as im:
        return hmm.module("wp04.encoders").image_transform(im.transpose(Image.Transpose.FLIP_TOP_BOTTOM))[0].numpy().astype(np.float16)


def photos(dataset):
    """DINOv2-S tokens (class + 8 regions, edge on top) of the worn tool; for Nonastreda also WP09's chip and surface figures."""
    import torch

    from scripts.extract_features import encoder
    if dataset == "nasa":
        return  # no photos
    torch.set_num_threads(3)
    model, pool_tokens = encoder("image"), hmm.module("wp04.encoders").spatial_pool
    if dataset == "matwi":
        jobs, read = matwi_passes(), matwi_pixels
        has = [bool(j[3]) for j in jobs]
    else:
        jobs, read = [e.get("tool_photo") for _, e in nonastreda_passes()], nonastreda_pixels
        has = [j is not None for j in jobs]
    out, rows = np.full((len(jobs), 9, 384), np.nan, np.float16), np.flatnonzero(has)
    with ProcessPoolExecutor(WORKERS) as pool, torch.inference_mode():
        for s in range(0, len(rows), 96):  # bounded memory
            part = rows[s:s + 96]
            x = torch.from_numpy(np.stack(list(pool.map(read, [jobs[i] for i in part], chunksize=8))).astype(np.float32))
            for i in range(0, len(part), 16):
                out[part[i:i + 16]] = pool_tokens(model(pixel_values=x[i:i + 16]).last_hidden_state).numpy()
    extra = {}
    if dataset == "nonastreda":
        with np.load(source.ROOT / "data/features/photo.npz") as f:
            numbers = {e.rsplit("/", 1)[0]: v for e, v in zip(f["ids"], f["numbers"])}
        extra = dict(surfaces=np.stack([numbers.get(p, np.full(7, np.nan)) for p, _ in nonastreda_passes()]))
    save(dataset, "photos", tokens=out, **extra)


# text

def settings_sentence(dataset, tool):
    if dataset == "matwi":
        c = matwi_settings()[int(tool.removeprefix("set"))]
        steel = "C45 steel" if "45" in c["material"] else "304 stainless steel"
        known = c["Vc"] != "?"
        speed = f"cutting speed {c['Vc']} m/min, feed {c['fz']} mm per tooth" if known else "cutting speed and feed not recorded"
        return f"Milling of {steel}: {speed}, depth of cut {c['Ap']} mm."
    if dataset == "nasa":
        r = next(r for c, _, r in nasa_runs() if f"case{c}" == tool)
        metal = "stainless steel" if int(r["material"].squeeze()) == 2 else "cast iron"
        return (f"Milling of {metal}: cutting speed 200 m/min, feed {float(r['feed'].squeeze()):g} mm per revolution, "
                f"depth of cut {float(r['DOC'].squeeze()):g} mm.")
    return "Milling of C45 steel: the same speed, feed and depth of cut for every tool."


def log_sentence(change):
    """Level of each role against the tool's first passes, in the wording of WP09's maintenance log."""
    rel, names = hmm.module("wp09.maintenance_log")._rel, ("cutting load", "thrust force", "vibration", "sound")
    parts = [f"{n} {rel(np.exp(v), 1.0)}" for n, v in zip(names, change) if np.isfinite(v)]
    return "Compared with the first passes: " + ", ".join(parts) + "." if parts else ""


def text(dataset):
    """Sentences, their Qwen vectors, and the figures parsed back from them."""
    import torch

    from scripts.extract_features import encoder, numbers
    s = load(dataset, "series")
    change, _ = signals.relative(s["values"][:, :, 0], s["tool"], FIRST[dataset])
    logs = [log_sentence(c) for c in change]
    parsed = np.array([[(0.0 if m[1] == "unchanged" else float(m[1])) if (m := re.search(n + r" (unchanged|[+-]\d+)", t)) else np.nan
                        for n in ("cutting load", "thrust force", "vibration", "sound")] for t in logs])
    clauses = np.full((len(logs), 8), np.nan)
    if dataset == "nonastreda":  # WP09's chip and workpiece sentences, released one pass later than they describe
        for name, columns in (("log_chip", slice(0, 5)), ("log_work", slice(5, 8))):
            with np.load(source.ROOT / f"data/features/{name}.npz") as f:
                have = {r.split("/")[1]: t for r, t in zip(f["released"], f["text"])}
            for i, p in enumerate(s["name"]):
                if p in have:
                    logs[i] = " ".join(v for v in (logs[i], have[p]) if v)
                    clauses[i, columns] = numbers(name, have[p])
    whole = [" ".join((settings_sentence(dataset, t), v)) if v else "" for t, v in zip(s["tool"], logs)]
    banned = hmm.module("wp09.maintenance_log").FORBIDDEN
    assert not [t for t in whole if any(w in t.lower() for w in banned)]
    torch.set_num_threads(4)
    model, tokenizer = encoder("text")
    last_valid, unique, vectors = hmm.module("wp04.encoders").last_valid, sorted({t for t in whole if t}, key=len), {}
    with torch.inference_mode():
        for i in range(0, len(unique), 16):
            batch = tokenizer(unique[i:i + 16], padding=True, return_tensors="pt")
            for t, v in zip(unique[i:i + 16], last_valid(model(**batch).last_hidden_state, batch["attention_mask"])[:, 0]):
                vectors[t] = v.numpy().astype(np.float16)
    none = np.full(1024, np.nan, np.float16)
    save(dataset, "text", text=np.array(whole), numbers=np.concatenate([parsed, clauses], axis=1), vectors=np.stack([vectors.get(t, none) for t in whole]))


if __name__ == "__main__":
    parts = [a for a in sys.argv[1:] if a not in DATASETS] or ["series", "mantis", "photos", "text"]
    for part in parts:
        for dataset in [a for a in sys.argv[1:] if a in DATASETS] or DATASETS:
            globals()[part](dataset)
