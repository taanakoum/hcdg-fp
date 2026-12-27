"""Frozen features of every recording, computed once per data set. Nothing is fitted here, so one store serves every split.

    $P14_STATE/cache/features/<dataset>/<source>.npy, <source>-valid.npy ...   tokens in half precision
    .../index.json                                                              rows, quality figures, encoder revision, digests

A store that does not agree with its index is refused.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from p14_common import adapters
from p14_common.artifacts import cache_key
from p14_common.contracts import ContractError, digest
from p14_common.manifests import file_digest, write_atomic

from . import encoders as en

ROUTES = dict(force="mantis", tool_photo="dinov2", chip_photo="dinov2", work_photo="dinov2", text_force="qwen3-embedding", text_chip="qwen3-embedding", text_work="qwen3-embedding",
              vibration="mantis", sound="mantis", current="mantis", text_series="qwen3-embedding")
WINDOWS, SAMPLES = 8, 2048  # raw signal windows of the compact encoder


def state():
    p = os.environ.get("P14_STATE")
    if not p:
        raise RuntimeError("set P14_STATE to this track's own work folder")
    return Path(p)


def cache():
    """Where features, activations and recordings lie. A job copies them to the local disk of its node and says so in P14_CACHE."""
    return Path(os.environ.get("P14_CACHE") or state() / "cache")


def folder(dataset):
    return cache() / "features" / dataset


def raw_windows(x):
    """[WINDOWS, 3, SAMPLES] of a recording [3, sample] at 1 kHz, spread evenly; nan where the recording is too short."""
    out = np.full((WINDOWS, len(x), SAMPLES), np.nan, np.float32)
    for i, s in enumerate(np.linspace(0, max(x.shape[1] - SAMPLES, 0), WINDOWS).astype(int)):
        part = x[:, s:s + SAMPLES]
        out[i, :, :part.shape[1]] = part
    return out


def save(where, name, **arrays):
    where.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        part = where / f"{name}-{k}.part.npy"
        np.save(part, v)
        os.replace(part, where / f"{name}-{k}.npy")
    return {f"{name}-{k}.npy": file_digest(where / f"{name}-{k}.npy") for k in arrays}


def describe(where, dataset, name, ids, route, quality, done, payload_digests):
    entry = json.loads(route_revision(route))
    key = cache_key(partition=dataset, fit_scope=None, data=digest(payload_digests), revision=entry, encoder=route, cutoff=None, source_mask=None, preprocessing="p14-a-2")
    return dict(name=name, ids=ids, route=route, quality=quality, files=done, key=key)


def route_revision(route):
    e = en.registry().get(route)
    return json.dumps(dict(route=route) if e is None else dict(repo=e["repo"], revision=e["revision"], files=e["files"]), sort_keys=True)


@torch.inference_mode()
def signals_of(dataset, name, items, device, payload, axes=3):
    """items: event IDs; payload(event) -> [channel, sample] at 1 kHz."""
    model = en.load("mantis", device)
    from wp11_fleet import signals
    tokens, windows, quality, series, valid = [], [], [], [], []
    for i, e in enumerate(items):
        x = payload(e)
        frames = adapters.common_frames(x.T, 1000.0)
        tokens.append(en.mantis_tokens(model, torch.as_tensor(frames[None], device=device))[0].float().cpu().numpy().astype(np.float16))
        windows.append(raw_windows(x))
        quality.append([*en.signal_quality(x), None, None])
        axis = signals.usable(x.T, 1000.0, signals.cutting(x.T, 1000.0))  # the rule of step 11: clipped or dead axes are no evidence
        valid.append(np.tile(axis, len(frames)))
        series.append(adapters.describe_signal(x.T, 1000.0, dict(load=(0, 1), thrust=(2,)))[:2].ravel())
    where = folder(dataset)
    done = save(where, name, tokens=np.stack(tokens), valid=np.stack(valid), windows=np.stack(windows), series=np.stack(series).astype(np.float32))
    return done, quality


@torch.inference_mode()
def photos_of(dataset, name, items, device, payload, batch=16):
    model = en.load("dinov2", device)
    tokens, valid, quality, small = [], [], [], []
    for i in range(0, len(items), batch):
        images = [payload(e) for e in items[i:i + batch]]
        pairs = [en.letterbox(x) for x in images]
        quality += [[None, None, *en.image_quality(x)] for x in images]
        out = en.dino_tokens(model, torch.stack([p[0] for p in pairs]).to(device)).float().cpu().numpy()
        tokens.append(out.astype(np.float16))
        valid.append(torch.stack([p[1] for p in pairs]).numpy())
    return save(folder(dataset), name, tokens=np.concatenate(tokens), valid=np.concatenate(valid)), quality


@torch.inference_mode()
def texts_of(dataset, name, items, device, payload, batch=16, longest=None):
    """Hidden states of every token of each clause, padded on the right in the store, and the parsed numbers."""
    model, tokenizer = en.load("qwen3-embedding", device, torch.float16 if str(device).startswith("cuda") else torch.float32)
    texts = [payload(e) for e in items]
    unique = sorted(set(texts))
    kept = {}
    for i in range(0, len(unique), batch):
        h, ok = en.text_tokens(model, tokenizer, unique[i:i + batch])
        for t, a, b in zip(unique[i:i + batch], h.float().cpu().numpy(), ok.numpy()):
            kept[t] = a[b].astype(np.float16)
    L = max(len(v) for v in kept.values())
    tokens, valid = np.zeros((len(items), L, 1024), np.float16), np.zeros((len(items), L), bool)
    for i, t in enumerate(texts):
        tokens[i, :len(kept[t])], valid[i, :len(kept[t])] = kept[t], True
    return save(folder(dataset), name, tokens=tokens, valid=valid, numbers=np.stack([en.numbers(t) for t in texts])), [[None, 0.0, None, None]] * len(items)


def build(dataset, names, device="cuda"):
    """Compute the stores of `names` that do not exist yet. Returns {source: number of readings}."""
    records, _ = adapters.records_of(dataset)
    where, out = folder(dataset), {}
    source = adapters.NonastredaPayloads(records) if dataset == "nonastreda" else None
    if source is None:
        from .domains import payloads
        source = payloads(dataset, records)
    for name in names:
        index = where / f"{name}.json"
        rows = [r for r in records if r.acquisition.modality == name]
        ids = [r.event_id for r in rows]
        if index.exists():
            out[name] = len(ids)
            continue
        route = ROUTES[name]
        if route == "mantis":
            done, quality = signals_of(dataset, name, ids, device, source.__getitem__)
        elif route == "dinov2":
            done, quality = photos_of(dataset, name, ids, device, lambda e: adapters.open_photo(source[e], dataset))
        else:
            done, quality = texts_of(dataset, name, ids, device, source.__getitem__)
        write_atomic(index, json.dumps(describe(where, dataset, name, ids, route, quality, done, [r.acquisition.payload_digest for r in rows])))
        out[name] = len(ids)
    return out


def regions(x, ok, grid):
    """Mean of the valid patch tokens in each of grid x grid regions. x [n, 256, d], ok [n, 256]."""
    n, _, d = x.shape
    k = 16 // grid
    w = ok.reshape(n, grid, k, grid, k, 1).astype(np.float32)
    s = (x.reshape(n, grid, k, grid, k, d).astype(np.float32) * w).sum((2, 4)) / np.maximum(w.sum((2, 4)), 1)
    return s.reshape(n, grid * grid, d).astype(np.float16), w.sum((2, 4)).reshape(n, -1) > 0


class Store:
    """Model inputs by event ID, read from the stores without copying them. A value is a dict of arrays."""

    def __init__(self, dataset, names=None, verify=False, image_grid=8):
        """image_grid: patch tokens of a photo are averaged to this many per side before the learned pooling; 16 keeps them all."""
        where, self.arrays, self.row, self.quality, self.keys = folder(dataset), {}, {}, {}, {}
        self.image_grid = image_grid
        for index in sorted(where.glob("*.json")):
            d = json.loads(index.read_text(encoding="utf-8"))
            if names is not None and d["name"] not in names:
                continue
            if verify and any(file_digest(where / f) != v for f, v in d["files"].items()):
                raise ContractError(f"feature store {d['name']} differs from its index")
            self.arrays[d["name"]] = {f.removeprefix(d["name"] + "-").removesuffix(".npy"): np.load(where / f, mmap_mode="r") for f in d["files"]}
            self.keys[d["name"]] = d["key"]
            if d["route"] == "dinov2" and image_grid != 16:
                a = self.arrays[d["name"]]
                a["tokens"], a["valid"] = regions(np.asarray(a["tokens"]), np.asarray(a["valid"]), image_grid)
            for i, (e, q) in enumerate(zip(d["ids"], d["quality"])):
                self.row[e], self.quality[e] = (d["name"], i), tuple(q)
        if not self.arrays:
            raise FileNotFoundError(f"no feature store for {dataset}; run the cache stage first")

    def __getitem__(self, event_id):
        name, i = self.row[event_id]
        return {k: v[i] for k, v in self.arrays[name].items()}

    def __contains__(self, event_id):
        return event_id in self.row

    @property
    def digest(self):
        return digest([self.keys, self.image_grid])

    def widths(self):
        """{source: (kind, token width)} for the event encoder."""
        kind = dict(mantis="signal", dinov2="image")
        return {n: (kind.get(ROUTES[n], "text"), a["tokens"].shape[-1]) for n, a in self.arrays.items()}


# recordings and plain measurements beside the frozen features (1.3: compact encoders, geometric band, no network at all)

BAND = dict(rows=36, columns=74, first=4)  # tokens of the right two thirds of a tool photo with the edge on top, as in step 15


@torch.inference_mode()
def band_heights(model, items, payload, device):
    """[photo, 2] height of the worn band in tokens and its logarithm, for the photos of one tool in their order. No wear reading is used.

    Unworn flank is what the tool itself looked like below any wear in its first photos. A photo is compared only with photos up to itself."""
    from PIL import Image

    from wp11_fleet import bands
    rows, columns = BAND["rows"], BAND["columns"]
    mean, sd = (torch.tensor(v, device=device)[:, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    first, depths, out = [], [], []
    for e in items:
        im = Image.fromarray(np.round(payload(e) * 255).astype(np.uint8))
        im = im.crop((im.width // 3, 0, im.width, im.height))  # the left third is mostly beside the cut
        gray = im.convert("L")
        gray = np.asarray(gray if gray.height <= 600 else gray.reduce(2), float)
        x = torch.as_tensor(np.asarray(im.resize((14 * columns, 14 * rows), Image.Resampling.BICUBIC), np.float32) / 255, device=device).permute(2, 0, 1)
        z = en.dino_tokens(model, torch.stack(((x - mean) / sd).chunk(2, dim=2))).reshape(2, rows, columns // 2, -1)
        z, deep = torch.cat(list(z), 1).float().cpu().numpy(), bands.depth(bands.edge_line(gray), rows, columns)
        if len(first) < BAND["first"]:
            first.append(z), depths.append(deep)
        h = adapters.band_height(z, deep, bands.own_flank(np.stack(first), np.stack(depths)))
        out.append((h, np.log(h + bands.OFFSET)))
    return np.array(out, np.float32)


def colours(x):
    """[8] mean and spread of the colours, sharpness and share of saturated pixels of a photo in 0..1."""
    return np.array([*x.mean((0, 1)), *x.std((0, 1)), *en.image_quality(x)], np.float32)


def build_extras(dataset, device="cuda"):
    """Store the plain measurements and the recordings for the compact encoders. Returns {source: number of readings}."""
    records, _ = adapters.records_of(dataset)
    source, where, out = adapters.NonastredaPayloads(records), cache() / "extras" / dataset, {}
    kept, model = Store(dataset), None
    for name, arrays in kept.arrays.items():
        index = where / f"{name}.json"
        rows = [r for r in records if r.acquisition.modality == name]
        ids = [r.event_id for r in rows]
        if ROUTES[name] == "qwen3-embedding" or index.exists():
            continue
        if ROUTES[name] == "mantis":
            axis = np.asarray(arrays["valid"]).reshape(len(ids), -1, 3).any(1)
            raw = np.nan_to_num(np.asarray(arrays["windows"])[:, [2, 5]]) * axis[:, None, :, None]
            done = save(where, name, raw=raw.astype(np.float16), described=np.asarray(arrays["series"]),
                        raw_valid=en.SignalEncoder.seen(torch.as_tensor(np.broadcast_to(axis[:, None, :, None], raw.shape).copy())).numpy())
        else:
            model = model or en.load("dinov2", device)
            photo = lambda e: adapters.open_photo(source[e], dataset)
            pixels, seen, plain = np.zeros((len(ids), 3, 224, 224), np.uint8), [], []
            for i, e in enumerate(ids):
                x = photo(e)
                box, ok = en.letterbox(x)
                pixels[i] = np.round(np.clip(box.numpy() * np.array([0.229, 0.224, 0.225])[:, None, None] + np.array([0.485, 0.456, 0.406])[:, None, None], 0, 1) * 255)
                seen.append(ok.numpy()), plain.append(colours(x))
            if name == "tool_photo":  # its geometry instead of its colours
                plain = [None] * len(ids)
                for a in sorted({r.acquisition.asset.key for r in rows}):
                    mine = [i for i, r in enumerate(rows) if r.acquisition.asset.key == a]
                    mine.sort(key=lambda i: (rows[i].acquisition.origin.end, rows[i].order_key))
                    for i, h in zip(mine, band_heights(model, [ids[i] for i in mine], photo, device)):
                        plain[i] = h
            done = save(where, name, raw=pixels, raw_valid=np.stack(seen), described=np.stack(plain))
        write_atomic(index, json.dumps(dict(name=name, ids=ids, files=done, revision=route_revision(ROUTES[name]), key=digest([done, ids, BAND]))))
        out[name] = len(ids)
    return out


class Extras:
    """A feature store whose items also carry the recording and its plain measurements. Read only."""

    def __init__(self, store, dataset):
        self.store, self.arrays, self.row, self.keys = store, {}, {}, {}
        for index in sorted((cache() / "extras" / dataset).glob("*.json")):
            d = json.loads(index.read_text(encoding="utf-8"))
            self.arrays[d["name"]] = {f.removeprefix(d["name"] + "-").removesuffix(".npy"): np.load(index.parent / f, mmap_mode="r") for f in d["files"]}
            self.keys[d["name"]] = d["key"]
            self.row |= {e: (d["name"], i) for i, e in enumerate(d["ids"])}
        if not self.arrays:
            raise FileNotFoundError(f"no plain measurements stored for {dataset}; run the cache stage")
        self.digest, self.quality, self.image_grid = store.digest, store.quality, store.image_grid

    def __getitem__(self, event_id):
        out = dict(self.store[event_id])
        if event_id in self.row:
            name, i = self.row[event_id]
            out |= {k: v[i] for k, v in self.arrays[name].items()}
        return out

    def __contains__(self, event_id):
        return event_id in self.store

    def widths(self):
        return self.store.widths()
