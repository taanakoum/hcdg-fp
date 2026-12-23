"""Compute label-free features of every recording and photo once, checking each source file's checksum.

    .venv/Scripts/python.exe -B -m scripts.extract_features [force|photo|surfaces|log|corrupted]

Writes data/features/{force,photo,log_*}.npz. Every row depends on one recording or photo only (log rows: on the
photos their clause names). Nothing here is scaled, centred or fitted; that happens per split.
"""

import io
import re
import sys
from pathlib import Path

import numpy as np

from wp10_hcdg import contracts
from wp10_hcdg.adapters import hmm, source

OUT = source.ROOT / "data/features"


def events(modality):
    rows = contracts.read(source.ROOT / "data/events/events.parquet", contracts.EVENTS)
    return [r for r in rows if r["modality"] == modality]


def save(name, **arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(name, {k: v.shape for k, v in arrays.items()})


def force():
    """WP02's 24 axis and 12 cross-axis descriptors on the last 8.192 s of each recording."""
    from scipy.io import loadmat
    features, wave_hash = hmm.module("wp02.features").physical_features, hmm.module("wp01.acquire").wave_hash
    stored = loadmat(source.raw_root() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)
    waves = {Path(str(r[0])).stem: r[3] for r in stored["baseDatastore"]}
    ids, axis, joint = [], [], []
    for e in events("force"):
        rid, span = e["payload_ref"].split("#")[1].rstrip("]").split("[")
        start, stop = map(int, span.split(":"))
        x = waves[rid].T
        if wave_hash(x) != e["payload_digest"]:
            raise ValueError(f"{rid} differs from the registered recording")
        x = x[max(start, stop - 8192):stop]
        a, j = features(x, np.arange(len(x)) / 1000, 1000.0)
        ids.append(e["event_id"])
        axis.append(a)
        joint.append(j)
    save("force", ids=np.array(ids), axis=np.stack(axis), joint=np.stack(joint))


def verified(e):
    path = source.raw_root() / e["payload_ref"]
    if source.sha256(path) != e["payload_digest"]:
        raise ValueError(f"{path} differs from the registered photo")
    return path


def encoder(kind):
    """Frozen encoder from the local cache, at the revision and checksums in manifest.json."""
    import json

    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    spec = json.loads((source.ROOT / "manifest.json").read_text(encoding="utf-8"))["encoders"][kind]
    folder = Path(snapshot_download(spec["repo"], revision=spec["revision"], local_files_only=True))
    for name, digest in spec["files"].items():
        if source.sha256(folder / name) != digest:
            raise ValueError(f"{name} of {spec['repo']} differs from manifest.json")
    model = AutoModel.from_pretrained(folder, local_files_only=True).eval()
    return (model, AutoTokenizer.from_pretrained(folder, local_files_only=True)) if kind == "text" else model


def dino(rows, path=verified):
    """DINOv2-S tokens of each photo: class + 8 regions. path: event -> image file."""
    import torch
    from PIL import Image
    torch.set_num_threads(4)
    enc, model, tokens = hmm.module("wp04.encoders"), encoder("image"), []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            batch = []
            for e in rows[i:i + 16]:
                with Image.open(io.BytesIO(path(e).read_bytes())) as im:
                    batch.append(enc.image_transform(im)[0])
            hidden = model(pixel_values=torch.stack(batch)).last_hidden_state
            tokens.append(enc.spatial_pool(hidden).numpy().astype(np.float16))
    return np.concatenate(tokens)


def surfaces():
    """The same tokens for the workpiece and chip photos."""
    for name in ("work_photo", "chip_photo"):
        rows = events(name)
        save(name, ids=np.array([e["event_id"] for e in rows]), tokens=dino(rows))


def photo():
    """Tokens of each tool photo and WP09's 4 chip and 3 workpiece numbers."""
    stats, rows = hmm.module("wp09.maintenance_log").photo_stats, events("tool_photo")
    chip = {e["pass_id"]: verified(e) for e in events("chip_photo")}
    work = {e["pass_id"]: verified(e) for e in events("work_photo")}
    save("photo", ids=np.array([e["event_id"] for e in rows]), tokens=dino(rows),
         numbers=np.stack([stats(chip.get(e["pass_id"]), work.get(e["pass_id"])) for e in rows]))


CLAUSES = {"log_force": "Measured trailing-window force RMS", "log_clock": "Maintenance log: pass",
           "log_chip": "Chips from the previous pass", "log_work": "Workpiece surface after the previous pass"}


CORRUPT_FROM = 10  # passes whose photos stay clean


def corrupted():
    """All photos again, from pass 11 of each tool on at 60% brightness and blurred over 1% of the width.

    Only for the robustness study: written to data/corrupted, which no fit reads.
    """
    import tempfile

    from PIL import Image, ImageEnhance, ImageFilter
    stats, order, seen = hmm.module("wp09.maintenance_log").photo_stats, {}, {}
    ends = [e for e in contracts.read(source.ROOT / "data/events/events.parquet", contracts.EVENTS)
            if e["kind"] == "pass_end"]
    for e in sorted(ends, key=lambda e: e["release_order"]):  # position of each pass within its tool
        order[e["event_id"].rsplit("/", 1)[0]] = seen[e["tool_id"]] = seen.get(e["tool_id"], -1) + 1
    with tempfile.TemporaryDirectory() as folder:
        def path(e):
            if order[e["event_id"].rsplit("/", 1)[0]] < CORRUPT_FROM:
                return verified(e)
            out = Path(folder) / (e["event_id"].replace("/", "_") + ".png")
            if not out.exists():
                with Image.open(verified(e)) as im:
                    dark = ImageEnhance.Brightness(im.convert("RGB")).enhance(0.6)
                    dark.filter(ImageFilter.GaussianBlur(im.width / 100)).save(out)
            return out
        chips, tools = events("chip_photo"), events("tool_photo")
        chip = {e["pass_id"]: path(e) for e in chips}
        work = {e["pass_id"]: path(e) for e in events("work_photo")}
        target = source.ROOT / "data/corrupted"
        target.mkdir(exist_ok=True)
        corrupt_force(target, order)
        np.savez_compressed(target / "photo.npz", ids=np.array([e["event_id"] for e in tools]), tokens=dino(tools, path), numbers=np.stack(
            [stats(chip.get(e["pass_id"]), work.get(e["pass_id"])) for e in tools]))
        np.savez_compressed(target / "chip_photo.npz", ids=np.array([e["event_id"] for e in chips]),
                            tokens=dino(chips, path))


def corrupt_force(target, order):
    """Force with 0.7 of its gain and white noise of 0.3 standard deviations, from pass 11 of each tool on."""
    from scipy.io import loadmat
    features = hmm.module("wp02.features").physical_features
    stored = loadmat(source.raw_root() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)
    waves = {Path(str(r[0])).stem: r[3] for r in stored["baseDatastore"]}
    with np.load(OUT / "force.npz") as f:
        ids, axis, joint = f["ids"], f["axis"].copy(), f["joint"].copy()
    where = {e["event_id"]: e["payload_ref"] for e in events("force")}
    for i, e in enumerate(ids):
        if order[e.rsplit("/", 1)[0]] < CORRUPT_FROM:
            continue
        rid, span = where[e].split("#")[1].rstrip("]").split("[")
        start, stop = map(int, span.split(":"))
        x = waves[rid].T[max(start, stop - 8192):stop]
        x = 0.7 * x + 0.3 * x.std(axis=0) * np.random.default_rng(i).normal(size=x.shape)
        axis[i], joint[i] = features(x, np.arange(len(x)) / 1000, 1000.0)
    np.savez_compressed(target / "force.npz", ids=ids, axis=axis, joint=joint)


def split_log(text):
    """{clause name: sentence} of one WP09 log entry. Every sentence must belong to exactly one clause."""
    starts = sorted((text.index(v), k) for k, v in CLAUSES.items() if v in text)
    out = {k: text[a:b].strip() for (a, k), b in zip(starts, [a for a, _ in starts[1:]] + [len(text)])}
    if starts[0][0] != 0 or " ".join(out.values()) != text.replace(" No chip or workpiece photo logged yet.", ""):
        if "No chip or workpiece photo logged yet." not in text:
            raise ValueError(f"unrecognised log text: {text}")
        out = {k: v.replace(" No chip or workpiece photo logged yet.", "") for k, v in out.items()}
    return out


def numbers(name, clause):
    """The figures a clause states, in fixed order; NaN for 'n/a' or a missing reference, 0 for 'unchanged'."""
    if name == "log_force":
        out = []
        for axis in ("Fx", "Fy", "Fz"):
            m = re.search(axis + r" (?:below (\S+)|from (\S+) to)", clause)
            out.append(np.nan if not m else np.log10(float(m[1] or m[2])) - (1 if m[1] else 0))
        return out
    names = {"log_chip": ("brightness", "dark discolouration", "points", "saturation", "edge density"),
             "log_work": ("texture energy", "grey-level spread", "brightness")}[name]
    out = []
    for label in names:
        pattern = r"\(([+-]\d+) points\)" if label == "points" else re.escape(label) + r" (unchanged|n/a|[+-]?\d+)"
        m = re.search(pattern, clause)
        out.append(np.nan if not m or m[1] == "n/a" else 0.0 if m[1] == "unchanged" else float(m[1]))
    return out


def log():
    """WP09's maintenance-log entries, unchanged, cut into clauses; each is dated at the pass it describes."""
    import torch

    from scripts.build_events import load
    torch.set_num_threads(4)
    logs, report = hmm.module("wp09.maintenance_log"), hmm.module("wp06.multimodal_features").report_text
    with np.load(OUT / "force.npz") as f:
        rms = {e.split("/")[1]: a[:, 1] for e, a in zip(f["ids"], f["axis"])}
    with np.load(OUT / "photo.npz") as f:
        photos = {e.split("/")[1]: v for e, v in zip(f["ids"], f["numbers"])}
    inputs, rows = load()[0], []
    covered = {(e["pass_id"], e["modality"].replace("text_", "log_")): e["covered_pass_ids"][-1]
               for m in ("text_force", "text_clock", "text_chip", "text_work") for e in events(m)}
    for tool in sorted({r["tool"] for r in inputs}, key=source.tool_order):
        own = [r for r in inputs if r["tool"] == tool]
        force_text = {f"{p}/end": report(v) for p, v in rms.items() if p.startswith(f"{tool}R")}
        for key, text in logs.tool_logs(own, force_text, photos).items():
            for name, clause in split_log(text).items():
                rows.append((key.split("/")[0], name, covered[key.split("/")[0], name], clause))
    rows = [r for r in rows if r[1] != "log_clock"]
    model, tokenizer = encoder("text")
    texts = sorted({r[3] for r in rows})
    vectors, enc = {}, hmm.module("wp04.encoders")
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            batch = tokenizer(texts[i:i + 16], padding=True, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            for t, v in zip(texts[i:i + 16], enc.last_valid(hidden, batch["attention_mask"])[:, 0]):
                vectors[t] = v.numpy().astype(np.float16)
    for name in ("log_force", "log_chip", "log_work"):
        mine = [r for r in rows if r[1] == name]
        save(name, ids=np.array([f"nonastreda/{r[2]}/{name}" for r in mine]),
             released=np.array([f"nonastreda/{r[0]}/end" for r in mine]), text=np.array([r[3] for r in mine]),
             numbers=np.array([numbers(name, r[3]) for r in mine]), vectors=np.stack([vectors[r[3]] for r in mine]))


if __name__ == "__main__":
    for name in sys.argv[1:] or ("force", "photo", "surfaces", "log"):
        globals()[name]()
