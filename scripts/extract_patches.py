"""Dense DINOv2-S tokens of the worn edge, for measuring the wear band in the photo (D-121).

    .venv/Scripts/python.exe -B -m scripts.extract_patches [matwi|nonastreda ...]

Writes data/common/<dataset>-patches.npy [photo, row, column, 384] and <dataset>-patches-rows.npz. The edge is on top in both datasets and
one token covers the same number of camera pixels in every photo of a dataset, so a height in tokens is a height in um up to one constant.
"""

import io
import sys

import numpy as np

from scripts import extract_common as common
from wp11_fleet import sensors

DEVELOPMENT = (2, 5, 8, 10, 12, 16)  # MATWI sets whose photos were looked at while the method was designed
SHAPE = dict(matwi=(28, 42), nonastreda=(36, 74))  # tokens: rows, columns
TILES = dict(matwi=1, nonastreda=2)
PER_TOOL = dict(matwi=40, nonastreda=20)  # evenly spaced photos that are encoded, besides those of the first passes; the others stay zero
MEAN, SD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def photo_files(dataset):
    """[(tool, pass name, loader)] of all photos; for MATWI those of passes with a flank wear grade (the others show adhesion)."""
    if dataset == "matwi":
        out = [(f"set{k}", str(n), common.RAW / "matwi/crops" / f"Set{k}" / p.rsplit("/", 1)[1]) for k, n, _, p in common.matwi_passes() if p]
        graded = {(f"set{k}", str(n)) for (k, n, _, _), g in zip(common.matwi_passes(), sensors.grades("matwi", None)[0]) if np.isfinite(g)}
        return sorted([v for v in out if v[:2] in graded], key=lambda v: int(v[0][3:]) not in DEVELOPMENT)  # stable: those sets first
    return [(p.split("/")[1].split("R")[0], p.split("/")[1], e["tool_photo"]) for p, e in common.nonastreda_passes() if e.get("tool_photo")]


def picture(dataset, item):
    """The region that is encoded, edge on top."""
    from PIL import Image

    from scripts.extract_features import verified
    with Image.open(item if dataset == "matwi" else io.BytesIO(verified(item).read_bytes())) as im:
        im = im.convert("RGB")
        if dataset == "nonastreda":
            im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            im = im.crop((im.width // 3, 0, im.width, im.height))  # the left third is mostly beside the cut
        return im


def gray(dataset, item):
    """[height, width], at most 600 pixels high."""
    im = picture(dataset, item).convert("L")
    return np.asarray(im if im.height <= 600 else im.reduce(2), float)


def pixels(dataset, item):
    """[3, height, width], normalised."""
    from PIL import Image
    rows, columns = SHAPE[dataset]
    x = np.asarray(picture(dataset, item).resize((14 * columns, 14 * rows), Image.Resampling.BICUBIC), np.float32) / 255
    return ((x - MEAN) / SD).transpose(2, 0, 1)


def chosen(tools, dataset="matwi"):
    """Index of the photos to encode, in order: a tool's first photos are its reference, so they are always there."""
    out = []
    for t in dict.fromkeys(tools):
        i = np.flatnonzero(np.asarray(tools) == t)
        out.extend(i[np.union1d(np.arange(common.FIRST[dataset]), np.linspace(0, len(i) - 1, min(PER_TOOL[dataset], len(i))).astype(int))])
    return out


def main(dataset):
    import torch

    from scripts.extract_features import encoder
    torch.set_num_threads(3)
    model, jobs, (rows, columns), tiles = encoder("image"), photo_files(dataset), SHAPE[dataset], TILES[dataset]
    np.savez(common.OUT / f"{dataset}-patches-rows.npz", tool=[j[0] for j in jobs], name=[j[1] for j in jobs])
    path, shape = common.OUT / f"{dataset}-patches.npy", (len(jobs), rows, columns, 384)
    if path.exists() and np.load(path, mmap_mode="r").shape == shape:
        out = np.lib.format.open_memmap(path, "r+")  # go on where an earlier run stopped
    else:
        out = np.lib.format.open_memmap(path, "w+", np.float16, shape)
    todo = [i for i in chosen([j[0] for j in jobs], dataset) if not out[i, 0, 0].any()]
    with torch.inference_mode():
        for n, i in enumerate(todo):
            x = torch.from_numpy(pixels(dataset, jobs[i][2]))
            z = model(pixel_values=torch.stack(x.chunk(tiles, dim=2))).last_hidden_state[:, 1:]
            out[i] = np.concatenate(z.reshape(tiles, rows, columns // tiles, 384).numpy(), axis=1)
            if n % 40 == 0:
                out.flush()
                print(dataset, n, len(todo), flush=True)
    out.flush()


if __name__ == "__main__":
    for d in sys.argv[1:] or SHAPE:
        main(d)
