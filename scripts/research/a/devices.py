"""Reading wear from photos of a device that was never seen (E2; addition 26 of the protocol; wp12_research/devices.py).

Devices: the three mountings of the MATWI camera (set 1; sets 2 to 13; sets 14 to 16) and the microscope of Nonastreda. Three features of a photo:

    band      height of the worn band against the tool's own unworn flank; no label is used for it
    layer     the same height by a layer learned from the graded photos of the source devices
    semantic  ridge on the tokens of the whole photo, learned on the source devices, without any reference photo

What the source devices teach is learned without the tool that is read, also inside the source devices (three folds).

    python -B scripts/research/a/devices.py [--common FOLDER] [--features-only]        writes docs/research/a/results/devices.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from wp12_research import devices as dv  # noqa: E402

GROUPS = {"MATWI, mounting 1": ["set1"], "MATWI, mounting 2": [f"set{k}" for k in range(2, 14)], "MATWI, mounting 3": ["set14", "set15", "set16"], "Nonastreda": [f"T{k}" for k in range(1, 11)]}
STEEL = [f"set{k}" for k in range(2, 12)]  # C45 on the second mounting
STAINLESS = ["set12", "set13"]
FLOOR = 5.0  # um, below which a grade has no logarithm worth fitting
FOLDS, ALPHAS, PARTS = 3, np.geomspace(0.1, 1000, 9), 24


def photos(common, dataset):
    """[(tool, name)], graded wear [um], index in the token file and whole-photo tokens of the encoded photos, in the order of the passes."""
    from scripts import extract_patches
    from wp11_fleet import sensors
    kept = np.load(common / f"{dataset}-patches.npy", mmap_mode="r")
    with np.load(common / f"{dataset}-patches-rows.npz") as f:
        rows = list(zip(f["tool"].tolist(), f["name"].astype(str).tolist()))
    with np.load(common / f"{dataset}-series.npz") as f:
        names, tool = f["name"].astype(str), f["tool"]
    with np.load(common / f"{dataset}-photos.npz") as f:
        whole = f["tokens"].astype(np.float32)
    grade, at = sensors.grades(dataset, names)[0], {(t, n): i for i, (t, n) in enumerate(zip(tool.tolist(), names.tolist()))}
    loader = {(j[0], str(j[1])): j[2] for j in extract_patches.photo_files(dataset)}
    out = [(t, n, k, at[t, n]) for k, (t, n) in enumerate(rows) if np.any(kept[k, 0, 0, :4]) and np.isfinite(grade[at[t, n]])]
    out.sort(key=lambda r: r[3])
    return [(t, n) for t, n, *_ in out], np.array([grade[i] for *_, i in out]), np.array([k for *_, k, _ in out]), np.stack([whole[i][[0]].ravel() for *_, i in out]), kept, [loader[t, n] for t, n, *_ in out]


def heights(common, dataset, where):
    """Band heights in tokens of all encoded photos, kept on disk; nan until the first photos of a tool are complete."""
    from scripts import extract_common, extract_patches
    from wp11_fleet import bands
    path = where / f"band-{dataset}.npz"
    if path.exists():
        with np.load(path) as f:
            return f["height"]
    rows, _, index, _, kept, loaders = photos(common, dataset)
    tool, out, n = np.array([t for t, _ in rows]), np.full(len(rows), np.nan), extract_common.FIRST[dataset]
    for t in dict.fromkeys(tool.tolist()):
        i = np.flatnonzero(tool == t)
        deep = np.stack([bands.depth(bands.edge_line(extract_patches.gray(dataset, loaders[j])), *kept.shape[1:3]) for j in i])
        bank = bands.own_flank(np.stack([kept[index[j]] for j in i[:n]]), deep[:n])
        out[i[n - 1:]] = [bands.band_height(np.array(kept[index[j]]), d, bank) for j, d in zip(i[n - 1:], deep[n - 1:])]
        print(dataset, t, len(i), "photos", flush=True)
    where.mkdir(parents=True, exist_ok=True)
    np.savez(path, height=out)
    return out


def ridge(X, y, tool, new):
    """Predictions for `new` from principal parts of X, every tool weighing one; the penalty by leaving tools out."""
    names, i = np.unique(tool, return_inverse=True)
    w = 1 / np.bincount(i)[i] / len(names)
    mean = w @ X
    U, s, V = np.linalg.svd((X - mean) * np.sqrt(w)[:, None], full_matrices=False)
    P = V[:PARTS] / s[:PARTS, None]
    A, B, m = (X - mean) @ P.T, (new - mean) @ P.T, w @ y
    solve = lambda k, a: np.linalg.solve((A[k] * w[k, None]).T @ A[k] + a / 100 * np.eye(len(P)), A[k].T @ (w[k] * (y[k] - m)))
    miss = [sum(np.average((A[i == t] @ solve(i != t, a) + m - y[i == t]) ** 2) for t in range(len(names))) for a in ALPHAS]
    return m + B @ solve(np.ones(len(y), bool), ALPHAS[int(np.argmin(miss))])


def crossed(learn, tool, source, everything):
    """[photo] reading of every photo by something learned from the source tools without the tool itself."""
    out, folds = np.full(len(tool), np.nan), [source[j::FOLDS] for j in range(FOLDS)] if len(source) >= 2 * FOLDS else [[t] for t in source]
    for left in folds:
        i = np.isin(tool, left)
        out[i] = learn(np.isin(tool, [t for t in source if t not in left]), i)
    rest = np.isin(tool, everything) & ~np.isin(tool, source)
    if rest.any():
        out[rest] = learn(np.isin(tool, source), rest)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--common", default="D:/Project14/hcdg-fp/data/common")
    p.add_argument("--features-only", action="store_true")
    a = p.parse_args()
    from p14_common import manifests
    from wp11_fleet import bands
    common, where = Path(a.common), Path(os.environ["P14_STATE"]) / "extracts/devices"
    parts = {d: (photos(common, d), heights(common, d, where)) for d in ("matwi", "nonastreda")}
    if a.features_only:
        return 0
    tool = np.array([t for d in parts for t, _ in parts[d][0][0]])
    data = np.concatenate([np.full(len(parts[d][0][0]), d) for d in parts])
    wear, band = np.concatenate([parts[d][0][1] for d in parts]), np.concatenate([parts[d][1] for d in parts])
    whole, index = np.concatenate([parts[d][0][3] for d in parts]), np.concatenate([parts[d][0][2] for d in parts])
    device = np.array([next((g for g, v in GROUPS.items() if t in v), "") for t in tool])
    ok = np.isfinite(band) & (device != "") & (wear > 0)
    tool, data, wear, band, whole, index, device = (v[ok] for v in (tool, data, wear, band, whole, index, device))
    y = np.log(np.maximum(wear, FLOOR))
    # after (source tools, target tools)
    matwi = [t for g, v in GROUPS.items() if g != "Nonastreda" for t in v]
    cases = {"unseen microscope: Nonastreda": (matwi, GROUPS["Nonastreda"], (0, 1, 2, 4)), "unseen mounting: MATWI 3": ([*GROUPS["MATWI, mounting 1"], *GROUPS["MATWI, mounting 2"], *GROUPS["Nonastreda"]], GROUPS["MATWI, mounting 3"], (0, 1)),
             "unseen mounting: MATWI 2": ([*GROUPS["MATWI, mounting 1"], *GROUPS["MATWI, mounting 3"], *GROUPS["Nonastreda"]], GROUPS["MATWI, mounting 2"], (0, 1, 2, 4)),
             "known mounting, unseen settings: stainless steel": ([*GROUPS["MATWI, mounting 1"], *STEEL], STAINLESS, (0,))}
    out = {}
    for name, (source, target, sizes) in cases.items():
        def layer(fit, new):
            i = np.flatnonzero(fit & (data == "matwi"))  # one shape of token grid; the other device gives none
            m = bands.fit(parts["matwi"][0][4][np.sort(index[i])], wear[i[np.argsort(index[i])]], tool[i[np.argsort(index[i])]], ["matwi"] * len(i), penalty=0.1)
            got = np.zeros(new.sum())
            for d in parts:
                j = data[new] == d
                if j.any():
                    k = index[new][j]
                    got[j] = np.concatenate([m.height(np.asarray(parts[d][0][4][k[b:b + 32]], np.float32)) for b in range(0, len(k), 32)])
            return np.log(got + bands.OFFSET)
        both = [*source, *target]
        features = dict(band=np.log(band + bands.OFFSET), semantic=crossed(lambda f, n: ridge(whole[f], y[f], tool[f], whole[n]), tool, source, both))
        if sum(t.startswith("set") for t in source) >= 6:
            features["layer"] = crossed(layer, tool, [t for t in source if t.startswith("set")], both)
        out[name] = dict(source=source, target=target, photos=int(np.isin(tool, target).sum()), features={})
        for f, x in features.items():
            good = np.isfinite(x) & np.isin(tool, both)
            q = dv.Photos(x[good], y[good], tool[good], device[good], dv.roughness(x, tool)[good])
            rows, laws = dv.study(q, [t for t in source if t in set(q.tool)], target, sizes)
            out[name]["features"][f] = dict(laws=laws, summary=summarise(rows), rows=rows)
            print(name, "|", f, json.dumps(laws["shift and scale"], default=lambda v: round(float(v), 3)), flush=True)
            for r in out[name]["features"][f]["summary"]:
                print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    goal = ROOT / "docs/research/a/results/devices.json"
    manifests.write_atomic(goal, json.dumps(dict(cases=out, code=manifests.code_state(ROOT), written_by="scripts/research/a/devices.py"), indent=1, default=float) + "\n")
    print(goal)
    return 0


def summarise(rows):
    """Per number of references and treatment: tools equal, draws averaged first; gain of `shift and scale` over the treatment, over tools."""
    from p14_common.metrics import paired
    got = {}
    for r in rows:
        got.setdefault((r["references"], r["treatment"]), {}).setdefault(r["tool"], []).append((r["log_density"], r["error"], r["covered"]))
    mean = {k: {t: np.mean(v, 0) for t, v in d.items()} for k, d in got.items()}
    out = []
    for (k, n), d in mean.items():
        row = dict(references=k, treatment=n, tools=len(d), log_density=float(np.mean([v[0] for v in d.values()])), error=float(np.mean([v[1] for v in d.values()])), covered=float(np.mean([v[2] for v in d.values()])))
        best = mean[k, "shift and scale"]
        if n != "shift and scale" and len(d) > 1:
            p = paired({t: -v[0] for t, v in d.items()}, {t: -best[t][0] for t in d})
            row |= dict(gain_of_shift_and_scale=p.improvement, interval=list(p.interval), better=p.improved)
        out.append(row)
    return out


if __name__ == "__main__":
    sys.exit(main())
