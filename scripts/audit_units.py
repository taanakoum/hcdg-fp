"""What does B in T#R#B# mean? Tests of the competing readings in handbook I.1.

  photos   Is a photo more like the same B one run later than like other B's? Null: B labels shuffled within runs.
           Control: the same contrast between different tools. A camera position tied to B would show up there too.
  wear     Do offsets between B's persist within a tool, and are they shared across tools?
  models   Leave-one-run-out error of a tool's wear curve with no unit term, unit offsets, or unit offsets + slopes.
  force    Which B's share a recording, and how long are the distinct recordings?

Uses wear readings of all tools, so later comparisons of unit settings on these data are exploratory.

    .venv/Scripts/python.exe -B -m scripts.audit_units
"""

import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from wp10_hcdg.adapters import outcomes, source

OUT = source.ROOT / "docs/hcdg/audits/units.json"
PERMUTATIONS = 2000
WORKERS = 4
H, W = 64, 256


def texture(args):
    """Unit-norm, high-pass grey image. For tool photos: the flank face above the cutting edge."""
    kind, rid, ext = args
    with Image.open(source.raw_root() / kind / f"{rid}.{ext}") as im:
        if ext == "jpg":
            im.draft("L", (2 * W, 2 * H))
        im = im.convert("L")
        if kind == "tool":
            im = im.crop((0, 0, im.width, int(0.62 * im.height)))
        im = im.resize((W, H))
        low = im.resize((W // 10, H // 10)).resize((W, H))
    x = np.asarray(im, float) - np.asarray(low, float)
    x -= x.mean()
    return x / np.linalg.norm(x)


def similarity(fa, fb):
    """Best correlation over small shifts, from FFTs."""
    c = np.fft.irfft2(fa * np.conj(fb), (H, W))
    return max(c[:5, :21].max(), c[-4:, :21].max(), c[:5, -20:].max(), c[-4:, -20:].max())


def same_unit_contrast(blocks, rng):
    """blocks: 4x4 similarity matrices (rows and columns are B). Mean diagonal minus mean off-diagonal, with a
    permutation p value from shuffling B in one member of each pair."""
    S = np.stack(blocks)
    total = S.sum((1, 2))
    def stat(diag):
        return float((diag / 4 - (total - diag) / 12).mean())
    observed = stat(np.trace(S, axis1=1, axis2=2))
    k = np.arange(len(S))[:, None]
    null = np.array([stat(S[k, np.arange(4), rng.permuted(np.tile(np.arange(4), (len(S), 1)), axis=1)].sum(1))
                     for _ in range(PERMUTATIONS)])
    return observed, float((1 + (null >= observed).sum()) / (1 + PERMUTATIONS))


def photo_tests(runs, pool):
    ids = [(u, r, b) for u, rs in runs.items() for r in rs for b in range(1, 5)]
    out = {}
    for kind, ext in (("tool", "jpg"), ("chip", "jpg"), ("work", "png")):
        images = pool.map(texture, [(kind, f"{u}R{r}B{b}", ext) for u, r, b in ids], chunksize=16)
        F = {i: np.fft.rfft2(x) for i, x in zip(ids, images)}
        rng = np.random.default_rng(20261222)
        def block(u, r, v, s):
            return np.array([[similarity(F[u, r, a], F[v, s, b]) for b in range(1, 5)] for a in range(1, 5)])
        within = {u: [block(u, r, u, r + 1) for r in rs if r + 1 in rs] for u, rs in runs.items()}
        tools = list(runs)
        across = [block(u, r, v, r) for i, u in enumerate(tools) for v in tools[i + 1:] for r in runs[u][::3]
                  if r in runs[v]]
        per_tool = {u: same_unit_contrast(b, rng)[0] for u, b in within.items()}
        w = same_unit_contrast([m for b in within.values() for m in b], rng)
        a = same_unit_contrast(across, rng)
        out[kind] = dict(next_run_contrast=w[0], next_run_p=w[1], tools_positive=sum(v > 0 for v in per_tool.values()),
                         per_tool=per_tool, different_tools_contrast=a[0], different_tools_p=a[1])
    return out


def wear_grid(rows):
    """Wear and exposure as (runs, 4) arrays, complete runs only."""
    g = defaultdict(dict)
    for x in rows:
        _, r, b = source.parse_pass(x["event_id"])
        g[r][b] = (x["wear_um"], x["tau_s"])
    a = np.array([[g[r][b] for b in range(1, 5)] for r in sorted(g) if len(g[r]) == 4])
    return a[..., 0], a[..., 1]


def persistence(Y):
    D = Y - Y.mean(1, keepdims=True)
    return float(np.corrcoef(D[::2].mean(0), D[1::2].mean(0))[0, 1])


def leave_run_out(Y, T, terms):
    """RMSE of wear in held-out runs. Every model has the curve a + b s + c s^1.5; `terms` adds unit effects."""
    n = len(Y)
    unit, s = np.tile(np.eye(4), (n, 1)), T.ravel() / 1000
    X = [np.ones_like(s)[:, None] if terms == "none" else unit, s[:, None], s[:, None] ** 1.5]
    if terms == "offset+slope":
        X.append((unit * s[:, None])[:, 1:])
    X, y, run = np.hstack(X), Y.ravel(), np.repeat(np.arange(n), 4)
    err = np.empty_like(y)
    for r in range(n):
        test = run == r
        err[test] = y[test] - X[test] @ np.linalg.lstsq(X[~test], y[~test], rcond=None)[0]
    return float(np.sqrt(np.mean(err ** 2)))


def wear_tests(wear):
    rng = np.random.default_rng(20261222)
    grids = {u: wear_grid(rows) for u, rows in wear.items()}
    offsets = np.array([(Y - Y.mean(1, keepdims=True)).mean(0) for Y, _ in grids.values()])
    corr = {u: persistence(Y) for u, (Y, _) in grids.items()}
    mean = np.mean(list(corr.values()))
    null = [np.mean([persistence(rng.permuted(Y, axis=1)) for Y, _ in grids.values()]) for _ in range(PERMUTATIONS)]
    growth = np.array([np.diff(Y, axis=0).mean() for Y, _ in grids.values()])
    step = np.array([(Y[:, 3] - Y[:, 0]).mean() for Y, _ in grids.values()])
    pick = rng.integers(0, len(growth), (PERMUTATIONS, len(growth)))
    ratio = step[pick].mean(1) / growth[pick].mean(1)
    models = {m: {u: leave_run_out(Y, T, m) for u, (Y, T) in grids.items()} for m in ("none", "offset", "offset+slope")}
    return dict(offsets_um={u: o.round(3).tolist() for u, o in zip(grids, offsets)},
                fleet_mean_offset_um=offsets.mean(0).tolist(), between_tool_sd_um=offsets.std(0, ddof=1).tolist(),
                odd_even_correlation=corr, odd_even_mean=float(mean),
                odd_even_p=float((1 + sum(x >= mean for x in null)) / (1 + PERMUTATIONS)),
                b4_minus_b1_over_run_growth=float(step.mean() / growth.mean()),
                b4_minus_b1_over_run_growth_ci95=np.quantile(ratio, [0.025, 0.975]).tolist(),
                leave_run_out_rmse_um={m: dict(mean=float(np.mean(list(v.values()))), per_tool=v)
                                       for m, v in models.items()})


def force_tests():
    index = source.release_file("native-source-index.json")
    groups = defaultdict(list)
    for r in index:
        groups[r["hash"]].append(r)
    shared, cross_run = Counter(), 0
    for g in groups.values():
        if len(g) > 1:
            cross_run += len({(r["tool"], r["run"]) for r in g}) > 1
            shared["=".join(f"B{b}" for b in sorted(r["block"] for r in g))] += 1
    runs = defaultdict(set)
    for r in index:
        runs[r["tool"], r["run"]].add(r["hash"])
    once = [r["duration_s"] for g in groups.values() for r in g[:1]]
    return dict(passes=len(index), runs=len(runs), distinct_recordings=len(groups), shared_within_run=dict(shared),
                shared_across_runs=cross_run,
                distinct_recordings_per_run={str(k): v for k, v in sorted(Counter(map(len, runs.values())).items())},
                distinct_duration_s=dict(median=float(np.median(once)), min=min(once), max=max(once)))


def main():
    wear = outcomes.wear()
    runs = {u: sorted({source.parse_pass(x["event_id"])[1] for x in rows}) for u, rows in wear.items()}
    with ProcessPoolExecutor(WORKERS) as pool:
        result = dict(photos=photo_tests(runs, pool), wear=wear_tests(wear), force=force_tests())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
