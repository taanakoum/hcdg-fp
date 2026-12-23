"""Reading wear from time series, photos and text with the labels of a few tools and of other datasets (D-103).

Inputs are changes since the tool's own first passes, so a head never sees a tool's absolute level. The labels are in
`grades`, apart from the inputs; nothing here uses a label of the tool that is read.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.linalg import eigh

from . import bands, data, signals

COMPONENTS, PCA_ROWS = 12, 25  # rows per tool that define the components
ALPHAS = np.geomspace(0.01, 100, 13)  # in tools: a penalty of 1 weighs as much as one tool
INPUTS = {"series": ("series",), "series + mantis": ("series", "mantis"), "vision": ("vision", "surfaces"),
          "text": ("text", "figures"), "all": ("series", "vision", "surfaces"),
          "all + text": ("series", "vision", "surfaces", "text", "figures"), "exposure": ("exposure",)}
INPUTS["all + look"] = INPUTS["all"]
OWN = {"all + look": ("series level", "look", "surfaces level")}  # absolute inputs, for the new dataset's own part only (D-114)
INPUTS["three"], OWN["three"] = INPUTS["all + text"], OWN["all + look"]  # time series, photos and text in one fit (D-120)
TOKENS = ("mantis", "vision", "text", "look")
GUARD = 0.95  # error of the shared fit relative to the own one, on left-out labelled tools, that lets it be used
LEFT_OUT = ("matwi/set17",)  # two inserts share a recording


@dataclass(frozen=True)
class Rows:
    """All passes of all datasets."""
    dataset: np.ndarray
    tool: np.ndarray
    order: np.ndarray  # position within the tool
    exposure: np.ndarray
    use: np.ndarray  # after the tool's first passes
    plain: dict  # {block: [row, column]}, NaN where missing
    gram: dict  # {token block: inner products of all rows}; missing rows are zero
    has: dict  # {token block: row has it}

    @cached_property
    def number(self):
        """Tools as integers, which compare faster than names."""
        return np.unique(self.tool, return_inverse=True)[1]

    @cached_property
    def number_of(self):
        return dict(zip(self.tool.tolist(), self.number.tolist()))


def relative_tokens(dataset, name, tool, first):
    from scripts.extract_common import OUT, load
    if name not in ("vision", "look") and not (OUT / f"{dataset}-{name}.npz").exists():
        return None  # not extracted yet, or no force: the inputs that use it have nothing
    if name == "text":
        v = load(dataset, "text")["vectors"].astype(np.float32)
    elif dataset == "nasa":
        return None
    elif name == "mantis":  # in-plane force; mean over the cut, which contains the four quarter tokens
        v = load(dataset, "mantis")["tokens"].astype(np.float32)[:, :2].mean(axis=(1, 2))
    else:  # class token, the row of regions along the edge, the row on the flank
        t = load(dataset, "photos")["tokens"].astype(np.float32)
        v = np.concatenate([t[:, 0], t[:, 1:5].mean(axis=1), t[:, 5:].mean(axis=1)], axis=1)
        if name == "look":
            return v
    return signals.relative(v, tool, first)[0].astype(np.float32)


def grades(dataset, names):
    """Graded wear in um per pass, NaN if none, and exposure in the dataset's own unit. For fitting and scoring only."""
    from scripts import extract_common as common
    if dataset == "matwi":
        import csv
        import json
        with open(data.RAW / "matwi/labels.csv", encoding="utf-8-sig") as f:
            rows = sorted((int(r["Set"]), int(float(r["SensorID"] or r["ImageID"])), r["SensorFile"].removeprefix("MATWI/"),
                           r["ImageFile"].removeprefix("MATWI/"), float(r["wear"]) if r["wear"] and "flank_wear" in r["type"] else np.nan)
                          for r in csv.DictReader(f) if r["SensorID"] or r["ImageID"])
        assert [r[:4] for r in rows] == common.matwi_passes()
        samples = {int(k): v["samples"] / 1e6 for k, v in json.loads(data.PASSES.read_text(encoding="utf-8")).items()}
        return np.array([r[4] for r in rows]), np.array([(r[1] + 1) * samples[r[0]] for r in rows])
    if dataset == "nasa":
        get = lambda r, k: float(r[k].squeeze()) if r[k].size else np.nan
        y = np.array([1000 * get(r, "VB") for _, _, r in common.nasa_runs()])
        return np.where(y > 0, y, np.nan), np.array([get(r, "time") for _, _, r in common.nasa_runs()])
    from wp10_hcdg import train
    known = {}
    for tool in dict.fromkeys(n.split("R")[0] for n in names):
        s = train.series(f"nonastreda/{tool}")
        for e, g, x in zip(train.pass_ends(f"nonastreda/{tool}")[0], s["grade"], s["exposure_s"]):
            known[e.split("/")[1]] = (np.nan if g is None else g, x)
    v = np.array([known[n] for n in names], float)
    return v[:, 0], v[:, 1]


@lru_cache(maxsize=1)
def load():
    """(Rows, graded wear in um)"""
    from scripts import extract_common as common
    parts, y = [], []
    for d in common.DATASETS:
        s, first = common.load(d, "series"), common.FIRST[d]
        tool, n = s["tool"], len(s["tool"])
        wear, exposure = grades(d, s["name"])
        change, after = signals.relative(s["values"].reshape(n, -1), tool, first)
        text = common.OUT / f"{d}-text.npz"
        plain = dict(series=change, figures=common.load(d, "text")["numbers"] if text.exists() else np.full((n, 12), np.nan), exposure=np.stack([np.log(np.maximum(exposure, 1e-3)), np.zeros(n)], axis=1))
        plain["surfaces"] = signals.relative(common.load(d, "photos")["surfaces"], tool, first)[0] if d == "nonastreda" else np.full((n, 7), np.nan)
        plain["surfaces level"] = common.load(d, "photos")["surfaces"] if d == "nonastreda" else np.full((n, 7), np.nan)
        plain["series level"] = s["values"].reshape(n, -1)
        order = np.concatenate([np.arange((tool == t).sum()) for t in dict.fromkeys(tool)])
        parts.append((np.full(n, d), np.char.add(d + "/", tool), order, exposure, after, plain, {k: relative_tokens(d, k, tool, first) for k in TOKENS}))
        y.append(wear)
    dataset, tool, order, exposure, use = (np.concatenate([p[i] for p in parts]) for i in range(5))
    plain = {k: np.concatenate([p[5][k] for p in parts]) for k in parts[0][5]}
    plain["exposure"][:, 1] = plain["exposure"][:, 0] ** 2
    gram, has = {}, {}
    for k in TOKENS:
        width = next((p[6][k].shape[1] for p in parts if p[6][k] is not None), 1)
        x = np.concatenate([np.full((len(p[0]), width), np.nan, np.float32) if p[6][k] is None else p[6][k] for p in parts])
        has[k] = np.isfinite(x).all(axis=1)
        x = np.where(has[k][:, None], x, 0)
        gram[k] = x @ x.T
    return Rows(dataset, tool, order, exposure, use & ~np.isin(tool, LEFT_OUT), plain, gram, has), np.concatenate(y)


_KNOWN = {}  # components already computed: several input sets and arms share the same training rows


def components(rows, block, train):
    """The first components of a token block, fitted on evenly spaced rows of the training tools, for all rows."""
    key = (id(rows), block, train.tobytes())
    if key not in _KNOWN:
        if len(_KNOWN) > 200:
            _KNOWN.clear()
        _KNOWN[key] = _components(rows, block, train)
    return _KNOWN[key]


def _components(rows, block, train):
    pick, w = [], []
    for t in dict.fromkeys(rows.number[train].tolist()):
        i = train[(rows.number[train] == t) & rows.has[block][train]]
        if len(i):
            i = i[np.unique(np.linspace(0, len(i) - 1, PCA_ROWS).astype(int))]
            pick.append(i)
            w.append(np.full(len(i), len(i) ** -0.5))
    if not pick:
        return np.zeros((len(rows.tool), 0))
    pick, w = np.concatenate(pick), np.concatenate(w)
    k = min(COMPONENTS, len(pick))
    products = rows.gram[block][pick].astype(float)  # symmetric, so rows serve as columns
    value, vector = eigh(products[:, pick] * np.outer(w, w), subset_by_index=(len(pick) - k, len(pick) - 1))
    good = value > 1e-6 * value.max()
    return products.T @ (w[:, None] * vector[:, good] / np.sqrt(value[good]))


def design(rows, blocks, train):
    """Columns for all rows, standardised on the training rows; a missing part is zero and has a mask column."""
    parts = []
    for block in blocks:
        if block in TOKENS:
            parts.append(np.where(rows.has[block][:, None], components(rows, block, train), np.nan))
        else:
            parts.append(rows.plain[block])
    x = np.concatenate(parts, axis=1)
    ok = np.isfinite(x)
    seen = ok[train].any(axis=0)
    x, patterns = x[:, seen], {c.tobytes(): c for c in ok.T[seen]}  # one mask column per pattern that occurs
    mask = np.array([patterns[c] for c in sorted(patterns)], float).reshape(len(patterns), len(ok)).T
    w = tool_weights(rows.number[train])[:, None]
    have = np.isfinite(x[train])
    total = np.maximum((w * have).sum(axis=0), 1e-12)
    mean = np.nansum(w * x[train], axis=0) / total
    sd = np.sqrt(np.nansum(w * (x[train] - mean) ** 2, axis=0) / total)
    z = np.nan_to_num((x - mean) / np.where(sd > 1e-9, sd, np.inf))
    m = mask - (w * mask[train]).sum(axis=0) / w.sum()
    return np.concatenate([np.clip(z, -8, 8), m[:, np.abs(m[train]).max(axis=0) > 1e-9]], axis=1)


def tool_weights(tools):
    """Every tool weighs one."""
    _, inverse, n = np.unique(tools, return_inverse=True, return_counts=True)
    return 1.0 / n[inverse]


def fit_predict(rows, y, inputs, train, target=None, shared_alpha=None, start=None):
    """Predicted log wear of all rows, [penalty, row].

    target: dataset with a level of its own. shared_alpha: also give it a correction of the weights; then this is the
    penalty of the common weights and ALPHAS are the penalties of the correction (D-108). start: log wear of all rows known
    beforehand, for example measured in the photo; the inputs then only correct it.
    """
    z, t = design(rows, INPUTS[inputs], train), (rows.dataset == target).astype(float)
    own, mine = t[train].min() < t[train].max(), train[t[train] > 0]
    extra = np.zeros((len(z), 0))
    if inputs in OWN and len(mine):
        extra = design(rows, OWN[inputs], mine) * t[:, None]
    f = np.stack([np.ones(len(z)), t], axis=1) if own else np.ones((len(z), 1))
    start = np.zeros(len(z)) if start is None else start
    w, log = tool_weights(rows.number[train]), np.log(y[train]) - start[train]
    correct = own and shared_alpha is not None
    columns = np.concatenate([z / np.sqrt(shared_alpha), z * t[:, None], extra], axis=1) if correct else np.concatenate([z, extra], axis=1)
    # levels carry no penalty: remove them from the columns and from the target first
    fw = f[train] * w[:, None]
    level = np.linalg.solve(fw.T @ f[train], np.concatenate([fw.T @ columns[train], (fw.T @ log)[:, None]], axis=1))
    a, b = columns - f @ level[:, :-1], log - f[train] @ level[:, -1]
    gram, cross = (a[train] * w[:, None]).T @ a[train], (a[train] * w[:, None]).T @ b
    if correct:
        beta = np.stack([np.linalg.solve(gram + np.diag(np.where(np.arange(len(gram)) < z.shape[1], 1.0, q)), cross) for q in ALPHAS], axis=1)
    else:
        value, vector = np.linalg.eigh(gram)
        beta = vector @ ((vector.T @ cross)[:, None] / (np.maximum(value, 0)[:, None] + ALPHAS))
    return (a @ beta + (f @ level[:, -1] + start)[:, None]).T


@dataclass(frozen=True)
class Reader:
    """A fitted way of reading wear: predictions for all rows, and out-of-fold ones for the labelled target tools."""
    log_wear: np.ndarray
    left_out: np.ndarray  # NaN except for the labelled target tools
    alpha: float


def labelled(rows, y, tools):
    return np.flatnonzero(rows.use & np.isfinite(y) & np.isin(rows.number, [rows.number_of[t] for t in tools]))


def error_by_tool(rows, y, log_wear, i):
    e, number = np.abs(log_wear[..., i] - np.log(y[i])), rows.number[i]
    return np.stack([e[..., number == t].mean(axis=-1) for t in np.unique(number)], axis=-1)


def read(rows, y, inputs, arm, target, tools, sources, source_alpha=None):
    """arm: own, zero, pooled, shared or guarded. tools: labelled tools of the target dataset. sources: tools of the others.
    source_alpha: penalty chosen on the sources; used by zero and as the penalty of the common weights in shared."""
    if arm == "guarded":
        own = read(rows, y, inputs, "own", target, tools, sources)
        if len(tools) < 2:
            return own
        shared, i = read(rows, y, inputs, "shared", target, tools, sources, source_alpha), labelled(rows, y, tools)
        ours, theirs = (error_by_tool(rows, y, r.left_out, i).mean() for r in (own, shared))
        return shared if theirs <= GUARD * ours else own
    use = dict(own=tools, zero=sources, pooled=(*sources, *tools), shared=(*sources, *tools))[arm]
    fit = lambda train: fit_predict(rows, y, inputs, train, target, source_alpha if arm == "shared" else None)
    whole = fit(labelled(rows, y, use))
    left = np.full(whole.shape, np.nan)
    if arm != "zero" and len(tools) > 1:
        for t in tools:
            i = rows.tool == t
            left[:, i] = fit(labelled(rows, y, [u for u in use if u != t]))[:, i]
        k = int(error_by_tool(rows, y, left, labelled(rows, y, tools)).mean(axis=1).argmin())
    else:
        k = int(np.abs(ALPHAS - (source_alpha if arm in ("zero", "pooled") else 1.0)).argmin())
    return Reader(whole[k], left[k], float(ALPHAS[k]))


def photo_reading(rows, y, height, layer=None):
    """How log wear is read from photos alone, as a function of the labelled tools (D-123).

    height: band height in tokens for all rows, measured without labels, NaN without a photo. layer: function that gives the log
    readings of the learned layer for the same tools. The last reading before a pass without photo is carried forward.
    """
    def reading(names):
        i = labelled(rows, y, names)
        i = i[np.isfinite(height[i])]
        level, slope = bands.calibrate(height[i], y[i], rows.number[i])
        v = level + slope * np.log(height + bands.OFFSET)
        v = carried_forward(rows, bands.together(v, v if layer is None else layer(names), rows.number, rows.order))
        return np.where(np.isfinite(v), v, np.average(np.log(y[i]), weights=tool_weights(rows.number[i])))
    return reading


def read_measured(rows, y, inputs, reading, tools):
    """Wear measured in the photo and corrected by all other inputs. reading: see photo_reading.

    Returns (measured alone, corrected), both Readers; everything is fitted again for each left-out tool, the reading of the photos included.
    """
    def fit(names):
        start = reading(names)
        return start, fit_predict(rows, y, inputs, labelled(rows, y, names), start=start)
    alone, whole = fit(tools)
    left_alone, left = np.full(alone.shape, np.nan), np.full(whole.shape, np.nan)
    k = len(ALPHAS) - 1  # one tool cannot say what the correction is worth
    if len(tools) > 1:
        for t in tools:
            i = rows.tool == t
            a, b = fit([u for u in tools if u != t])
            left_alone[i], left[:, i] = a[i], b[:, i]
        k = int(error_by_tool(rows, y, left, labelled(rows, y, tools)).mean(axis=1).argmin())
    return Reader(alone, left_alone, np.inf), Reader(whole[k], left[k], float(ALPHAS[k]))


def carried_forward(rows, value):
    """The last known value of the same tool."""
    out = np.array(value, float)
    for t in np.unique(rows.number):
        i = np.flatnonzero(rows.number == t)
        i = i[np.argsort(rows.order[i], kind="stable")]
        at = np.maximum.accumulate(np.where(np.isfinite(out[i]), np.arange(len(i)), -1))
        out[i] = np.where(at >= 0, out[i][at.clip(0)], np.nan)
    return out


def choose_source_alpha(rows, y, inputs, sources):
    """Penalty by leaving out one source tool at a time; no tool of the target dataset is involved."""
    e = []
    for t in sources:
        p = fit_predict(rows, y, inputs, labelled(rows, y, [u for u in sources if u != t]))
        i = labelled(rows, y, [t])
        if len(i):
            e.append(np.abs(p[:, i] - np.log(y[i])).mean(axis=1))
    return float(ALPHAS[np.mean(e, axis=0).argmin()])
