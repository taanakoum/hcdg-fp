"""Label-free inputs of the observation heads, one row per pass end of a tool.

A row belongs to the pass whose recording or photos it describes. Values relative to a reference use only the tool's
own earlier or current passes, so every row is fixed once its pass is over. No row contains exposure, pass count, tool
or run identity (handbook I.4: heads must not read the clock).
"""

import warnings
from functools import lru_cache

import numpy as np

from .adapters import source

STORE = source.ROOT / "data/features"
REFERENCE_PASSES = 4  # WP09's reference: the first four passes
# source -> (released with the pass end?, root event names)
SOURCES = {"force": (True, ("force",)), "chip_work": (False, ("chip_photo", "work_photo")),
           "work": (False, ("work_photo",)), "chip": (False, ("chip_photo",)), "photo": (False, ("tool_photo",)),
           "force_abs": (True, ("force",)),  # without the reference-relative columns
           "force_rms": (True, ("force",)),  # log RMS of the three axes
           "force_level": (True, ("force",)),  # their mean, and Fx - Fz
           "force_xy": (True, ("force",)),  # force_abs without anything computed from Fz, which drifts (D-090)
           "force_run": (True, ("force",)),  # force_abs averaged over the last four passes
           "work_photo": (False, ("work_photo",)), "chip_photo": (False, ("chip_photo",)),
           # log clauses: figures parsed from the sentence, and its frozen text embedding
           "log_force": (True, ("force",)), "log_chip": (True, ("chip_photo",)), "log_work": (True, ("work_photo",)),
           "text_force": (True, ("force",)), "text_chip": (True, ("chip_photo",)), "text_work": (True, ("work_photo",))}
FORCE_XY = [*range(16), 24, 27, 30, 31, 33, 34]  # of the 24 axis (x, y, z) and 12 joint descriptors
NUMBERS = {"chip_work": slice(0, 7), "chip": slice(0, 4), "work": slice(4, 7)}


@lru_cache(maxsize=None)
def _stored(name, store=None):
    with np.load((store or STORE) / f"{name}.npz") as f:
        data = {k: f[k] for k in f.files}
    index = {str(e).rsplit("/", 1)[0]: i for i, e in enumerate(data["ids"])}
    if len(index) != len(data["ids"]):
        raise ValueError(f"{name}: two rows describe the same pass")
    return index, data


def relative(x, reference=REFERENCE_PASSES):
    """x minus the median of the available rows among the first `reference`, using no later row."""
    out = np.full_like(x, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns that are missing so far
        for k in range(len(x)):
            out[k] = x[k] - np.nanmedian(x[:min(k + 1, reference)], axis=0)
    return out


def raw(name, passes, store=None):
    """Stored values [pass, feature] of one source; rows without a recording are NaN."""
    file = "photo" if name in NUMBERS else "force" if name.startswith("force") else name.replace("text_", "log_")
    index, data = _stored(file, store)
    if file == "force":
        values = np.concatenate([data["axis"].reshape(len(index), -1), data["joint"]], axis=1)
    elif name in NUMBERS:
        values = data["numbers"][:, NUMBERS[name]]
    elif name.startswith("log_"):
        values = data["numbers"]
    elif name.startswith("text_"):
        values = data["vectors"]
    else:
        values = data["tokens"].reshape(len(index), -1)
    out = np.full((len(passes), values.shape[1]), np.nan)
    for k, p in enumerate(passes):
        if p in index:
            out[k] = values[index[p]]
    return out


def reads(name):
    """Event modalities a source is computed from."""
    if name.startswith(("log_", "text_")):
        return (name.replace("log_", "text_"),)
    return SOURCES[name][1]


def places(sources):
    """{photo modality: [(block, columns)]} of a head's inputs, so one photo can be removed from all of them."""
    out = {}
    for i, (name, _) in enumerate(sources):
        parts = {"chip_photo": slice(0, 4), "work_photo": slice(4, 7)} if name == "chip_work" else \
            {m: slice(None) for m in reads(name)}
        for m, part in parts.items():
            out.setdefault(m, []).append((i, part))
    return out


def rows(name, passes, hidden=(), store=None):
    """(values, valid) for one tool's passes in release order. Passes in `hidden` count as never observed, so
    references are rebuilt without them. store: folder with other values of the same recordings (corrupted ones)."""
    x = raw(name, passes, store)
    x[list(hidden)] = np.nan
    valid = np.isfinite(x).any(axis=1)
    if name == "force_rms":
        x = x[:, 1:24:8]
    elif name == "force_level":
        x = np.column_stack([x[:, 1:24:8].mean(axis=1), x[:, 1] - x[:, 17]])
    elif name == "force_xy":
        x = x[:, FORCE_XY]
    elif name == "force_run":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # columns without any reading so far
            x = np.array([np.nanmean(x[max(0, k - 3):k + 1], axis=0) for k in range(len(x))]).reshape(x.shape)
    if name == "force":  # 24 axis descriptors, the same relative to the reference, 12 cross-axis
        x = np.concatenate([x[:, :24], relative(x[:, :24]), x[:, 24:]], axis=1)
    return x, valid
