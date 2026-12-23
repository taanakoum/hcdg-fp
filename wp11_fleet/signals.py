"""Time series of any dataset in one description (handbook 5.1, D-102). Nothing here is fitted.

A recording becomes seven figures for each of four roles, in physical units of time, from the seconds in which the tool
cuts. Datasets differ in sensors, not in roles: load is in-plane force or spindle current, and so on.
"""

import numpy as np
from scipy.signal import fftconvolve, firwin

ROLES = ("load", "thrust", "vibration", "sound")
BANDS = ((0, 50), (50, 100), (100, 200), (200, 400))  # Hz
FEATURES = ("rms", *(f"{a}-{b} Hz" for a, b in BANDS), "kurtosis", "shape")
CLIPPED = 0.05  # share of samples at an extreme that makes a channel unusable
FRAMES, FRAME, COMMON_FS, CUTOFF = 16, 512, 1000.0, 400.0


def seconds(x, fs):
    """[second, sample, channel]"""
    w = int(round(fs))
    n = len(x) // w
    return np.asarray(x[:n * w], float).reshape(n, w, -1)


def cutting(x, fs, level=False):
    """Which seconds belong to the cut: activity above half of its usual high value, averaged over the live channels.
    level: the channels are smoothed levels, so their mean above idle counts instead of their spread."""
    b = seconds(x, fs)
    a = b.mean(axis=1) - b.mean(axis=1).min(axis=0) if level else b.std(axis=1)
    top = np.quantile(a, 0.9, axis=0)
    live = top > 1e-6
    if not live.any():
        return np.ones(len(b), bool)
    cut = (a[:, live] / top[live]).mean(axis=1) > 0.5
    if cut.sum() > 5:  # the first and last second are only partly in the material
        i = np.flatnonzero(cut)
        cut[[i[0], i[-1]]] = False
    return cut if cut.sum() >= 3 else np.ones(len(b), bool)


def usable(x, fs, cut):
    """Per channel: responds to cutting, is larger than the recorder's resolution and does not sit at an extreme."""
    b = seconds(x, fs)
    inside, idle = b[cut].std(axis=1), b[~cut].std(axis=1)
    alive = np.median(inside, axis=0) > (2 * np.median(idle, axis=0) if len(idle) > 2 else 1e-6)
    v = b[cut].reshape(-1, b.shape[2])
    ends = ((v == v.min(axis=0)) | (v == v.max(axis=0))).mean(axis=0)
    step = np.array([np.diff(np.unique(c)).min(initial=np.inf) for c in v.T.astype(np.float32)])
    return alive & (np.median(inside, axis=0) > np.maximum(step, 1e-6)) & (ends <= CLIPPED)


def describe(x, fs, roles, levels=(), ok=None):
    """[role, feature] in logs, NaN where a role is absent or unusable.

    roles: {role: channel columns, whose powers are added}. levels: roles recorded as smoothed levels; their first figure
    is the level above idle for load and the plain level otherwise.
    """
    cut = cutting(x, fs, level=bool(levels))
    ok = usable(x, fs, cut) if ok is None else ok
    b = seconds(x, fs)
    idle = b.mean(axis=1).min(axis=0)
    b = b[cut]
    centred = b - b.mean(axis=1, keepdims=True)
    power = (centred ** 2).mean(axis=1)  # [second, channel]
    w = np.hanning(b.shape[1])[:, None]
    spectrum = 2 * np.abs(np.fft.rfft(centred * w, axis=1)) ** 2 / (b.shape[1] * (w ** 2).sum())
    hz = np.fft.rfftfreq(b.shape[1], 1 / fs)
    out = np.full((len(ROLES), len(FEATURES)), np.nan)
    for role, columns in roles.items():
        c = [k for k in columns if ok[k]]
        if len(c) < len(columns):
            continue
        total, i = power[:, c].sum(axis=1), ROLES.index(role)
        share = power[:, c] / np.maximum(total, 1e-300)[:, None]
        rms = np.sqrt(total) if role not in levels else (b[:, :, c].mean(axis=1) - (idle[c] if role == "load" else 0)).mean(axis=1)
        figures = [rms]
        for lo, hi in BANDS:
            inside = (hz > lo) & (hz <= hi)
            figures.append(np.sqrt(spectrum[:, inside][:, :, c].sum(axis=(1, 2))) if hi <= fs / 2 else np.full(len(b), np.nan))
        figures.append(((centred[:, :, c] ** 4).mean(axis=1) / np.maximum(power[:, c], 1e-300) ** 2 * share).sum(axis=1))
        figures.append((np.abs(centred[:, :, c]).mean(axis=1) / np.sqrt(np.maximum(power[:, c], 1e-300)) * share).sum(axis=1))
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.log(np.median(np.array(figures), axis=1))
        out[i] = np.where(np.isfinite(v), v, np.nan)
    return out


def frames(x, fs):
    """[FRAMES, channel, FRAME] at 1 kHz after a 400 Hz low-pass, spread evenly over the cut. Offsets are removed."""
    cut = np.flatnonzero(cutting(x, fs))
    w = int(round(fs))
    x = np.asarray(x[cut[0] * w:(cut[-1] + 1) * w], float)
    x = x - x.mean(axis=0)
    h = firwin(129, CUTOFF, fs=fs)[:, None]
    x = fftconvolve(x, h, mode="same", axes=0)
    t = np.arange(int(len(x) / fs * COMMON_FS)) / COMMON_FS
    x = np.stack([np.interp(t, np.arange(len(x)) / fs, c) for c in x.T])
    start = np.linspace(0, max(x.shape[1] - FRAME, 0), FRAMES).astype(int)
    return np.stack([x[:, s:s + FRAME] for s in start]).astype(np.float32)


def relative(v, tool, first):
    """Rows minus the median of the first `first` rows of the same tool that carry each column, and whether a row comes
    after those. Rows must be in the order of the passes; earlier rows never depend on later ones once these are over."""
    out, after = np.full(v.shape, np.nan), np.zeros(len(v), bool)
    for t in dict.fromkeys(tool):
        rows = np.flatnonzero(tool == t)
        after[rows[first:]] = True
        x = v[rows]
        has = np.isfinite(x)
        early = has & (np.cumsum(has, axis=0) <= first)
        with np.errstate(all="ignore"):
            base = np.nanmedian(np.where(early, x, np.nan), axis=0) if len(rows) else np.nan
        known = np.cumsum(has, axis=0) >= first  # the reference is complete
        out[rows] = np.where(known, x - base, np.nan)
    return out, after
