"""Operating conditions read from a recording itself, where a data set does not publish them.

A milling cutter turning at f leaves lines at f and at its tooth frequency z f in force and vibration. `rotation` finds that comb. What a recording
cannot tell is not guessed: force grows with the product of depth and feed, so the two are never separated from it.

Everything here uses one recording and its own duration, so nothing about the future or about other assets enters. Validation: scripts/research/b.
"""

from dataclasses import dataclass

import numpy as np

LOW, HIGH = 10.0, 120.0  # Hz of rotation that are searched: 600 to 7,200 rpm
TEETH = (1, 2, 3, 4, 6)


@dataclass(frozen=True)
class Rotation:
    hertz: float
    teeth: int  # strongest multiple among TEETH
    contrast: float  # comb power over the power at shifted positions, in decades; the size of the evidence
    share: float  # agreement: part of the segments whose own best frequency is the same within 1%


def spectrum(x, fs, seconds=8.0):
    """Mean power spectrum over segments [segment, frequency] of a recording [channel, sample], each channel scaled to unit variance."""
    n = min(int(seconds * fs), x.shape[1])
    x = x - x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    x = x[sd[:, 0] > 0] / sd[sd[:, 0] > 0]
    if not len(x):
        raise ValueError("a recording without variation has no rotation line")
    starts = range(0, x.shape[1] - n + 1, n)
    w = np.hanning(n)
    p = np.stack([(np.abs(np.fft.rfft(x[:, s:s + n] * w, axis=1)) ** 2).mean(0) for s in starts])
    return np.fft.rfftfreq(n, 1 / fs), p


def _comb(f, logp, candidates, harmonics):
    """Mean whitened log power at the first multiples of every candidate frequency, below the Nyquist frequency"""
    step = f[1]
    out = np.full(len(candidates), -np.inf)
    for i, c in enumerate(candidates):
        m = np.arange(1, harmonics + 1) * c
        m = m[m < f[-1] - 2 * step]
        k = np.round(m / step).astype(int)
        out[i] = np.maximum.reduce([logp[k - 1], logp[k], logp[k + 1]]).mean() if len(k) else -np.inf
    return out


def rotation(x, fs, harmonics=6):
    """Rotation of the spindle in a recording [channel, sample] of the cut. Raises where the recording is too short to resolve it.

    Whitening divides by the running median over 6 Hz, so broad structure of the process does not count as a line. A candidate that is a whole
    fraction of the real speed collects the real lines and empty places; the mean over its multiples therefore stays lower.
    """
    from scipy.ndimage import median_filter
    f, p = spectrum(x, fs)
    if f[1] > 0.5 or f[-1] < 3 * LOW:
        raise ValueError("too short or too slow a recording")
    width = max(3, int(6 / f[1]) | 1)
    white = lambda q: np.log10(q + 1e-20) - np.log10(median_filter(q, width) + 1e-20)
    candidates = np.arange(LOW, HIGH, f[1] / 2)
    whole = white(p.mean(0))
    score = _comb(f, whole, candidates, harmonics)
    best = candidates[int(np.argmax(score))]
    k = int(round(best / f[1]))
    near = slice(max(k - 2, 1), k + 3)
    hertz = float(np.sum(f[near] * p.mean(0)[near]) / np.sum(p.mean(0)[near]))
    lines = [whole[max(int(round(z * hertz / f[1])) - 1, 0):int(round(z * hertz / f[1])) + 2].max(initial=-np.inf) if z * hertz < f[-1] else -np.inf for z in TEETH]
    own = [candidates[int(np.argmax(_comb(f, white(q), candidates, harmonics)))] for q in p]
    return Rotation(hertz, TEETH[int(np.argmax(lines))], float(score.max() - np.median(score)), float(np.mean(np.abs(np.array(own) / best - 1) < 0.01)))
