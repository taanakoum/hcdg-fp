"""Effects of cutting conditions and load on wear, and their use in a dataset that did not show them (D-109, D-110).

Settings are chosen by the experimenter, so the arrow from a setting to load or wear is given; its size is estimated.
A transported effect is an assumption about the target dataset, checked there by forecasts.
"""

from itertools import combinations

import numpy as np
from scipy import stats

SETTINGS = ("depth", "feed", "speed", "steel")  # log2, log2, log2, 0 or 1


def wear_rate(tool):
    """Log of the least-squares slope of wear on exposure up to the endpoint; None with fewer than three readings."""
    t = tool.until_endpoint()
    if len(t.exposure) < 3:
        return None
    s, w = np.array(t.exposure), np.array(t.wear)
    slope = np.polyfit(s, w, 1)[0]
    return float(np.log(max(slope, 1.0 / (s[-1] - s[0]))))  # at least one percent of the limit over the record


def regress(y, columns):
    """Coefficients (without the constant), their covariance, and the residual standard deviation."""
    x = np.column_stack([np.ones(len(y)), *columns])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    e, df = y - x @ beta, len(y) - x.shape[1]
    s2 = float(e @ e / df)
    return beta[1:], (s2 * np.linalg.inv(x.T @ x))[1:, 1:], np.sqrt(s2), df


def permutation_test(y, factors, j):
    """Exact two-sided p of factor j: its two levels are exchanged within the groups formed by the other factors."""
    factors = np.asarray(factors, float)
    others = np.delete(factors, j, axis=1)
    groups = [np.flatnonzero((others == g).all(axis=1)) for g in np.unique(others, axis=0)]
    high = factors[:, j] == factors[:, j].max()
    splits, weights = [], []  # per group: mean difference for every way to choose its high tools
    for g in groups:
        n = int(high[g].sum())
        if not 0 < n < len(g):
            continue
        m = len(g) - n
        actual = tuple(np.flatnonzero(high[g]))
        picks = [actual] + [c for c in combinations(range(len(g)), n) if c != actual]  # the real assignment comes first
        total = y[g].sum()
        up = np.array([y[g[list(c)]].sum() for c in picks])
        splits.append(up / n - (total - up) / m)
        weights.append(n * m / (n + m))
    values = np.zeros(1)
    for d, w in zip(splits, np.array(weights) / np.sum(weights)):
        values = (values[:, None] + w * d).ravel()
    return float(values[0]), float((np.abs(values) >= abs(values[0]) - 1e-12).mean()), len(values)


def average(effects, variances):
    """Random-effects mean over datasets (DerSimonian and Laird) and the variance of the effect in a new dataset."""
    b, v = np.asarray(effects, float), np.asarray(variances, float)
    if len(b) == 1:
        return float(b[0]), float(v[0])
    w = 1 / v
    mean = (w * b).sum() / w.sum()
    q = (w * (b - mean) ** 2).sum()
    between = max(0.0, (q - (len(b) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w = 1 / (v + between)
    return float((w * b).sum() / w.sum()), float(1 / w.sum() + between)


def interval(b, variance, df, level=0.9):
    h = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(variance)
    return [float(b - h), float(b + h)]


def transport(log_life, x, effect, references, i):
    """Log life of tool i from its reference tools, without and with the borrowed effect on the wear rate."""
    base = float(np.mean(log_life[references]))
    return base, base - float((x[i] - x[references].mean(axis=0)) @ np.atleast_1d(effect))
