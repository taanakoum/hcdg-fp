"""Small observation heads: ridge regression of log wear on standardised features (handbook I.4, I.6).

A head returns a wear proxy in micrometres. It is not a likelihood until calibration.py has seen its errors on tools
it was not fitted on.
"""

from dataclasses import dataclass

import numpy as np

ALPHAS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CLIP = (5.0, 250.0)  # um; proxies outside the graded range carry no more information


@dataclass(frozen=True)
class Spec:
    """sources: ((name, principal components or 0 for all columns), ...). difference: weight of same-unit pairs."""
    name: str
    sources: tuple
    difference: float = 0.0
    structure: str = "single"  # calibration.STRUCTURES
    discount: bool = True  # False: treat consecutive errors as independent (ablation)
    nu: float = 5.0  # degrees of freedom of the error law; a large value is Gaussian
    swap: bool = False  # control: evidence comes from another tool at the same exposure


def weights(tools):
    """Every tool counts the same."""
    names, inverse, n = np.unique(tools, return_inverse=True, return_counts=True)
    return 1.0 / n[inverse] / len(names)


class Components:
    """Principal components of the fit rows; the sample-space solution, since columns outnumber rows."""

    def __init__(self, x, k):
        self.mean = x.mean(axis=0)
        q = x - self.mean
        value, vector = np.linalg.eigh(q @ q.T)
        value, vector = value[::-1][:k], vector[:, ::-1][:, :k]
        self.basis = q.T @ (vector / np.sqrt(np.maximum(value, 1e-9)))

    def __call__(self, x):
        return (x - self.mean) @ self.basis


class Ridge:
    """Fitted for every penalty at once. Missing values count as average and are flagged by a mask column."""

    def __init__(self, blocks, spec, y, tools, pairs=None):
        self.spec, self.parts = spec, []
        w = weights(tools)
        columns = []
        for x, (_, k) in zip(blocks, spec.sources):
            part = Components(x, k) if k else None
            self.parts.append(part)
            columns.append(part(x) if k else np.concatenate([x, np.isfinite(x)], axis=1))
        x = np.concatenate(columns, axis=1)
        self.mean = np.nansum(w[:, None] * x, axis=0) / np.maximum((w[:, None] * np.isfinite(x)).sum(axis=0), 1e-300)
        sd = np.sqrt(np.nansum(w[:, None] * (x - self.mean) ** 2, axis=0))
        self.scale = np.where(sd > 1e-9, 1 / np.maximum(sd, 1e-9), 0.0)  # constant columns are dropped
        z, t = self._scaled(x), np.log(y)
        self.level = w @ t
        gram, cross = (z * w[:, None]).T @ z, (z * w[:, None]).T @ (t - self.level)
        if spec.difference and pairs is not None and len(pairs):
            i, j = pairs.T
            v = weights(tools[i])[:, None] * spec.difference
            gram += ((z[j] - z[i]) * v).T @ (z[j] - z[i])
            cross += ((z[j] - z[i]) * v).T @ (t[j] - t[i])
        self.beta = {a: np.linalg.solve(gram + a * np.eye(len(gram)), cross) for a in ALPHAS}

    def _scaled(self, x):
        return np.nan_to_num((x - self.mean) * self.scale, nan=0.0)

    def predict(self, blocks, alpha):
        x = np.concatenate([p(b) if p else np.concatenate([b, np.isfinite(b)], axis=1)
                            for p, b in zip(self.parts, blocks)], axis=1)
        return np.clip(np.exp(self._scaled(x) @ self.beta[alpha] + self.level), *CLIP)


def same_unit_pairs(tools, units, order, steps=(1, 2)):
    """Index pairs of the same tool and unit that are `steps` observations apart (handbook I.6)."""
    out = []
    for key in sorted({(t, u) for t, u in zip(tools, units) if u is not None}):
        rows = [i for i in np.argsort(order, kind="stable") if (tools[i], units[i]) == key]
        out += [(a, b) for s in steps for a, b in zip(rows, rows[s:])]
    return np.array(out, dtype=int).reshape(-1, 2)
