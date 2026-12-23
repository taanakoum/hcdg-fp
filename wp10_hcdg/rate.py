"""Force as evidence on a tool's wear rate, and a guarded form of the life evidence (step 12, D-089).

    log r = mu + beta force + error

The rate is static in the filter, so multiplying the belief's rate axis by p(force readings | log r) at a forecast equals
a prior that depends on force. Photos and force then inform the same parameter.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import calibration, heads, train
from .dynamics import S_REF, clock, grid


def log_rate(rates, c):
    """Rate nodes as log of the wear expected by the reference exposure, um."""
    return np.log(np.asarray(rates) * clock(S_REF, c))


@lru_cache(maxsize=None)
def targets(fit, c, scope="all passes"):
    """{fit tool: posterior mean of its log rate given its own grades}."""
    process, prior = train.fit_process(fit, c, scope)
    cell = train.KAPPAS.index(process.kappa) * len(train.NOISES) + train.NOISES.index(process.noise)
    x, out = log_rate(grid(c).rate, c), {}
    for t in fit:
        table = train.grade_tables(t, c, scope)[cell]  # [starting wear, rate]
        p = (prior.p[:, :len(table)] * np.exp(table - table.max()).T).sum(axis=1)
        out[t] = float(p @ x / p.sum())
    return out


def _inputs(spec, tool, store=None):
    blocks, valid, *_ = train.head_rows(spec, tool, store)
    return blocks, np.array(train.pass_ends(tool)[1]) / 1000, valid


def _ridge(spec, tools, y, target, store=None):
    """{penalty: (prediction, leverage) of every pass of `target`} from a ridge of y[tool] on the passes of `tools`
    before their endpoints. Exposure is no input: tools that reach a long exposure are the slow ones."""
    x, t, names = [], [], []
    for u in tools:
        blocks, s, valid = _inputs(spec, u)
        use = valid & (s < train._end(spec, u))
        x.append([b[use] for b in blocks])
        t.append(np.full(use.sum(), y[u]))
        names += [u] * int(use.sum())
    x, t, w = [np.concatenate(b) for b in zip(*x)], np.concatenate(t), heads.weights(names)
    inputs = heads.Inputs(x, spec, w)
    z, level = inputs(x), w @ t
    value, vector = np.linalg.eigh(z.T @ (w[:, None] * z))
    value, right = np.maximum(value, 0), vector.T @ (z.T @ (w * (t - level)))
    new = inputs(_inputs(spec, target, store)[0]) @ vector
    return {a: (new @ (right / (value + a)) + level, (new ** 2 / (value + a)).sum(axis=1)) for a in train.LIFE_ALPHAS}


def flat_part(values):
    """(weight, spread in units of the values) of the component for a tool that does not follow the relation."""
    return 1 / (len(values) + 2), 3 * (max(values) - min(values))


@dataclass(frozen=True)
class FittedRate:
    spec: heads.Spec
    fit: tuple
    c: float
    alpha: float
    calibration: calibration.LifeCalibration
    reach: float

    def readings(self, tool, store=None):
        """Prediction, exposure in ks, leverage of every pass, and which passes have a reading in the training range."""
        _, s, valid = _inputs(self.spec, tool, store)
        m, far = _ridge(self.spec, self.fit, targets(self.fit, self.c), tool, store)[self.alpha]
        return m, s, far, valid & (far <= self.reach)

    def loglik(self, m, s, far, rates, robust):
        """Over the rate nodes, given all readings so far."""
        if not len(m):
            return np.zeros(len(rates))
        return _loglik(self.calibration, m, s, far, log_rate(rates, self.c), robust, list(targets(self.fit, self.c).values()))


def _loglik(cal, m, s, far, x, robust, values):
    if not robust:
        return cal.loglik(m, s, x)
    weight, spread = flat_part(values)
    flat = (weight, 1 / (cal.slope * spread)) if robust == "mixed" else None
    return cal.loglik(m, s, x, float(np.mean(far)), flat)


@lru_cache(maxsize=None)
def fit_rate(spec, fit, c):
    """Penalty and calibration from left-out fit tools."""
    y = targets(fit, c)
    rows = {t: (_ridge(spec, tuple(u for u in fit if u != t), y, t), *_inputs(spec, t)[1:]) for t in fit}
    keep = {t: valid & (s < train._end(spec, t)) for t, (_, s, valid) in rows.items()}
    alpha = min(train.LIFE_ALPHAS, key=lambda a: np.mean([np.mean(abs(r[a][0][keep[t]] - y[t])) for t, (r, _, _) in rows.items()]))
    cal = calibration.fit_life([rows[t][0][alpha][0][keep[t]] for t in fit], [rows[t][1][keep[t]] for t in fit], [y[t] for t in fit])
    return FittedRate(spec, fit, c, alpha, cal, max(float(rows[t][0][alpha][1][keep[t]].max()) for t in fit))


@lru_cache(maxsize=None)
def usual_leverage(spec, fit):
    """Mean leverage of the left-out tools on which the calibration's between-tool variance was estimated."""
    life, out = train.fit_life(spec, fit), []
    for t in fit:
        far = train._life_ridge(spec, tuple(u for u in fit if u != t), t)[life.alpha][1]
        out.append(np.mean(far[life.readings(t)[2]]))
    return float(np.nanmean(out))


def life_loglik(life, m, s, far, ends, robust):
    """Likelihood of total life (train.FittedLife). robust: None, the first form; "variance" and "mixed" as in D-089;
    "relative", "flat" and "relative mixed" as in D-096."""
    if robust in ("relative", "flat", "relative mixed"):
        cal, n = life.calibration, len(life.fit)
        if robust != "flat":
            ratio = (1 + (1 + np.mean(far)) / n) / (1 + (1 + usual_leverage(life.spec, life.fit)) / (n - 1))
            cal = replace(cal, between=cal.between * ratio)
        weight, spread = flat_part([train._end(life.spec, t) for t in life.fit])
        return cal.loglik(m, s, ends, 0.0, None if robust == "relative" else (weight, 1 / (cal.slope * spread)))
    return _loglik(life.calibration, m, s, far, ends, robust, [train._end(life.spec, t) for t in life.fit])
