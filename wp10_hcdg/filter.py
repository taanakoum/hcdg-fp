"""Forward inference of wear and rate for one tool (handbook section 7)."""

import numpy as np

from .numerics import NumericsError
from .survival import summary


def update(p, loglik):
    """Multiply the belief by one likelihood table (broadcast over [rate, wear]) and renormalise."""
    top = loglik.max()
    q = p * np.exp(loglik - top)
    z = q.sum()
    if not z > 0:
        raise NumericsError("evidence has no support under the current belief")
    return q / z, float(np.log(z) + top)


def run(prior, steps, evidence=None):
    """Beliefs after each step and that step's evidence. evidence: {step index: log likelihood table}."""
    p, out = prior, []
    for k, step in enumerate(steps):
        p = step.forward(p)
        if evidence and k in evidence:
            p, _ = update(p, evidence[k])
        out.append(p)
    return out


def moments(p, g):
    """Mean and SD of wear, median-scale rate, and mass in the top node, for p[rate, wear]."""
    w = p.sum(axis=0)
    mean = float(w @ g.wear)
    lr = p.sum(axis=1) @ np.log(g.rate)
    return dict(wear=mean, wear_sd=float(np.sqrt(max(w @ g.wear ** 2 - mean ** 2, 0))), rate=float(np.exp(lr)),
                overflow=float(w[-1]))


def forecast(prior, steps, exposure_s, table, before=None, after=None, horizons=None):
    """One forecast per pass end, from evidence released by then.

    before: {k: log likelihood} released with pass end k, used by its forecast.
    after:  {k: log likelihood} about the state at pass end k but released after it (photos, inspections), used only
            by later forecasts.
    A likelihood table with three axes carries scenarios of a persistent sensor error in the first; the belief then
    starts with one copy of `prior` per scenario, weighted by the caller.
    """
    p, rows = prior, []
    for k, step in enumerate(steps):
        p = step.forward(p)
        if before and k in before:
            p, _ = update(p, before[k])
        q = p.reshape(-1, *p.shape[-2:]).sum(axis=0)  # forecasts average over sensor-error scenarios
        s = table(q, exposure_s[k], horizons)
        rows.append(dict(survival=s, **summary(horizons, s), **moments(q, table.grid)))
        if after and k in after:
            p, _ = update(p, after[k])
    return rows
