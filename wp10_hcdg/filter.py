"""Forward inference of wear and rate for one tool (handbook section 7)."""

import numpy as np

from .numerics import NumericsError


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
    """Mean and SD of wear, median-scale rate, and mass in the top node."""
    w = p.sum(axis=0)
    mean = float(w @ g.wear)
    lr = p.sum(axis=1) @ np.log(g.rate)
    return dict(wear=mean, wear_sd=float(np.sqrt(max(w @ g.wear ** 2 - mean ** 2, 0))), rate=float(np.exp(lr)),
                overflow=float(w[-1]))
