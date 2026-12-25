"""Pairs of readings from different tools at the same damage (V3.1, B4 and 3.2). Training tools only."""

import numpy as np
import torch

from p14_common.contracts import ContractError

EXPLORATORY = (5.0, 10.0, 20.0)  # um; 10 is the reference


def tolerance(resolution=None, repeatability=None):
    """(um, basis). The larger of the documented resolution and two standard deviations of repeated readings; without either the exploratory 10."""
    known = [v for v in (resolution, None if repeatability is None else 2 * repeatability) if v is not None]
    return (max(known), "measured") if known else (EXPLORATORY[1], "exploratory")


def close_probability(y, sigma, tol):
    """P(|true difference| < tol) under independent normal reading errors, [n, n]."""
    from scipy.stats import norm
    d = np.asarray(y, float)[:, None] - np.asarray(y, float)[None]
    s = np.sqrt(np.asarray(sigma, float)[:, None] ** 2 + np.asarray(sigma, float)[None] ** 2) if np.ndim(sigma) else np.full(d.shape, np.sqrt(2) * sigma)
    if (s <= 0).all():
        return (np.abs(d) <= tol).astype(float)
    return norm.cdf((tol - d) / s) - norm.cdf((-tol - d) / s)


def affinity(y, tool, statistic, context, sigma, tol, exposure=None, band=None, allowed=None):
    """(positive weights, negatives, ambiguous) as [n, n].

    Positives: other tool, same wear statistic, same settings, weight = probability that the wear differs by less than `tol`; pairs below 0.5
    are no positives. Negatives: other tool, difference surely beyond twice the tolerance. What lies between is ambiguous and used as neither.
    exposure, band: also ask for a similar age in ks, for the comparisons at matched age.
    """
    tool, statistic, context = (np.asarray(v) for v in (tool, statistic, context))
    if allowed is not None and not set(tool) <= set(allowed):
        raise ContractError("a match may only join training tools")
    p = close_probability(y, sigma, tol)
    other = tool[:, None] != tool[None]
    fair = (statistic[:, None] == statistic[None]) & (context[:, None] == context[None])
    if band is not None:
        fair = fair & (np.abs(np.asarray(exposure)[:, None] - np.asarray(exposure)[None]) <= band)
    far = close_probability(y, sigma, 2 * tol) < 0.05
    pos = np.where(other & fair & (p >= 0.5), p, 0.0)
    neg = other & fair & far
    return pos, neg, other & fair & (pos == 0) & ~far


def contrastive(d, pos, neg, tool, tau=0.1):
    """Supervised contrastive loss of unit-length damage vectors with soft positives; anchors without a partner are left out.

    Tools count equally. The sum below the line runs over positives and sure negatives only.
    """
    d = torch.nn.functional.normalize(d, dim=-1)
    use = (pos > 0) | neg
    keep = (pos.sum(1) > 0) & (neg.sum(1) > 0)
    if not bool(keep.any()):
        return d.sum() * 0, 0
    lp = torch.log_softmax((d @ d.T / tau).masked_fill(~use, -torch.inf), dim=1)
    each = -(torch.where(pos > 0, lp, torch.zeros_like(lp)) * pos).sum(1) / pos.sum(1).clamp_min(1e-12)
    names = torch.unique(tool[keep])
    return torch.stack([each[keep & (tool == t)].mean() for t in names]).mean(), int(keep.sum())


def ranking(rate, residual, sd, pos, tool, scale):
    """Logistic loss on pairs at matched damage whose later progression differs beyond the reading error. rate, residual [n]."""
    diff, spread = residual[:, None] - residual[None], torch.sqrt(sd[:, None] ** 2 + sd[None] ** 2)
    use = (pos > 0) & (diff.abs() > 1.96 * spread) & torch.isfinite(diff)
    i, j = torch.nonzero(use & (torch.arange(len(rate), device=rate.device)[:, None] < torch.arange(len(rate), device=rate.device)[None]), as_tuple=True)
    if not len(i):
        return rate.sum() * 0, 0
    each = torch.nn.functional.softplus(-torch.sign(diff[i, j]) * (rate[i] - rate[j]) / scale)
    # every pair of tools counts once, however many overlapping windows it has
    pair = torch.minimum(tool[i], tool[j]) * 1000 + torch.maximum(tool[i], tool[j])
    names = torch.unique(pair)
    return torch.stack([each[pair == p].mean() for p in names]).mean(), len(i)


def report(y, tool, pos, neg, ambiguous, edges=(0, 40, 80, 120, 1e9)):
    """What the matching could use and what it lost, by damage band."""
    y, tool = np.asarray(y, float), np.asarray(tool)
    n = len(y)
    out = dict(readings=n, positive_pairs=int((pos > 0).sum() // 2), negative_pairs=int(neg.sum() // 2), ambiguous_pairs=int(ambiguous.sum() // 2),
               anchors_without_partner=int((pos.sum(1) == 0).sum()), bands=[])
    for a, b in zip(edges, edges[1:]):
        i = (y >= a) & (y < b)
        w = np.array([pos[i][:, tool == t].sum() for t in np.unique(tool)])
        out["bands"].append(dict(um=[a, min(b, 999)], readings=int(i.sum()), tools=int(len(np.unique(tool[i]))), matched=round(float((pos[i].sum(1) > 0).mean()), 3) if i.any() else None,
                                 effective_tools=round(float(w.sum() ** 2 / (w ** 2).sum()), 2) if w.sum() else 0.0))
    return out


def swap(rng, pos, tool):
    """A partner from another tool at matched damage for every reading, or -1. For the diagnostic that exchanges progression evidence."""
    out = np.full(len(tool), -1)
    for i in rng.permutation(len(tool)):
        c = np.flatnonzero(pos[i] > 0)
        if len(c):
            out[i] = rng.choice(c)
    return out


def rotate_within_tool(rng, tool, phase):
    """A partner from the same tool with the same acquisition phase, or -1. Destroys timing but keeps every tool's own level of the feature."""
    out = np.full(len(tool), -1)
    for t in np.unique(tool):
        for p in np.unique(phase):
            i = np.flatnonzero((tool == t) & (phase == p))
            if len(i) > 1:
                out[i] = np.roll(i, int(rng.integers(1, len(i))))
    return out
