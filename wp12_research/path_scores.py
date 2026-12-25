"""Scores of joint future wear on weighted paths, differentiable, and the error of a graded change (V3.1, 3.1 and 4)."""

import math

import torch

from .process import NumericsError


def energy(x, y, valid, scale, w=None):
    """Energy score of paths x [..., M, J] against y [..., J] on the supported coordinates.

    Distances are divided by `scale` and by the square root of the number of supported coordinates. w [..., M]: weights that sum to one;
    without them all draws count equally. The pair term leaves out a draw with itself, so it is unbiased for equal weights.
    """
    n = valid.sum(-1)
    if bool((n == 0).any()):
        raise NumericsError("a row without a supported coordinate has no path score")
    m = valid.to(x.dtype) / scale
    z, t = x * m[..., None, :], torch.where(valid, y, torch.zeros_like(y)) * m
    M = x.shape[-2]
    w = torch.full(x.shape[:-1], 1 / M, dtype=x.dtype, device=x.device) if w is None else w
    near = (w * _norm(z - t[..., None, :])).sum(-1)
    pairs = _norm(z[..., :, None, :] - z[..., None, :, :])
    both = (w[..., :, None] * w[..., None, :] * pairs).sum((-1, -2)) / (1 - (w ** 2).sum(-1))
    return (near - 0.5 * both) / torch.sqrt(n.to(x.dtype))


def _norm(d):
    """Euclidean norm with a finite gradient at zero."""
    q = (d ** 2).sum(-1)
    return torch.where(q > 0, torch.sqrt(torch.where(q > 0, q, torch.ones_like(q))), torch.zeros_like(q))


def change_covariance(horizons_sd, anchor_sd):
    """Covariance of graded changes: diag(sd_j^2) + sd_0^2 11'. The reading at the start is shared by all horizons."""
    s = torch.as_tensor(horizons_sd, dtype=torch.float64)
    return torch.diag(s ** 2) + float(anchor_sd) ** 2 * torch.ones(len(s), len(s), dtype=torch.float64)


def graded_changes(start, future, sigma, nu, noise, anchor=None):
    """What a grader would report as changes: latent wear at the start [..., M] and later [..., M, J], with reading errors.

    Without an anchor the start is graded too, and its error enters every horizon. With a known anchor the start is the state behind that very
    reading: the anchor is subtracted as it stands and no second error is added.
    """
    e = student(noise, future.shape, nu) * sigma
    if anchor is not None:
        return future + e - anchor[..., None, None]
    e0 = student(noise, start.shape, nu) * sigma
    return future + e - (start + e0)[..., None]


def student(noise, shape, nu):
    z = noise.normal(shape)
    if math.isinf(nu):
        return z
    g = noise.gamma(torch.full(shape, nu / 2, dtype=z.dtype, device=z.device)) * 2
    return z / torch.sqrt(g / nu)


def rounding_log_mass(mean, sigma, nu, reading, step):
    """log P(reading) when the grader rounds to the nearest multiple of `step`: the mass of the rounding interval, not a density."""
    from scipy.stats import t as law
    import numpy as np
    z = lambda v: (np.asarray(v, float) - np.asarray(mean, float)) / sigma
    hi, lo = law.logcdf(z(reading + step / 2), nu), law.logcdf(z(reading - step / 2), nu)
    return hi + np.log(-np.expm1(np.minimum(lo - hi, 0)))
