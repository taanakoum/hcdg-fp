"""Float64 grid arithmetic for the wear state (handbook section 7).

The state is a table p[rate, wear]. Wear nodes are 0, h, 2h, ... and the last node means "at or beyond the top of the
grid": mass that leaves the grid collects there and is reported, never dropped.
"""

from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy.special import gammainc, gammaln

ROUNDOFF = 1e-12  # the only negative probability an FFT may leave behind


class NumericsError(ArithmeticError):
    pass


@dataclass(frozen=True)
class Grid:
    """Wear nodes in micrometres and rate nodes in micrometres per unit of transformed exposure."""
    spacing: float
    top: float
    rates: tuple

    @property
    def wear(self):
        return np.arange(round(self.top / self.spacing) + 1) * self.spacing

    @property
    def rate(self):
        return np.asarray(self.rates)


@dataclass(frozen=True)
class FeedbackGrid(Grid):
    """Candidate G3: the rate at wear W is r (1 + g W/100). Nodes are uniform in V = 100 log(1 + g W/100) / g, which
    then has plain Gamma increments. `wear` gives the nodes in micrometres; `top` and `spacing` are in V."""
    g: float = 1.0

    @property
    def scaled(self):
        return np.arange(round(self.top / self.spacing) + 1) * self.spacing

    @property
    def wear(self):
        return 100 * np.expm1(self.g * self.scaled / 100) / self.g

    def scale(self, wear):
        return 100 * np.log1p(self.g * np.asarray(wear, float) / 100) / self.g


def increment_kernel(shape, scales, spacing, n):
    """Probability of moving 0..n-1 nodes for a Gamma(shape, scale) increment; one row per scale.

    Each cell's mass is split between its two nodes so that the mean is preserved. What lies beyond the last node is
    added to it. A zero shape means no exposure: the identity.
    """
    scales = np.atleast_1d(np.asarray(scales, float))
    if shape < 0:
        raise NumericsError("exposure cannot decrease")
    k = np.zeros((len(scales), n))
    if shape == 0:
        k[:, 0] = 1
        return k
    x = np.arange(n) * spacing / scales[:, None]
    p = np.diff(gammainc(shape, x), axis=1)
    m = shape * scales[:, None] * np.diff(gammainc(shape + 1, x), axis=1)
    up = np.clip((m - np.arange(n - 1) * spacing * p) / spacing, 0, p)
    k[:, :-1] = p - up
    k[:, 1:] += up
    k[:, -1] += np.maximum(1 - k.sum(axis=1), 0)
    return k / k.sum(axis=1, keepdims=True)


class Transition:
    """One propagation step for every rate, ready to be applied forwards or backwards."""

    def __init__(self, shape, kappa, grid):
        self.n = len(grid.wear)
        self.identity = shape == 0
        if not self.identity:
            self.size = fft.next_fast_len(2 * self.n, real=True)  # long enough that nothing wraps around
            self.f = fft.rfft(increment_kernel(shape, kappa * grid.rate, grid.spacing, self.n), self.size, axis=1)

    def _clean(self, x):
        if x.min() < -ROUNDOFF * max(1.0, x.max()):
            raise NumericsError(f"negative probability {x.min():.2e}")
        return np.maximum(x, 0)

    def forward(self, p):
        """p[..., rate, wear] after the step. Mass past the top stays in the top node."""
        if self.identity:
            return p.copy()
        z = self._clean(fft.irfft(fft.rfft(p, self.size, axis=-1) * self.f, self.size, axis=-1))
        out = z[..., :self.n].copy()
        out[..., -1] += z[..., self.n:2 * self.n].sum(axis=-1)
        return out * (p.sum(axis=-1) / np.maximum(out.sum(axis=-1), 1e-300))[..., None]

    def backward(self, g):
        """E[g(next wear) | wear now] for g[..., rate, wear]."""
        if self.identity:
            return g.copy()
        padded = np.concatenate([g, np.repeat(g[..., -1:], self.n, axis=-1)], axis=-1)
        z = fft.irfft(fft.rfft(padded, self.size, axis=-1) * np.conj(self.f), self.size, axis=-1)
        return self._clean(z[..., :self.n])


def student_t(e, scale, nu=5.0):
    """Log density of a Student-t residual e with the given scale."""
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(scale)
            - (nu + 1) / 2 * np.log1p((e / scale) ** 2 / nu))


def multivariate_t(e, cov, nu=5.0):
    """Log density of joint Student-t residuals e[..., q] with scale matrix cov[q, q]."""
    e = np.asarray(e, float)
    q = e.shape[-1]
    low = np.linalg.cholesky(cov)
    u = np.linalg.solve(low, e.reshape(-1, q).T)
    d = np.sum(u ** 2, axis=0).reshape(e.shape[:-1])
    return (gammaln((nu + q) / 2) - gammaln(nu / 2) - q / 2 * np.log(nu * np.pi) - np.sum(np.log(np.diag(low)))
            - (nu + q) / 2 * np.log1p(d / nu))
