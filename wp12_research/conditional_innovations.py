"""The learned observation law (V3.1, 3.3 and 2.2): a fresh reading given the state and everything released before it.

    z | S, H-, b ~ t_nu( base(S) + MLP(W_start, W_end, u, v, duration, C, b) + L b + A h-,  Sigma(h-) )

z: calibrated level and the predicted 200, 400 and 800 s changes beyond the damage-and-context baseline, in um, divided by a fixed scale.
base(S): the present wear, and the change that the state itself expects beyond the same baseline. A h- has rank 0, 4 or 8 and sees only
what was released before the reading. Sigma is a scale matrix: a positive diagonal plus a rank-two term. Missing coordinates are left out
of vector and matrix. Nothing here depends on a feature that only the proposal has seen.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .process import W_SCALE, NumericsError

COORDINATES = ("level", "200s", "400s", "800s")
WINDOWS = (0.2, 0.4, 0.8)  # ks
JITTER = 1e-8


def log_t(e, low, count, nu):
    """Log density of joint residuals e [..., K, D] with Cholesky factor low [..., D, D] of the scale matrix; count [...] is the number of
    coordinates that are present. Absent ones have a zero residual and a unit pivot, which equals leaving them out."""
    r = torch.linalg.solve_triangular(low[..., None, :, :], e[..., None], upper=False)[..., 0]
    q = (r ** 2).sum(-1)
    half = torch.log(torch.diagonal(low, dim1=-2, dim2=-1)).sum(-1)[..., None]
    d = count.to(e.dtype)[..., None]
    if math.isinf(nu):
        return -0.5 * d * math.log(2 * math.pi) - half - 0.5 * q
    nu = torch.as_tensor(float(nu), dtype=e.dtype, device=e.device)
    return torch.lgamma((nu + d) / 2) - torch.lgamma(nu / 2) - 0.5 * d * torch.log(nu * math.pi) - half - (nu + d) / 2 * torch.log1p(q / nu)


def submatrix_cholesky(S, valid):
    """Cholesky factor of S restricted to the valid coordinates, padded with ones. Jitter grows once, then the row fails."""
    m = valid.to(S.dtype)
    A = S * m[..., :, None] * m[..., None, :] + torch.diag_embed(1 - m)
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device)
    for jitter in (JITTER, 1e-5):
        low, bad = torch.linalg.cholesky_ex(A + jitter * eye * m[..., None, :])
        if not bool(bad.any()):
            return low, jitter
    raise NumericsError("the scale matrix of a reading is not positive definite")


class ObservationModel(nn.Module):
    def __init__(self, sources, families, contexts=0, history=128, rank=4, nu=5.0, scale=(20.0, 10.0, 15.0, 25.0), coordinates=(True,) * 4, width=64,
                 dtype=torch.float64):
        """families: position of the bias pair (level, speed) that each source shares with sources of the same physical origin."""
        super().__init__()
        if rank not in (0, 4, 8):
            raise ValueError("the history term has rank 0, 4 or 8")
        S, D, inputs = len(sources), len(COORDINATES), 5 + contexts + 2
        self.sources, self.rank, self.nu, self.contexts, self.families = tuple(sources), rank, nu, contexts, max(families) + 1
        self.register_buffer("family", torch.tensor(families))
        self.register_buffer("scale", torch.tensor(scale, dtype=dtype))
        self.register_buffer("use", torch.tensor(coordinates))
        weight = lambda a, b, gain: nn.Parameter(gain * torch.randn(S, a, b, dtype=dtype) / math.sqrt(a))
        self.w1, self.b1 = weight(inputs, width, 1.0), nn.Parameter(torch.zeros(S, 1, width, dtype=dtype))
        self.w2, self.b2 = weight(width, width, 1.0), nn.Parameter(torch.zeros(S, 1, width, dtype=dtype))
        self.w3, self.b3 = weight(width, D, 0.0), nn.Parameter(torch.zeros(S, 1, D, dtype=dtype))
        self.slope = nn.Parameter(torch.ones(S, D, dtype=dtype))
        load = torch.zeros(S, 2, D, dtype=dtype)
        load[:, 0, 0], load[:, 1, 1:] = 0.3, 0.3
        self.load = nn.Parameter(load)
        self.raw_diag = nn.Parameter(torch.full((S, D), math.log(math.expm1(0.4)), dtype=dtype))
        self.factor = nn.Parameter(0.05 * torch.randn(S, D, 2, dtype=dtype))
        if rank:
            self.down = nn.Parameter(torch.randn(S, history, rank, dtype=dtype) / math.sqrt(history))
            self.up = nn.Parameter(torch.zeros(S, rank, D, dtype=dtype))
            self.spread = nn.Parameter(torch.zeros(S, rank, D, dtype=dtype))

    @property
    def biases(self):
        return 2 * self.families

    def base(self, process, x, s, baseline, C):
        """What the state alone says about each coordinate, in um: [..., K, D]. baseline(W, s): expected changes at this damage [..., K, 3]."""
        r = process.rate(x.u, x.v, C)
        grow = torch.stack([r * process.elapsed(s, torch.as_tensor(h, dtype=r.dtype, device=r.device)) for h in WINDOWS], dim=-1)
        return torch.cat([x.W[..., None], grow - baseline(x.W, s)], dim=-1)

    def history(self, src, h):
        """(shift of the mean, factor on the diagonal scale) from the context before the reading. src [T], h [T, history]."""
        if not self.rank or h is None:
            return None, None
        low = torch.einsum("th,thr->tr", h, self.down[src])
        return torch.einsum("tr,trd->td", low, self.up[src]), torch.einsum("tr,trd->td", low, self.spread[src])

    def scale_cholesky(self, src, valid, spread):
        raw = self.raw_diag[src] if spread is None else self.raw_diag[src] + spread
        d, U = F.softplus(raw) + 1e-3, self.factor[src]
        return submatrix_cholesky(torch.diag_embed(d ** 2) + U @ U.transpose(-1, -2), valid)

    def mean(self, src, base, W0, x, duration, C):
        """[T, K, D] in units of the fixed scale, without the history term."""
        fam = self.family[src]
        pair = torch.gather(x.b, 2, torch.stack([2 * fam, 2 * fam + 1], dim=-1)[:, None].expand(-1, x.b.shape[1], -1))
        parts = [W0[..., None] / W_SCALE, x.W[..., None] / W_SCALE, x.u[..., None], x.v[..., None], (10 * duration)[..., None].expand(*x.W.shape, 1)]
        if self.contexts:
            parts.append(C[:, None].expand(*x.W.shape, self.contexts))
        return base / self.scale * self.slope[src][:, None] + self.network(src, torch.cat([*parts, pair], dim=-1)) + pair @ self.load[src]

    def network(self, src, a):
        """The small network of each row's source. Rows are grouped by source, so that no weight matrix is copied per row."""
        rows, out = [], []
        for k in torch.unique(src).tolist():
            i = torch.nonzero(src == k)[:, 0]
            x = F.silu(F.silu(a[i] @ self.w1[k] + self.b1[k]) @ self.w2[k] + self.b2[k])
            rows.append(i)
            out.append(x @ self.w3[k] + self.b3[k])
        back = torch.argsort(torch.cat(rows))
        return torch.cat(out)[back]

    def loglik(self, process, src, z, valid, W0, x, s, duration, baseline, h=None, C=None):
        """log p(z | state, history) [T, K]. src, valid, z: one reading per tool; a tool without any valid coordinate gets exactly zero.

        z in um; the density is that of z divided by the fixed scale, the same units for every variant of the law.
        """
        valid = valid & self.use
        count = valid.sum(-1)
        shift, spread = self.history(src, h)
        low, _ = self.scale_cholesky(src, valid, spread)
        mean = self.mean(src, self.base(process, x, s, baseline, C), W0, x, duration, C)
        if shift is not None:
            mean = mean + shift[:, None]
        e = torch.where(valid[:, None], torch.where(valid, z, torch.zeros_like(z))[:, None] / self.scale - mean, torch.zeros_like(mean))
        return torch.where((count > 0)[:, None], log_t(e, low, count, self.nu), torch.zeros_like(x.W))

    def penalty(self):
        """Weak priors in units of the fixed scale: a level reading follows the wear, a rate reading says nothing until the data show that it
        does, a small network, bias loadings and spreads of ordinary size."""
        out = ((self.slope[:, 0] - 1) ** 2).sum() / (2 * 0.3 ** 2) + (self.slope[:, 1:] ** 2).sum() / (2 * 0.5 ** 2) + (self.load ** 2).sum() / 2 + 0.05 * sum((p ** 2).sum() for p in (self.w1, self.w2)) / self.w1.shape[2]
        out = out + 2.0 * ((self.w3 ** 2).sum() + (self.b3 ** 2).sum()) + ((self.raw_diag - math.log(math.expm1(0.4))) ** 2).sum() / (2 * 1.0 ** 2)
        if self.rank:
            out = out + 2.0 * ((self.up ** 2).sum() + (self.spread ** 2).sum())
        return out


def no_baseline(W, s):
    return torch.zeros(*W.shape, len(WINDOWS), dtype=W.dtype, device=W.device)
