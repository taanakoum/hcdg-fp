"""The learned observation law (V3.1, 3.3 and 2.2): a fresh reading given the state and everything released before it.

    z | S, H-, b ~ t_nu( base(S) + MLP(W_start, W_end, u, v, duration, C) + L b + A h-,  Sigma(h-) )

z: calibrated level and the predicted 200, 400 and 800 s changes beyond the damage-and-context baseline, in um, divided by a fixed scale.
base(S): the present wear, and the change that the state itself expects beyond the same baseline. A h- has rank 0, 4 or 8 and sees only
what was released before the reading. Sigma is a scale matrix: a positive diagonal plus a rank-two term. Missing coordinates are left out
of vector and matrix. Nothing here depends on a feature that only the proposal has seen.

b: bias of a physical source on one tool, two numbers (level, speed). Each starts standard normal and wanders with cutting time,
b(s + d) = f b(s) + sqrt(1 - f^2) e with f = exp(-d / memory); a memory longer than a life is a constant bias. On the training tools the
errors of consecutive readings correlate at 0.3 to 0.9, so readings that were called independent made the filter sure of nonsense.
The bias enters linearly so that it can be integrated out: a Student-t is a normal law with a random precision factor l, and given l the bias
has a normal posterior in closed form. Each particle carries that posterior, five numbers per source family.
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


def faded(b, f):
    """Posterior b [..., 5] of two numbers after both went back towards their standard normal prior by the factors f [..., 2]."""
    a, c, d, p, q = b.unbind(-1)
    det = a * d - c * c
    f, g = f.unbind(-1)
    V, U, C = f * f * d / det + 1 - f * f, g * g * a / det + 1 - g * g, -f * g * c / det
    m, n, det = f * (d * p - c * q) / det, g * (a * q - c * p) / det, V * U - C * C
    a, c, d = U / det, -C / det, V / det
    return torch.stack([a, c, d, a * m + c * n, c * m + d * n], -1)


class ObservationModel(nn.Module):
    def __init__(self, sources, families, contexts=0, history=128, rank=4, nu=5.0, scale=(20.0, 10.0, 15.0, 25.0), coordinates=(True,) * 4, width=64,
                 dtype=torch.float64):
        """families: position of the bias pair (level, speed) that each source shares with sources of the same physical origin."""
        super().__init__()
        if rank not in (0, 4, 8):
            raise ValueError("the history term has rank 0, 4 or 8")
        S, D, inputs = len(sources), len(COORDINATES), 5 + contexts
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
        self.log_memory = nn.Parameter(torch.zeros(self.families, 2, dtype=dtype))  # ks, of level and speed bias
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
        """[T, K, D] in units of the fixed scale, without bias and history."""
        parts = [W0[..., None] / W_SCALE, x.W[..., None] / W_SCALE, x.u[..., None], x.v[..., None], (10 * duration)[..., None].expand(*x.W.shape, 1)]
        if self.contexts:
            parts.append(C[:, None].expand(*x.W.shape, self.contexts))
        return base / self.scale * self.slope[src][:, None] + self.network(src, torch.cat(parts, dim=-1))

    def _of(self, src, b, n):
        """The n numbers of each row's family out of b [T, K, n * families]."""
        first = n * self.family[src]
        return torch.gather(b, 2, (first[:, None] + torch.arange(n, device=b.device))[:, None].expand(-1, b.shape[1], -1))

    def shift(self, src, b):
        """What given biases b [T, K, 2 * families] add to the mean."""
        return self._of(src, b, 2) @ self.load[src]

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

    def residual(self, process, src, z, valid, W0, x, s, duration, baseline, h, C):
        """(residual [T, K, D] without any bias, Cholesky factor of the scale matrix, number of coordinates). Absent coordinates are zero."""
        valid = valid & self.use
        count = valid.sum(-1)
        shift, spread = self.history(src, h)
        low, _ = self.scale_cholesky(src, valid, spread)
        mean = self.mean(src, self.base(process, x, s, baseline, C), W0, x, duration, C)
        if shift is not None:
            mean = mean + shift[:, None]
        return torch.where(valid[:, None], torch.where(valid, z, torch.zeros_like(z))[:, None] / self.scale - mean, torch.zeros_like(mean)), low, count

    def loglik(self, process, src, z, valid, W0, x, s, duration, baseline, h=None, C=None):
        """log p(z | state, history, bias x.b) [T, K]. src, valid, z: one reading per tool; a tool without any valid coordinate gets exactly zero.

        z in um; the density is that of z divided by the fixed scale, the same units for every variant of the law.
        """
        e, low, count = self.residual(process, src, z, valid, W0, x, s, duration, baseline, h, C)
        if x.b is not None:
            e = torch.where((valid & self.use)[:, None], e - self.shift(src, x.b), e)
        return torch.where((count > 0)[:, None], log_t(e, low, count, self.nu), torch.zeros_like(x.W))

    # the bias as a posterior: precision (a, c; c, d) and precision times mean (p, q) per family

    def know_nothing(self, shape, dtype, device):
        return torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0], dtype=dtype, device=device).repeat(self.families).expand(*shape, 5 * self.families)

    def fade(self, b, d):
        """The posterior of all biases after d [T, 1] ks of cutting without a reading. d = 0 changes nothing."""
        f = torch.exp(-d[..., None] / torch.exp(self.log_memory).flatten()).unflatten(-1, (self.families, 2))  # [T, 1, families, 2]
        return torch.where(d[..., None] > 0, faded(b.unflatten(-1, (self.families, 5)), f).flatten(-2), b)

    def bias_mean(self, b):
        """[..., 2 * families] posterior means."""
        a, c, d, p, q = b.unflatten(-1, (self.families, 5)).unbind(-1)
        return torch.stack([(d * p - c * q), (a * q - c * p)], -1).div((a * d - c * c)[..., None]).flatten(-2)

    def assimilate(self, process, src, z, valid, W0, x, s, duration, baseline, h, C, noise):
        """(weight increment [T, K], posterior of the bias after the reading). The increment estimates log p(z | state, history, earlier
        readings) without bias in the ratio: the precision factor l is drawn from a mixture of its prior and its law given the residual."""
        e, low, count = self.residual(process, src, z, valid, W0, x, s, duration, baseline, h, C)
        ll, new = self.absorb(src, valid, e, low, count, self._of(src, x.b, 5), noise)
        first = 5 * self.family[src]
        at = (first[:, None] + torch.arange(5, device=x.b.device))[:, None].expand_as(new)
        return ll, x.b.scatter(2, at, new)

    def absorb(self, src, valid, e, low, count, b, noise):
        """The same for residuals e [T, K, D] and the posterior b [T, K, 5] of the one family that each reading belongs to."""
        L = self.load[src] * (valid & self.use)[:, None].to(e.dtype)  # [T, 2, D]
        r = torch.linalg.solve_triangular(low[:, None], e[..., None], upper=False)[..., 0]
        M = torch.linalg.solve_triangular(low, L.transpose(1, 2), upper=False)  # [T, D, 2]
        A, y, rr = M.transpose(1, 2) @ M, r @ M, (r ** 2).sum(-1)
        n, half = count.to(e.dtype)[:, None], torch.log(torch.diagonal(low, dim1=-2, dim2=-1)).sum(-1)[:, None]
        a, c, d, p, q = b.unbind(-1)
        fit = lambda a, c, d, p, q: (d * p ** 2 - 2 * c * p * q + a * q ** 2) / (a * d - c * c)

        def after(l):
            """(statistics, log determinant ratio, squared distance) after the reading with precision factor l."""
            new = (a + l * A[:, None, 0, 0], c + l * A[:, None, 0, 1], d + l * A[:, None, 1, 1], p + l * y[..., 0], q + l * y[..., 1])
            return new, torch.log(new[0] * new[2] - new[1] ** 2) - torch.log(a * d - c * c), l * rr + fit(a, c, d, p, q) - fit(*new)
        if math.isinf(self.nu):
            new, det, far = after(torch.ones_like(rr))
            ll = -0.5 * (n * math.log(2 * math.pi) + det + far) - half
        else:
            nu = torch.as_tensor(float(self.nu), dtype=e.dtype, device=e.device)
            with torch.no_grad():  # a draw from 10% prior and 90% tilted law; the weight uses the whole mixture
                rate = (nu + after(torch.ones_like(rr))[2].clamp_min(0)) / 2
                free = noise.at(what="which").uniform(rr.shape) < 0.1
                l = noise.at(what="factor").gamma(torch.where(free, nu / 2, (nu + n) / 2)) / torch.where(free, nu / 2, rate)
                gamma = lambda k, b: k * torch.log(b) - torch.lgamma(k) + (k - 1) * torch.log(l) - b * l
                prior = gamma(nu / 2, nu / 2)
                ratio = prior - torch.logaddexp(math.log(0.1) + prior, math.log(0.9) + gamma((nu + n) / 2, rate))
            new, det, far = after(l)
            ll = 0.5 * (n * torch.log(l) - n * math.log(2 * math.pi) - det - far) - half + ratio
        there = (count > 0)[:, None]
        return torch.where(there, ll, torch.zeros_like(ll)), torch.where(there[..., None], torch.stack(new, -1), b)

    def penalty(self):
        """Weak priors in units of the fixed scale: a level reading follows the wear, a rate reading says nothing until the data show that it
        does, a small network, bias loadings and spreads of ordinary size."""
        out = ((self.slope[:, 0] - 1) ** 2).sum() / (2 * 0.3 ** 2) + (self.slope[:, 1:] ** 2).sum() / (2 * 0.5 ** 2) + (self.load ** 2).sum() / 2 + 0.05 * sum((p ** 2).sum() for p in (self.w1, self.w2)) / self.w1.shape[2]
        out = out + (self.log_memory ** 2).sum() / 2  # a memory around 1 ks, ten passes, within a factor of three
        out = out + 2.0 * ((self.w3 ** 2).sum() + (self.b3 ** 2).sum()) + ((self.raw_diag - math.log(math.expm1(0.4))) ** 2).sum() / (2 * 1.0 ** 2)
        if self.rank:
            out = out + 2.0 * ((self.up ** 2).sum() + (self.spread ** 2).sum())
        return out


def no_baseline(W, s):
    return torch.zeros(*W.shape, len(WINDOWS), dtype=W.dtype, device=W.device)
