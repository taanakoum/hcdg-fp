"""The learned observation law (V3.1, 3.3 and 2.2): a fresh reading given the state and everything released before it.

    z | S, H-, b ~ t_nu( base(S) + MLP(W_start, W_end, u, v, duration, C) + L b + A h-,  Sigma(h-) )

z: calibrated level and the predicted 200, 400 and 800 s changes beyond the damage-and-context baseline, in um, divided by a fixed scale.
base(S): the present wear, and the change that the state itself expects beyond the same baseline. A h- has rank 0, 4 or 8 and sees only
what was released before the reading. Sigma is a scale matrix: a positive diagonal plus a rank-two term. Missing coordinates are left out
of vector and matrix. Nothing here depends on a feature that only the proposal has seen.

b: bias of a physical source on one tool, one number per coordinate, so that L b can be any constant offset. Each starts standard normal and
wanders with cutting time, b(s + d) = f b(s) + sqrt(1 - f^2) e with f = exp(-d / memory); a memory longer than a life is a constant bias. On the training tools the
errors of consecutive readings correlate at 0.3 to 0.9, so readings that were called independent made the filter sure of nonsense.
The bias enters linearly so that it can be integrated out: a Student-t is a normal law with a random precision factor l, and given l the bias
has a normal posterior in closed form. Each particle carries that posterior, mean and covariance per source family.

The passing error of a coordinate is never below FLOOR times its fixed scale. The three rates come from one small network and are nearly
functions of each other; without the floor the law took those relations for measurements with an error of 0.02 um, and whatever a new tool
did differently was then explained by its wear.

Foreign readings (a comparison, E3): with a small probability per source, learned under a prior, a reading has nothing to do with this tool and looks like any
reading of that source in the training tools. Such a reading moves neither the wear nor the bias. A Student-t alone cannot say this: it widens
the error of a reading but still pulls toward it.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .process import W_SCALE, NumericsError

COORDINATES = ("level", "200s", "400s", "800s")
WINDOWS = (0.2, 0.4, 0.8)  # ks
JITTER = 1e-8
BIAS = len(COORDINATES)
SIZE = BIAS + BIAS ** 2  # numbers that a particle carries per family: mean and covariance
FLOOR = 0.2  # of the fixed scale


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


ESCALATED = [0]  # scale matrices that needed the larger jitter since the program began; every report states how many (2.2)


def submatrix_cholesky(S, valid):
    """(Cholesky factor of S restricted to the valid coordinates, padded with ones; number of matrices whose jitter had to grow).
    It grows once, for these matrices alone, and is counted; then the row fails."""
    m = valid.to(S.dtype)
    A = S * m[..., :, None] * m[..., None, :] + torch.diag_embed(1 - m)
    eye = torch.eye(S.shape[-1], dtype=S.dtype, device=S.device) * m[..., None, :]
    low, bad = torch.linalg.cholesky_ex(A + JITTER * eye)
    n = int((bad != 0).sum())
    if n:
        ESCALATED[0] += n
        low, bad = torch.linalg.cholesky_ex(A + torch.where(bad != 0, 1e-5, JITTER).to(S.dtype)[..., None, None] * eye)
        if bool(bad.any()):
            raise NumericsError("the scale matrix of a reading is not positive definite")
    return low, n


def faded(b, f):
    """Posterior b [..., SIZE] of one family's bias after its parts went back towards their standard normal prior by the factors f [..., BIAS]."""
    keep = torch.cat([f, (f[..., :, None] * f[..., None, :]).flatten(-2)], -1)
    return b * keep + torch.cat([torch.zeros_like(f), torch.diag_embed(1 - f * f).flatten(-2)], -1)


# Systems of four unknowns for each of many particles, written out: the library calls cost ten times as much on such small matrices.
# The numbers of a matrix come first and the particles last, A[i][j] [...].

def small_cholesky(A):
    low = [[None] * len(A) for _ in A]
    for i in range(len(A)):
        for j in range(i + 1):
            v = A[i][j]
            for k in range(j):
                v = v - low[i][k] * low[j][k]
            low[i][j] = torch.sqrt(v) if i == j else v / low[j][j]
    return low


def small_solve(low, rhs):
    """low^-1 rhs [D, ...]; further axes of rhs may stand between the first one and the particles."""
    out = []
    for i, v in enumerate(rhs):
        for k in range(i):
            v = v - low[i][k] * out[k]
        out.append(v / low[i][i])
    return torch.stack(out)


class ObservationModel(nn.Module):
    biased = True  # False: no lasting error, every reading is independent given the state (a control)

    def __init__(self, sources, families, contexts=0, history=128, rank=4, nu=5.0, scale=(20.0, 10.0, 15.0, 25.0), coordinates=(True,) * 4, width=64,
                 floor=FLOOR, biased=True, memory=0, foreign=None, dtype=torch.float64):
        """families: position of the bias that each source shares with sources of the same physical origin.
        memory: number of coordinates of the memory of the process that a reading may show beside the rate they cause (0: none).
        foreign: (prior probability of a foreign reading per source, 0 for never; mean [S, D] and covariance [S, D, D] of the readings of each
        source over the training tools, in units of the fixed scale), or None."""
        super().__init__()
        if rank not in (0, 4, 8):
            raise ValueError("the history term has rank 0, 4 or 8")
        S, D, inputs = len(sources), len(COORDINATES), 5 + contexts
        self.sources, self.rank, self.nu, self.contexts, self.families = tuple(sources), rank, nu, contexts, max(families) + 1
        self.floor, self.biased = floor, biased
        self.register_buffer("family", torch.tensor(families))
        self.register_buffer("scale", torch.tensor(scale, dtype=dtype))
        self.register_buffer("use", torch.tensor(coordinates))
        weight = lambda a, b, gain: nn.Parameter(gain * torch.randn(S, a, b, dtype=dtype) / math.sqrt(a))
        self.w1, self.b1 = weight(inputs, width, 1.0), nn.Parameter(torch.zeros(S, 1, width, dtype=dtype))
        self.w2, self.b2 = weight(width, width, 1.0), nn.Parameter(torch.zeros(S, 1, width, dtype=dtype))
        self.w3, self.b3 = weight(width, D, 0.0), nn.Parameter(torch.zeros(S, 1, D, dtype=dtype))
        self.slope = nn.Parameter(torch.ones(S, D, dtype=dtype))
        self.trend = nn.Parameter(torch.zeros(S, 2, D - 1, dtype=dtype))  # what a rate reading does with wear and exposure in every tool
        self.load = nn.Parameter(0.3 * torch.eye(D, dtype=dtype).repeat(S, 1, 1))  # [S, BIAS, D]
        self.raw_diag = nn.Parameter(torch.full((S, D), math.log(math.expm1(0.4)), dtype=dtype))
        self.factor = nn.Parameter(0.05 * torch.randn(S, D, 2, dtype=dtype))
        self.log_memory = nn.Parameter(torch.zeros(self.families, 2, dtype=dtype))  # ks, of level and speed bias
        if rank:
            self.down = nn.Parameter(torch.randn(S, history, rank, dtype=dtype) / math.sqrt(history))
            self.up = nn.Parameter(torch.zeros(S, rank, D, dtype=dtype))
            self.spread = nn.Parameter(torch.zeros(S, rank, D, dtype=dtype))
        if memory:
            self.recall = nn.Parameter(torch.zeros(S, memory, D, dtype=dtype))
        self.mixed = foreign is not None and any(p > 0 for p in foreign[0])
        if self.mixed:
            p = torch.tensor(foreign[0], dtype=dtype)
            for n, v in (("may", p > 0), ("before", torch.logit(p.clamp(1e-6, 0.5))), ("any_mean", torch.as_tensor(foreign[1], dtype=dtype)), ("any_cov", torch.as_tensor(foreign[2], dtype=dtype))):
                self.register_buffer(n, v)
            self.odds = nn.Parameter(self.before.clone())

    @property
    def biases(self):
        return BIAS * self.families

    def base(self, process, x, s, baseline, C):
        """What the state alone says about each coordinate, in um: [..., K, D]. baseline(W, s): expected changes at this damage [..., K, 3]."""
        r = process.rate(x.u, x.drive, C)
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
        d, U = F.softplus(raw) + self.floor, self.factor[src]
        return submatrix_cholesky(torch.diag_embed(d ** 2) + U @ U.transpose(-1, -2), valid)

    def usual(self, src, W, s):
        """[T, K, D] the part of a rate reading that wear and exposure explain for any tool; without it the slope would have to explain it too."""
        a = torch.stack([W / 100, s.expand_as(W)], -1) @ self.trend[src]
        return torch.cat([torch.zeros_like(a[..., :1]), a], -1)

    def mean(self, src, base, W0, x, s, duration, C):
        """[T, K, D] in units of the fixed scale, without bias and history."""
        parts = [W0[..., None] / W_SCALE, x.W[..., None] / W_SCALE, x.u[..., None], x.v[..., None], (10 * duration)[..., None].expand(*x.W.shape, 1)]
        if self.contexts:
            parts.append(C[:, None].expand(*x.W.shape, self.contexts))
        out = base / self.scale * self.slope[src][:, None] + self.usual(src, x.W, s) + self.network(src, torch.cat(parts, dim=-1))
        if x.M is None or not hasattr(self, "recall"):
            return out
        return out + x.M[..., :self.recall.shape[1]].to(out.dtype) @ self.recall[src]

    def _of(self, src, b, n):
        """The n numbers of each row's family out of b [T, K, n * families]."""
        first = n * self.family[src]
        return torch.gather(b, 2, (first[:, None] + torch.arange(n, device=b.device))[:, None].expand(-1, b.shape[1], -1))

    def shift(self, src, b):
        """What given biases b [T, K, BIAS * families] add to the mean."""
        return self._of(src, b, BIAS) @ self.loading(src)

    def loading(self, src):
        """[T, BIAS, D] what each lasting error does to each coordinate of a reading."""
        return self.load[src] if self.biased else torch.zeros_like(self.load[src])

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
        mean = self.mean(src, self.base(process, x, s, baseline, C), W0, x, s, duration, C)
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

    # the bias as a posterior: mean [BIAS] and covariance [BIAS, BIAS] per family

    def know_nothing(self, shape, dtype, device):
        one = torch.cat([torch.zeros(BIAS, dtype=dtype, device=device), torch.eye(BIAS, dtype=dtype, device=device).flatten()])
        return one.repeat(self.families).expand(*shape, SIZE * self.families)

    @property
    def memory(self):
        """[families, BIAS] ks: one value for the part that acts on the level first, one for the others."""
        return torch.exp(self.log_memory)[:, [0] + [1] * (BIAS - 1)]

    def fade(self, b, d):
        """The posterior of all biases after d [T, 1] ks of cutting without a reading. d = 0 changes nothing."""
        f = torch.exp(-d[..., None, None] / self.memory)  # [T, 1, families, BIAS]
        return faded(b.unflatten(-1, (self.families, SIZE)), f).flatten(-2)

    def bias_mean(self, b):
        """[..., BIAS * families] posterior means."""
        return b.unflatten(-1, (self.families, SIZE))[..., :BIAS].flatten(-2)

    def assimilate(self, process, src, z, valid, W0, x, s, duration, baseline, h, C, noise):
        """(weight increment [T, K], posterior of the bias after the reading). The increment estimates log p(z | state, history, earlier
        readings) without bias in the ratio: the precision factor l is drawn from a mixture of its prior and its law given the residual."""
        ll, new = self.read(process, src, z, valid, W0, x, s, duration, baseline, h, C, noise, self._of(src, x.b, SIZE))
        first = SIZE * self.family[src]
        at = (first[:, None] + torch.arange(SIZE, device=x.b.device))[:, None].expand_as(new)
        return ll, x.b.scatter(2, at, new)

    def read(self, process, src, z, valid, W0, x, s, duration, baseline, h, C, noise, b):
        """The same with b [T, K, SIZE], the posterior of the one family that each reading belongs to."""
        e, low, count = self.residual(process, src, z, valid, W0, x, s, duration, baseline, h, C)
        return self.absorb(src, valid, e, low, count, b, noise, self.anybody(src, z, valid))

    def anybody(self, src, z, valid):
        """[T] log density of a reading that has nothing to do with this tool, or None where the law has no such readings."""
        if not self.mixed:
            return None
        valid = valid & self.use
        e = torch.where(valid, torch.where(valid, z, torch.zeros_like(z)) / self.scale - self.any_mean[src], torch.zeros_like(z))
        low, _ = submatrix_cholesky(0.6 * self.any_cov[src], valid)  # scale matrix of a Student-t (5) with this covariance
        return log_t(e[:, None], low, valid.sum(-1), 5.0)[:, 0]

    def absorb(self, src, valid, e, low, count, b, noise, other=None):
        """The same for residuals e [T, K, D]. other [T]: log density of the reading if it is foreign."""
        T, K, D = e.shape
        L = self.loading(src) * (valid & self.use)[:, None].to(e.dtype)  # [T, BIAS, D]
        m, P = b[..., :BIAS], b[..., BIAS:]
        first = lambda v: v.movedim(-1, 0).contiguous()
        inverse = torch.linalg.solve_triangular(low, torch.eye(D, dtype=e.dtype, device=e.device).expand_as(low), upper=False).transpose(1, 2)
        r, M = first((e - m @ L) @ inverse), L @ inverse  # residual in units of the passing error [D, T, K]; [T, BIAS, D]
        PM = (P.reshape(T, K * BIAS, BIAS) @ M).reshape(T, K, BIAS, D).transpose(-1, -2).contiguous()
        G = first((PM.reshape(T, K * D, BIAS) @ M).reshape(T, K, D * D)).unflatten(0, (D, D))
        n, half = count.to(e.dtype)[:, None], torch.log(torch.diagonal(low, dim1=-2, dim2=-1)).sum(-1)[:, None]

        def after(l):
            """(Cholesky factor of 1 + l G, residual through it, log determinant, squared distance) with precision factor l."""
            low_l = small_cholesky([[l * G[i, j] + float(i == j) for j in range(D)] for i in range(D)])
            y = small_solve(low_l, r)
            pivots = low_l[0][0]
            for i in range(1, D):
                pivots = pivots * low_l[i][i]
            return low_l, y, 2 * torch.log(pivots), l * (y ** 2).sum(0)
        if math.isinf(self.nu):
            l = torch.ones_like(e[..., 0])
            low_l, y, det, far = after(l)
            ll = -0.5 * (n * math.log(2 * math.pi) + det + far) - half
        else:
            nu = torch.as_tensor(float(self.nu), dtype=e.dtype, device=e.device)
            with torch.no_grad():  # a draw from 10% prior and 90% tilted law; the weight uses the whole mixture
                rate = (nu + after(torch.ones_like(e[..., 0]))[3]) / 2
                free = noise.at(what="which").uniform(rate.shape) < 0.1
                l = noise.at(what="factor").gamma(torch.where(free, nu / 2, (nu + n) / 2)) / torch.where(free, nu / 2, rate)
                gamma = lambda k, b: k * torch.log(b) - torch.lgamma(k) + (k - 1) * torch.log(l) - b * l
                prior = gamma(nu / 2, nu / 2)
                ratio = prior - torch.logaddexp(math.log(0.1) + prior, math.log(0.9) + gamma((nu + n) / 2, rate))
            low_l, y, det, far = after(l)
            ll = 0.5 * (n * torch.log(l) - n * math.log(2 * math.pi) - det - far) - half + ratio
        X = small_solve(low_l, first(PM.flatten(2)).unflatten(0, (D, BIAS)))  # [D, BIAS, T, K]
        mean, spread = first(m), first(P).unflatten(0, (BIAS, BIAS))
        for d in range(D):
            lX = l * X[d]
            mean, spread = mean + lX * y[d], spread - lX[:, None] * X[d][None]
        new = torch.cat([mean, spread.flatten(0, 1)]).movedim(0, -1)
        if other is not None:
            # which of the two a reading is, is drawn per particle in proportion to the two terms; the weight is their sum
            may, bad = self.may[src][:, None], F.logsigmoid(self.odds)[src][:, None] + other[:, None]
            both = torch.logaddexp(F.logsigmoid(-self.odds)[src][:, None] + ll, bad)
            with torch.no_grad():
                drop = may & (torch.log(noise.at(what="foreign").uniform(ll.shape)) < bad - both)
            ll, new = torch.where(may, both, ll), torch.where(drop[..., None], b, new)
        there = (count > 0)[:, None]
        return torch.where(there, ll, torch.zeros_like(ll)), torch.where(there[..., None], new, b)

    def penalty(self):
        """Weak priors in units of the fixed scale: a level reading follows the wear, a rate reading says nothing until the data show that it
        does, a small network, bias loadings and spreads of ordinary size."""
        out = ((self.slope[:, 0] - 1) ** 2).sum() / (2 * 0.3 ** 2) + (self.slope[:, 1:] ** 2).sum() / (2 * 0.5 ** 2) + (self.load ** 2).sum() / 2 + 0.05 * sum((p ** 2).sum() for p in (self.w1, self.w2)) / self.w1.shape[2]
        out = out + (self.trend ** 2).sum() / (2 * 3.0 ** 2)
        out = out + (self.log_memory ** 2).sum() / 2  # a memory around 1 ks, ten passes, within a factor of three
        out = out + 2.0 * ((self.w3 ** 2).sum() + (self.b3 ** 2).sum()) + ((self.raw_diag - math.log(math.expm1(0.4))) ** 2).sum() / (2 * 1.0 ** 2)
        if self.rank:
            out = out + 2.0 * ((self.up ** 2).sum() + (self.spread ** 2).sum())
        if hasattr(self, "recall"):
            out = out + 2.0 * (self.recall ** 2).sum()
        if self.mixed:
            out = out + ((self.odds - self.before) ** 2).sum() / 2  # the odds of a foreign reading, within a factor of e
        return out


def no_baseline(W, s):
    return torch.zeros(*W.shape, len(WINDOWS), dtype=W.dtype, device=W.device)
