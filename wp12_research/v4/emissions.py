"""The joint law of everything one release group says (V4, II.5).

A group is what arrived together from one place in time. It has up to four families of physical origin with four numbers each: the calibrated
level (um) and the predicted 200, 400 and 800 s changes (um). A sentence made from a signal belongs to the family of that signal and never
stands beside it, so no root is counted twice. The 16 coordinates have one joint density given b (193) and the context h- (128) from before
the group; what is absent is left out of the density of those that are there.

    student   location base + A h-, one scale matrix per view, Student-t, as in V3.1
    mixture   five normal laws whose weights, locations, spreads and 16 x 2 factors come from [b, h-]
    flow      coordinate by coordinate a monotone spline given b, h-, which coordinates are there, and those already read

Around the physical base, not around zero: the level is the wear, a change is the expected wear over its window less what any tool of this
damage and exposure would show. A learned reading that turns into a constant then loses likelihood instead of gaining it.

A source errs in the same direction for a whole life. That lasting error has two numbers per family, one of the level and one of the changes.
In the first two laws it is integrated out exactly (each particle carries its normal posterior); in the third it is drawn once per life.

What a group says of the lasting error depends on a draw: which component spoke, or how far out the Student-t was. Every later group meets the
consequence, so the parameters behind that draw also learn through its probability, which `forward` returns beside the density.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..process import NumericsError
from .bounds import bounded, note
from .splines import HALF_LOG_2PI, NUMBERS, mlp, spline
from .state import B, HISTORY

EACH = 4  # coordinates of a family: level, 200 s, 400 s, 800 s
WINDOWS = (0.2, 0.4, 0.8)  # ks
SCALE = (20.0, 10.0, 15.0, 25.0)  # um
LASTING = 2  # numbers of a lasting error per family
FLOOR = 0.2  # smallest passing error, in units of SCALE (see conditional_innovations)
KINDS = ("student", "mixture", "flow")


def normal_logpdf(e, S, there):
    """(log density, Cholesky factor, whitened residual) of e [..., D] under N(0, S) on the coordinates of `there` [..., D] alone.

    The factor is that of the observed principal submatrix; absent coordinates have a unit pivot and a zero residual, which leaves them out."""
    m = there.to(S.dtype)
    A = S * m[..., :, None] * m[..., None, :] + torch.diag_embed(1 - m)
    low, bad = torch.linalg.cholesky_ex(A)
    if bool((bad != 0).any()):
        low, bad = torch.linalg.cholesky_ex(A + 1e-8 * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device))
        if bool((bad != 0).any()):
            raise NumericsError("the covariance of a release group is not positive definite")
    y = torch.linalg.solve_triangular(low, (e * m)[..., None], upper=False)[..., 0]
    n = m.sum(-1)
    return -0.5 * (y ** 2).sum(-1) - torch.log(torch.diagonal(low, dim1=-2, dim2=-1)).sum(-1) - n * HALF_LOG_2PI, low, y


def kalman(e, S, H, there, m, P):
    """Lasting error with posterior N(m, P), residual e = H beta + N(0, S). Returns (log density, new m, new P). All in double precision."""
    keep = there.to(S.dtype)
    H = H * keep[..., None]
    A = S + H @ P @ H.transpose(-1, -2)
    ll, low, y = normal_logpdf(e - (H @ m[..., None])[..., 0], A, there)
    G = torch.linalg.solve_triangular(low, H @ P, upper=False)
    P = P - G.transpose(-1, -2) @ G
    return ll, m + (G.transpose(-1, -2) @ y[..., None])[..., 0], 0.5 * (P + P.transpose(-1, -2))


class Emission(nn.Module):
    def __init__(self, kind, sources, families, baseline=None, components=5, rank=4, nu=5.0, floor=FLOOR, lasting=True, rate_evidence=True, calibration="local"):
        """sources: number of views; families: family of each view. baseline: weights [3, 3] of what any tool shows at this wear and exposure
        (observations.ChangeBaseline). lasting: False switches the lasting error off. rate_evidence: False hides every predicted change.
        calibration: slope, shift and width of every view fitted ("local"), one set for the views of a family ("shared"), or the readings as the
        frozen reader gives them ("zero")."""
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown observation law {kind!r}")
        self.kind, self.families, self.components, self.nu, self.floor, self.lasting, self.rate_evidence = kind, max(families) + 1, components, nu, floor, lasting, rate_evidence
        D = self.size = EACH * self.families
        self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float64).repeat(self.families))
        self.register_buffer("baseline", torch.as_tensor(baseline if baseline is not None else [[0.0] * 3] * 3, dtype=torch.float64))
        self.register_buffer("family", torch.tensor(families))
        if calibration not in ("local", "shared", "zero"):
            raise ValueError(f"unknown calibration {calibration!r}")
        self.calibration = calibration
        self.register_buffer("row", torch.tensor([families.index(f) if calibration == "shared" else i for i, f in enumerate(families)]))
        p = lambda v: nn.Parameter(torch.as_tensor(v, dtype=torch.float64))
        self.slope, self.shift, self.log_width = p(torch.ones(sources, EACH)), p(torch.zeros(sources, EACH)), p(torch.zeros(sources, EACH))
        self.trend = p(torch.zeros(sources, 2, EACH - 1))  # what a reading of change does with wear and exposure in every tool
        if calibration == "zero":
            for t in (self.slope, self.shift, self.log_width, self.trend):
                t.requires_grad_(False)
        if not rate_evidence:
            self.trend.requires_grad_(False)  # it belongs to the predicted changes alone, which are not read here
        load = torch.zeros(self.families, EACH, LASTING)
        load[:, 0, 0], load[:, 1:, 1] = 0.4, 0.3
        self.load = p(load)
        self.load.requires_grad_(lasting)
        if kind == "student":
            self.down, self.up = p(torch.randn(HISTORY, rank) / math.sqrt(HISTORY)), p(0.01 * torch.randn(rank, D))  # small, not zero: a zero would hide the history from the gradient
            self.raw, self.factor = p(torch.full((D,), math.log(math.expm1(0.4)))), p(0.05 * torch.randn(D, 2))
        elif kind == "mixture":
            self.net = mlp(B + HISTORY, 128, 128, components * (1 + 4 * D))
            with torch.no_grad():  # the components start apart, or they would stay the same one
                bias = self.net[-1].bias.view(components, 1 + 4 * D)
                bias[:, 1:1 + D] = 0.3 * torch.linspace(-1, 1, components)[:, None] if components > 1 else 0.0
                bias[:, 1 + D:1 + 2 * D] = math.log(math.expm1(0.4))
                bias[:, 1 + 2 * D:] = 0.05 * torch.randn(components, 2 * D)
        else:
            self.net = mlp(B + HISTORY + 3 * D, 128, 128, 2 + NUMBERS)
            with torch.no_grad():
                self.net[-1].bias[1] = math.log(0.6)

    # the lasting error

    @property
    def drawn(self):
        return self.kind == "flow"

    def start(self, shape, noise):
        """What a particle knows of the lasting errors at the start of a life, or the errors themselves where they are drawn."""
        q = LASTING * self.families
        if self.drawn:
            return noise.at(what="lasting").normal((*shape, q))
        eye = torch.eye(q, dtype=torch.float64, device=self.scale.device)
        return torch.cat([torch.zeros(q, dtype=torch.float64, device=eye.device), eye.flatten()]).expand(*shape, q + q * q)

    def loading(self):
        """[D, 2 F]"""
        H = torch.block_diag(*self.load)
        return H if self.lasting else torch.zeros_like(H)

    # locations

    def base(self, W, speed, s, view):
        """[N, P, D] in units of SCALE. W [N, P] um, speed [N, P] um per ks, s [N, 1] ks, view [N, F] the view of each family, -1 if none."""
        w = self.baseline
        usual = w[:, 0] + W[..., None] / 100 * w[:, 1] + s[..., None] * w[:, 2]
        grow = speed[..., None] * torch.tensor(WINDOWS, dtype=W.dtype, device=W.device) - usual
        one = torch.cat([W[..., None], grow], -1) / self.scale[:EACH]  # the same for every family, [N, P, 4]
        v = self.row[view.clamp_min(0)]
        out = one[:, :, None] * self.slope[v][:, None] + self.shift[v][:, None]  # [N, P, F, 4]
        t = torch.stack([W / 100, s.expand_as(W)], -1) @ self.trend[v].flatten(-2).unflatten(-1, (self.trend.shape[1], -1)).permute(0, 2, 1, 3).flatten(-2)
        return torch.cat([out[..., :1], out[..., 1:] + t.unflatten(-1, (self.families, EACH - 1))], -1).flatten(-2)

    def visible(self, there):
        if self.rate_evidence:
            return there
        return there & (torch.arange(self.size, device=there.device) % EACH == 0)

    # densities

    def forward(self, y, there, view, W, speed, s, b, h, bias, noise):
        """(log density [N, P] of the group, bias after it, [N, P] log probability of the draw behind that bias under the law that drew it).
        y [N, D] um, there [N, D], h [N, 128]. A row without a coordinate gives exactly zero.

        The density is that of y / SCALE, the same units for every law."""
        there = self.visible(there)
        used = torch.nonzero(there.any(0))[:, 0]
        if not len(used):
            return torch.zeros_like(W), bias, torch.zeros_like(W)
        width = torch.exp(self.log_width[self.row[view.clamp_min(0)]]).flatten(-2)  # [N, D], of the view that is there
        e = (torch.where(there, y, torch.zeros_like(y)) / self.scale)[:, None] - self.base(W, speed, s, view)
        e = e / width[:, None]
        turn = -(torch.log(width) * there).sum(-1)[:, None]
        h = torch.zeros(len(y), HISTORY, dtype=b.dtype, device=b.device) if h is None else h.to(b.dtype)
        ll, bias, drawn = getattr(self, f"_{self.kind}")(e, there, used, b, h, bias, noise, width)
        some, zero = there.any(-1)[:, None], torch.zeros_like(ll)
        return torch.where(some, ll + turn, zero), bias, torch.where(some, drawn, zero)

    def _belief(self, bias):
        q = LASTING * self.families
        return bias[..., :q], bias[..., q:].unflatten(-1, (q, q))

    def _student(self, e, there, used, b, h, bias, noise, width):
        N, P = e.shape[:2]
        e = e[..., used] - ((h.double() @ self.down) @ self.up)[:, None, used]
        ok, H = there[:, None, used].expand(N, P, -1), (self.loading()[used] / width[:, used, None])[:, None]
        U = self.factor[used]
        S = torch.diag((F.softplus(self.raw[used]) + self.floor) ** 2) + U @ U.T
        m, C = self._belief(bias)
        n, nu = ok.sum(-1).double(), torch.as_tensor(self.nu, dtype=torch.float64, device=e.device)
        # the precision factor of the Student-t: 10 % from its prior, 90 % from its law given the residual
        _, _, r = normal_logpdf(e - (H @ m[..., None])[..., 0], S + H @ C @ H.transpose(-1, -2), ok)
        rate = (nu + (r ** 2).sum(-1)) / 2
        with torch.no_grad():
            free = noise.at(what="which").uniform((N, P)) < 0.1
            l = noise.at(what="factor").gamma(torch.where(free, nu / 2, (nu + n) / 2)) / torch.where(free, nu / 2, rate)
        law = lambda k, c: k * torch.log(c) - torch.lgamma(k) + (k - 1) * torch.log(l) - c * l
        prior = law(nu / 2, nu / 2)
        drawn = torch.logaddexp(math.log(0.1) + prior, math.log(0.9) + law((nu + n) / 2, rate))
        ll, m, C = kalman(e, S / l[..., None, None], H, ok, m, C)
        return ll + prior - drawn, torch.cat([m, C.flatten(-2)], -1), drawn

    def parameters_at(self, b, h):
        """(log weights [N, P, 5], locations and spreads [N, P, 5, D], factors [N, P, 5, D, 2]) of the mixture: 5 (1 + 2 D + 2 D) numbers."""
        D, w = self.size, self.net[0].weight.dtype
        out = self.net(torch.cat([b.to(w), h.to(w)[:, None].expand(*b.shape[:2], HISTORY)], -1)).double().unflatten(-1, (self.components, 1 + 4 * D))
        sd = F.softplus(out[..., 1 + D:1 + 2 * D])
        note("floor of a reading's spread (mixture)", sd < 0.01 * self.floor)
        return torch.log_softmax(out[..., 0], -1), out[..., 1:1 + D], sd + self.floor, out[..., 1 + 2 * D:].unflatten(-1, (D, 2))

    def _mixture(self, e, there, used, b, h, bias, noise, width):
        N, P = e.shape[:2]
        log_w, mean, sd, U = self.parameters_at(b, h)
        mean, sd, U = mean[..., used], sd[..., used], U[..., used, :]
        S = torch.diag_embed(sd ** 2) + U @ U.transpose(-1, -2)
        ok, H = there[:, None, None, used].expand(N, P, self.components, -1), (self.loading()[used] / width[:, used, None])[:, None, None]
        m, C = self._belief(bias)
        r = e[..., None, used] - mean
        A = S + (H * ok[..., None]) @ C[:, :, None] @ (H * ok[..., None]).transpose(-1, -2)
        each, _, _ = normal_logpdf(r - (H @ m[:, :, None, :, None])[..., 0], A, ok)
        ll = torch.logsumexp(log_w + each, -1)
        with torch.no_grad():  # which component spoke is drawn from its exact posterior; the weight is the whole sum
            share = torch.cumsum(torch.softmax(log_w + each, -1), -1)
            c = (noise.at(what="component").uniform((N, P))[..., None] * share[..., -1:] > share).sum(-1).clamp_max(self.components - 1)
        one = lambda t: torch.gather(t, 2, c.reshape(N, P, 1, *[1] * (t.dim() - 3)).expand(N, P, 1, *t.shape[3:]))[:, :, 0]
        _, m, C = kalman(one(r), one(S), H[:, 0], ok[:, :, 0], m, C)
        return ll, torch.cat([m, C.flatten(-2)], -1), one(log_w + each) - ll

    def _flow(self, e, there, used, b, h, bias, noise, width):
        N, P, D = *e.shape[:2], self.size
        w = self.net[0].weight.dtype
        e = e - (bias @ self.loading().T) / width[:, None]
        same = torch.cat([b.to(w), h.to(w)[:, None].expand(N, P, HISTORY), there.to(w)[:, None].expand(N, P, D)], -1)
        seen, ll = torch.zeros(N, P, D, dtype=w, device=e.device), torch.zeros(N, P, dtype=torch.float64, device=e.device)
        for j in used.tolist():  # the order of the coordinates is fixed; a law for every pattern of presence is trained, none is derived
            which = F.one_hot(torch.tensor(j, device=e.device), D).to(w).expand(N, P, D)
            out = self.net(torch.cat([same, seen, which], -1)).double()
            log_sd = bounded(out[..., 1] / 2, 2, "spread of a reading (flow)")
            note("earlier reading beyond 8 units (flow)", (e[..., j].abs() > 8) & there[:, None, j])
            v = (e[..., j] - out[..., 0]) * torch.exp(-log_sd)
            eps, slope = spline(v, out[..., 2:], inverse=True)
            ok = there[:, None, j]
            ll = ll + torch.where(ok, -0.5 * eps ** 2 - HALF_LOG_2PI + slope - log_sd, torch.zeros_like(ll))
            seen = torch.where(torch.arange(D, device=e.device) == j, (e[..., j:j + 1] * ok[..., None]).clamp(-8, 8).to(w), seen)
        return ll, bias, torch.zeros_like(ll)

    def penalty(self, weight, priors):
        """priors: {name: mean and spread} of the numbers of the readings (losses.yaml). weight: of the squared last layer of the learned densities, as in the
        dynamics."""
        of = lambda name, v: ((v - priors[name]["mean"]) ** 2).sum() / (2 * priors[name]["spread"] ** 2)
        out = of("slope_level", self.slope[:, 0]) + of("slope_change", self.slope[:, 1:]) + of("shift", self.shift) + of("log_width", self.log_width) + of("trend", self.trend) + of("load", self.load)
        if self.kind == "student":
            return out + of("history", self.up)
        return out + weight * (self.net[-1].weight ** 2).sum().double()
