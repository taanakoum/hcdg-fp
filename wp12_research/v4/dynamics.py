"""One step of the latent dynamics from its left state (V4, II.3).

    z' = z + f(b) d + G(b) sqrt(d) xi,   f = 3 tanh(net) - 0.1 z,   G = 0.5 tanh(net) / sqrt(8) in R^(64 x 8)
    k' ~ row k of exp(d Q(b)),   r = rate scale * (softplus(head) + 1e-6)

Drift, diffusion, memory, rate and the law of the increment all read the same left state, so no head can look at what the step itself brings.
Inference works on the eight innovations xi, not on z: G has rank eight, and a density on R^64 would not exist.
"""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from ..process import NumericsError
from .increments import expected_softplus, first_passage, flow_step, gamma_step, jump_step
from .memory import GenerativeMemory
from .splines import NUMBERS, log_normal, mlp
from .state import B, CONTEXT, K_WIDTH, REGIMES, Z, Cell, ContextNet, Latent, Prior, Scales, SupportAdapter

NOISE = 8
UNIT = math.log(math.e - 1)  # softplus(UNIT) = 1
LAWS = ("gamma", "flow", "jumps")


@dataclass(frozen=True)
class Design:
    """The choices that make an arm (configs/research/a/v4/arms.yaml). One arm differs from the main one in one of them."""
    law: str = "jumps"  # A4.1 gamma, A4.2 flow, A4.3 jumps
    jumps: bool = True  # the off switch of A4.3
    memory: str = "stochastic"
    diffusion: str = "state"  # or "constant"
    regimes: int = REGIMES
    rate: str = "shared"  # or "experts": four independent heads chosen by the regime
    individual: bool = True
    support: bool = False
    bound: float = 1.0  # 2 doubles every bound of drift and diffusion
    max_step: float = 0.05  # ks
    mesh: float = 0.05  # ks, the declared mesh of A4.2
    contexts: int = 0

    def __post_init__(self):
        ok = self.law in LAWS and self.memory in GenerativeMemory.KINDS and self.diffusion in ("state", "constant") and self.rate in ("shared", "experts")
        if not (ok and self.regimes in (1, REGIMES) and self.max_step > 0 and self.mesh > 0 and self.bound > 0):
            raise ValueError(f"not a design of V4: {self}")
        if self.law == "flow" and abs(self.mesh / self.max_step - round(self.mesh / self.max_step)) > 1e-9:
            raise ValueError("the solver of A4.2 has to stop at every point of the declared mesh")


@dataclass
class Heads:
    """Everything the left state says about one step."""
    b: torch.Tensor
    drift: torch.Tensor  # [N, P, 64]
    spread: torch.Tensor  # [N, P, 64, 8] or [64, 8]
    memory: torch.Tensor
    memory_spread: torch.Tensor | None
    rate: torch.Tensor  # [N, P, 1] um per ks
    kappa: torch.Tensor | None = None
    raw: torch.Tensor | None = None  # numbers of the spline of A4.2, or of the jump sizes
    intensity: torch.Tensor | None = None  # per ks

    @property
    def scalar_rate(self):
        """One scalar per particle for elementwise increment and density calculations."""
        return self.rate[..., 0]


@dataclass
class Choice:
    """What a proposal fixes in advance for one step. None: drawn from the transition itself."""
    k: torch.Tensor | None = None
    xi: torch.Tensor | None = None  # [N, P, 8 or 12]
    tilt: object = None  # increments.Tilt of the wear increment


@dataclass
class Step:
    x: Latent
    heads: Heads
    log_k: torch.Tensor  # log transition probabilities [N, P, regimes]
    dW: object  # increments.Increment, or None where no row entered a new cell of the mesh


class ConstantSpread(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(0.3 * torch.randn(Z, NOISE))

    def forward(self, b):
        return self.raw


class Dynamics(nn.Module):
    def __init__(self, design, scales=Scales(), w0=(15.0, 6.0)):
        super().__init__()
        from .alternatives import RateExperts
        self.design, self.scales = design, scales
        self.context = ContextNet(design.contexts)
        self.regime = nn.Embedding(design.regimes, K_WIDTH)
        self.prior = Prior(scales, w0, design.individual, design.regimes)
        self.drift = mlp(B, 256, 256, 128, Z, last=0.3)
        self.spread = mlp(B, 128, 128, Z * NOISE, last=1.0) if design.diffusion == "state" else ConstantSpread()
        self.memory = GenerativeMemory(design.memory)
        self.rate = mlp(B, 128, 1, last=0.3, bias=UNIT) if design.rate == "shared" else RateExperts(design.regimes)
        self.generator = mlp(B, 128, REGIMES, bias=math.log(math.expm1(0.3))) if design.regimes > 1 else None
        self.adapter = SupportAdapter() if design.support else None
        if design.law == "gamma":
            self.kappa = mlp(B, 128, 1, bias=UNIT)
        elif design.law == "flow" or design.jumps:  # the spline of A4.2 also reads log d and the rate head; the one of the jump sizes reads b alone
            self.increment = mlp(B + (2 if design.law == "flow" else 0), 128, 128, NUMBERS)
        if design.law == "jumps" and design.jumps:
            self.intensity = mlp(B, 128, 1, bias=math.log(math.expm1(0.2)))  # one small jump in five ks before any fit
        self.film = None  # (scale, shift) of the present support set

    @property
    def dtype(self):
        return self.drift[0].weight.dtype

    @property
    def innovations(self):
        return NOISE + self.memory.innovations

    def adapt(self, support):
        """Fix the support set of this forecast; None is the identity."""
        self.film = None if self.adapter is None else self.adapter(support)

    # what the state says

    def features(self, x, ctx, k=None):
        """b [N, P, 193]. ctx [N, 64]."""
        N, P = x.shape
        w = self.dtype
        return torch.cat([(x.W / self.scales.wear).to(w), x.z, x.m, x.e, self.regime(x.k if k is None else k), ctx.to(w)[:, None].expand(N, P, CONTEXT)], -1)

    def rate_of(self, b, k):
        raw = self.rate(b) if self.design.rate == "shared" else self.rate(b, k)
        return self.scales.rate * (F.softplus(raw.double()) + 1e-6)

    def raw_drift(self, b):
        """The drift before its bound, moved by the present support set."""
        raw = self.drift(b)
        return raw if self.film is None else raw * self.film[0].to(raw.dtype) + self.film[1].to(raw.dtype)

    def heads(self, x, ctx, d=None):
        b, g = self.features(x, ctx), self.design.bound
        raw = self.raw_drift(b)
        f = 3 * g * torch.tanh(raw) - 0.1 * x.z
        G = 0.5 * g * torch.tanh(self.spread(b)).unflatten(-1, (Z, NOISE)) / math.sqrt(NOISE) if self.design.diffusion == "state" else 0.5 * g * torch.tanh(self.spread(b)) / math.sqrt(NOISE)
        fm, Gm = self.memory(b, x.m, g)
        out = Heads(b, f, G, fm, Gm, self.rate_of(b, x.k))
        if self.design.law == "gamma":
            out.kappa = self.scales.kappa * (F.softplus(self.kappa(b)[..., 0].double()) + 1e-6)
        elif self.design.law == "jumps":
            out.raw = self.increment(b) if self.design.jumps else None
            out.intensity = F.softplus(self.intensity(b)[..., 0].double()) if self.design.jumps else torch.zeros_like(out.scalar_rate)
        else:
            out.raw = self.cell_numbers(b, out.scalar_rate, self.design.mesh if d is None else d)
        return out

    def cell_numbers(self, b, rate, d):
        d = torch.as_tensor(d, dtype=b.dtype, device=b.device).expand(b.shape[:-1])
        return self.increment(torch.cat([b, torch.log(d)[..., None], torch.log(rate / self.scales.rate)[..., None].to(b.dtype)], -1))

    def speed(self, h, nodes=32):
        """Expected wear per ks from the present state, jumps included."""
        if self.design.law == "gamma":
            return h.scalar_rate
        if self.design.law == "flow":
            return self.scales.rate * expected_softplus(h.raw, nodes)
        return h.scalar_rate if not self.design.jumps else h.scalar_rate + h.intensity * self.scales.jump * expected_softplus(h.raw, nodes)

    def generator_matrix(self, x, ctx):
        """Q [N, P, 4, 4] per ks in double precision: every row from its own regime embedding, everything else at the present state."""
        return self.generator_of(self.features(x, ctx))

    def generator_of(self, b):
        """Q from the features of a state: the place of its regime is filled with each of the four, and all rows are computed together."""
        at, wide = B - CONTEXT - K_WIDTH, (*b.shape[:-1], REGIMES, -1)
        rest = b[..., None, :]
        q = F.softplus(self.generator(torch.cat([rest[..., :at].expand(wide), self.regime.weight.expand(*b.shape[:-1], -1, -1), rest[..., at + K_WIDTH:].expand(wide)], -1)).double())
        one = identity(REGIMES, q.device)
        q = q * (1 - one)
        return q - q.sum(-1, keepdim=True) * one

    def log_regimes(self, x, ctx, d, b=None):
        """Log probabilities [N, P, 4] of the next regime: row k of exp(d Q). b: the features of the state, where they are known already."""
        if self.design.regimes == 1:
            return torch.zeros(*x.shape, 1, dtype=torch.float64, device=x.W.device)
        d = torch.as_tensor(d, dtype=torch.float64, device=x.W.device)
        return torch.log(row_of_exponential(self.generator_of(self.features(x, ctx) if b is None else b) * d.expand(x.shape)[..., None, None], x.k).clamp_min(1e-300))

    # one step

    def begin_cell(self, x, heads, s, noise, tilt=None):
        """Draw the wear at the end of the mesh cell that holds exposure s [N], for the rows that enter a new one. A walk that starts inside a cell takes the
        share of the increment that is left of it: the line is drawn through the present wear, not from it."""
        index = torch.floor(s / self.design.mesh + 1e-6).long()
        old = x.cell if x.cell is not None else Cell(x.W[..., 0], x.W[..., 0], torch.full_like(index, -1))
        new = index != old.index
        if not bool(new.any()):
            return replace(x, cell=old), None
        step = flow_step(heads.raw, self.design.mesh, self.scales.rate, noise.at(what="increment"), new[:, None].expand(x.shape), tilt)
        behind = s / self.design.mesh - index
        behind = torch.where(behind > 1e-6, behind, torch.zeros_like(behind))[:, None]
        first = x.W[..., 0] - step.dW * behind
        left = torch.where(new[:, None], first, old.left)
        right = torch.where(new[:, None], first + step.dW, old.right)
        return replace(x, cell=Cell(left, right, torch.where(new, index, old.index))), step

    def step(self, x, ctx, s, d, noise, choice=None):
        """From exposure s [N, 1] over d [N, 1] ks. Rows with d = 0 keep their state to the last bit. choice: a Choice, or a function that makes
        one from what the left state says, (heads, log_k) -> Choice."""
        d = torch.as_tensor(d, dtype=torch.float64, device=x.W.device)
        moves, least = d > 0, float(d.min())
        if least < 0:
            raise NumericsError("cutting time cannot run backwards")
        h = self.heads(x, ctx)
        log_k = self.log_regimes(x, ctx, d, h.b)
        choice = choice(h, log_k) if callable(choice) else choice or Choice()
        k = choice.k if choice.k is not None else self.draw_regime(log_k, noise.at(what="regime"))
        xi = choice.xi if choice.xi is not None else noise.at(what="xi").normal((*x.shape, self.innovations))
        root, w = torch.sqrt(d).to(self.dtype)[..., None], self.dtype
        xi, dd = xi.to(w), d.to(w)[..., None]
        z = x.z + h.drift * dd + root * (h.spread @ xi[..., :NOISE, None])[..., 0]
        m = x.m + h.memory * dd
        if h.memory_spread is not None:
            m = m + root * (h.memory_spread @ xi[..., NOISE:, None])[..., 0]
        y = x
        if self.design.law == "gamma":
            inc = gamma_step(h.scalar_rate, h.kappa, d, noise.at(what="increment"), choice.tilt)
            W = x.W + inc.dW[..., None]
        elif self.design.law == "jumps":
            inc = jump_step(h.scalar_rate, h.intensity, h.raw, self.scales.jump, d, noise.at(what="increment"), choice.tilt, self.design.jumps)
            W = x.W + inc.dW[..., None]
        else:
            y, inc = self.begin_cell(x, h, s[:, 0], noise, choice.tilt)
            if bool(((s + d)[:, 0] / self.design.mesh - y.cell.index > 1 + 1e-6).any()):  # the wear of the cells it passes over would be lost
                raise NumericsError("a step of A4.2 may not reach beyond the cell of the declared mesh in which it starts")
            share = ((s + d)[:, 0] / self.design.mesh - y.cell.index).clamp(0, 1)[:, None]
            W = (y.cell.left + (y.cell.right - y.cell.left) * share)[..., None]
        new = replace(y, W=W, z=z, m=m, k=k)
        if not least > 0:
            base = x if x.cell is not None or new.cell is None else replace(x, cell=Cell(x.W[..., 0], x.W[..., 0], torch.full_like(new.cell.index, -1)))
            new = Latent.where(moves, new, base)
        return Step(new, h, log_k, inc)

    def crossing(self, x, step, s, d, limit):
        """(earliest, latest) time in ks after s at which the wear can have reached `limit` within the step, infinity if it has not.

        A4.3: exact, on the lines between jumps and at the jumps. A4.2: exact on the line of the mesh cell. A4.1: a Gamma path is known at the
        ends of a step only, so the bracket is the step."""
        d = torch.as_tensor(d, dtype=torch.float64, device=x.W.device).expand(x.shape)
        past, now, never = x.W[..., 0] >= limit, step.x.W[..., 0] >= limit, torch.full(x.shape, math.inf, dtype=torch.float64, device=x.W.device)
        zero = torch.zeros_like(never)
        if self.design.law == "jumps":
            t = first_passage(x.W[..., 0], step.heads.scalar_rate, d, step.dW, limit)
            t = torch.where(now & torch.isinf(t), d, torch.where(now, t, never))  # the last bit of a sum may differ between the two ways
        elif self.design.law == "flow":
            c = step.x.cell
            room = (limit - c.left) / (c.right - c.left).clamp_min(1e-300)
            t = torch.where(now, torch.minimum(((c.index[:, None] + room) * self.design.mesh - s).clamp_min(0), d), never)
        else:
            return torch.where(past, zero, torch.where(now, zero, never)), torch.where(past, zero, torch.where(now, d, never))
        t = torch.where(past, zero, t)
        return t, t

    @staticmethod
    def draw_regime(log_k, noise):
        """By inversion of one uniform number per particle."""
        if log_k.shape[-1] == 1:
            return torch.zeros(log_k.shape[:-1], dtype=torch.long, device=log_k.device)
        c = torch.cumsum(torch.exp(log_k.detach()), -1)
        u = noise.uniform(log_k.shape[:-1])[..., None] * c[..., -1:]
        return (u > c).sum(-1).clamp_max(log_k.shape[-1] - 1)

    def saturation(self, x, ctx):
        """Share of the bounded outputs that sit within one per cent of their bound, as the step uses them (support set included), and the largest
        distance of a row sum of exp(d Q) from one at the longest step (V4, II.3)."""
        with torch.no_grad():
            b = self.features(x, ctx)
            full = lambda raw: float((torch.tanh(raw).abs() > 0.99).double().mean())
            out = dict(drift=full(self.raw_drift(b)), diffusion=full(self.spread(b)))
            if self.memory.kind != "none":
                out["memory"] = full(self.memory.drift(b))
            if self.memory.kind == "stochastic":
                out["memory_diffusion"] = full(self.memory.spread(b))
            if self.design.regimes > 1:
                out["regime_row_sum_error"] = float((torch.matrix_exp(self.generator_matrix(x, ctx) * self.design.max_step).sum(-1) - 1).abs().max())
        return out

    def penalty(self, weight):
        """Shrinkage used in the fit only (V4, II.6): weight times the squared weights of the last layers of drift and memory. That is a normal prior on
        them with precision 2 weight; jumps, regimes and the start have none beside their first values."""
        nets = [self.drift] + ([self.memory.drift] if self.memory.kind != "none" else [])
        return weight * sum((net[-1].weight ** 2).sum() for net in nets).double()


_IDENTITY = {}


def identity(K, device):
    """The identity in double precision, made once per device."""
    if (K, str(device)) not in _IDENTITY:
        _IDENTITY[K, str(device)] = torch.eye(K, dtype=torch.float64, device=device)
    return _IDENTITY[K, str(device)]


def row_of_exponential(A, k):
    """Row k [...] of exp(A) for A = d Q [..., K, K] with Q a generator (no entry beside the diagonal below zero, rows that sum to zero), by uniformisation:

        exp(A) = e^-m sum_n (A + m I)^n / n!,   m = the largest exit of each matrix

    No term is negative, so nothing cancels and small probabilities keep all their digits. The terms end where what is left is below the spacing of double
    precision. Only the row that is asked for is computed; torch.matrix_exp computes the whole matrix in many small steps, and starting them took a GPU job
    longer than the networks did. Both agree to the last digits (test_a_v4_dynamics.py)."""
    K = A.shape[-1]
    m = -A.detach().diagonal(dim1=-2, dim2=-1).amin(-1)
    top = float(m.max())
    if not top <= 20:  # an exit rate that no step of these models comes near
        return torch.gather(torch.matrix_exp(A), -2, k[..., None, None].expand(*k.shape, 1, K))[..., 0, :]
    one = identity(K, A.device)
    up = A + m[..., None, None] * one
    term = total = one[k][..., None, :]
    n, size, share = 0, 1.0, 1.0
    while n < top or size > 1e-18:
        n += 1
        size, share = size * top / n, share / n
        term = term @ up
        total = torch.add(total, term, alpha=share)
    return total[..., 0, :] * torch.exp(-m)[..., None]


def log_innovations(xi):
    return log_normal(xi)


def mesh(s0, s1, longest, declared=None):
    """Substeps [N, L] ks from s0 to s1 [N], padded with zeros. Without a declared mesh every row has equal steps, none longer than `longest`;
    with one, every row stops at each point of the mesh on its way."""
    d = (s1 - s0).double()
    if bool((d < -1e-12).any()):
        raise NumericsError("cutting time cannot run backwards")
    d = d.clamp_min(0)
    if declared is None:
        n = max(1, math.ceil(float(d.max()) / longest - 1e-9)) if float(d.max()) > 0 else 0
        return (d[:, None] / max(n, 1)).expand(len(d), n)
    rows = []
    for a, b in zip(s0.tolist(), s1.tolist()):
        i, points = math.floor(a / declared + 1e-6) + 1, [a]
        while i * declared < b - 1e-9:
            points.append(i * declared)
            i += 1
        points.append(max(a, b))
        rows.append([q - p for p, q in zip(points, points[1:]) if q - p > 0])
    L = max(len(r) for r in rows)
    out = torch.zeros(len(rows), L, dtype=torch.float64, device=s0.device)
    for r, v in enumerate(rows):
        out[r, :len(v)] = torch.tensor(v, dtype=torch.float64)
    return out
