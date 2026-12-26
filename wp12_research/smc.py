"""Sequential inference over one physical timeline per tool (V3.1, 2.2 and 2.3).

Rows are tools times strata of the persistent log-rate offset u. A row holds the particles of one cell of the prior of u (`cells`, used
everywhere) or one Gauss-Hermite node (`nodes`, the reference), so resampling inside a row can never collapse u to one value. The rows are
put together at the end by their prior weight and their own sequence evidence. Log weights stay normalised within a row; `log_z` carries the
evidence. The biases of the sources are integrated out in closed form (see conditional_innovations); a particle is wear, rate and that posterior.

Randomness is asked for by name (tool, timeline position, purpose). A run that restarts from a stored state therefore draws the same numbers
as a run from the beginning.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from scipy.special import ndtr
from torch import nn

from .availability import log_mask
from .conditional_innovations import SIZE, log_t
from .process import W_SCALE, Noise, NumericsError, State, substeps


@dataclass(frozen=True)
class Timeline:
    """What the filter runs over, for T tools. Positions 0..G; position 0 is the unused tool, before any evidence.

    s [T, G+1] ks, not decreasing; C [T, G+1, contexts]; readings in up to R slots per position: src [T, G+1, R], z and valid [T, G+1, R, 4],
    begin [T, G+1, R] position at which the reading's interval starts, early [T, G+1, R] whether it is there when the forecast of this position
    is made; h_minus, h_plus [T, G+1, R, width] or None; grade, grade_valid [T, G+1].
    """
    s: torch.Tensor
    C: torch.Tensor
    src: torch.Tensor
    z: torch.Tensor
    valid: torch.Tensor
    begin: torch.Tensor
    early: torch.Tensor
    h_minus: torch.Tensor | None = None
    h_plus: torch.Tensor | None = None
    grade: torch.Tensor | None = None
    grade_valid: torch.Tensor | None = None
    keys: tuple = ()  # identity of the readings at every position, for replay
    chance: torch.Tensor | None = None  # [T, G+1] log odds of a delivery without its wear term, nan where none was due (see availability.py)
    came: torch.Tensor | None = None  # [T, G+1] whether it came

    @property
    def tools(self):
        return self.s.shape[0]

    @property
    def positions(self):
        return self.s.shape[1]

    def without(self, coordinates):
        """The same timeline with some coordinates of every reading hidden, for example the progression proxies."""
        keep = torch.tensor([i not in coordinates for i in range(self.z.shape[-1])], device=self.z.device)
        return replace(self, valid=self.valid & keep)


@dataclass(frozen=True)
class Checkpoint:
    """State after a position, with everything needed to go on from there."""
    position: int
    x: State  # [N, K]
    logw: torch.Tensor  # [N, K], normalised
    log_z: torch.Tensor  # [N]
    path: tuple  # wear at every position so far, [N, K] each, re-ordered with the particles
    ancestor: torch.Tensor  # [N, K] index of each particle's ancestor at position 0
    moves: tuple = ()  # (position, W, v) of whole trajectories, with `trace`; with a memory also (M, m)


@dataclass
class Result:
    timeline: Timeline
    quadrature: tuple  # (nodes, log weights)
    early: dict = field(default_factory=dict)  # position -> (State, log weights over nodes and particles [T, Q K])
    checkpoints: dict = field(default_factory=dict)
    last: Checkpoint | None = None
    log_z: torch.Tensor | None = None  # [T]
    log_z_nodes: torch.Tensor | None = None  # [T, Q]
    ess: list = field(default_factory=list)  # per position [T, Q] relative effective sample size before resampling
    resampled: list = field(default_factory=list)
    recomputed: int = 0


def quadrature(n, dtype=torch.float64, device="cpu"):
    """Nodes and log weights of a standard normal."""
    if n == 1:
        return torch.zeros(1, dtype=dtype, device=device), torch.zeros(1, dtype=dtype, device=device)
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = np.log(w) - 0.5 * math.log(2 * math.pi)
    return torch.tensor(x, dtype=dtype, device=device), torch.tensor(w - np.logaddexp.reduce(w), dtype=dtype, device=device)


STRETCH = (1.0, 1.0, 1.0, 3.0, 1.0, 10.0, 1.0, 30.0)  # of the wear increment, for the candidates of one particle in turn
LEARNED = (1, 2, 4)  # candidates that a learned Gamma proposal draws instead; the others keep the support of the transition
GOLDEN = (math.sqrt(5) - 1) / 2
REACH = 3.5  # sd of the prior of u; the outer cells take the rest


def cells(n, dtype=torch.float64, device="cpu"):
    """Lower probability of n cells of equal width of a standard normal, and their log probabilities."""
    e = np.linspace(-REACH, REACH, n + 1)[1:-1]
    p = np.concatenate([[0.0], ndtr(e), [1.0]])
    lw = np.log(np.diff(p))
    return torch.tensor(p[:-1], dtype=dtype, device=device), torch.tensor(lw - np.logaddexp.reduce(lw), dtype=dtype, device=device)


class Proposal(nn.Module):
    """A bounded tilt of the standard innovation of v, from the state before the last substep and a context that has seen the fresh reading.

    With `gamma` it also proposes the wear increment, as a Gamma law of its own (2.3, a separate experiment): shape and scale of the standard
    draw are multiplied by up to e^1.5 and e^3.5 either way."""
    gamma = False
    wear = (None, None)  # logarithms of the two factors of the latest call

    def __init__(self, context=128, inputs=5, safe=0.1, gamma=False, dtype=torch.float64):
        super().__init__()
        self.safe, self.gamma = safe, gamma
        self.net = nn.Sequential(nn.Linear(context + inputs, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 4 if gamma else 2)).to(dtype)
        with torch.no_grad():  # start as the transition itself: no shift, unit scale
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, h, x, d, total):
        """(shift, scale) [N, K]."""
        a = torch.stack([x.W / W_SCALE, x.u, x.v, (10 * d).expand(x.W.shape), (10 * total).expand(x.W.shape)], dim=-1)
        out = self.net(torch.cat([h[:, None].expand(*x.W.shape, h.shape[-1]), a], dim=-1))
        if self.gamma:
            self.wear = 1.5 * torch.tanh(out[..., 2]), 3.5 * torch.tanh(out[..., 3])
        return 3 * torch.tanh(out[..., 0]), 0.1 + 1.9 * torch.sigmoid(out[..., 1] + _UNIT)

    def log_wear(self, y, shape, wear):
        """Log density of the standard Gamma draw y under the learned law and the transition in the shares of this proposal."""
        return torch.logaddexp(math.log1p(-self.safe) + log_gamma(y, shape * torch.exp(wear[0]), wear[1]), math.log(self.safe) + log_gamma(y, shape))

    def draw(self, shift, scale, noise):
        z, pick = noise.normal(shift.shape), noise.uniform(shift.shape) < self.safe
        return torch.where(pick, z, shift + scale * z)

    def log_prob(self, eps, shift, scale):
        """Log density of the whole mixture at eps: never of the component that happened to be drawn."""
        learned = -0.5 * ((eps - shift) / scale) ** 2 - torch.log(scale)
        return torch.logaddexp(math.log1p(-self.safe) + learned, math.log(self.safe) - 0.5 * eps ** 2) - 0.5 * math.log(2 * math.pi)


_UNIT = math.log(0.9 / 1.0)  # makes 0.1 + 1.9 sigmoid(_UNIT) = 1


def log_gamma(y, shape, log_scale=0.0):
    """Log density of a Gamma draw; y is never zero (see process.Noise.gamma)."""
    log_scale = torch.as_tensor(log_scale, dtype=y.dtype, device=y.device)
    return (shape - 1) * torch.log(y) - y * torch.exp(-log_scale) - torch.lgamma(shape) - shape * log_scale


def standard_log_prob(eps):
    return -0.5 * eps ** 2 - 0.5 * math.log(2 * math.pi)


def systematic(logw, uniform, K=None):
    """K ancestor indices [N, K] of systematic resampling, as many as there are weights if not given. uniform [N, 1]."""
    n = logw.shape[-1]
    K = K or n
    c = torch.cumsum(torch.softmax(logw, dim=-1), dim=-1)
    points = (torch.arange(K, dtype=logw.dtype, device=logw.device) + uniform) / K
    return torch.searchsorted(c / c[..., -1:], points.contiguous()).clamp_max(n - 1)


def chosen(t, idx):
    """Columns idx [N, K] of t [N, M] or [N, M, n]."""
    return torch.gather(t, 1, idx if t.dim() == 2 else idx[..., None].expand(*idx.shape, t.shape[-1]))


class Shared:
    """Biases of several candidates per particle: those of the parent, apart from the families that a candidate has read since."""

    def __init__(self, base, parent):
        self.base, self.parent, self.own = base, parent, {}

    def of(self, family):
        if family in self.own:
            return self.own[family]
        return self.base[..., SIZE * family:SIZE * (family + 1)][:, self.parent]

    def chosen(self, idx):
        out = chosen(self.base, self.parent[idx])
        for family, b in self.own.items():
            out[..., SIZE * family:SIZE * (family + 1)] = chosen(b, idx)
        return out


def log_grade(grade, W, sigma, nu=5.0):
    """Log density of a raw wear reading, um."""
    e = (grade - W) / sigma
    one = torch.ones(1, 1, dtype=W.dtype, device=W.device)
    return log_t(e[..., None], one, torch.ones(W.shape[:-1], device=W.device), nu) - torch.log(torch.as_tensor(sigma, dtype=W.dtype, device=W.device))


@dataclass
class Settings:
    particles: int = 256
    nodes: int = 15  # rows per tool
    bank: str = "cells"  # or "nodes": Gauss-Hermite, the reference
    threshold: float = 0.5
    tries: int = 1  # candidates per particle at a position with evidence, of which as many as there are particles go on. One for training:
    # the choice among candidates carries no gradient, and a choice at every position biases the slope by 40% (against 8% with one)
    max_step: float | None = None
    keep: str = "last"  # or "all": store a checkpoint after every position
    trace: bool = False  # keep the state at every position, for whole trajectories
    grades: bool = False  # use raw wear readings as evidence (training references, measured regime)
    readings: bool = True
    severity: float = 0.0  # what 100 um of wear add to the log odds of a delivery; zero: the mask says nothing
    evidence: float = 1.0  # power on the density of every sensor reading; below one it allows for errors that sources share (a sensitivity run)


class Filter:
    def __init__(self, process, observation=None, proposal=None, settings=None, grade_sigma=None, baseline=None):
        self.process, self.obs, self.proposal, self.set = process, observation, proposal, settings or Settings()
        self.grade_sigma, self.baseline = grade_sigma, baseline
        self.record = None  # a list here receives what the proposal is trained on
        if self.set.grades and grade_sigma is None:
            raise ValueError("readings of the wear itself need their error scale")

    # one position

    def begin(self, T, noise):
        q, lw = (cells if self.set.bank == "cells" else quadrature)(self.set.nodes, noise.dtype, noise.device)
        K, Q = self.set.particles, len(q)
        n = noise.at(position=0)
        uniform = (torch.arange(K, dtype=noise.dtype, device=noise.device) + n.at(what="w0").uniform((T * Q, K))) / K  # stratified
        if self.set.bank == "cells":  # evenly spread in the cell, and against the start wear
            inside = torch.remainder(torch.arange(K, dtype=noise.dtype, device=noise.device) * GOLDEN + n.at(what="u").uniform((T * Q, 1)), 1.0)
            u = self.process.sigma_u * torch.special.ndtri((q.repeat(T)[:, None] + inside * torch.exp(lw).repeat(T)[:, None]).clamp(1e-12, 1 - 1e-12))
        else:
            u = (self.process.sigma_u * q).repeat(T)[:, None].expand(T * Q, K)
        b = None if self.obs is None else self.obs.know_nothing((T * Q, K), noise.dtype, noise.device)
        x = self.process.initial(uniform, u, b)
        return Checkpoint(0, x, torch.full((T * Q, K), -math.log(K), dtype=noise.dtype, device=noise.device), torch.zeros(T * Q, dtype=noise.dtype, device=noise.device),
                          (x.W,), torch.arange(K, device=noise.device).expand(T * Q, K)), (q, lw)

    def _rows(self, t, Q):
        """One line per tool to one line per tool and node."""
        return t.repeat_interleave(Q, dim=0)

    def move(self, x, tl, g, noise, Q, stretch=None):
        """Propagate to position g. Returns (state, log transition minus log proposal of v, what the last substep started from)."""
        s0, s1 = self._rows(tl.s[:, g - 1:g], Q), self._rows(tl.s[:, g:g + 1], Q)
        d, C = s1 - s0, self._rows(tl.C[:, g], Q)
        n = substeps(float(d.max()), self.set.max_step or self.process.spec.max_step)
        if bool((d < 0).any()):
            raise NumericsError("the timeline runs backwards")
        ratio = torch.zeros_like(x.W)
        h = last = None
        if self.proposal is not None and self.process.spec.kind != "static" and tl.h_plus is not None:
            fresh = tl.valid[:, g].any(-1).any(-1)
            h = self._rows(tl.h_plus[:, g, 0], Q)
            use = self._rows(fresh[:, None], Q) & (d > 0)
        for j in range(n):
            at, s = noise.at(position=g, step=j), s0 + d * j / n
            eps = None
            if j == n - 1 and h is None and self.process.spec.kind != "static":
                eps = at.at(what="tilt").normal(x.v.shape)
            if j == n - 1 and self.record is not None:
                self.record.append(dict(position=g, before=x.map(torch.Tensor.detach), eps=eps, d=d / n, total=d, moves=(d > 0)[:, 0], s=s, C=C))
            if h is not None and j == n - 1:
                shift, scale = self.proposal(h, x, d / n, d)
                shift, scale = torch.where(use, shift, torch.zeros_like(shift)), torch.where(use, scale, torch.ones_like(scale))
                eps = self.proposal.draw(shift, scale, at.at(what="tilt")).detach()
                ratio = torch.where(use, standard_log_prob(eps) - self.proposal.log_prob(eps, shift, scale), ratio)
            wear = tuple(torch.where(use, w, torch.zeros_like(w)) for w in self.proposal.wear) if h is not None and j == n - 1 and self.proposal.gamma else None
            if j < n - 1:
                x = self.process.step(x, s, d / n, at, C, eps)
                continue
            last, stretched, shaped = (x, s, d / n, C, wear), stretch, None
            if wear is not None:
                k = torch.arange(x.W.shape[1], device=x.W.device) % self.set.tries
                own = torch.isin(k, torch.tensor(LEARNED, device=k.device)) if stretch is not None else at.at(what="which").uniform(x.W.shape) >= self.proposal.safe
                shaped = torch.where(own, torch.exp(wear[0]), torch.ones_like(x.W)).detach()
                stretched = torch.where(own, torch.exp(wear[1]), torch.ones_like(x.W) if stretch is None else stretch.expand(x.W.shape)).detach()
            x = self.process.step(x, s, d / n, at, C, eps, stretched, shaped)
            if self.record is not None:
                self.record[-1]["after"] = x.W.detach()
            if wear is not None and stretch is None:
                y, shape = self.standard(last, x.W)
                ratio = ratio + torch.where(use, log_gamma(y, shape) - self.proposal.log_wear(y, shape, wear), torch.zeros_like(y))
        return (x if x.b is None else replace(x, b=self.obs.fade(x.b, d))), ratio, last

    def standard(self, last, W):
        """(standard Gamma draw behind the wear W after the last substep, its shape under the transition)."""
        shape, scale = self.process.gamma_law(last[0].u, last[0].drive, last[1], last[2], last[3])
        moves = last[2] > 0
        shape = torch.where(moves, shape, torch.ones_like(shape))
        return torch.where(moves, (W - last[0].W) / scale, torch.ones_like(W)).clamp_min(torch.finfo(W.dtype).tiny), shape

    def candidates(self, x, tl, g, noise, Q):
        """`tries` continuations of every particle to position g: (states [N, K M] without biases, log transition minus log proposal minus log M,
        parents [K M], biases of the parents at g).

        A reading that asks for a rare large step is met by next to no draw of the transition, and what follows then rests on a few lucky
        particles. Some candidates therefore stretch the last wear increment. Their weight uses the density of the whole mixture of
        stretches. For a Gamma draw y of shape a that is exp(-y) / mean_k(c_k^-a exp(-y / c_k)): at most M over the number of plain ones."""
        M, d = self.set.tries, self._rows(tl.s[:, g:g + 1] - tl.s[:, g - 1:g], Q)
        parent, b = torch.arange(x.W.shape[1], device=x.W.device).repeat_interleave(M), x.b
        c = torch.tensor([STRETCH[k % len(STRETCH)] for k in range(M)], dtype=x.W.dtype, device=x.W.device)
        wide = replace(x, b=None).map(lambda t: t[:, parent])
        x, ratio, last = self.move(wide, tl, g, noise, Q, c.repeat(len(parent) // M))
        if last is not None:  # (state before the last substep, its start and length, contexts)
            shape, scale = self.process.gamma_law(last[0].u, last[0].drive, last[1], last[2], last[3])
            y = ((x.W - last[0].W) / scale)[..., None]
            mix = torch.logsumexp(-shape[..., None] * torch.log(c) - y / c, dim=-1) - math.log(M)
            step = -y[..., 0] - mix
            if last[4] is not None:  # some candidates come from the learned Gamma law: again the density of the whole mixture
                y, own = y[..., 0].clamp_min(torch.finfo(y.dtype).tiny), [k for k in LEARNED if k < M]
                part = [log_gamma(y, shape * torch.exp(last[4][0]), last[4][1]) if k in own else log_gamma(y, shape, math.log(c[k])) for k in range(M)]
                step = log_gamma(y, shape) - (torch.logsumexp(torch.stack(part), 0) - math.log(M))
            ratio = ratio + torch.where(d > 0, step, torch.zeros_like(mix))
        return x, ratio - math.log(M), parent, None if b is None else Shared(self.obs.fade(b, d), parent)

    def evidence(self, tl, g, x, path, Q, noise, parent=None, shared=None):
        """(log likelihood [N, K] of what the forecast at g may use, of everything at g, state with the biases after the readings).

        The readings of one position follow each other, those that are there for the forecast first: what comes later cannot touch them.
        parent: which column of `path` each state goes on from, if not its own. shared: then the biases, changed in place."""
        early = full = torch.zeros_like(x.W)
        if self.obs is not None and self.set.readings and bool(tl.valid[:, g].any()):
            T = tl.tools
            order = torch.argsort((~tl.early[:, g]).to(torch.uint8), dim=1, stable=True)
            line, s = torch.arange(T, device=order.device), self._rows(tl.s[:, g:g + 1], Q)
            stack = None if bool((tl.begin[:, g] == g).all()) else torch.stack(path, dim=0)  # [g, N, K]
            for r in range(order.shape[1]):
                k = order[:, r]
                take = lambda t: t[line, g, k]
                if not bool(take(tl.valid).any()):
                    continue
                begin = take(tl.begin)
                W0 = x.W
                if stack is not None:
                    at = self._rows(begin[:, None], Q)
                    before = stack[at[:, 0].clamp_max(g - 1), torch.arange(T * Q, device=order.device)]
                    W0 = torch.where(at < g, before if parent is None else before[:, parent], x.W)
                duration = self._rows(tl.s[:, g:g + 1] - torch.gather(tl.s, 1, begin[:, None]), Q)
                h = None if tl.h_minus is None else self._rows(take(tl.h_minus), Q)
                given = (self.process, self._rows(take(tl.src), Q), self._rows(take(tl.z), Q), self._rows(take(tl.valid), Q), W0, x, s, duration, self.baseline, h,
                         self._rows(tl.C[:, g], Q), noise.at(position=g, reading=r))
                if shared is None:
                    ll, b = self.obs.assimilate(*given)
                    x = replace(x, b=b)
                else:
                    family = int(self.obs.family[take(tl.src)[0]])
                    ll, shared.own[family] = self.obs.read(*given, shared.of(family))
                ll = ll if self.set.evidence == 1.0 else self.set.evidence * ll
                full = full + ll
                early = early + torch.where(self._rows(take(tl.early)[:, None], Q), ll, torch.zeros_like(ll))
        if self.set.severity and tl.chance is not None:
            ll = log_mask(self._rows(tl.chance[:, g:g + 1], Q), self._rows(tl.came[:, g:g + 1], Q), x.W, self.set.severity)
            early, full = early + ll, full + ll  # whether a pass was recorded is known at its end
        if self.set.grades and tl.grade is not None and bool(tl.grade_valid[:, g].any()):
            # a reading of the wear follows the forecast of its own position
            ok, y = self._rows(tl.grade_valid[:, g:g + 1], Q), self._rows(tl.grade[:, g:g + 1], Q)
            full = full + torch.where(ok, log_grade(torch.where(ok, y, torch.zeros_like(y)), x.W, self.grade_sigma), torch.zeros_like(full))
        return early, full, x

    # the run

    def run(self, tl, noise, start=None, stop=None):
        """Filter positions after `start` (a Checkpoint) up to `stop`. The timeline's rows must be the same tools as in the checkpoint."""
        T, K = tl.tools, self.set.particles
        c, quad = self.begin(T, noise)
        Q, G = len(quad[0]), tl.positions if stop is None else stop + 1
        out = Result(tl, quad)
        if start is not None:
            c = start
        first = c.position + 1
        if start is None:
            c = self._update(c, tl, 0, c.x, torch.zeros_like(c.logw), noise, Q, out, quad)
        for g in range(first, G):
            seen = bool(tl.valid[:, g].any()) or (self.set.grades and tl.grade is not None and bool(tl.grade_valid[:, g].any()))
            if self.set.tries > 1 and seen and self.record is None:
                x, ratio, parent, shared = self.candidates(c.x, tl, g, noise, Q)
                if shared is not None and T > 1:  # tools whose readings come from different sources
                    x, shared = replace(x, b=shared.base[:, parent]), None
            else:
                (x, ratio, _), parent, shared = self.move(c.x, tl, g, noise, Q), None, None
            c = self._update(c, tl, g, x, ratio, noise, Q, out, quad, parent, shared)
        out.recomputed = max(0, G - first) + (start is None)
        out.last = c
        out.log_z_nodes = c.log_z.reshape(T, Q)
        out.log_z = torch.logsumexp(out.log_z_nodes + quad[1], dim=-1)
        return out

    def _update(self, c, tl, g, x, ratio, noise, Q, out, quad, parent=None, shared=None):
        early, full, x = self.evidence(tl, g, x, c.path if g else (), Q, noise, parent, shared)
        old = c.logw if parent is None else c.logw[:, parent]
        prior, K = old + ratio, self.set.particles
        lw = prior + early
        told, x = (x, x) if self.process.memory is None else (self.heard(tl, g, x, Q, k) for k in (tl.early[:, g], None))
        if parent is None:
            out.early[g] = (told, self.combine(lw, c.log_z, quad, tl.tools))
        else:  # as many states as there are particles are kept for the forecast
            idx, z = systematic(lw.detach(), noise.at(position=g, what="early").uniform((lw.shape[0], 1)), K), torch.logsumexp(lw, dim=-1)
            out.early[g] = (replace(told, b=None).map(lambda t: chosen(t, idx)), self.combine((z - math.log(K))[:, None].expand(-1, K), c.log_z, quad, tl.tools))
        lw = prior + full
        z = torch.logsumexp(lw, dim=-1)
        if not bool(torch.isfinite(z).all()):
            lost = [int(i) // Q for i in torch.nonzero(~torch.isfinite(z))[:, 0]]
            if any(lost.count(t) == Q for t in set(lost)):
                raise NumericsError(f"no particle supports the evidence at position {g}")
            # one value of the persistent rate is ruled out: it keeps no weight and its particles only carry on
            lw = torch.where(torch.isfinite(z)[:, None], lw, old - math.log(len(parent) // K if parent is not None else 1))
            z = torch.where(torch.isfinite(z), z, torch.full_like(z, -1e8))
        lw = torch.where(z[:, None] > -1e7, lw - z[:, None], lw - torch.logsumexp(lw, dim=-1, keepdim=True))
        log_z = c.log_z + z
        if self.record and self.record[-1]["position"] == g:
            self.record[-1]["weights"] = torch.exp(self.combine(lw, log_z, quad, tl.tools)).detach()
        ess = (torch.exp(-torch.logsumexp(2 * lw.detach(), dim=-1)) / K).clamp_max(1.0)
        out.ess.append(ess.reshape(tl.tools, Q))
        path, ancestor, moves = c.path if g else (), c.ancestor, c.moves
        now, step = x.W, ((g, *(t.detach() for t in (x.W, x.v, x.M, x.m) if t is not None)),) if self.set.trace else ()
        low = ess < self.set.threshold if parent is None else torch.ones_like(ess, dtype=torch.bool)
        out.resampled.append(low.reshape(tl.tools, Q))
        if bool(low.any()):
            idx = systematic(lw.detach(), noise.at(position=g, what="resample").uniform((lw.shape[0], 1)), K)
            if parent is None:
                idx = torch.where(low[:, None], idx, torch.arange(K, device=lw.device))
            column = idx if parent is None else parent[idx]  # columns in what was there before this position
            back = lambda t: chosen(t, column)
            path, ancestor, moves = tuple(back(w) for w in path), back(ancestor), tuple((p, *map(back, more)) for p, *more in moves)
            x, now, step = x.map(lambda t: chosen(t, idx)), torch.gather(now, 1, idx), tuple((p, *(chosen(t, idx) for t in more)) for p, *more in step)
            if shared is not None:
                x = replace(x, b=shared.chosen(idx))
            lw = torch.full((len(lw), K), -math.log(K), dtype=lw.dtype, device=lw.device) if parent is not None else torch.where(low[:, None], torch.full_like(lw, -math.log(K)), lw)
        c = Checkpoint(g, x, lw, log_z, (*path, now), ancestor, (*moves, *step))
        if self.set.keep == "all":
            out.checkpoints[g] = c
        return c

    def heard(self, tl, g, x, Q, early=None):
        """The state after the readings of position g have gone into a memory that they drive; from here on they are the past."""
        ok = tl.valid[:, g] if early is None else tl.valid[:, g] & early[..., None]
        return self.process.heard(x, self._rows(tl.src[:, g], Q), self._rows(tl.z[:, g], Q), self._rows(ok, Q))

    @staticmethod
    def combine(lw, log_z, quad, T):
        """Normalised log weights over all nodes and particles of each tool: [T, Q K]."""
        w = (lw + log_z[:, None]).reshape(T, len(quad[1]), -1) + quad[1][:, None]
        w = w.flatten(1)
        return w - torch.logsumexp(w, dim=-1, keepdim=True)


def joined(x, T):
    """State [T Q, K] as [T, Q K]."""
    return x.map(lambda t: t.reshape(T, -1, *t.shape[2:]))


def pick(x, logw, n, noise):
    """n equally weighted draws per tool from a weighted state [T, M], by systematic resampling. Ancestors carry no gradient."""
    M = logw.shape[-1]
    c = torch.cumsum(torch.softmax(logw.detach(), dim=-1), dim=-1)
    points = (torch.arange(n, dtype=c.dtype, device=c.device) + noise.uniform((logw.shape[0], 1))) / n
    idx = torch.searchsorted(c / c[..., -1:], points.contiguous()).clamp_max(M - 1)
    return x.map(lambda t: torch.gather(t, 1, idx if t.dim() == 2 else idx[..., None].expand(*idx.shape, t.shape[-1]))), idx


def diagnostics(result):
    """Numbers that go with every forecast."""
    c, T = result.last, result.timeline.tools
    Q = len(result.quadrature[0])
    w = torch.exp(result.log_z_nodes + result.quadrature[1] - result.log_z[:, None])
    distinct = torch.tensor([len(torch.unique(a)) for a in c.ancestor], dtype=torch.float64).reshape(T, Q)
    ess = torch.stack(result.ess) if result.ess else torch.ones(1, T, Q)
    return dict(log_evidence=[float(v) for v in result.log_z], min_ess=float(ess.min()), mean_ess=float(ess.mean()), resampled=float(torch.stack(result.resampled).double().mean()),
                distinct_ancestors=float((w.cpu() * distinct).sum(-1).min()), nodes_in_use=float((1 / (w ** 2).sum(-1)).min()),
                particles=int(c.logw.shape[1]), nodes=Q)


def trajectories(result, n, noise):
    """n equally weighted whole trajectories per tool: (W [T, n, G], v [T, n, G], u [T, n]), with a memory also (M [T, n, G, size],
    m [T, n, G]). Needs `trace`."""
    c, T = result.last, result.timeline.tools
    lw = Filter.combine(c.logw, c.log_z, result.quadrature, T)
    x, idx = pick(joined(c.x, T), lw, n, noise)
    W, v, *more = (torch.stack([chosen(t.reshape(T, -1, *t.shape[2:]), idx) for t in every], 2) for every in list(zip(*c.moves))[1:])
    return W, v, x.u, *more
