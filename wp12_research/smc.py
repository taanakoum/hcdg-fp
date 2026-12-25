"""Sequential inference over one physical timeline per tool (V3.1, 2.2 and 2.3).

Rows are tools times quadrature nodes. Each row holds one value of the persistent log-rate offset u, so resampling inside a row can never
collapse it. The nodes are put together at the end by their prior weight and their own sequence evidence. Log weights stay normalised within
a row; `log_z` carries the evidence.

Randomness is asked for by name (tool, timeline position, purpose). A run that restarts from a stored state therefore draws the same numbers
as a run from the beginning.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn

from .conditional_innovations import log_t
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
    moves: tuple = ()  # (position, W, u, v) needed to move static bias coordinates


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
    accepted: list = field(default_factory=list)
    recomputed: int = 0


def quadrature(n, dtype=torch.float64, device="cpu"):
    """Nodes and log weights of a standard normal."""
    if n == 1:
        return torch.zeros(1, dtype=dtype, device=device), torch.zeros(1, dtype=dtype, device=device)
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = np.log(w) - 0.5 * math.log(2 * math.pi)
    return torch.tensor(x, dtype=dtype, device=device), torch.tensor(w - np.logaddexp.reduce(w), dtype=dtype, device=device)


class Proposal(nn.Module):
    """A bounded tilt of the standard innovation of v, from the state before the last substep and a context that has seen the fresh reading."""

    def __init__(self, context=128, inputs=5, safe=0.1, dtype=torch.float64):
        super().__init__()
        self.safe = safe
        self.net = nn.Sequential(nn.Linear(context + inputs, 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 2)).to(dtype)
        with torch.no_grad():  # start as the transition itself: no shift, unit scale
            self.net[-1].weight.zero_()
            self.net[-1].bias.copy_(torch.tensor([0.0, 0.0], dtype=dtype))

    def forward(self, h, x, d, total):
        """(shift, scale) [N, K]."""
        a = torch.stack([x.W / W_SCALE, x.u, x.v, (10 * d).expand(x.W.shape), (10 * total).expand(x.W.shape)], dim=-1)
        out = self.net(torch.cat([h[:, None].expand(*x.W.shape, h.shape[-1]), a], dim=-1))
        return 3 * torch.tanh(out[..., 0]), 0.1 + 1.9 * torch.sigmoid(out[..., 1] + _UNIT)

    def draw(self, shift, scale, noise):
        z, pick = noise.normal(shift.shape), noise.uniform(shift.shape) < self.safe
        return torch.where(pick, z, shift + scale * z)

    def log_prob(self, eps, shift, scale):
        """Log density of the whole mixture at eps: never of the component that happened to be drawn."""
        learned = -0.5 * ((eps - shift) / scale) ** 2 - torch.log(scale)
        return torch.logaddexp(math.log1p(-self.safe) + learned, math.log(self.safe) - 0.5 * eps ** 2) - 0.5 * math.log(2 * math.pi)


_UNIT = math.log(0.9 / 1.0)  # makes 0.1 + 1.9 sigmoid(_UNIT) = 1


def standard_log_prob(eps):
    return -0.5 * eps ** 2 - 0.5 * math.log(2 * math.pi)


def systematic(logw, uniform):
    """Ancestor indices [N, K] of systematic resampling. uniform [N, 1]."""
    K = logw.shape[-1]
    c = torch.cumsum(torch.softmax(logw, dim=-1), dim=-1)
    points = (torch.arange(K, dtype=logw.dtype, device=logw.device) + uniform) / K
    return torch.searchsorted(c / c[..., -1:], points.contiguous()).clamp_max(K - 1)


def log_grade(grade, W, sigma, nu=5.0):
    """Log density of a raw wear reading, um."""
    e = (grade - W) / sigma
    one = torch.ones(1, 1, dtype=W.dtype, device=W.device)
    return log_t(e[..., None], one, torch.ones(W.shape[:-1], device=W.device), nu) - torch.log(torch.as_tensor(sigma, dtype=W.dtype, device=W.device))


@dataclass
class Settings:
    particles: int = 256
    nodes: int = 15
    threshold: float = 0.5
    max_step: float | None = None
    rejuvenate: bool = False  # move the bias coordinates after resampling; for inference, not under gradients
    step_size: float = 0.4
    keep: str = "last"  # or "all": store a checkpoint after every position
    trace: bool = False  # keep the state at every position, for whole trajectories
    grades: bool = False  # use raw wear readings as evidence (training references, measured regime)
    readings: bool = True


class Filter:
    def __init__(self, process, observation=None, proposal=None, settings=None, grade_sigma=None, baseline=None):
        self.process, self.obs, self.proposal, self.set = process, observation, proposal, settings or Settings()
        self.grade_sigma, self.baseline = grade_sigma, baseline
        self.record = None  # a list here receives what the proposal is trained on
        if self.set.grades and grade_sigma is None:
            raise ValueError("readings of the wear itself need their error scale")

    # one position

    def begin(self, T, noise):
        q, lw = quadrature(self.set.nodes, noise.dtype, noise.device)
        K, Q = self.set.particles, len(q)
        n = noise.at(position=0)
        uniform = (torch.arange(K, dtype=noise.dtype, device=noise.device) + n.at(what="w0").uniform((T * Q, K))) / K  # stratified
        u = (self.process.sigma_u * q).repeat(T)[:, None].expand(T * Q, K)
        b = None if self.obs is None else n.at(what="bias").normal((T * Q, K, self.obs.biases))
        x = self.process.initial(uniform, u, b)
        return Checkpoint(0, x, torch.full((T * Q, K), -math.log(K), dtype=noise.dtype, device=noise.device), torch.zeros(T * Q, dtype=noise.dtype, device=noise.device),
                          (x.W,), torch.arange(K, device=noise.device).expand(T * Q, K)), (q, lw)

    def _rows(self, t, Q):
        """One line per tool to one line per tool and node."""
        return t.repeat_interleave(Q, dim=0)

    def move(self, x, tl, g, noise, Q):
        """Propagate to position g. Returns (state, log transition minus log proposal)."""
        s0, s1 = self._rows(tl.s[:, g - 1:g], Q), self._rows(tl.s[:, g:g + 1], Q)
        d, C = s1 - s0, self._rows(tl.C[:, g], Q)
        n = substeps(float(d.max()), self.set.max_step or self.process.spec.max_step)
        if bool((d < 0).any()):
            raise NumericsError("the timeline runs backwards")
        ratio = torch.zeros_like(x.W)
        h = None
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
                self.record.append(dict(position=g, before=x.map(torch.Tensor.detach), eps=eps, d=d / n, total=d, moves=(d > 0)[:, 0]))
            if h is not None and j == n - 1:
                shift, scale = self.proposal(h, x, d / n, d)
                shift, scale = torch.where(use, shift, torch.zeros_like(shift)), torch.where(use, scale, torch.ones_like(scale))
                eps = self.proposal.draw(shift, scale, at.at(what="tilt")).detach()
                ratio = torch.where(use, standard_log_prob(eps) - self.proposal.log_prob(eps, shift, scale), ratio)
            x = self.process.step(x, s, d / n, at, C, eps)
        return x, ratio

    def evidence(self, tl, g, x, path, Q):
        """(log likelihood [N, K] of what the forecast at g may use, of everything at g)."""
        early = torch.zeros_like(x.W)
        full = early
        if self.obs is not None and self.set.readings and bool(tl.valid[:, g].any()):
            T, R = tl.tools, tl.src.shape[2]
            rows = lambda t: self._rows(t.reshape(T, R, *t.shape[2:]), Q).flatten(0, 1)  # [T Q R, ...]
            many = lambda t: t.repeat_interleave(R, dim=0)
            begin = tl.begin[:, g]
            if bool((begin == g).all()):
                W0 = many(x.W)
            else:
                stack = torch.stack([*path, x.W], dim=0)  # [g+1, N, K]
                idx = self._rows(begin, Q)  # [N, R]
                W0 = stack[idx, torch.arange(len(idx), device=idx.device)[:, None]].flatten(0, 1)
            s = many(self._rows(tl.s[:, g:g + 1], Q))
            s_begin = torch.gather(tl.s, 1, begin)  # [T, R]
            duration = self._rows(tl.s[:, g:g + 1] - s_begin, Q).reshape(-1, 1)
            h = None if tl.h_minus is None else rows(tl.h_minus[:, g])
            ll = self.obs.loglik(self.process, rows(tl.src[:, g]), rows(tl.z[:, g]), rows(tl.valid[:, g]), W0, x.map(many), s, duration, self.baseline, h,
                                 many(self._rows(tl.C[:, g], Q))).reshape(T * Q, R, -1)
            full = ll.sum(1)
            early = (ll * self._rows(tl.early[:, g], Q)[..., None]).sum(1)
        if self.set.grades and tl.grade is not None and bool(tl.grade_valid[:, g].any()):
            # a reading of the wear follows the forecast of its own position
            ok, y = self._rows(tl.grade_valid[:, g:g + 1], Q), self._rows(tl.grade[:, g:g + 1], Q)
            full = full + torch.where(ok, log_grade(torch.where(ok, y, torch.zeros_like(y)), x.W, self.grade_sigma), torch.zeros_like(full))
        return early, full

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
            x, ratio = self.move(c.x, tl, g, noise, Q)
            c = self._update(c, tl, g, x, ratio, noise, Q, out, quad)
        out.recomputed = max(0, G - first) + (start is None)
        out.last = c
        out.log_z_nodes = c.log_z.reshape(T, Q)
        out.log_z = torch.logsumexp(out.log_z_nodes + quad[1], dim=-1)
        return out

    def _update(self, c, tl, g, x, ratio, noise, Q, out, quad):
        early, full = self.evidence(tl, g, x, c.path if g else (), Q)
        prior = c.logw + ratio
        lw = prior + early
        out.early[g] = (x, self.combine(lw, c.log_z, quad, tl.tools))
        lw = prior + full
        z = torch.logsumexp(lw, dim=-1)
        if not bool(torch.isfinite(z).all()):
            lost = [int(i) // Q for i in torch.nonzero(~torch.isfinite(z))[:, 0]]
            if any(lost.count(t) == Q for t in set(lost)):
                raise NumericsError(f"no particle supports the evidence at position {g}")
            # one value of the persistent rate is ruled out: it keeps no weight and its particles only carry on
            lw = torch.where(torch.isfinite(z)[:, None], lw, c.logw)
            z = torch.where(torch.isfinite(z), z, torch.full_like(z, -1e8))
        lw = torch.where(z[:, None] > -1e7, lw - z[:, None], lw - torch.logsumexp(lw, dim=-1, keepdim=True))
        log_z = c.log_z + z
        if self.record and self.record[-1]["position"] == g:
            self.record[-1]["weights"] = torch.exp(self.combine(lw, log_z, quad, tl.tools)).detach()
        ess = torch.exp(-torch.logsumexp(2 * lw.detach(), dim=-1)) / lw.shape[-1]
        out.ess.append(ess.reshape(tl.tools, Q))
        path, ancestor, moves = (*c.path, x.W) if g else (x.W,), c.ancestor, c.moves
        if self.set.rejuvenate or self.set.trace:
            moves = (*moves, (g, x.W.detach(), x.v.detach()))
        low = ess < self.set.threshold
        out.resampled.append(low.reshape(tl.tools, Q))
        if bool(low.any()):
            idx = systematic(lw.detach(), noise.at(position=g, what="resample").uniform((lw.shape[0], 1)))
            idx = torch.where(low[:, None], idx, torch.arange(lw.shape[1], device=lw.device))
            take = lambda t: torch.gather(t, 1, idx if t.dim() == 2 else idx[..., None].expand(*idx.shape, t.shape[-1]))
            x, path, ancestor = x.map(take), tuple(take(w) for w in path), take(ancestor)
            moves = tuple((p, take(w), take(v)) for p, w, v in moves)
            lw = torch.where(low[:, None], torch.full_like(lw, -math.log(lw.shape[1])), lw)
            if self.set.rejuvenate and x.b is not None:
                x, rate = self._move_bias(x, path, moves, tl, g, noise.at(position=g, what="move"), Q, low)
                out.accepted.append(rate)
        c = Checkpoint(g, x, lw, log_z, path, ancestor, moves)
        if self.set.keep == "all":
            out.checkpoints[g] = c
        return c

    @torch.no_grad()
    def _move_bias(self, x, path, moves, tl, g, noise, Q, low):
        """One Metropolis step on the persistent bias coordinates that leaves the posterior of the whole prefix unchanged. The proposal
        b' = sqrt(1 - h^2) b + h e is reversible for their standard normal prior, so only the likelihood of all readings so far enters."""
        def total(state):
            ll = torch.zeros_like(state.W)
            for p, W, v in moves:
                if bool(tl.valid[:, p].any()):
                    ll = ll + self.evidence_of_readings(tl, p, State(W, state.u, v, state.b), path[:p + 1], Q)
            return ll
        h = self.set.step_size
        new = replace(x, b=math.sqrt(1 - h * h) * x.b + h * noise.at(part="b").normal(x.b.shape))
        ok = (torch.log(noise.at(part="accept").uniform(x.W.shape)) < total(new) - total(x)) & low[:, None]
        return replace(x, b=torch.where(ok[..., None], new.b, x.b)), float(ok.double().sum() / (low.sum() * x.W.shape[1]))

    def evidence_of_readings(self, tl, g, x, path, Q):
        keep, self.set = self.set, replace(self.set, grades=False)
        try:
            return self.evidence(tl, g, x, path[:g], Q)[1]
        finally:
            self.set = keep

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
                accepted=float(np.mean(result.accepted)) if result.accepted else None, particles=int(c.logw.shape[1]), nodes=Q)


def trajectories(result, n, noise):
    """n equally weighted whole trajectories per tool: (W [T, n, G], v [T, n, G], u [T, n]). Needs `trace`."""
    c, T = result.last, result.timeline.tools
    lw = Filter.combine(c.logw, c.log_z, result.quadrature, T)
    x, idx = pick(joined(c.x, T), lw, n, noise)
    take = lambda t: torch.gather(t.reshape(T, -1), 1, idx)
    return torch.stack([take(w) for _, w, _ in c.moves], -1), torch.stack([take(v) for *_, v in c.moves], -1), x.u
