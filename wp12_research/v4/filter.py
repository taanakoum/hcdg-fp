"""Particles over the released history of a tool (V4, II.5 and II.6).

For every position the particles move there in substeps of at most 0.05 ks, collect the ratio of transition to proposal, and meet every release
group once. Three ways to run the same model:

    particle      normalised weights, systematic resampling below half the effective size; used for every forecast. As a loss it is the negative
                  sum of the log normalisers. The draws of the proposal are held fixed, the choice of ancestors carries no gradient, and a
                  discrete draw contributes log p - stopgrad(log p): its value is zero, its gradient is that of the law. The missing gradient of the
                  ancestors is the known bias of this estimator; `resample=False` removes it for short histories.
    variational   pure flow, no resampling, all continuous draws reparameterised; minimises the mean of Q - L, with a score-function term and a
                  learned baseline for the discrete draws

Both are estimators for one set of evidence and never added to each other. Random numbers are drawn by name (position, step, purpose), so a
state restored from a checkpoint goes on exactly as a run from the beginning.
"""

import math
from dataclasses import dataclass, field, replace

import torch

from ..process import NumericsError
from ..smc import log_grade, systematic
from .dynamics import mesh
from .posterior import How, StartProposal, from_law, interval
from .state import Latent

HISTORY_WIDTH = 128


@dataclass(frozen=True)
class Settings:
    particles: int = 1024
    threshold: float = 0.5  # of the effective sample size
    resample: bool = True
    how: How = How()
    keep: str = "last"  # or "all": a checkpoint after every position
    grades: bool = False  # raw wear readings are evidence: on training tools, and in the measured regime
    readings: bool = True
    max_step: float | None = None
    trace: bool = False  # keep the states at every position
    record: bool = False  # keep what a proposal is trained on
    jumps: bool = False  # keep how much of the wear of every interval came in jumps (A4.3)
    checkpoint_gradients: bool = False  # recompute every interval in the backward pass instead of keeping it


@dataclass(frozen=True)
class Checkpoint:
    position: int
    x: Latent
    logw: torch.Tensor  # [N, P] normalised (particle) or summed (variational)
    log_z: torch.Tensor  # [N]
    ancestor: torch.Tensor  # [N, P] particle at position 0
    lineage: tuple = ()  # wear at every position, re-ordered with the particles
    jumped: tuple = ()  # um of jumps in the interval before every position, re-ordered with them; only where the settings ask for it


@dataclass
class Result:
    last: Checkpoint | None = None
    log_z: torch.Tensor | None = None
    early: dict = field(default_factory=dict)  # position -> (Latent, log weights) from the readings that the forecast of this position may use
    checkpoints: dict = field(default_factory=dict)
    ess: list = field(default_factory=list)  # [N] share of the particles, per position, before resampling
    resampled: list = field(default_factory=list)
    ancestors: list = field(default_factory=list)  # [N] distinct particles of position 0 that are left
    gains: list = field(default_factory=list)  # [N, P] per position: what was added to the log weight
    discrete: list = field(default_factory=list)  # [N, P] per position: log probability of the discrete draws
    lefts: list = field(default_factory=list)  # [N, P, 193] per position, for the baseline of the score-function term
    trace: list = field(default_factory=list)
    records: list = field(default_factory=list)
    start: tuple = ()  # (coordinates, regime) of the start, for the proposal
    first: dict = field(default_factory=dict)  # row -> (start particle, log weight) right after its first readings, for the proposal of the start
    underflow: int = 0
    recomputed: int = 0


class Filter:
    """dynamics, emission, proposal: the parts of a model. grade: (sd in um, degrees of freedom) of a raw wear reading."""

    def __init__(self, dynamics, emission=None, proposal=None, settings=Settings(), grade=(8.0, 5.0)):
        self.dyn, self.emission, self.proposal, self.set, self.grade = dynamics, emission, proposal, settings, grade
        self.mode = "variational" if settings.how.path else "particle"

    def context(self, tl, g):
        C = tl.C[:, g]
        return self.dyn.context(C.to(self.dyn.dtype))

    def begin(self, tl, noise):
        N, P = len(tl.s), self.set.particles
        n, ctx = noise.at(position=0), self.context(tl, 0)
        start = None if self.proposal is None else self.proposal.start
        there = tl.fresh.any(1) if self.set.readings else torch.zeros(N, dtype=torch.bool, device=tl.s.device)
        if start is None:
            x, k, draw = StartProposal.draw(_Size(self.dyn.prior.size), self.dyn.prior, None, there, ctx, P, n, replace(self.set.how, guided=False))
        else:
            x, k, draw = start.draw(self.dyn.prior, tl.first, there, ctx, P, n, self.set.how)
        latent = self.dyn.prior.unpack(x, k, self.dyn.dtype)
        if self.emission is not None:
            latent = replace(latent, bias=self.emission.start((N, P), n))
        logw, log_z, _ = self.weigh(torch.full((N, P), -math.log(P), dtype=torch.float64, device=tl.s.device) if self.mode == "particle" else torch.zeros(N, P, dtype=torch.float64, device=tl.s.device),
                                    draw.ratio, torch.zeros(N, dtype=torch.float64, device=tl.s.device))
        return Checkpoint(0, latent, logw, log_z, torch.arange(P, device=tl.s.device).expand(N, P), (latent.W[..., 0],), (torch.zeros_like(latent.W[..., 0]),) if self.set.jumps else ()), draw, (x, k)

    def weigh(self, logw, gain, log_z):
        """(new log weights, new log normaliser, relative effective sample size)."""
        a = logw + gain
        if self.mode == "variational":
            return a, log_z, None
        z = torch.logsumexp(a, -1)
        if not bool(torch.isfinite(z).all()):
            raise NumericsError(f"no particle supports the readings of rows {torch.nonzero(~torch.isfinite(z))[:, 0].tolist()}")
        logw = a - z[:, None]
        return logw, log_z + z, torch.exp(-torch.logsumexp(2 * logw.detach(), -1)) / a.shape[-1]

    def move(self, x, tl, g, ctx, noise):
        """(state at position g before its readings, [N, P] log ratio, [N, P] log probability of the discrete draws, records, lost draws, features of the left
        state, [N, P] um of jumps)."""
        s0, s1 = tl.s[:, g - 1], tl.s[:, g]
        d = self.dyn.design
        steps = mesh(s0, s1, self.set.max_step or d.max_step, (self.set.max_step or d.max_step) if d.law == "flow" else None)
        fresh = tl.there[:, g].any(-1).any(-1) if self.set.readings else torch.zeros(len(s0), dtype=torch.bool, device=s0.device)
        ratio = torch.zeros(x.shape, dtype=torch.float64, device=s0.device)
        discrete, records, s, lost, left, jumped = torch.zeros_like(ratio), [], s0, 0, None, torch.zeros_like(ratio)
        for j in range(steps.shape[1]):
            dt, at = steps[:, j], noise.at(position=g, step=j)
            use = (fresh & (dt > 0))[:, None]
            meta = interval(dt, s1 - s, s1 - s0, s, fresh)
            settle, before, chosen = None, x, None
            if self.proposal is not None and tl.h_plus is not None:
                def choose(heads, log_k):
                    nonlocal settle, chosen
                    chosen, settle = self.proposal.path.choose(heads, log_k, tl.h_plus[:, g], use, meta, at, self.set.how)
                    return chosen
                step = self.dyn.step(x, ctx, s[:, None], dt[:, None], at, choose)
                draw = settle(step.dW)
                ratio, discrete = ratio + draw.ratio, discrete + draw.discrete
            else:
                step = self.dyn.step(x, ctx, s[:, None], dt[:, None], at)
                k = step.x.k
                p = torch.gather(step.log_k, -1, k[..., None])[..., 0] + (0 if step.dW is None else step.dW.discrete)
                p = torch.where((dt > 0)[:, None], p, torch.zeros_like(p))
                ratio, discrete = ratio + from_law(p, self.set.how), discrete + p
            left = step.heads.b if left is None else left
            lost += 0 if step.dW is None else step.dW.underflow
            if self.set.jumps and step.dW is not None and step.dW.sizes is not None:
                jumped = jumped + step.dW.sizes.sum(-1)
            if self.set.record and bool(use.any()):
                records.append(dict(position=g, b=step.heads.b.detach(), log_k=step.log_k.detach(), meta=meta, use=use[:, 0], before=before.detach(), k=step.x.k, d=dt, s=s, xi=None if chosen is None else chosen.xi.detach()))
            x, s = step.x, s + dt
        return x, ratio, discrete, records, lost, left, jumped

    def evidence(self, x, tl, g, ctx, noise):
        """(gain from the groups the forecast may use, state then, gain from all groups, state then, [N, P] log probability of the draws behind the lasting error)."""
        early = full = discrete = torch.zeros(x.shape, dtype=torch.float64, device=x.W.device)
        x_early = x
        if self.set.grades and bool(tl.graded[:, g].any()):
            ll = log_grade(tl.grade[:, g:g + 1], x.W[..., 0], self.grade[0], self.grade[1])
            early = full = torch.where(tl.graded[:, g:g + 1], ll, torch.zeros_like(ll))
        if self.set.readings and self.emission is not None and bool(tl.there[:, g].any()):
            h = self.dyn.heads(x, ctx)
            speed = self.dyn.speed(h)
            for n in range(tl.there.shape[2]):
                there = tl.there[:, g, n]
                if not bool(there.any()):
                    continue
                lo = None if tl.h_minus is None else tl.h_minus[:, g, n]
                ll, bias, drawn = self.emission(tl.y[:, g, n], there, tl.view[:, g, n], x.W[..., 0], speed, tl.s[:, g:g + 1], h.b, lo, x.bias, noise.at(position=g, group=n))
                ll, discrete = ll + from_law(drawn, self.set.how), discrete + drawn
                x, full, soon = replace(x, bias=bias), full + ll, tl.early[:, g, n][:, None]
                early = early + torch.where(soon, ll, torch.zeros_like(ll))
                x_early = Latent.where(soon, x, x_early)
        return early, x_early, full, x, discrete

    def interval(self, c, tl, g, noise):
        """One position: move, meet the readings. Pure apart from its arguments, so that the backward pass can repeat it."""
        ctx = self.context(tl, g)
        x, ratio, discrete, records, lost, left, jumped = self.move(c.x, tl, g, ctx, noise)
        early, x_early, full, x, drawn = self.evidence(x, tl, g, ctx, noise)
        return x, ratio + full, discrete + drawn, records, lost, left, ratio + early, x_early, jumped

    def run(self, tl, noise, start=None, stop=None, wanted=()):
        """The filter over positions start + 1 .. stop. wanted: positions at which the state for a forecast is kept."""
        out = Result()
        if start is None:
            c, draw, out.start = self.begin(tl, noise)
            out.gains, out.discrete = [draw.ratio], [draw.discrete]
            if 0 in wanted:
                out.early[0] = c.x, c.logw
            if self.set.keep == "all":
                out.checkpoints[0] = c
        else:
            c = start
        for g in range(c.position + 1, (tl.s.shape[1] - 1 if stop is None else stop) + 1):
            if self.set.checkpoint_gradients and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                got = checkpoint(self.interval, c, tl, g, noise, use_reentrant=False, preserve_rng_state=False)
            else:
                got = self.interval(c, tl, g, noise)
            x, gain, discrete, records, lost, left, early, x_early, jump = got
            if g in wanted:
                a = self.weigh(c.logw, early, c.log_z)
                out.early[g] = x_early, a[0]
            logw, log_z, ess = self.weigh(c.logw, gain, c.log_z)
            ancestor, lineage, jumped = c.ancestor, (*c.lineage, x.W[..., 0]), (*c.jumped, jump) if self.set.jumps else ()
            for r in records:
                out.records.append(dict(r, logw=logw.detach()))
            if self.set.record and self.set.readings:
                for n in torch.nonzero(tl.fresh[:, g])[:, 0].tolist():
                    out.first.setdefault(n, (ancestor[n], logw[n].detach()))
            out.underflow, out.recomputed = out.underflow + lost, out.recomputed + 1
            out.gains.append(gain)
            out.discrete.append(discrete)
            out.lefts.append(None if left is None else left.detach())
            if ess is not None:
                again = (ess < self.set.threshold) & self.set.resample
                out.ess.append(ess)
                out.resampled.append(again)
                if bool(again.any()):
                    i = systematic(logw.detach(), noise.at(position=g, what="resample").uniform((len(logw), 1)))
                    i = torch.where(again[:, None], i, torch.arange(i.shape[1], device=i.device))
                    x, ancestor = x.take(i), torch.gather(ancestor, 1, i)
                    lineage, jumped = (tuple(torch.gather(t, 1, i) for t in v) for v in (lineage, jumped))
                    logw = torch.where(again[:, None], torch.full_like(logw, -math.log(logw.shape[1])), logw)
                out.ancestors.append(torch.tensor([len(torch.unique(a)) for a in ancestor]))
            if self.set.trace:
                out.trace.append((x, logw, log_z))
            c = Checkpoint(g, x, logw, log_z, ancestor, lineage, jumped)
            if self.set.keep == "all":
                out.checkpoints[g] = c
        out.last, out.log_z = c, c.log_z
        return out


class _Size:
    """Just enough of a start proposal to draw from the prior."""
    def __init__(self, size):
        self.size = size


class Session:
    """One tool over time. A late or replaced reading belongs where it was made: the state before it is restored, the affected suffix is run
    again, and the weight of everything after it is replaced, not added (V4, II.5). Forecasts that were already sealed are never touched."""

    def __init__(self, filter, noise):
        self.filter = Filter(filter.dyn, filter.emission, filter.proposal, replace(filter.set, keep="all"), filter.grade)
        self.noise, self.keys, self.states = noise, (), {}

    def advance(self, tl):
        if len(tl.s) != 1 or len(tl.keys) != tl.s.shape[1]:
            raise ValueError("a session follows one tool, position by position")
        k = 0
        while k < min(len(self.keys), len(tl.keys)) and self.keys[k] == tl.keys[k] and k in self.states:
            k += 1
        out = self.filter.run(tl, self.noise, self.states[k - 1] if k else None)
        self.states = {p: c for p, c in self.states.items() if p < k} | out.checkpoints
        self.keys = tl.keys
        return out


def sizes(result):
    """Diagnostics of one run, over positions and rows."""
    if not result.ess:
        return {}
    e = torch.stack(result.ess)
    return dict(ess_min=float(e.min()), ess_mean=float(e.mean()), resampled=float(torch.stack(result.resampled).double().mean()),
                ancestors_last=int(result.ancestors[-1].min()), underflow=result.underflow)
