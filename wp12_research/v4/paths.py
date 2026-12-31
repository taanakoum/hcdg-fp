"""Future wear, first passage and what a later reading would show, on common paths (V4, II.1, II.4 and II.6).

A path goes on by the generative law alone: no reading, no summary of a reading and no proposal enters it after the cutoff. A4.1 and A4.3 stop at
every time that is asked for. A4.2 is generated on its declared mesh alone, up to the last time, and what lies between is read off the lines of its
cells: the same names give the same path, whatever else is asked for.
"""

import math
from dataclasses import dataclass

import torch

from .dynamics import mesh
from .state import Latent


@dataclass
class Future:
    wear: torch.Tensor  # [N, M, K] um at the offsets
    low: torch.Tensor  # [limit, N, M] ks after the cutoff, bracket of the first passage
    high: torch.Tensor
    discrete: torch.Tensor  # [N, M] log probability of all discrete draws, for the score-function term
    end: Latent


def falls(steps, off):
    """Number [N, K] of the step in which every offset lies, -1 for an offset of zero."""
    at = (torch.cumsum(steps, 1)[:, None] < off[..., None] - 1e-9).sum(-1).clamp_max(max(steps.shape[1] - 1, 0))
    return torch.where(off > 0, at, torch.full_like(at, -1))


def rollout(dyn, x, ctx, s, offsets, noise, limits=(), longest=None, recompute=False, until_passed=False, dwell=None):
    """x: equal draws [N, M] of the state at exposure s [N, 1] ks. offsets: increasing ks after s, a list or [N, K].

    recompute: every step is computed again in the backward pass instead of being kept; the numbers are the same, the memory is that of one
    step. until_passed: only the first passages are wanted, so the walk ends once every path is beyond every limit; the wear at the offsets that
    are left is then that of the last step, a lower bound of paths that never fall."""
    N, M = x.shape
    off = torch.as_tensor(offsets, dtype=torch.float64, device=x.W.device)
    off = off.expand(N, -1) if off.dim() == 2 else off[None].expand(N, -1)
    if bool((off.diff(dim=1) < -1e-12).any()) or bool((off < 0).any()):
        raise ValueError("offsets have to increase from the cutoff on")
    d = dyn.design
    longest = longest or d.max_step
    low = torch.full((len(limits), N, M), math.inf, dtype=torch.float64, device=x.W.device)
    for i, b in enumerate(limits):
        low[i] = torch.where(x.W[..., 0].detach() >= b, torch.zeros((), dtype=torch.float64, device=low.device), low[i])
    high, wear, discrete = low.clone(), [], torch.zeros(N, M, dtype=torch.float64, device=x.W.device)
    s, step_no, here = s.double(), 0, torch.zeros(N, dtype=torch.float64, device=x.W.device)

    def one(x, at, dt, n):
        """(state after dt, log probability of its discrete draws, [(earliest, latest) passage in the step] per limit)."""
        step = dyn.step(x, ctx, at, dt, noise.at(future=n))
        with torch.no_grad():
            hit = [dyn.crossing(x, step, at, dt, b) for b in limits]
        p = torch.gather(step.log_k, -1, step.x.k[..., None])[..., 0] + (0 if step.dW is None else step.dW.discrete)
        return step.x, torch.where(dt > 0, p, torch.zeros_like(p)), hit
    line = d.law == "flow"
    for k in [-1] if line else range(off.shape[1]):
        steps = mesh(s[:, 0] + here, s[:, 0] + off[:, k], longest, longest if line else None)
        if line:
            inside, done, wear = falls(steps, off), 0, [x.W[..., 0]] * off.shape[1]
            due = [sorted({i for row in inside.tolist() for i, v in enumerate(row) if v == j}) for j in range(steps.shape[1])]
        for j in range(steps.shape[1]):
            if until_passed and limits and bool(torch.isfinite(high).all()):
                break
            dt, at = steps[:, j:j + 1], s + here[:, None]
            previous = x.k
            if recompute and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                x, p, hit = checkpoint(one, x, at, dt, step_no, use_reentrant=False, preserve_rng_state=False)
            else:
                x, p, hit = one(x, at, dt, step_no)
            if dwell is not None:
                # Endpoint changes on the solver grid. Include right-censored exposure in time at risk.
                for regime in range(d.regimes):
                    active = (previous == regime) & (dt > 0)
                    dwell[regime, 0] += (active * dt).sum()
                    dwell[regime, 1] += (active & (previous != x.k)).sum()
            for i, (a, z) in enumerate(hit):
                new = torch.isinf(high[i]) & torch.isfinite(z) & (dt > 0)
                low[i], high[i] = torch.where(new, here[:, None] + a, low[i]), torch.where(new, here[:, None] + z, high[i])
            discrete, here, step_no = discrete + p, here + dt[:, 0], step_no + 1
            if line:
                done, c = j + 1, x.cell
                for i in due[j]:
                    share = ((s[:, 0] + off[:, i]) / d.mesh - c.index).clamp(0, 1)[:, None]
                    wear[i] = torch.where(inside[:, i:i + 1] == j, c.left + (c.right - c.left) * share, wear[i])
        if line:  # what the walk did not reach has the wear of its last step
            wear = [torch.where(inside[:, i:i + 1] >= done, x.W[..., 0], v) for i, v in enumerate(wear[:-1])]
        wear.append(x.W[..., 0])
    return Future(torch.stack(wear, -1), low, high, discrete, x)


def draws(x, logw, M, noise):
    """M equal draws from weighted particles, by systematic resampling."""
    from ..smc import systematic
    i = systematic(logw, noise.uniform((len(logw), 1)), M)
    return x.take(i), i


def survival_at(wear, limits, already=None):
    """P(first passage after each offset) = P(wear < limit there), because the wear never falls. [N, limit, K] from [N, M, K]."""
    return torch.stack([(wear < b).double().mean(1) for b in limits], 1)
