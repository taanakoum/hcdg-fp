"""First passage from future paths: smooth for training, hard hits with brackets for reporting (V3.1, 2.4 and C3)."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .process import LIMIT, rollout

EDGES = np.arange(0.0, 15001.0, 60.0)  # s; the grid of steps 5 to 16


def rao_blackwell(process, x, s, ends, noise, limits=(LIMIT,), C=None, w=None, longest=None):
    """P(wear < limit at `ends`) [T, limit, time], with the last Gamma increment before each time integrated exactly.

    Every time uses the state one substep earlier on one common path, so the values fall over time and rise with the limit up to the order
    enforced at the end. Gradients reach wear and rate; the clock and the dispersion are fixed in this stage.
    """
    longest = longest or process.spec.max_step
    s = torch.as_tensor(s, dtype=x.W.dtype, device=x.W.device)
    w = torch.full_like(x.W, 1 / x.W.shape[-1]) if w is None else w
    lim = torch.as_tensor(limits, dtype=x.W.dtype, device=x.W.device)
    out, at, here = [], x, s
    for i, e in enumerate(ends):
        d = (e - here).clamp_min(0) if torch.is_tensor(e) else torch.as_tensor(float(e), dtype=s.dtype, device=s.device) - here
        n = max(1, int(np.ceil(float(d.max()) / longest - 1e-9)))
        for j in range(n - 1):
            at = process.step(at, here, d / n, noise.at(horizon=i, step=j), C)
            here = here + d / n
        p = torch.stack([process.below(at, here, d / n, b, C) for b in lim], dim=1)  # [T, limit, path]
        out.append((p * w[:, None]).sum(-1))
        at = process.step(at, here, d / n, noise.at(horizon=i, step=n - 1), C)
        here = here + d / n
    return ordered(torch.stack(out, dim=-1))


def ordered(p):
    """Values that cannot rise over time. Small violations come from the finite number of paths."""
    return torch.cummin(p, dim=-1).values.clamp(0, 1)


def interval_nll(survival, k, status, floor=1e-12):
    """Negative log probability of what was seen. survival [N, B+1] at the bin edges; k [N] bin of the event, or of the censoring edge;
    status [N]: 1 event in bin k, 0 no event up to edge k. The logarithm of a difference is log S_low + log(1 - S_high / S_low). floor: numerical only;
    where it is reached there is no gradient, so whoever trains with it counts how often (`at_floor`)."""
    lo = torch.gather(survival, 1, k[:, None])[:, 0].clamp_min(floor)
    hi = torch.gather(survival, 1, (k + 1).clamp_max(survival.shape[1] - 1)[:, None])[:, 0]
    out = torch.log(lo) + torch.log(-torch.expm1(torch.log(hi.clamp_min(floor * 1e-3)) - torch.log(lo)).clamp_max(-floor))
    return -torch.where(status > 0, out, torch.log(lo)).clamp_min(math.log(floor))


def at_floor(nll, floor=1e-12):
    """How many of these terms are no longer a probability but the floor."""
    return int((nll.detach() >= -math.log(floor) - 1e-6).sum())


def crossings(process, x, s, horizon, noise, limits=(LIMIT,), C=None, longest=None):
    """First passage of every limit on common paths.

    horizon in ks. Returns (lower, upper) [limit, T, path] in ks after s: the substep in which the path crossed; inf where it did not by the
    horizon, and zero where the limit had been passed already.
    """
    longest = longest or process.spec.max_step
    lim = torch.as_tensor(limits, dtype=x.W.dtype, device=x.W.device)[:, None, None]
    s = torch.as_tensor(s, dtype=x.W.dtype, device=x.W.device)
    past = x.W[None] >= lim
    low = torch.where(past, 0.0, torch.inf).to(x.W.dtype)
    high = low.clone()
    n = max(1, int(np.ceil(horizon / longest - 1e-9)))
    d = torch.full_like(s, horizon / n)
    for j in range(n):
        x = process.step(x, s + d * j, d, noise.at(step=j), C)
        new = (x.W[None] >= lim) & ~past
        low, high = torch.where(new, torch.full_like(low, j * horizon / n), low), torch.where(new, torch.full_like(high, (j + 1) * horizon / n), high)
        past = past | new
        if bool(past.all()):
            break
    return low, high


def survival_from_hits(low, high, edges=EDGES, w=None):
    """P(T > edge) of weighted crossing brackets in ks; inside a bracket the time is spread evenly, an exact time is a bracket without width. [T, edge]"""
    e = torch.as_tensor(np.asarray(edges) / 1000, dtype=low.dtype, device=low.device)
    w = torch.full_like(low, 1 / low.shape[-1]) if w is None else w
    lo, hi = low[..., None], high[..., None]
    never, now = torch.isinf(lo), (hi == 0)
    inside = ((hi - e) / torch.where(hi > lo, hi - lo, torch.full_like(hi, 1e-12))).clamp(0, 1)  # a time that is known exactly is a step
    p = torch.where(never, torch.ones_like(inside), torch.where(now, torch.zeros_like(inside), inside))
    return (p * w[..., None]).sum(-2)


def summary(survival, edges=EDGES, risks=(0.0, 300.0, 600.0)):
    """What is reported from one survival curve. A median that is not reached and a mean with mass beyond the grid are None, not guessed."""
    s, e = np.minimum.accumulate(np.clip(np.asarray(survival, float), 0, 1)), np.asarray(edges, float)
    area = float((0.5 * (s[1:] + s[:-1]) * np.diff(e)).sum())

    def quantile(p):
        if 1 - s[-1] < p:
            return None
        if 1 - s[0] >= p:
            return 0.0
        i = int(np.argmax(1 - s >= p))
        a, b = 1 - s[i - 1], 1 - s[i]
        return float(e[i - 1] + (e[i] - e[i - 1]) * (p - a) / (b - a))
    out = {f"risk_{r:g}": float(1 - np.interp(r, e, s)) for r in risks}
    return out | dict(crossed=float(1 - s[0]), tail=float(s[-1]), restricted_mean=area, mean=area if s[-1] < 1e-3 else None,
                      median=quantile(0.5), **{f"q{100 * p:02.0f}": quantile(p) for p in (0.05, 0.1, 0.25, 0.75, 0.9, 0.95)})


class EndpointBridge(nn.Module):
    """From the physical first passage to the registered smoothed endpoint: cumulative hazards are mapped by a monotone function.

        log H'(t) = a + b log H(t) + c log(1 + t / 600 s),   b, c >= 0

    Fitted on out-of-fold forecasts of the training tools only. The physical curve is reported beside it and never replaced by it.
    """

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([0.0, 0.5413, -4.0], dtype=torch.float64))  # softplus(0.5413) = 1

    def forward(self, survival, edges=EDGES):
        H = -torch.log(survival.clamp(1e-6, 1 - 1e-6))
        t = torch.as_tensor(np.asarray(edges), dtype=survival.dtype, device=survival.device)
        log = self.raw[0] + F.softplus(self.raw[1]) * torch.log(H) + F.softplus(self.raw[2]) * torch.log1p(t / 600)
        return ordered(torch.exp(-torch.exp(log.clamp(-30, 5))))

    def fit(self, survival, remaining, weight, edges=EDGES, steps=200):
        """survival [N, edge] out-of-fold; remaining [N] s; weight [N] sums to one, equal per tool."""
        S = torch.as_tensor(survival, dtype=torch.float64)
        k = torch.as_tensor(np.clip(np.searchsorted(edges, np.asarray(remaining), side="right") - 1, 0, len(edges) - 2))
        w, one = torch.as_tensor(weight, dtype=torch.float64), torch.ones(len(k))
        # five bins share the mass, so that one empty 60 s bin of a finite sample does not decide the fit
        opt = torch.optim.LBFGS(self.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            p = self(S, edges)
            v = (w * interval_nll(_blur(p), k, one, 1e-6)).sum() + 0.02 * (self.raw[0] ** 2 + (F.softplus(self.raw[1]) - 1) ** 2 + F.softplus(self.raw[2]) ** 2)
            v.backward()
            return v
        opt.step(loss)
        return self


def _blur(s, n=2):
    """Survival whose bin masses are averaged with their neighbours; keeps the total."""
    m = torch.cat([s[:, :-1] - s[:, 1:], s[:, -1:]], dim=1)
    k = torch.ones(1, 1, 2 * n + 1, dtype=s.dtype) / (2 * n + 1)
    b = F.conv1d(F.pad(m[:, None], (n, n), mode="replicate"), k)[:, 0]
    b = b / b.sum(-1, keepdim=True)
    return torch.cat([torch.ones_like(b[:, :1]), 1 - torch.cumsum(b, dim=1)], dim=1)[:, :s.shape[1]]


def grid_paths(process, x, s, ends, noise, C=None):
    """Wear on common paths at each of `ends` (ks after s): [T, path, time]."""
    s = torch.as_tensor(s, dtype=x.W.dtype, device=x.W.device)
    return torch.stack([y.W for y, _ in rollout(process, x, s, [s + e for e in ends], noise, C)], dim=-1)
