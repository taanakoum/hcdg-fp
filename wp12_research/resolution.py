"""One long step instead of many short ones (V3.1, 4.1). The fine process is the scientific target; this operator only approximates it.

It is trained with its own optimizer against detached fine samples. Its error is reported in probabilities and quantiles, and no physical
parameter ever receives a gradient from it.
"""

import time

import torch
from torch import nn
from torch.nn import functional as F

from .path_scores import energy
from .process import W_SCALE, State, rollout


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.b, self.norm = nn.Linear(width, width), nn.Linear(width, width), nn.LayerNorm(width)

    def forward(self, x):
        return x + self.b(F.silu(self.a(self.norm(x))))


class CoarseOperator(nn.Module):
    """(state, start exposure, duration, context, innovations) -> state. The wear increment is positive and scales with the duration; at
    duration zero the state is returned unchanged."""

    def __init__(self, contexts=0, innovations=4, width=128, blocks=4, dtype=torch.float64):
        super().__init__()
        self.innovations = innovations
        self.enter = nn.Linear(6 + contexts + innovations, width)
        self.blocks = nn.Sequential(*[Residual(width) for _ in range(blocks)])
        self.leave = nn.Linear(width, 2)
        self.to(dtype)
        with torch.no_grad():
            self.leave.weight.mul_(0.05)
            self.leave.bias.copy_(torch.tensor([0.5413, 0.0]))

    def forward(self, process, x, s, d, noise, C=None):
        d = torch.as_tensor(d, dtype=x.W.dtype, device=x.W.device).expand(x.W.shape[0], 1)
        s = torch.as_tensor(s, dtype=x.W.dtype, device=x.W.device).expand(x.W.shape[0], 1)
        z = noise.normal((*x.W.shape, self.innovations))
        log_mean = torch.log(process.rate(x.u, x.v, C)) + torch.log((process.elapsed(s, d) / d.clamp_min(1e-12)).clamp_min(1e-12))
        a = [x.W / W_SCALE, x.v, log_mean - process.mu, s.expand(x.W.shape), d.expand(x.W.shape), torch.sqrt(d).expand(x.W.shape)]
        a = torch.cat([torch.stack(a, dim=-1), z] + ([] if C is None or not C.shape[-1] else [C[:, None].expand(*x.W.shape, C.shape[-1])]), dim=-1)
        g, dv = self.leave(self.blocks(self.enter(a))).unbind(-1)
        moved = State(x.W + d * torch.exp(log_mean) * F.softplus(g), x.u, x.v + torch.sqrt(d) * dv, x.b)
        still = d <= 0
        return State(torch.where(still, x.W, moved.W), x.u, torch.where(still, x.v, moved.v), x.b)


def scales(process, x, s, d, C):
    r = process.rate(x.u, x.v, C) * process.elapsed(s, d)
    return torch.stack([r.mean(-1).detach().clamp_min(1.0), torch.full_like(r[:, 0], 0.3)], dim=-1)


def starts(process, rows, noise, longest):
    """Start states over the range the filter visits: wear 0 to 150 um, rates from the prior, exposure 0 to 6 ks, durations 0.02 to `longest`."""
    n = noise.at(what="starts")
    s, d = 6 * n.uniform((rows, 1)), 0.02 + (longest - 0.02) * n.uniform((rows, 1))
    one = lambda t: t
    x = State(150 * n.uniform((rows, 1)), process.sigma_u * n.normal((rows, 1)), 0.3 * n.normal((rows, 1)))
    return x.map(one), s, d


def train(process, operator, noise, steps=300, rows=64, paths=64, longest=0.8, lr=3e-4, contexts=0):
    """Energy distance between joint (wear, rate) after a long step and the detached fine reference. Returns the loss history."""
    opt = torch.optim.AdamW(operator.parameters(), lr=lr, weight_decay=1e-3)
    held = [p.requires_grad for p in process.parameters()]
    history = []
    for p in process.parameters():
        p.requires_grad_(False)
    try:
        for k in range(steps):
            at = noise.at(update=k)
            x, s, d = starts(process, rows, at, longest)
            C = at.at(what="context").normal((rows, contexts)) if contexts else None
            many = x.map(lambda t: t.expand(rows, paths))
            with torch.no_grad():
                fine = rollout(process, many, s, [s + d], at.at(what="fine"), C)[0][0]
            out = operator(process, many, s, d, at.at(what="coarse"), C)
            sc = scales(process, many, s, d, C)
            a, b = (torch.stack([y.W - x.W, y.v], dim=-1) / sc[:, None] for y in (out, fine))
            valid = torch.ones(rows, 2, dtype=torch.bool)
            one = torch.ones(2, dtype=a.dtype)
            loss = torch.stack([energy(a, b[:, i], valid, one) for i in range(0, paths, 4)]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(operator.parameters(), 1.0)
            opt.step()
            history.append(float(loss.detach()))
    finally:
        for p, h in zip(process.parameters(), held):
            p.requires_grad_(h)
    return history


@torch.no_grad()
def compare(process, step, x, s, d, noise, limits, paths=4096, C=None):
    """Error of `step(x, s, d, noise)` against the fine reference: largest gap in P(wear < limit), quantile gaps in um, time of both."""
    many = x.map(lambda t: t.expand(t.shape[0], paths))
    t0 = time.perf_counter()
    fine = rollout(process, many, s, [s + d], noise.at(what="fine"), C, longest=process.spec.max_step / 4)[0][0]
    t1 = time.perf_counter()
    out = step(many, s, d, noise.at(what="other"))
    t2 = time.perf_counter()
    q = torch.tensor([0.05, 0.5, 0.95], dtype=x.W.dtype)
    gap = max(float(((fine.W < b).double().mean(-1) - (out.W < b).double().mean(-1)).abs().max()) for b in limits)
    return dict(probability=gap, quantiles_um=[float(v) for v in (torch.quantile(fine.W, q, dim=-1) - torch.quantile(out.W, q, dim=-1)).abs().amax(-1)],
                mean_um=float((fine.W.mean(-1) - out.W.mean(-1)).abs().max()), rate=float((fine.v.mean(-1) - out.v.mean(-1)).abs().max()), fine_s=t1 - t0, other_s=t2 - t1)


def fixed_substeps(process, n, C=None):
    """The physical law with exactly n substeps, whatever the length."""
    def go(x, s, d, noise):
        for j in range(n):
            x = process.step(x, s + d * j / n, d / n, noise.at(step=j), C)
        return x
    return go
