"""The competitors of V3.1, C2: total life read directly from force, a density ratio on top of the physical path, and a gated mixture.

They are fitted and reported on their own. None of them enters the primary model.

    direct    log total life ~ N(b x, tau) with x from the force record so far, given that the tool still works
    ratio     physical path without force, times  R_b = P(T in b | force, H) / P(T in b | H)  at the crossing of each path
    mixture   weights of whole forecasts, a small softmax on what is known before the query, shrunk to one set of weights

Total life here is the crossing of the latent wear of a training tool, given all of its raw readings. So the ratio and the path speak about
the same event; the registered smoothed endpoint is reached by the bridge, as for every other candidate.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn import functional as F

from p14_common.contracts import ContractError, digest

from .evaluate import GRID, Forecaster, supported
from .observations import _equal
from .process import Noise, State, rollout
from .readers import Ridge, flat
from .smc import pick
from .survival import EDGES, crossings, summary

BINS = np.array([0, 300, 600, 900, 1500, 2100, 3000, 4500, 6000, 9000, np.inf]) / 1000  # ks of remaining life; the last bin is the tail
PENALTIES, SPREADS, SHARES = (0.1, 1.0, 10.0, 100.0), (1.0, 1.25, 1.5, 2.0), (0.0, 0.25, 0.5, 0.75, 1.0)


def log_normal_sf(z):
    return torch.special.log_ndtr(-z)


@dataclass
class LifeLaw:
    """log T given x is normal, cut off at the present exposure."""
    mean: np.ndarray
    sd: np.ndarray
    beta: np.ndarray  # intercept first
    tau: float
    penalty: float = 0.0
    spread: float = 1.0

    def location(self, x):
        return self.beta[0] + (np.asarray(x, float) - self.mean) / self.sd @ self.beta[1:]

    def survival(self, x, s, ends):
        """P(T > s + ends | T > s, x). x [N, F], s [N] ks, ends [N, K] or [K] ks. Returns [N, K]."""
        m = torch.as_tensor(np.atleast_1d(self.location(x)))[:, None]
        s = torch.as_tensor(np.asarray(s, float)).reshape(-1, 1)
        z = lambda t: (torch.log(t.clamp_min(1e-6)) - m) / self.tau
        return torch.exp(log_normal_sf(z(s + torch.as_tensor(np.asarray(ends, float)))) - log_normal_sf(z(s))).numpy()

    def bins(self, x, s):
        p = self.survival(x, s, BINS[None])
        return p[:, :-1] - p[:, 1:]


def fit_law(x, y, s, tool, penalty):
    """Maximum of the cut-off likelihood with a normal prior on the slopes; every tool counts once."""
    mean, sd, w = x.mean(0), np.maximum(x.std(0), 1e-6), torch.as_tensor(_equal(tool) * len(np.unique(tool)))
    X, Y, ls = torch.as_tensor((x - mean) / sd), torch.as_tensor(y), torch.log(torch.as_tensor(s).clamp_min(1e-6))
    beta, raw = torch.zeros(X.shape[1] + 1, dtype=torch.float64, requires_grad=True), torch.tensor(math.log(0.3), dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        beta[0] = (w * Y).sum() / w.sum()
    opt = torch.optim.LBFGS([beta, raw], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        tau = torch.exp(raw) + 0.05  # a handful of tools cannot support a narrower law
        m = beta[0] + X @ beta[1:]
        v = (w * (torch.log(tau) + 0.5 * ((Y - m) / tau) ** 2 + log_normal_sf((ls - m) / tau))).sum() + 0.5 * penalty * (beta[1:] ** 2).sum() + 2 * (raw - math.log(0.3)) ** 2
        v.backward()
        return v
    opt.step(loss)
    return LifeLaw(mean, sd, beta.detach().numpy(), float(torch.exp(raw.detach()) + 0.05), penalty)


def life_nll(law, x, y, s):
    """Negative log probability of the coarse bin of the end."""
    k = np.clip(np.searchsorted(BINS, np.exp(y) - s, side="right") - 1, 0, len(BINS) - 2)
    return -np.log(np.maximum(law.bins(x, s)[np.arange(len(y)), k], 1e-4))


def select_law(x, y, s, tool):
    """(law on all tools, out-of-tool bins [n, B]): slope penalty and spread are chosen on tools left out one by one."""
    names, best = np.unique(tool), None
    for p in PENALTIES:
        fits = {t: fit_law(x[tool != t], y[tool != t], s[tool != t], tool[tool != t], p) for t in names}
        for k in SPREADS:
            loss = np.mean([life_nll(replace(fits[t], tau=fits[t].tau * k), x[tool == t], y[tool == t], s[tool == t]).mean() for t in names])
            if best is None or loss < best[0] - 1e-9:
                best = loss, p, k, {t: replace(f, tau=f.tau * k) for t, f in fits.items()}
    _, p, k, fits = best
    out = np.zeros((len(y), len(BINS) - 1))
    for t in names:
        out[tool == t] = fits[t].bins(x[tool == t], s[tool == t])
    law = fit_law(x, y, s, tool, p)
    return replace(law, tau=law.tau * k, spread=k), out


def ratio(numerator, denominator, share):
    """R per bin, [n, B]. A bin the denominator does not support says nothing; share < 1 pulls every ratio to one."""
    ok = denominator > 1e-3
    return np.where(ok, np.where(ok, np.maximum(numerator, 1e-6), 1.0) / np.where(ok, denominator, 1.0), 1.0) ** share


@dataclass
class LifeEvidence:
    """Everything the competitors know about total life. Fitted on training tools only."""
    source: int
    ridge: object
    centre: float  # reading where there is no recording yet
    direct: LifeLaw
    with_force: LifeLaw
    without: LifeLaw
    share: float
    report: dict

    def features(self, events, prox, tokens, position=None):
        """(H, H with force, whether there is any force) at a position; the last one by default."""
        g = len(events.s) - 1 if position is None else position
        i = np.flatnonzero((events.src == self.source) & (events.at <= g))
        read = self.ridge(np.stack([flat(tokens[events.ids[j]]) for j in i]))[:, 0] if len(i) else np.zeros(0)
        return history(events, prox, self.source, g, float(read.mean()) if len(read) else self.centre, len(read))


def history(events, prox, source, g, reading, n):
    s = events.s[g]
    i = np.flatnonzero((events.src != source) & (events.at <= g) & np.isfinite(prox.z[:, 0]))
    if len(i):
        i = i[events.at[i] == events.at[i].max()]
        w = 1 / prox.sd[i, 0] ** 2
        level, at = float((w * prox.z[i, 0]).sum() / w.sum()), events.s[events.at[i[0]]]
    else:
        level, at = 30.0, 0.0  # nothing seen: the wear of a new tool
    H = [math.log(s + 0.1), math.log(max(level, 10.0) / 100), math.log((at + 0.2) / max(level - 15.0, 5.0) * 100)]  # exposure, wear, exposure per wear
    return np.array(H), np.array([*H, reading]), n


def fit_life(data, prox, crossing, source="force"):
    """crossing: [tools] ks, first passage of the latent wear given all raw readings; nan where the record ends before it."""
    if np.isfinite(crossing).sum() < 4:
        raise ContractError("fewer than four training tools reached the limit; a life law cannot be left out and fitted")
    k = data.sources.index(source)
    where = [(t, i) for t, e in enumerate(data.events) for i in np.flatnonzero(e.src == k) if np.isfinite(crossing[t])]
    tool = np.array([t for t, _ in where])
    X = np.stack([flat(data.store[data.events[t].ids[i]]) for t, i in where])
    y = np.log(crossing[tool])[:, None]
    read = np.zeros(len(where))
    for t in np.unique(tool):
        b = tool == t
        read[b] = Ridge().fit(X[~b], y[~b], tool[~b])(X[b])[:, 0]
    ridge = Ridge().fit(X, y, tool)
    centre = float(np.log(crossing[np.isfinite(crossing)]).mean())
    rows = []
    for t, e in enumerate(data.events):
        if not np.isfinite(crossing[t]):
            continue
        mine, at = read[tool == t], np.array([e.at[i] for a, i in where if a == t])
        for g in e.passes:
            if e.s[g] < crossing[t]:
                r = mine[at <= g]
                h, hx, n = history(e, prox[t], k, g, float(r.mean()) if len(r) else centre, len(r))
                rows.append((t, e.s[g], n, h, hx))
    tool, s, n = (np.array([r[j] for r in rows]) for j in (0, 1, 2))
    H, HX, y = np.stack([r[3] for r in rows]), np.stack([r[4] for r in rows]), np.log(crossing[tool])
    direct, d = select_law(HX[:, 3:], y, s, tool)
    num, a = select_law(HX, y, s, tool)
    den, b = select_law(H, y, s, tool)
    at = np.clip(np.searchsorted(BINS, np.exp(y) - s, side="right") - 1, 0, len(BINS) - 2)
    w, score = _equal(tool), {}
    for share in SHARES:
        q = b * np.where((n > 0)[:, None], ratio(a, b, share), 1.0)
        score[share] = float(-(w * np.log(np.maximum(q[np.arange(len(y)), at] / q.sum(1), 1e-4))).sum())
    nll = lambda q: round(float(-(w * np.log(np.maximum(q[np.arange(len(y)), at], 1e-4))).sum()), 4)
    share = min(score, key=score.get)
    return LifeEvidence(k, ridge, centre, direct, num, den, share, dict(share=share, by_share=score, direct=nll(d), with_force=nll(a), without=nll(b), tools=int(len(np.unique(tool)))))


# forecasts

NEAR = tuple(sorted({float(v) for v in GRID[1:]} | {float(v) for v in (*range(25, 900, 25), *range(900, 3250, 50))}))  # s; fine enough to see the first passage


def joint_paths(process, y, s, horizon, noise, limits, C):
    """Wear and first passage on the SAME path: ([M, len(GRID) - 1] um, lower and upper [limit, 1, M] ks)."""
    ends = torch.as_tensor(np.array(NEAR) / 1000)
    wear, x = [], y
    for x, _ in rollout(process, y, s, [s + e for e in ends], noise.at(what="path"), C):
        wear.append(x.W)
    wear = torch.stack(wear, -1)  # [1, M, ends]
    lim = torch.as_tensor(limits, dtype=wear.dtype)[:, None, None]
    over = (y.W[None] >= lim)[..., None]
    hit = torch.cat([over, wear[None] >= lim[..., None]], -1)  # [limit, 1, M, 1 + ends]
    first = torch.where(hit.any(-1), hit.int().argmax(-1), torch.tensor(-1))
    edge = torch.cat([torch.zeros(1, dtype=wear.dtype), ends])
    far_low, far_high = crossings(process, x, s + ends[-1], horizon - float(ends[-1]), noise.at(what="life"), limits, C, longest=max(process.spec.max_step, 0.1))
    low = torch.where(first < 0, far_low + ends[-1], edge[(first - 1).clamp_min(0)])
    high = torch.where(first < 0, far_high + ends[-1], edge[first.clamp_min(0)])
    keep = [NEAR.index(float(v)) for v in GRID[1:]]
    return wear[0][:, keep], low, high


class Reweighted(Forecaster):
    """Paths of the physical law, each weighted by what force says about the bin in which it fails."""

    def __init__(self, parts, store, life, mode, **about):
        """mode 'ratio': parts must not use force themselves (`Parts.absent`). mode 'direct': the process alone, conditioned to end as the direct law says."""
        super().__init__(parts, store, **about)
        if mode == "ratio" and life.source not in parts.absent:
            raise ValueError("force would count twice: in the path and in the ratio")
        self.life, self.mode = life, mode

    def present(self, prefix):
        out = super().present(prefix)
        if self.mode == "ratio":
            return out
        x, lw, y, anchor, rest = out  # the direct law speaks about tools that still work
        alive = x.W < 110.0
        if not bool(alive.any()):
            raise ArithmeticError("the process has no path below the limit at this exposure")
        lw = torch.where(alive, lw, torch.full_like(lw, -torch.inf))
        lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        y, _ = pick(x, lw, self.draws, Noise(self.parts.seed, self.device, query=prefix.query.query_id, stage="forecast").at(what="alive"))
        return x, lw, y, anchor, rest

    def curves(self, survival, s):
        """The direct law gives its own curve for the limit; the paths only supply the wear on the way."""
        if self.mode == "ratio":
            return survival
        own = self.life.direct.survival(self.life.features(*self.whole)[1][None, 3:], [s], EDGES[None] / 1000)[0]
        return torch.stack([torch.minimum(survival[0], torch.as_tensor(own)), torch.as_tensor(own), torch.maximum(survival[2], torch.as_tensor(own))])

    def future(self, y, tl, noise):
        p, s, C = self.parts, tl.s[:, -1:], tl.C[:, -1]
        path, low, high = joint_paths(p.process, y, s, self.horizon, noise, (90.0, 110.0, 130.0), C)
        H, HX, n = self.life.features(*self.whole)
        at = float(s[0, 0])
        # the bin of each path by the middle of its bracket; a path beyond the horizon lies in the tail
        mid = np.nan_to_num((0.5 * (low[1, 0] + high[1, 0])).numpy(), posinf=1e9)
        k = np.clip(np.searchsorted(BINS, mid, side="right") - 1, 0, len(BINS) - 2)
        over = (y.W[0] >= 110.0).numpy()
        if self.mode == "ratio":
            if not n:
                return y, path, low, high
            R = ratio(self.life.with_force.bins(HX[None], [at]), self.life.without.bins(H[None], [at]), self.life.share)[0]
        else:
            goal = self.life.direct.bins(HX[None, 3:], [at])[0]
            have = np.bincount(k[~over], minlength=len(goal)) / max((~over).sum(), 1)
            R = np.where(have > 0, goal / np.maximum(have, 1e-12), 0.0)
        w = R[k] * (1.0 if self.mode == "ratio" else ~over)
        if not w.sum() > 0:
            raise ArithmeticError("no path ends where the life law puts its mass")
        # systematic draw, one common order for wear, rate and end
        c = np.cumsum(w / w.sum())
        i = torch.as_tensor(np.minimum(np.searchsorted(c, (np.arange(len(w)) + float(noise.at(what="tilt").uniform((1, 1)))) / len(w)), len(w) - 1))
        self.last = dict(ratio=R, effective=float(w.sum() ** 2 / (w ** 2).sum()))
        return y.map(lambda v: v[:, i]), path[i], low[:, :, i], high[:, :, i]


# mixture of whole forecasts

@dataclass
class Gate:
    """Weights [n, component] from what is known at the query. slopes zero: one set of weights for all."""
    mean: np.ndarray
    sd: np.ndarray
    bias: np.ndarray
    slope: np.ndarray
    penalty: float
    report: dict

    def __call__(self, x):
        z = self.bias + (np.asarray(x, float) - self.mean) / self.sd @ self.slope
        z = z - z.max(-1, keepdims=True)
        return np.exp(z) / np.exp(z).sum(-1, keepdims=True)


def _gate(x, p, w, penalty):
    """p [n, component]: probability each component gave to what happened."""
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
    X, P, W = torch.as_tensor((x - mean) / sd), torch.as_tensor(np.maximum(p, 1e-6)), torch.as_tensor(w)
    a, b = torch.zeros(P.shape[1], dtype=torch.float64, requires_grad=True), torch.zeros(X.shape[1], P.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        v = -(W * torch.logsumexp(F.log_softmax(a + X @ b * (0.0 if math.isinf(penalty) else 1.0), 1) + torch.log(P), 1)).sum() + 0.01 * (a ** 2).sum()
        v = v + (0.0 if math.isinf(penalty) else penalty * (b ** 2).sum())
        v.backward()
        return v
    opt.step(loss)
    return Gate(mean, sd, a.detach().numpy(), b.detach().numpy() * (0.0 if math.isinf(penalty) else 1.0), penalty, {})


def fit_gate(x, p, tool):
    """Slope penalty by tools left out, infinity (one set of weights) included. Reports the out-of-tool score of the gate and its rivals."""
    names, w = np.unique(tool), _equal(tool)
    out = {}
    for penalty in (math.inf, 1.0, 0.1, 0.01):
        q = np.zeros(len(p))
        for t in names:
            i = tool == t
            q[i] = (_gate(x[~i], p[~i], _equal(tool[~i]), penalty)(x[i]) * p[i]).sum(1)
        out[penalty] = float(-(w * np.log(np.maximum(q, 1e-6))).sum())
    best = min(out, key=lambda k: (round(out[k], 6), -k))
    score = lambda q: float(-(w * np.log(np.maximum(q, 1e-6))).sum())
    g = _gate(x, p, w, best)
    g.report = dict(penalty=str(best), by_penalty={str(k): v for k, v in out.items()}, equal=score(p.mean(1)), single=[score(p[:, j]) for j in range(p.shape[1])],
                    fixed=int(np.argmin([score(p[:, j]) for j in range(p.shape[1])])))
    return g


def gate_inputs(s, curves):
    """[4]: exposure, width of the path forecast, disagreement of path and direct law, disagreement of path and ratio. curves: survival of each component."""
    v = [summary(c) for c in curves]
    mid = [max(q["restricted_mean"], 30.0) for q in v]
    wide = (v[0]["q95"] or 15000.0) - (v[0]["q05"] or 0.0)
    return np.array([math.log(s + 0.1), math.log(max(wide, 30.0) / mid[0]), math.log(mid[1] / mid[0]), math.log(mid[2] / mid[0])])


class Mixture:
    """Whole forecasts of several mechanisms, weighted by a gate fitted on training tools that no component had seen."""

    def __init__(self, parts, gate):
        """parts: forecasters, the physical one first."""
        self.parts, self.gate = parts, gate
        a = parts[0]
        self.scope, self.config_digest, self.seed, self.digest = a.scope, a.config_digest, a.seed, digest([p.digest for p in parts] + [gate.bias.tolist(), gate.slope.tolist()])

    def forecast(self, prefix, scenario, rng):
        every = [f.forecast(prefix, scenario, rng) for f in self.parts]
        x = gate_inputs(prefix.query.exposure / 1000, [p.arrays["survival"] for p in every])
        w = self.gate(x[None])[0]
        arrays = mix([p.arrays for p in every], w, np.random.default_rng([self.seed, prefix.query.order]))
        arrays |= dict(wear_quantiles=every[0].arrays["wear_quantiles"], weights=w)
        s = summary(arrays["survival"], EDGES)
        point = dict(every[0].point, **s) | dict(mean_identified=s["mean"] is not None, mean=s["restricted_mean"])
        return replace(every[0], model_digest=self.digest, point=point, arrays=arrays, support=supported(point))


def mix(arrays, weights, rng, draws=1024):
    """One forecast from several: survival curves are averaged, sampled futures are drawn from the components in proportion."""
    w = np.asarray(weights, float) / np.sum(weights)
    out = {k: sum(a * v[k] for a, v in zip(w, arrays)) for k in ("survival", "survival_90", "survival_130")}
    take = np.floor(w * draws).astype(int)
    take[np.argmax(w)] += draws - take.sum()
    pick = [rng.permutation(len(v["change"]))[:n] if n <= len(v["change"]) else rng.integers(0, len(v["change"]), n) for v, n in zip(arrays, take)]
    out |= {k: np.concatenate([v[k][i] for v, i in zip(arrays, pick)]) for k in ("change", "noise")}
    return out | {k: arrays[0][k] for k in ("grid", "survival_edges")}


__all__ = ["Gate", "LifeEvidence", "LifeLaw", "Reweighted", "State", "fit_gate", "fit_life", "fit_law", "joint_paths", "mix", "ratio", "select_law"]
