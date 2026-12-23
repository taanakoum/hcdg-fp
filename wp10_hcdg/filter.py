"""Forward inference of wear and rate for one tool (handbook section 7)."""

import numpy as np

from .numerics import NumericsError
from .survival import summary


def update(p, loglik):
    """Multiply the belief by one likelihood table (broadcast over [rate, wear]) and renormalise."""
    top = loglik.max()
    q = p * np.exp(loglik - top)
    z = q.sum()
    if not z > 0:
        raise NumericsError("evidence has no support under the current belief")
    return q / z, float(np.log(z) + top)


def run(prior, steps, evidence=None):
    """Beliefs after each step and that step's evidence. evidence: {step index: log likelihood table}."""
    p, out = prior, []
    for k, step in enumerate(steps):
        p = step.forward(p)
        if evidence and k in evidence:
            p, _ = update(p, evidence[k])
        out.append(p)
    return out


def moments(p, g):
    """Mean and SD of wear, median-scale rate, and mass in the top node, for p[rate, wear]."""
    w = p.sum(axis=0)
    mean = float(w @ g.wear)
    lr = p.sum(axis=1) @ np.log(g.rate)
    return dict(wear=mean, wear_sd=float(np.sqrt(max(w @ g.wear ** 2 - mean ** 2, 0))), rate=float(np.exp(lr)),
                overflow=float(w[-1]))


def belief(p, g, process, exposure_s):
    """Wear and speed of wear together, for p[rate, wear]: means, 90% intervals, covariance (handbook section 8).

    Speed is the expected wear per 1,000 s at this exposure, r c s^(c-1), so that it can be compared between clocks.
    """
    speed = g.rate * process.c * (exposure_s / 1000) ** (process.c - 1)
    w, r = p.sum(axis=0), p.sum(axis=1)

    def side(x, m):
        mean, edges = float(m @ x), np.cumsum(m)
        return dict(mean=mean, q05=float(x[np.searchsorted(edges, 0.05)]), q95=float(x[np.searchsorted(edges, 0.95 - 1e-12)])), \
            float(np.sqrt(max(m @ x ** 2 - mean ** 2, 0)))
    (wear, a), (rate, b) = side(g.wear, w), side(speed, r)
    cov = float(speed @ p @ g.wear) - wear["mean"] * rate["mean"]
    return dict(wear_um=wear, speed_um_per_ks=rate, covariance=cov, correlation=cov / (a * b) if a * b > 0 else 0.0)


def forecast(prior, steps, exposure_s, table, before=None, after=None, horizons=None):
    """One forecast per pass end, from evidence released by then.

    before: {k: log likelihood} released with pass end k, used by its forecast.
    after:  {k: log likelihood} about the state at pass end k but released after it (photos, inspections), used only
            by later forecasts.
    A likelihood table with three axes carries scenarios of a persistent sensor error in the first; the belief then
    starts with one copy of `prior` per scenario, weighted by the caller.
    """
    p, rows = prior, []
    for k, step in enumerate(steps):
        p = step.forward(p)
        if before and k in before:
            p, _ = update(p, before[k])
        q = p.reshape(-1, *p.shape[-2:]).sum(axis=0)  # forecasts average over sensor-error scenarios
        s = table(q, exposure_s[k], horizons)
        rows.append(dict(survival=s, **summary(horizons, s), **moments(q, table.grid)))
        if after and k in after:
            p, _ = update(p, after[k])
    return rows


def marginals(prior, steps, after=None):
    """The belief over [rate, wear] behind each forecast of `forecast`, summed over sensor-error scenarios."""
    p = prior
    for k, step in enumerate(steps):
        p = step.forward(p)
        yield p.reshape(-1, *p.shape[-2:]).sum(axis=0)
        if after and k in after:
            p, _ = update(p, after[k])


class Replay:
    """Belief given any set of dated evidence, recomputed only from the first origin that changed.

    Nodes are the exposures at which evidence may enter. Each node keeps the belief before and after its evidence, so
    a late or replaced factor restarts from the belief just before its own origin. The result equals a fresh run bit
    for bit, because both visit the same nodes and multiply the same factors in the same order.
    """

    def __init__(self, prior, transition, likelihood, keep=None):
        """transition(from, to): one Transition. likelihood(factor): log likelihood table over [..., rate, wear].
        keep: beliefs of only this many latest nodes stay in memory; a change further back restarts from the prior."""
        self.prior, self.transition, self.likelihood, self.keep = prior, transition, likelihood, keep
        self.nodes, self.before, self.after, self.evidence = [], [], [], []
        self.recomputed = 0

    def update_to(self, nodes, factors):
        """Bring the belief to the last node. nodes: increasing exposures; factors: dated at nodes."""
        wanted = {n: [] for n in nodes}
        for f in sorted(factors, key=lambda f: (f.origin, f.factor_id)):
            wanted[f.origin].append(f)
        ids = [tuple(f.factor_id for f in wanted[n]) for n in nodes]
        k = 0
        while k < min(len(nodes), len(self.nodes)) and nodes[k] == self.nodes[k] and ids[k] == self.evidence[k]:
            k += 1
        keep_before = k < min(len(nodes), len(self.nodes)) and nodes[k] == self.nodes[k]
        if (self.before[k] if keep_before else self.after[k - 1] if k else self.prior) is None:
            k, keep_before = 0, False
        self.before = self.before[:k + 1 if keep_before else k]
        self.nodes, self.after, self.evidence = list(nodes), self.after[:k], ids
        for i in range(k, len(nodes)):
            if i >= len(self.before):
                last, p = (self.nodes[i - 1], self.after[i - 1]) if i else (0.0, self.prior)
                self.before.append(self.transition(last, nodes[i]).forward(p))
            p = self.before[i]
            for f in wanted[nodes[i]]:
                p, _ = update(p, self.likelihood(f))
            self.after.append(p)
            self.recomputed += 1
            if self.keep and i >= self.keep:
                self.before[i - self.keep] = self.after[i - self.keep] = None
        return self.after[-1] if self.after else self.prior

    def at(self, exposure):
        """Belief at an exposure at or after the last node."""
        last, p = (self.nodes[-1], self.after[-1]) if self.nodes else (0.0, self.prior)
        return self.transition(last, exposure).forward(p) if exposure > last else p


def run_log(log_prior, kernels, evidence=None):
    """Reference for `run`, entirely in log space with direct sums: slow, free of FFT roundoff.

    log_prior [rate, wear]; kernels: per step an array [rate, jump] of probabilities to move 0..n-1 nodes.
    """
    p, out, n = log_prior, [], log_prior.shape[-1]
    for k, kernel in enumerate(kernels):
        with np.errstate(divide="ignore"):
            jump = np.log(kernel)
        q = np.full_like(p, -np.inf)
        for d in range(n):  # everything that lands beyond the last node stays there
            q[..., d:] = np.logaddexp(q[..., d:], p[..., :n - d] + jump[..., d:d + 1])
            if d:
                q[..., -1] = np.logaddexp(q[..., -1], np.logaddexp.reduce(p[..., n - d:], axis=-1) + jump[..., d])
        if evidence and k in evidence:
            q = q + evidence[k]
        p = q - np.logaddexp.reduce(q, axis=None)
        out.append(p)
    return out


def particles(rng, n, prior, g, shapes, kappa, evidence=None, moves=3):
    """Sequential Monte Carlo fallback of section 7.2: the same model as `run` with n weighted paths.

    prior [scenario, rate, wear]; shapes: Gamma shape of each step; evidence tables [scenario, 1, wear]. Paths are
    resampled systematically when the effective sample size falls below n/2; then rate, start and sensor error are
    moved by Metropolis steps that respect the whole evidence history, because static parameters would otherwise
    collapse to a few values. Returns per step (wear, rate, weight) and the lowest effective sample size share.
    """
    flat = rng.choice(prior.size, n, p=prior.ravel() / prior.sum())
    b, r, w0 = np.unravel_index(flat, prior.shape)
    logs = np.log(np.maximum(prior, 1e-300))
    walk = np.zeros((n, 0))  # cumulative increments per unit of rate
    log_w, used, out, low = np.zeros(n), [], [], 1.0

    def likelihood(b, r, w0, walk):
        total = np.zeros(n)
        for j in used:
            w = np.minimum(g.wear[w0] + g.rate[r] * walk[:, j], g.top)
            x = w / g.spacing
            i = np.minimum(x.astype(int), len(g.wear) - 2)
            t = evidence[j][b, 0]
            total += t[np.arange(n), i] * (1 - x + i) + t[np.arange(n), i + 1] * (x - i)
        return total
    seen = np.zeros(n)
    for k, shape in enumerate(shapes):
        step = rng.gamma(shape, kappa, n) if shape > 0 else np.zeros(n)
        walk = np.column_stack([walk, (walk[:, -1] if k else 0) + step])
        if evidence and k in evidence:
            used.append(k)
            now = likelihood(b, r, w0, walk)
            log_w += now - seen
            seen = now
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        ess = 1 / (w ** 2).sum() / n
        low = min(low, ess)
        if ess < 0.5:
            pick = np.minimum(np.searchsorted(np.cumsum(w), (rng.random() + np.arange(n)) / n), n - 1)
            b, r, w0, walk, seen, log_w, w = b[pick], r[pick], w0[pick], walk[pick], seen[pick], np.zeros(n), np.full(n, 1 / n)
            for _ in range(moves):
                r2 = r + rng.integers(-4, 5, n)
                w2 = w0 + rng.integers(-6, 7, n)
                b2 = b + rng.integers(-1, 2, n)
                ok = (r2 >= 0) & (r2 < len(g.rate)) & (w2 >= 0) & (w2 < len(g.wear)) & (b2 >= 0) & (b2 < len(prior))
                r2, w2, b2 = np.where(ok, r2, r), np.where(ok, w2, w0), np.where(ok, b2, b)
                new = likelihood(b2, r2, w2, walk)
                yes = ok & (np.log(rng.random(n)) < new - seen + logs[b2, r2, w2] - logs[b, r, w0])
                b, r, w0, seen = (np.where(yes, x, y) for x, y in ((b2, b), (r2, r), (w2, w0), (new, seen)))
        out.append((np.minimum(g.wear[w0] + g.rate[r] * walk[:, -1], g.top), g.rate[r], w))
    return out, low
