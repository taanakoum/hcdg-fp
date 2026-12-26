"""What of the wear law carries over to another data set (V3.1, E2 and E8).

Three cohorts of real tools with graded wear: Nonastreda (tool-average wear, limit 110 um), MATWI (flank wear, 150 um) and NASA milling
(VB, 300 um). They measure different quantities in different exposures, so nothing is pooled in physical units. Wear is taken as a share of
its own limit and exposure as a share of a rough life; the numbers below are written on the scale of Nonastreda (limit 110, life 2.5) so that
the same code runs. The question is the shape of the law: how irregular wear is, how it speeds up, how tools differ.

The evidence is the same for every method: the readings of the evaluation tool up to now, as from an inspection. No sensor is involved here;
whether a sensor reading carries over is a question of its own.

    local       static law fitted on the k reference tools of the target alone: no borrowing
    pooled      static law fitted on the reference tools and all tools of the other two cohorts, each tool counting once
    source      law of the other two cohorts as it is
    partial     that law with its population moved toward the reference tools, by an amount fixed in advance
    aligned     that law with the population of the reference tools: only its shape is borrowed
    *-neural    the same three with the learned drift
"""

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

from p14_common.contracts import Asset, ContractError

from . import progression_targets as pt
from .observations import META, Events
from .path_scores import energy, student
from .process import Noise, ProcessSpec, WearProcess
from .smc import Filter, Settings, joined, pick
from .survival import grid_paths

LIMIT, LIFE = 110.0, 2.5  # the common scale
VERSION = 1  # raised when the code changes a result of the study
SIZES, DRAWS = (1, 2, 4, 8), 6
SPREAD = (10.0, 15.0, 25.0)  # fixed divisors of the path score at 8, 16 and 32% of a rough life
BETWEEN = dict(rate=0.5, start=8.0)  # assumed spread of the population between cohorts, fixed in advance: log rate, um
GRID = (0.25, 1.0)  # the same spread of the log rate, half and twice as wide: what remains hidden of speed, feed and depth has to fit into it
METHODS = ("local", "pooled", "source", "partial", "aligned", "source-neural", "partial-neural", "aligned-neural")


@dataclass(frozen=True, eq=False)
class History:
    asset: Asset
    s: np.ndarray  # share of a rough life times 2.5
    wear: np.ndarray  # share of the limit times 110


def histories(dataset):
    from wp11_fleet import data
    out = []
    for t in data.load(dataset):
        s, w = np.asarray(t.exposure, float) / data.UNIT[dataset] * LIFE, np.asarray(t.wear, float) / 100 * LIMIT
        last = {round(float(v), 9): i for i, v in enumerate(s)}  # of two readings at one exposure the later one counts
        i = np.array(sorted(last.values()))
        i = i[s[i] > 0]
        if len(i) >= 3:
            out.append(History(Asset(dataset, f"{dataset}/{t.name}"), s[i], w[i]))
    return out


def cohort(tools, sigma=8.0):
    """What the fitting and filtering code needs to know about tools without sensors."""
    none = np.zeros(0, int)
    events = [Events(h.asset, (), (), none, none, none, none, none, np.zeros(0), np.zeros((0, len(META))), np.concatenate([[0.0], h.s]), np.zeros(0),
                     np.concatenate([[-1], np.arange(len(h.s))]), np.arange(1, len(h.s) + 1)) for h in tools]
    return SimpleNamespace(events=events, wear=[h.wear for h in tools], assets=tuple(h.asset for h in tools), limit=LIMIT, sigma=sigma,
                           targets=[pt.make(1000 * h.s, h.wear) for h in tools])


# static laws from exact tables, one table per tool

class Tables:
    def __init__(self, c=1.0):
        from wp10_hcdg import dynamics
        from wp10_hcdg.train import KAPPAS, NOISES
        self.c, self.dyn, self.kappas, self.noises, self.kept = c, dynamics, KAPPAS, NOISES, {}
        self.grid = dynamics.grid(c, spacing=1.0)

    def of(self, h):
        if h.asset not in self.kept:
            self.kept[h.asset] = self.dyn.grade_tables([float(v) for v in h.wear], 1000 * h.s, self.c, self.kappas, self.noises, self.grid)
        return self.kept[h.asset]

    def fit(self, tools):
        """Static law of a list of tools, every tool counting once."""
        t = [self.of(h) for h in tools]
        fits = {k: self.dyn.fit_prior([v[k] for v in t], self.dyn.Process(self.c, *k), self.grid) for k in t[0]}
        (kappa, noise), best = max(fits.items(), key=lambda kv: kv[1].log_evidence)
        s = best.summary
        return dict(kappa=float(kappa), sigma=float(noise), mu=math.log(s["rate_median"] / self.dyn.S_REF ** self.c), sigma_u=max(s["rate_sd"], 0.02),
                    w0_mean=max(s["w0_mean"], 0.5), w0_sd=max(s["w0_sd"], 0.5), log_evidence=best.log_evidence)


def static(start):
    p = WearProcess(ProcessSpec("static", 1.0, start["kappa"], reference_wear=start["w0_mean"]), start["mu"], start["sigma_u"], start["w0_mean"], start["w0_sd"])
    return p.requires_grad_(False), start["sigma"]


# moving a population

def population(process, sigma, tools, seed):
    """(log rate relative to the law [k], start wear [k]) of the reference tools, posterior means under a wide population."""
    from .train import grade_timeline
    wide = moved(process, float(process.mu), 1.0, float(process.w0_mean), 12.0)
    f = Filter(wide, settings=Settings(128, 15, grades=True, trace=True), grade_sigma=sigma)
    out = f.run(grade_timeline(cohort(tools)), Noise(seed, stage="population"))
    c, T = out.last, len(tools)
    w = torch.exp(Filter.combine(c.logw, c.log_z, out.quadrature, T))
    start = c.moves[0][1].reshape(T, -1)
    return (w * joined(c.x, T).u).sum(1).numpy(), (w * start).sum(1).numpy()


def moved(process, mu, sigma_u, w0_mean, w0_sd):
    import copy

    from .process import inverse_softplus
    p = copy.deepcopy(process)
    with torch.no_grad():
        p.mu.fill_(mu)
        for q, v in ((p.raw_sigma_u, sigma_u), (p.raw_w0_mean, w0_mean), (p.raw_w0_sd, w0_sd)):
            q.fill_(inverse_softplus(max(v, 0.02)))
    return p.requires_grad_(False)


def recentred(process, sigma, tools, own_sigma, how, seed, rate=None):
    """The law with the population of the reference tools; `partial` keeps part of the old one according to BETWEEN, or to another assumed spread
    `rate` of the log rate between data sets."""
    u, w0 = population(process, sigma, tools, seed)
    k, su, sw = len(tools), float(process.sigma_u), float(process.w0_sd)
    pull = (lambda tau, sd: 1.0) if how == "aligned" else (lambda tau, sd: tau ** 2 / (tau ** 2 + sd ** 2 / k))
    mu = float(process.mu) + pull(rate or BETWEEN["rate"], su) * u.mean()
    start = float(process.w0_mean) + pull(BETWEEN["start"], sw) * (w0.mean() - float(process.w0_mean))
    spread = math.sqrt((3 * su ** 2 + ((u - u.mean()) ** 2).sum()) / (3 + k - 1))
    noise = own_sigma if how == "aligned" else math.exp((k * math.log(own_sigma) + 2 * math.log(sigma)) / (k + 2))
    return moved(process, mu, spread, max(start, 0.5), sw), noise


# scoring

@torch.no_grad()
def scores(process, sigma, tools, seed, draws=512):
    """[tool] mean path energy score over the readings of each tool, and coverage of the 90% band at the middle horizon. Every law is told the
    readings up to and including the present one."""
    from .train import grade_timeline
    data = cohort(tools)
    noise = Noise(seed, stage="transfer")
    out = Filter(process, settings=Settings(96, 15, grades=True, keep="all"), grade_sigma=sigma).run(grade_timeline(data), noise)
    rows = [(t, i) for t, v in enumerate(data.targets) for i in np.flatnonzero((v.index >= 0).any(1))]
    if not rows:
        return np.full(len(tools), np.nan), np.full(len(tools), np.nan)
    states, S0 = [], []
    for t, i in rows:
        c = out.checkpoints[i + 1]
        lw = Filter.combine(c.logw, c.log_z, out.quadrature, len(tools))
        states.append(pick(joined(c.x, len(tools)).map(lambda v: v[t:t + 1]), lw[t:t + 1], draws, noise.at(what="pick", tool=t, position=i))[0])
        S0.append(data.events[t].s[i + 1])
    x = type(states[0])(*(torch.cat([getattr(v, n) for v in states]) for n in ("W", "u", "v")))
    gap = np.stack([data.targets[t].gap[i] for t, i in rows]) / 1000
    y = torch.as_tensor(np.nan_to_num(np.stack([data.targets[t].change[i] for t, i in rows])))
    ok = torch.as_tensor(np.isfinite(gap))
    ends = torch.as_tensor(np.where(np.isfinite(gap), gap, np.array([0.2, 0.4, 0.8])))
    path = grid_paths(process, x, torch.as_tensor(S0)[:, None], [ends[:, j:j + 1] for j in range(3)], noise.at(what="path"))
    now = torch.as_tensor(np.array([data.wear[t][i] for t, i in rows]))[:, None, None]
    D = path - now + student(noise.at(what="readings"), path.shape, 5.0) * sigma
    e = energy(D, y, ok, torch.tensor(SPREAD, dtype=torch.float64)).numpy()
    lo, hi = torch.quantile(D[..., 1], 0.05, dim=1), torch.quantile(D[..., 1], 0.95, dim=1)
    hit = torch.where(ok[:, 1], ((y[:, 1] >= lo) & (y[:, 1] <= hi)).double(), torch.nan).numpy()
    tool = np.array([t for t, _ in rows])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.array([np.nanmean(e[tool == t]) if (tool == t).any() else np.nan for t in range(len(tools))]), \
                np.array([np.nanmean(hit[tool == t]) if (tool == t).any() else np.nan for t in range(len(tools))])


def subsets(n, k, draws, seed):
    """Reference sets of size k; the sets of one draw are nested over the sizes."""
    return [np.random.default_rng([seed, 41, d]).permutation(n)[:k] for d in range(draws)]


def study(target, neural, tables, seed=17, sizes=SIZES, draws=DRAWS, methods=METHODS, log=print):
    """Rows of (k, draw, method, tool, score, coverage). neural: (process, sigma) fitted on the two other cohorts, or None."""
    from wp11_fleet.data import DATASETS
    if target not in DATASETS:
        raise ContractError(f"unknown cohort {target!r}")
    tools = histories(target)
    others = [h for d in DATASETS if d != target for h in histories(d)]
    source, rows = static(tables.fit(others)), []
    for k in sizes:
        if k > len(tools) - 3:
            continue
        for d, ref in enumerate(subsets(len(tools), k, draws, seed)):
            mine, rest = [tools[i] for i in ref], [h for i, h in enumerate(tools) if i not in set(ref.tolist())]
            own = tables.fit(mine)
            laws = dict(local=lambda: static(own), pooled=lambda: static(tables.fit(mine + others)), source=lambda: source)
            for base, tail in ((source, ""), (neural, "-neural")):
                if base is not None:
                    laws["source" + tail] = lambda b=base: b
                    laws["partial" + tail] = lambda b=base: recentred(*b, mine, own["sigma"], "partial", seed)
                    laws["aligned" + tail] = lambda b=base: recentred(*b, mine, own["sigma"], "aligned", seed)
                    laws |= {f"partial{tail}@{r:g}": lambda b=base, r=r: recentred(*b, mine, own["sigma"], "partial", seed, r) for r in GRID}
            for m in methods:
                if m in laws:
                    e, c = scores(*laws[m](), rest, seed)
                    rows += [dict(target=target, k=k, draw=d, method=m, tool=h.asset.key, energy=float(a), covered=float(b) if np.isfinite(b) else None) for h, a, b in zip(rest, e, c) if np.isfinite(a)]
        log(f"{target}: {k} reference tools done")
    return rows


def neural_source(target, tables, settings, seed=17):
    """(process, sigma) with a learned drift, fitted on the readings of the two other cohorts."""
    from wp11_fleet.data import DATASETS

    from .train import fit_dynamics, process_of, profile_relaxation
    others = [h for d in DATASETS if d != target for h in histories(d)]
    c, start, how = cohort(others), tables.fit(others), {}
    if settings["profile"] and settings["steps"]:
        how = profile_relaxation(c, start, settings)
        settings = dict(settings, relaxation=how["relaxation"])
    d = fit_dynamics(c, start, settings, seed)
    return process_of(d).requires_grad_(False), d["sigma"], {k: d[k] for k in ("steps", "watch")} | ({k: how[k] for k in ("relaxation", "equivalent")} if how else {})


def summarise(rows, against="local"):
    """Per target, number of reference tools and method: mean score, difference to no borrowing, interval over tools, tools and draws harmed."""
    from p14_common.metrics import paired
    out = []
    keys = sorted({(r["target"], r["k"]) for r in rows})
    for target, k in keys:
        mine = [r for r in rows if (r["target"], r["k"]) == (target, k)]
        by = {}
        for r in mine:
            by.setdefault(r["method"], {}).setdefault(r["tool"], {})[r["draw"]] = r
        for m in [v for v in (*METHODS, *sorted(set(by) - set(METHODS))) if v in by]:
            mean = {t: float(np.mean([v["energy"] for v in d.values()])) for t, d in by[m].items()}
            row = dict(target=target, k=k, method=m, energy=float(np.mean(list(mean.values()))), covered=float(np.mean([v["covered"] for d in by[m].values() for v in d.values() if v["covered"] is not None])), tools=len(mean))
            if m != against and against in by:
                base = {t: float(np.mean([by[against][t][d]["energy"] for d in v])) for t, v in by[m].items()}
                p = paired(base, mean)
                each = [np.mean([by[against][t][d]["energy"] - by[m][t][d]["energy"] for t in by[m] if d in by[m][t]]) for d in sorted({d for v in by[m].values() for d in v})]
                row |= dict(gain=p.improvement, interval=list(p.interval), improved=p.improved, harmed_draws=float(np.mean(np.array(each) < 0)))
            out.append(row)
    return out


__all__ = ["METHODS", "SIZES", "History", "Tables", "cohort", "histories", "neural_source", "recentred", "replace", "scores", "static", "study", "summarise"]
