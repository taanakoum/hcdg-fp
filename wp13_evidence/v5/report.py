"""Tables of a V5 campaign from stored scores. Nothing here reads a model, a forecast or an outcome.

    overview      loss and readable errors per task, arm and scenario           comparisons   paired over assets, with the registered family of tasks
    hypotheses    the statements V5-H1 .. H7 with what was found                robustness    the same comparison under outages, delays and corruption
    gains         proper scores of the laws of the gain, by task and horizon    exceedance    predicted chance of a gain above 0, 0.1, 0.25 against its share
    routing       regret against ordinary attention, and against the best subset in hindsight (nobody can reach the second)
    sources       mean realized gain of every source in every context           regimes       believed against realized gain of a source
    ages          worth of a release that is some looks old                     conflicts     one observation, two tasks: do the gains agree?
    recovery      synthetic worlds: true, realized and predicted gains          transfer      few labelled assets of a new data set, by way and budget
    supports      what every support set held, and budgets that the target cannot give
    probes        prototypes and linear probes on frozen states                 unknown       rejection of a fault class that nobody showed
    access        a selector of sources against the others under the sources that it chose
    experts       use of the experts by task and data set                       teachers      how far teachers disagree: seed, population, missing data set
    audits        gradients and use of every part                               fits          epochs, time and memory; jobs that failed
    paired        every single difference behind the comparisons                domains       every comparison inside one data set; the worst is marked
    masks         loss under each of the eight views, and views that change nothing after what was derived is gone
    outages       cost of a scenario against the natural forecast of the same arm                calibration   foretold against happened: quantiles, risks, classes
    support       what the outcomes can say: status, known horizons, units      censoring     risks at the horizons, unweighted and with weights 1 / G of at most 10
    subgroups     losses by device and setting                                  latent        what the posterior of stochastic evidence holds beyond its prior
    alarms        false alarms per hour, missed events and delay, with thresholds of the validation assets; without an annotated onset the reason
    labels        error of the integrals behind the gain labels, and how many queries have a known status at a horizon

Every asset has the same weight inside a data set, every data set the same weight inside a task, and seeds are averaged first. All tools of nonastreda were used while
these models were developed: what is said about them is marked as exploratory. No untouched cohort exists, so all numbers are development results.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .. import common, explanations, registry
from .. import report as old
from ..views import EDGES, MASKS
from . import alerts, design, explain, farm, latent, scoring, transfer, worth

ABOVE = (("positive", 0.0), ("beyond10", 0.1), ("beyond25", 0.25))
PLAIN = "v5-plain"
LEVELS = (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))
HISTORICAL = ("nonastreda",)  # T1 to T10 were seen by everybody who worked on this
HYPOTHESES = {  # statement -> [(control, candidate)], and what is compared
    "V5-H1": ("v5 lowers the loss of a primary task on unseen assets", [("v5-free", "v5")], "loss"),
    "V5-H2": ("v5 beats V3", [("v3", "v5")], "loss"),
    "V5-H3": ("a law of the gain describes gains better than a mean and a variance", [("v5-gaussian", "v5"), ("v5-mse", "v5")], "gains"),
    "V5-H4": ("learned weights of whole laws beat a bounded change of attention", [("v4", "v5"), ("v5-equal", "v5")], "loss"),
    "V5-H5": ("terms of pairs and triples matter", [("v5-noeffects", "v5"), ("v5-nograph", "v5")], "pairs"),
    "V5-H6": ("the domain code never costs more than borrowing nothing", [("v5-nodomain", "v5")], "loss"),
    "V5-H7": ("a continuous hazard is no worse than bins of 60 s", [("v5-life-grid", "v5"), ("v5-life-flow", "v5")], "loss"),
}


def pairs():
    """Every arm against the one that it was registered against; the loss of a change is positive"""
    return [(n, a.against) for n, a in design.ARMS.items() if n != a.against and n != "v5"] + [(v, of) for v, (of, _) in design.VARIANTS.items()]


def same_cells(results, pairs_, score="loss"):
    """{(control, candidate, task, scenario): (losses of the control, of the candidate, assets not compared, seeds)} on the assets and the seeds that both arms have. The arms of the first tier have
    three seeds and most others one, and a campaign that is still running has fewer of some"""
    out = {}
    for control, candidate in pairs_:
        for (task, arm, scenario), r in results.items():
            c = results.get((task, control, scenario))
            if arm != candidate or c is None or score not in r["summary"] or score not in c["summary"]:
                continue
            a, b, seeds, lost = scoring.matched(c, r, score)
            if a:
                out[control, candidate, task, scenario] = a, b, lost, seeds
    return out


def compared(cells, primary, scenarios=("natural",)):
    out = []
    for (control, candidate, task, scenario), (a, b, lost, seeds) in cells.items():
        if scenario not in scenarios:
            continue
        c = scoring.contest(a, b)
        worst = min(c["per_asset"].items(), key=lambda kv: kv[1])
        out.append(dict(control=control, candidate=candidate, task=task, scenario=scenario, primary=task in primary, exploratory=exploratory(task), datasets=len(scoring.by_dataset(a)), improvement=c["improvement"], low=c["interval"][0], high=c["interval"][1], better=c["improved"],
                        assets=c["assets"], seeds=seeds, not_compared=len(lost), sign_flip=c["sign_flip_p"], influence=max((abs(v - c["improvement"]) for v in c["without"].values()), default=None),
                        changes_sign_without_one=any(v * c["improvement"] < 0 for v in c["without"].values()), worst_asset=worst[0], worst=worst[1]))
    by = defaultdict(dict)
    for r in out:
        if r["primary"]:
            by[r["control"], r["candidate"], r["scenario"]][r["task"]] = r["sign_flip"]
    for k, family in by.items():
        p = common.metrics.holm(family)
        for r in out:
            if (r["control"], r["candidate"], r["scenario"]) == k:
                r["holm"] = p.get(r["task"])
    return out


def exploratory(task):
    t = registry.task(task)
    return any(d in HISTORICAL for d in (t.dataset, *t.datasets))


def paired(cells):
    """Every single value behind the comparisons"""
    return [dict(control=c, candidate=d, task=t, scenario=s, asset=k, control_loss=a[k], candidate_loss=b[k], improvement=a[k] - b[k]) for (c, d, t, s), (a, b, *_) in cells.items() for k in sorted(a)]


def domains(results, pairs_):
    """Every comparison inside one data set, in units of the reference loss of the task, so that tasks can stand beside each other. worst: where a candidate gains least or
    loses most, which a mean over data sets may hide"""
    out = []
    for (control, candidate, task, scenario), (a, b, _, seeds) in same_cells(results, pairs_, "normalized").items():
        for d, mine in scoring.by_dataset(a).items() if scenario == "natural" else ():
            out.append(dict(control=control, candidate=candidate, dataset=d, task=task, assets=len(mine), seeds=seeds, **scoring.interval({k: a[k] - b[k] for k in mine}), worst=False))
    least = {}
    for r in out:
        k = r["control"], r["candidate"]
        if k not in least or r["improvement"] < least[k]["improvement"]:
            least[k] = r
    for r in least.values():
        r["worst"] = True
    return out


def outages(results):
    """What a scenario costs an arm: its loss minus that of its own natural forecast under the same seeds. untouched: assets on which the scenario changes nothing, as an outage of a source
    that a data set does not have. Without any evidence the clock baseline and the refusal to name a finding stand apart."""
    out = []
    for (task, arm, scenario), r in results.items():
        whole = results.get((task, arm, "natural"))
        if scenario == "natural" or whole is None or "loss" not in r["summary"] or "loss" not in whole["summary"]:
            continue
        a, b, seeds, _ = scoring.matched(r, whole)
        cost = {k: a[k] - b[k] for k in a}
        if cost:
            c = scoring.interval(cost)
            clock = {k: r["summary"][k]["mean"] for k in ("clock_only", "loss_clock_only", "abstained") if k in r["summary"]}
            out.append(dict(task=task, arm=arm, scenario=scenario, assets=len(cost), seeds=seeds, cost=c["improvement"], low=c["low"], high=c["high"], worse=c["better"], untouched=sum(v == 0 for v in cost.values()), **clock))
    return out


# what the outcomes can say

def supported(results):
    """Per task and data set: assets, queries by the status of their outcome, unit, and how many statuses are known at every horizon. The outcomes alone decide this, so
    one forecast of every asset is enough."""
    units, found, out = {}, defaultdict(dict), []
    for (task, *_), r in results.items():
        for p in r.parts:
            units[task] = units.get(task) or p.get("unit")
            for a, v in (p.get("support") or {}).items():
                found[task].setdefault(a, v)
    known = ("observed", "interval", "right_censored")
    for task, per in found.items():
        for d, mine in scoring.by_dataset(per).items():
            names = dict.fromkeys([*known, "unsupported", *(k for v in mine.values() for k in v)])
            with_one = sum(any(v.get(k) for k in known) for v in mine.values())
            out.append(dict(task=task, dataset=d, unit=units[task], assets=with_one, assets_without_outcome=len(mine) - with_one, **{k: sum(v.get(k, 0) for v in mine.values()) for k in names}))
    return out


def censored(results):
    """Risks at the reported horizons without and with weights for censoring. Both are ratios of means over assets, so that a query without a known status counts in the
    second and an asset with many looks does not count more than one with few."""
    out = []
    for (task, arm, scenario), r in results.items():
        by = defaultdict(lambda: defaultdict(list))
        for p in r.parts if scenario == "natural" else ():
            for h, per in (p.get("horizons") or {}).items():
                for a, v in per.items():
                    by[h][a].append(v)
        for h, per in sorted(by.items(), key=lambda kv: float(kv[0])):
            x = {a: dict(zip(scoring.COUNTS, np.mean(v, 0).tolist())) for a, v in per.items()}  # over seeds
            total, share = lambda k: round(sum(v[k] for v in x.values())), lambda k: scoring.even({a: v[k] / v["queries"] for a, v in x.items()})
            row = dict(task=task, arm=arm, horizon=float(h), assets=len(x), queries=total("queries"), known=total("known"), unknown=total("queries") - total("known"), happened=total("happened"), largest_weight=max(v["largest"] for v in x.values()))
            out.append(row | ({} if not row["known"] else {f"{n}{w}": share(n + w) / share("weight" if w else "known") for n in ("brier", "log") for w in ("", "_weighted")}))
    return out


def calibration(t, bins=10):
    """What was foretold against what happened. below: share of the outcomes before a quantile; elsewhere ten classes of the foretold chance. unknown: outcomes whose
    bracket or censoring leaves the answer open, which this table cannot judge."""
    out, a = [], t["asset"]
    for name, level in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
        v = t.get(f"error/before_{name}")
        if v is not None and np.isfinite(v).any():
            out.append(dict(measure=f"below {name}", group="", queries=int(np.isfinite(v).sum()), unknown=int(np.isnan(v).sum()), predicted=level, observed=scoring.by_asset(a, v)))
    said = [(k.removeprefix("error/foretold_"), v, t[k.replace("foretold", "happened")]) for k, v in t.items() if k.startswith("error/foretold_")]
    if "error/confidence" in t:
        said.append(("the class named first", t["error/confidence"], t["error/correct"]))
    for name, p, y in said:
        ok = np.isfinite(p) & np.isfinite(y)
        group = np.clip((np.nan_to_num(p) * bins).astype(int), 0, bins - 1)
        for g in np.unique(group[ok]):
            at = ok & (group == g)
            out.append(dict(measure=f"chance of {name}", group=int(g), queries=int(at.sum()), unknown=int((~ok).sum()), predicted=scoring.by_asset(a[at], p[at]), observed=scoring.by_asset(a[at], y[at])))
    return out


def masks(t):
    """Loss of every view of the last release, on the queries where it can occur, and against everything that arrived on the same queries. effective: the sources that are
    really there after everything derived from the others is gone, with the number of queries; a source whose removal changes nothing is none."""
    view, a = t["loss_view"], t["asset"]
    have, last = np.isfinite(view), view.shape[1] - 1 - np.argmax(np.isfinite(view[:, ::-1]), 1)
    changes = np.isfinite(t["gain/0"]) if "gain/0" in t else np.zeros((len(view), len(EDGES)), bool)
    names, whole, out = lambda s: "+".join(str(m) for m in range(3) if s >> m & 1) or "none", view[np.arange(len(view)), last], []
    for s in range(MASKS):
        at = have[:, s]
        if not at.any():
            continue
        real = np.full(len(view), s)
        for e, (m, _, after) in enumerate(EDGES):
            if after == s:
                real -= np.where(changes[:, e], 0, 1 << m)
        kinds, n = np.unique(real[at], return_counts=True)
        out.append(dict(mask=s, sources=names(s), queries=int(at.sum()), not_possible=int((~at).sum()), assets=len(np.unique(a[at])), loss=scoring.by_asset(a[at], view[at, s]), more_than_everything=scoring.by_asset(a[at], (view[:, s] - whole)[at]),
                        effective=" ".join(f"{names(k)}:{c}" for k, c in zip(kinds.tolist(), n.tolist()))))
    return out


def subgroups(r, t):
    """Losses and errors of the predicted gains by device and setting, where a data set has several with labels. A group of one or two assets is described, not tested."""
    of, out = {}, []
    for p in r.parts:
        for a, g in (p.get("groups") or {}).items():
            of.setdefault(a, g)
    e, inside = scoring.edges(t, 0.0) if "gain/0" in t else {}, lambda assets, mine: np.array([a in mine for a in assets.tolist()], bool)
    for by in ("device", "setting"):
        for name in sorted({g[by] for g in of.values() if by in g}):
            mine = {a for a, g in of.items() if g.get(by) == name}
            at = inside(t["asset"], mine)
            if not at.any():
                continue
            a = t["asset"][at]
            row = dict(by=by, group=name, assets=len(np.unique(a)), queries=int(at.sum()), loss=scoring.by_asset(a, t["loss"][at]), normalized=scoring.by_asset(a, t["normalized"][at]))
            if "gain" in e and (k := inside(e["asset"], mine)).any():
                q = quality({n: v[k] for n, v in e.items()})
                row |= {f"gain_{n}": q[n] for n in ("edges", "squared", "squared_constant", "log_score", "sign", "rank")}
            out.append(row)
    return out


def posterior(r):
    """Stochastic evidence, per data set, seed and fold: share of the coordinates that say no more than the prior (1: collapsed), their divergence in nats, and how far the
    expected gain moves between the samples. Only queries at which something arrived."""
    out = []
    for p, read in zip([p for p in r.parts if p.get("arrays", True)], r.tables):
        t = read() if callable(read) else read
        if "nats" not in t:
            continue
        ok, sets = (t["fresh"] == 1) & ~t["failed"], np.array([scoring.dataset_of(a) for a in t["asset"].tolist()])
        for d in np.unique(sets[ok]):
            at = ok & (sets == d)
            nats = np.array([scoring.by_asset(t["asset"][at], v) for v in t["nats"][at].T])
            out.append(dict(dataset=str(d), seed=p["seed"], fold=p.get("fold"), queries=int(at.sum()), collapsed=latent.collapse(torch.from_numpy(nats)), nats=float(nats.sum()), spread=scoring.by_asset(t["asset"][at], t["spread"][at])))
    return out


# laws of the gain

def quality(e):
    """Proper scores of a law of the gain over `scoring.edges`, every asset with the same weight; lower is better except for rank, explained and sign. A network of
    V3 has a normal law, one of `mse` a normal law of its validation error."""
    a, g, have = e["asset"], e["realized"], lambda k: k in e
    mean = lambda value: scoring.by_asset(a, value)
    out = dict(edges=len(g), assets=len(set(a.tolist())), log_score=mean(e["cells"]) if have("cells") else None, squared=mean((g - e["gain"]) ** 2), squared_constant=mean((g - e.get("constant", 0.0)) ** 2))
    out |= {f"brier_{c:g}": mean((e[n] - (g > c)) ** 2) if have(n) else None for n, c in ABOVE} | dict(brier_adverse=mean((e["adverse"] - (g < -0.1)) ** 2) if have("adverse") else None)
    out |= {f"pinball_{q:g}": mean(np.maximum(q * (g - e[n]), (q - 1) * (g - e[n]))) if have(n) else None for n, q in LEVELS}
    out["inside_80"] = mean(((e["q10"] <= g) & (g <= e["q90"])).astype(float)) if have("q10") and have("q90") else None
    out |= dict(z2=mean((g - e["gain"]) ** 2 / np.exp(e["logvar"])), sign=mean((np.sign(g) == np.sign(e["gain"])).astype(float)), explained=1 - out["squared"] / out["squared_constant"] if out["squared_constant"] else None)
    for name, by in (("rank", "gain"), ("rank_belief", "belief")):  # the second needs no learned utility: what the forecast itself expects to gain
        out[name] = rank(a, g, e[by]) if have(by) else None
    return out


def rank(asset, x, y):
    """Mean over data sets of the mean rank correlation inside an asset"""
    sets = np.array([scoring.dataset_of(a) for a in asset.tolist()])
    return worth.average([worth.average(v) for d in np.unique(sets) if (v := scoring.ranked(asset[sets == d], x[sets == d], y[sets == d]))])


def exceedance(e, bins=10):
    """Predicted chance against the share of gains above a threshold, in ten classes of the prediction"""
    out = []
    for name, c in ABOVE:
        if name not in e:
            continue
        p, yes = e[name], e["realized"] > c
        group = np.clip((p * bins).astype(int), 0, bins - 1)
        for b in np.unique(group):
            at = group == b
            out.append(dict(threshold=c, group=int(b), edges=int(at.sum()), predicted=scoring.by_asset(e["asset"][at], p[at]), observed=scoring.by_asset(e["asset"][at], yes[at].astype(float))))
    return out


def tables_of(results, known=None):
    """{name of the table: rows}: one pass over the arrays, never more than one task and arm in memory beside those of plain attention. known: truth of a synthetic world.
    `per` is no table but {(kind, task, arm): {seed: {asset: score}}} behind the hypotheses about gains"""
    out, plain = {k: [] for k in ("gains", "exceedance", "pairs", "routing", "experts", "sources", "regimes", "ages", "recovery", "masks", "calibration", "subgroups", "latent")}, {}
    behind = out["per"] = {}
    gains, chances, pairs_, sources, experts, routes = (out[k] for k in ("gains", "exceedance", "pairs", "sources", "experts", "routing"))
    for (task, arm, scenario), r in results.items():
        if scenario.startswith("silent") and (t := r.arrays()) is not None:
            out["ages"] += worth.ages(t, task=task, arm=arm, scenario=scenario)
    natural = {(t, a): r for (t, a, s), r in results.items() if s == "natural"}
    for (task, arm), r in sorted(natural.items(), key=lambda kv: (kv[0][0], kv[0][1] != PLAIN, kv[0][1])):
        t, about = r.arrays(), dict(task=task, arm=arm)
        if t is None:
            continue
        out["regimes"] += worth.regimes(t, **about)
        out["calibration"] += [dict(about, **v) for v in calibration(t)]
        out["subgroups"] += [dict(about, **v) for v in subgroups(r, t)]
        out["latent"] += [dict(about, **v) for v in posterior(r)] if "nats" in t else []
        if known and task in known:
            out["recovery"] += worth.recoveries(t, known[task], **about)
        if arm == PLAIN:
            plain = {task: dict(zip(keys(t), t["loss"]))}
        for h in scoring.horizons(t):
            e = scoring.edges(t, h)
            if h == 0:
                for m, before in sorted(set(zip(e["source"].tolist(), e["before"].tolist()))):
                    at = (e["source"] == m) & (e["before"] == before)
                    per = worth.per_asset(e["asset"][at], e["realized"][at])
                    sources.append(dict(about, source=m, given=before, assets=len(per), mean=scoring.even(per), positive=sum(v > 0 for v in per.values())))
                if "cells" in e:
                    behind["gains", task, arm] = {int(s): worth.per_asset(e["asset"][e["seed"] == s], e["cells"][e["seed"] == s]) for s in np.unique(e["seed"])}
            if "gain" not in e:
                continue
            gains.append(dict(about, horizon=h, source="all", **quality(e)))
            for m in np.unique(e["source"]):
                gains.append(dict(about, horizon=h, source=int(m), **quality({k: v[e["source"] == m] for k, v in e.items()})))
            chances += [dict(about, horizon=h, **c) for c in exceedance(e)]
        found = [f for h in scoring.horizons(t) if (f := scoring.faces(t, h)) is not None and np.isfinite(f["predicted"]).any()]
        if found:
            f = {k: np.concatenate([v[k] for v in found]) for k in found[0]}
            mean = lambda v: scoring.by_asset(f["asset"], v)
            behind["pairs", task, arm] = {int(s): worth.per_asset(f["asset"][f["seed"] == s], ((f["realized"] - f["predicted"]) ** 2)[f["seed"] == s]) for s in np.unique(f["seed"])}
            pairs_.append(dict(about, faces=len(f["face"]), assets=len(set(f["asset"].tolist())), squared=mean((f["realized"] - f["predicted"]) ** 2), squared_zero=mean(f["realized"] ** 2), triple=mean((f["third"] - f["third_hat"]) ** 2),
                               triple_zero=mean(f["third"] ** 2), order_gap=mean(f["order_gap"] ** 2)))
        if "loss_view" in t and np.isfinite(t["loss_view"]).any():  # a constant forecast has no views
            routes.append(dict(about, **regrets(t, plain.get(task, {}))))
            out["masks"] += [dict(about, **v) for v in masks(t)]
        if "expert" in t:
            experts += [dict(about, **v) for v in usage(t)]
    return out


def keys(t):
    return zip(t["query"].tolist(), t["seed"].tolist())


# routing

def regrets(t, plain):
    """The deployed forecast against the same history with ordinary attention, and against the best of its own views, chosen after the outcome is known"""
    a, view = t["asset"], t["loss_view"]
    ok = np.isfinite(view).any(1)
    a, view, loss = a[ok], view[ok], t["loss"][ok]
    other = np.array([plain.get(k, math.nan) for k, use in zip(keys(t), ok) if use], float)
    last = view.shape[1] - 1 - np.argmax(np.isfinite(view[:, ::-1]), 1)  # everything that arrived
    best = np.nanmin(view, 1)
    better = view[np.arange(len(view)), last] - best > scoring.SAME * np.maximum(1.0, np.abs(best))
    return dict(queries=int(ok.sum()), regret_against_plain=scoring.by_asset(a, loss - other), regret_against_hindsight=scoring.by_asset(a, loss - best), fewer_sources_were_better=scoring.by_asset(a, better.astype(float)))


def access(results, selector="subset-loss"):
    """Loss of the selector, and of others that see the same sources as it chose, on the same queries"""
    out = []
    for (task, arm, scenario), r in results.items():
        if arm != selector or scenario != "natural":
            continue
        t = r.arrays()
        if t is None or "chosen" not in t:  # the first look at a damage has no single queries
            continue
        mine = {k: (int(c), l) for k, c, l in zip(keys(t), t["chosen"], t["loss"]) if math.isfinite(c)}
        count = scoring.by_asset(t["asset"], np.array([bin(int(c)).count("1") if math.isfinite(c) else math.nan for c in t["chosen"]], float))
        for (task2, other, scenario2), o in results.items():
            u = o.arrays() if (task2, scenario2) == (task, scenario) else None
            if u is None or "loss_view" not in u:
                continue
            at = [(i, *mine[k]) for i, k in enumerate(keys(u)) if k in mine and math.isfinite(u["loss_view"][i, mine[k][0]])]
            if at:
                i, c, l = (np.array(v) for v in zip(*at))
                out.append(dict(task=task, arm=other, queries=len(i), sources=count, selector=scoring.by_asset(u["asset"][i], l), same_access=scoring.by_asset(u["asset"][i], u["loss_view"][i, c]), everything=scoring.by_asset(u["asset"][i], u["loss"][i])))
    return out


def usage(t):
    """Mean weight of every expert and what is left of their number: exp(entropy of the mean weights)"""
    out, sets = [], np.array([a.split("/")[0] for a in t["asset"].tolist()])
    for d in np.unique(sets):
        w = t["expert"][sets == d]
        mean = np.array([scoring.by_asset(t["asset"][sets == d], v) for v in w.T])
        p = mean / mean.sum()
        out.append(dict(dataset=str(d), experts=len(p), in_use=float(np.exp(-(p * np.log(np.maximum(p, 1e-300))).sum())), largest=float(p.max()), changes=float(w.std(0).mean()), weights=" ".join(f"{v:.3f}" for v in p)))
    return out


# what the jobs left

def jobs_tables(l):
    """(teachers, audits, fits, failures, supports) from the files beside the results"""
    teachers, audits, fits, failures, supports = [], [], [], [], []
    board = farm.Board(l.folder / "farm", "report") if (l.folder / "farm").exists() else None
    known = {} if board is None else farm.states(l.rows, board, l.root)
    for r in l.rows:
        folder = l.root / r.output
        s = common.manifests.get_status(folder)
        about = dict(run_id=r.run_id, stage=r.stage, fold=r.scope.get("fold"), seed=r.seed, arm=r.candidate)
        state, reason = dict(FAILED="failed", BLOCKED="no answer in the data").get(s["status"]), s.get("reason") or ""
        if state is None and s["status"] != "SUCCEEDED":  # a fit that crashed, or was ended from outside, has no last word of its own; one that needs it never began
            state = dict(failed="failed", blocked="needs something that failed").get(known.get(r.run_id), "began and did not end" if s["status"] == "RUNNING" else None)
            reason = farm.why(board, r.run_id) if state == "failed" else ""
        if state is not None:
            failures.append(dict(about, state=state, reason=reason[:300]))
        if r.stage == "audit" and (folder / "gradient_audit.json").exists():  # one that found problems ends as a failed job, and is the one that must be seen here
            a = json.loads((folder / "gradient_audit.json").read_text(encoding="utf-8"))
            audits.append(dict(about, status=s["status"], rows=a["rows"], problems=len(a["problems"]), first="" if not a["problems"] else str(a["problems"][0])[:300], reproduced=a.get("reproduced"), absent=" ".join(a.get("absent") or ())))
        if s["status"] != "SUCCEEDED":
            continue
        if r.stage == "adapt" and (folder / "support.json").exists():
            said, o = json.loads((folder / "support.json").read_text(encoding="utf-8")), r.budget
            supports.append(dict(about, way=o["way"], draw=o["draw"], budget=o["support"], supported=True, assets=" ".join(names_of(r.scope["fit"])) if o["support"] else "", epoch=said.get("epoch"), epoch_from_support=said.get("chosen"), rank=said.get("rank"),
                                 tasks=" ".join(said.get("tasks") or ()), classes="; ".join(f"{t}: {', '.join(f'{c} {n}' for c, n in v.items())}" for t, v in (said.get("classes") or {}).items())))
        if r.stage == "labels" and (folder / "disagreement.json").exists():
            teachers += [dict(fold=r.scope["fold"], ask=k, **v) for k, v in json.loads((folder / "disagreement.json").read_text(encoding="utf-8")).items()]
        if r.stage == "between":
            teachers += [dict(fold="all", ask=f"{k}: without a data set", total=None, between_populations=v["domain"], between_seeds=v["seed"], queries=v["pairs"]) for k, v in json.loads((folder / "between.json").read_text(encoding="utf-8")).items()]
        out = s.get("result") or {}
        fits.append(dict(about, seconds=s.get("seconds"), peak_gb=None if not s.get("peak_bytes") else s["peak_bytes"] / 2 ** 30, epoch=out.get("epoch"), validation=out.get("validation"), seconds_per_forecast=out.get("seconds_per_forecast"), gpu=s.get("gpu")))
    return teachers, audits, fits, failures, supports


def labels(l):
    """How exact and how complete the gain labels are, from the log of every table: error of the integrals behind them, and per horizon the queries whose status is known,
    with the mean gain without and with weights against censoring"""
    out = []
    for r in l.rows:
        path = l.root / r.output / "table" / "CHECKPOINT.json"
        if r.stage != "labels" or not path.exists() or common.manifests.get_status(l.root / r.output)["status"] != "SUCCEEDED":
            continue
        log = json.loads(path.read_text(encoding="utf-8"))["about"].get("log") or {}
        about = dict(fold=r.scope.get("fold"), seed=r.seed, weighted=log.get("weighted"), labelled=log.get("labelled"), complete=log.get("complete"), identities=log.get("identities"))
        out += [dict(about, ask=k, measure="integration error", mean=v["mean"], largest=v["largest"]) for k, v in (log.get("integration") or {}).items()]
        out += [dict(about, ask=k, measure="censoring", **v) for k, v in (log.get("censoring") or {}).items()] if isinstance(log.get("censoring"), dict) else []
    return out


def names_of(assets):
    return [a["name"] if isinstance(a, dict) else str(a) for a in assets]


def refused(config, l):
    """Budgets that a target cannot give while enough assets are left to judge: they are reported, not made smaller"""
    o, held, out = config.arms.get("transfer"), {}, []
    for r in l.rows if o else ():
        if r.stage in ("adapt", "embed") and not r.budget.get("support"):
            held.setdefault(tuple(sorted(names_of(r.scope["predict"]))), r.scope.get("fold"))
    for names, fold in sorted(held.items()):
        out += [dict(fold=fold, budget=n, supported=False, assets=f"{scoring.dataset_of(names[0])} has {len(names)}: too few for {n} beside those that judge") for n in transfer.refused(o, [common.splits.asset(a) for a in names])]
    return out


def hypotheses(rows, gains, faces, per=None):
    """What the registered statements say about these numbers. `holds` needs the adjusted test for losses; the others are described and left to the reader.
    per: scores of the gains per seed and asset, for these others, on the seeds and assets that both arms have"""
    out = []
    for h, (statement, pairs_, kind) in HYPOTHESES.items():
        for control, candidate in pairs_:
            if kind == "loss":
                for r in rows:
                    if (r["control"], r["candidate"], r["scenario"]) == (control, candidate, "natural") and r["primary"]:
                        found = dict(control_value=None, candidate_value=None, improvement=r["improvement"], low=r["low"], high=r["high"], holm=r.get("holm"), assets=r["assets"], seeds=r.get("seeds"))
                        if h in ("V5-H6", "V5-H7"):
                            holds = "worse" if r["high"] < 0 else "not shown to be worse"
                        else:
                            holds = "holds" if r["low"] > 0 and r["holm"] < 0.05 else "refuted in sign" if r["high"] < 0 else "not shown"
                        out.append(dict(id=h, statement=statement, control=control, candidate=candidate, task=r["task"], measure="loss", **found, verdict=holds))
            else:
                table, name = (gains, "log_score") if kind == "gains" else (faces, "squared")
                pick = lambda arm: {r["task"]: r[name] for r in table if r["arm"] == arm and r.get("horizon", 0) == 0 and r.get("source", "all") == "all" and r[name] is not None}
                a, b = pick(control), pick(candidate)
                for t in sorted(a.keys() & b.keys()):
                    x, y = ((per or {}).get((kind, t, arm), {}) for arm in (control, candidate))
                    both = defaultdict(list)
                    for s in x.keys() & y.keys():
                        for k in x[s].keys() & y[s].keys():
                            both[k].append((x[s][k], y[s][k]))
                    found = dict(id=h, statement=statement, control=control, candidate=candidate, task=t, measure=f"{kind}: {name}")
                    if not both:
                        out.append(dict(found, verdict="no seed in common"))
                        continue
                    u, v = ({k: float(np.mean([p[i] for p in w])) for k, w in both.items()} for i in (0, 1))
                    c = scoring.interval({k: u[k] - v[k] for k in both})
                    out.append(dict(found, control_value=scoring.even(u), candidate_value=scoring.even(v), improvement=c["improvement"], low=c["low"], high=c["high"], assets=len(both), seeds=min(map(len, both.values())),
                                    verdict="lower" if c["improvement"] > 0 else "not lower"))
                if not a and b:
                    ran = any(r["control"] == control or r["candidate"] == control for r in rows)  # an arm that did not run yet is something else than one that says nothing
                    out.append(dict(id=h, statement=statement, control=control, candidate=candidate, task="", measure=f"{kind}: {name}", verdict="the control makes no such prediction" if ran else "the control was not scored"))
    return out


def write(config, l):
    """All tables of a campaign, as far as it has come"""
    folder = l.folder / f"report-{config.digest[:8]}"
    results = scoring.collect(l.folder / "scores")
    primary = set(config.primary)
    cells = same_cells(results, pairs())
    scenarios = {s for *_, s in results} - {"natural"}
    main = compared(cells, primary)
    of = tables_of(results, truth(config, results))
    teachers, audits, fits, failures, supports = jobs_tables(l)
    supports += refused(config, l)
    tested = hypotheses(main, of["gains"], of["pairs"], of.pop("per"))
    put = lambda name, rows: common.write(folder / f"{name}.csv", old.table(rows) if rows else "")
    per = [dict(task=t, arm=a, scenario=s, asset=k, loss=v, exploratory=scoring.dataset_of(k) in HISTORICAL) for (t, a, s), r in results.items() for k, v in r["summary"].get("loss", dict(per_asset={}))["per_asset"].items()]
    for name, rows in dict(overview=old.overview(results), comparisons=main, robustness=compared(cells, primary, scenarios), hypotheses=tested, per_asset=per, access=access(results), conflicts=worth.conflicts(results), **of, teachers=teachers, audits=audits, fits=fits, failures=failures,
                           paired=paired(cells), domains=domains(results, pairs()), outages=outages(results), support=supported(results), censoring=censored(results), supports=supports, labels=labels(l), alarms=alarms(l.folder / "scores")).items():
        put(name, rows)
    moved, probes = adapted(l.folder / "scores")
    if moved:
        put("transfer", transfer.table(moved))
        tested += borrowing(moved)
        put("hypotheses", tested)
    if probes:
        put("probes", old.transfers(probes)), put("unknown", old.rejections(probes))
    records, regions = explain.read(l)
    if records:
        put("explanations", explanations.deletion_test(regions)), put("agreement", explain.agreement(records))
        common.write(folder / "record.schema.json", json.dumps(explanations.schema(), indent=1) + "\n")
    synthetic = config.data["datasets"] == ["synthetic"]
    arms = {a for _, a, _ in results} | {r["arm"] for r in moved}
    answered = {k for k, *_ in results} | {r["task"] for r in moved}
    done = dict(name=config.name, config=config.digest, code=l.book["code"], synthetic=synthetic, fixture=config.fixture_run, arms=sorted(arms), missing_arms=sorted({a["arm"] for a in l.book["arms"]} - arms),
                scores=sum(r.queries for r in results.values()), failed_jobs=sum(f["state"] == "failed" for f in failures), unsupported_jobs=sum(f["state"] == "no answer in the data" for f in failures),
                unfinished_jobs=sum(f["state"] in ("needs something that failed", "began and did not end") for f in failures), audits_with_problems=sum(a["problems"] > 0 for a in audits),
                unsupported={d: registry.unsupported(d, {registry.task(k).type for k in answered if registry.task(k).covers(d)}) for d in config.data["datasets"]})
    common.write(folder / "summary.json", json.dumps(done, indent=1) + "\n")
    common.write(folder / "summary.md", words(done, tested, main, primary))
    return folder


def alarms(folder):
    return alerts.table([r for p in sorted(Path(folder).glob("*/alarms/rows.json")) for r in json.loads(p.read_text(encoding="utf-8"))])


def truth(config, results):
    """{task: {query: (gains, least loss)}} of the assets that were forecast in a synthetic world, None for recordings of machines"""
    d = config.data
    if d["datasets"] != ["synthetic"] or not results:
        return None
    from .. import synthetic
    c, used = synthetic.cohort(d["world"], d["world_seed"], d["assets"], d["passes"], d["awkward"]), {a for (_, _, s), r in results.items() if s == "natural" for a in r["summary"]["loss"]["per_asset"]}
    return synthetic.known(d["world"], d["world_seed"], d["passes"], c, [a for a in c.assets if a.key in used])


def adapted(folder):
    """(rows of `transfer.table`, rows of the probes) from the scores"""
    rows, probes = [], []
    for p in sorted(Path(folder).glob("*/*.json")):
        if p.name == "done.json":
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "probes.json":
            probes += r
        elif r.get("adapt"):
            a, per = r["adapt"], {k: v for k, (v, _) in r["means"].get("loss", {}).items() if v is not None}
            more = {n: {k: v for k, (v, _) in r["means"][n].items() if v is not None} for n in transfer.READABLE if n in r["means"]}
            if per:
                rows.append(dict(task=r["task"], dataset=next(iter(per)).split("/")[0], arm=r["arm"].rsplit("/", 1)[0], seed=r["seed"], fold=r["fold"], draw=a["draw"], budget=a["support"], way=a["way"], support=a["losses"], per_asset=per, readable=more))
    return rows, probes


def borrowing(rows):
    """V5-H6 where it is asked: on a target that the network never saw. Does the code help, and does the choice inside the support ever cost more than borrowing nothing?"""
    out, rows = [], [*rows, *transfer.choices(rows)]
    for control, candidate, good in (("shared", "code", False), ("shared", "adapter", False), ("twin", "choice", True)):
        for d, t, arm, n, per in transfer.paired(rows, control, candidate):
            c = scoring.interval(per)
            verdict = ("worse" if c["high"] < 0 else "not shown to be worse") if good else "holds" if c["low"] > 0 else "refuted in sign" if c["high"] < 0 else "not shown"
            out.append(dict(id="V5-H6", statement=HYPOTHESES["V5-H6"][0], control=f"{arm}/{control}", candidate=f"{arm}/{candidate}", task=f"{t} on {d}, {n} assets", measure="loss after a transfer", **{k: c[k] for k in ("improvement", "low", "high")},
                            assets=len(per), verdict=verdict))
    return out


def words(done, tested, main, primary):
    say = lambda v: "" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
    out = [f"# {done['name']}", "", f"Code `{done['code']}`, configuration `{done['config'][:12]}`. " + ("**Tiny run: these numbers say nothing.** " if done["fixture"] else "**Synthetic world.** " if done["synthetic"] else "")
           + f"{done['failed_jobs']} jobs failed, {done['unfinished_jobs']} others did not end or never began. Arms without a score: {', '.join(done['missing_arms']) or 'none'}.", "",
           "Improvement is the loss of the control minus that of the candidate, averaged over the assets of a data set, then over data sets. An interval that holds zero shows nothing.", "",
           "Development results: no untouched cohort exists. All tools of nonastreda were used before, so its rows are exploratory.", "",
           "| Hypothesis | Control | Candidate | Task | Improvement | 95 % interval | Holm | Verdict |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['id']} | {r['control']} | {r['candidate']} | {r['task']} | {say(r.get('improvement'))} | {say(r.get('low'))} .. {say(r.get('high'))} | {say(r.get('holm'))} | {r['verdict']} |" for r in tested]
    out += ["", "## Change of one part, primary tasks", "", "| Arm | Against | Task | Loss of the arm minus the other | 95 % interval | Holm | Assets |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['control']} | {r['candidate']} | {r['task']} | {say(r['improvement'])} | {say(r['low'])} .. {say(r['high'])} | {say(r.get('holm'))} | {r['assets']} |" for r in main if r["task"] in primary]
    return "\n".join(out) + "\n"
