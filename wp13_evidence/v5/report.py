"""Tables of a V5 campaign from stored scores. Nothing here reads a model, a forecast or an outcome.

    overview      loss and readable errors per task, arm and scenario           comparisons   paired over assets, with the registered family of tasks
    hypotheses    the statements V5-H1 .. H7 with what was found                robustness    the same comparison under outages, delays and corruption
    gains         proper scores of the laws of the gain, by task and horizon    exceedance    predicted chance of a gain above 0, 0.1, 0.25 against its share
    routing       regret against ordinary attention, and against the best subset in hindsight (nobody can reach the second)
    sources       mean realized gain of every source in every context           regimes       believed against realized gain of a source
    ages          worth of a release that is some looks old                     conflicts     one observation, two tasks: do the gains agree?
    recovery      synthetic worlds: true, realized and predicted gains          transfer      few labelled assets of a new data set, by way and budget
    probes        prototypes and linear probes on frozen states                 unknown       rejection of a fault class that nobody showed
    access        a selector of sources against the others under the sources that it chose
    experts       use of the experts by task and data set                       teachers      how far teachers disagree: seed, population, missing data set
    audits        gradients and use of every part                               fits          epochs, time and memory; jobs that failed

Every asset has the same weight inside a data set, seeds are averaged first, and T10 is marked as exploratory.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import common, evaluate, explanations, registry
from .. import report as old
from . import design, explain, scoring, transfer, worth

ABOVE = (("positive", 0.0), ("beyond10", 0.1), ("beyond25", 0.25))
PLAIN = "v5-plain"
LEVELS = (("q10", 0.1), ("q50", 0.5), ("q90", 0.9))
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


def same_cells(results, pairs_):
    """Pairs with the assets that both arms forecast: a campaign that is still running has fewer of some"""
    out = {}
    for control, candidate in pairs_:
        for (task, arm, scenario), r in results.items():
            c = results.get((task, control, scenario))
            if arm != candidate or c is None or "loss" not in r["summary"] or "loss" not in c["summary"]:
                continue
            a, b = c["summary"]["loss"]["per_asset"], r["summary"]["loss"]["per_asset"]
            both = {k for k in a.keys() & b.keys() if a[k] is not None and b[k] is not None}
            if both:
                out[control, candidate, task, scenario] = {k: a[k] for k in both}, {k: b[k] for k in both}, sorted(set(a) ^ set(b))
    return out


def compared(cells, primary, scenarios=("natural",)):
    out = []
    for (control, candidate, task, scenario), (a, b, lost) in cells.items():
        if scenario not in scenarios:
            continue
        c = evaluate.compare(a, b)
        worst = min(c["per_asset"].items(), key=lambda kv: kv[1])
        out.append(dict(control=control, candidate=candidate, task=task, scenario=scenario, primary=task in primary, improvement=c["improvement"], low=c["interval"][0], high=c["interval"][1], better=c["improved"],
                        assets=c["assets"], not_compared=len(lost), sign_flip=c["sign_flip_p"], influence=max((abs(v - c["improvement"]) for v in c["without"].values()), default=None),
                        changes_sign_without_one=any(v * c["improvement"] < 0 for v in c["without"].values()), worst_asset=worst[0], worst=worst[1]))
    by = defaultdict(dict)
    for r in out:
        if r["primary"] and r["sign_flip"] is not None:
            by[r["control"], r["candidate"], r["scenario"]][r["task"]] = r["sign_flip"]
    for k, family in by.items():
        p = common.metrics.holm(family)
        for r in out:
            if (r["control"], r["candidate"], r["scenario"]) == k:
                r["holm"] = p.get(r["task"])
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
        out[name] = worth.average(scoring.ranked(a, g, e[by])) if have(by) else None
    return out


def exceedance(e, bins=10):
    """Predicted chance against the share of gains above a threshold, in ten classes of the prediction"""
    out = []
    for name, c in ABOVE:
        if name not in e:
            continue
        p, yes = e[name], e["realized"] > c
        group = np.clip((p * bins).astype(int), 0, bins - 1)
        out += [dict(threshold=c, group=int(b), edges=int((group == b).sum()), predicted=float(p[group == b].mean()), observed=float(yes[group == b].mean())) for b in np.unique(group)]
    return out


def tables_of(results, known=None):
    """{name of the table: rows}: one pass over the arrays, never more than one task and arm in memory beside those of plain attention. known: truth of a synthetic world"""
    out, plain = {k: [] for k in ("gains", "exceedance", "pairs", "routing", "experts", "sources", "regimes", "ages", "recovery")}, {}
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
        if known and task in known:
            out["recovery"] += worth.recoveries(t, known[task], **about)
        if arm == PLAIN:
            plain = {task: dict(zip(keys(t), t["loss"]))}
        for h in scoring.horizons(t):
            e = scoring.edges(t, h)
            if h == 0:
                for m, before in sorted(set(zip(e["source"].tolist(), e["before"].tolist()))):
                    at = (e["source"] == m) & (e["before"] == before)
                    per = [float(e["realized"][at & (e["asset"] == k)].mean()) for k in sorted(set(e["asset"][at].tolist()))]
                    sources.append(dict(about, source=m, given=before, assets=len(per), mean=float(np.mean(per)), positive=sum(v > 0 for v in per)))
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
            pairs_.append(dict(about, faces=len(f["face"]), assets=len(set(f["asset"].tolist())), squared=mean((f["realized"] - f["predicted"]) ** 2), squared_zero=mean(f["realized"] ** 2), triple=mean((f["third"] - f["third_hat"]) ** 2),
                               triple_zero=mean(f["third"] ** 2), order_gap=mean(f["order_gap"] ** 2)))
        if "loss_view" in t and np.isfinite(t["loss_view"]).any():  # a constant forecast has no views
            routes.append(dict(about, **regrets(t, plain.get(task, {}))))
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
        p = w.mean(0) / w.mean(0).sum()
        out.append(dict(dataset=str(d), experts=len(p), in_use=float(np.exp(-(p * np.log(np.maximum(p, 1e-300))).sum())), largest=float(p.max()), changes=float(w.std(0).mean()), weights=" ".join(f"{v:.3f}" for v in p)))
    return out


# what the jobs left

def jobs_tables(l):
    """(teachers, audits, fits, failures) from the files beside the results"""
    teachers, audits, fits, failures = [], [], [], []
    for r in l.rows:
        folder = l.root / r.output
        s = common.manifests.get_status(folder)
        about = dict(run_id=r.run_id, stage=r.stage, fold=r.scope.get("fold"), seed=r.seed, arm=r.candidate)
        if s["status"] in ("FAILED", "BLOCKED"):
            failures.append(dict(about, state="failed" if s["status"] == "FAILED" else "no answer in the data", reason=(s.get("reason") or "")[:300]))
        if s["status"] != "SUCCEEDED":
            continue
        if r.stage == "labels" and (folder / "disagreement.json").exists():
            teachers += [dict(fold=r.scope["fold"], ask=k, **v) for k, v in json.loads((folder / "disagreement.json").read_text(encoding="utf-8")).items()]
        if r.stage == "between":
            teachers += [dict(fold="all", ask=f"{k}: without a data set", total=None, between_populations=v["domain"], between_seeds=v["seed"], queries=v["pairs"]) for k, v in json.loads((folder / "between.json").read_text(encoding="utf-8")).items()]
        if r.stage == "audit":
            a = json.loads((folder / "gradient_audit.json").read_text(encoding="utf-8"))
            audits.append(dict(about, rows=a["rows"], problems=len(a["problems"]), reproduced=a["reproduced"], absent=" ".join(a["absent"])))
        out = s.get("result") or {}
        fits.append(dict(about, seconds=s.get("seconds"), peak_gb=None if not s.get("peak_bytes") else s["peak_bytes"] / 2 ** 30, epoch=out.get("epoch"), validation=out.get("validation"), seconds_per_forecast=out.get("seconds_per_forecast"), gpu=s.get("gpu")))
    return teachers, audits, fits, failures


def hypotheses(rows, gains, faces):
    """What the registered statements say about these numbers. `holds` needs the adjusted test for losses; the others are described and left to the reader."""
    out = []
    for h, (statement, pairs_, kind) in HYPOTHESES.items():
        for control, candidate in pairs_:
            if kind == "loss":
                for r in rows:
                    if (r["control"], r["candidate"], r["scenario"]) == (control, candidate, "natural") and r["primary"]:
                        found = dict(control_value=None, candidate_value=None, improvement=r["improvement"], low=r["low"], high=r["high"], holm=r.get("holm"), assets=r["assets"])
                        if h in ("V5-H6", "V5-H7"):
                            holds = "worse" if r["high"] < 0 else "not shown to be worse"
                        else:
                            holds = "holds" if r["low"] > 0 and (r.get("holm") or 1) < 0.05 else "refuted in sign" if r["high"] < 0 else "not shown"
                        out.append(dict(id=h, statement=statement, control=control, candidate=candidate, task=r["task"], measure="loss", **found, verdict=holds))
            else:
                table, name = (gains, "log_score") if kind == "gains" else (faces, "squared")
                pick = lambda arm: {r["task"]: r[name] for r in table if r["arm"] == arm and r.get("horizon", 0) == 0 and r.get("source", "all") == "all" and r[name] is not None}
                a, b = pick(control), pick(candidate)
                out += [dict(id=h, statement=statement, control=control, candidate=candidate, task=t, measure=f"{kind}: {name}", control_value=a[t], candidate_value=b[t], improvement=a[t] - b[t], verdict="lower" if b[t] < a[t] else "not lower")
                        for t in sorted(a.keys() & b.keys())]
                if not a and b:
                    out.append(dict(id=h, statement=statement, control=control, candidate=candidate, task="", measure=f"{kind}: {name}", verdict="the control makes no such prediction"))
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
    teachers, audits, fits, failures = jobs_tables(l)
    tested = hypotheses(main, of["gains"], of["pairs"])
    put = lambda name, rows: common.write(folder / f"{name}.csv", old.table(rows) if rows else "")
    per = [dict(task=t, arm=a, scenario=s, asset=k, loss=v, exploratory="nonastreda/T10" in k) for (t, a, s), r in results.items() for k, v in r["summary"].get("loss", dict(per_asset={}))["per_asset"].items()]
    for name, rows in dict(overview=old.overview(results), comparisons=main, robustness=compared(cells, primary, scenarios), hypotheses=tested, per_asset=per, access=access(results), conflicts=worth.conflicts(results), **of, teachers=teachers, audits=audits, fits=fits, failures=failures).items():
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
    arms = {a for _, a, _ in results}
    done = dict(name=config.name, config=config.digest, code=l.book["code"], synthetic=synthetic, fixture=config.fixture_run, arms=sorted(arms), missing_arms=sorted({a["arm"] for a in l.book["arms"]} - arms),
                scores=sum(r.queries for r in results.values()), failed_jobs=sum(f["state"] == "failed" for f in failures), unsupported_jobs=sum(f["state"] != "failed" for f in failures), audits_with_problems=sum(a["problems"] > 0 for a in audits),
                unsupported={d: {t: registry.reason(d, t) for t in registry.QUERY_TYPES[:7] if t not in {registry.task(k).type for k, *_ in results if registry.task(k).covers(d)}} for d in config.data["datasets"]})
    common.write(folder / "summary.json", json.dumps(done, indent=1) + "\n")
    common.write(folder / "summary.md", words(done, tested, main, primary))
    return folder


def truth(config, results):
    """{task: {query: (gains, least loss)}} of the assets that were forecast in a synthetic world, None for recordings of machines"""
    d = config.data
    if d["datasets"] != ["synthetic"]:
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
            if per:
                rows.append(dict(task=r["task"], dataset=next(iter(per)).split("/")[0], arm=r["arm"].rsplit("/", 1)[0], seed=r["seed"], fold=r["fold"], draw=a["draw"], budget=a["support"], way=a["way"], support=a["losses"], per_asset=per))
    return rows, probes


def borrowing(rows):
    """V5-H6 where it is asked: on a target that the network never saw. Does the code help, and does the choice inside the support ever cost more than borrowing nothing?"""
    out, rows = [], [*rows, *transfer.choices(rows)]
    for control, candidate, good in (("shared", "code", False), ("shared", "adapter", False), ("twin", "choice", True)):
        for d, t, arm, n, per in transfer.paired(rows, control, candidate):
            c = old.interval(per)
            verdict = ("worse" if c["high"] < 0 else "not shown to be worse") if good else "holds" if c["low"] > 0 else "refuted in sign" if c["high"] < 0 else "not shown"
            out.append(dict(id="V5-H6", statement=HYPOTHESES["V5-H6"][0], control=f"{arm}/{control}", candidate=f"{arm}/{candidate}", task=f"{t} on {d}, {n} assets", measure="loss after a transfer", **{k: c[k] for k in ("improvement", "low", "high")},
                            assets=len(per), verdict=verdict))
    return out


def words(done, tested, main, primary):
    say = lambda v: "" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
    out = [f"# {done['name']}", "", f"Code `{done['code']}`, configuration `{done['config'][:12]}`. " + ("**Tiny synthetic run: these numbers say nothing.** " if done["fixture"] else "**Synthetic world.** " if done["synthetic"] else "")
           + f"{done['failed_jobs']} jobs failed. Arms without a score: {', '.join(done['missing_arms']) or 'none'}.", "",
           "Improvement is the loss of the control minus that of the candidate, averaged over assets. An interval that holds zero shows nothing.", "",
           "| Hypothesis | Control | Candidate | Task | Improvement | 95 % interval | Holm | Verdict |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['id']} | {r['control']} | {r['candidate']} | {r['task']} | {say(r.get('improvement'))} | {say(r.get('low'))} .. {say(r.get('high'))} | {say(r.get('holm'))} | {r['verdict']} |" for r in tested]
    out += ["", "## Change of one part, primary tasks", "", "| Arm | Against | Task | Loss of the arm minus the other | 95 % interval | Holm | Assets |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['control']} | {r['candidate']} | {r['task']} | {say(r['improvement'])} | {say(r['low'])} .. {say(r['high'])} | {say(r.get('holm'))} | {r['assets']} |" for r in main if r["task"] in primary]
    return "\n".join(out) + "\n"
