"""Scores and tables of V4 (V4, II.2, II.6, II.7 and III.2). Reads sealed forecasts, outcomes and the reports of finished rows; never a model.

Four rules hold for every comparison:

    the same questions     two arms are compared on one set of queries. Queries that the comparison is not about (no reading of the present wear where it
                           is given, no overlap where it is matched) are taken out for both and counted
    a failure is a result  a failed forecast, a job that failed, one that never ran because something before it failed, and one that is not finished leave
                           the average of their tool undefined, and so every comparison that needs the tool. What the answered queries alone say stands
                           beside it as `answered_only` and is never the result
    tools count equally    queries are averaged within a tool, then seeds, then tools; intervals resample tools, and every table shows the tools
    nothing is hidden      failed rows, lost overlap, missing seeds and arms without a result stand in the tables as such, and keep their place in Holm's
                           correction. The lists that a report was asked for say what is missing: those of wave 1 alone, of waves 1 and 2, and so on

The families below were declared before any score of V4 was seen. Ten tools that have been used many times cannot confirm anything: the p-values
describe, and Holm's correction keeps the many comparisons of one family honest among themselves.
"""

import copy
import csv
import dataclasses
import io
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from p14_common import artifacts, manifests, metrics
from p14_common.contracts import ContractError, plain

from .. import progression_targets as pt
from .. import run

WITHIN = (300.0, 600.0, 1200.0)  # s; every arm, the trajectory rivals too, has an answer up to there
OLD = dict(full="v31", memory_bridge="v32")  # candidates of the V3.1 lists that are arms of V4
DEAD = ("FAILED", "BLOCKED")
UNASKED = "no reading of the present wear"  # the reason that a forecaster gives where a circumstance needs this reading and nobody made it. No arm can be asked there
FEEDS = dict(force="signal", tool_photo="photo of the tool", chip_photo="photo of the chip", work_photo="photo of the workpiece")

# (family, circumstances, protocol, score): what is compared in each. The first line is the main question of its family.
QUESTIONS = dict(
    main=(("anchored", "path", "energy"), ("natural", "path", "energy"), ("natural", "registered", "log_score"), ("natural", "registered", "absolute_error"), ("natural", "window", "brier")),
    matched=(("matched", "path", "energy"), ("matched-fine", "path", "energy"), ("matched-rate", "path", "energy"), ("matched", "registered", "log_score")),
    arms=(("anchored", "path", "energy"), ("natural", "path", "energy"), ("natural", "registered", "log_score"), ("natural", "window", "brier"), ("matched", "path", "energy")))
CHANGES = tuple(f"{what}_{h}" for h in pt.NAMES for what in ("crps", "covered", "width"))
TABLE = dict(path=("energy", "variogram", *CHANGES), registered=("log_score", "absolute_error", "signed_error", "interval_score", "covered", "width", "brier_300", "brier_600"), window=("brier", "brier_300", "brier_600", "brier_1200"),
             path1024=("energy",), progress=("log_density", "crps_every_gap"))


# scores of one row

def window(p, arrays, outcome, protocol):
    """Brier scores of the event at the declared horizons, on the curve of the registered endpoint where an arm has one."""
    s = arrays.get("survival_registered", arrays["survival"])
    known = outcome.status == "observed"
    v = {f"brier_{h:g}": metrics.brier(s, arrays["survival_edges"], h, outcome.status, outcome.value if known else outcome.lower, outcome.upper) for h in protocol.horizons}
    given = [x for x in v.values() if x is not None]
    return dict(v, brier=float(np.mean(given)) if len(given) == len(v) else None)


def half(seal, store, scale):
    """The energy score of every second future: are 2,048 of them enough (II.6)?"""
    names, full = pt.NAMES, run.protocols(dict(path_scale=scale))["path"]
    later = {}
    for n in names:
        for q, o in store.open(seal, "wear_change", n).items():
            later.setdefault(q, {})[n] = o

    def metric(p, arrays, outcome, protocol):
        mine = later.get(p["query_id"])
        return dict(energy=artifacts.path_metric(p, dict(arrays, change=arrays["change"][::2], noise=arrays["noise"][::2]), mine, full)["energy"] if mine else None)
    return artifacts.Protocol("future wear from every second draw", "wear_change", ("1 passes",), metric)


def protocols(fit, seal, store, blocks):
    """{name: Protocol} that this arm can be asked. A trajectory rival has no answer behind 1.6 ks, a direct model of the event no path."""
    out = run.protocols(fit, blocks) | dict(window=dataclasses.replace(run.protocols(fit)["event"], name="event within 300, 600 and 1200 s", metric=window, horizons=WITHIN))
    if "bridge" not in fit:
        out.pop("registered")
    asked = fit.get("protocols")
    if asked and "path" not in asked:
        return {k: out[k] for k in ("event", "registered", "decisions", "window") if k in out}
    if asked:
        out = {k: v for k, v in out.items() if k in ("path", "same", "window")}
    from .. import predictive
    s = artifacts.open_seal(seal)
    return out | dict(progress=predictive.protocol(seal, store), path1024=half(s, store, fit["path_scale"]))


def noted(seal, kinds):
    """Per query what the forecast itself says: supported tasks, evidence after all closure, overlap, clock. kinds: {event ID: modality}."""
    out = {}
    for p in artifacts.open_seal(seal).predictions:
        used = Counter(kinds.get(u[0], "other") for u in (p["lineage"] or {}).get("used", ()))
        notes = p.get("numerics") or {}
        out[p["query_id"]] = dict(failed=p["failed"], tasks={s["task"]: s["supported"] for s in p["support"]}, used=dict(used), roots=sorted({kinds[r] for u in p["lineage"]["used"] for r in u[1] if kinds.get(r) in FEEDS}),
                                  exposure=p["exposure"], clock=p["clock_quality"], overlap=notes.get("overlap"), wear=p["point"].get("wear") if p["point"] else None)
    return out


def score_row(row, dataset="nonastreda"):
    """Scores of every seal of a finished forecast row, one file per protocol, and one with what the forecasts say about themselves."""
    where, scope = run.folder(row), run.scope_of(row.scope)
    if scope.role == "outer":
        raise ContractError("outer splits are not scored by the research extension")
    if row.stage != "forecast":
        return {}
    w = run.world(dataset)
    store, blocks = w.outcomes(scope.predict), run.blocks_of(w.records, scope.predict[0])
    store._load = pt.loader(store._load, blocks)
    fit, out = json.loads((where / "fit.json").read_text(encoding="utf-8")), {}
    kinds = {r.event_id: r.acquisition.modality for r in w.records if r.acquisition.asset == scope.predict[0]}
    for seal in sorted((where / "sealed").iterdir()):
        goal = where / "scores" / f"{seal.name}-support.json"
        if goal.exists():
            continue  # written last: everything else is there
        for name, p in protocols(fit, seal, store, bool(blocks)).items():
            out[seal.name, name] = where / "scores" / f"{seal.name}-{name}.json"
            manifests.write_atomic(out[seal.name, name], json.dumps(plain(artifacts.score(seal, store, p)), default=float) + "\n")
        manifests.write_atomic(goal, json.dumps(plain(noted(seal, kinds)), default=float) + "\n")
    return out


# all scores of some lists

class Book:
    """Where the scores of an arm are. Lists of V3.1 may stand among those of V4; their candidates `full` and `memory_bridge` are its arms v31, v32."""

    def __init__(self, paths):
        self.rows, self.of, self.lists, self.needs, self.state, known = [], {}, [str(p) for p in paths], {}, {}, {}
        for path in paths:
            for r in manifests.read_rows(path):
                if r.run_id in self.needs:
                    continue  # the lists of V3.1 and V4 share physical processes and readers
                self.needs[r.run_id], known[r.run_id] = tuple(r.depends_on), (Path(path), r)
                v4 = "upstream" in r.inputs
                if not v4 and (r.stage != "forecast" or r.candidate not in OLD):
                    continue
                arm = r.candidate if v4 else OLD[r.candidate]
                self.rows.append((arm, r))
                if r.stage == "forecast":
                    for s in r.scenario.split("+"):
                        rotations = self.of.setdefault((arm, s, r.seed, tool_of(r)), {})
                        fold = r.scope["fold"]
                        at = run.folder(r)
                        if rotations.setdefault(fold, at) != at:
                            raise ContractError(f"multiple forecasts for {arm}, {s}, seed {r.seed}, {tool_of(r)}, fold {fold}")
        self.views, self.progress = {}, {}
        for path, r in known.values():
            x = self.progress.setdefault(f"{path.parent.name}/{path.stem}" if path.parent.name == "v31" else path.stem, dict(rows=0, finished=0, failed=0, stopped=0, open=0))
            x["rows"] += 1
            x["finished" if self.status(r.run_id) == "SUCCEEDED" else "failed" if self.status(r.run_id) in DEAD else "stopped" if self.lost(r.run_id) else "open"] += 1
        self.there = lru_cache(maxsize=None)(lambda at, old, scenario: (at / "scores" / f"{scenario}-support.json").exists() or old and any((at / "scores").glob(f"{scenario}-*.json")))
        self.judge()

    def judge(self):
        self.broken = {k for k, rotations in self.of.items() if any(self.lost(v.name) for v in rotations.values())}
        self.seen = {k: rotations for k, rotations in self.of.items() if all(self.there(v, k[0] in OLD.values(), k[1]) for v in rotations.values())}

    def only(self, name, keep):
        """This book with the forecasts that keep(key, split) names. The splits of a comparison are those that both sides were asked for: the lists decide that,
        never a result, and what failed elsewhere does not touch it."""
        if name not in self.views:
            v = copy.copy(self)
            v.of = {k: {f: at for f, at in rotations.items() if keep(k, f)} or rotations for k, rotations in self.of.items()}
            v.views = {}
            v.judge()
            self.views[name] = v
        return self.views[name]

    def shared(self, *arms):
        """For several arms: the splits of each circumstance, seed and tool that all of them have."""
        return self.only(arms, lambda k, f: k[0] not in arms or all(f in self.of.get((n, *k[1:]), (f,)) for n in arms))

    def beside(self, arm, scenario):
        """For one arm: the usual circumstances on the splits of `scenario`."""
        return self.only((arm, "beside", scenario), lambda k, f: k[:2] != (arm, "natural") or f in self.of.get((arm, scenario, *k[2:]), (f,)))

    def status(self, k):
        if k not in self.state:
            self.state[k] = manifests.get_status(run.state() / "runs" / k)["status"]
        return self.state[k]

    def lost(self, k):
        """Nothing will come of this row: it failed, or a row that it stands on did, which leaves it planned for ever."""
        if (k, "lost") not in self.state:
            self.state[k, "lost"] = self.status(k) in DEAD or self.status(k) != "SUCCEEDED" and any(self.lost(d) for d in self.needs.get(k, ()))
        return self.state[k, "lost"]

    def planned(self, arm, scenario, seeds):
        """Tools that these lists forecast with one of the seeds."""
        return {t for a, s, k, t in self.of if (a, s) == (arm, scenario) and k in seeds}

    def arms(self):
        return list(dict.fromkeys(a for a, _ in self.rows))

    def tools(self, arm, scenario, seed):
        return {t for a, s, k, t in self.seen if (a, s, k) == (arm, scenario, seed)}

    def seeds(self, arm, scenario):
        """Seeds with every tool that any seed has."""
        by = {}
        for a, s, k, t in self.seen.keys() | self.broken:
            if (a, s) == (arm, scenario):
                by.setdefault(k, set()).add(t)
        most = max(map(len, by.values()), default=0)
        return sorted(k for k, v in by.items() if len(v) == most)

    def scores(self, arm, scenario, protocol, seed, tool):
        """{query: {score: value} or None for a failed forecast}, or None where nothing is scored."""
        rotations = self.seen.get((arm, scenario, seed, tool))
        if not rotations:
            return None
        combined = {}
        for fold, at in rotations.items():
            rows, _ = rows_at(str(at / "scores" / f"{scenario}-{protocol}.json"))
            if rows is None:
                return None
            combined.update({(fold, q): v for q, v in rows.items()})
        return combined

    def unasked(self, arm, scenario, protocol, seed, tool):
        """Queries that the circumstance cannot ask."""
        return sum(rows_at(str(at / "scores" / f"{scenario}-{protocol}.json"))[1]
                   for at in self.seen.get((arm, scenario, seed, tool), {}).values())

    def notes(self, arm, scenario, seed, tool):
        combined = {}
        for fold, at in self.seen.get((arm, scenario, seed, tool), {}).items():
            f = at / "scores" / f"{scenario}-support.json"
            if f.exists():
                combined.update({(fold, q): v for q, v in json.loads(f.read_text(encoding="utf-8")).items()})
        return combined


@lru_cache(maxsize=20000)
def rows_at(path):
    """({query: scores, or None for a failed forecast}, number of queries that cannot be asked)."""
    p = Path(path)
    if not p.exists():
        return None, 0
    rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
    asked = [r for r in rows if UNASKED not in (r.get("failed") or "")]
    return {r["query_id"]: r["scores"] for r in asked}, len(rows) - len(asked)


def tool_of(row):
    return row.scope["predict"][0][1].split("/")[-1]


def order(tool):
    return int("".join(c for c in tool if c.isdigit()) or 0)


def means(book, arm, scenario, protocol, name, seeds):
    """{tool: score averaged over its queries, then over the seeds; None where one of its forecasts failed or is not finished}, the same over the answered
    queries alone, and how many failed."""
    strict, rest, failed = {}, {}, 0
    for t in set.intersection(*(book.tools(arm, scenario, s) for s in seeds)) if seeds else ():
        per, bad = [], 0
        for s in seeds:
            got = book.scores(arm, scenario, protocol, s, t)
            if not got:
                break
            bad += sum(v is None for v in got.values())
            x = [v[name] for v in got.values() if v is not None and v.get(name) is not None]
            per.append(float(np.mean(x)) if x else None)
        if len(per) == len(seeds) and (bad or None not in per):
            failed, some = failed + bad, [v for v in per if v is not None]
            strict[t] = None if bad else float(np.mean(per))
            if some:
                rest[t] = float(np.mean(some))
    for a, sc, seed, tool in book.broken:
        if (a, sc) == (arm, scenario) and seed in seeds:
            strict[tool] = None
            failed += 1
    strict |= {t: None for t in book.planned(arm, scenario, seeds) if any((arm, scenario, s, t) in book.of and (arm, scenario, s, t) not in book.seen for s in seeds)}  # not finished
    by = lambda d: dict(sorted(d.items(), key=lambda v: order(v[0])))
    return by(strict), by(rest), failed


SAID = ("control_mean", "candidate_mean", "improvement", "interval", "improved", "sign_flip_p", "without_one_tool", "tool_that_matters", "without_T10", "worst_tool")


def verdict(a, b, bad):
    """What two sets of scores {tool: mean over the answered queries} say. bad: tools with a failed or missing forecast of either arm. One such tool leaves
    the result undefined; then the answered queries alone speak under the name `answered_only`."""
    said = None
    if len(a) >= 3:
        p = metrics.paired(a, b)
        lone = {t: float(np.mean([v for k, v in p.per_asset.items() if k != t])) for t in a}
        ends = sorted(lone, key=lone.get)
        said = dict(control_mean=float(np.mean(list(a.values()))), candidate_mean=float(np.mean(list(b.values()))), improvement=p.improvement, interval=list(p.interval), improved=p.improved, sign_flip_p=p.sign_flip_p,
                    without_one_tool=[lone[ends[0]], lone[ends[-1]]], tool_that_matters=ends[0] if p.improvement > 0 else ends[-1], without_T10=lone.get("T10"),
                    worst_tool=dict(control=max(a, key=a.get), candidate=max(b, key=b.get), control_score=max(a.values()), candidate_score=max(b.values())), per_tool=p.per_asset)
    if not bad:
        return said and dict(said, undefined=[], answered_only=None)
    if len(set(a) | set(bad)) < 3:
        return None
    return dict({k: None for k in SAID}, per_tool={t: None if t in bad or said is None else said["per_tool"][t] for t in sorted(set(a) | set(bad), key=order)}, undefined=sorted(bad, key=order), answered_only=said)


def contrast(book, control, candidate, scenario, protocol, name, seeds, keep=None, only=None, weight=None):
    """Improvement of `candidate` over `control` on the same questions, control minus candidate: positive is better, for every score that is better when
    lower. It is None, with the tools named under `undefined`, where a forecast of either arm failed or is missing (`missing`: planned for one of them and
    not there for both). keep: (query, scores of one of them) -> bool. only: tools. weight: of a query inside its tool. Returns None with fewer than three common tools."""
    a, b, bad, asked, lost, book = {}, {}, set(), 0, dict(control=0, candidate=0, overlap=0, unasked=0), book.shared(control, candidate)
    common = set.intersection(*(book.tools(n, scenario, s) for n in (control, candidate) for s in seeds)) if seeds else set()
    planned = {t for n in (control, candidate) for x, s, _, t in book.of if (x, s) == (n, scenario)} if only is None else set(only)
    crashed = sorted([list(k[:1] + k[2:]) for k in book.broken if k[0] in (control, candidate) and k[1] == scenario and k[2] in seeds and k[3] in planned], key=str)
    for t in sorted(common if only is None else common & set(only), key=order):
        x, y = [], []
        for s in seeds:
            u, v = book.scores(control, scenario, protocol, s, t), book.scores(candidate, scenario, protocol, s, t)
            if u is None or v is None:
                break
            away = {q for n in (control, candidate) for q, m in book.notes(n, scenario, s, t).items() if not m["tasks"].get("matched", True)} if scenario.startswith("matched") else set()
            lost["unasked"] += max(book.unasked(n, scenario, protocol, s, t) for n in (control, candidate))
            p, q, share = [], [], []
            for k in sorted(set(u) | set(v)):
                one = u.get(k) or v.get(k)  # what the outcome of this query supports is the same for both
                if k in away:
                    lost["overlap"] += one is None or one.get(name) is not None
                elif one is not None and (one.get(name) is None or keep is not None and not keep(k, one)):
                    continue
                elif u.get(k) is None or v.get(k) is None:
                    lost["control"] += u.get(k) is None
                    lost["candidate"] += v.get(k) is None
                    bad.add(t)
                elif u[k].get(name) is not None and v[k].get(name) is not None:
                    p.append(u[k][name])
                    q.append(v[k][name])
                    share.append(1.0 if weight is None else weight(k))
            asked += len(p)
            if p:
                x.append(float(np.average(p, weights=share)))
                y.append(float(np.average(q, weights=share)))
        if len(x) == len(seeds) or x and t in bad:
            a[t], b[t] = float(np.mean(x)), float(np.mean(y))
    gone = bad | {k[2] for k in crashed}
    away = {t for t in planned - gone if t not in common}
    got = verdict(a, b, gone | away) if len(set(a) | gone) >= 3 else None
    return got and dict(control=control, candidate=candidate, scenario=scenario, protocol=protocol, score=name, seeds=list(seeds), tools=len(got["per_tool"]), missing=sorted(away, key=order), queries=asked, lost=lost, failed_jobs=crashed, **got)


def shared_seeds(book, names, scenario):
    book = book.shared(*names)
    s = [set(book.seeds(n, scenario)) for n in names]
    return tuple(sorted(set.intersection(*s))) if s else ()


def askable(config):
    """(arm, circumstance, protocol) -> can this arm ever be asked that? By the settings alone, so that a comparison which is only not there yet is not
    taken for one that makes no sense: a direct model of the event has no path, a trajectory rival no life, and step 16 is a table of numbers."""
    from .jobs import asked, v31_of
    from .rivals import PROTOCOLS
    arms, (base, (names, _)) = config.arms["arms"], v31_of(config)
    old = {v: names.get(k, {}).get("scenarios", base["scenarios"]) for k, v in OLD.items()}

    def can(arm, scenario, protocol):
        if arms[arm]["version"] != "4":
            return scenario in old.get(arm, ())
        kind = config.arm(arm).get("rival", {}).get("kind")
        mine = None if kind is None else {"path", "same", "window"} if "path" in PROTOCOLS[kind] else {"event", "registered", "decisions", "window"}
        return scenario in asked(config, arm) and (mine is None or protocol in mine)
    return can


def family(book, pairs, questions, can=None):
    """All comparisons of one family. Holm's correction runs over the pairs, separately for each question. One that is undefined or not scored yet keeps its
    place among them, as one that shows nothing, so that neither a failure nor an early look makes the others look better. can: askable(config)."""
    out = []
    for scenario, protocol, name in questions:
        got = []
        for a, b in pairs:
            if can is None or can(a, scenario, protocol) and can(b, scenario, protocol):
                seeds = shared_seeds(book, (a, b), scenario)
                got.append(contrast(book, a, b, scenario, protocol, name, seeds) or dict(dict.fromkeys(SAID), control=a, candidate=b, scenario=scenario, protocol=protocol, score=name, seeds=list(seeds), tools=0, queries=0, lost={}, failed_jobs=[], per_tool={}, undefined=[],
                                                                                        missing=sorted(book.planned(a, scenario, seeds) | book.planned(b, scenario, seeds), key=order), answered_only=None))
        if not any(c["tools"] for c in got):
            continue
        for i, p in metrics.holm({i: 1.0 if c["improvement"] is None else c["sign_flip_p"] for i, c in enumerate(got)}).items():
            got[i]["holm_p"] = None if got[i]["improvement"] is None else float(p)
        out += got
    return out


# what the tables are made of

def targets_of(book, dataset="nonastreda"):
    """{tool: Targets of its queries} and {tool: names of these queries}, computed again from the times of the readings (II.7)."""
    from p14_common.replay import queries

    from ..scenarios import measured
    w, tables, names = run.world(dataset), {}, {}
    for arm, r in book.rows:
        if r.stage == "forecast" and tool_of(r) not in tables:
            scope = run.scope_of(r.scope)
            asked = queries([v for v in w.records if v.acquisition.asset == scope.predict[0]], scope.predict[0])
            wear = measured(scope, w.labels(), asked)
            asked = [q for q in asked if q.query_id in wear]
            tables[tool_of(r)], names[tool_of(r)] = pt.make([q.exposure for q in asked], [wear[q.query_id] for q in asked]), [q.query_id for q in asked]
    return tables, names


def odds(tables, names, strata=4):
    """{query: chance that at least one of its horizons can be judged}, as the share among all readings in the same quarter of the wear. Worn tools lose their later
    readings, so the queries with a target speak too little of them; weighting by one over this chance shows how far a comparison hangs on that (II.7)."""
    if not tables:
        return {}
    wear, ok = np.concatenate([t.wear for t in tables.values()]), np.concatenate([(t.index >= 0).any(1) for t in tables.values()])
    at = np.searchsorted(np.quantile(wear, np.arange(1, strata) / strata), wear, side="right")
    share = {j: float(ok[at == j].mean()) for j in np.unique(at)}
    return {k: share[j] for k, j in zip([n for t in tables for n in names[t]], at)}


def supports(tables):
    """Counts of the supported future wear changes (II.7): per horizon, per tool, whether losing one goes with the wear, and how many queries have all three."""
    full = {t: int((v.index >= 0).all(1).sum()) for t, v in tables.items()}
    return dict(readings=int(sum(len(v.s) for v in tables.values())), tools=len(tables), horizons=pt.support(tables), complete=sum(full.values()),
                per_tool={t: dict(readings=len(tables[t].s), **{n: int((tables[t].index[:, j] >= 0).sum()) for j, n in enumerate(pt.NAMES)}, complete=full[t]) for t in sorted(tables, key=order)})


def circumstances_of(book, main, names, seed):
    """An arm under every declared circumstance against the usual one, on the same queries: what is lost, and what it still had to go on."""
    out = []
    for group, n in names:
        tools = sorted(book.planned(main, n, (seed,)), key=order)
        if not tools:
            continue  # in none of these lists
        pair, line = book.beside(main, n), dict(arm=main, group=group, name=n, tools=len(tools))
        for protocol, score in (("path", "energy"), ("registered", "log_score"), ("registered", "absolute_error"), ("window", "brier")):
            c = compare_circumstances(pair, main, "natural", n, protocol, score, seed, tools)
            if c:
                line[f"{protocol} {score}"] = c
        line["covered"] = means(book, main, n, "registered", "covered", (seed,))[0]
        notes = [v for t in tools for v in pair.notes(main, n, seed, t).values()]
        usual = [v for t in tools for v in pair.notes(main, "natural", seed, t).values()]
        count = lambda rows, k: sum(k in v["roots"] for v in rows)
        line |= dict(forecasts=len(notes), failed=sum(bool(v["failed"]) for v in notes), without_evidence=sum(not v["tasks"].get("evidence", True) for v in notes),
                     roots_left={FEEDS[k]: round(count(notes, k) / max(count(usual, k), 1), 3) for k in FEEDS}, feeds=[FEEDS[k] for k in FEEDS if count(notes, k)])
        out.append(line)
    return out


def compare_circumstances(book, arm, usual, other, protocol, name, seed, tools):
    """The arm under a circumstance against the same arm without it, on the queries that both can be asked. Undefined where a forecast failed or is
    missing, as everywhere."""
    a, b, bad = {}, {}, set()
    for t in tools:
        if any((arm, n, seed, t) not in book.seen or (arm, n, seed, t) in book.broken for n in (usual, other)):
            bad.add(t)
            continue
        u, v = book.scores(arm, usual, protocol, seed, t) or {}, book.scores(arm, other, protocol, seed, t) or {}
        both = [k for k in u.keys() & v.keys() if not (u[k] or v[k]) or (u[k] or v[k]).get(name) is not None]
        if any(u[k] is None or v[k] is None for k in both):
            bad.add(t)
        both = [k for k in both if u[k] and v[k] and u[k].get(name) is not None and v[k].get(name) is not None]
        if both:
            a[t], b[t] = float(np.mean([u[k][name] for k in both])), float(np.mean([v[k][name] for k in both]))
    got = verdict(a, b, bad)
    if got is None:
        return None
    turned = lambda s: s and dict(usual=s["control_mean"], changed=s["candidate_mean"], loss=-s["improvement"], interval=[-s["interval"][1], -s["interval"][0]], worse=len(s["per_tool"]) - s["improved"])
    said = turned(got["answered_only"]) if bad else turned(got)
    return dict(dict.fromkeys(("usual", "changed", "loss", "interval", "worse")) if bad else said, tools=len(got["per_tool"]), undefined=got["undefined"], answered_only=said if bad else None)


def overlap(book, seed):
    """Per arm and kind of matching: queries, those with empty strata, mean probability without a particle, particles needed."""
    out = []
    for arm in book.arms():
        for n in ("matched", "matched-fine", "matched-rate"):
            v = [x for t in book.tools(arm, n, seed) for x in book.notes(arm, n, seed, t).values() if x["overlap"]]
            if v:
                o = [x["overlap"] for x in v]
                out.append(dict(arm=arm, name=n, queries=len(v), with_empty_strata=sum(x["empty"] > 0 for x in o), probability_lost=float(np.mean([x["lost"] for x in o])), most_lost=max(x["lost"] for x in o),
                                particles={str(k): c for k, c in sorted(Counter(x["particles"] for x in o).items())}))
    return out


def reports(book, stage):
    """[(arm, row, content of fit.json)] of the finished rows of a stage."""
    out = []
    for arm, r in book.rows:
        if r.stage == stage and manifests.get_status(run.folder(r))["status"] == "SUCCEEDED":
            out.append((arm, r, json.loads((run.folder(r) / "fit.json").read_text(encoding="utf-8"))))
    return out


def recovered(book):
    """Known truth (II.7): the score of the main arm on recordings that show the past of a tool against the same tools, paths and readings with recordings that do
    not. In the null world the past has no effect, so nothing may be gained there. Finding the hidden numbers is a question of its own."""
    by, latent = {}, {}
    for _, _, v in reports(book, "recovery"):
        by.setdefault(v["world"], {}).setdefault(v["cohort"], {})[v["history"]] = v
        latent.setdefault((v["world"], v["history"]), []).append(v["latent"])
    out = dict(synthetic=True, worlds={}, latent={f"{w}, {h} the past": {k: [x[k] for x in v] for k in v[0]} for (w, h), v in latent.items()})
    for w, cohorts in by.items():
        gains = {}
        for k, v in cohorts.items():
            if {"with", "without"} <= set(v):
                common = sorted(set(v["with"]["scores"]) & set(v["without"]["scores"]))
                gains[f"cohort {k}"] = (float(np.mean([v["without"]["scores"][t] for t in common])), float(np.mean([v["with"]["scores"][t] for t in common])))
        if len(gains) >= 3:
            p = metrics.paired({k: a for k, (a, _) in gains.items()}, {k: b for k, (_, b) in gains.items()})
            out["worlds"][w] = dict(cohorts=len(gains), without=float(np.mean([a for a, _ in gains.values()])), with_past=float(np.mean([b for _, b in gains.values()])), gain=p.improvement, interval=list(p.interval), better=p.improved,
                                    each=p.per_asset, covered={k: float(np.mean([v["with"]["dynamic"][k] for v in cohorts.values() if v.get("with") and v["with"]["dynamic"][k] is not None])) for k in ("covered_200", "covered_400", "covered_800")
                                                               if any(v.get("with") and v["with"]["dynamic"].get(k) is not None for v in cohorts.values())})
    return out


def sudden(book):
    """Sudden wear (V4, II.4): one line per world and arm over all tools of all cohorts, and the gain in the path score by the arm with jumps. Shares are of
    counts put together; their intervals resample tools."""
    by = {}
    for arm, _, v in reports(book, "sudden"):
        by.setdefault(v["world"], {}).setdefault(arm, {}).update({f"{v['cohort']}/{t.split('/')[-1]}": x for t, x in v["tools"].items()})
    lines, gains = [], {}
    for world, arms in by.items():
        for arm, tools in arms.items():
            v, rng = list(tools.values()), np.random.default_rng(0)

            def share(top, below):
                """(share, 95% interval over tools) of counts, None where nothing was asked."""
                a, b = np.array([top(x) for x in v], float), np.array([below(x) for x in v], float)
                if not b.sum():
                    return None
                i = rng.integers(0, len(v), (2000, len(v)))
                return [float(a.sum() / b.sum()), *np.quantile(a[i].sum(1) / np.maximum(b[i].sum(1), 1), [0.025, 0.975]).tolist()]
            line = dict(world=world, arm=arm, cohorts=len({k.split("/")[0] for k in tools}), tools=len(v), clean_intervals=sum(x["clean_intervals"] for x in v), true_jumps=sum(x["true_jumps"] for x in v),
                        covered_present=share(lambda x: x["covered_present"], lambda x: x["present"]))
            for word in ("online", "later"):
                line[word] = dict(false=share(lambda x: x[word]["false"], lambda x: x["clean_intervals"]), false_per_ks=share(lambda x: x[word]["false"], lambda x: x["clean_ks"]), found=share(lambda x: x[word]["found"], lambda x: x["jump_intervals"]),
                                  found_nearby=share(lambda x: x[word]["found_nearby"], lambda x: x["jump_intervals"]))
            # an interval that holds 90 % of what may happen holds more of the futures without a jump and fewer of those with one: only all of them together can be held against it
            kinds = {h: [h] for h in {h for x in v for h in x["futures"]} if "jump" in h}
            for h in {h.split()[0] for x in v for h in x["futures"]}:
                kinds |= {h: [h, f"{h} with a jump"], f"{h} without a jump": [h]}
            count = lambda x, h, what: sum(x["futures"].get(k, {}).get(what, 0) for k in kinds[h])
            line["covered_future"] = {h: share(lambda x: count(x, h, "covered"), lambda x: count(x, h, "asked")) for h in sorted(kinds, key=lambda h: (len(h), h))}
            lines.append(line)
        if len(arms) == 2 and "a43_continuous" in arms:
            a = arms["a43_continuous"]
            b = next(x for n, x in arms.items() if n != "a43_continuous")
            both = [k for k in a if k in b and a[k]["energy"] is not None and b[k]["energy"] is not None]
            if len(both) >= 3:
                p = metrics.paired({k: a[k]["energy"] for k in both}, {k: b[k]["energy"] for k in both})
                gains[world] = dict(gain=p.improvement, interval=list(p.interval), better=p.improved, tools=len(both))
    return dict(synthetic=True, lines=lines, gains=gains, trusted=trusted(lines))


BELIEVED = dict(false=0.05, covered=(0.80, 0.97), found=0.5)  # written before any run: share of intervals without a jump that may be reported as one, coverage of the 90 % intervals, share of the jumps to be found


def trusted(lines):
    """{demand: met, or None where nothing was measured} for the arm with jumps. The jumps of real tools are shown as numbers of the model and not as something
    seen unless all three hold; a cause is never named for one."""
    mine = [v for v in lines if v["arm"] != "a43_continuous"]
    if not mine:
        return {}
    low, high = BELIEVED["covered"]
    false = [v["online"]["false"][0] for v in mine if v["online"]["false"]]
    found = [v["later"]["found_nearby"][0] for v in mine if v["later"]["found_nearby"]]
    covered = [x[0] for v in mine for x in [v["covered_present"], *(x for h, x in v["covered_future"].items() if "jump" not in h)] if x]
    return dict(few_false_jumps=max(false) <= BELIEVED["false"] if false else None, true_jumps_are_found=min(found) >= BELIEVED["found"] if found else None, intervals_hold_the_truth=all(low <= v <= high for v in covered) if covered else None)


def audited(book):
    """One line per arm: passed audits, what failed, and the weakest answers of the instrumentation (III.1)."""
    out = {}
    for arm, r, v in reports(book, "audit"):
        a = v["audit"]
        x = out.setdefault(arm, dict(audits=0, passed=0, problems=Counter(), largest_reload_difference=0.0, proposal=[], bounds={}, regimes=[]))
        x["audits"] += 1
        x["passed"] += bool(a["passed"])
        x["problems"].update(a["problems"])
        d = (a.get("new_process") or {}).get("largest_difference")
        if isinstance(d, dict):
            x["largest_reload_difference"] = max(x["largest_reload_difference"], *(float(n) for n in d.values() if isinstance(n, (int, float))), 0.0)
        elif isinstance(d, (int, float)):
            x["largest_reload_difference"] = max(x["largest_reload_difference"], float(d))
        if a.get("proposal"):
            x["proposal"].append(a["proposal"])
        x["removed_in"] = a.get("removed_in", {})
        for k, v in (a.get("bounds") or {}).items():
            x["bounds"][k] = max(x["bounds"].get(k, 0.0), float(v))
        if a.get("regimes"):
            x["regimes"].append(a["regimes"])
    return {k: dict(v, problems=dict(v["problems"]), regimes=aligned(v["regimes"])) for k, v in out.items()}


def aligned(fits):
    """Regimes of several fits in the order of their wear rate, slowest first: the labels of two fits need not agree (II.3). relabelled: fits whose order of the
    labels differs from the first fit, which is what a table by label would have mixed."""
    if not fits or len(fits[0]) < 2:
        return None
    order = [tuple(np.argsort([r["rate"] for r in f])) for f in fits]
    get = lambda key: np.array([[f[j][key] for j in o] for f, o in zip(fits, order)])
    return dict(fits=len(fits), relabelled=sum(o != order[0] for o in order), rate=get("rate").mean(0).tolist(), share=get("share").mean(0).tolist(), least=get("share").min(0).tolist(), most=get("share").max(0).tolist())


def cost(book):
    """Finished rows, hours and memory per stage, and seconds per forecast per arm; rows that failed, with the reason."""
    stages, arms, failed = {}, {}, []
    for arm, r in book.rows:
        s = manifests.get_status(run.folder(r))
        x = stages.setdefault(r.stage, dict(rows=0, succeeded=0, failed=0, hours=0.0, peak_mb=0.0))
        x["rows"] += 1
        x["succeeded"] += s["status"] == "SUCCEEDED"
        x["failed"] += s["status"] == "FAILED"
        x["hours"] += (s.get("seconds") or 0.0) / 3600
        x["peak_mb"] = max(x["peak_mb"], s.get("peak_mb") or 0.0)
        if s["status"] == "FAILED":
            failed.append(dict(row=r.run_id, stage=r.stage, arm=arm, tool=tool_of(r), seed=r.seed, reason=s.get("reason")))
    for arm, r, v in reports(book, "forecast"):
        for n, c in (v.get("scenarios") or {}).items():
            if n == "natural" and c.get("queries") and "seconds" in c:
                arms.setdefault(arm, []).append(c["seconds"] / c["queries"])
    return dict(progress=book.progress, stages=stages, seconds_per_forecast={k: float(np.mean(v)) for k, v in arms.items()}, failed=failed)


def matrix(book, config, audits, historic=None):
    """Arm by requirement: how far every arm has come. The words are those of the state protocol; GPU_CHECKED needs a row that ran on one."""
    out = []
    expected = set()  # the registered pairs with every seed. What the lists do not plan is said beside the state and does not hold it back
    if config.full["dataset"] == "nonastreda":
        from .jobs import v31_of
        expected = {(scope.fold, scope.predict[0].name.split("/")[-1], seed) for scope in run.splits(v31_of(config)[0]) for seed in config.full["seeds"]}
    for n, a in config.arms["arms"].items():
        mine = [(r, manifests.get_status(run.folder(r))["status"]) for arm, r in book.rows if arm == n]
        ends = [s for r, s in mine if r.stage in ("joint", "rival")]
        cards = {(json.loads((run.folder(r) / "fit.json").read_text(encoding="utf-8")).get("hardware") or {}).get("gpu") for r, s in mine if s == "SUCCEEDED" and r.stage in ("joint", "rival", "forecast")}
        planned_scores = {key for key in book.of if key[0] == n}
        scored = planned_scores and all(key in book.seen for key in planned_scores)
        covered = {(fold, tool, seed) for (arm, scenario, seed, tool), rotations in book.seen.items() if arm == n and scenario == "natural" for fold in rotations}
        checked = [status for r, status in mine if r.stage == "audit"]
        activity = a["version"] != "4" or bool(checked) and all(v == "SUCCEEDED" for v in checked) and audits.get(n, {}).get("passed") == len(checked)
        forecast = [s for r, s in mine if r.stage == "forecast"]
        state = "PLANNED" if not mine else "FAILED" if any(s == "FAILED" for _, s in mine) else ("EMPIRICALLY_EVALUATED" if config.full["dataset"] == "nonastreda" else "FIXTURE_PASSED") if forecast and all(s == "SUCCEEDED" for s in forecast) and scored and activity else "GPU_CHECKED" if any(cards - {None}) else "IMPLEMENTED"
        if n == "step16" and historic:
            state = "EMPIRICALLY_EVALUATED"  # the published development reference
        out.append(dict(arm=n, version=a["version"], group=a["group"], against=a["against"], change=json.dumps(a["change"], sort_keys=True), says=a["says"], state=state, fitted=f"{ends.count('SUCCEEDED')}/{len(ends)}", forecast=f"{forecast.count('SUCCEEDED')}/{len(forecast)}",
                        seeds=",".join(map(str, book.seeds(n, "natural"))), pairs=f"{len(covered)}/{len(expected) or len(covered)}", matched=",".join(map(str, book.seeds(n, "matched"))), audits=f"{audits[n]['passed']}/{audits[n]['audits']}" if n in audits else "-", gpus=", ".join(sorted(c for c in cards if c))))
    return out


def read_at(row, names):
    """{query: um} of the wear readings of the forecast tool at some passes. Outcomes: only this process opens them, long after the study has ended."""
    from p14_common.replay import queries

    from ..scenarios import measured
    w, scope = run.world(row.scope["predict"][0][0]), run.scope_of(row.scope)
    asked = [q for q in queries([v for v in w.records if v.acquisition.asset == scope.predict[0]], scope.predict[0]) if q.query_id in names]
    return measured(scope, w.labels(), asked)


def covered_by(book, arm):
    """{particles: share of the readings of the present wear inside the 90 % interval of the filter}, over passes, repeats and tools with equal weight per tool."""
    out = {}
    for a, r, v in reports(book, "converge"):
        if a == arm and v.get("queries"):
            wear = read_at(r, v["queries"])
            for p in v["particles"]:
                x = np.array([[low <= wear[q] <= high for q, (low, high) in zip(v["queries"], once) if q in wear] for once in p["intervals"]], float)
                if x.size:
                    out.setdefault(p["particles"], []).append(float(x.mean()))
    return {k: float(np.mean(v)) for k, v in out.items()}


def trained(book):
    """Per arm and stage: the epochs that the tools left out have chosen, and in how many fits the start of the stage had the better trajectory score. No stage ends
    before its warm-up is over, so a stage that did not help shows here and in the scores."""
    seen, out = set(), []
    fits = {}
    for arm, r, v in reports(book, "forecast"):
        key = arm, tool_of(r), r.scope["fold"], r.seed
        if key not in seen and v.get("v4"):
            seen.add(key)
            for name, s in v["v4"].items():
                if "/" in name and isinstance(s, dict) and s.get("watch"):
                    fits.setdefault((arm, name.split("/")[1]), []).append(s)
    for (arm, stage), s in fits.items():
        e = [v["epochs"] for v in s]
        out.append(dict(arm=arm, stage=stage, fits=len(s), least=min(e), median=float(np.median(e)), most=max(e), allowed=s[0]["most"], warm_up=s[0]["least"], better_at_start=sum(v["better_at_start"] for v in s), skipped=sum(v["skipped"] for v in s)))
    return out


def solver(book):
    """Worst figures over the tools of the studies of filter, draws, step and long step."""
    top = lambda rows, key, fields: [dict({key: k}, **{f: max(r[f] for r in rows if r[key] == k and r[f] is not None) for f in fields if any(r[key] == k and r.get(f) is not None for r in rows)}, tools=sum(r[key] == k for r in rows))
                                     for k in sorted({r[key] for r in rows})]
    out = {}
    for arm in book.arms():
        c = [v for a, _, v in reports(book, "converge") if a == arm]
        if c:
            inside = covered_by(book, arm)
            out.setdefault(arm, {})["particles"] = top([r for v in c for r in v["particles"]], "particles", ("risk_p95", "median_p95_s", "wear_p95_um", "bias_of_risk", "spread_of_it", "seconds"))
            for p in out[arm]["particles"]:
                p["least_effective_share"], p["fewest_ancestors"] = (min(r[k] for v in c for r in v["particles"] if r["particles"] == p["particles"]) for k in ("least_effective_share", "fewest_ancestors"))
                p["covered"] = inside.get(p["particles"])
            out[arm]["draws"] = top([r for v in c for r in v["draws"]], "draws", ("risk_p95", "median_p95_s"))
            out[arm]["surrogate"] = {k: max(v["surrogate"][k] for v in c) for k in c[0]["surrogate"]}
            other = [v["transition"] for v in c if v.get("transition")]
            if other:
                out[arm]["transition"] = dict(tools=len(other), agree=sum(v["agrees"] for v in other), **{k: max((v[k] for v in other if v[k] is not None), default=None) for k in ("risk", "risk_by_chance", "median_s", "median_s_by_chance", "wear_um")})
        r = [v["worst"] for a, _, v in reports(book, "refine") if a == arm and v.get("worst")]
        if r:
            out.setdefault(arm, {})["steps"] = {k: {n: max(v[k][n] for v in r if k in v) for n in r[0][k]} for k in r[0]}
            same = [v["same_law_as_the_forecasts"] for a, _, v in reports(book, "refine") if a == arm and v.get("worst")]
            out[arm]["same_law_as_the_forecasts"] = {k: sum(v[k] for v in same) for k in ("compared", "disagree")}
        q = [v for a, _, v in reports(book, "coarse") if a == arm]
        if q:
            out.setdefault(arm, {})["long_step"] = {kind: {k: f"{sum(v[kind]['accepted'][k] for v in q if kind in v)}/{sum(kind in v for v in q)}" for k in q[0]["own"]["accepted"]} for kind in ("own", "joint") if any(kind in v for v in q)}
    return out


def draws_enough(book, seeds):
    """Difference between the path score of 2,048 and of 1,024 futures, per arm: mean over tools and the largest of one tool."""
    out = {}
    for arm in book.arms():
        s = [k for k in seeds if k in book.seeds(arm, "anchored")]
        a, b = (means(book, arm, "anchored", p, "energy", s)[1] for p in ("path", "path1024"))
        d = [b[t] - a[t] for t in a if t in b]
        if d:
            out[arm] = dict(mean=float(np.mean(d)), largest=float(np.max(np.abs(d))))
    return out


def report(paths, config, where, old=None):
    """Everything above as one JSON file, a readable page and CSV tables. paths: job lists, of V3.1 too. old: scores of the earlier models."""
    from ..studies import decision_tables
    book, where = Book(paths), Path(where)
    arms, main, first = config.arms["arms"], config.main, config.full["seeds"][0]
    group = lambda *names: [(a["against"], n) for n, a in arms.items() if a["group"] in names and a["against"] and n != main]
    laws = [(n, main) for n in ("a41", "a42", "a43_continuous", "v31", "v32")]
    can, (tables, names) = askable(config), targets_of(book, config.full["dataset"])
    chance = odds(tables, names)
    body = dict(lists=[Path(p).name for p in book.lists], job_code=sorted({r.code for _, r in book.rows}), code=manifests.code_state(run.ROOT), main=main, dataset=config.full["dataset"], support=supports(tables), main_family=family(book, laws, QUESTIONS["main"], can),
                matched_family=family(book, [("no_rate_evidence", main)] + laws[:3], QUESTIONS["matched"], can))
    body["one_change"] = {g: family(book, group(g), QUESTIONS["arms"], can) for g in ("ablation", "inference", "observation", "target", "solver", "route", "calibration", "rival")}
    body["laws"] = family(book, group("primary"), QUESTIONS["arms"], can)
    body["complete_cases"] = [c for a, b in laws for c in [contrast(book, a, b, "anchored", "path", "energy", shared_seeds(book, (a, b), "anchored"), keep=lambda q, s: s["coordinates"] == 3)] if c]
    body["reweighted"] = [c for a, b in laws for c in [contrast(book, a, b, "anchored", "path", "energy", shared_seeds(book, (a, b), "anchored"), weight=lambda q: 1 / max(chance.get(q[1], 1.0), 0.05))] if c]
    changes = [(g, n) for g, v in config.arms["interventions"].items() for n in v]
    body["circumstances"] = [c for arm in (main, "no_rate_evidence", "v31") for c in circumstances_of(book, arm, changes, first)]
    body["trained"] = trained(book)
    body["overlap"], body["recovery"], body["audits"] = overlap(book, first), recovered(book), audited(book)
    body["sudden"] = sudden(book)
    body["solver"], body["draws"], body["cost"] = solver(book), draws_enough(book, config.full["seeds"]), cost(book)
    body["step16"] = historical_reference() if config.full["dataset"] == "nonastreda" else None
    body["matrix"] = matrix(book, config, body["audits"], body["step16"])
    body["earlier"] = earlier(book, old, main, body["step16"]) if body["step16"] and old else []
    body["table"] = table(book)
    choices = decision_tables([p for p in paths if any("upstream" in r.inputs for r in manifests.read_rows(p))], [main, "a41", "a42", "a43_continuous", "no_rate_evidence"])
    write(where, body, choices)
    return where / "v4.md"


def table(book):
    out = []
    for arm in book.arms():
        for scenario in sorted({s for a, s, _, _ in book.seen if a == arm}, key=lambda s: (s not in ("natural", "anchored"), s)):
            seeds = book.seeds(arm, scenario)
            for protocol, names in TABLE.items():
                line = dict(arm=arm, circumstances=scenario, protocol=protocol, seeds=" ".join(map(str, seeds)))
                for n in names:
                    v, rest, failed = means(book, arm, scenario, protocol, n, seeds)
                    if v:
                        line |= {n: None if None in v.values() else float(np.mean(list(v.values()))), "tools": len(v), "failed": failed}
                        if None in v.values() and rest:
                            line[f"{n}, answered only"] = float(np.mean(list(rest.values())))
                if "tools" in line:
                    out.append(line)
    return out


def historical_reference():
    """Frozen 40-rotation Step 16 development evidence, with original units and per-tool means."""
    root = run.ROOT / "docs/hcdg/results"
    out = {}
    for task, file, suffix, unit in (("lifetime", "rates", "", "cutting_s"), ("wear16", "ahead", ", 16 passes ahead", "um")):
        path = root / f"step-16-{file}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data["scope"].startswith("40 paired inner splits"):
            raise ContractError(f"unrecognized historical split scope in {path}")
        out[task] = dict(source=path.relative_to(run.ROOT).as_posix(), scope=data["scope"], unit=unit,
                         models={name: data["models"][name + suffix] for name in ("own speed", "one speed")})
    return out


def earlier(book, path, main, step16=None):
    """The main arm and V3.1 against the models of the earlier steps on the same pairs of split and tool, for the life alone: they forecast no path."""
    old, out = json.loads(Path(path).read_text(encoding="utf-8")), []
    # Baseline scores are already averaged across these historical rotations.
    # A comparison may use only tools with exactly the same completed folds.
    pairs = {}
    for fold, tool in old["pairs"]:
        pairs.setdefault(tool.split("/")[-1], set()).add(fold)
    controls = dict(old["per_tool"])
    if step16:
        historic = step16["lifetime"]["models"]["own speed"]["per_tool"]
        controls["step16"] = {t.split("/")[-1]: dict(absolute_error=v["mae"], log_score=v["log_score"], interval_score=v["interval_score"]) for t, v in historic.items()}
    for n, tools in controls.items():
        for arm in ("v31", main):
            seeds = [k for k in book.seeds(arm, "natural") if all(set(book.of.get((arm, "natural", k, t), {})) == at for t, at in pairs.items())]  # those with every pair
            for score in ("absolute_error", "log_score", "interval_score"):
                (strict, b, _), a = means(book, arm, "natural", "registered", score, seeds), {t: v[score] for t, v in tools.items() if v.get(score) is not None}
                matched = {t for t in a if seeds and all(set(book.of.get((arm, "natural", k, t), {})) == pairs.get(t) for k in seeds)}
                both, bad = sorted(matched & set(b), key=order), {t for t, v in strict.items() if v is None and t in matched}
                got = None if n == "elapsed life" and score == "interval_score" else verdict({t: a[t] for t in both}, {t: b[t] for t in both}, bad)
                if got:
                    out.append(dict(control=n, candidate=arm, scenario="natural", protocol="registered", score=score, seeds=seeds, tools=len(got["per_tool"]), **got))
    return out


# pages

def number(v, digits=3):
    return "-" if v is None else v if isinstance(v, str) else f"{v:.{digits}f}"


def digits(score):
    return 0 if score in ("absolute_error", "signed_error", "interval_score", "width") else 3


COMPARED = ("| Control | Candidate | Circumstances | Score | Seeds | Control | Candidate | Improvement | 95% interval | Tools better | Without one tool | Without T10 | Worst tool, control | Worst tool, candidate | Sign-flip p | Holm p | Questions | Lost |",
            "|---|---|---|---|---|---:|---:|---:|---|---:|---|---:|---|---|---:|---:|---:|---:|")


def compared(c):
    d, said = digits(c["score"]), c["answered_only"] if c["improvement"] is None else c
    f = lambda v, more=1: number(v, d + more)
    head = f"| {c['control']} | {c['candidate']} | {c['scenario']} | {'' if c['protocol'] == 'path' else c['protocol'] + ' '}{c['score']} | {' '.join(map(str, c['seeds']))} |"
    tail = f"{c.get('queries', '-')} | {sum(c['lost'].values()) if 'lost' in c else '-'} |"
    if c["improvement"] is None:
        failed, gone = [t for t in c["undefined"] if t not in c.get("missing", ())], c.get("missing", ())
        why = "undefined, " + ", ".join(f"{word} {', '.join(v)}" for word, v in (("failed on", failed), ("not finished on", gone)) if v) if c["tools"] else "not scored yet"
        rest = f"answered only: {f(said['improvement'])} ({f(said['interval'][0])} to {f(said['interval'][1])})" if said else "-"
        return f"{head} - | - | {why} | {rest} | -/{c['tools']} | - | - | - | - | - | - | {tail}"
    one, worst = c["without_one_tool"], c["worst_tool"]
    return (f"{head} {f(c['control_mean'], 0)} | {f(c['candidate_mean'], 0)} | {f(c['improvement'])} | {f(c['interval'][0])} to {f(c['interval'][1])} | {c['improved']}/{c['tools']} | {f(one[0])} to {f(one[1])} | {f(c['without_T10'])} | {worst['control']}: {f(worst['control_score'], 0)} | {worst['candidate']}: {f(worst['candidate_score'], 0)} | "
            f"{number(c['sign_flip_p'])} | {number(c.get('holm_p'))} | {tail}")


def shown(rows):
    """Comparisons as a table; those that nothing is scored of yet as one line."""
    some, none = [c for c in rows if c["tools"]], sorted({f"`{c['candidate']}` against `{c['control']}`" for c in rows if not c["tools"]})
    return ([*COMPARED, *map(compared, some)] if some else ["Nothing has been scored yet."]) + (["", f"Not scored for every question yet, and counted by Holm's correction as showing nothing: {'; '.join(none)}."] if none else [])


def page(b):
    out = ["# A V4 on the development splits", "", "Written by `python -m wp12_research.run --config configs/research/a/v4/full.yaml --stage report`. Exploratory: these ten tools have been scored many times. Only new tools can confirm anything.", "",
           "Improvement is control minus candidate, so positive means that the candidate is better. Queries are averaged within a tool, then seeds, then tools. Two arms are compared on the same questions. A forecast that failed or is missing leaves the average of its tool undefined, and so the comparison: it is then "
           "marked `undefined`, and what the answered questions alone say stands beside it, which is not a result. `Lost` counts failed forecasts and questions that a circumstance cannot ask.", ""]
    if b["dataset"] != "nonastreda":
        out += [f"**SYNTHETIC ({b['dataset']}): a test of the machine. No number below says anything about a tool.**", ""]
    n = Counter(m["state"] for m in b["matrix"])
    out += [f"Main arm: `{b['main']}`, registered before any score. Arms by state: {', '.join(f'{v} {k}' for k, v in n.items())}. Code of the jobs: {', '.join(c[:8] for c in b['job_code'])}.", ""]
    p = b["cost"]["progress"]
    out += ["## What is missing", "", "| List | Rows | Finished | Failed | Behind a failure | Open |", "|---|---:|---:|---:|---:|---:|", *(f"| {k} | {v['rows']} | {v['finished']} | {v['failed']} | {v['stopped']} | {v['open']} |" for k, v in p.items()), "",
            "This page speaks of these lists alone." + ("" if "wave5" in p else " Arms without a line here belong to a later wave; the other seeds of single changes, and arms that the plan does not name, to wave 5, which is optional." if "wave4" in p else " Arms without a line here belong to a later wave. The comparisons of II.2 to II.6 and the made-up tools of known truth are wave 4. Until its null control has run, a gain from the recorded history (H1) stands on real tools and their shuffled control alone, and the jumps of the model are not shown as events."), ""]
    if b["step16"]:
        out += ["## Step 16 historical reference", "", "Published means on the 40 paired development rotations. The wear comparison used photos only. The lifetime comparison included force.", "",
                "| Target | Unit | Individual speed MAE | Common speed MAE |", "|---|---|---:|---:|"]
        for task, title in (("wear16", "Wear 16 passes ahead"), ("lifetime", "Remaining life")):
            ref = b["step16"][task]
            out.append(f"| {title} | {ref['unit']} | {ref['models']['own speed']['mae']:.2f} | {ref['models']['one speed']['mae']:.2f} |")
        out.append("")
    s = b["support"]
    out += ["## What can be asked", "", f"{s['readings']} readings on {s['tools']} tools; {s['complete']} of them have a later reading near all three horizons.", "", "| Horizon | Supported | Tools | Lost, record ends | Lost, no reading in the window | Mean wear where supported (um) | Mean wear where lost (um) |", "|---|---:|---:|---:|---:|---:|---:|",
            *(f"| {k} | {v['pairs']} | {v['tools']} | {v['record_ends']} | {v['no_reading_in_window']} | {number(v['wear_supported'], 1)} | {number(v['wear_lost'], 1)} |" for k, v in s["horizons"].items()), "",
            "| Tool | Readings | 200 s | 400 s | 800 s | All three |", "|---|---:|---:|---:|---:|---:|", *(f"| {t} | {v['readings']} | {v['200s']} | {v['400s']} | {v['800s']} | {v['complete']} |" for t, v in s["per_tool"].items()), ""]
    r = b["recovery"]
    out += ["## Known truth (synthetic)", "", "The same tools with recordings that show their past and with recordings that do not. In the null world the past has no effect.", "", "| World | Cohorts | Without | With | Gain | 95% interval | Better |", "|---|---:|---:|---:|---:|---|---:|",
            *(f"| {k} | {v['cohorts']} | {number(v['without'])} | {number(v['with_past'])} | {number(v['gain'], 4)} | {number(v['interval'][0], 4)} to {number(v['interval'][1], 4)} | {v['better']}/{v['cohorts']} |" for k, v in r["worlds"].items()), "",
            "Whether the hidden numbers themselves are found is another question:", "", "| World | " + " | ".join(next(iter(r["latent"].values()), {})) + " |" if r["latent"] else "No cohort is finished.", *(["|---|" + "---|" * len(next(iter(r["latent"].values())))] if r["latent"] else []),
            *(f"| {k} | " + " | ".join(", ".join(number(x, 2) for x in w) for w in v.values()) + " |" for k, v in r["latent"].items()), ""]
    held = [k for k, v in b["audits"].items() if v["passed"] < v["audits"]]
    out += ["Read this first. A gain from the past in the null world means that H1 is not believed on real tools. No gain in the other world means that a missing gain on real tools says nothing.", "",
            f"Gradient audits: {sum(v['passed'] for v in b['audits'].values())} of {sum(v['audits'] for v in b['audits'].values())} passed" + (f"; not all of {', '.join(held)}." if held else "."), ""]
    out += ["## Sudden wear (synthetic)", "", "Cohorts with rare jumps of at least 10 um, and four kinds without any: readings that are far off, standstills, spells of fast smooth wear, and plain wear. A jump is reported where at least half of the belief puts 5 um of jumps between two passes, "
            "`at once` from what is known at the end of the interval, `later` after three more passes. In brackets the 95% interval over tools.", ""]
    q, word = lambda x: "-" if x is None else f"{number(x[0])} ({number(x[1])} to {number(x[2])})", lambda v: {True: "yes", False: "NO", None: "not measured"}[v]
    z = b["sudden"]
    out += ["| World | Arm | Tools | True jumps | Intervals without one | False, at once | False, later | False per ks | Found, later | Found within one interval | Present wear covered (90%) | Future covered, 200 / 400 / 800 s (90%) | Future with a jump in it, 800 s |", "|---|---|---:|---:|---:|---|---|---|---|---|---|---|---|",
            *(f"| {v['world']} | {v['arm']} | {v['tools']} | {v['true_jumps']} | {v['clean_intervals']} | {q(v['online']['false'])} | {q(v['later']['false'])} | {q(v['online']['false_per_ks'])} | {q(v['later']['found'])} | {q(v['later']['found_nearby'])} | {q(v['covered_present'])} | "
              f"{' / '.join(number((v['covered_future'].get(h) or [None])[0]) for h in ('200', '400', '800'))} | {q(v['covered_future'].get('800 with a jump'))} |" for v in z["lines"]), "",
            *(f"- {k}: energy score better by {number(v['gain'], 4)} with jumps in the law ({number(v['interval'][0], 4)} to {number(v['interval'][1], 4)}; {v['better']} of {v['tools']} tools)" for k, v in z["gains"].items()), "",
            "Demands written before any run: " + "; ".join(f"{k.replace('_', ' ')}: {word(v)}" for k, v in z["trusted"].items()) + ". Unless all hold, the jumps of the model on real tools are not shown as events. No cause is given for a jump in any case." if z["lines"] else "No cohort is finished.", ""]
    for title, rows, note in (("The main arm against its laws and its predecessors", b["main_family"], "Holm's correction runs over the five controls of one question, those that are not scored yet too."),
                              ("From the same present wear", b["matched_family"], "All arms start from the same draws of the present wear, taken from `no_rate_evidence`. A gain that disappears here was a better estimate of the present, not of the progression. `matched-rate` matches the estimated present rate as well."),
                              ("Queries with all three horizons only", b["complete_cases"], ""),
                              ("Every query weighted by its chance of a later reading", b["reweighted"], "Worn tools lose their later readings. Here a query counts with one over the share of readings at similar wear that have a later one, so the table shows how far the schedule of the readings decides."), ("Against the models of the earlier steps", b["earlier"], "Life only: these models forecast no path. Their numbers are averages over all registered pairs of a tool, so only a tool with all of its pairs finished is compared."), ("Laws and versions, one change at a time", b["laws"], "")):
        out += [f"## {title}", ""] + ([note, ""] if note else []) + shown(rows) + [""]
    names = sorted({t for c in b["main_family"] + b["matched_family"] for t in c["per_tool"]}, key=order)
    out += ["## Every tool", "", "Improvement on each tool, for the comparisons above. `-`: failed or not finished.", "", f"| Control | Candidate | Circumstances | Score | {' | '.join(names)} |", f"|---|---|---|---|{'---:|' * len(names)}",
            *(f"| {c['control']} | {c['candidate']} | {c['scenario']} | {'' if c['protocol'] == 'path' else c['protocol'] + ' '}{c['score']} | {' | '.join(number(c['per_tool'].get(t), digits(c['score']) + 1) for t in names)} |" for c in b["main_family"] + b["matched_family"] if c["tools"]), ""] if names else []
    out += ["## One change at a time", "", "Negative: the change made the model worse, so the part that was changed earns its place.", ""]
    for g, rows in b["one_change"].items():
        out += [f"### {g}", ""] + shown(rows) + [""]
    lines = []
    for c in b["circumstances"]:
        said = lambda x, d: f"{number(x['changed'], d)} ({number(x['loss'], d + 1)}; {number(x['interval'][0], d + 1)} to {number(x['interval'][1], d + 1)})"
        v = lambda k, d: "-" if k not in c else said(c[k], d) if not c[k]["undefined"] else "undefined" + (f"; answered only: {said(c[k]['answered_only'], d)}" if c[k]["answered_only"] else "")
        lines.append(f"| {c['arm']} | {c['group']} | {c['name']} | {', '.join(c['feeds']) or ('clock only' if c['forecasts'] else '-')} | {v('path energy', 3)} | {v('registered log_score', 3)} | {v('registered absolute_error', 0)} | {v('window brier', 3)} | {c['without_evidence']}/{c['forecasts']} | {c['failed']} |")
    out += ["## Other circumstances", "", "The main arm and its control without rate evidence under all of them; V3.1 under the same masks, outages, delays and clocks. Noise, jitter and another device are not run for V3.1.", "", "Score, and in brackets the loss against the usual circumstances with its interval over tools. `What was left` names the recordings that still reached the model after everything derived from a lost one was removed. Forecasts without any evidence are those of the prior and the clock.", "",
            *(["Not in these lists: they belong to wave 3.", ""] if not lines else []), "| Arm | Group | Circumstance | What was left | Path energy | Life, log score | Life, absolute error (s) | Event within 1200 s, Brier | No evidence | Failed |", "|---|---|---|---|---|---|---|---|---:|---:|", *lines, ""]
    out += ["## Overlap of the matched comparison", "", "| Arm | Kind | Queries | With empty strata | Mean probability lost | Largest | Particles needed |", "|---|---|---:|---:|---:|---:|---|",
            *(f"| {o['arm']} | {o['name']} | {o['queries']} | {o['with_empty_strata']} | {number(o['probability_lost'], 4)} | {number(o['most_lost'], 3)} | {', '.join(f'{k}: {v}' for k, v in o['particles'].items())} |" for o in b["overlap"]), ""]
    out += ["## Numerics", ""]
    for arm, v in b["solver"].items():
        out += [f"### {arm}", "", "Worst tool. Targets: risk within 0.01 and median life within 5 s when the effort doubles.", ""]
        if "particles" in v:
            out += ["| Particles | Risk, 95% of states | Median life (s) | Present wear (um) | Log normaliser, spread | Smallest effective share | Fewest ancestors | Readings inside their 90% interval | Seconds |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *(f"| {p['particles']} | {number(p.get('risk_p95'), 4)} | {number(p.get('median_p95_s'), 1)} | {number(p.get('wear_p95_um'), 2)} | {number(p.get('spread_of_it'), 2)} | {number(p.get('least_effective_share'), 3)} | {number(p.get('fewest_ancestors'), 0)} | {number(p.get('covered'), 2)} | {number(p.get('seconds'), 1)} |" for p in v["particles"]), "",
                    "| Futures | Risk, 95% of states | Median life (s) |", "|---:|---:|---:|", *(f"| {p['draws']} | {number(p.get('risk_p95'), 4)} | {number(p.get('median_p95_s'), 1)} |" for p in v["draws"]), ""]
        if v.get("transition"):
            q = v["transition"]
            out += [f"The same fitted model with the transition in the place of its learned proposal, 4,096 particles: agrees on {q['agree']} of {q['tools']} tools. Largest distance: risk {number(q['risk'], 4)} (by chance {number(q['risk_by_chance'], 4)}), median life "
                    f"{number(q['median_s'], 1)} s (by chance {number(q['median_s_by_chance'], 1)}), present wear {number(q['wear_um'], 2)} um. Both have the same target, so a lasting distance is an error in the weights.", ""]
        if v.get("surrogate"):
            q = v["surrogate"]
            out += ["Event term, largest distance between the smooth survival of the training and hard first hits: " + ", ".join(f"{k.split('_')[1]} um {number(x, 4)}" for k, x in q.items() if k.startswith("smooth_")) + f" (Monte Carlo {number(q['monte_carlo'], 4)}); by quadrature of one Gamma step from a normal start: "
                    + ", ".join(f"{k.rsplit('_', 1)[1]} um {number(x, 4)}" for k, x in q.items() if k.startswith("quadrature_bias_")) + f"; drawn paths against that integral {number(q['quadrature_sampling'], 4)} (Monte Carlo {number(q['quadrature_sampling_error'], 4)})"
                    + (f"; exact Gamma integral of the last step {number(q['exact_last_step'], 4)}" if "exact_last_step" in q else "") + ".", ""]
        if "steps" in v:
            out += ["| Step (ks) | Wear, rms (um) | Crossing | Chance (um) |", "|---|---:|---:|---:|", *(f"| {k} | {number(p['wear_rms_um'], 3)} | {number(p['crossing_error'], 4)} | {number(p['monte_carlo_um'], 3)} |" for k, p in v["steps"].items()), "",
                    f"Against the code that makes the forecasts: {v['same_law_as_the_forecasts']['disagree']} of {v['same_law_as_the_forecasts']['compared']} comparisons lie beyond four Monte Carlo errors.", ""]
        if "long_step" in v:
            out += [f"Long step accepted on (tools): {'; '.join(kind + ' ' + ', '.join(f'{k} {n}' for k, n in x.items()) for kind, x in v['long_step'].items())}.", ""]
    out += ["Energy score of 1,024 instead of 2,048 futures, difference:", "", "| Arm | Mean | Largest of one tool |", "|---|---:|---:|", *(f"| {k} | {number(v['mean'], 4)} | {number(v['largest'], 4)} |" for k, v in b["draws"].items()), ""]
    out += ["## Length of the training", "", "Epochs of each stage as the tools left out have chosen them, not before the end of the warm-up. `Start better`: fits in which the stage began with a better trajectory score than it ever had later.", "",
            "| Arm | Stage | Fits | Fewest | Median | Most | Allowed | Warm-up | Start better | Updates left out |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(f"| {t['arm']} | {t['stage']} | {t['fits']} | {t['least']} | {t['median']:g} | {t['most']} | {t['allowed']} | {t['warm_up']} | {t['better_at_start']} | {t['skipped']} |" for t in b["trained"]), ""]
    out += ["## Gradient audits", "", "| Arm | Passed | Reload difference | Problems |", "|---|---:|---:|---|", *(f"| {k} | {v['passed']}/{v['audits']} | {v['largest_reload_difference']:.1e} | {'; '.join(f'{p} ({c})' for p, c in v['problems'].items())[:300] or 'none'} |" for k, v in b["audits"].items()), ""]
    out += ["Largest share of an output within one per cent of a bound, over the fits of an arm (DECISIONS.md, B1 to B12); only shares above 1% are listed. A bound that is met often takes part in the forecast.", "",
            *(f"- {k}: {', '.join(f'{n} {100 * x:.0f}%' for n, x in v['bounds'].items() if x > 0.01) or 'none'}" for k, v in b["audits"].items()), ""]
    if some := {k: v["regimes"] for k, v in b["audits"].items() if v["regimes"]}:
        out += ["Regimes in the order of their wear rate, slowest first. Their labels mean nothing across fits, and no regime stands for a failure mode.", "", "| Arm | Fits | Other order of labels than the first fit | Rate (um/ks) | Share of the belief, mean (least to most) |", "|---|---:|---:|---|---|",
                *(f"| {k} | {v['fits']} | {v['relabelled']} | {', '.join(number(x, 1) for x in v['rate'])} | {', '.join(f'{number(s, 2)} ({number(lo, 2)} to {number(hi, 2)})' for s, lo, hi in zip(v['share'], v['least'], v['most']))} |" for k, v in some.items()), ""]
    out += ["## Arms", "", "| Arm | Version | Against | State | Fitted | Forecast | Seeds | Registered pairs and seeds | Matched seeds | Audits |", "|---|---|---|---|---:|---:|---|---:|---|---:|", *(f"| `{m['arm']}` {m['says']} | {m['version']} | {m['against'] or '-'} | {m['state']} | {m['fitted']} | {m['forecast']} | {m['seeds']} | {m['pairs']} | {m['matched']} | {m['audits']} |" for m in b["matrix"]), ""]
    c = b["cost"]
    out += ["## Cost and failures", "", "| Stage | Finished | Failed | Hours of all rows | Peak memory (MB) |", "|---|---:|---:|---:|---:|", *(f"| {k} | {v['succeeded']}/{v['rows']} | {v['failed']} | {number(v['hours'], 1)} | {number(v['peak_mb'], 0)} |" for k, v in c["stages"].items()), "",
            *([f"{len(c['failed'])} rows failed:", "", "| Row | Stage | Arm | Tool | Seed | Reason |", "|---|---|---|---|---:|---|", *(f"| {r['row']} | {r['stage']} | {r['arm']} | {r['tool']} | {r['seed']} | {str(r['reason'])[:160]} |" for r in c["failed"])] if c["failed"] else ["No row failed."])]
    return "\n".join(out) + "\n"


def sheet(rows):
    """CSV of flat rows; nested values are left out, they stand in the JSON file."""
    keys = list(dict.fromkeys(k for r in rows for k, v in r.items() if not isinstance(v, (dict, list, tuple))))
    f = io.StringIO()
    w = csv.DictWriter(f, keys, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def write(where, body, choices):
    from ..studies import decision_text
    ends = lambda c: dict(zip(("low", "high"), c["interval"] or (None, None)), undefined_for=" ".join(c["undefined"]), missing_on=" ".join(c.get("missing", ())), without_T10=c["without_T10"], **{f"worst_{k}": v for k, v in (c["worst_tool"] or {}).items()}, answered_only_improvement=(c["answered_only"] or {}).get("improvement"))
    flat = [dict(c, **ends(c), seeds=" ".join(map(str, c["seeds"])), family=f) for f, rows in (("main", body["main_family"]), ("matched", body["matched_family"]), ("laws", body["laws"]), ("complete", body["complete_cases"]), ("reweighted", body["reweighted"]), ("earlier", body["earlier"]),
                                                                                                                                 *body["one_change"].items()) for c in rows]
    tools = [dict(family=c["family"], control=c["control"], candidate=c["candidate"], circumstances=c["scenario"], protocol=c["protocol"], score=c["score"], tool=t, improvement=v) for c in flat for t, v in c["per_tool"].items()]
    manifests.write_atomic(where / "v4.json", json.dumps(plain(body), indent=1, default=float) + "\n")
    manifests.write_atomic(where / "v4.md", page(body))
    for name, rows in dict(arms=body["matrix"], scores=body["table"], comparisons=flat, per_tool=tools, overlap=body["overlap"]).items():
        manifests.write_atomic(where / "tables" / f"{name}.csv", sheet(rows))
    if choices:
        manifests.write_atomic(where / "v4-decisions.json", json.dumps(plain(choices), indent=1, default=float) + "\n")
        manifests.write_atomic(where / "v4-decisions.md", decision_text(dict(tables=choices, cohort=None)))

