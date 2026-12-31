"""The job list of V4 and what one row of it does (V4, I.1 point 5 and III.2).

    physics, reader                       rows of V3.1 that every arm stands on, for the split itself (the same rows as in the lists of V3.1) and for the
                                          split without the tools that choose the numbers of epochs
    synthetic, observation, proposal, joint   one stage of one arm, split and seed, in both rounds. Arms that agree up to a stage share the row
    copy, encoders                        the copies of the end-to-end arm, and the tuned reader made of them
    rival                                 the stages of a rival, on top of the main arm and of the arm that imputes its paths
    forecast                              sealed forecasts of one fitted arm under one set of circumstances
    audit                                 the gradient audit of one arm
    converge, refine, coarse              size of the filter, number of draws, length of the step and one long step, on the fitted primary arms
    recovery                              SYNTHETIC cohorts of known truth, with and without recordings that show the tool (studies.py)
    sudden                                SYNTHETIC cohorts with rare jumps, or with something that may be taken for one, for the arm with jumps and the one without

A row names the rows that it needs by the digest of everything that determines them. A row is never overwritten: other code, settings or data
give another row. The stage store underneath keeps every finished stage under its own digest, so that nothing is computed twice.

The list comes in five waves. Each needs nothing from a later one, takes over what the earlier ones finished, and can be scored alone. The first four are the
campaign: every comparison, circumstance and simulation that part II and III.2 of the plan name (tests/research/a/plan checks the list against the wording):

    wave 1   the main question once per tool: the main arm, A4.1, A4.2 and the control without rate evidence, one split per tool, first seed (V3.1 and V3.2
             on the same splits are the first wave of the V3.1 lists)
    wave 2   the same arms with the other seeds, and the forecasts of the main arm on the other registered pairs, on which the earlier models were scored
    wave 3   what II.7 and III.2 require besides: circumstances of the main arm and of its control, numerics of the laws, the law without jumps with
             all seeds, every other required arm, last the end-to-end route; one split per tool, first seed
    wave 4   what II.2 to II.6 compare besides: memory without noise, other guides, wide bounds, separate rate heads, coarse and fine meshes, tilted increments,
             the Student-t, the long-step term, other imputers, the support adapter, training without branches, pretexts or lasting errors, fewer reverse
             steps; last the simulations of known truth (II, II.4, II.7)
    wave 5   optional, started by a command of its own: first seeds 43 and 101 of the arms of waves 3 and 4 on one split per tool (III.2 names three seeds), then
             arms that the plan does not name, and all other pairs

Inside a wave the work is cut into blocks that are finished one after the other, so that what is done when the time ends are whole arms and not the
first stage of all of them. Waves and blocks are fixed here, before any score, and read no result; the report names the seeds behind every number.
"""

import dataclasses
import json
import time
import traceback

import numpy as np
import torch

from p14_common import api, manifests
from p14_common.contracts import ContractError, digest, plain
from p14_common.replay import queries, visible_prefix

from .. import claims, run, scenarios
from ..hardware import of_the_node
from . import circumstances
from .config import upstream
from .end_to_end import Copies
from .pipeline import inner_scope
from .studies import SUDDEN as JUMPS
from .studies import WORLDS, cohort_scope
from ..train import groups_of
from .training import STAGES, held_out, key_of

ORDER = STAGES[:4]
CLOCK = "wear against cutting time in ks; what may be known against the order of the releases"
MATCHED = "no_rate_evidence"  # the arm that lends the distribution of present wear in the matched regime
MATCHES = ("matched", "matched-fine", "matched-rate")
RECOVERY = dict(worlds=tuple(WORLDS), histories=("with", "without"), cohorts=5)
SUDDEN = dict(worlds=tuple(JUMPS), without="a43_continuous", cohorts=3)
MADE = ("recovery", "sudden")  # on cohorts of their own, with every fit of theirs
STUDIES = ("converge", "refine", "coarse")
EARLY = ("a41", "a42")  # with the main arm and MATCHED in the first two waves
PROPOSALS = ("particle_training", "baseline_posterior")  # two proposals for one target (H8)
REQUIRED = ("a43_continuous", "no_memory", "constant_diffusion", "one_regime", "no_individual", "no_graph", "shuffled_graph", "shuffled_rate", *PROPOSALS, "gaussian_observation", "flow_observation", "direct_survival",
            "flow_matching", "diffusion", "zero_calibration", "shared_calibration", "end_to_end")  # II.7 in its order, with the shuffled graph that H6 needs; last the joint path of II.6, which costs most
REMOVALS = ("no_branches", "no_ssl", "no_lasting_error")  # III.1: the parts whose removal no comparison above trains again
COMPARED = ("steady_memory", "cde_guide", "grud_guide", "wide_bounds", "rate_experts", "coarse_mesh", "fine_mesh", "tilted_increments", "student_observation", "long_step", "flow_matching_a41", "flow_matching_none",
            "support_adapter", *REMOVALS)  # comparisons that II.2 to II.6 name and II.7 does not repeat
ALIKE = "no_rate_evidence"  # III.2: identical masks between comparisons, so the control meets every circumstance of the main arm (those of V3.1 stand in its own lists)
REVERSE = ("diffusion", ("reverse-25",))  # II.7 compares 25 and 100 reverse steps
WAVES, PLANNED = run.WAVES, run.PLANNED


class List:
    """Collects rows; equal work becomes one row."""

    def __init__(self, config, store_digest, code):
        self.config, self.code, self.rows, self.order = config, code, {}, []
        self.v31, (self.names, _) = v31_of(config)
        self.before, self.known, self.wave = run.Upstream(self.v31, self.names, store_digest, code), {}, 1
        self.block = 0
        self.inputs = dict(features=store_digest, upstream=digest(run._identity(self.v31, self.names["full"])))

    # the settings are merged and checked every time they are asked for, thousands of times in one list

    def keep(self, key, make):
        if key not in self.known:
            self.known[key] = make()
        return self.known[key]

    def arm(self, name):
        return self.keep(("arm", name), lambda: self.config.arm(name))

    def identity(self, name):
        return self.keep(("identity", name), lambda: self.config.identity(name))

    def upstream(self, scope, seed, held=()):
        return self.keep(("upstream", scope.digest, seed, tuple(held)), lambda: self.before.of("full", inner_scope(scope, held) if held else scope, seed))

    def held(self, scope, seed):
        return held_out(len(scope.fit), self.config.folds["monitor"], seed) if scope.fit else []

    def add(self, key, stage, config_digest, scope, seed, scenario, arm, needs, **budget):
        if key not in self.rows:
            held = self.held(scope, seed)
            about = dict(budget, wave=self.wave, block=self.block, device=self.config.hardware["device"], units=dict(wear="um", exposure="ks", rate="um/ks"), clock=CLOCK, networks=self.config.hardware["networks"],
                         monitor=[scope.fit[i].name for i in held], calibration=dict(tools=[a.name for a in scope.fit], how="on readings that come from readers which did not see the tool; a fit without the monitor tools leaves them out here too"))
            r = manifests.RunRow("a", stage, config_digest, run.plain_scope(scope), seed, scenario, arm, about, self.inputs, tuple(needs), self.code)
            self.rows[key] = dataclasses.replace(r, output=f"runs/{r.run_id}")
            self.order.append(key)
        return self.rows[key].run_id

    def fitted(self, arm, scope, seed):
        """Run ID of the last row of a fitted arm; adds what is missing before it."""
        return self.keep(("fitted", arm, scope.digest, seed), lambda: self._fitted(arm, scope, seed))

    def _fitted(self, arm, scope, seed):
        s, last = self.arm(arm), self.upstream(scope, seed)
        if "rival" in s:
            by = s["rival"].get("imputer", self.config.main)
            needs = [self.fitted(self.config.main, scope, seed)] + ([self.fitted(by, scope, seed)] if by not in (None, self.config.main) and s["rival"]["kind"] != "direct_survival" else [])
            return self.add((scope.digest, seed, "rival", arm), "rival", self.identity(arm), scope, seed, "", arm, needs)
        chain = digest([self.inputs, s["emission"]["shuffled_rate"], s["cross"]])
        if s["route"] == "end_to_end":
            size, chain = s["losses"]["adapters"]["groups"], digest([chain, "encoders", self.identity(arm)])
            parts, (first, others) = groups_of(len(scope.fit), size), Copies.names(len(scope.fit), size)
            copy = lambda name, needs: self.add((scope.digest, seed, "copy", arm, name), "copy", self.identity(arm), scope, seed, name, arm, needs)
            held = lambda name: self.upstream(scope, seed, Copies.without(name, parts)[0]) if Copies.without(name, parts)[0] else ()
            first = {n: copy(n, (*last, *held(n))) for n in first}
            done = [copy(n, (*last, *held(n), *(first[k] for k in Copies.needs(n, len(parts))))) for n in others]
            last = [self.add((scope.digest, seed, "encoders", chain), "encoders", chain, scope, seed, "", arm, done)]
        elif self.held(scope, seed):
            last = (*last, *self.upstream(scope, seed, self.held(scope, seed)))
        return self._staged(arm, s, chain, last, scope, seed, ORDER)[1][0]

    def _staged(self, arm, s, chain, last, scope, seed, stages):
        for stage in stages:
            chain = digest([chain, stage, self.keep(("key", arm, stage), lambda: key_of(s, stage))])
            last = [self.add((scope.digest, seed, stage, chain), stage, chain, scope, seed, "", arm, last, epochs=s["losses"]["stages"][stage]["epochs"], updates=s["losses"]["updates"])]
        return chain, last

    def forecast(self, arm, scope, seed, names, needs=()):
        s = self.arm(arm)
        for n in names:
            circumstances.check(n)
        return self.add((scope.fold, scope.predict, scope.digest, seed, "forecast", arm, "+".join(names)), "forecast", self.identity(arm), scope, seed, "+".join(names), arm, (self.fitted(arm, scope, seed), *needs),
                        draws=self.config.full["draws"], particles=s["filter"]["particles"])


def v31_of(config):
    """(configuration of V3.1 behind the readers, (its candidates, its interventions))."""
    path = config.path.parent / config.full["upstream"]
    base = run.read_config(path)
    if base["splits"] != config.folds["splits"]:
        raise ContractError("the V3.1 and V4 fold protocols differ")
    return base, run.beside(path)


def matches(config, arm):
    """The kinds of matching for an arm. The finer strata and the matched rate are asked of the primary arms and of their control, which lends the wear."""
    return MATCHES if arm in (config.main, MATCHED) or config.arms["arms"][arm]["group"] == "primary" else MATCHES[:1]


def asked(config, arm):
    """Circumstances under which every split and seed of an arm is forecast; those of the interventions belong to the main arm alone."""
    return {*config.full["scenarios"], *matches(config, arm)}


def manifest(config, store_digest, code, scopes=None, only=None):
    """{wave: rows}, each row once and behind what it needs, physical processes (processors) and readers (GPUs) among them. V3.1 and V3.2 have lists of
    their own (full and memory_bridge in configs/research/a/candidates.yaml) with the same waves. only: these arms, without studies."""
    L, scopes = List(config, store_digest, code), scopes or run.splits(run.read_config(config.path.parent / config.full["upstream"]) | dict(dataset=config.full["dataset"]))
    arms, seeds, main = config.arms["arms"], config.full["seeds"], config.main
    first, natural = seeds[0], tuple(config.full["scenarios"])
    if only is not None:
        unknown = set(only) - {n for n, a in arms.items() if a["version"] == "4"}
        if unknown:
            raise ContractError(f"unknown V4 fixture arms: {sorted(unknown)}")
    mine = [n for n, a in arms.items() if a["version"] == "4" and (only is None or n in only)]
    primary = [n for n in mine if arms[n]["group"] == "primary" or n == main]
    early = [n for n in (main, MATCHED, *EARLY) if n in mine]
    late = sorted((n for n in mine if n not in early), key=lambda n: n not in primary)  # the other primary arm first, then as in arms.yaml
    ones = run.one_per_tool(scopes)
    rest = [s for s in scopes if s not in ones]

    def block(wave):
        L.wave, L.block = wave, L.block + 1

    def arm_rows(arm, seed, where):
        """Forecasts, matched regime and audit of one arm."""
        for s in where:
            done = L.fitted(arm, s, seed)
            L.forecast(arm, s, seed, natural)
            L.forecast(arm, s, seed, matches(config, arm), (L.fitted(MATCHED, s, seed),))
            L.add((s.fold, s.predict, s.digest, seed, "audit", arm), "audit", L.identity(arm), s, seed, "", arm, (done,))

    def studied(arm, where):
        """Size of the filter, step and long step of one fitted arm."""
        for what in STUDIES if only is None else ():
            if arm in primary or (what, arm) == ("coarse", "long_step") or what == "converge" and arm in PROPOSALS:
                if what != "refine" or L.arm(arm)["model"]["law"] != "flow":  # A4.2 has no finer solution; its meshes are arms of their own
                    for s in where:
                        L.add((s.fold, s.predict, s.digest, first, what, arm), what, L.identity(arm), s, first, "", arm, (L.fitted(arm, s, first),))

    def around(where):
        """The main arm and its control under every circumstance."""
        for arm in (main, ALIKE) if only is None else ():
            for n in (n for g in config.arms["interventions"].values() for n in g):
                for s in where:
                    L.forecast(arm, s, first, (n,))

    block(1)
    for arm in early:
        arm_rows(arm, first, ones)
    for seed in seeds[1:]:
        block(2)
        for arm in early:
            arm_rows(arm, seed, ones)
    block(2)
    for s in rest if main in mine else ():
        L.forecast(main, s, first, natural)
    block(3)
    around(ones)
    for arm in (main, *EARLY):
        studied(arm, ones)
    for arm in [n for n in REQUIRED if n in late]:
        block(3)
        arm_rows(arm, first, ones)
        studied(arm, ones)
        for seed in seeds[1:] if arm in primary else ():  # the laws are compared with every seed
            block(3)
            arm_rows(arm, seed, ones)
    for arm in [n for n in COMPARED if n in late]:
        block(4)
        arm_rows(arm, first, ones)
        studied(arm, ones)
    block(4)
    for s in ones if REVERSE[0] in mine and only is None else ():
        L.forecast(REVERSE[0], s, first, REVERSE[1])
    block(4)
    for world in RECOVERY["worlds"] if only is None else ():
        for history in RECOVERY["histories"]:
            for k in range(RECOVERY["cohorts"]):
                L.add(("recovery", world, history, k), "recovery", digest([L.identity(main), world, history, k]), cohort_scope(), first, f"{world}-{history}-{k}", main, (), synthetic=True)
    for world in SUDDEN["worlds"] if only is None else ():
        for arm in (main, SUDDEN["without"]):
            for k in range(SUDDEN["cohorts"]):
                L.add(("sudden", world, arm, k), "sudden", digest([L.identity(arm), "sudden", world, k]), cohort_scope(), first, f"{world}-{k}", arm, (), synthetic=True)
    for seed in seeds[1:]:
        for arm in [n for n in (*REQUIRED, *COMPARED) if n in late]:
            block(5)
            arm_rows(arm, seed, ones)
    for seed in seeds:  # what an earlier wave holds is not listed again
        for arm in (*early, *late):
            block(5)
            arm_rows(arm, seed, scopes)
            if seed == first:
                studied(arm, scopes)
                for s in scopes if arm == REVERSE[0] and only is None else ():
                    L.forecast(arm, s, first, REVERSE[1])
    around(scopes)
    return dict.fromkeys(WAVES, ()) | run.in_waves([L.rows[k] for k in L.order], L.before.rows.values())


def needs_gpu(row):
    return row.stage != "physics"


def check(row, config):
    """A row runs under the settings that it was made from, or not at all."""
    arm = row.candidate
    now, (*world, k) = config.identity(arm), row.scenario.rsplit("-", 2 if row.stage == "recovery" else 1) if row.stage in MADE else ("",)
    if row.stage in MADE:
        now = digest([now, *(["sudden"] if row.stage == "sudden" else []), *world, int(k)])
    if row.stage in ("forecast", "audit", "rival", "copy", *MADE, *STUDIES) and row.config_digest != now:
        raise ContractError(f"row {row.run_id} was made from other settings of {arm}; write a new list")


def dependencies(row):
    """[(run ID, status)] of the rows that this one waits for and that are not finished."""
    out = [(d, manifests.get_status(run.state() / "runs" / d)["status"]) for d in row.depends_on]
    return [(d, s) for d, s in out if s != "SUCCEEDED"]


class World:
    """Data and doors of one data set, opened once per process."""

    def __init__(self, config, name=None):
        self.config, self.w = config, run.world(name or config.full["dataset"])
        self.store, self.labels = self.w.store(), self.w.labels()
        self.v31, (self.names, _) = v31_of(config)
        self.settings, self.known = run.settings(self.v31, self.names["full"]), {}

    def input(self, row):
        if row.inputs.get("features") and row.inputs["features"] != self.store.digest and row.stage not in MADE:
            raise ContractError("the feature store differs from the one of the job list")
        if self.config.arm(row.candidate)["route"] == "end_to_end":
            from ..joint import TrunkStore
            return TrunkStore(self.store, self.w.name)
        return self.store

    def fit(self, row, arm, device, log, wait, until=None):
        from ..train import Stages
        from .pipeline import fit_arm
        cfg = run.settings(self.v31, self.names["full"], device)
        return fit_arm(self.config, arm, run.scope_of(row.scope), row.seed, Stages(run.state() / "checkpoints", row.code, False, wait), cfg, self.w.name, self.input(row), self.labels, self.w.records, self.w.links,
                       device, log, until=until, known=self.known)


def execute(row, world, device, log=print, wait=True, strict=True):
    """One row from start to seal. A finished row is left alone. strict: the rows before it have to be finished; otherwise what is missing is
    computed here. Returns the status."""
    config = world.config
    if row.stage in run.BEFORE:
        return run.execute(row, world.v31, world.names, device if row.stage == "reader" else "cpu", "resume", log, wait)
    check(row, config)
    if strict and dependencies(row):
        raise ContractError(f"row {row.run_id} waits for {dependencies(row)}")
    where = run.folder(row)
    where.mkdir(parents=True, exist_ok=True)
    if manifests.get_status(where)["status"] == "SUCCEEDED":
        return "finished before"
    lock, t0 = claims.Claim(where / "lock").take(), time.perf_counter()
    about = dict(arm=row.candidate, stage=row.stage, asset=row.scope["predict"][0][1], seed=row.seed)
    try:
        manifests.write_atomic(where / "row.json", json.dumps(row.record(), indent=1) + "\n")
        manifests.set_status(where, "RUNNING", **about, by=claims.myself())
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        report = WORK.get(row.stage, fit_stage)(row, world, device, log, wait, where)
        report = dict(report, hardware=run.hardware(device), seconds=round(time.perf_counter() - t0, 1))
        manifests.write_atomic(where / "fit.json", json.dumps(plain(report), indent=1, default=float) + "\n")
        if row.stage == "audit" and not report["audit"]["passed"]:
            raise ContractError("neural activity audit failed: " + "; ".join(report["audit"]["problems"]))
        manifests.set_status(where, "SUCCEEDED", **about, seconds=report["seconds"], peak_mb=report["hardware"].get("peak_mb"))
        return "SUCCEEDED"
    except (claims.Busy, claims.Later) as e:
        manifests.set_status(where, "PLANNED", **about, note=str(e))
        raise
    except Exception as e:
        if of_the_node(e):
            manifests.set_status(where, "PLANNED", **about, note=f"the machine, not the row: {type(e).__name__}: {str(e)[:200]}")
            raise
        manifests.set_status(where, "FAILED", **about, reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
        raise
    finally:
        lock.release()


def fit_stage(row, world, device, log, wait, where):
    return dict(report=world.fit(row, row.candidate, device, log, wait, until=f"copy:{row.scenario}" if row.stage == "copy" else row.stage))


def forecast(row, world, device, log, wait, where):
    """Seals of every circumstance of the row. Nothing in here can open an outcome: labels of the forecast tool enter only as measured wear."""
    fitted, w = world.fit(row, row.candidate, device, log, wait), world.w
    scope, store = run.scope_of(row.scope), world.input(row)
    asset = scope.predict[0]
    mine = [r for r in w.records if r.acquisition.asset == asset]
    own = {r.event_id for r in mine}
    link, asked, memo, report = [k for k in w.links if k.child in own], queries(mine, asset), {}, dict(fitted.report, draws=row.budget["draws"], scenarios={})
    names = row.scenario.split("+")
    control = world.fit(row, MATCHED, device, log, wait) if any(n.startswith("matched") for n in names) else None
    for name in names:
        goal = where / "sealed" / name
        if (goal / "SEAL.json").exists():
            report["scenarios"][name] = dict(sealed_before=True)
            continue
        t, c = time.perf_counter(), circumstances.circumstance(name, mine, asset)
        features = circumstances.store_of(c, store, w.name)
        change = (lambda prefix, e, p, c=c: circumstances.altered(c, prefix, e, p)) if c.clocks or c.jitter else None
        told = scenarios.measured(scope, world.labels, asked) if c.anchored else None
        plain_ = not (c.store or change)
        f = fitted.forecaster(features, draws=row.budget["draws"], quality=getattr(features, "quality", None), anchors=told, adjust=change, steps=c.steps, memo=memo if plain_ else None,
                              chunk=world.config.hardware["paths_per_chunk"], damage=control.forecaster(store, draws=row.budget["draws"], quality=getattr(store, "quality", None), anchors=told) if c.matched else None, match=c.matched)
        P = [api.predict(visible_prefix(mine, link, q, c.intervention, w.registry), f, name, None) for q in asked]
        goal.parent.mkdir(exist_ok=True)
        api.seal(P, dataclasses.replace(row, scenario=name), goal)
        report["scenarios"][name] = dict(seconds=round(time.perf_counter() - t, 1), queries=len(P), failed=sum(bool(p.failed) for p in P), without_evidence=sum(not next((s.supported for s in p.support if s.task == "evidence"), True) for p in P if not p.failed))
        log(f"{name}: {len(P)} forecasts in {time.perf_counter() - t:.0f} s, {report['scenarios'][name]['failed']} failed")
        if claims.deadline() and time.time() > claims.deadline() and name != names[-1]:
            raise claims.Later("the time of this job is up; the next one makes the forecasts that are left")
    return report


def audited(row, world, device, log, wait, where):
    from .audit import audit_arm
    return audit_arm(row, world, device, log, wait, where)


def study(row, world, device, log, wait, where):
    from . import studies
    return getattr(studies, row.stage)(row, world, device, log, wait, where)


WORK = dict(forecast=forecast, audit=audited, **dict.fromkeys(MADE, study), **dict.fromkeys(STUDIES, study))


# order and cost

def chain(rows, row):
    """All rows that `row` stands on, in an order that works, and the row itself."""
    by, out, seen = {r.run_id: r for r in rows}, [], set()

    def visit(k):
        if k in seen:
            return
        seen.add(k)
        if k not in by:
            raise ContractError(f"row {k} is in none of the lists; name the list with the rows before it too")
        for d in by[k].depends_on:
            visit(d)
        out.append(by[k])
    visit(row.run_id)
    return out



def heights(rows):
    """{run ID: number of rows on the longest way from it to the end}. The row with the longest way goes first, which keeps every card busy to the end."""
    after, out = {}, {}
    for r in rows:
        for d in r.depends_on:
            after.setdefault(d, []).append(r.run_id)

    def height(k):
        if k not in out:
            out[k] = 1 + max((height(n) for n in after.get(k, ())), default=0)
        return out[k]
    for r in rows:
        height(r.run_id)
    return out


def ranks(rows):
    """{run ID: (wave, block, -height)}: what a pool takes first is the smallest. A row is as urgent as the most urgent one that waits for it; among the rows of
    a block the one with the longest way behind it goes first. Rows without a wave that nothing waits for come with the first."""
    of = lambda r: ((r.budget or {}).get("wave", 1), (r.budget or {}).get("block", 0))
    by, h, out = {r.run_id: r for r in rows}, heights(rows), {}
    for k in sorted(by, key=h.get):  # what waits for a row has a smaller height
        r, urgent = by[k], out.get(k)
        if urgent is None or "wave" in (r.budget or {}):
            urgent = min(of(r), urgent or of(r))
        out[k] = urgent
        for d in r.depends_on:
            out[d] = min(urgent, out.get(d, urgent))
    return {k: (*out[k], -h[k]) for k in by}


def plan(rows, seconds, cards, per_card):
    """Simulated end of the list in hours, on `cards` GPUs with `per_card` rows each, in the order of the pools. seconds: {stage: s of one row at that
    packing}; the pilot measures a forecast under two circumstances."""
    import heapq
    h, known, after = ranks(rows), {r.run_id: r for r in rows}, {}
    left = {k: 0 for k in known}
    for k, r in known.items():
        for d in r.depends_on:
            if d in known:
                left[k] += 1
                after.setdefault(d, []).append(k)
    ready, running, free, t, busy, done = [(h[k], i, k) for i, k in enumerate(known) if not left[k]], [], cards * per_card, 0.0, 0.0, 0
    place = {k: i for i, k in enumerate(known)}
    heapq.heapify(ready)
    while ready or running:
        while free and ready:
            k = heapq.heappop(ready)[2]
            r = known[k]
            s = seconds.get(r.stage, seconds.get("other", 600.0)) * (len(r.scenario.split("+")) / 2 if r.stage == "forecast" else 1)
            heapq.heappush(running, (t + s, k))
            free, busy = free - 1, busy + s
        t, k = heapq.heappop(running)
        free, done = free + 1, done + 1
        for n in after.get(k, ()):
            left[n] -= 1
            if not left[n]:
                heapq.heappush(ready, (h[n], place[n], n))
    if done != len(known):
        raise ContractError("the rows wait for each other")
    return dict(hours=t / 3600, card_hours=cards * t / 3600, row_hours=busy / 3600, filled=busy / max(t * cards * per_card, 1e-9))
