"""Command line of track A.

    python -m wp12_research.run --config configs/research/a/full.yaml --stage <stage> [--manifest jobs.jsonl --row N] [--device cuda --require-cuda]

    preflight  assets, encoders, stores, devices and configuration, without computing anything
    prepare    split manifest and the immutable job lists
    cache      frozen encoder outputs of every recording
    simulate   the whole pipeline on synthetic tools with a known effect and with none
    pretrain   up to the reader          train      all fitted stages
    calibrate  the bridge to the registered endpoint (last fitted stage)
    predict    forecasts from existing checkpoints, sealed; `seal` checks the seals
    score      joins sealed forecasts with the outcomes, in a process that loads no model
    ablate     rows of the secondary and intervention lists, start to seal
    resume     every row of a list that has not finished
    transfer, explain, conditioning, report, filter, rollout   see the runbook

With configs/research/a/v4/full.yaml the command is that of V4: wp12_research/v4/cli.py.

A row is one candidate, split, seed and set of circumstances. Its folder has the row, a status, the fit report and one seal per scenario.
"""

import argparse
import dataclasses
import json
import os
import signal
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml

from p14_common import adapters, artifacts, manifests
from p14_common.contracts import Asset, ContractError, digest, plain
from p14_common.splits import FitScope, split_manifest

from . import claims
from .hardware import cuda_ready, of_the_node

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "p14-a/1"
FIELDS = {"schema", "name", "dataset", "splits", "seeds", "scenarios", "control", "draws", "settings"}
STAGES = ("preflight", "prepare", "cache", "simulate", "pretrain", "train", "calibrate", "predict", "seal", "score", "ablate", "resume", "transfer", "explain", "conditioning", "resolution", "uncertainty", "probes", "report", "filter", "rollout")


def state():
    if not os.environ.get("P14_STATE"):
        raise ContractError("set P14_STATE; results never go into the repository")
    return Path(os.environ["P14_STATE"])


# configuration

def read_config(path):
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if set(c) != FIELDS:
        raise ContractError(f"{path}: missing {sorted(FIELDS - set(c))}, unknown {sorted(set(c) - FIELDS)}")
    if c["schema"] != SCHEMA:
        raise ContractError(f"{path} is written for {c['schema']}, this is {SCHEMA}")
    settings(c)
    return c


GROUPS = ("primary", "extension", "secondary", "tuning")  # the first two run with all seeds
EARLY = ("full", "level_only", "memory_bridge")  # V3.1, its control without rate evidence, and V3.2: what V4 is compared with, and the primary test of V3.1
LATE = ("damage_only", "no_proposal", "clock_only", "numbers_only", "from_scratch")  # one seed in wave 4: a reader of the same size that learned present wear alone, its proposal, exposure alone, no language model, no pretrained encoders
ASKED = ("E7", "outages", "delay", "clocks", "exchange")  # circumstances of V3.1 in wave 3: masks, outages, delays and clocks as for V4, and the exchange of the rate evidence that may refute A-H1
WAVES = ("wave1", "wave2", "wave3", "wave4", "wave5")  # of the campaign of V4 (v4/jobs.py)
PLANNED = WAVES[:4]  # what the plan asks for; the last wave is optional


def read_candidates(path):
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if c.get("schema") != SCHEMA or set(c) - {"schema", *GROUPS, "interventions"}:
        raise ContractError(f"{path} is not a list of candidates")
    return {n: dict(v or {}, group=g) for g in GROUPS for n, v in c.get(g, {}).items()}, c["interventions"]


def settings(config, candidate=None, device=None):
    """Full settings of a candidate. device overrides where the networks run; it is no part of the identity of a result."""
    from .train import configure
    over = [] if device is None else [dict(reader=dict(device=device), law=dict(device=device), joint=dict(device=device))]
    return configure(config["settings"], (candidate or {}).get("settings"), *over)


def beside(path):
    """The candidates that belong to a configuration: its own file if there is one, the common list otherwise."""
    own = Path(path).with_name(Path(path).stem + "-candidates.yaml")
    return read_candidates(own if own.exists() else Path(path).with_name("candidates.yaml"))


# data

@lru_cache(maxsize=None)
def world(dataset):
    """Records, features and the two doors to the labels of one dataset. `synthetic-null` and `synthetic-positive` are made on the spot."""
    if dataset.startswith("synthetic-"):
        from p14_common.labels import LabelRegistry, OutcomeStore
        from p14_common.synthetic import REGISTRY, cohort

        from .fixture import FixtureStore
        c = cohort(dataset.split("-")[1])
        return SimpleNamespace(name="synthetic", records=c.records, links=c.links, registry=REGISTRY, store=lambda: FixtureStore(c), labels=lambda: LabelRegistry(c.load),
                               outcomes=lambda allowed: OutcomeStore(c.load, allowed), assets=c.assets)
    if dataset != "nonastreda":
        raise ContractError(f"{dataset} has no row runner; see the transfer stage")
    from .prepare import Store
    records, links = adapters.nonastreda()
    return SimpleNamespace(name=dataset, records=records, links=links, registry=adapters.NONASTREDA, store=lambda: Store(dataset), labels=adapters.nonastreda_labels,
                           outcomes=adapters.nonastreda_outcomes, assets=None)


# splits and jobs

def development_splits():
    """One inner split per tool: fold f forecasts the test tool of fold f + 1; its own test tool stays sealed. Uses no outcome."""
    outer = {s.fold: s.predict[0] for s in adapters.scopes("outer")}
    inner = {(s.fold, s.predict[0]): s for s in adapters.scopes("inner")}
    return [inner[f, outer[(f + 1) % len(outer)]] for f in sorted(outer)]


def splits(config):
    name = config["splits"]
    if name in ("registered_inner", "inner") and config["dataset"] == "nonastreda":
        return adapters.scopes(name)
    if name == "development" and config["dataset"] == "nonastreda":
        return development_splits()
    if name == "fixture":
        a = world(config["dataset"]).assets
        return [FitScope("development", a[1:], a[:1])]
    raise ContractError(f"unknown set of splits {name!r}")


def one_per_tool(scopes):
    """One split per forecast tool, for the first wave of a campaign. The rule reads no outcome: fold f forecasts the outer tool of the next fold, as in
    `development_splits`. Where the folds do not close such a ring, the first split of every tool."""
    outer = {s.fold: s.sealed[0] for s in scopes if s.sealed}
    folds, tools = sorted(outer), list(dict.fromkeys(s.predict for s in scopes))
    after = {f: outer[folds[(i + 1) % len(folds)]] for i, f in enumerate(folds)}
    ring = [s for s in scopes if s.predict[0] == after.get(s.fold)]
    return ring if len(ring) == len(tools) == len({s.predict for s in ring}) else [next(s for s in scopes if s.predict == t) for t in tools]


def in_waves(rows, before):
    """{wave1, wave2, ...: rows}, by `wave` in the budget of a row. Every row stands once, in the first wave that needs it, behind what it needs. before: the
    rows of physical processes and readers, which carry no wave of their own."""
    before, out, seen = {r.run_id: r for r in before}, {}, set()

    def put(r, to):
        if r.run_id not in seen:
            seen.add(r.run_id)
            for d in r.depends_on:
                if d in before:
                    put(before[d], to)
            to.append(r)
    for n in sorted({r.budget["wave"] for r in rows}):
        for r in rows:
            if r.budget["wave"] == n:
                put(r, out.setdefault(f"wave{n}", []))
    return out


def long_lived_splits(config, many=3):
    """{arm: splits} of the challenge of E3: the `many` tools with the longest recorded cutting time, each forecast by a model that never saw
    another of them; and, as a control, by one that lacks as many of the other tools. The clock alone decides, no outcome is read."""
    from p14_common.replay import queries
    w, base = world(config["dataset"]), splits(config)
    tools = sorted({a for s in base for a in (*s.fit, *s.predict)}, key=lambda a: a.key)
    longest = sorted(tools, key=lambda a: -queries([r for r in w.records if r.acquisition.asset == a], a)[-1].exposure)[:many]
    out = {"long-lived held": [], "others held": []}
    for s in (s for s in base if s.predict[0] in longest):
        gone = [a for a in s.fit if a in longest]
        rest = [a for a in s.fit if a not in longest]
        rng = manifests.stream(17, purpose="long-lived control", asset=s.predict[0].key)
        other = [rest[i] for i in sorted(rng.choice(len(rest), len(gone), replace=False))]
        for arm, lost in (("long-lived held", gone), ("others held", other)):
            out[arm].append(dataclasses.replace(s, fit=tuple(a for a in s.fit if a not in lost), sealed=(*s.sealed, *lost)))
    return out


def plain_scope(s):
    return plain(dict(role=s.role, fit=[[a.dataset, a.name] for a in s.fit], predict=[[a.dataset, a.name] for a in s.predict], sealed=[[a.dataset, a.name] for a in s.sealed], fold=s.fold))


def scope_of(d):
    of = lambda v: tuple(Asset(*a) for a in v)
    return FitScope(d["role"], of(d["fit"]), of(d["predict"]), of(d["sealed"]), d["fold"])


BEFORE = ("physics", "reader")  # rows of these stages end with a checkpoint; the forecasts of others wait for them


class Upstream:
    """The rows that forecasts wait for, each once: the physical process of the raw readings (processor) and the neural reader (GPU)."""

    def __init__(self, config, candidates, store_digest, code):
        self.config, self.candidates, self.store, self.code, self.rows = config, candidates, store_digest, code, {}

    def _row(self, stage, name, full, sections, scope, seed, needs):
        key = digest([stage, {k: full.get(k) for k in sections}, scope.digest, seed])
        return self.rows.setdefault(key, manifests.RunRow("a", stage, digest(full), plain_scope(scope), seed, "", name, {}, dict(features=self.store), needs, self.code))

    def of(self, name, scope, seed):
        """Run IDs that the forecasts of a candidate depend on."""
        full, first = _identity(self.config, self.candidates[name]), self.config["seeds"][0]
        sections = ("data", "process")
        a = self._row("physics", name, full, sections, scope, first, ())  # what all seeds share is computed with the first one
        if seed != first:
            a = self._row("physics", name, full, sections, scope, seed, (a.run_id,))
        if full["reader"]["kind"] != "neural" or full["mechanism"]["kind"] == "clock_only":
            return (a.run_id,)
        return (self._row("reader", name, full, (*sections, "reader"), scope, seed, (a.run_id,)).run_id,)

    def lists(self):
        return dict(physics=[r for r in self.rows.values() if r.stage == "physics"], readers=[r for r in self.rows.values() if r.stage == "reader"])


def needs_gpu(row, config, candidates):
    """Readers are neural networks on the GPU; the filters of V3.1 are fitted and run in double precision on the processor. A candidate that
    tunes the encoders needs the GPU for all of it."""
    return row.stage == "reader" or row.stage != "physics" and settings(config, candidates[row.candidate])["joint"]["mode"] != "off"


def job_lists(config, candidates, extra, store_digest, code):
    """{list name: rows}. The primary list and the extension have all seeds, the others the first one. `physics` and `readers` come first.

    `wave` in the budget is the place in the campaign of V4: V3.1 with its own control and V3.2, on one split per tool with the first seed, are controls of its
    main question (1), with the other seeds they belong to wave 2. Its circumstances (ASKED) are wave 3, four of its single changes wave 4, both
    with the first seed. Everything else is optional (5), one candidate after the other."""
    from .train import identity
    out, scopes, before = {g: [] for g in (*GROUPS, "interventions")}, splits(config), Upstream(config, candidates, store_digest, code)
    early, blocks = {s.digest for s in one_per_tool(scopes)}, {}

    def row(name, scope, seed, scenarios, group, stage="forecast"):
        c = candidates[name]
        one, first = scope.digest in early, seed == config["seeds"][0]
        wave = (1 if first else 2) if one and name in EARLY and group in GROUPS else 3 if one and group in ASKED else 4 if one and name in LATE else 5
        block = blocks.setdefault((group, name, tuple(scenarios)), len(blocks)) if wave > 2 else config["seeds"].index(seed)
        needs = before.of(name, scope, seed)
        if "matched" in scenarios:
            needs = tuple(dict.fromkeys((*needs, *before.of(config["control"], scope, seed))))
        return manifests.RunRow("a", stage, digest(identity(settings(config, c))), plain_scope(scope), seed, "+".join(scenarios), name, dict(draws=config["draws"], wave=wave, block=block),
                                dict(features=store_digest), needs, code)
    for seed in config["seeds"]:
        for name, group in [(n, c["group"]) for n, c in candidates.items() if c["group"] in GROUPS[:2]]:
            for s in scopes:
                out[group].append(row(name, s, seed, candidates[name].get("scenarios", config["scenarios"]), group))
    first = config["seeds"][0]
    for name, group in [(n, c["group"]) for n, c in candidates.items() if c["group"] not in GROUPS[:2]]:
        for s in scopes:
            out[group].append(row(name, s, first, candidates[name].get("scenarios", ["natural", "anchored"]), group))
    for group, names in extra.items():
        for s in scopes:
            out["interventions"].append(row("full", s, first, names, group))
    if config["dataset"] == "nonastreda":
        out["challenge"] = [row("full", s, first, ["natural", "anchored"], "challenge", arm) for arm, v in long_lived_splits(config).items() for s in v]
    return before.lists() | out


# execution

def folder(row):
    return state() / "runs" / row.run_id


def hardware(device):
    import torch
    out = dict(manifests.versions(), device=device, threads=torch.get_num_threads(), cuda=torch.version.cuda)
    if device.startswith("cuda"):
        out |= dict(gpu=torch.cuda.get_device_name(0), peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
    return out | {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID") if k in os.environ}


def device_of(args, config):
    """The requested device, or the one of the configuration. A missing GPU is an error; the CPU has to be asked for."""
    import torch
    device = args.device or config["settings"].get("reader", {}).get("device", "cpu")
    if (device.startswith("cuda") or args.require_cuda) and not (device.startswith("cuda") and cuda_ready()):
        raise ContractError("CUDA is not available; use --device cpu to run on the processor on purpose")
    return device


def fitted(row, config, candidates, device, strict=False, until=None, log=print, wait=True):
    from . import train
    w = world(config["dataset"])
    cfg = settings(config, candidates[row.candidate], device)
    if digest(train.identity(cfg)) != row.config_digest:
        raise ContractError(f"row {row.run_id} was made from another configuration of {row.candidate}")
    store = w.store()
    if row.inputs.get("features") and row.inputs["features"] != store.digest:
        raise ContractError("the feature store differs from the one of the job list")
    if cfg["joint"]["mode"] != "off":
        from .joint import TrunkStore
        store = TrunkStore(store, w.name)
    if (cfg["reader"]["encoder"], cfg["reader"]["features"]) != ("frozen", "tokens") and w.name == "nonastreda":
        from .prepare import Extras
        store = Extras(store, w.name)
    stages = train.Stages(state() / "checkpoints", row.code, strict, wait)
    labels = w.labels()
    return train.fit(scope_of(row.scope), cfg, row.seed, stages, w.name, store, labels, w.records, w.links, log=log, until=until), store, labels


def execute(row, config, candidates, device, stage="ablate", log=print, wait=True):
    """One row: fit what is missing, forecast every scenario, seal. A finished row is left alone. wait: see train.Stages."""
    import torch

    from p14_common import api
    from p14_common.replay import queries, visible_prefix

    from . import scenarios
    where = folder(row)
    where.mkdir(parents=True, exist_ok=True)
    if manifests.get_status(where)["status"] == "SUCCEEDED" and stage != "train":
        return "finished before"
    lock = claims.Claim(where / "lock").take()
    t0 = time.perf_counter()
    try:
        manifests.write_atomic(where / "row.json", json.dumps(row.record(), indent=1) + "\n")
        manifests.set_status(where, "RUNNING", candidate=row.candidate, asset=row.scope["predict"][0][1], seed=row.seed)
        until = dict(physics="dynamics", reader="reader").get(row.stage, "reader" if stage == "pretrain" else None)
        model, store, labels = fitted(row, config, candidates, device, strict=stage == "predict", until=until, log=log, wait=wait)
        report = dict(model.report, hardware=hardware(device), fit_seconds=round(time.perf_counter() - t0, 1))
        manifests.write_atomic(where / "fit.json", json.dumps(plain(report), indent=1, default=float) + "\n")
        if row.stage in BEFORE:
            manifests.set_status(where, "SUCCEEDED", candidate=row.candidate, asset=row.scope["predict"][0][1], seed=row.seed, seconds=report["fit_seconds"])
            return "SUCCEEDED"
        if stage in ("pretrain", "train", "calibrate"):
            manifests.set_status(where, "PLANNED", candidate=row.candidate, note=f"fitted up to {stage}; not forecast")
            return stage
        control = None
        if "matched" in row.scenario.split("+"):
            other = dataclasses.replace(row, candidate=config["control"], config_digest=digest(_identity(config, candidates[config["control"]])))
            control = fitted(other, config, candidates, device, log=log, wait=wait)[0].parts
        w = world(config["dataset"])
        asset = scope_of(row.scope).predict[0]
        mine = [r for r in w.records if r.acquisition.asset == asset]
        own = {r.event_id for r in mine}
        link, asked = [k for k in w.links if k.child in own], queries(mine, asset)
        memo = {}
        for name in row.scenario.split("+"):
            goal = where / "sealed" / name
            if (goal / "SEAL.json").exists():
                continue
            t = time.perf_counter()
            f = scenarios.forecaster(model.parts, store, name, labels, asked, control, make=lambda p, s, **k: model.forecaster(s, **k), donors=model.data, seed=row.seed, draws=row.budget["draws"], quality=store.quality, memo=memo)
            change = scenarios.intervention(name, mine)
            with torch.no_grad():
                P = [api.predict(visible_prefix(mine, link, q, change, w.registry), f, name, None) for q in asked]
            goal.parent.mkdir(exist_ok=True)
            api.seal(P, dataclasses.replace(row, scenario=name), goal)
            report.setdefault("scenarios", {})[name] = dict(seconds=round(time.perf_counter() - t, 1), queries=len(P), failed=sum(bool(p.failed) for p in P), **(dict(without_a_donor=f.lost) if hasattr(f, "lost") else {}))  # readings of the last forecast that lost their rate evidence in an exchange
            log(f"{name}: {len(P)} forecasts in {time.perf_counter() - t:.0f} s")
            if claims.deadline() and time.time() > claims.deadline() and len(sorted((where / "sealed").glob("*/SEAL.json"))) < len(row.scenario.split("+")):
                raise claims.Later("the time of this job is up; the next one makes the forecasts that are left")
        report["seconds"] = round(time.perf_counter() - t0, 1)
        manifests.write_atomic(where / "fit.json", json.dumps(plain(report), indent=1, default=float) + "\n")
        manifests.set_status(where, "SUCCEEDED", candidate=row.candidate, asset=asset.name, seed=row.seed, seconds=report["seconds"])
        return "SUCCEEDED"
    except (claims.Busy, claims.Later) as e:  # nothing is wrong; the row goes on later
        manifests.set_status(where, "PLANNED", candidate=row.candidate, note=str(e))
        raise
    except Exception as e:
        if of_the_node(e):
            manifests.set_status(where, "PLANNED", candidate=row.candidate, note=f"the machine, not the row: {type(e).__name__}: {str(e)[:200]}")
            raise
        manifests.set_status(where, "FAILED", candidate=row.candidate, reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
        raise
    finally:
        lock.release()


def _identity(config, candidate):
    from .train import identity
    return identity(settings(config, candidate))


# scoring, in its own process

def protocols(fit, blocks=False):
    from . import decisions
    from . import progression_targets as pt
    from .evaluate import bridged_protocol, event_protocol, path_protocol
    out = dict(path=path_protocol(fit["path_scale"]), event=event_protocol(), registered=bridged_protocol(), decisions=decisions.protocol())
    if blocks:  # diagnostics of tools whose passes come in blocks
        out |= dict(ahead=dataclasses.replace(path_protocol((1.0, 1.0)), name="wear 8 and 16 passes later", definitions=pt.AHEAD),
                    same=dataclasses.replace(path_protocol(fit["path_scale"][1:]), name="wear 400 and 800 s later at the same block", definitions=pt.SAME))
    return out


def blocks_of(records, asset):
    """{query: block} of one tool, or {} where the passes have none."""
    from p14_common.replay import queries
    mine = [r for r in records if r.acquisition.asset == asset]
    block = [r.acquisition.block for r in sorted((r for r in mine if r.acquisition.modality == "clock"), key=lambda r: r.order_key)]
    return {} if any(b is None for b in block) else {q.query_id: str(b) for q, b in zip(queries(mine, asset), block, strict=True)}


def score_row(row, dataset):
    """Scores of every seal of a finished row. Reads forecasts and outcomes, never a model."""
    from . import predictive
    from . import progression_targets as pt
    where, scope = folder(row), scope_of(row.scope)
    if scope.role == "outer":
        raise ContractError("outer splits are not scored by the research extension")
    w = world(dataset)
    store, blocks = w.outcomes(scope.predict), blocks_of(w.records, scope.predict[0])
    store._load = pt.loader(store._load, blocks)
    fit, out = json.loads((where / "fit.json").read_text(encoding="utf-8")), {}
    for seal in sorted((where / "sealed").iterdir()):
        for name, p in (protocols(fit, bool(blocks)) | dict(progress=None)).items():
            goal = where / "scores" / f"{seal.name}-{name}.json"
            if name == "registered" and "bridge" not in fit:
                continue
            if not goal.exists():
                p = p or predictive.protocol(seal, store)
                manifests.write_atomic(goal, json.dumps(plain(artifacts.score(seal, store, p)), default=float) + "\n")
            out[seal.name, name] = goal
    return out


# stages

def preflight(args, config):
    import torch

    from .encoders import EncoderUnavailable, registry
    from .prepare import ROUTES, Store
    from .train import identity
    problems, about = [], dict(code=manifests.code_state(ROOT), versions=manifests.versions(), cuda=cuda_ready(), dataset=config["dataset"])
    try:
        store = Store(config["dataset"], verify=args.verify)
        about["stores"] = store.keys
    except FileNotFoundError as e:
        problems.append(str(e))
    try:
        from . import encoders
        about["encoders"] = {n: str(encoders.files(n)) for n in registry()}
    except EncoderUnavailable as e:
        problems.append(str(e))
    records, _ = adapters.records_of(config["dataset"])
    about["recordings"] = {m: sum(r.acquisition.modality == m for r in records) for m in sorted({r.acquisition.modality for r in records} & set(ROUTES))}
    about["splits"] = [f"fold {s.fold} -> {s.predict[0].name}" for s in splits(config)]
    try:
        about["device"] = device_of(args, config)
    except ContractError as e:
        problems.append(str(e))
    names, _ = beside(args.config)
    about["candidates"] = {n: digest(identity(settings(config, c)))[:12] for n, c in names.items()}
    about["problems"] = problems
    manifests.write_atomic(state() / "manifests" / "preflight-a.json", json.dumps(plain(about), indent=1, default=str) + "\n")
    print(json.dumps(plain(about), indent=1, default=str))
    return 1 if problems else 0


def prepare_lists(args, config):
    code, w = manifests.code_state(ROOT), world(config["dataset"])
    if not code["clean"] and not args.dirty:
        raise ContractError("commit first: a job list names the code that will run")
    names, extra = beside(args.config)
    where = Path(args.out) if args.out else state() / "jobs" / code["commit"][:8]
    manifests.write_atomic(where / "splits.json", json.dumps(split_manifest(splits(config), w.records, config["splits"]), indent=1) + "\n")
    lists = job_lists(config, names, extra, w.store().digest, code["commit"])
    for name, rows in (lists | dict.fromkeys(WAVES, []) | in_waves([r for g, v in lists.items() if g not in ("physics", "readers") for r in v], lists["physics"] + lists["readers"])).items():
        manifests.write_rows(where / f"{name}.jsonl", rows)
        print(name, len(rows), where / f"{name}.jsonl")
    return 0


def rows_of(args):
    if not args.manifest:
        raise ContractError("--manifest is needed: a job list written by the prepare stage")
    rows = manifests.read_rows(args.manifest)
    if args.row is not None:
        if not 0 <= args.row < len(rows):
            raise ContractError(f"--row {args.row}: the list has {len(rows)} rows")
        rows = [rows[args.row]]
    if args.candidate:
        rows = [r for r in rows if r.candidate in args.candidate.split(",")]
    return rows


def _stop(*_):
    raise SystemExit(143)  # passes through `finally`, so the row is unlocked; the stages that were finished stay


def run_rows(args, config, stage):
    signal.signal(signal.SIGTERM, _stop)  # how a scheduler announces the end of the time
    names, _ = beside(args.config)
    device, start, bad = device_of(args, config), time.perf_counter(), 0
    rows = rows_of(args)
    for n, r in enumerate(rows):
        if args.minutes and time.perf_counter() - start > 60 * args.minutes:
            print(f"stopped after {args.minutes} min; {len(rows) - n} rows not looked at", flush=True)
            break
        if stage in ("ablate", "resume", "predict") and manifests.get_status(folder(r))["status"] == "SUCCEEDED":
            continue
        print(f"[{n + 1}/{len(rows)}] {r.run_id} {r.candidate} {r.scope['predict'][0][1]} seed {r.seed}", flush=True)
        try:
            execute(r, config, names, device, stage, log=lambda m: print("   ", m, flush=True))
        except Exception as e:
            bad += 1
            print(f"    FAILED {type(e).__name__}: {e}", flush=True)
            if len(rows) == 1:
                raise
    return 1 if bad else 0


def versioned(argv):
    """The path of the configuration if it is one of V4. Its command line is its own (v4/cli.py); nothing of V3.1 changes for it."""
    for a, b in zip(argv, [*argv[1:], ""]):
        path = b if a == "--config" else a.partition("=")[2] if a.startswith("--config=") else None
        if path and Path(path).is_file():
            return str(yaml.safe_load(Path(path).read_text(encoding="utf-8")).get("schema", "")).startswith("p14-a/4")
    return False


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if versioned(argv):
        from .v4 import cli
        return cli.main(argv)
    p = argparse.ArgumentParser(prog="wp12_research.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--manifest", help="job list")
    p.add_argument("--row", type=int, help="one row of the list; all of them otherwise")
    p.add_argument("--shard", type=int, dest="row", help="the same as --row")
    p.add_argument("--candidate", help="only these candidates of the list, separated by commas")
    p.add_argument("--device", help="cuda or cpu; default: the configuration")
    p.add_argument("--require-cuda", action="store_true")
    p.add_argument("--minutes", type=float, help="start no further row after this time")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out")
    p.add_argument("--verify", action="store_true", help="preflight: check the digests of the feature stores")
    p.add_argument("--dirty", action="store_true", help="prepare: allow uncommitted code, for trials only")
    p.add_argument("--tool", help="explain, rollout: tool; transfer: data sets; simulate: checks or worlds")
    p.add_argument("--sizes", help="simulate: training tools per cohort, separated by commas")
    p.add_argument("--pass", type=int, dest="number", help="explain, rollout: pass")
    a = p.parse_args(argv)
    config = read_config(a.config)
    if a.stage == "score":  # no model is loaded on this path
        done = [r for r in rows_of(a) if manifests.get_status(folder(r))["status"] == "SUCCEEDED"]
        for r in done:
            score_row(r, config["dataset"])
        print(f"scored {len(done)} finished rows")
        return 0
    if a.stage == "seal":
        for r in rows_of(a):
            for s in sorted((folder(r) / "sealed").glob("*")):
                print(r.run_id, s.name, artifacts.open_seal(s).digest[:16])
        return 0
    import torch
    torch.set_num_threads(a.threads)
    if a.stage == "preflight":
        return preflight(a, config)
    if a.stage == "prepare":
        return prepare_lists(a, config)
    if a.stage == "cache":
        from .prepare import ROUTES, build
        names = sorted({r.acquisition.modality for r in adapters.records_of(config["dataset"])[0]} & set(ROUTES))
        print(build(config["dataset"], names, device_of(a, config)))
        if any(settings(config, c)["joint"]["mode"] != "off" for c in beside(a.config)[0].values()):
            from . import joint
            print(joint.build(config["dataset"], device=device_of(a, config)))
        if any((r["encoder"], r["features"]) != ("frozen", "tokens") for r in (settings(config, c)["reader"] for c in beside(a.config)[0].values())):
            from .prepare import build_extras
            print(build_extras(config["dataset"], device_of(a, config)))
        return 0
    if a.stage in ("pretrain", "train", "calibrate", "predict", "ablate", "resume"):
        return run_rows(a, config, a.stage)
    from . import studies
    return studies.STAGES[a.stage](a, config)


if __name__ == "__main__":
    sys.exit(main())
