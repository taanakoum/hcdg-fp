"""Command line of V4 (V4, I.1). `python -m wp12_research.run --config configs/research/a/v4/full.yaml --stage <stage>` arrives here.

    preflight  settings, encoders, stores, devices, and one model of every arm; computes nothing. Exit code 1 if something is missing
    fixture    made-up tools from the first fit to the scored forecast, on the processor
    manifest   the job lists: jobs.jsonl (everything, the main arm first), and the same rows as wave1 to wave4
    cache      frozen encoder outputs, activations in front of the last blocks, and the changed recordings of the circumstances
    train      every row up to the last fit of the arm that --row belongs to
    audit      gradient audit of the fitted arm that --row belongs to
    resume     exactly the row, whatever its stage, once the rows before it are finished. What pools and arrays do
    seal       checks every seal of the lists
    score      joins sealed forecasts with the outcomes; loads no model
    report     tables from the scores of all lists, those of V3.1 among them
    status     how far the lists are, what failed and what is stuck
    plan       hours that the unfinished rows need, list by list, from the measured seconds of the pilot

Every stage has its own options. One that a stage would not use is an error, so nothing is ignored in silence. Results go to $P14_STATE; without that
variable to the folder that holds the folder `v4` named by --out or --manifest.
"""

import argparse
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from p14_common import artifacts, manifests
from p14_common.contracts import ContractError, digest, plain
from p14_common.splits import split_manifest

from .. import claims, run
from ..hardware import cuda_ready
from . import config as settings

DEVICE = {"device", "require_cuda", "threads"}
ALLOWED = dict(preflight={"out", "verify", "before_cache", "require_cuda"}, fixture={"out", "threads", "arms"}, manifest={"out", "dirty"}, cache={"only", *DEVICE}, train={"manifest", "row", *DEVICE}, audit={"manifest", "row", *DEVICE},
               resume={"manifest", "row", *DEVICE}, seal={"manifest"}, score={"manifest", "part", "row"}, report={"manifest", "out"}, status={"manifest"}, plan={"manifest", "seconds", "cards", "per_card"})
RAW = ("forces_xyz_raw.mat", "tool", "chip", "work")  # raw files of Nonastreda that the cache stage reads
CACHES = ("clean", "trunk", "extras", "noise-20", "noise-10", "noise-0", "shift-10")


def parser():
    p = argparse.ArgumentParser(prog="wp12_research.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, argument_default=argparse.SUPPRESS)
    p.add_argument("--config", required=True)
    p.add_argument("--stage", required=True, choices=tuple(ALLOWED))
    p.add_argument("--manifest", help="job lists, separated by commas")
    p.add_argument("--row", type=int, help="number of a row in the first list, from 0")
    p.add_argument("--device", help="cuda or cpu; default: hardware.yaml")
    p.add_argument("--require-cuda", action="store_true", help="stop if there is no GPU")
    p.add_argument("--threads", type=int)
    p.add_argument("--out", help="folder for what the stage writes")
    cache_check = p.add_mutually_exclusive_group()
    cache_check.add_argument("--verify", action="store_true", help="read every feature file and compare its digest")
    cache_check.add_argument("--before-cache", action="store_true", help="check the prerequisites for building the feature caches")
    p.add_argument("--dirty", action="store_true", help="allow uncommitted code, for trials only")
    p.add_argument("--only", help=f"some of: {', '.join(CACHES)}")
    p.add_argument("--arms", help="fixture: arms, separated by commas")
    p.add_argument("--part", help="i/n: every n-th row from the i-th on, counted from 0")
    p.add_argument("--seconds", help="pilot.json of the pilot")
    p.add_argument("--cards", type=int, help="GPUs that work at the same time")
    p.add_argument("--per-card", type=int, help="rows side by side on one GPU")
    return p


def read_args(argv):
    a = parser().parse_args(argv)
    given = set(vars(a)) - {"config", "stage"}
    extra = sorted(given - ALLOWED[a.stage])
    if extra:
        raise ContractError(f"--stage {a.stage} does not use {', '.join('--' + e.replace('_', '-') for e in extra)}")
    return a


def home(a):
    """The state folder: P14_STATE, or the folder around `v4` in --out or --manifest."""
    if not os.environ.get("P14_STATE"):
        named = Path(a.out) if "out" in a else Path(a.manifest.split(",")[0]).parent if "manifest" in a else None
        if named is None:
            raise ContractError("set P14_STATE; results never go into the repository")
        named = named.resolve()
        inside = next((p for p in (named, *named.parents) if p.name == "v4"), None)
        os.environ["P14_STATE"] = str(inside.parent if inside else named)
    where = run.state().resolve()
    if where == run.ROOT or run.ROOT in where.parents:
        raise ContractError("results never go into the repository")
    return where


def device_of(a, config):
    import torch
    torch.set_num_threads(a.threads if "threads" in a else 1)
    name = a.device if "device" in a else config.hardware["device"]
    if (name.startswith("cuda") or "require_cuda" in a) and not (name.startswith("cuda") and cuda_ready()):
        raise ContractError("CUDA is not available or not asked for; use --device cpu to run on the processor on purpose")
    return name


def lists(a):
    if "manifest" not in a:
        raise ContractError("--manifest: one or more job lists, separated by commas")
    return a.manifest.split(",")


def picked(a, rows):
    if "row" not in a:
        raise ContractError("--row is needed")
    if not 0 <= a.row < len(rows):
        raise ContractError(f"--row {a.row}: the list has {len(rows)} rows")
    return rows[a.row]


def say(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


# stages

def verified_sources(folder, kind, expected, records, verify):
    """Check acquisition coverage and encoder revisions for each required cache, including trunks and raw extras."""
    from .. import prepare
    keys = {}
    for name in sorted(expected):
        index = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        rows = [r for r in records if r.acquisition.modality == name]
        ids, route = [r.event_id for r in rows], prepare.ROUTES[name]
        if index["name"] != name or index["ids"] != ids:
            raise ContractError(f"cache acquisition mismatch for {name}")
        if kind in ("trunk", "extras"):
            key = digest([index["files"], ids] if kind == "trunk" else [index["files"], ids, prepare.BAND])
            valid = index["revision"] == prepare.route_revision(route) and index["key"] == key
        else:
            payloads = [r.acquisition.payload_digest if kind == "clean" else digest([r.acquisition.payload_digest, kind]) for r in rows]
            expected_key = prepare.describe(folder, folder.name, name, ids, route, index["quality"], index["files"], payloads)["key"]
            valid = index["route"] == route and index["key"] == expected_key
        if not valid:
            raise ContractError(f"cache provenance mismatch for {name}")
        if not index["files"]:
            raise ContractError(f"empty cache for {name}")
        for filename, sha in index["files"].items():
            path = folder / filename
            if not path.is_file() or verify and manifests.file_digest(path) != sha:
                raise ContractError(f"missing or changed cache file {path}")
        keys[name] = index["key"]
    return keys


def preflight(a, config):
    """What is there and what is missing, without computing. One small model of every arm shows that no arm is dropped or merged into another."""
    import torch

    from .. import encoders, prepare
    from . import circumstances, jobs
    from .model import FitRegistry, build_model
    from .rivals import KINDS
    problems, about = [], dict(code=manifests.code_state(run.ROOT), versions=manifests.versions(), cuda=torch.cuda.get_device_name(0) if cuda_ready() else None, main=config.main, arms={})
    if "require_cuda" in a and not about["cuda"]:
        problems.append("CUDA is not available")
    for n, arm in config.arms["arms"].items():
        if arm["version"] != "4":
            about["arms"][n] = dict(version=arm["version"], runs="through V3.1" if arm["version"].startswith("3") else "frozen development scores for lifetime and 16-pass wear")
            continue
        s = config.arm(n)
        if "rival" in s:
            about["arms"][n] = dict(identity=config.identity(n)[:16], rival=s["rival"]["kind"], stands_on=config.main, parameters=sum(p.numel() for p in KINDS[s["rival"]["kind"]](*(() if s["rival"]["kind"] == "direct_survival" else (0.0, 1.0))).parameters()))
            continue
        m = build_model(s, FitRegistry(config.full["dataset"], "preflight", ("a",), "preflight", "preflight", 60))
        about["arms"][n] = dict(identity=config.identity(n)[:16], parameters={k: v["trainable"] for k, v in m.count().items()})
    twins = [v for v in Counter(v["identity"] for v in about["arms"].values() if "identity" in v).values() if v > 1]
    if twins:
        problems.append("two arms have the same settings")
    for n in (n for v in config.arms["interventions"].values() for n in v):
        circumstances.check(n)
    try:
        about["encoders"] = {n: str(encoders.files(n)) for n in encoders.registry()}
    except encoders.EncoderUnavailable as e:
        problems.append(str(e))
    if config.full["dataset"] == "nonastreda":
        from wp10_hcdg.adapters import source
        raw = source.raw_root()
        lost = [n for n in RAW if not (raw / n).exists()]
        about["raw"], about["stores"] = str(raw), {}
        if lost:
            problems.append(f"{raw}: no {', '.join(lost)}. Raw recordings are needed by --stage cache; HCDG_RAW names their folder")
        if "before_cache" in a:
            about["deferred_stores"] = list(CACHES)
        else:
            from p14_common import adapters
            records, _ = adapters.records_of("nonastreda")
            sources = {r.acquisition.modality for r in records} & set(prepare.ROUTES)
            raw_sources = sources & set(circumstances.RAW)
            for name in CACHES:
                expected = sources if name == "clean" else raw_sources
                folder = prepare.cache() / name / "nonastreda" if name in ("trunk", "extras") else prepare.folder("nonastreda" if name == "clean" else f"nonastreda+{name}")
                try:
                    about["stores"][name] = verified_sources(folder, name, expected, records, "verify" in a)
                except (OSError, ValueError, KeyError, ContractError) as e:
                    problems.append(f"{name}: {e}. --stage cache --only {name}")
        about["splits"] = [f"fold {s.fold} -> {s.predict[0].name}" for s in run.splits(jobs.v31_of(config)[0])]
    about["problems"] = problems
    where = Path(a.out) if "out" in a else run.state() / "v4"
    manifests.write_atomic(where / "preflight.json", json.dumps(plain(about), indent=1, default=str) + "\n")
    print(json.dumps(plain(about), indent=1, default=str))
    return 1 if problems else 0


def write_lists(a, config, scopes=None, only=None, where=None):
    from . import jobs
    code = manifests.code_state(run.ROOT)
    if not code["clean"] and "dirty" not in a and only is None:
        raise ContractError("commit first: a job list names the code that will run")
    w, where = run.world(config.full["dataset"]), where or (Path(a.out) if "out" in a else run.state() / "v4")
    scopes = scopes or run.splits(jobs.v31_of(config)[0] | dict(dataset=config.full["dataset"]))
    got = jobs.manifest(config, w.store().digest, code["commit"], scopes, only)
    # a list is never changed: another commit gives another folder beside the first one, and the plain names stay with the newest
    own = where / "lists" / f"{code['commit'][:8]}-{digest([r.run_id for v in got.values() for r in v])[:8]}"
    manifests.write_atomic(own / "splits.json", json.dumps(split_manifest(scopes, w.records, config.folds["splits"]), indent=1) + "\n")
    every = sorted((r for v in got.values() for r in v), key=lambda r: r.stage in run.BEFORE)  # the main arm first
    for name, rows in dict(jobs=every, **got).items():
        manifests.write_rows(own / f"{name}.jsonl", rows)
    text = (own / "jobs.jsonl").read_text(encoding="utf-8")
    manifests.write_atomic(where / "jobs.jsonl", text)
    h = jobs.heights(every)
    about = dict(folder=str(own), commit=code["commit"], clean=code["clean"], rows={k: len(v) for k, v in got.items()}, stages=dict(Counter(r.stage for r in every)), longest_chain=max(h.values()), arms=len({r.candidate for r in every if r.stage in ("forecast",)}))
    manifests.write_atomic(own / "about.json", json.dumps(about, indent=1) + "\n")
    print(json.dumps(about, indent=1))
    return own


def fixture(a, config):
    """The complete way on made-up tools: physics, reader, four stages, seals, scores, page. A test of the machine, no result."""
    import torch

    from . import jobs, scoring
    torch.set_num_threads(a.threads if "threads" in a else 1)
    small = settings.fixture(config)
    where = (Path(a.out) if "out" in a else run.state() / "v4") / "fixture"
    os.environ["P14_STATE"] = str(where)  # its runs and checkpoints stay apart from the real ones
    own = write_lists(a, small, only=tuple(a.arms.split(",")) if "arms" in a else (config.main, jobs.MATCHED), where=where)
    rows = manifests.read_rows(own / "jobs.jsonl")
    world, did = jobs.World(small), []
    for r in {x.run_id: x for row in rows for x in jobs.chain(rows, row)}.values():
        t = time.perf_counter()
        did.append(dict(row=r.run_id, stage=r.stage, arm=r.candidate, status=jobs.execute(r, world, "cpu", lambda m: None), seconds=round(time.perf_counter() - t, 1)))
        say(f"{r.stage} {r.candidate} {r.scenario}: {did[-1]['status']} after {did[-1]['seconds']} s")
    scored = [p for r in rows if r.stage == "forecast" for p in scoring.score_row(r, small.full["dataset"])]
    book = scoring.Book([own / "jobs.jsonl"])
    manifests.write_atomic(where / "fixture.json", json.dumps(dict(synthetic=True, rows=did, scores=len(scored), table=scoring.table(book)), indent=1, default=float) + "\n")
    say(f"{len(did)} rows finished, {len(scored)} score files. SYNTHETIC: {where / 'fixture.json'}")
    return 0


def cache(a, config):
    from .. import joint, prepare
    from . import circumstances
    device, names = device_of(a, config), a.only.split(",") if "only" in a else CACHES
    if set(names) - set(CACHES):
        raise ContractError(f"--only: {sorted(set(names) - set(CACHES))} is none of {', '.join(CACHES)}")
    dataset = config.full["dataset"]
    for name in sorted(names, key=CACHES.index):
        t = time.perf_counter()
        if name == "clean":
            from p14_common import adapters
            prepare.build(dataset, sorted({r.acquisition.modality for r in adapters.records_of(dataset)[0]} & set(prepare.ROUTES)), device)
        elif name == "trunk":
            joint.build(dataset, device=device)
        elif name == "extras":
            prepare.build_extras(dataset, device)
        else:
            circumstances.build(name, device, dataset)
        say(f"{name}: {time.perf_counter() - t:.0f} s")
    return 0


def execute(a, config, rows):
    """Rows one after the other in this process. Exit code 75 if a row is with another process, 0 if the time was up and it goes on later."""
    from . import jobs
    device, world = device_of(a, config), jobs.World(config)
    signal.signal(signal.SIGTERM, run._stop)
    for n, r in enumerate(rows):
        t = time.perf_counter()
        say(f"[{n + 1}/{len(rows)}] {r.run_id} {r.stage} {r.candidate} {r.scope['predict'][0][1]} seed {r.seed} {r.scenario}")
        try:
            out = jobs.execute(r, world, device, lambda m: say(f"    {m}"))
        except claims.Busy as e:
            say(f"    waits: {e}")
            return 75
        except claims.Later as e:
            say(f"    {e}")
            return 0
        say(f"    {out} after {time.perf_counter() - t:.0f} s")
    return 0


def one(a, config):
    """train, audit, resume."""
    from . import jobs
    rows = list({r.run_id: r for p in lists(a) for r in manifests.read_rows(p)}.values())
    row = picked(a, rows)
    if a.stage == "resume":
        return execute(a, config, [row])
    same = [r for r in rows if (r.candidate, r.seed, r.scope) == (row.candidate, row.seed, row.scope)]
    audit = next((r for r in same if r.stage == "audit"), None)
    if audit is None:
        raise ContractError(f"--row {a.row} ({row.stage}) belongs to no arm with an audit row in these lists")
    if a.stage == "audit":
        code = execute(a, config, [audit])
        where = run.folder(audit) / "audit.json"
        if where.exists():
            got = json.loads(where.read_text(encoding="utf-8"))
            say(f"audit {'passed' if got['passed'] else 'FAILED: ' + '; '.join(got['problems'])}; {where.parent}")
            return code or (0 if got["passed"] else 1)
        return code
    return execute(a, config, jobs.chain(rows, audit)[:-1])


def score(a, config):
    from . import scoring
    # every forecast of V4, and every row of V3.1 behind its two fits, also those with stages of their own (long-lived, others held)
    rows = [r for p in lists(a) for r in manifests.read_rows(p) if (r.stage == "forecast" if "upstream" in r.inputs else r.stage not in run.BEFORE)]
    if "row" in a:
        rows = [picked(a, manifests.read_rows(lists(a)[0]))]
    if "part" in a:
        i, n = map(int, a.part.split("/"))
        rows = rows[i::n]
    done, bad = [r for r in rows if manifests.get_status(run.folder(r))["status"] == "SUCCEEDED"], 0
    for r in done:
        try:
            if "upstream" in r.inputs:
                scoring.score_row(r, config.full["dataset"])
            else:
                run.score_row(r, config.full["dataset"])
        except Exception as e:  # one damaged seal must not hide the others
            bad += 1
            say(f"{r.run_id} {r.candidate}: {type(e).__name__}: {e}")
    say(f"scored {len(done) - bad} of {len(rows)} forecast rows; {len(rows) - len(done)} are not finished, {bad} failed")
    return 1 if bad else 0


def report(a, config):
    from . import scoring
    print(scoring.report(lists(a), config, Path(a.out) if "out" in a else run.state() / "v4" / "report", run.ROOT / "docs/research/a/results/earlier-models.json"))
    return 0


def seal(a, config):
    n = 0
    for p in lists(a):
        for r in manifests.read_rows(p):
            for s in sorted((run.folder(r) / "sealed").glob("*/SEAL.json")):
                print(r.run_id, r.candidate, s.parent.name, artifacts.open_seal(s.parent).digest[:16])
                n += 1
    say(f"{n} seals are as they were written")
    return 0


def status(a, config):
    """Counts per list and stage, failures with their reason, and rows that say RUNNING although nobody has touched them for a quarter of an hour."""
    for p in lists(a):
        rows = manifests.read_rows(p)
        got = [(r, manifests.get_status(run.folder(r))) for r in rows]
        state = {r.run_id: s["status"] for r, s in got}
        print(f"\n{p}: {sum(v == 'SUCCEEDED' for v in state.values())}/{len(rows)} finished")
        for stage in dict.fromkeys(r.stage for r in rows):
            print(f"  {stage:12}", ", ".join(f"{v} {k}" for k, v in sorted(Counter(s["status"] for r, s in got if r.stage == stage).items())))
        for r, s in got:
            lock = run.folder(r) / "lock"
            if s["status"] == "RUNNING" and (not lock.exists() or time.time() - lock.stat().st_mtime > claims.STALE):
                print(f"  stuck   {r.run_id} {r.stage} {r.candidate}: its process is gone; the next pool takes it")
            if s["status"] in ("FAILED", "BLOCKED"):
                behind = sum(r.run_id in x.depends_on for x in rows)
                print(f"  {s['status'].lower():7} {r.run_id} {r.stage} {r.candidate} {r.scope['predict'][0][1]} seed {r.seed}: {str(s.get('reason'))[:200]}; {behind} rows wait for it")
    return 0


def plan(a, config):
    """Every list by itself, as if those named before it were finished. A row that stands in several lists counts in the first."""
    from . import jobs
    if "seconds" not in a:
        raise ContractError("--seconds: pilot.json with measured seconds per stage; nothing is guessed here")
    pilot, seen, out = json.loads(Path(a.seconds).read_text(encoding="utf-8")), set(), {}
    known, longest = pilot["stage_seconds"], max(pilot["stage_seconds"].values())
    # a cohort of known truth is one row with a whole arm in it: its four stages, and two readers, of which nobody has measured one
    seconds = dict(dict.fromkeys(jobs.MADE, sum(known.get(s, longest) for s in jobs.ORDER) + 2 * longest), **known, other=longest)
    cards, per, lost = a.cards if "cards" in a else 1, a.per_card if "per_card" in a else pilot["workers"], set()
    for p in lists(a):
        rows = [r for r in {r.run_id: r for r in manifests.read_rows(p)}.values() if r.run_id not in seen and r.stage != "physics"]
        seen |= {r.run_id for r in rows}
        left = [r for r in rows if manifests.get_status(run.folder(r))["status"] != "SUCCEEDED"]
        lost |= {r.stage for r in left} - set(known)
        out[Path(p).stem] = dict(jobs.plan(left, seconds, cards, per), rows=len(left))
    total = sum(v["card_hours"] for v in out.values())
    print(json.dumps(dict(lists=out, card_hours=total, rounds_of_24_h=total / cards / 24, cards=cards, per_card=per, card=pilot.get("card"), not_measured=sorted(lost),
                          note="stages that the pilot did not measure count as long as the longest one that it did, a cohort of known truth as a whole arm"), indent=1))
    return 0


STAGES = dict(preflight=preflight, fixture=fixture, manifest=lambda a, c: 0 if write_lists(a, c) else 1, cache=cache, train=one, audit=one, resume=one, seal=seal, score=score, report=report, status=status, plan=plan)


def main(argv=None):
    try:
        a = read_args(argv)
        home(a)
        config = settings.read(a.config)
    except ContractError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return STAGES[a.stage](a, config)
