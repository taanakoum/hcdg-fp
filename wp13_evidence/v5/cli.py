"""Command line of B V5. `wp13_evidence.run` comes here when the configuration says `version: v5`; the commands of V3 stay as they were.

    python -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage preflight --out <state>/v5
    python -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage fixture   --out <state>/v5
    python -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage manifest  --out <state>/v5
    python -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage train --manifest <state>/v5/jobs.jsonl --row 0 --device cuda --require-cuda
    python -m wp13_evidence.run --config configs/research/b/v5/full.yaml --stage audit --manifest <state>/v5/jobs.jsonl --row 0

prepare     data sets in the form of this package                    cache     native tokens of the pretrained encoders
preflight   what is here and what is missing                         fixture   a tiny synthetic campaign from the first fit to the report; with rehearsal.yaml the same
                                                                               on the real recordings, with every arm
manifest    the list of all fits                                     status    where a campaign stands
train       one fit of the list                                      farm      as many fits as this GPU can hold, until nothing is left
labels, predict, seal, score, between   one row of that kind; without --row all that are ready                  audit     gradients and use of every part of a finished fit
profile     seconds and memory per kind of fit, how many fit at once cost      GPU hours of a list from such a profile
report      tables from the stored scores

The results lie beside the list. An option that a stage does not read is an error, and so is a list that belongs to other code or settings.
"""

import argparse
import json
import os
import shutil
import signal
import time
from collections import Counter
from pathlib import Path

from .. import common, optim
from . import farm

FITS = farm.RESUMED
OPTIONS = {
    "prepare": (), "cache": ("device", "require_cuda", "threads"), "preflight": ("out", "device", "require_cuda", "threads"), "fixture": ("out", "device", "require_cuda", "threads", "arms", "workers", "retry"),
    "manifest": ("out",), "train": ("manifest", "row", "device", "require_cuda", "threads", "stop_after"), "labels": ("manifest", "row", "threads"),
    "predict": ("manifest", "row", "device", "require_cuda", "threads"), "audit": ("manifest", "row", "device", "require_cuda", "threads"), "seal": ("manifest", "row"), "score": ("manifest", "row", "threads", "workers"), "between": ("manifest", "row", "threads"),
    "farm": ("manifest", "device", "require_cuda", "threads", "workers", "hours", "wave", "tier", "profile", "also", "retry"), "status": ("manifest", "retry"), "cost": ("manifest", "profile", "wave", "tier"),
    "profile": ("out", "device", "require_cuda", "threads", "hours"), "report": ("manifest",),
}
NEEDED = {"train": ("manifest", "row"), "labels": ("manifest", "row"), "predict": ("manifest", "row"), "audit": ("manifest", "row"), "seal": ("manifest",), "score": ("manifest",), "between": ("manifest",), "farm": ("manifest",),
          "status": ("manifest",), "cost": ("manifest", "profile"), "report": ("manifest",)}


def parser():
    p = argparse.ArgumentParser(prog="python -m wp13_evidence.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="main file of the campaign; it names the other four")
    p.add_argument("--stage", required=True, choices=OPTIONS)
    p.add_argument("--out", help="folder of the campaign, instead of `output` in the configuration")
    p.add_argument("--manifest", help="list written by the stage manifest; results lie beside it")
    p.add_argument("--row", help="line of the list, counted from 0, or a run ID")
    p.add_argument("--device", help="cpu, cuda or cuda:0")
    p.add_argument("--require-cuda", action="store_true", default=None, help="stop unless the work is done on a GPU")
    p.add_argument("--threads", type=int, help="CPU threads of a process")
    p.add_argument("--stop-after", type=int, help="leave a fit after this many epochs; the same command goes on from there")
    p.add_argument("--workers", type=int, help="fits at a time")
    p.add_argument("--hours", type=float, help="time that is left for this command, if SLURM does not say it")
    p.add_argument("--wave", type=int, help="only fits up to this wave")
    p.add_argument("--tier", type=int, help="only fits up to this tier")
    p.add_argument("--profile", help="file written by the stage profile")
    p.add_argument("--also", nargs=2, action="append", metavar=("CONFIG", "LIST"), help="a second campaign for the same GPUs: it gets what the first one leaves free. May be repeated")
    p.add_argument("--retry", action="store_true", default=None, help="forget earlier failures: their reason was removed")
    p.add_argument("--arms", help="fixture: names separated by commas, instead of the first tier; a rehearsal has its own list")
    return p


def checked(argv):
    """The options, each of which is read by its stage"""
    p = parser()
    a = p.parse_args(argv)
    given = {k for k, v in vars(a).items() if v is not None and k not in ("config", "stage")}
    idle = sorted(given - set(OPTIONS[a.stage]))
    if idle:
        p.error(f"--stage {a.stage} does not read {', '.join('--' + k.replace('_', '-') for k in idle)}")
    lost = sorted(set(NEEDED.get(a.stage, ())) - given - ({"row"} if a.stage in farm.APART else set()))
    if lost:
        p.error(f"--stage {a.stage} needs {', '.join('--' + k for k in lost)}")
    return a


def main(argv=None):
    a = checked(argv)
    import torch
    from . import config as settings
    torch.set_num_threads(a.threads or 2)
    config = settings.load(a.config)
    if a.stage not in ("farm", "profile"):  # these start other processes, which ask for the GPU themselves
        optim.device_of(a.device or "cpu", bool(a.require_cuda))
    return dict(prepare=prepare, cache=cache, preflight=preflight, manifest=manifest, fixture=fixture, farm=work, status=status, cost=cost, profile=profile, report=report).get(a.stage, one)(config, a)


# before a campaign

def prepare(config, a):
    from .. import run
    return run.prepare(config)


def cache(config, a):
    from .. import run
    return run.cache(config, a.device or "cpu")


def out_of(config, a):
    config.values["output"] = str(Path(a.out).resolve() if a.out else config.output)
    return Path(config.output)


def preflight(config, a):
    """Everything that would stop a campaign, asked before it begins. Nothing that is missing is replaced."""
    import torch

    from .. import encoders, registry
    from ..run import ROOT, code_digest
    from . import jobs
    out, problems = out_of(config, a), []
    found = dict(schema=common.contracts.SCHEMA_VERSION, versions=common.manifests.versions(), device=a.device or "cpu", cuda=torch.cuda.is_available(), code=code_digest(), config=config.digest)
    if found["cuda"]:
        found |= dict(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda, bf16=torch.cuda.is_bf16_supported())
        if config.hardware["amp"] == "bf16" and not found["bf16"]:
            problems.append("this GPU has no bf16")
    specs = registry.encoder_registry(ROOT / config.encoders["registry"])
    for kind in ("signal", "image", "text"):
        s = specs[config.encoders[kind]]
        if s.kind != kind:
            problems.append(f"{s.name} reads {s.kind}, not {kind}")
        if s.files:
            try:
                encoders._verified(s)
            except encoders.EncoderUnavailable as e:
                problems.append(str(e))
    problems += [f"{d} is not prepared (--stage prepare)" for d in config.data["datasets"] if d != "synthetic" and not (Path(config.data["root"]) / d / "items.json").exists()]
    if not problems:
        world = jobs.world_of(config)
        found["assets"] = {d: len(c.assets) for d, c in world.cohorts.items()}
        problems += tokens_missing(config, world)
        if not problems:
            plan = jobs.plan(config, world, found["code"])
            rows, found["uncounted"] = plan.rows, plan.book["uncounted"]
            found["fits"] = {s: sum(r.stage == s for r in rows) for s in dict.fromkeys(r.stage for r in rows)}
    found["problems"] = problems
    common.write(out / config.name / "preflight.json", json.dumps(found, indent=1) + "\n")
    print(json.dumps(found, indent=1))
    if problems:
        raise SystemExit("blocked:\n  " + "\n  ".join(problems))
    return found


def tokens_missing(config, world):
    """A recording whose native tokens are not in the cache would run a pretrained encoder inside every fit"""
    folder, out = config.encoders["cache"], []
    from .. import registry
    for kind, reader in world.readers.items():
        if reader.raw or reader.spec.name in ("patches", "words"):
            continue
        for d, c in world.cohorts.items():
            n = sum(registry.KIND.get("text" if r.acquisition.view == "clause" else r.acquisition.modality) == kind and r.acquisition.view != "clock" and r.event_id in c.payloads for r in c.records)
            for v in config.variants(kind) if n else ():
                if folder is None or not list(Path(folder).glob(f"{reader.spec.name}-{d}-*-{v}.json")):
                    out.append(f"no tokens of {reader.spec.name} for {d}, version {v} (--stage cache)")
    return out


def manifest(config, a, quiet=False):
    """Writes the list. A list is never changed: other settings or other code give another file, and `jobs.jsonl` is a copy of the newest one."""
    from ..run import code_digest
    from . import jobs
    out, code = out_of(config, a), code_digest()
    world = jobs.world_of(config)
    plan = jobs.plan(config, world, code)
    listed = common.contracts.digest([r.run_id for r in plan.rows])
    name = f"jobs-{config.name}-{config.digest[:8]}-{code[5:13]}-{listed[:8]}"
    path = plan.write(out, name)
    for end in (".jsonl", ".book.json"):  # the newest list under a short name; the lists themselves keep theirs
        part = out / f"jobs{end}.part"
        shutil.copyfile(out / f"{name}{end}", part)
        common.patient(part.replace, out / f"jobs{end}")
    folds = [r for r in plan.rows if r.stage == "predict" and r.candidate == "constant"] or [r for r in plan.rows if r.stage == "predict"][:1]
    scopes = {r.scope["fold"]: jobs.old.to_scope(r.scope) for r in folds}
    records = [r for c in world.cohorts.values() for r in c.records]
    common.write(out / config.name / f"splits-{config.digest[:8]}.json", json.dumps(common.splits.split_manifest(list(scopes.values()), records, [common.contracts.plain(l) for c in world.cohorts.values() for l in c.links])) + "\n")
    count = {s: sum(r.stage == s for r in plan.rows) for s in dict.fromkeys(r.stage for r in plan.rows)}
    if not quiet:
        print(json.dumps(dict(manifest=str(path), rows=len(plan.rows), by_stage=count, uncounted=plan.book["uncounted"], code=code, config=config.digest), indent=1))
    return path


# a list

class List:
    def __init__(self, config, path, check=True):
        from ..run import code_digest
        from .jobs import read
        path = Path(path)
        self.rows, self.root = read(path), path.resolve().parent
        self.book = json.loads(path.with_suffix(".book.json").read_text(encoding="utf-8"))
        config.values["output"] = str(self.root)
        if self.book["digest"] != config.digest or any(r.config_digest != config.digest for r in self.rows):
            raise SystemExit("this list belongs to another configuration")
        if self.book["name"] != config.name:
            raise SystemExit(f"this list belongs to the campaign {self.book['name']}")
        if check and self.book["code"] != code_digest():
            raise SystemExit(f"this list was made with {self.book['code']}; the code is now {code_digest()}. Write a new list with --stage manifest")
        self.about, self.folder = self.book["about"], self.root / config.name
        self.config = config

    def pick(self, row, stages):
        """Row by number or run ID"""
        i = int(row) if row.isdigit() and len(row) < 9 else next((i for i, r in enumerate(self.rows) if r.run_id == row), None)
        if i is None or i >= len(self.rows):
            raise SystemExit(f"the list has no row {row}")
        if self.rows[i].stage not in stages:
            raise SystemExit(f"row {row} is a {self.rows[i].stage} job")
        return i

    def some(self, wave=None, tier=None):
        """Rows up to a wave and a tier, with everything that they need"""
        want = {r.run_id for r in self.rows if (wave is None or self.about[r.run_id]["wave"] <= wave) and (tier is None or self.about[r.run_id]["tier"] <= tier)}
        for r in reversed(self.rows):
            if r.run_id in want:
                want.update(r.depends_on)
        return [r for r in self.rows if r.run_id in want]


def runner(config, rows, world, device, threads=1, require=False):
    """run(index, leave, gigabytes) -> status, for a process of its own"""
    def run(index, leave=None, gigabytes=None):
        import torch

        from . import jobs
        torch.set_num_threads(threads)
        optim.device_of(device, require)
        if device.startswith("cuda") and gigabytes:  # a fit that wants more than it was promised fails alone, not its neighbours; half a GB is the driver's
            torch.cuda.set_per_process_memory_fraction(min(1.0, max(gigabytes - 0.5, 0.5) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        optim.Pace.leave, optim.Pace.every = leave, float(config.hardware["save_every"])
        s = jobs.Job(config, rows, rows[index], world, device).run()
        print(json.dumps(dict(row=index, stage=rows[index].stage, arm=rows[index].candidate, run_id=rows[index].run_id, status=s["status"], result=s.get("result"))), flush=True)
        if s["status"] == "BLOCKED":
            raise common.contracts.Unsupported(s["reason"])
        return s["status"]
    return run


def one(config, a):
    """One row in this process"""
    from . import jobs
    stages = dict(train=FITS, labels=("labels",), predict=("predict",), seal=("seal",), score=("score",), between=("between",), audit=("audit", "ssl", *jobs.STEPS, "gain", "top"))[a.stage]
    l = List(config, a.manifest)
    world = jobs.world_of(config)
    if a.row is None:  # all lists of forecasts, or all scores
        wanted = [i for i, r in enumerate(l.rows) if r.stage == a.stage]
    else:
        wanted = [l.pick(a.row, stages)]
    device = getattr(a, "device", None) or "cpu"
    state = farm.states(l.rows, farm.Board(l.folder / "farm", "one"), l.root) if a.row is None else {}
    for i in wanted:
        r, more = l.rows[i], {}
        job = jobs.Job(config, l.rows, r, world, device, a.stop_after)
        job.workers = a.workers or 1
        if a.stage == "audit" and r.stage != "audit":
            more = job.audit_step()
            status = "SUCCEEDED"
        else:
            fine = ("done", "failed", "blocked", "unsupported") if r.stage == "seal" else ("done",)  # a forecast that will never come is named in the seal and stops nobody
            open_ = [d for d in r.depends_on if state.get(d, "done") not in fine and common.manifests.get_status(job.root / job.rows[d].output)["status"] != "SUCCEEDED"]
            if open_:
                print(json.dumps(dict(row=i, stage=r.stage, status="WAITING", reason=f"{len(open_)} of {len(r.depends_on)} jobs that it needs are not finished")))
                continue
            s = job.run()
            status, more = s["status"], s.get("result")
        print(json.dumps(dict(row=i, stage=r.stage, arm=r.candidate, run_id=r.run_id, status=status, result=more)), flush=True)
    return None


def deadline(hours):
    """Time at which this job ends: from SLURM, or as said"""
    end = float(os.environ.get("SLURM_JOB_END_TIME") or 0)
    return end if end > time.time() else time.time() + hours * 3600  # an end that lies in the past was not found out, and must not send this job home


def supervise(config, l, rows, world, a, workers, seconds=None, memory=None, idle=900.0, name=None, load=None, more=()):
    """One GPU and the lists that it works on. more: [(config, List, rows, world)] of further campaigns, which get what the ones before them leave free; the hardware is that of the first."""
    h, device, parts = config.hardware, a.device or "cpu", [(config, l, rows, world), *more]
    cuda, boards, start, about = device.startswith("cuda"), [], {}, {}
    for n, (c, m, some, w) in enumerate(parts):
        boards.append(farm.Board(m.folder / "farm", name))
        print(f"{boards[-1].reconcile(m.rows, m.root)} of {len(m.rows)} fits of {c.name} are finished; at most {workers} at a time on {device}", flush=True)
        # what every process shares is read before the first of them starts; the GPU is not touched here, because its state cannot be shared
        w.cohorts, w.readers
        run = runner(c, m.rows, w, device, a.threads or 1, bool(a.require_cuda))
        if hasattr(os, "fork") and (cuda or workers > 1):
            w.warm()
            begin = farm.starter(run, m.rows, boards[-1])
        else:
            at = {r.run_id: i for i, r in enumerate(m.rows)}

            def begin(row, gigabytes, run=run, at=at):
                return farm.Inline(run, at[row.run_id]), lambda: None
        start |= {r.run_id: begin for r in some}
        about |= {r.run_id: dict(m.about[r.run_id], list=n) for r in some}
    if hasattr(os, "fork"):
        import gc
        gc.collect(), gc.freeze()
    s = farm.Supervisor([r for _, _, some, _ in parts for r in some], about, boards[0] if len(parts) == 1 else farm.Boards([(p[2], b) for p, b in zip(parts, boards)]), lambda row, gb: start[row.run_id](row, gb), workers,
                        memory or float(h["memory_gb"]), h["reserve_gb"], seconds, deadline(a.hours if getattr(a, "hours", None) else float(h["hours"])), idle=idle, load=load, sound=farm.sound if cuda else None,
                        usage=farm.usage(boards[0], os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0") if cuda else None, poll=2.0 if cuda else 0.05)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, s.leave)
    result = s.run()
    print(json.dumps(dict(farm=boards[0].name, **result)), flush=True)
    return s, result


def work(config, a):
    """Fits until nothing is left to do or the job ends. Start it on as many GPUs as there are; they share the lists."""
    from . import config as settings
    from . import cost as costs
    from . import jobs
    lists = [(config, List(config, a.manifest))]
    for file, path in getattr(a, "also", None) or ():
        c = settings.load(file)
        lists.append((c, List(c, path)))
    for c, l in lists:
        early = [n for n, wave in l.book.get("uncounted", {}).items() if a.wave is None or wave <= a.wave]
        if early:
            raise SystemExit(f"{early} are not in this list: nobody has counted their depth. Copy `flop_layers` of the profile into arms.yaml and write a new list; finished fits are found again")
    if a.retry:
        print(f"{sum(farm.Board(l.folder / 'farm').forgive() for _, l in lists)} failures forgotten")
    os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    workers, seconds, load, parts, world = a.workers or int(config.hardware["workers"]), None, None, [], None
    for c, l in lists:
        world = jobs.world_of(c, world)
        parts.append((c, l, l.some(a.wave, a.tier), world))
    if a.profile:
        said, where = json.loads(Path(a.profile).read_text(encoding="utf-8")), {r.run_id: n for n, (*_, rows, _) in enumerate(parts) for r in rows}
        models = [(costs.Model(said, c), costs.Loads(said, l.about, workers).learn(rows, l.root), l.about) for c, l, rows, _ in parts]
        pick = lambda r: models[where[r.run_id]]
        seconds, load = lambda r: pick(r)[0].expected(r, pick(r)[2][r.run_id]["size"]), lambda r: pick(r)[1](r)
        if said.get("packs") and not a.workers:
            workers = int(config.hardware["cpus"])  # the measured shares say how many; a process without a core of its own would only wait
    s, result = supervise(config, *parts[0][1:], a, workers, seconds, load=load, more=parts[1:])
    if any(result.get(k) for k in ("code", "oom", "device", "killed")):
        print("some fits failed: --stage status says which and why", flush=True)
    if s.sick:
        farm.give_up(farm.SICK)
    return result


def status(config, a):
    l = List(config, a.manifest, check=False)
    if a.retry:  # files only, so it may be done on a login node
        print(f"{farm.Board(l.folder / 'farm', 'status').forgive()} failures forgotten")
    table, reasons, no_answer = farm.status(l.rows, l.about, farm.Board(l.folder / "farm", "status"), l.root)
    states = ("done", "running", "ready", "waiting", "later", "failed", "blocked", "unsupported")
    print(f"{'wave':>4} {'stage':<9}" + "".join(f"{s:>12}" for s in states))
    for (wave, stage), n in table.items():
        print(f"{wave:>4} {stage:<9}" + "".join(f"{n[s] or '.':>12}" for s in states))
    for why, n in Counter(no_answer.values()).items():
        print(f"no answer in the data, {n} fits: {why[:200]}")
    for i, why in reasons.items():
        print(f"failed {i}: {why[:200]}")
    total = {s: sum(n[s] for n in table.values()) for s in states}
    print(json.dumps(total))
    return total


def cost(config, a):
    from . import cost as costs
    l = List(config, a.manifest)
    out = costs.estimate(costs.Model(json.loads(Path(a.profile).read_text(encoding="utf-8")), config), l.some(a.wave, a.tier), l.about, config, l.root)
    print(costs.words(out))
    return out


def profile(config, a):
    from . import cost as costs
    out_of(config, a)
    path = manifest(config, argparse.Namespace(out=a.out), quiet=True)
    return costs.profile(config, List(config, path), a, supervise)


def report(config, a):
    from . import report as tables
    l = List(config, a.manifest, check=False)
    out = tables.write(config, l)
    print(out)
    return out


def fixture(config, a):
    """The same campaign with tiny networks and single updates, from the first fit to the report. Its numbers mean nothing. On a GPU it has the precision of the campaign. A configuration that is a
    fixture itself (the rehearsal) runs as it stands, on its own data; any other one gets tiny synthetic assets. What fails does not stop the rest: all reasons are said at the end, and then
    the command fails. Called again with the same folder it goes on."""
    from . import jobs
    if config.fixture_run and a.arms:
        raise SystemExit("this configuration names its arms itself")
    small = config if config.fixture_run else config.fixture(a.arms.split(",") if a.arms else None, config.hardware["amp"] if (a.device or "cpu").startswith("cuda") else "off")
    out_of(small, a)
    l = List(small, manifest(small, argparse.Namespace(out=a.out)))
    if a.retry:
        print(f"{farm.Board(l.folder / 'farm', 'again').forgive()} failures forgotten")
    world = jobs.world_of(small)
    options = argparse.Namespace(device=a.device, threads=a.threads, require_cuda=a.require_cuda, hours=24.0)
    s, result = supervise(small, l, l.rows, world, options, a.workers or 1)
    _, reasons, no_answer = farm.status(l.rows, l.about, s.board, l.root)
    for i, why in no_answer.items():
        print(f"no answer in the data, {i}: {why[:300]}")
    open_ = [i for i, k in farm.states(l.rows, s.board, l.root).items() if k in ("ready", "waiting", "running")]
    if open_:
        raise SystemExit(f"{len(open_)} rows are not finished: the time is over. The same command goes on. Failed so far: {json.dumps(reasons, indent=1)}")
    for stage in farm.APART:  # also after a failure: a seal names what is missing, and the tables have to bear it
        for r in l.rows:
            if r.stage == stage:
                try:
                    jobs.Job(small, l.rows, r, world, "cpu").run()
                except Exception as e:
                    reasons[r.run_id] = f"{stage}: {type(e).__name__}: {e}"
    from . import report as tables
    try:
        print(tables.write(small, l))
    except Exception as e:
        reasons["report"] = f"{type(e).__name__}: {e}"
    if reasons:
        raise SystemExit(f"{len(reasons)} rows failed: {json.dumps(reasons, indent=1)}")
    print(f"all {len(l.rows)} rows are finished, {len(no_answer)} of them without an answer in the data")
    return result


