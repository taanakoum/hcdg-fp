"""How fast one GPU works through V4 when several rows share it (V4, III.2: pilot, utilisation, peak memory, run times).

    python -B -m wp12_research.v4.pilot --config configs/research/a/v4/full.yaml --manifest wave1.jsonl [--try 10 10+lives 10+norecompute] [--window 60]

The first main-arm row of the list decides the split. Its physical process and reader are fitted as the list would fit them and stay in the store, so this
part of the pilot is no waste. Then, for every entry of --try, that many processes train the main arm side by side, each on one CPU thread, all in
the same stage at the same time, for a window of seconds per stage, and forecast for one more. The joint stage is measured twice, with its first and with
its last number of particles: the last one decides about the memory, both together about the time. Nothing of that is stored. What counts is how much all of
them together get done: updates per minute of every stage, forecasts per minute, the use and the memory of the card.

A GPU waits for the processors here: starting a kernel takes them as long as the kernel takes the card. So one process per processor is tried, and what differs is
how much each of them has to start. Plain: every step is computed again in the backward pass. `+lives`: only the walks to the end of a life are. `+norecompute`: all
activations stay in memory, a third to a half less work. An entry that does not fit is tried again with two processes fewer. All give the same numbers.
MPS belongs to the job script; the pilot notes whether it runs.

--choose DIR prints what the job script needs from the pilots of one partition: processes, recompute (pipeline.recompute: 0, 1 or 2), MPS (0 or 1).

The recommendation is the smallest number of processes within 5 % of the best throughput that leaves a tenth of the memory free. Stage seconds are upper
bounds: every stage up to its cap of epochs, in both rounds, with its looks at the tools left out. plan and submit.sh take them from pilot.json.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from p14_common import manifests
from p14_common.contracts import ContractError

from .. import pool, run
from ..hardware import cuda_ready
from . import config as settings

STAGES = ("synthetic", "observation", "proposal", "joint")
GROWN = "joint-last"  # the joint stage as it is in its last third, slowest and largest
PHASES = (*STAGES, GROWN, "forecast")
FREE = 0.9  # largest share of the memory of the card
HOW = {"": 1, "lives": 2, "norecompute": 0}  # what follows the + of an entry, as P14_RECOMPUTE
LEAST = 4  # processes, below which an entry is given up


class Enough(Exception):
    pass


class Clock:
    """Stands where a stage keeps its unfinished state, which is asked for after every epoch; here an epoch is one update."""

    def __init__(self, seconds, skip=2):
        self.seconds, self.skip, self.at = seconds, skip, []

    def load(self):
        return None

    def keep(self, content):
        import torch
        if cuda_ready():
            torch.cuda.synchronize()
        self.at.append(time.perf_counter())
        if len(self.at) > self.skip and self.at[-1] - self.at[self.skip - 1] > self.seconds:  # the first updates pay for the start of CUDA
            raise Enough

    def pace(self):
        n = len(self.at) - self.skip
        return (self.at[-1] - self.at[self.skip - 1]) / n if n > 0 else None


def paced(base, real):
    """A trainer whose epochs are single updates. grown: it works as in the last epoch of the stage, not as in the first."""
    class Paced(base):
        grown = False

        def lives(self, stage, epoch):
            return super().lives(stage, epoch // real)

        def scheduled(self, stage, plan, T, picked, rng, noise, epoch, epochs):
            return super().scheduled(stage, plan, T, picked, rng, noise, epochs - 1 if self.grown else 0, epochs)
    return Paced


def of_the_stage(first, last, particles):
    """Mean cost of an update of the joint stage from its cost with the first and the last number of particles. The number doubles after each third of the
    epochs until it is the last one (training.py), and the cost grows in proportion to it."""
    most = round(math.log2(particles["last"] / particles["first"]))
    return first + (last - first) * sum((2 ** min(k, most) - 1) / (2 ** most - 1) for k in range(3)) / 3 if most else max(first, last)


def first(paths, config):
    """(row that the pilot measures, all rows)."""
    rows = list({r.run_id: r for p in paths for r in manifests.read_rows(p)}.values())
    got = next((r for r in rows if r.candidate == config.main and r.stage == "synthetic"), None)
    if got is None:
        raise ContractError(f"no row of the main arm {config.main} in these lists")
    return got, rows


def ready(row, world, device, log):
    """The physical process and the reader of the split, from the store or fitted now."""
    from ..train import Stages
    from . import pipeline
    cfg = run.settings(world.v31, world.names["full"], device)
    return pipeline.upstream(run.scope_of(row.scope), cfg, row.seed, Stages(run.state() / "checkpoints", row.code), world.w.name, world.store, world.labels, world.w.records, world.w.links, log)


def wait_for(path, limit=1800):
    t = time.time()
    while not path.exists():
        if time.time() - t > limit:
            raise ContractError(f"{path.name} did not come")
        time.sleep(0.05)


def child(a, config):
    """One of the processes that share the card. It starts every stage together with the others."""
    import torch
    from p14_common import api
    from p14_common.replay import queries, visible_prefix

    from . import jobs, pipeline, training
    torch.set_num_threads(1)
    room, me = Path(a.room), a.child
    row, _ = first(a.manifest.split(","), config)
    world = jobs.World(config)
    up, s = ready(row, world, a.device, lambda m: None), config.arm(config.main)
    s, real = copy.deepcopy(s), s["losses"]["updates"]
    s["losses"]["updates"] = 1
    b, scope = pipeline.basis("pilot", s, up, row.seed, world.store, config.hardware), run.scope_of(row.scope)

    model = b.round.make()
    trainer = paced(training.Trainer, real)(model, b.tools, s, row.seed + me, device=a.device, recompute=pipeline.recompute(config.hardware, a.device), **b.round.about)
    out = dict(child=me, stages={}, recompute=trainer.recompute)

    def together(name):
        (room / f"{name}-{me}").touch()
        wait_for(room / f"{name}-go")
    for name in PHASES[:-1]:
        together(name)
        stage, trainer.grown = name.split("-")[0], name == GROWN
        clock = Clock(a.window)
        try:
            trainer.whole.requires_grad_(True)
            trainer.run(stage, b.round.train, (), 10 ** 6, clock)
        except Enough:
            pass
        t = time.perf_counter()
        look = None
        if name in ("observation", "joint"):
            model.eval()
            trainer.validate(list(b.round.train[:config.folds["monitor"]]), stage == "joint")
            look = time.perf_counter() - t
        out["stages"][name] = dict(updates=len(clock.at), seconds_per_update=clock.pace(), seconds_per_look=look)
    together("forecast")
    b.model, b.last = model.requires_grad_(False).eval(), "pilot"
    f = pipeline.assembled(s, config.main, b, scope, row.seed, {}, a.device).forecaster(world.store, draws=config.full["draws"], chunk=config.hardware["paths_per_chunk"])
    mine = [r for r in world.w.records if r.acquisition.asset == scope.predict[0]]
    own, asked, t, n = {r.event_id for r in mine}, queries(mine, scope.predict[0]), time.perf_counter(), 0
    link = [k for k in world.w.links if k.child in own]
    for q in asked:
        api.predict(visible_prefix(mine, link, q, None, world.w.registry), f, "natural", None)
        n += 1
        if time.perf_counter() - t > a.window:
            break
    out["forecast"] = dict(queries=n, of=len(asked), seconds_per_query=(time.perf_counter() - t) / n)
    if sys.platform.startswith("linux"):
        import resource
        out["host_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    if a.device.startswith("cuda"):
        out |= dict(peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20), reserved_mb=round(torch.cuda.max_memory_reserved() / 2 ** 20))
    manifests.write_atomic(room / f"done-{me}.json", json.dumps(out) + "\n")
    return 0


def own_room(where, mps):
    """A folder that nothing else has used. One job measures twice, without and with MPS, and a job that Slurm starts again keeps its number."""
    name, k = (os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")) + ("-mps" if mps else ""), 1
    while True:
        room = where / (name if k == 1 else f"{name}.{k}")
        try:
            room.mkdir(parents=True)
            return room
        except FileExistsError:
            k += 1


def measure(what, a, where, particles):
    """All numbers of one entry of --try, or why it failed. particles: first and last number of the joint stage."""
    n, _, how = what.partition("+")
    n, room = int(n), where / what.replace("+", "-")
    room.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", P14_RECOMPUTE=str(HOW[how]))
    base = [sys.executable, "-B", "-m", "wp12_research.v4.pilot", "--config", a.config, "--manifest", a.manifest, "--device", a.device, "--window", str(a.window), "--room", str(room), *(["--fixture"] if a.fixture else [])]
    logs = [open(room / f"log-{i}.txt", "w", encoding="utf-8") for i in range(n)]
    all_ = [subprocess.Popen([*base, "--child", str(i)], cwd=run.ROOT, env=env, stdout=f, stderr=subprocess.STDOUT) for i, f in enumerate(logs)]
    used, phase = {}, None
    while any(p.poll() is None for p in all_):
        for name in PHASES:
            if not (room / f"{name}-go").exists() and all((room / f"{name}-{i}").exists() for i in range(n)):
                (room / f"{name}-go").touch()
                phase = name
        v = pool.use_of_card() if a.device.startswith("cuda") and phase else None
        if v:
            used.setdefault(phase, []).append(v[1:])
        if any(p.poll() not in (None, 0) for p in all_):  # the others would wait for it for ever
            [p.terminate() for p in all_ if p.poll() is None]
        time.sleep(1)
    [f.close() for f in logs]
    codes = [p.returncode for p in all_]
    if any(codes):
        text = "\n".join((room / f"log-{i}.txt").read_text(encoding="utf-8", errors="replace")[-600:] for i, c in enumerate(codes) if c not in (0, -15, 1 if os.name == "nt" else 0))
        return dict(tried=what, workers=n, recompute=HOW[how], failed="out of memory" if "OutOfMemory" in text or "out of memory" in text or -9 in codes else text[-900:] or f"codes {codes}")
    got = [json.loads((room / f"done-{i}.json").read_text(encoding="utf-8")) for i in range(n)]
    mean = lambda v: sum(v) / len(v)
    stages = {s: dict(seconds_per_update=mean([g["stages"][s]["seconds_per_update"] for g in got]), updates_per_minute=sum(60 / g["stages"][s]["seconds_per_update"] for g in got),
                      seconds_per_look=mean([g["stages"][s]["seconds_per_look"] for g in got]) if got[0]["stages"][s]["seconds_per_look"] is not None else None) for s in PHASES[:-1]}
    last, joint = stages.pop(GROWN)["seconds_per_update"], stages["joint"]
    whole = of_the_stage(joint["seconds_per_update"], last, particles)
    joint.update(seconds_per_update=whole, updates_per_minute=n * 60 / whole, with_first_particles=joint["seconds_per_update"], with_last_particles=last)
    column = lambda s, j: [u[j] for u in used.get(s, ()) if u[j] is not None]
    return dict(tried=what, workers=n, recompute=HOW[how], stages=stages, forecast=dict(seconds_per_query=mean([g["forecast"]["seconds_per_query"] for g in got]), queries_per_minute=sum(60 / g["forecast"]["seconds_per_query"] for g in got)),
                host_mb_of_one=max((g["host_mb"] for g in got if "host_mb" in g), default=None), peak_mb_of_one=max((g.get("reserved_mb", 0) for g in got), default=0), card_mb=max((x for s in used for x in column(s, 1)), default=None), use={s: round(mean(column(s, 0)), 1) for s in used if column(s, 0)})


def seconds(m, config, queries_per_tool=40):
    """{stage: s of one row, at most}. Each stage up to its cap in the round with tools left out, with one look per epoch, and once more on all tools."""
    L, out, look = config.losses, {}, max(v["seconds_per_look"] or 0.0 for v in m["stages"].values())
    for s in STAGES:
        e = L["stages"][s]["epochs"]
        out[s] = round(e * (2 * L["updates"] * m["stages"][s]["seconds_per_update"] + (m["stages"][s]["seconds_per_look"] or look)))
    out["forecast"] = round(queries_per_tool * len(config.full["scenarios"]) * m["forecast"]["seconds_per_query"])
    return out


def fits(t, total_mb, host_mb=None):
    """Does this entry leave a tenth of the memory of the card and of the node free?"""
    return "failed" not in t and (total_mb is None or t["card_mb"] is None or t["card_mb"] <= FREE * total_mb) and (host_mb is None or t.get("host_mb_of_one") is None or t["workers"] * t["host_mb_of_one"] <= FREE * host_mb)


def smaller(t, total_mb, host_mb=None):
    """What to try after an entry that did not fit: the same with two processes fewer. None where it did fit, failed for another reason or is small already."""
    n, _, how = t["tried"].partition("+")
    if fits(t, total_mb, host_mb) or t.get("failed", "out of memory") != "out of memory" or int(n) - 2 < LEAST:
        return None
    return f"{int(n) - 2}" + (f"+{how}" if how else "")


def recommend(tried, config, total_mb, host_mb=None):
    """The entry to use, and all of them by the seconds that a card needs for one arm on one split."""
    good = [dict(t, card_seconds_per_arm=sum(seconds(t, config).values()) / t["workers"]) for t in tried if fits(t, total_mb, host_mb)]
    if not good:
        raise ContractError("nothing that was tried fits on this card")
    best = min(t["card_seconds_per_arm"] for t in good)
    return min((t for t in good if t["card_seconds_per_arm"] <= 1.05 * best), key=lambda t: (t["workers"], t["card_seconds_per_arm"])), {t["tried"]: round(t["card_seconds_per_arm"]) for t in good}


def choose(where):
    """What submit.sh asks for: "WORKERS RECOMPUTE MPS". Processes that share a card under MPS also share its faults, so MPS has to be 5 % faster."""
    got = {k: json.loads((Path(where) / f"{n}.json").read_text(encoding="utf-8")) for k, n in ((0, "pilot"), (1, "pilot-mps")) if (Path(where) / f"{n}.json").exists()}
    if not got:
        raise ContractError(f"no pilot in {where}: run the pilot on this partition first")
    cost = {k: min(v["card_seconds_per_arm"].values()) for k, v in got.items()}
    k = 1 if 1 in cost and (0 not in cost or cost[1] < 0.95 * cost[0]) else 0
    return f"{got[k]['workers']} {int(got[k]['recompute'])} {k}"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--choose"]:
        print(choose(argv[1]))
        return 0
    p = argparse.ArgumentParser(prog="wp12_research.v4.pilot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--try", nargs="+", dest="tried", default=["10", "10+lives", "10+norecompute"], metavar="N[+lives|+norecompute]")
    p.add_argument("--window", type=float, default=60.0, help="s per stage")
    p.add_argument("--minutes", type=float, help="start no further entry after this time")
    p.add_argument("--out", help="default: $P14_STATE/v4/pilot")
    p.add_argument("--fixture", action="store_true", help="made-up tools and small settings: does the pilot itself work?")
    p.add_argument("--room", help=argparse.SUPPRESS)
    p.add_argument("--child", type=int, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if wrong := [t for t in a.tried if t.partition("+")[2] not in HOW or not t.partition("+")[0].isdigit()]:
        p.error(f"not an entry of --try: {', '.join(wrong)}")
    import torch
    config, start = settings.read(a.config), time.time()
    config = settings.fixture(config) if a.fixture else config
    if a.device.startswith("cuda") and not cuda_ready():
        raise SystemExit("CUDA is not available; the pilot measures a GPU")
    if a.child is not None:
        return child(a, config)
    from . import jobs
    where = Path(a.out) if a.out else run.state() / "v4" / "pilot"
    room = own_room(where, bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")))
    row, _ = first(a.manifest.split(","), config)
    print(f"split {row.scope['predict'][0][1]}: physical process and reader first", flush=True)
    t = time.time()
    ready(row, jobs.World(config), a.device, lambda m: print("   ", m, flush=True))
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()
    about = dict(run.hardware(a.device), upstream_seconds=round(time.time() - t), mps=bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY")), row=row.run_id, code=manifests.code_state(run.ROOT), window=a.window)
    total, tried = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20) if a.device.startswith("cuda") else None, []
    host = int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ["SLURM_CPUS_PER_TASK"]) if {"SLURM_MEM_PER_CPU", "SLURM_CPUS_PER_TASK"} <= set(os.environ) else None  # MB of the job
    left = list(dict.fromkeys(a.tried))
    while left:
        what = left.pop(0)
        if a.minutes and time.time() - start > 60 * a.minutes:
            print(f"{what} and what follows were not tried: the time is up", flush=True)
            break
        tried.append(measure(what, a, room, config.losses["particles"]))
        print(json.dumps(tried[-1], indent=1), flush=True)
        less = smaller(tried[-1], total, host)
        if less and less not in left and all(t["tried"] != less for t in tried):
            left.insert(0, less)
        manifests.write_atomic(room / "tried.json", json.dumps(dict(about, tried=tried), indent=1) + "\n")
    best, order = recommend(tried, config, total, host)
    out = dict(about, card=about.get("gpu"), total_mb=total, host_mb=host, tried=tried, card_seconds_per_arm=order, workers=best["workers"], recompute=best["recompute"], stage_seconds=seconds(best, config))
    manifests.write_atomic(room / "pilot.json", json.dumps(out, indent=1) + "\n")
    manifests.write_atomic(where / f"pilot{'-mps' if about['mps'] else ''}.json", json.dumps(out, indent=1) + "\n")
    print(f"recommended: {best['tried']} processes on one {about.get('gpu', 'processor')}; {where}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
