"""Work through job lists with several processes on one node: one pool per GPU, or one per CPU node.

    python -B -m wp12_research.pool --work CONFIG=LIST[,LIST] [--work CONFIG=LIST ...] --kind gpu --workers 8 [--hours 23.5]

The kernels of these models are small and there are thousands of them per update, so one process leaves most of a V100 idle. The pool runs
several rows at a time on one card, each in a process of its own with one CPU thread. The processes stay alive from row to row: the import of
torch and the start of CUDA are paid once.

Every worker takes the ready row of the earliest wave and block, and there the one with the longest chain of rows behind it. A row is ready when the rows it names are finished; a claim keeps
two workers, on this node or another, from doing the same. Any number of pools may work on the same lists. A row that does not
fit beside the others begins again with every step recomputed in the backward pass: the same numbers for a fraction of the memory. If that is still too much it goes
back, and its place stays empty for half an hour. A row that a broken card or disk stopped goes back too. Ten minutes before the end of the job
(SLURM_JOB_END_TIME, or --hours) stages in training store their state and rows stop; the next pool goes on from there.

--until CONFIG=LIST[,LIST]: these rows are what the pool is for, the others of --work fill the places that they leave empty. When nothing of them is open any more the
others store their state as at the end of the time, and the pool ends. So a first wave with few rows still fills its cards, and its tables do not wait.

Exit code 76: the card failed in every place, again and again. That is a fault of the node, and the job script treats it as one.

Results go to $P14_STATE/pools/<job>/: one log per worker, gpu.csv with the use of the card every 30 s, summary.json.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from p14_common import manifests

from . import claims
from .hardware import cuda_ready, of_the_node

ROOT = Path(__file__).resolve().parents[1]
MARGIN = 600.0  # s before the end of the job
MEMORY = 75  # exit code of a worker that ran out of GPU memory
BROKEN = 76  # and of one whose card or disk failed
FRESH = 30.0  # s that a status read from disk is believed
AGAIN = 1800.0  # s that the place of a row without room stays empty; a worker that lived longer than this did not fail at its start
LOOK = 120.0  # s between two looks at the rows of --until


class Source:
    """One configuration with its lists, of V3.1 or V4."""

    def __init__(self, text):
        from . import run
        self.config, _, paths = text.partition("=")
        self.rows = [r for p in paths.split(",") for r in manifests.read_rows(p)]
        self.v4 = "/v4/" in Path(self.config).resolve().as_posix()
        self.world = None
        if self.v4:
            from .v4 import config, jobs
            self.settings = config.read(self.config)
            self.heavy = jobs.needs_gpu
        else:
            self.settings, (self.names, _) = run.read_config(self.config), run.beside(self.config)
            self.heavy = lambda r: run.needs_gpu(r, self.settings, self.names)

    def execute(self, row, device, log):
        from . import run
        if not self.v4:
            return run.execute(row, self.settings, self.names, device if self.heavy(row) else "cpu", "resume", log, wait=False)
        from .v4 import jobs
        self.world = self.world or jobs.World(self.settings)
        return jobs.execute(row, self.world, device, log, wait=False)


class Board:
    """What is finished, what is ready. Finished rows are remembered. Of the others only those are read, at most twice a minute, whose rows before are
    all finished: with ten thousand rows and dozens of workers the shared file system would otherwise do little else."""

    def __init__(self, sources, kind, root, only=()):
        from .v4.jobs import ranks
        self.root, seen, every = root, {}, [(s, r) for s in sources for r in s.rows]
        first = ranks([r for _, r in every])
        for s, r in every:
            seen.setdefault(r.run_id, (s, r))
        self.known, self.needs = {r.run_id for _, r in every}, {r.run_id: tuple(r.depends_on) for _, r in every}
        self.rows = sorted(((s, r) for s, r in seen.values() if (kind == "any" or s.heavy(r) == (kind == "gpu")) and (not only or r.stage in only)), key=lambda v: first[v[1].run_id])
        # wave after wave, block after block; what is later only fills places that the earlier leaves idle. Stable: the order of the lists decides between equals
        self.cache, self.avoid, self.given_up, self.now = {}, {}, set(), {}

    def status(self, k):
        """The status of a row, or LOST if something it stands on, however far back, has failed."""
        at, v = self.cache.get(k, (0.0, None))
        if v == "SUCCEEDED":
            return v
        if k not in self.now:
            before = {self.status(d) for d in self.needs.get(k, ())}
            if k in self.given_up:
                v = "FAILED"
            elif before & {"FAILED", "BLOCKED", "LOST"}:
                v = "LOST"
            elif before - {"SUCCEEDED"}:
                v = "PLANNED"  # it cannot have begun
            elif time.time() - at > FRESH:
                v = manifests.get_status(self.root / k)["status"]
                self.cache[k] = time.time(), v
            self.now[k] = v
        return self.now[k]

    def held(self, k):
        try:
            return time.time() - (self.root / k / "lock").stat().st_mtime < claims.STALE
        except OSError:
            return False

    def next(self):
        """(a ready row or None, how many rows may still become ready)."""
        waiting, self.now = 0, {}
        for s, r in self.rows:
            k = r.run_id
            if self.status(k) in ("SUCCEEDED", "BLOCKED", "FAILED", "LOST"):
                continue  # nothing comes of a lost one until somebody has looked at the row that failed
            if any(self.status(d) != "SUCCEEDED" for d in r.depends_on) or self.avoid.get(k, 0) > time.time() or self.held(k):
                waiting += 1
                continue
            return (s, r), waiting + 1
        return None, waiting


def obey(path):
    """Ends the time of this process as soon as the pool says that what it is for is done: a stage in training then stores its state."""
    while not path.exists():
        time.sleep(10)
    claims.deadline(time.time())


def execute(source, row, device, say):
    """One row. Where the activations do not fit beside the other processes it begins again with every step recomputed; the numbers are the same (pipeline.recompute)."""
    import torch
    how = os.environ.get("P14_RECOMPUTE", "1")
    try:
        try:
            return source.execute(row, device, say)
        except torch.cuda.OutOfMemoryError:
            if how == "1":
                raise
        say("no room for the activations beside the others: once more with every step recomputed")
        torch.cuda.empty_cache()
        os.environ["P14_RECOMPUTE"] = "1"
        return source.execute(row, device, say)
    finally:
        os.environ["P14_RECOMPUTE"] = how


def worker(args):
    """The loop of one process. Exit codes: 0 nothing left or time up, 75 out of GPU memory, others are defects."""
    import torch
    torch.set_num_threads(args.threads)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    say = lambda m: print(time.strftime("%d %b %H:%M:%S"), m, flush=True)
    if args.end:
        claims.deadline(args.end)
    if args.until:
        threading.Thread(target=obey, args=(Path(args.child).with_name("over"),), daemon=True).start()
    from .run import state
    device = "cuda" if args.kind != "cpu" else "cpu"
    if device == "cuda" and not cuda_ready():
        raise SystemExit("CUDA is not available; there is no fallback to the processor")
    board, idle, done, busy = Board([Source(w) for w in args.work], args.kind, state() / "runs", args.only), None, [], 0.0
    while not claims.deadline() or time.time() < claims.deadline():
        got, left = board.next()
        if got is None:
            if not left:
                break
            idle = idle or time.time()
            if time.time() - idle > 60 * args.idle:
                say(f"nothing was ready for {args.idle} min ({left} rows wait for others); this place is given back")
                break
            time.sleep(15)
            continue
        (source, row), idle, t = got, None, time.time()
        k = row.run_id
        say(f"{k} {row.stage} {row.candidate} {row.scope['predict'][0][1] if row.scope['predict'] else ''} seed {row.seed} {row.scenario}")
        try:
            out = execute(source, row, device, lambda m: say(f"    {m}"))
            say(f"{k} {out} after {time.time() - t:.0f} s")
            board.cache[k] = time.time(), "SUCCEEDED"
            if out != "finished before":  # by another worker, since this one last looked
                done.append(dict(row=k, stage=row.stage, arm=row.candidate, seconds=round(time.time() - t, 1), ended=round(time.time(), 1)))
        except claims.Busy as e:
            board.avoid[k] = time.time() + 60
            say(f"{k} waits: {str(e)[:160]}")
        except claims.Later as e:
            say(f"{k} {e}")
            break
        except torch.cuda.OutOfMemoryError:
            say(f"{k} needs more memory than is left on the card")
            sys.exit(MEMORY)
        except Exception as e:
            if of_the_node(e):
                say(f"{k} goes back: {type(e).__name__}: {e}")
                sys.exit(BROKEN)  # a new process may find the card well again; after three of them the pool goes on without this place
            board.given_up.add(k)
            say(f"{k} FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
            done.append(dict(row=k, stage=row.stage, arm=row.candidate, seconds=round(time.time() - t, 1), ended=round(time.time(), 1), failed=str(e)[:300]))
        finally:
            busy += time.time() - t
            manifests.write_atomic(Path(args.child), json.dumps(dict(done=done, busy_seconds=round(busy, 1))) + "\n")
            if device == "cuda":
                torch.cuda.empty_cache()
    return 0


def use_of_card():
    """[time, use in %, memory in MB, power in W] of the visible card, or None."""
    try:
        card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        out = subprocess.run(["nvidia-smi", "-i", card, "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return [round(time.time()), *(float(v) if v.strip().replace(".", "", 1).isdigit() else None for v in out.stdout.strip().splitlines()[0].split(","))] if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def pool(args, argv):
    from .run import state
    me = claims.myself()
    where = state() / "pools" / (args.name or me["job"] or time.strftime("%Y%m%d-%H%M%S") + f"-{me['pid']}")
    where.mkdir(parents=True, exist_ok=True)
    ends = [float(v) - MARGIN for v in [os.environ.get("SLURM_JOB_END_TIME")] if v] + ([time.time() + 3600 * args.hours] if args.hours else [])
    end, start = min(ends) if ends else None, time.time()
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    alive, want, lives, use, tries, born, later = {}, args.workers, 0, [], {}, {}, {}
    goal, over, looked = (Board([Source(w) for w in args.until], args.kind, state() / "runs", args.only) if args.until else None), where / "over", time.time()
    over.unlink(missing_ok=True)  # of a job that Slurm started again under its old number

    def begin(i):
        nonlocal lives
        lives += 1
        log = open(where / f"worker-{i}.txt", "a", encoding="utf-8")
        command = [sys.executable, "-B", "-m", "wp12_research.pool", *argv, "--child", str(where / f"done-{i}-{lives}.json"), *(["--end", str(end)] if end else [])]
        alive[i], born[i] = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), time.time()

    def stop(*_):
        later.clear()
        for p in alive.values():
            p.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for i in range(want):
        begin(i)
        time.sleep(args.stagger)
    print(f"{want} workers, logs in {where}, end {time.strftime('%d %b %H:%M', time.localtime(end)) if end else 'when nothing is left'}", flush=True)
    codes, last, lost = [], 0.0, set()
    while alive:
        time.sleep(2)
        if goal and not over.exists() and time.time() - looked > LOOK:
            looked = time.time()
            if goal.next() == (None, 0):
                over.touch()
                later.clear()
                print("what this pool is for is done; what fills the places stores its state", flush=True)
        for i in [i for i, t in later.items() if time.time() > t]:
            del later[i]
            if end is None or time.time() < end:
                begin(i)
        if args.kind != "cpu" and time.time() - last > 30:
            last, v = time.time(), use_of_card()
            if v:
                use.append(v)
                with open(where / "gpu.csv", "a", encoding="utf-8") as f:
                    f.write(",".join("" if x is None else str(x) for x in v) + "\n")
        for i, p in list(alive.items()):
            code = p.poll()
            if code is None:
                continue
            del alive[i]
            codes.append(code)
            if time.time() - born[i] > AGAIN:
                tries.pop(i, None)
            if code == MEMORY and len(alive) > 0:
                later[i] = time.time() + AGAIN
                print(f"worker {i} ran out of memory; the pool goes on with {len(alive)}, and with this place again in {AGAIN / 60:.0f} min", flush=True)
            elif code not in (0, 143, -15) and tries.get(i, 0) < 3 and (end is None or time.time() < end):
                tries[i] = tries.get(i, 0) + 1
                print(f"worker {i} ended with code {code}; started again", flush=True)
                begin(i)
            elif code == BROKEN:
                lost.add(i)
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(where.glob("done-*.json"))]
    done, hours = sorted((d for p in parts for d in p["done"]), key=lambda d: d["ended"]), (time.time() - start) / 3600
    mean = lambda j: round(sum(u[j] for u in use if u[j] is not None) / max(1, sum(u[j] is not None for u in use)), 1) if use else None
    body = dict(me, workers=args.workers, short_of_memory=codes.count(MEMORY), kind=args.kind, hours=round(hours, 3), rows=len(done), failed=[d for d in done if "failed" in d],
                filled=round(sum(p["busy_seconds"] for p in parts) / max(1.0, 3600 * hours * args.workers), 3), gpu_use=mean(1), gpu_memory_mb=mean(2), gpu_power_w=mean(3),
                gpu_memory_peak_mb=max((u[2] for u in use if u[2] is not None), default=None), codes=codes, done=done, work=args.work)
    manifests.write_atomic(where / "summary.json", json.dumps(body, indent=1) + "\n")
    print(json.dumps({k: v for k, v in body.items() if k not in ("done", "work")}, indent=1), flush=True)
    if lost == set(range(want)):
        print("the card failed in every place, again and again", flush=True)
        return BROKEN
    return 1 if body["failed"] or any(c not in (0, 143, -15, MEMORY) for c in codes) else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="wp12_research.pool", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", action="append", required=True, metavar="CONFIG=LIST[,LIST]")
    p.add_argument("--until", action="append", default=[], metavar="CONFIG=LIST[,LIST]", help="end when nothing of these rows is open; the others of --work fill the places")
    p.add_argument("--kind", choices=("gpu", "cpu", "any"), required=True, help="which rows this pool takes")
    p.add_argument("--only", nargs="+", default=(), metavar="STAGE", help="take rows of these stages alone, and wait for no others")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--threads", type=int, default=1, help="CPU threads of one worker")
    p.add_argument("--hours", type=float, help="stop after this time; the end of the Slurm job is known without it")
    p.add_argument("--idle", type=float, default=15.0, help="minutes after which a worker without a ready row ends")
    p.add_argument("--stagger", type=float, default=2.0, help="s between the starts of two workers")
    p.add_argument("--name", help="folder under $P14_STATE/pools")
    p.add_argument("--child", help=argparse.SUPPRESS)
    p.add_argument("--end", type=float, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    return worker(a) if a.child else pool(a, argv)


if __name__ == "__main__":
    sys.exit(main())
