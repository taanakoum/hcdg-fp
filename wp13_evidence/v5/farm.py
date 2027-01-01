"""Many fits on few GPUs.

One supervisor per GPU reads the data once and starts a process per fit, as many at a time as memory and cores allow. Supervisors on several nodes share one list
through a folder: a claim is a directory, which only one of them can create. A fit is ready when everything it needs has succeeded, so there are no stages to wait
for, and the longest chain goes first.

    <campaign>/farm/done/<run>          finished, whatever finished it
    <campaign>/farm/claims/<run>/       somebody works on it; `beat` is touched every minute
    <campaign>/farm/failed/<run>/       one file per failure, with its reason
    <campaign>/farm/logs/<run>.log      what the process printed
    <campaign>/farm/usage-<name>.csv    GPU and memory over time

A claim without a beat for ten minutes is taken over: its node is gone. Lack of GPU memory doubles the reservation of a fit, a broken device or a killed process
is tried again, and every other failure stops this fit and what depends on it, never the rest. Near the end of the job nothing new is claimed and the running fits
save themselves after their epoch; the next supervisor goes on from there. The scores are not computed here: outcomes are opened by another process.

A GPU is full when its memory is promised, when the measured shares of its fits add up to the whole card, or when every core has a process. A fit whose kind was never
measured counts by the size of its network. One farm can have several lists: what the first leaves free goes to the next.

A GPU that fails under two attempts is not asked a third time: the farm leaves, and its job decides whether the node is broken (`jobs/research/b/v5/farm.sbatch`). Otherwise a broken
node would take one fit after the other from the list and spoil it. What failed on a node that is known to be broken counts for no fit.
"""

import csv
import faulthandler
import json
import multiprocessing
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .. import common

BEAT, STALE = 60.0, 600.0
AGAIN = dict(oom=2, device=2, killed=2, code=0, unsupported=0)  # how often a fit is tried again after a failure of this kind; unsupported: the data have no answer, which is no fault
APART = ("seal", "score", "between")  # never run by a farm
ON_CPU = ("labels",)
KINDS = (("oom", r"out of memory|OutOfMemory"), ("code", r"device-side assert"),  # an index out of range, the same on every node
         ("device", r"CUDA error|cuDNN|CUBLAS|NVML|AcceleratorError|No CUDA GPUs|unknown error"))
SHOCKS, WITHIN = 2, 1800.0  # failures of the device within so many seconds after which a farm leaves its GPU
SICK = 9  # exit code of such a farm


def kind_of(reason):
    """Class of a failure from its message"""
    return next((k for k, pattern in KINDS if re.search(pattern, reason or "", re.I)), "code")


def node_of(owner):
    """Short name of the node, from the name of a supervisor"""
    return owner.rsplit("-", 1)[0].split(".")[0]


class Board:
    """The shared folder. bad: folder with one file per node that is known to be broken"""

    def __init__(self, folder, name=None, stale=STALE, bad=None):
        self.folder, self.stale, self.bad = Path(folder), stale, bad or os.environ.get("P14_BAD_NODES")
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        for k in ("done", "claims", "failed", "logs", "left", "clock"):
            (self.folder / k).mkdir(parents=True, exist_ok=True)

    def now(self):
        """Time of the file system, not of this node: beats of other nodes are compared with it"""
        p = self.folder / "clock" / self.name
        p.write_text("", encoding="utf-8")
        return p.stat().st_mtime

    def done(self):
        return set(os.listdir(self.folder / "done"))

    def finish(self, run):
        (self.folder / "done" / run).touch()

    def claimed(self):
        return set(os.listdir(self.folder / "claims"))

    def claim(self, run, **about):
        """True if the fit is ours now"""
        p = self.folder / "claims" / run
        try:
            p.mkdir()
        except FileExistsError:
            return self._abandoned(p) and self.claim(run, **about)
        (p / "beat").touch()
        common.write(p / "owner.json", json.dumps(dict(owner=self.name, **about)))
        if (self.folder / "done" / run).exists():  # finished between the look at the list and the claim
            self.release(run)
            return False
        return True

    def _abandoned(self, p):
        """Moves a claim without a beat out of the way. Only one of several supervisors can move it."""
        try:
            last = max(q.stat().st_mtime for q in [p, *p.glob("beat")])
        except FileNotFoundError:
            return False  # released a moment ago; the next round finds it free
        if self.now() - last < self.stale:
            return False
        try:
            p.rename(self.folder / "left" / f"{p.name}-{self.name}-{time.time_ns()}")
        except OSError:
            return False
        return True

    def owner(self, run):
        try:
            return json.loads((self.folder / "claims" / run / "owner.json").read_text(encoding="utf-8"))["owner"]
        except (OSError, ValueError):
            return None

    def beat(self, run):
        """False if the claim is no longer ours: another supervisor took this node for dead, and the fit has to stop here"""
        if self.owner(run) != self.name:
            return False
        (self.folder / "claims" / run / "beat").touch()
        return True

    def release(self, run):
        if self.owner(run) in (self.name, None):
            shutil.rmtree(self.folder / "claims" / run, ignore_errors=True)

    def fail(self, run, kind, reason):
        p = self.folder / "failed" / run
        p.mkdir(exist_ok=True)
        common.write(p / f"{time.time_ns()}.json", json.dumps(dict(kind=kind, reason=(reason or "")[-2000:], owner=self.name, at=time.time())))

    def failures(self):
        """{run: Counter of kinds}. A device that failed on a broken node says nothing about the fit."""
        out, bad = {}, set(os.listdir(self.bad)) if self.bad and os.path.isdir(self.bad) else set()
        for p in (self.folder / "failed").iterdir():
            said = [json.loads(q.read_text(encoding="utf-8")) for q in p.glob("*.json")]
            out[p.name] = Counter(f["kind"] for f in said if f["kind"] != "device" or node_of(f.get("owner", "")) not in bad)
        return out

    def forgive(self, runs=None):
        """The failures are kept, but no longer count: somebody has removed the reason"""
        n = 0
        for p in list((self.folder / "failed").iterdir()):
            if runs is None or p.name in runs:
                p.rename(self.folder / "left" / f"failed-{p.name}-{time.time_ns()}")
                n += 1
        return n

    def reconcile(self, rows, root):
        """The status file of a fit decides; the folder `done` only makes it quick to ask. Returns the number of finished fits."""
        have, n = self.done(), 0
        for r in rows:
            if r.run_id not in have and common.manifests.get_status(Path(root) / r.output)["status"] == "SUCCEEDED":
                self.finish(r.run_id)
            n += r.run_id in have or (self.folder / "done" / r.run_id).exists()
        return n


def paths(rows, weight):
    """{run: length of the longest chain that starts with it}. rows come after what they need."""
    after, out = defaultdict(list), {}
    for r in rows:
        for d in r.depends_on:
            after[d].append(r.run_id)
    for r in reversed(rows):
        out[r.run_id] = weight(r) + max((out[a] for a in after[r.run_id]), default=0.0)
    return out


def hopeless(failures):
    return any(n > AGAIN[k] for k, n in failures.items())


class Boards:
    """Several lists as one: every fit has its own shared folder. parts [(rows, Board)]"""

    def __init__(self, parts):
        self.parts, self.name, self.folder = [b for _, b in parts], parts[0][1].name, parts[0][1].folder
        self.of = {r.run_id: b for rows, b in parts for r in rows}
        if len(self.of) != sum(len(rows) for rows, _ in parts):
            raise ValueError("two lists have the same fit")

    def done(self):
        return set().union(*(b.done() for b in self.parts))

    def claimed(self):
        return set().union(*(b.claimed() for b in self.parts))

    def failures(self):
        return {k: v for b in self.parts for k, v in b.failures().items()}

    def claim(self, run, **about):
        return self.of[run].claim(run, **about)

    def beat(self, run):
        return self.of[run].beat(run)

    def release(self, run):
        self.of[run].release(run)

    def finish(self, run):
        self.of[run].finish(run)

    def fail(self, run, kind, reason):
        self.of[run].fail(run, kind, reason)


@dataclass(frozen=True)
class Load:
    """What a fit takes of a GPU, as measured. kind: fits of the same kind take the same"""
    kind: str
    gigabytes: float | None = None
    share: float | None = None  # of the computing: 1/4 if four of its kind serve the card best
    slow: float = 1.0  # how much longer it takes among as many as fit than alone


class Supervisor:
    """start(row, gigabytes) -> (object with `alive()`, `stop()`, and after the end `outcome()`: (`finished`, `left`, or a kind of failure; reason), function that asks it
    to save itself and leave)"""

    def __init__(self, rows, about, board, start, workers=4, memory=40.0, reserve=None, seconds=None, deadline=None, margin=900.0, grace=240.0, idle=900.0, patience=600.0, clock=time.time, sleep=time.sleep,
                 poll=2.0, cpu_slots=1, log=print, usage=None, load=None, sound=None):
        """memory: GB of the GPU that may be promised. workers: most fits at a time. seconds(row) -> expected duration alone or None. deadline: time at which this job ends.
        load(row) -> Load or None, if nothing like it was measured. sound() -> False if the GPU answers no more; asked after a failure of the device and when nothing moves."""
        self.rows = [r for r in rows if r.stage not in APART]
        self.about, self.board, self.start = about, board, start
        self.workers, self.memory, self.reserve, self.seconds = workers, memory, dict(small=3.0, base=5.0, large=10.0, cpu=0.0) | dict(reserve or {}), seconds or (lambda r: None)
        self.deadline, self.margin, self.grace, self.idle, self.patience = deadline, margin, grace, idle, patience
        self.clock, self.sleep, self.poll, self.cpu_slots, self.log, self.usage = clock, sleep, poll, cpu_slots, log, usage
        self.load, self.sound, self.least, self.shocks, self.silent, self.sick = load or (lambda r: None), sound, {}, [], 0, False
        self.asked = 0  # failures of the device that were looked into
        self.leaving, self.running, self.count = False, {}, Counter()
        length = paths(self.rows, lambda r: self.seconds(r) or 1.0)
        self.order = sorted(self.rows, key=lambda r: (about[r.run_id].get("list", 0), about[r.run_id]["wave"], about[r.run_id]["tier"], -length[r.run_id], r.run_id))
        self.known = {r.run_id for r in self.rows}
        self.failed, self.finished, self.looked, self.beaten, self.blocked = {}, set(), -1e18, -1e18, None  # blocked: (first fit without room, since when)

    def leave(self, *_):
        """Called by a signal shortly before the job ends"""
        if not self.leaving:
            self.leaving, self.left_at = True, self.clock()
            for h in self.running.values():
                h["leave"]()

    def size(self, row):
        k = self.about[row.run_id]["size"]
        return "cpu" if row.stage in ON_CPU or k == "cpu" else k

    def gigabytes(self, row):
        """What its kind was seen to need, else the reservation of its size. A fit that ran out of memory gets twice as much the next time, at most the whole GPU, and the others of its
        kind no longer try with less."""
        if self.size(row) == "cpu":
            return self.reserve["cpu"]
        ooms, load = self.failed.get(row.run_id, {}).get("oom", 0), self.load(row)
        known = load is not None and load.gigabytes is not None
        return min(max((load.gigabytes if known else self.reserve[self.size(row)]) * 2 ** ooms, self.least.get(load.kind, 0.0) if load is not None else 0.0), self.memory)

    def share(self, row):
        load = None if self.size(row) == "cpu" else self.load(row)
        return 0.0 if load is None or load.share is None else load.share

    def look(self):
        self.finished, self.failed, self.looked = self.board.done(), self.board.failures(), self.clock()

    def ready(self):
        claimed = self.board.claimed() - set(self.running)
        for r in self.order:
            i = r.run_id
            if i in self.finished or i in self.running or hopeless(self.failed.get(i, {})) or any(d in self.known and d not in self.finished for d in r.depends_on):
                continue
            yield r, i in claimed

    def fill(self):
        """Starts what fits. True if there is work that somebody can do, now or later"""
        some, first, now = False, None, self.clock()
        for r, taken in self.ready():
            if self.leaving or self.deadline is not None and now + self.margin > self.deadline:
                return True
            some = True
            cpu = self.size(r) == "cpu"
            used = [self.size(h["row"]) == "cpu" for h in self.running.values()]
            if cpu and sum(used) >= self.cpu_slots or not cpu and len(used) - sum(used) >= self.workers:
                if len(used) >= self.workers + self.cpu_slots:
                    return True
                continue
            need, share = self.gigabytes(r), self.share(r)
            if need > self.memory - sum(h["gb"] for h in self.running.values()) or share + sum(h["share"] for h in self.running.values()) > 1 + 1e-6:
                if first is None and not taken:
                    first = r.run_id
                    if self.blocked is None or self.blocked[0] != first:
                        self.blocked = first, now
                    if now - self.blocked[1] > self.patience:  # it has waited long enough: nothing smaller goes first any more
                        return True
                continue
            load, wait = self.load(r), self.seconds(r)
            if self.deadline is not None and wait is not None and r.stage not in RESUMED and now + wait * (load.slow if load is not None else 1.0) > self.deadline - self.grace:
                continue  # it could not go on from where it stopped
            if not self.board.claim(r.run_id, job=os.environ.get("SLURM_JOB_ID"), gb=need):
                continue
            if self.blocked is not None and self.blocked[0] == r.run_id:
                self.blocked = None
            handle, leave = self.start(r, need)
            self.running[r.run_id] = dict(row=r, handle=handle, leave=leave, gb=need, share=share, since=now)
            self.log(f"{time.strftime('%H:%M:%S')} start {r.stage} {r.run_id} {r.candidate} wave {self.about[r.run_id]['wave']} {need:g} GB, {len(self.running)} running, "
                     f"{sum(h['gb'] for h in self.running.values()):.0f} GB and {sum(h['share'] for h in self.running.values()):.0%} promised")
        return some

    def reap(self):
        ended = [i for i, h in self.running.items() if not h["handle"].alive()]
        for i in ended:
            h = self.running.pop(i)
            what, reason = h["handle"].outcome()
            self.count[what] += 1
            if what == "finished":
                self.board.finish(i)
                self.finished.add(i)
            elif what != "left":
                self.board.fail(i, what, reason)
                self.failed = self.board.failures()
                if what == "oom" and (load := self.load(h["row"])) is not None:
                    self.least[load.kind] = max(self.least.get(load.kind, 0.0), min(2 * h["gb"], self.memory))
                if what == "device":
                    self.shocks.append(self.clock())
            self.board.release(i)
            last = (reason or "").strip().splitlines()[-1][:160] if reason and what not in ("finished", "left") else ""
            self.log(f"{time.strftime('%H:%M:%S')} {what} {h['row'].stage} {i} after {self.clock() - h['since']:.0f} s {last}")
        return bool(ended)

    def doubt(self):
        """Is it the GPU? Then everything that runs here is asked to save itself, and nothing new begins."""
        new = len(self.shocks) > self.asked
        self.asked = len(self.shocks)
        if self.sick or self.leaving or not new and self.silent < 30:  # half an hour without any computing, or without an answer of nvidia-smi
            return
        self.silent = 0
        if sum(self.clock() - t < WITHIN for t in self.shocks) >= SHOCKS or self.sound is not None and not self.sound():
            self.sick = True
            self.log(f"{time.strftime('%H:%M:%S')} the GPU of {socket.gethostname()} failed under its fits: this farm leaves it")
            self.leave()

    def beat(self):
        self.beaten = self.clock()
        for i, h in list(self.running.items()):
            if not self.board.beat(i):
                self.log(f"{i} was taken over by another node: stopped here")
                h["handle"].stop()
                self.running.pop(i)
                self.count["lost"] += 1

    def run(self):
        """Until everything is finished, nothing more can be done, or the job ends"""
        self.look()
        quiet = None
        while True:
            now = self.clock()
            if self.deadline is not None and now > self.deadline - self.grace:
                self.leave()
            ended = self.reap()
            self.doubt()
            if ended or now - self.looked > (15 if self.running else 5) * self.poll:
                self.look()
            if now - self.beaten > BEAT:
                self.beat()
                if self.usage:
                    gpu = any(self.size(h["row"]) != "cpu" for h in self.running.values())
                    self.silent = self.silent + 1 if self.usage(self.running) == 0 and gpu else 0
            if self.leaving:
                if not self.running:
                    break
                if now - self.left_at > self.grace:
                    for h in self.running.values():
                        h["handle"].stop()
                    for i in list(self.running):
                        self.board.release(i)
                        self.running.pop(i)
                        self.count["stopped"] += 1
                    break
            else:
                some = self.fill()
                if not self.running:
                    others = self.board.claimed()
                    if self.deadline is not None and now + self.margin > self.deadline or not some and not others:
                        break  # nothing left, or no time for it
                    quiet = quiet or now
                    if now - quiet > self.idle:
                        self.log(f"idle for {self.idle:g} s while other nodes work: this GPU is given back")
                        break
                else:
                    quiet = None
            self.sleep(self.poll)
        return dict(self.count)


# processes

RESUMED = ("pretrain", "ssl", "teacher", "task", "utility", "warm", "route", "domain", "joint", "train", "gain", "top", "adapt")  # they save themselves after an epoch


def _child(run, index, log, leave, gigabytes):
    """Body of a process: one fit. Its exit code says how it ended; the reason is the end of its log."""
    out = open(log, "a", buffering=1, encoding="utf-8")
    os.dup2(out.fileno(), 1), os.dup2(out.fileno(), 2)
    faulthandler.enable(out)  # a crash below Python is no exception; this names its place
    signal.signal(signal.SIGTERM, lambda *_: leave.set())
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    print(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {socket.gethostname()} pid {os.getpid()}", flush=True)
    try:
        code = 0 if run(index, leave.is_set, gigabytes) == "SUCCEEDED" else 3
    except common.contracts.Unsupported:
        traceback.print_exc()
        code = 5
    except BaseException:
        traceback.print_exc()
        code = 4
    sys.stdout.flush(), sys.stderr.flush()
    os._exit(code)  # without the cleanup of the parent's libraries


class Process:
    def __init__(self, context, run, index, log, gigabytes=None):
        self.event, self.log = context.Event(), Path(log)
        self.at = self.log.stat().st_size if self.log.exists() else 0
        self.p = context.Process(target=_child, args=(run, index, str(log), self.event, gigabytes))
        self.p.start()

    def alive(self):
        return self.p.is_alive()

    def stop(self):
        self.p.kill()
        self.p.join(30)

    def outcome(self):
        self.p.join()
        c = self.p.exitcode
        if c in (0, 3):
            return ("finished" if c == 0 else "left"), None
        with open(self.log, encoding="utf-8", errors="replace") as f:
            f.seek(self.at)
            said = f.read()[-4000:]
        return ("killed" if c < 0 or c in (137, 139) else "unsupported" if c == 5 else kind_of(said)), said


def starter(run, rows, board, method="fork"):
    """run(index, leave, gigabytes) -> status, in a process of its own. With `fork` the data that this process has read are shared; it must not have touched the GPU."""
    context, at = multiprocessing.get_context(method), {r.run_id: i for i, r in enumerate(rows)}

    def start(row, gigabytes=None):
        p = Process(context, run, at[row.run_id], board.folder / "logs" / f"{row.run_id}.log", gigabytes)
        return p, p.event.set
    return start


def copier(run, gigabytes=None, method="fork"):
    """begin(index, log) -> Process: one fit in a process of its own, without a claim"""
    context = multiprocessing.get_context(method)
    return lambda index, log: Process(context, run, index, log, gigabytes)


class Inline:
    """The same without processes, for tiny runs"""

    def __init__(self, run, index):
        self.run, self.index = run, index
        try:
            self.said = ("finished" if run(index) == "SUCCEEDED" else "left"), None
        except common.contracts.Unsupported:
            self.said = "unsupported", traceback.format_exc()
        except Exception as e:
            text = f"{traceback.format_exc()}"
            self.said = kind_of(f"{type(e).__name__}: {e}"), text

    def alive(self):
        return False

    def stop(self):
        pass

    def outcome(self):
        return self.said


def usage(board, device=0):
    """Appends one line per call: time, use of the GPU and its memory, number of processes. Returns the use in percent; 0 as well if nvidia-smi gives no answer. None without nvidia-smi."""
    path = board.folder / f"usage-{board.name}.csv"
    if shutil.which("nvidia-smi") is None:
        return None

    def write(running):
        try:
            out = subprocess.run(["nvidia-smi", f"--id={device}", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return 0
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "gpu_percent", "memory_mb", "watt", "processes", "promised_gb"])
            w.writerow([f"{time.time():.0f}", *(v.strip() for v in out.strip().split(",")), len(running), sum(h["gb"] for h in running.values())])
        return int(re.match(r"\d*", out.strip())[0] or 1)  # a driver that does not say how busy the card is has still answered
    return write


def sound():
    """A short question to the GPU while fits are running on it, by a process of its own: this one must never open the device"""
    try:
        return subprocess.run([sys.executable, "-B", "-m", "scripts.research.b.gpu_probe", "--seconds", "3", "--share", "0"], capture_output=True, timeout=180).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def give_up(code):
    """Ends this process at once. The ordinary end waits for every child, and a child that hangs in a broken driver never ends."""
    sys.stdout.flush(), sys.stderr.flush()
    os._exit(code)


# what a person asks

def states(rows, board, root):
    """{run: done, running, ready, waiting, later, failed, blocked or unsupported}, from the files alone. The last three will not change without a person.
    blocked: it needs something that failed; unsupported: the data have no answer to it, or to something that it needs."""
    board.reconcile(rows, root)
    done, failed, claimed = board.done(), board.failures(), board.claimed()
    known, lost, out = {r.run_id for r in rows}, {}, {}
    for r in rows:  # rows come after what they need, so one pass finds everything that waits for a failure
        i = r.run_id
        if i in done:
            state = "done"
        elif hopeless(failed.get(i, {})):
            state = lost[i] = "unsupported" if failed[i].get("unsupported") else "failed"
        elif any(d in lost for d in r.depends_on):
            state = lost[i] = "unsupported" if all(lost[d] == "unsupported" for d in r.depends_on if d in lost) else "blocked"
        elif i in claimed:
            state = "running"
        elif r.stage in APART:
            state = "later"
        else:
            state = "ready" if all(d in done or d not in known for d in r.depends_on) else "waiting"
        out[i] = state
    return out


def why(board, run):
    """Last line of the last failure"""
    last = max((board.folder / "failed" / run).glob("*.json"), default=None)
    said = "" if last is None else json.loads(last.read_text(encoding="utf-8"))["reason"].strip()
    return said.splitlines()[-1][:300] if said else "no reason was written"


def status(rows, about, board, root):
    """({(wave, stage): Counter of states}, {run: reason} of what failed, {run: reason} of what the data do not support)"""
    table, found = defaultdict(Counter), states(rows, board, root)
    for r in rows:
        table[about[r.run_id]["wave"], r.stage][found[r.run_id]] += 1
    said = lambda state: {i: why(board, i) for i, s in found.items() if s == state and (board.folder / "failed" / i).exists()}
    return table, said("failed"), said("unsupported")
