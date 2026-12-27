"""Who works on what, when many processes on many nodes share one state folder.

A claim is a file that names its holder and is touched every minute while the holder lives. One that has not been touched for a quarter of an
hour belongs to a process that is gone (a killed job, a lost node) and may be taken over. A claim never decides a result: it keeps two
processes from computing the same one.

`Part` keeps the state of a long stage while it runs, so that a job that reaches the end of its time costs minutes and not the stage.
"""

import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path

from p14_common.contracts import ContractError

BEAT, STALE = 60.0, 900.0  # s


class Busy(ContractError):
    """Another living process works on this."""

    def __init__(self, path, holder):
        super().__init__(f"{path} is being written by another job ({holder}); it is taken over once that job has been silent for {STALE / 60:.0f} minutes")
        self.path, self.holder = Path(path), holder


class Later(Exception):
    """The time of the job is up. What was finished is stored; the next job goes on from there."""


def myself():
    job = "_".join(os.environ[k] for k in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID") if k in os.environ) or os.environ.get("SLURM_JOB_ID", "")
    return dict(host=socket.gethostname(), pid=os.getpid(), job=job)


class _Heart(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True, name="claims")
        self.held, self.guard = set(), threading.Lock()

    def run(self):
        while True:
            time.sleep(BEAT)
            with self.guard:
                paths = list(self.held)
            for p in paths:
                try:
                    os.utime(p)
                except OSError:
                    pass  # released meanwhile, or the file system hiccups: the next beat comes in a minute


_heart = None


def _beating():
    global _heart
    if _heart is None or not _heart.is_alive():
        _heart = _Heart()
        _heart.start()
    return _heart


class Claim:
    """`with Claim(path): ...` or take() and release(). Raises Busy if somebody else holds it."""

    def __init__(self, path):
        self.path, self.mine = Path(path), False

    def take(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                f = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except (FileExistsError, PermissionError):  # Windows refuses a file that is being removed
                if not self._dead():
                    raise Busy(self.path, self.holder()) from None
                continue
            with os.fdopen(f, "w") as out:
                out.write(json.dumps(myself()))
            self.mine, heart = True, _beating()
            with heart.guard:
                heart.held.add(self.path)
            return self
        raise Busy(self.path, self.holder())

    def _dead(self):
        """Remove the claim of a process that is gone. The rename lets only one of several take-overs win."""
        try:
            if time.time() - self.path.stat().st_mtime < STALE:
                return False
            aside = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex}.gone")
            os.replace(self.path, aside)
            aside.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:
            return False

    def holder(self):
        try:
            return self.path.read_text() or "just starting"
        except OSError:
            return "unknown"

    def release(self):
        if self.mine:
            with _beating().guard:
                _heart.held.discard(self.path)
            self.path.unlink(missing_ok=True)
            self.mine = False

    __enter__ = take

    def __exit__(self, *_):
        self.release()


_end = None


def deadline(at=None):
    """Set or read the moment, in seconds since 1970, at which this process has to stop. None: never."""
    global _end
    if at is not None:
        _end = float(at)
    return _end


class Part:
    """The unfinished state of one stage. Only a stage whose random numbers are named by its step may be continued this way: then the continued
    run is the uninterrupted one to the last bit."""

    def __init__(self, path, every=600.0):
        self.path, self.every, self.last = Path(path), every, time.time()

    def load(self):
        import torch
        try:
            return torch.load(self.path, map_location="cpu", weights_only=False)
        except FileNotFoundError:
            return None
        except (EOFError, RuntimeError, OSError):  # a damaged file is worth nothing and costs only the time to compute it again
            return None

    def keep(self, content):
        """content: function that makes the state. Called after every epoch; writes every ten minutes, and at the end of the time."""
        import torch
        late = _end is not None and time.time() > _end
        if late or time.time() - self.last > self.every:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            aside = self.path.with_name(f"{self.path.name}.{os.getpid()}")
            torch.save(content(), aside)
            os.replace(aside, self.path)
            self.last = time.time()
        if late:
            raise Later(f"the time of this job is up; {self.path.name} goes on from here")

    def drop(self):
        self.path.unlink(missing_ok=True)
