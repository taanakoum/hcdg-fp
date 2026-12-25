"""Work through job lists on one computer: the readers one after another on the GPU, everything after them in several processes on the CPU.

    python -B scripts/research/a/local_queue.py --manifests primary.jsonl,secondary.jsonl [--workers 3] [--threads 2] [--cpu-only]

Start it from a clean copy of the commit that wrote the lists. A row starts on the CPU when its reader is there. Finished rows are skipped, so the
same command goes on after an interruption. A file `stop` in the log folder ends it after the running rows. Logs: $P14_STATE/logs/queue/<list>-<row>-<part>.txt.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from p14_common import manifests  # noqa: E402
from wp12_research import run  # noqa: E402


class Part:
    """One row in one process."""

    def __init__(self, path, n, row, stage, device, threads, logs, config):
        self.row, self.n, self.path, self.log, self.start = row, n, path, logs / f"{Path(path).stem}-{n:03d}-{stage}.txt", time.time()
        command = [sys.executable, "-B", "-m", "wp12_research.run", "--config", config, "--stage", stage, "--manifest", str(path), "--row", str(n), "--device", device, "--threads", str(threads)]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
        with open(self.log, "a", encoding="utf-8") as f:
            self.process = subprocess.Popen(command + (["--require-cuda"] if device == "cuda" else []), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)

    def done(self):
        return self.process.poll() is not None

    def tell(self, what):
        ok = self.process.returncode == 0
        print(f"{time.strftime('%d %H:%M')} {what} {Path(self.path).stem}[{self.n}] {self.row.candidate} {self.row.scope['predict'][0][1].split('/')[-1]} seed {self.row.seed}: "
              f"{'ok' if ok else 'FAILED, see ' + self.log.name} after {(time.time() - self.start) / 60:.1f} min", flush=True)
        return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", required=True)
    p.add_argument("--config", default="configs/research/a/full.yaml")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--cpu-only", action="store_true", help="no part on the GPU; readers are fitted on the CPU where they are missing")
    a = p.parse_args()
    logs = run.state() / "logs/queue"
    logs.mkdir(parents=True, exist_ok=True)
    stop = logs / "stop"
    stop.unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    todo = [(path, n, r) for path in a.manifests.split(",") for n, r in enumerate(manifests.read_rows(path)) if manifests.get_status(run.folder(r))["status"] != "SUCCEEDED"]
    print(f"{len(todo)} rows to do", flush=True)
    waiting, ready, gpu, working, bad = ([], todo, None, [], []) if a.cpu_only else (todo, [], None, [], [])
    make = lambda job, stage, device, threads: Part(*job, stage, device, threads, logs, a.config)
    try:
        while waiting or ready or gpu or working:
            if gpu and gpu.done():
                (ready if gpu.tell("reader") else bad).append((gpu.path, gpu.n, gpu.row))
                gpu = None
            for w in [w for w in working if w.done()]:
                working.remove(w)
                if not w.tell("row"):
                    bad.append((w.path, w.n, w.row))
            if stop.exists():
                waiting, ready = [], []
            if waiting and not gpu:
                gpu = make(waiting.pop(0), "pretrain", "cuda", 1)
            while ready and len(working) < a.workers:
                working.append(make(ready.pop(0), "resume", "cpu", a.threads))
            time.sleep(1)
    finally:
        for w in [*working, *([gpu] if gpu else [])]:
            if not w.done():
                w.process.terminate()
                w.process.wait()
                (run.folder(w.row) / "lock").unlink(missing_ok=True)  # Windows ends a process without letting it clean up
    print(f"finished; {len(bad)} failed: {[f'{Path(q).stem}[{n}]' for q, n, _ in bad]}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
