"""Everything about the V4 job files and job lists that can be checked before anything is submitted (V4, III.2). Submits nothing.

    python -B -m scripts.research.a.check_jobs [--lists $P14_STATE/v4/now]

Job files: bash reads them, no Windows line ends, a header within the limits of its partition, a clean environment, no login shell setup, no installation, no
download. With --lists: every row is known once, belongs to this commit, waits only for rows that exist, and no wave waits for a later one. Where Slurm is
installed, `sbatch --test-only` is asked as well; it validates a header and queues nothing.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
JOBS = ROOT / "jobs/research/a/v4"
# hours, processors per GPU or per node; from the documentation of the cluster as docs/research/a/v4/RUCHE_RUNBOOK.md cites it
LIMITS = dict(gpu_test=(1, 10), gpu=(24, 10), gpua100=(24, 8), cpu_short=(1, 40), cpu_med=(4, 40), cpu_prod=(6, 40), cpu_long=(168, 40))
FORBIDDEN = {r"conda init": "changes the owner's shell", r"\b(pip|conda|mamba)\s+(install|create)": "installs inside a job", r"\b(wget|curl)\b": "compute nodes have no internet", r"envs/p14/": "the environment of WP09",
             r"git (push|reset|clean|checkout|stash)": "changes the checkout", r"\brm -r": "deletes a folder"}


def header(text):
    out = {}
    for m in re.finditer(r"^#SBATCH\s+--([a-z-]+)(?:=(\S+))?", text, re.M):
        out[m[1]] = m[2] or ""
    return out


def hours(t):
    days, _, clock = t.rpartition("-")
    h, m, s = map(int, clock.split(":"))
    return 24 * int(days or 0) + h + m / 60 + s / 3600


def file_problems(path):
    raw = path.read_bytes()
    text, out = raw.decode("utf-8"), []
    say = lambda m: out.append(f"{path.name}: {m}")
    if b"\r" in raw:
        say("Windows line ends")
    code = "\n".join(re.sub(r"(^|\s)#(?!SBATCH).*", "", line) for line in text.splitlines())
    for pattern, why in FORBIDDEN.items():
        if re.search(pattern, code):
            say(f"`{re.search(pattern, code)[0]}` {why}")
    if bash():
        got = subprocess.run([bash(), "-n", path.name], cwd=path.parent, capture_output=True, text=True)
        if got.returncode:
            say(got.stderr.strip())
    if path.suffix != ".sbatch":
        return out
    h = header(text)
    missing = [k for k in ("job-name", "partition", "time", "nodes", "ntasks", "cpus-per-task", "mem-per-cpu", "export", "propagate") if k not in h]
    if missing:
        return out + [f"{path.name}: header without {', '.join(missing)}"]
    if h["export"] != "NONE" or h["propagate"] != "NONE":
        say("the shell of the submitter must not reach the job")
    if not h["job-name"].startswith("p14-a-"):
        say("the name must start with p14-a-")
    if h["partition"] not in LIMITS:
        return out + [f"{path.name}: unknown partition {h['partition']}"]
    longest, most = LIMITS[h["partition"]]
    if hours(h["time"]) > longest:
        say(f"{h['time']} is more than the {longest} h of {h['partition']}")
    if int(h["cpus-per-task"]) > most:
        say(f"{h['cpus-per-task']} processors; {h['partition']} gives {most}")
    if h["partition"].startswith("gpu") != ("gres" in h):
        say("GPU partition and --gres do not agree")
    if h["partition"].startswith("gpu") and "need_gpu" not in text:
        say("does not check its GPU")
    if "source jobs/research/a/v4/env.sh" not in text:
        say("does not read env.sh")
    return out


def bash():
    """The bash of this system, or None. The two that Windows brings start another system."""
    found = shutil.which("bash")
    return found if found and "System32" not in found and "WindowsApps" not in found else None


def ask_slurm(path):
    if not shutil.which("sbatch"):
        return []
    got = subprocess.run(["sbatch", "--test-only", str(path)], cwd=ROOT, capture_output=True, text=True)
    return [f"{path.name}: {got.stderr.strip()}"] if got.returncode else []


def list_problems(where):
    from p14_common import manifests
    out, where, code = [], Path(where), manifests.code_state(ROOT)
    from wp12_research.v4.jobs import WAVES
    if missing := [n for n in (*WAVES, "v31/wave1") if not (where / f"{n}.jsonl").exists()]:
        return [f"no job list {', '.join(missing)} in {where}; the phase `setup` writes them (lists.sbatch)"], {}
    parts = {n: manifests.read_rows(where / f"{n}.jsonl") for n in WAVES}
    old = {p.stem: manifests.read_rows(p) for p in sorted((where / "v31").glob("*.jsonl"))}
    rows, known = [], set()
    for name, waves in (("V4", parts), ("V3.1", {n: old[n] for n in WAVES if n in old})):
        ids = Counter(r.run_id for v in waves.values() for r in v)
        if max(ids.values(), default=0) > 1:
            out.append(f"a {name} row is listed twice")
        before = set()
        for n, v in waves.items():
            rows += v
            before |= {r.run_id for r in v}
            lost = [r for r in v if set(r.depends_on) - before]
            if gone := [r.run_id for r in lost if set(r.depends_on) - set(ids)]:
                out.append(f"{len(gone)} {name} rows wait for rows that no list holds, the first is {gone[0]}")
            elif lost:
                out.append(f"{name}: {len(lost)} rows of {n} wait for a later wave, the first is {lost[0].run_id}")
        known |= set(ids)
    if gone := {r.run_id for v in old.values() for r in v} - known:
        out.append(f"{len(gone)} V3.1 rows stand in no wave")
    commits = {r.code if isinstance(r.code, str) else r.code.get("commit") for r in rows} | {r.code if isinstance(r.code, str) else r.code.get("commit") for v in old.values() for r in v}
    if commits - {code["commit"]}:
        out.append(f"rows of another commit {sorted(c[:8] for c in commits - {code['commit']})}, the checkout is at {code['commit'][:8]}")
    if not code["clean"]:
        out.append("the checkout has uncommitted changes")
    return out, {**{n: len(v) for n, v in parts.items()}, **{f"v31/{n}": len(v) for n, v in old.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lists")
    a = p.parse_args(argv)
    files = sorted(JOBS.glob("*.s*"))
    problems = [m for f in files for m in file_problems(f)] + [m for f in files if f.suffix == ".sbatch" for m in ask_slurm(f)]
    from scripts.research.a import conformance
    open_, plan = conformance.problems()
    problems += [f"plan: {m}" for m in open_]
    about = dict(files=len(files), plan=plan)
    if a.lists:
        more, about["rows"] = list_problems(a.lists)
        problems += more
    print(json.dumps(dict(about, problems=problems), indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
