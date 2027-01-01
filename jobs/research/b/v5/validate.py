"""Reads the job files and, if given, a list, and says what would go wrong. Submits nothing and starts nothing.

    python3 -B jobs/research/b/v5/validate.py [--list <jobs.jsonl>]

Only the standard library: it runs on a login node before the environment is loaded.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Ruche, partition guide of the mesocentre: longest time in hours, GPUs per user, cores per GPU
LIMITS = {"gpu_test": (1, 1, 10), "gpu": (24, 8, 10), "gpua100": (24, 4, 8), "cpu_short": (1, 0, 40), "cpu_med": (4, 0, 40), "cpu_long": (168, 0, 40), "cpu_prod": (6, 0, 40)}
NEEDED = {"nodes": "1", "ntasks": "1", "export": "NONE", "propagate": "NONE"}
BEFORE = ("gpu_check.sbatch", "tokens.sbatch", "check.sbatch", "start.sbatch")  # what comes before the check, the check itself, and the job that holds all of it
BROKEN = HERE.parent / "bad_nodes.txt"
FORBIDDEN = (("conda init", "the environment is loaded with `module load` and `source activate`"), ("pip install", "nothing is installed by a job"), ("scancel", "a job never stops another one"), ("rm -rf", "a job deletes nothing"),
             ("activate p14\n", "the environment p14 belongs to another part of the project"), ("wp12_research", "the other track is not started from here"))


def hours(text):
    """[days-]hours:minutes:seconds"""
    days, _, rest = text.rpartition("-")
    h, m, s = (int(v) for v in rest.split(":"))
    return int(days or 0) * 24 + h + m / 60 + s / 3600


def broken():
    """Names of the nodes that no GPU job may get"""
    return {line.split()[0] for line in BROKEN.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}


def options(text):
    return dict(m.groups() for m in re.finditer(r"^#SBATCH --([a-z-]+)=(\S+)", text, re.M))


def job(path):
    """Problems of one sbatch file"""
    raw = path.read_bytes()
    text, bad = raw.decode("utf-8"), []
    o = options(text)
    if b"\r" in raw:
        bad.append("Windows line ends: bash on Ruche would stop at the first of them")
    if not text.startswith("#!/bin/bash"):
        bad.append("no #!/bin/bash in the first line")
    bad += [f"--{k} has to be {v}, not {o.get(k)}" for k, v in NEEDED.items() if o.get(k) != v]
    if not o.get("job-name", "").startswith("p14-b-"):
        bad.append("the name has to begin with p14-b-")
    p = o.get("partition")
    if p not in LIMITS:
        return bad + [f"unknown partition {p}"]
    most, gpus, cores = LIMITS[p]
    wanted = int(o["gres"].split(":")[-1]) if "gres" in o else 0
    if hours(o.get("time", "999:00:00")) > most:
        bad.append(f"{o.get('time')} is more than the {most} h of {p}")
    if bool(gpus) != bool(wanted):
        bad.append(f"{wanted} GPUs on {p}")
    if int(o.get("cpus-per-task", 1)) > cores * max(wanted, 1):
        bad.append(f"{o['cpus-per-task']} cores, {p} allows {cores} per GPU")
    if "%A" not in o.get("output", "") and "%j" not in o.get("output", ""):
        bad.append("two jobs would write the same log")
    bad += [f"{word.strip()!r}: {why}" for word, why in FORBIDDEN if word in text]
    lost = sorted(broken() - set(o.get("exclude", "").split(","))) if wanted else []
    if lost:
        bad.append(f"may get {', '.join(lost)}, whose GPU broke before (bad_nodes.txt): --exclude has to name it")
    if wanted and "gpu_or_stop" not in text:
        bad.append("does not test the GPU before it works")
    if path.name not in BEFORE and not re.search(r"^checked_or_stop$", text, re.M):
        bad.append("starts without a passed check of this commit")
    return bad


def shell(path):
    """`bash -n`: syntax only"""
    try:
        r = subprocess.run(["bash", "-n", path.name], capture_output=True, text=True, cwd=path.parent)
    except OSError:
        return []
    return [r.stderr.strip()] if r.returncode else []


def listed(path):
    """Problems of a list: every row after what it needs, no output twice, a book beside it"""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    seen, outputs, bad = set(), set(), []
    for i, r in enumerate(rows):
        run = r.get("run_id") or Path(r["output"]).name
        lost = [d for d in r["depends_on"] if d not in seen]
        if lost:
            bad.append(f"row {i} needs {lost[0]}, which does not come before it")
        if r["output"] in outputs:
            bad.append(f"row {i} writes where another row writes")
        seen.add(run), outputs.add(r["output"])
    if not Path(path).with_suffix(".book.json").exists():
        bad.append("the book of the list is missing")
    return bad[:10], len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", help="jobs.jsonl of a campaign")
    a = p.parse_args(argv)
    worst = 0
    for path in sorted(HERE.glob("*.sbatch")) + sorted(HERE.glob("*.sh")):
        bad = (job(path) if path.suffix == ".sbatch" else []) + shell(path)
        print(f"{'WRONG' if bad else 'fine ':<6}{path.name}" + "".join(f"\n      {b}" for b in bad))
        worst |= bool(bad)
    if a.list:
        bad, n = listed(a.list)
        print(f"{'WRONG' if bad else 'fine ':<6}{a.list}: {n} rows" + "".join(f"\n      {b}" for b in bad))
        worst |= bool(bad)
    return int(worst)


if __name__ == "__main__":
    sys.exit(main())
