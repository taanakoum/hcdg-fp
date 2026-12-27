"""Current state of the track as one file, read from the repository and from the finished jobs. Nothing in it is typed by hand except the list of open actions.

    python -B -m scripts.research.b.status [--write docs/research/b/status.json]
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

from wp13_evidence import common

ROOT = Path(__file__).resolve().parents[3]
BASE, FOUNDATION = "84d27d49522115567f1bcd8944e8901c12624db5", "def7d333f0213a8a073ee45fcebb5b33e7119052"
OWNED = ("wp13_evidence/", "configs/research/b/", "tests/research/b/", "scripts/research/b/", "docs/research/b/", "envs/research/b/", "jobs/research/b/",
         "docs/hcdg/progress/step-19.md", "docs/hcdg/progress/step-21.md")
TABLES = dict(v3="docs/research/b/requirements.csv", v5="docs/research/b/v5/requirements.csv")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def campaigns(state):
    """Every job list with the state of its jobs. A list of an older version of the code or configuration stays listed under its own name."""
    out = []
    for path in sorted((state / "runs").glob("*/jobs-*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        found, seconds, failed = Counter(), 0.0, []
        # the list lies in the folder of its campaign (V3) or above it (V5); `output` counts from the folder above the campaign in both
        root = path.parent if rows and Path(rows[0]["output"]).parts[0] != path.parent.name else path.parent.parent
        for r in rows:
            p = root / r["output"] / "status.json"
            s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else dict(status="PLANNED")
            found["STARTED, NOT FINISHED" if s["status"] == "RUNNING" else s["status"]] += 1  # nobody can tell from the files whether it still runs
            seconds += s.get("seconds") or 0
            if s["status"] in ("FAILED", "BLOCKED"):
                failed.append(dict(run_id=r["run_id"], stage=r["stage"], reason=str(s.get("reason") or s.get("error"))[:300]))
        out.append(dict(campaign=path.parent.name, jobs=path.name, synthetic=bool(rows) and {a["dataset"] for r in rows for a in (*r["scope"]["fit"], *r["scope"]["predict"])} == {"synthetic"}, states=dict(found),
                        wall_seconds=round(seconds), failed=failed, reports=sorted(p.name for p in path.parent.rglob("*.csv"))))
    return out


def body(state):
    tables = {}
    for name, path in TABLES.items():
        rows = list(csv.DictReader((ROOT / path).read_text(encoding="utf-8").splitlines()))
        tables[name] = dict(total=len(rows), by_status=dict(Counter(r["status"] for r in rows)), blocked=[dict(id=r["id"], reason=r["blocker"]) for r in rows if r["status"] == "BLOCKED"])
    changed = git("diff", "--name-only", f"{FOUNDATION}..HEAD").splitlines()
    gpu = state / "reports" / "gpu-rehearsal" / "check.json"
    return dict(
        kind="track_status", track="b", branch=git("branch", "--show-current"), described_commit=git("rev-parse", "HEAD"), base=BASE, foundation=FOUNDATION,
        contract=dict(schema=common.contracts.SCHEMA_VERSION, sha256=hashlib.sha256((ROOT / "docs/research/common/CONTRACT.md").read_bytes()).hexdigest()),
        paths=dict(owned=OWNED, changed=len(changed), outside=[p for p in changed if not p.startswith(OWNED)]),
        requirements=tables,
        campaigns=campaigns(state),
        gpu=dict(confirmed=False, rehearsal_on_cpu=json.loads(gpu.read_text(encoding="utf-8"))["checks"] if gpu.exists() else None),
        ledger_updates=[dict(file=f, entries=f"docs/research/b/integration/{e}") for f, e in (
            ("docs/hcdg/DECISIONS.md", "decisions.md"), ("docs/hcdg/EXPERIMENTS.md", "experiments.md"), ("docs/hcdg/CLAIMS.md", "claims.md"),
            ("docs/hcdg/COMPLIANCE.md", "compliance.md"), (".claude/skills/hcdg-lessons/SKILL.md", "lessons.md"))],
        waits_for_owner=["review jobs/research/b/v5 and jobs/research/b/tokens.sbatch, then submit them on Ruche as docs/research/b/v5/RUNBOOK-RUCHE.md says: check first, alone",
                         "two people and a third fill in the forms of docs/research/b/annotation", "merge or reject the branch"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--write")
    o = p.parse_args(argv)
    text = json.dumps(body(Path(os.environ["P14_STATE"])), indent=1) + "\n"
    if o.write:
        (ROOT / o.write).write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
