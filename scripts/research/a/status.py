"""Machine-readable status of track A from the requirements.csv of V3.1 (docs/research/a) and V4 (docs/research/a/v4). Fails if a named file, test, candidate or arm
does not exist.

    python -B -m scripts.research.a.status          checks and writes status.json beside each table
    python -B -m scripts.research.a.status --check  only checks

For V4 it also writes ARMS.csv: every arm against the requirements that name it, with their code, tests and state. What an arm did on data is in the
release matrix of the report, never here.
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STATUSES = ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED", "FAILED")


TABLES = ("docs/research/a", "docs/research/a/v4")


def rows(where):
    with open(ROOT / where / "requirements.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def problems(table):
    from wp12_research.run import read_candidates
    out, seen = [], Counter(r["id"] for r in table)
    from wp12_research.v4 import config
    known = set(read_candidates(ROOT / "configs/research/a/candidates.yaml")[0]) | set(config.read(ROOT / "configs/research/a/v4/full.yaml").arms["arms"])
    for r in table:
        say = lambda m: out.append(f"{r['id']}: {m}")
        if seen[r["id"]] > 1:
            say("named twice")
        if r["status"] not in STATUSES:
            say(f"unknown status {r['status']!r}")
        if r["status"] == "BLOCKED" and not r["blocker"]:
            say("blocked without a reason")
        if r["status"] not in ("PLANNED", "BLOCKED"):
            [say(f"no file {m}") for m in filter(None, r["module"].split(";")) if not (ROOT / m).exists()]
        if r["status"] == "FIXTURE_PASSED" and not r["fixture"]:
            say("no fixture named")
        if r["status"] in ("CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED") and not (r["evidence"] or r["fixture"]):
            say("no evidence")
        for t in filter(None, r["fixture"].split(";")):
            path, name = t.split("::")
            if not (ROOT / path).exists() or not re.search(rf"^def {name}\(", (ROOT / path).read_text(encoding="utf-8"), re.M):
                say(f"no test {t}")
        for c in filter(None, (v.strip() for v in r["negative_control"].split(";"))):
            if re.fullmatch(r"[a-z]+(_[a-z0-9]+)+", c) and c not in known:
                say(f"no candidate {c}")
    return out


def arms(table):
    """(rows of the arm-by-requirement matrix, what is wrong with them)."""
    from wp12_research.v4 import config
    out, wrong = [], []
    for name, a in config.read(ROOT / "configs/research/a/v4/full.yaml").arms["arms"].items():
        mine = [r for r in table if name in {v.strip() for v in r["negative_control"].split(";")}]
        if not mine:
            wrong.append(f"no requirement names the arm {name}")
            continue
        union = lambda key: ";".join(dict.fromkeys(v for r in mine for v in r[key].split(";") if v))
        out.append(dict(arm=name, version=a["version"], group=a["group"], against=a["against"] or "", change=json.dumps(a["change"], sort_keys=True), says=a["says"], requirements=";".join(r["id"] for r in mine),
                        spec=";".join(dict.fromkeys(r["source"] for r in mine)), modules=union("module"), tests=union("fixture"),
                        state=min((r["status"] for r in mine), key=("FAILED", "BLOCKED", "PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED").index)))
    return out, wrong


def main():
    return max(one(where) for where in TABLES)


def one(where):
    table = rows(where)
    bad = problems(table)
    matrix, wrong = arms(table) if where.endswith("v4") else ([], [])
    bad += wrong
    print("\n".join(bad) or f"{where}: {len(table)} requirements, all names exist")
    if bad:
        return 1
    if "--check" not in sys.argv:
        body = dict(schema="p14-a-status/1", counts=dict(Counter(r["status"] for r in table)), requirements={r["id"]: dict(status=r["status"], experiment=r["experiment"], evidence=r["evidence"], blocker=r["blocker"])
                                                                                                             for r in table})
        (ROOT / where / "status.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(body["counts"])
        if matrix:
            with open(ROOT / where / "ARMS.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, matrix[0], lineterminator="\n")
                w.writeheader()
                w.writerows(matrix)
            print(f"{len(matrix)} arms in {where}/ARMS.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
