"""Machine-readable status of track A from docs/research/a/requirements.csv. Fails if a named file, test or candidate does not exist.

    python -B scripts/research/a/status.py          checks and writes docs/research/a/status.json
    python -B scripts/research/a/status.py --check  only checks
"""

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
STATUSES = ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED", "FAILED")


def rows():
    with open(ROOT / "docs/research/a/requirements.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def problems(table):
    from wp12_research.run import read_candidates
    out, seen = [], Counter(r["id"] for r in table)
    known = set(read_candidates(ROOT / "configs/research/a/candidates.yaml")[0])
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


def main():
    table = rows()
    bad = problems(table)
    print("\n".join(bad) or f"{len(table)} requirements, all names exist")
    if bad:
        return 1
    if "--check" not in sys.argv:
        body = dict(schema="p14-a-status/1", counts=dict(Counter(r["status"] for r in table)), requirements={r["id"]: dict(status=r["status"], experiment=r["experiment"], evidence=r["evidence"], blocker=r["blocker"])
                                                                                                             for r in table})
        (ROOT / "docs/research/a/status.json").write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(body["counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
