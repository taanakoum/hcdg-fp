"""Checks a filled-in annotation table and reports how far the raters agree.

    python -B -m scripts.research.b.check_annotations onset.csv
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

ONSET = ("code", "rater", "episode", "last_normal_pass", "first_abnormal_pass", "status", "confidence", "reference_used", "reset_pass", "comment")
FAULT = ("code", "rater", "pass", "fault", "location", "status", "confidence", "reference_used", "comment")
STATUS = dict(onset=("interval", "censored", "undecidable"), fault=("present", "absent", "undecidable", "instrument"))
FAULTS = ("chipping", "fracture", "built_up_edge", "crater", "notch", "adhesion", "flank_wear", "other")
CONFIDENCE = ("low", "medium", "high")


def check(rows, kind):
    """Problems of a table, one text each"""
    out, seen = [], set()
    for n, r in enumerate(rows, 2):
        say = lambda text: out.append(f"line {n}: {text}")
        key = (r["code"], r["rater"], r["episode"]) if kind == "onset" else (r["code"], r["rater"], r["pass"], r["fault"], r["location"])
        if key in seen:
            say("the same question is answered twice")
        seen.add(key)
        if not r["code"] or not r["rater"]:
            say("code and rater are needed")
        if "/" in r["code"] or r["code"].upper().startswith("T") and r["code"][1:].isdigit():
            say("the code looks like the name of a tool: the table is not blinded")
        if r["status"] not in STATUS[kind]:
            say(f"unknown status {r['status']!r}")
        if r["status"] != "undecidable" and r["confidence"] not in CONFIDENCE:
            say("confidence is low, medium or high")
        if kind == "onset":
            a, b = r["last_normal_pass"], r["first_abnormal_pass"]
            if r["status"] == "interval" and not (a.isdigit() and b.isdigit() and int(a) < int(b)):
                say("an interval needs last normal pass < first abnormal pass")
            if r["status"] == "censored" and (not a.isdigit() or b):
                say("a censored tool has a last normal pass and no abnormal one")
        elif r["status"] in ("present", "absent") and r["fault"] not in FAULTS:
            say(f"unknown fault {r['fault']!r}")
    return out


def agreement(rows, kind):
    """Onset: share of tools whose two intervals overlap. Fault: Cohen's kappa over passes that both raters decided, per fault."""
    by = defaultdict(dict)
    for r in rows:
        if kind == "onset":
            if r["status"] == "interval":
                by[r["code"], r["episode"]][r["rater"]] = (int(r["last_normal_pass"]), int(r["first_abnormal_pass"]))
        elif r["status"] in ("present", "absent"):
            by[r["fault"], (r["code"], r["pass"], r["location"])][r["rater"]] = r["status"] == "present"
    both = {k: tuple(v[x] for x in sorted(v)) for k, v in by.items() if len(v) == 2}
    if kind == "onset":
        return dict(tools=len(both), overlapping=sum(a[0] < b[1] and b[0] < a[1] for a, b in both.values()))
    out = {}
    for f in sorted({k[0] for k in both}):
        p = [v for k, v in both.items() if k[0] == f]
        n, agree = len(p), sum(a == b for a, b in p) / len(p)
        x, y = sum(a for a, _ in p) / n, sum(b for _, b in p) / n
        chance = x * y + (1 - x) * (1 - y)
        out[f] = dict(cases=n, agreement=agree, kappa=None if chance == 1 else (agree - chance) / (1 - chance))
    return out


def main():
    path = Path(sys.argv[1])
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows, kind = list(reader), {ONSET: "onset", FAULT: "fault"}.get(tuple(reader.fieldnames or ()))
    if kind is None:
        raise SystemExit(f"{path} has other columns than the templates")
    problems = check(rows, kind)
    print("\n".join(problems) or f"{len(rows)} rows, no problem")
    if rows and not problems:
        print(agreement(rows, kind))
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
