"""Is the plan really built? A gate in front of every expensive run (docs/research/a/plan/README.md).

    python -B -m scripts.research.a.conformance prove     runs the tests of tests/research/a/plan and writes down for which code they hold
    python -B -m scripts.research.a.conformance gate      refuses while a demand of the plan is unproven, or a departure from it is not declared

`submit.sh` (through check_jobs) and `package_ruche` ask the gate. It reads four things:

    demands.csv     every demand of the plan with its line, the verdict of an auditor who did not build the code, and what proves it
    lines.csv       every line of the plan: the demands that cover it, or why it asks for nothing
    departures.csv  where the model or the campaign does not do what the wording says, why, and who has to decide
    evidence.json   the last `prove`: the digest of the code that was tested, and the result of every test

A demand counts as met only with evidence of its own: a test that names it (`@proves`) and passed on exactly this code, or an auditor who saw it, with file and
line. Any change of the code makes the evidence old, and the gate closes until `prove` has run again.
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PLAN = ROOT / "docs/research/a/plan"
TESTS = ROOT / "tests/research/a/plan"
SPEC = dict(name="Project14_A_V4_Neural_Generative_Degradation_Dynamics.md", sha256="ce0894c9b9b0e481dd15cc1d672dfba8d414a31d367637d44edf8b5690b6ec7e", lines=2248)
CODE = ("wp12_research/**/*.py", "p14_common/**/*.py", "configs/research/a/**/*.yaml", "configs/research/a/**/*.json", "jobs/research/a/**/*.s*", "tests/research/a/plan/*.py")
MET, OPEN, ELSE = ("conforms",), ("smaller", "different", "missing"), ("needs-run", "blocked", "context")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?(?![\w])")
WORDS = dict(zip("zero one two three four five six seven eight nine ten twelve sixteen twenty".split(), (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 20)))


def table(name):
    with open(PLAN / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def code_digest():
    """Of everything that decides what is trained, forecast and tested. Line ends do not count, so that both systems agree."""
    h = hashlib.sha256()
    for p in sorted({p for g in CODE for p in ROOT.glob(g) if "__pycache__" not in p.parts}, key=lambda p: p.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def named():
    """{demand: [test]} from the source of the tests."""
    out = {}
    for path in sorted(TESTS.glob("test_a_plan_*.py")):
        for f in ast.parse(path.read_text(encoding="utf-8")).body:
            for d in getattr(f, "decorator_list", ()):
                if isinstance(d, ast.Call) and getattr(d.func, "id", "") == "proves":
                    for a in d.args:
                        out.setdefault(a.value, []).append(f"{path.name}::{f.name}")
    return out


def spec():
    """Lines of the plan, or None where it is not at hand (it is the owner's document and not part of the repository)."""
    for folder in (os.environ.get("P14_SPECS"), Path(os.environ.get("P14_STATE", ROOT.parent / "state-a")) / "specs"):
        path = Path(folder) / SPEC["name"] if folder else None
        if path and path.exists():
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != SPEC["sha256"]:
                raise SystemExit(f"{path} is another edition of the plan; read it, and bring demands.csv up to date first")
            return raw.decode("utf-8").splitlines()
    return None


def numbers(text):
    text = re.sub(r"[a-z]+", lambda m: str(WORDS.get(m[0], m[0])), text.lower())
    return {float(v.replace(",", "")) for v in NUMBER.findall(text)}


def problems():
    """(what closes the gate, numbers for the report)."""
    demands, lines, away, out = table("demands.csv"), table("lines.csv"), {d["id"]: d for d in table("departures.csv")}, []
    ids, tests = [d["id"] for d in demands], named()
    evidence = json.loads((PLAN / "evidence.json").read_text(encoding="utf-8")) if (PLAN / "evidence.json").exists() else dict(code=None, tests={})
    out += [f"{k} stands twice in demands.csv" for k, n in Counter(ids).items() if n > 1]
    if gone := sorted(set(tests) - set(ids)):
        out.append(f"tests name demands that do not exist: {', '.join(gone[:6])}")
    if old := evidence["code"] != code_digest():  # then what each test said no longer counts, and this one line says it
        out.append("the tests of the plan were last run on other code; run `python -B -m scripts.research.a.conformance prove`")
    for d in demands:
        k, own = d["id"], tests.get(d["id"], [])
        if d["verdict"] not in MET + OPEN + ELSE:
            out.append(f"{k}: no verdict {d['verdict']!r}")
        elif d["verdict"] in OPEN and not (k in away and away[k]["departure"].strip() and away[k]["reason"].strip()):
            out.append(f"{k} (plan line {d['line']}) is {d['verdict']} and no departure is declared: {d['demand'][:80]}")
        elif d["verdict"] in MET and not own and not d["seen"].strip():
            out.append(f"{k} is said to conform without evidence")
        elif d["verdict"] in MET and not own and not d["by"].startswith("auditor"):
            out.append(f"{k} is said to conform by {d['by']} alone; an auditor or a test of the plan has to say it")
        for t in own:
            if not old and evidence["tests"].get(t) != "passed":
                out.append(f"{k}: {t} has not passed")
    out += [f"departures.csv explains {k}, which is no demand" for k in sorted(set(away) - set(ids))]
    # every line of the plan
    at = 1
    for r in lines:
        a, b = int(r["from"]), int(r["to"])
        if a != at or b < a:
            out.append(f"lines.csv leaves out or repeats lines at {at}")
            break
        what = r["treatment"].strip()
        if not what or not (what.startswith(("context:", "superseded by")) or all(v.strip() in ids for v in what.split(";"))):
            out.append(f"lines {a} to {b} of the plan: {what[:60]!r} is neither a demand nor a reason")
        at = b + 1
    if at != SPEC["lines"] + 1:
        out.append(f"lines.csv ends at line {at - 1} of {SPEC['lines']}")
    text = spec()
    if text is not None:  # a demand may not hold a number that the plan does not give there
        for d in demands:
            try:
                a, _, b = d["line"].partition("-")
                there = numbers(" ".join(text[int(a) - 1:int(b or a) + (0 if b else 12)]))
            except ValueError:
                out.append(f"{d['id']}: no line {d['line']!r}")
                continue
            if lost := numbers(d["numbers"]) - there:
                out.append(f"{d['id']}: {sorted(lost)} do not stand at line {d['line']} of the plan")
    count = Counter(d["verdict"] for d in demands)
    return out, dict(demands=len(demands), verdicts=dict(count), with_a_test=sum(d["id"] in tests for d in demands), tests=len(evidence["tests"]), departures=len(away), plan_at_hand=text is not None)


def prove():
    """Runs every test of the plan in one process and stores the result with the digest of the code."""
    import tempfile
    before = code_digest()
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "tests.xml"
        done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--import-mode=importlib", f"--junitxml={report}", str(TESTS)], cwd=ROOT, stdin=subprocess.DEVNULL)
        import xml.etree.ElementTree as xml
        got = {}
        for c in xml.parse(report).getroot().iter("testcase"):
            name = f"{c.get('classname').rsplit('.', 1)[-1]}.py::{c.get('name').partition('[')[0]}"
            bad = next((t for t in ("failure", "error", "skipped") if c.find(t) is not None), None)
            got[name] = bad or got.get(name, "passed")
    if code_digest() != before:
        raise SystemExit("the code changed while the tests ran")
    import torch
    (PLAN / "evidence.json").write_text(json.dumps(dict(plan=SPEC, code=before, torch=torch.__version__, tests=dict(sorted(got.items()))), indent=1) + "\n", encoding="utf-8", newline="\n")
    return done.returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("prove", "gate"))
    if p.parse_args(argv).what == "prove" and (code := prove()):
        return code
    bad, about = problems()
    print(json.dumps(dict(about, problems=bad), indent=1, ensure_ascii=False))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
