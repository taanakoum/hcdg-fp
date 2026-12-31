"""Is every binding line of the plan answered, and did the answer hold? The gate against a model that is smaller than its plan while all tests pass.

    python -m scripts.research.b.plan_check                               the table against the repository: every line answered, every answer exists
    python -m scripts.research.b.plan_check --plan <the plan as a file>   the table against the text too: its digest, and every line that says something
    python -m scripts.research.b.plan_check --results <folder>            after the tests: every test that the table names has run and passed; a skipped one is no answer

`docs/research/b/v5/conformance.csv` has one row per demand: the lines of the plan, what is demanded, and what answers it.
    test      file::name of tests, relative to tests/research/b                     job       steps of jobs/research/b/v5/check.sbatch
    file      documents that hold the answer                                        report    tables of a campaign; they can only be filled by runs on the cluster
    decision  numbers in DECISIONS.md: here the code does something else than the wording, and says why
    context   the line asks for nothing (title, formula sign, command of the set-up, the other track)
The plan itself is not in this repository; its digest and the numbers of its binding lines are in `plan_lines.json`.
"""

import argparse
import ast
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FOLDER, TESTS = ROOT / "docs/research/b/v5", ROOT / "tests/research/b"
KINDS = ("test", "job", "file", "report", "decision", "context")
LAST = 755  # after it the plan holds background only


def lines_of(text):
    """'108;110-113' -> {108, 110, 111, 112, 113}"""
    out = set()
    for a, b in re.findall(r"(\d+)(?:-(\d+))?", text):
        out |= set(range(int(a), int(b or a) + 1))
    return out


def binding(text):
    """Numbers of the lines that say something: no empty line, heading, anchor, fence or rule of a table"""
    said = lambda s: s and not s.startswith(("```", "~~~", "<a ", "#")) and not re.fullmatch(r"[|\-: $]+", s)
    return [i for i, line in enumerate(text.splitlines()[:LAST], 1) if said(line.strip())]


def existing():
    """What an answer may name"""
    tests = {f"{p.relative_to(TESTS).as_posix()}::{n.name}" for p in TESTS.rglob("test_b*.py") for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
    steps = set(re.findall(r"^\s*step (\w+) ", (ROOT / "jobs/research/b/v5/check.sbatch").read_text(encoding="utf-8"), re.M))
    numbers = {n for f in (FOLDER / "DECISIONS.md", FOLDER.parent / "DECISIONS.md") for n in re.findall(r"^- \*\*(B5?-\d+)", f.read_text(encoding="utf-8"), re.M)}
    head = ast.get_docstring(ast.parse((ROOT / "wp13_evidence/v5/report.py").read_text(encoding="utf-8")))
    return dict(test=tests, job=steps, decision=numbers, report=set(re.findall(r"(?:^|\s{2,})([a-z]+)\s{2,}", head)))


def table(path=FOLDER / "conformance.csv"):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def answers(row):
    return [v.strip() for v in row["proof"].split(";") if v.strip()]


def problems(rows, lines, have=None):
    """Everything that is wrong with the table, as sentences"""
    have, out, seen = have or existing(), [], set()
    for r in rows:
        who = f"{r['id']} (l. {r['lines']})"
        if r["kind"] not in KINDS:
            out.append(f"{who}: unknown kind {r['kind']!r}")
            continue
        seen |= lines_of(r["lines"])
        if not r["demand"].strip():
            out.append(f"{who}: does not say what is demanded")
        if r["kind"] == "context":
            continue
        if not answers(r):
            out.append(f"{who}: no answer")
        for a in answers(r):
            if not ((ROOT / a).exists() if r["kind"] == "file" else a in have[r["kind"]]):
                out.append(f"{who}: {r['kind']} {a} does not exist")
    out += [f"id {k} occurs {n} times" for k, n in Counter(r["id"] for r in rows).items() if n > 1]
    return out + [f"line {i} of the plan is not answered" for i in sorted(set(lines) - seen)]


def outcomes(folder):
    """{file::name: worst outcome of its cases} from the junit files of the test runs"""
    order, out = ("passed", "skipped", "failed"), defaultdict(lambda: "passed")
    files = {}
    for p in TESTS.rglob("test_b*.py"):
        files[p.relative_to(ROOT).with_suffix("").as_posix().replace("/", ".")] = p.relative_to(TESTS).as_posix()
    for f in Path(folder).rglob("*.xml"):
        for case in ET.parse(f).getroot().iter("testcase"):
            file = files.get(case.get("classname"))
            if file:
                now = "failed" if case.find("failure") is not None or case.find("error") is not None else "skipped" if case.find("skipped") is not None else "passed"
                key = f"{file}::{case.get('name').split('[')[0]}"
                out[key] = max(out[key], now, key=order.index)
    return dict(out)


def unproven(rows, results):
    """Demands whose test did not pass"""
    return [f"{r['id']} (l. {r['lines']}): {a} {results.get(a, 'did not run')}" for r in rows if r["kind"] == "test" for a in answers(r) if results.get(a) != "passed"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan")
    p.add_argument("--write", action="store_true", help="with --plan: write plan_lines.json")
    p.add_argument("--results")
    a = p.parse_args()
    known, rows = FOLDER / "plan_lines.json", table()
    if a.plan:
        raw = Path(a.plan).read_bytes()
        now = dict(sha256=hashlib.sha256(raw).hexdigest(), lines=binding(raw.decode("utf-8")))
        if a.write:
            known.write_text(json.dumps(now) + "\n", encoding="utf-8", newline="\n")
        elif now != json.loads(known.read_text(encoding="utf-8")):
            raise SystemExit("this is another text of the plan than the one that was judged")
    said = json.loads(known.read_text(encoding="utf-8"))
    wrong = problems(rows, said["lines"])
    if a.results:
        wrong += unproven(rows, outcomes(a.results))
    print(f"{len(said['lines'])} binding lines, {len(rows)} demands: " + ", ".join(f"{n} {k}" for k, n in Counter(r["kind"] for r in rows).most_common()))
    print("\n".join(wrong) or ("every demand is answered" + (" and every named test has passed" if a.results else "")))
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
