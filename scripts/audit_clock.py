"""How far could the clock be off at passes whose duration was copied from a recording released later?

    .venv/Scripts/python.exe -B -m scripts.audit_clock

A pass without its own recording takes its duration from the pass it shares a recording with, which ends later. The
alternative that uses no later data is the median duration of the recordings released so far. Reports the largest
difference in exposure at such a pass; once the shared recording is released, both clocks agree again.
"""

import json
from statistics import median

from scripts import build_events
from wp10_hcdg.adapters import source

OUT = source.ROOT / "docs/hcdg/audits/clock.json"


def audit(events):
    tools = {}
    for r in events:
        if r["kind"] == "pass_end":
            t = tools.setdefault(r["tool_id"], dict(known=[], error=0.0, copied=0, no_history=0, worst_s=0.0, pass_id=None))
            duration = r["origin_end"] - r["origin_start"]
            if r["clock_quality"] == "recorded":
                t["known"].append(duration)
                t["error"] = 0.0
                continue
            t["copied"] += 1
            if not t["known"]:
                t["no_history"] += 1
                continue
            t["error"] += median(t["known"]) - duration
            if abs(t["error"]) > t["worst_s"]:
                t["worst_s"], t["pass_id"] = round(abs(t["error"]), 2), r["pass_id"]
    return {k: {f: v[f] for f in ("copied", "no_history", "worst_s", "pass_id")} for k, v in tools.items()}


if __name__ == "__main__":
    result = audit(build_events.build(*build_events.load())[0])
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))
