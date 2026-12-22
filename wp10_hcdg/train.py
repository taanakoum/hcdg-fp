"""Which tools may be used for what. Every fit receives a Split and sees only rows of its fit tools."""

import json
from typing import NamedTuple

from .adapters import outcomes, source


class Split(NamedTuple):
    fold: int            # outer fold; its test tool is in neither list unless role is "outer"
    role: str            # "inner" (validation tool predicted) or "outer" (test tool predicted)
    fit: tuple           # tools every transform, head, process and calibrator may use
    predict: str         # the one tool to forecast

    def rows(self, rows):
        """Rows of the fit tools only."""
        return [r for r in rows if r["tool_id"] in self.fit]


def folds():
    return json.loads((source.ROOT / "data/folds.json").read_text(encoding="utf-8"))["folds"]


def splits(role, registered_only=False):
    """All inner splits (90, or the 40 that stored WP09 forecasts cover) or the 10 outer splits."""
    out, tests = [], {f["fold"]: f["test"] for f in folds()}
    for f in folds():
        if role == "outer":
            out.append(Split(f["fold"], role, tuple(f["train"]), f["test"]))
        elif role == "inner":
            out += [Split(f["fold"], role, tuple(i["fit"]), i["validation"]) for i in f["inner"]
                    if not registered_only or i["validation"] in f["registered_inner"]]
        else:
            raise ValueError(f"Unknown role {role!r}")
    for s in out:
        if s.predict in s.fit or (role == "inner" and tests[s.fold] in s.fit + (s.predict,)):
            raise ValueError(f"tools cross a boundary in {s}")
    return out


def series(tool):
    """Pass ends of one tool in order: event_ids, exposure_s, raw grade (None if absent) and endpoint_s."""
    grades = {r["event_id"].rsplit("/", 1)[0]: r["wear_um"] for r in outcomes.read_store("wear")}
    rows = sorted((r for r in outcomes.read_store("targets") if r["tool_id"] == tool), key=lambda r: r["exposure_s"])
    end = next(r["endpoint_s"] for r in outcomes.read_store("endpoints") if r["tool_id"] == tool and r["registered"])
    return dict(tool=tool, events=[r["event_id"] for r in rows], exposure_s=[r["exposure_s"] for r in rows],
                grade=[grades.get(r["event_id"].rsplit("/", 1)[0]) for r in rows], endpoint_s=end)
