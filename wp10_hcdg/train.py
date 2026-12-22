"""Which tools may be used for what. Every fit receives a Split and sees only rows of its fit tools."""

import json
from typing import NamedTuple

from .adapters import source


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
