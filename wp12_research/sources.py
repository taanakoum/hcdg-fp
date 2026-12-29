"""Which source files can change a fitted stage, and their digest. The digest is part of the key of every stored stage, so a stage that was fitted by
other code is fitted again and never taken for the new one. The numbers in train.VERSION and pipeline.VERSIONS stay as a readable history.

A file counts unless it is listed as passive: what is new or forgotten here costs a second fit and never a wrong result. Passive files schedule, score,
report or describe; none of them takes part in a fit. The common foundation is frozen, and its files count too. Line ends do not count, so a
checkout on another system finds the same stages.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASSIVE = {"wp12_research": {"claims", "decisions", "fixture", "pool", "predictive", "run", "sources", "studies", "uncertainty", "worlds"},
           "wp12_research/v4": {"audit", "circumstances", "cli", "jobs", "pilot", "refine", "report", "scoring", "studies"},
           "p14_common": {"api", "artifacts", "cli", "metrics", "testing"}}
BELOW = ("p14_common", "wp10_hcdg", "wp10_hcdg/adapters", "wp12_research")


def files(version):
    """Paths of the files behind the stages of version "3.1" or "4"."""
    folders = BELOW + (("wp12_research/v4",) if version == "4" else ())
    included = [p for f in folders for p in sorted((ROOT / f).glob("*.py")) if p.stem not in PASSIVE.get(f, ())]
    if version == "3.1":  # V3.2 bridge training uses these shared definitions through the inherited runner.
        included.extend(ROOT / "wp12_research/v4" / name for name in ("memory.py", "splines.py", "state.py"))
    return included


@lru_cache
def digest_of(version):
    h = hashlib.sha256()
    for p in files(version):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


def of_stage(name):
    return digest_of("4" if name.startswith("v4-") else "3.1")
