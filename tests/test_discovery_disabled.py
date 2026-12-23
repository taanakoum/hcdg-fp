"""Discovery is a registry of candidate graphs that no forecast uses (handbook section 9, gate G5)."""

import re

import pytest

from wp10_hcdg import discovery
from wp10_hcdg.adapters import source
from wp10_hcdg.discovery import Graph


def test_no_forecast_uses_discovery():
    assert discovery.ENABLED is False
    for folder in ("wp10_hcdg", "wp11_fleet", "scripts"):
        for p in (source.ROOT / folder).rglob("*.py"):
            assert p.name in ("discovery.py", "run_discovery.py") or not re.search(r"import.*\b(run_)?discovery\b", p.read_text(encoding="utf-8")), p


def test_candidates_are_admissible():
    for g in discovery.CANDIDATES:
        discovery.check(g)


@pytest.mark.parametrize("edge", [("force", "wear", 0), ("photo", "load", 1), ("wear", "wear", -1), ("wear", "rate", 1),
                                  ("wear", "wear", 0), ("tool id", "wear", 0)])
def test_impossible_edges_are_rejected(edge):
    with pytest.raises(ValueError):
        discovery.check(Graph("bad", discovery.CANDIDATES[0].edges | {edge}))
