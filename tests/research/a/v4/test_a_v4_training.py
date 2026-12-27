"""What the trainer shows to the model and what a stage does with it."""

from dataclasses import replace

import numpy as np
import torch
from wp12_research.process import Noise
from wp12_research.v4 import training
from wp12_research.v4.tools import select


def late(e, p, rng, share):
    """Every reading of the second to fourth position reaches the forecaster five passes later."""
    block = (e.at >= 2) & (e.at < 5)
    due = np.minimum(np.searchsorted(e.passes, e.at) + 5, len(e.passes) - 1)
    return select(replace(e, release=np.where(block, np.maximum(e.release, e.end_release[e.passes[due]]), e.release)), p, np.arange(len(e.ids)))


def test_a_training_forecast_never_uses_a_reading_that_has_not_arrived(small, monkeypatch):
    t, shown = small.trainer(), []
    monkeypatch.setattr(training, "disturbed", late)
    t.s = dict(t.s, landmarks=50)
    first = t.futures
    monkeypatch.setattr(t, "futures", lambda T, marks, *a, **k: shown.append((marks, t.views)) or first(T, marks, *a, **k))
    t.terms(training.Plan(False, True, ("energy",)), t.tools, [0, 1], np.random.default_rng(0), Noise(1), 1.0, 8)
    marks, views = shown[0]
    assert len(marks) > 4
    for m in marks:
        e = views[m.a][0]
        assert not ((e.at < m.g) & (e.release > e.end_release[m.g])).any(), f"the forecast at position {m.g} knows a reading that arrives later"
