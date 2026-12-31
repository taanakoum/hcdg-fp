"""The bounds on network outputs, those that the plan names and those that it does not (DECISIONS.md, B1 to B12), and how often they are met.

A bound keeps a density or a rate finite. It must not decide a forecast, so the audit counts the share of the outputs within one per cent of theirs, at the
states that a fitted model believes in. With nobody watching, `bounded` is scale * tanh(raw) and nothing else.
"""

from contextlib import contextmanager

import torch

WATCHED = None


def note(name, at):
    """at: which values sit at the bound `name`."""
    if WATCHED is not None:
        n = WATCHED.setdefault(name, [0, 0])
        n[0], n[1] = n[0] + int(at.sum()), n[1] + at.numel()


def bounded(raw, scale, name):
    y = torch.tanh(raw)
    if WATCHED is not None:
        note(name, y.abs() > 0.99)
    return scale * y


@contextmanager
def watching():
    """{name: share at the bound} of everything that is computed within, filled at the end."""
    global WATCHED
    before, WATCHED, out = WATCHED, {}, {}
    try:
        yield out
    finally:
        out.update({k: a / max(n, 1) for k, (a, n) in sorted(WATCHED.items())})
        WATCHED = before
