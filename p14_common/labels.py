"""The wall between what a forecast may see, what a fit may learn from and what only the scorer knows.

Three capabilities, three objects:
    VisiblePrefix   (replay.py)   inputs of a forecast
    LabelRegistry                 targets for a FitScope, for training code
    OutcomeStore                  outcomes of held-out assets, for the scorer after the seal

`inference()` switches both label readers off for the whole process while a forecast is made.
"""

import contextlib
from dataclasses import dataclass

import numpy as np

from .contracts import ContractError, HiddenAccess, Outcome, frozen
from .splits import limit

_DEPTH = [0]  # process-wide on purpose: a label read from another thread during a forecast is refused too


def inferring():
    return _DEPTH[0] > 0


@contextlib.contextmanager
def inference():
    """No label of any kind can be read inside, by whatever route a predictor tries."""
    _DEPTH[0] += 1
    try:
        yield
    finally:
        _DEPTH[0] -= 1


def refuse_during_inference(what):
    if inferring():
        raise HiddenAccess(f"{what} was read while a forecast was being made")


@dataclass(frozen=True, eq=False)
class TrainingTargets:
    """Detached targets of one fit. `predict` does not accept this type."""
    scope: str  # digest of the FitScope
    kind: str
    definition: str
    query_ids: tuple
    assets: tuple
    value: np.ndarray  # NaN where only a bracket is known
    lower: np.ndarray
    upper: np.ndarray  # inf where censored
    status: tuple

    def __post_init__(self):
        for k in ("value", "lower", "upper"):
            object.__setattr__(self, k, frozen(getattr(self, k), float))


class LabelRegistry:
    """Labels for training. load(kind, definition) -> iterable of Outcome; what lies outside the scope is dropped before it is returned."""

    def __init__(self, load):
        self._load = load
        self.reads = []  # (scope digest, kind, number) of every access, for the audit

    def outcomes(self, scope, kind, definition=""):
        refuse_during_inference(f"training label {kind}")
        rows = [o for o in self._load(kind, definition) if scope.allows(o.asset)]
        self.reads.append((scope.digest, kind, len(rows)))
        return rows


class Sentinel:
    """Stands where labels would be and raises on any touch. Used to prove that a predictor needs none."""

    def __getattr__(self, name):
        raise HiddenAccess(f"a predictor touched the outcome store ({name})")

    def __getitem__(self, key):
        raise HiddenAccess(f"a predictor touched the outcome store ({key!r})")

    def __iter__(self):
        raise HiddenAccess("a predictor iterated over the outcome store")

    def __len__(self):
        raise HiddenAccess("a predictor measured the outcome store")


def training_targets(fit_scope, query_ids, label_registry, kind="raw_wear", definition=""):
    """Targets of the requested queries. An ID outside the scope is an error, not a silent omission."""
    rows = {o.query_id: o for o in label_registry.outcomes(fit_scope, kind, definition)}
    query_ids = tuple(query_ids)
    if len(set(query_ids)) != len(query_ids):
        raise ContractError("a query is asked for twice")
    foreign = [q for q in query_ids if q not in rows]
    if foreign:
        raise HiddenAccess(f"{len(foreign)} of {len(query_ids)} targets are outside the training scope or unlabelled, e.g. {foreign[0]}")
    picked = [rows[q] for q in query_ids]
    limit(fit_scope, [o.asset for o in picked])

    def number(v, empty):
        return empty if v is None else float(v)
    return TrainingTargets(fit_scope.digest, kind, definition, query_ids, tuple(o.asset for o in picked),
                           [number(o.value, np.nan) for o in picked],
                           [number(o.lower if o.lower is not None else o.value, np.nan) for o in picked],
                           [np.inf if o.status == "right_censored" else number(o.upper if o.upper is not None else o.value, np.nan) for o in picked],
                           tuple(o.status for o in picked))


class OutcomeStore:
    """Outcomes for the scorer. It opens only for a verified seal and only for the assets it was granted."""

    def __init__(self, load, allowed):
        self._load, self.allowed = load, frozenset(allowed)

    def open(self, sealed, kind, definition):
        """sealed: result of artifacts.open_seal. Returns {query ID: Outcome} of the sealed assets."""
        refuse_during_inference(f"outcome {kind}")
        if not getattr(sealed, "verified", False):
            raise HiddenAccess("outcomes are joined only after the predictions are sealed")
        keys = {p["asset"] for p in sealed.predictions}
        foreign = keys - {a.key for a in self.allowed}
        if foreign:
            raise HiddenAccess(f"no permission to score {sorted(foreign)}")
        out = {}
        for o in self._load(kind, definition):
            if not isinstance(o, Outcome):
                raise ContractError("an outcome store holds Outcomes")
            if o.asset.key in keys:
                if o.query_id in out:
                    raise ContractError(f"two outcomes for {o.query_id}")
                out[o.query_id] = o
        return out
