"""What this package needs from the shared foundation, as structural types. Nothing is imported from it here.

The production objects come from `common.py`, which delegates to p14_common. Test doubles live only in tests/research/b/fixtures.
"""

from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class Prefix(Protocol):
    """Everything a forecast may use at one cutoff."""
    query: Any
    records: tuple
    clocks: tuple
    active: tuple
    lineage: Any
    intervention: str
    references: Mapping

    def payload(self, store: Any, event_id: str) -> Any: ...


@runtime_checkable
class PayloadStore(Protocol):
    def __getitem__(self, event_id: str) -> Any: ...


@runtime_checkable
class Labels(Protocol):
    """Training labels of one fit scope. Anything outside the scope never leaves it."""

    def outcomes(self, scope: Any, kind: str, definition: str = "") -> Sequence: ...


@runtime_checkable
class FrozenModel(Protocol):
    """What the foundation's `predict` calls."""
    scope: Any
    digest: str
    config_digest: str
    seed: int

    def forecast(self, prefix: Prefix, scenario: str, rng: Any) -> Any: ...


@runtime_checkable
class Foundation(Protocol):
    """The calls of task file section 1.4, and the few helpers around them."""

    def visible_prefix(self, events: Iterable, parents: Iterable, cutoff: Any, intervention: Any, registry: Any) -> Prefix: ...

    def queries(self, records: Iterable, asset: Any = None) -> list: ...

    def training_targets(self, fit_scope: Any, query_ids: Sequence, label_registry: Labels, kind: str, definition: str) -> Any: ...

    def predict(self, prefix: Prefix, checkpoint: FrozenModel, scenario: str, rng: Any) -> Any: ...

    def seal(self, predictions: Iterable, run_manifest: Any, destination: Any) -> Any: ...

    def score(self, seal_path: Any, allowed_outcome_store: Any, protocol: Any) -> dict: ...
