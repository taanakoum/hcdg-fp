"""The shared foundation, loaded at the first use. A missing or older foundation is an error, never replaced by a stand-in."""

import importlib

SCHEMA = "p14-common/1."
PARTS = ("contracts", "replay", "lineage", "splits", "labels", "manifests", "artifacts", "metrics", "adapters", "api")


class FoundationMissing(ImportError):
    """p14_common is not installed or has another schema. Real jobs stop here."""


def _part(name):
    try:
        contracts = importlib.import_module("p14_common.contracts")
    except ModuleNotFoundError as e:
        raise FoundationMissing(f"the shared foundation is needed for this step: {e}") from e
    if not contracts.SCHEMA_VERSION.startswith(SCHEMA):
        raise FoundationMissing(f"foundation schema {contracts.SCHEMA_VERSION}, this package needs {SCHEMA}x")
    return importlib.import_module(f"p14_common.{name}")


def __getattr__(name):
    """`common.contracts`, `common.replay`, ... and the six calls of the contract."""
    if name in PARTS:
        return _part(name)
    if name in ("visible_prefix", "encode_visible", "training_targets", "predict", "seal", "score"):
        return getattr(_part("api"), name)
    if name == "queries":
        return _part("replay").queries
    raise AttributeError(name)
