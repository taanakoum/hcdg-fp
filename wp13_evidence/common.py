"""The shared foundation, loaded at the first use. A missing or older foundation is an error, never replaced by a stand-in."""

import importlib
import time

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


def patient(write, *args, **more):
    """On Windows another program (a scanner, an indexer) can hold a file for a moment, and the system then refuses to replace it. The writers of the
    foundation leave everything or nothing, so trying again is safe. Any other refusal is raised at once."""
    for i in range(8):
        try:
            return write(*args, **more)
        except PermissionError as e:
            if getattr(e, "winerror", None) not in (5, 32) or i == 7:
                raise
            time.sleep(0.05 * 2 ** i)


def write(path, text):
    return patient(_part("manifests").write_atomic, path, text)


def status(folder, state, **about):
    return patient(_part("manifests").set_status, folder, state, **about)


def checkpoint(path, blobs, about):
    return patient(_part("artifacts").save_checkpoint, path, blobs, about)


def seal(*args, **more):
    return patient(_part("api").seal, *args, **more)


def largest(values):
    """The largest of some distances, and infinity if one of them is no number: `max(0.0, nan)` is 0.0, so a check that uses it can pass on broken values"""
    values = [float(v) for v in values]
    return float("inf") if any(v != v for v in values) else max(values, default=0.0)


def __getattr__(name):
    """`common.contracts`, `common.replay`, ... and the six calls of the contract."""
    if name in PARTS:
        return _part(name)
    if name in ("visible_prefix", "encode_visible", "training_targets", "predict", "score"):
        return getattr(_part("api"), name)
    if name == "queries":
        return _part("replay").queries
    raise AttributeError(name)
