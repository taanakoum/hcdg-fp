"""Sealed predictions, caches and checkpoints. Nothing here is ever overwritten.

A seal is a folder: predictions.jsonl (one record per forecast), arrays.parquet (its distributions, joined by a key), manifest.json
(the job that made it) and SEAL.json (digests of the three). It is written beside its destination and moved there in one step.
"""

import dataclasses
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import metrics
from .contracts import SCHEMA_VERSION, ContractError, Prediction, Unsupported, canonical, digest, plain
from .manifests import RunRow, file_digest

ARRAYS = pa.schema([("forecast", pa.string()), ("name", pa.string()), ("shape", pa.list_(pa.int64())), ("values", pa.list_(pa.float64()))])
FILES = ("predictions.jsonl", "arrays.parquet", "manifest.json")


def forecast_key(p):
    """Foreign key between a forecast and its arrays."""
    return digest([p["query_id"], p["model_digest"], p["config_digest"], p["seed"], p["scenario"], p["scope"]])[:24]


def seal(predictions, run_manifest, destination):
    """Freeze predictions together with the job that made them. Returns the path; an existing destination is refused."""
    destination = Path(destination)
    if destination.exists():
        raise PermissionError(f"{destination} exists; a sealed forecast is never replaced")
    if not isinstance(run_manifest, RunRow):
        raise ContractError("a seal needs the row of the job manifest")
    predictions = list(predictions)
    if not predictions:
        raise ContractError("nothing to seal")
    lines, arrays, seen = [], [], set()
    for p in predictions:
        if not isinstance(p, Prediction):
            raise ContractError("only Predictions can be sealed")
        d, own = {f.name: plain(getattr(p, f.name)) for f in dataclasses.fields(p) if f.name != "arrays"}, p.arrays
        d["asset"] = p.asset.key
        d["key"], d["schema"] = forecast_key(d), SCHEMA_VERSION
        if d["key"] in seen:
            raise ContractError(f"{p.query_id} is forecast twice")
        seen.add(d["key"])
        d["arrays"] = sorted(own)
        lines.append(canonical(d))
        arrays += [dict(forecast=d["key"], name=k, shape=list(np.shape(v)), values=np.asarray(v, float).ravel()) for k, v in sorted(p.arrays.items())]
    part = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.part")
    part.mkdir(parents=True)
    try:
        (part / FILES[0]).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        pq.write_table(pa.Table.from_pylist(arrays, schema=ARRAYS), part / FILES[1])
        (part / FILES[2]).write_text(canonical(run_manifest.record()) + "\n", encoding="utf-8", newline="\n")
        body = dict(schema=SCHEMA_VERSION, run_id=run_manifest.run_id, forecasts=len(lines), files={n: file_digest(part / n) for n in FILES})
        (part / "SEAL.json").write_text(json.dumps(dict(body, digest=digest(body)), indent=1) + "\n", encoding="utf-8", newline="\n")
        os.rename(part, destination)
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
    return destination


@dataclass(frozen=True, eq=False)
class Sealed:
    path: Path
    predictions: tuple
    manifest: dict
    digest: str
    _arrays: dict
    verified: bool = True

    def arrays(self, p):
        return self._arrays.get(p["key"], {})


def open_seal(path):
    """Read sealed predictions after checking every digest."""
    path = Path(path)
    if not (path / "SEAL.json").exists():
        raise PermissionError(f"{path} is not sealed")
    s = json.loads((path / "SEAL.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in s.items() if k != "digest"}
    if digest(body) != s["digest"] or set(s["files"]) != set(FILES) or any(file_digest(path / n) != d for n, d in s["files"].items()):
        raise ContractError(f"{path} was changed after it was sealed")
    if s["schema"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise ContractError(f"{path} has schema {s['schema']}, this code reads {SCHEMA_VERSION}")
    rows = tuple(json.loads(line) for line in (path / FILES[0]).read_text(encoding="utf-8").splitlines())
    arrays, keys = {}, {r["key"] for r in rows}
    for r in pq.read_table(path / FILES[1]).to_pylist():
        if r["forecast"] not in keys:
            raise ContractError(f"array {r['name']} belongs to no forecast")
        arrays.setdefault(r["forecast"], {})[r["name"]] = np.array(r["values"], float).reshape(r["shape"])
    for r in rows:
        if sorted(arrays.get(r["key"], {})) != r["arrays"]:
            raise ContractError(f"{r['query_id']}: arrays are missing")
    return Sealed(path, rows, json.loads((path / FILES[2]).read_text(encoding="utf-8")), s["digest"], arrays)


@dataclass(frozen=True)
class Protocol:
    """What is scored. kind and definitions name the outcomes; `metric` is 'event', 'path' or a function (prediction, arrays, outcome or
    {definition: outcome}, protocol) -> {score: value}."""
    name: str
    kind: str
    definitions: tuple
    metric: object = "event"
    eligible: tuple | None = None  # query IDs fixed before scoring; default: every query with an outcome
    scale: tuple | None = None  # one positive number per definition, from training assets only
    horizons: tuple = (300.0, 600.0)


def event_metric(p, arrays, outcome, protocol):
    """Remaining life: error of the mean, 90% interval, log score on the stored grid, Brier score at fixed horizons."""
    s, edges = arrays["survival"], arrays["survival_edges"]
    status, y = outcome.status, outcome.value
    out = {}
    if status == "observed":
        lo, hi = p["point"]["q05"], p["point"]["q95"]
        out = dict(absolute_error=None if p["point"]["mean"] is None else abs(p["point"]["mean"] - y),
                   signed_error=None if p["point"]["mean"] is None else p["point"]["mean"] - y,
                   covered=None if None in (lo, hi) else float(lo <= y <= hi), width=None if None in (lo, hi) else hi - lo,
                   interval_score=None if None in (lo, hi) else float(metrics.interval_score(lo, hi, y)))
    lower = y if status == "observed" else outcome.lower
    out["log_score"], floored = metrics.event_log_score(s, edges, status, lower, outcome.upper)
    out["floored"] = float(floored)
    for h in protocol.horizons:
        out[f"brier_{h:g}"] = metrics.brier(s, edges, h, status, lower, outcome.upper)
    return out


def path_metric(p, arrays, outcomes, protocol):
    """Future wear changes at the gaps that were really observed.

    arrays: grid [G] in cutting seconds after the query, change [M, G] latent wear minus the anchor, noise [M, J] error of the change at each
    horizon. The forecast does not know the gaps; it is read off its own path here.
    """
    grid, change, noise = arrays["grid"], arrays["change"], arrays["noise"]
    y, gap = np.full(len(protocol.definitions), np.nan), np.full(len(protocol.definitions), np.nan)
    for j, d in enumerate(protocol.definitions):
        if d in outcomes and outcomes[d].status == "observed":
            y[j], gap[j] = outcomes[d].value, outcomes[d].at - p["exposure"]
    ok = np.isfinite(y)
    if np.any(gap[ok] > grid[-1]) or np.any(gap[ok] <= 0):
        raise Unsupported("gap_outside_path")
    x = np.full((len(change), len(y)), 0.0)
    for j in np.flatnonzero(ok):
        i = int(np.clip(np.searchsorted(grid, gap[j], side="right") - 1, 0, len(grid) - 2))
        w = (gap[j] - grid[i]) / (grid[i + 1] - grid[i])
        x[:, j] = (1 - w) * change[:, i] + w * change[:, i + 1] + noise[:, j]
    scale = np.ones(len(y)) if protocol.scale is None else np.asarray(protocol.scale, float)
    out = dict(energy=metrics.energy_score(x, y, ok, scale), variogram=metrics.variogram_score(x, y, ok, scale), coordinates=float(ok.sum()))
    for j, d in enumerate(protocol.definitions):
        lo, hi = np.quantile(x[:, j], [0.05, 0.95])
        out |= {f"crps_{d}": metrics.crps(x[:, j], y[j]) if ok[j] else None, f"absolute_error_{d}": float(abs(x[:, j].mean() - y[j])) if ok[j] else None,
                f"covered_{d}": float(lo <= y[j] <= hi) if ok[j] else None, f"width_{d}": float(hi - lo) if ok[j] else None}
    return out


METRICS = dict(event=event_metric, path=path_metric)


def score(seal_path, allowed_outcome_store, protocol):
    """Join a verified seal with the outcomes and score it. A score that one outcome cannot give is None there and is averaged over the
    queries that support it, with their number; a failed forecast makes every average of its asset None."""
    s = open_seal(seal_path)
    metric = METRICS[protocol.metric] if isinstance(protocol.metric, str) else protocol.metric
    by = {d: allowed_outcome_store.open(s, protocol.kind, d) for d in protocol.definitions}
    if protocol.metric == "path":
        joined = {}
        for d, rows in by.items():
            for q, o in rows.items():
                joined.setdefault(q, {})[d] = o
        plainly = {q: next(iter(v.values())) for q, v in joined.items()}
    else:
        if len(protocol.definitions) != 1:
            raise ContractError("an event is scored under one definition at a time")
        joined = plainly = by[protocol.definitions[0]]
    rows, names = [], {}
    for p, o in metrics.join(s.predictions, plainly, protocol.eligible):
        v = None if p["failed"] else metric(p, s.arrays(p), joined[p["query_id"]], protocol)
        rows.append(dict(query_id=p["query_id"], asset=p["asset"], seed=p["seed"], exposure=p["exposure"], failed=p["failed"], scores=v))
        names |= dict.fromkeys(v or {})
    summary = {}
    for n in names:
        use = [dict(asset=r["asset"], seed=r["seed"], value=None if r["scores"] is None else r["scores"][n]) for r in rows
               if r["scores"] is None or r["scores"].get(n) is not None]
        summary[n] = dict(metrics.average(use), queries=len(use))
    return dict(protocol=protocol.name, seal=s.digest, run_id=s.manifest["run_id"], queries=len(rows), failed=sum(r["scores"] is None for r in rows),
                summary=summary, rows=rows)


# caches and checkpoints

KEY_FIELDS = ("partition", "fit_scope", "data", "revision", "encoder", "cutoff", "source_mask", "preprocessing")


def cache_key(**parts):
    """Key of a cached result. Every field must be given, `None` where it does not apply, so that nobody forgets one."""
    if set(parts) != set(KEY_FIELDS):
        raise ContractError(f"a cache key needs exactly {', '.join(KEY_FIELDS)}")
    return digest(parts)


class ArrayCache:
    """Arrays under full keys. A damaged entry is an error, not a miss."""

    def __init__(self, root):
        self.root = Path(root)

    def get(self, key, make):
        path, note = self.root / key[:2] / f"{key}.npz", self.root / key[:2] / f"{key}.sha256"
        if path.exists() and note.exists():
            if file_digest(path) != note.read_text(encoding="utf-8").strip():
                raise ContractError(f"cache entry {key} is damaged")
            with np.load(path, allow_pickle=False) as f:
                return {k: f[k] for k in f.files}
        out = {k: np.asarray(v) for k, v in make().items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{key}.{uuid.uuid4().hex[:8]}.part.npz")
        np.savez_compressed(part, **out)
        d = file_digest(part)
        os.replace(part, path)
        note.write_text(d + "\n", encoding="utf-8")
        return out


def save_checkpoint(path, blobs, about):
    """Immutable checkpoint: named byte strings with a header that names the scope, code, configuration and parents."""
    path = Path(path)
    if path.exists():
        raise PermissionError(f"{path} exists; a checkpoint is never replaced")
    for k in ("scope", "config_digest", "code", "schema"):
        if k not in about:
            raise ContractError(f"a checkpoint needs {k}")
    part = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.part")
    part.mkdir(parents=True)
    for k, v in blobs.items():
        (part / k).write_bytes(v)
    body = dict(about=plain(about), files={k: file_digest(part / k) for k in sorted(blobs)})
    (part / "CHECKPOINT.json").write_text(json.dumps(dict(body, digest=digest(body)), indent=1) + "\n", encoding="utf-8", newline="\n")
    os.rename(part, path)
    return digest(body)


def load_checkpoint(path, expect=None):
    """(blobs, about, digest). expect: header fields that must agree, for example the scope digest."""
    path = Path(path)
    if not (path / "CHECKPOINT.json").exists():
        raise FileNotFoundError(f"no checkpoint at {path}")
    head = json.loads((path / "CHECKPOINT.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in head.items() if k != "digest"}
    if digest(body) != head["digest"] or any(file_digest(path / k) != d for k, d in head["files"].items()):
        raise ContractError(f"checkpoint {path} is damaged")
    wrong = {k: (head["about"].get(k), v) for k, v in (expect or {}).items() if head["about"].get(k) != plain(v)}
    if wrong:
        raise ContractError([f"checkpoint {path}: {k} is {a!r}, expected {b!r}" for k, (a, b) in wrong.items()])
    return {k: (path / k).read_bytes() for k in head["files"]}, head["about"], head["digest"]
