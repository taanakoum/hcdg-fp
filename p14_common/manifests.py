"""What was run, on what, from which code: immutable rows, keyed random streams and digests of protected files."""

import json
import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path

import numpy as np

from .contracts import SCHEMA_VERSION, ContractError, canonical, digest, plain

STATUS = ("PLANNED", "RUNNING", "SUCCEEDED", "FAILED", "BLOCKED")
REQUIREMENT = ("PLANNED", "IMPLEMENTED", "FIXTURE_PASSED", "CPU_CHECKED", "GPU_CHECKED", "EMPIRICALLY_EVALUATED", "BLOCKED", "FAILED")


def file_digest(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_atomic(path, text):
    """Write a file so that a reader sees all of it or none."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8", newline="\n")
    os.replace(part, path)


def stream(seed, **parts):
    """Independent random numbers for one purpose. The same seed and names give the same numbers on every machine and in any order of
    calls; any other name gives unrelated ones."""
    key = int(digest(dict(parts, seed=int(seed))), 16)
    return np.random.Generator(np.random.Philox(key=[key & (2 ** 64 - 1), (key >> 64) & (2 ** 64 - 1)]))


def stream_seed(seed, **parts):
    """The same as a 63-bit integer, for generators of other libraries."""
    return int(digest(dict(parts, seed=int(seed)))[:16], 16) & (2 ** 63 - 1)


def code_state(root):
    """Commit of the working tree and whether it differs from it."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), clean=git("status", "--porcelain", "--untracked-files=normal") == "")


def outside(root, allowed, base=None):
    """Changed paths (staged, unstaged, untracked and, with `base`, committed since it) that are not under an allowed prefix."""
    def git(*a):
        return subprocess.run(["git", "-c", "core.quotepath=off", *a], cwd=root, check=True, capture_output=True, text=True, encoding="utf-8").stdout
    paths = {v for v in git("diff", "--name-only", "--no-renames", "HEAD").splitlines()} | set(git("ls-files", "--others", "--exclude-standard").splitlines())
    if base:
        paths |= set(git("diff", "--name-only", "--no-renames", base, "HEAD").splitlines())
    return sorted(p for p in paths if not any(p == a or a.endswith("/") and p.startswith(a) for a in allowed)), sorted(paths)


def versions(names=("numpy", "scipy", "pyarrow", "pandas", "torch", "transformers")):
    out = dict(python=platform.python_version(), platform=platform.platform())
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


@dataclass(frozen=True)
class RunRow:
    """One job. Its ID is the digest of everything that determines its result, so a changed input is another job."""
    track: str
    stage: str
    config_digest: str
    scope: dict  # plain FitScope
    seed: int
    scenario: str = "natural"
    candidate: str = ""
    budget: dict = field(default_factory=dict)
    inputs: dict = field(default_factory=dict)  # name -> digest
    depends_on: tuple = ()  # run IDs
    code: str = ""  # commit
    output: str = ""  # relative to the artifact root; does not enter the ID
    schema: str = SCHEMA_VERSION

    @property
    def run_id(self):
        return digest({k: v for k, v in asdict(self).items() if k != "output"})[:16]

    def record(self):
        return dict(plain(asdict(self)), kind="run", run_id=self.run_id)


def write_rows(path, rows):
    """Freeze a job list. An existing list may only be written again if it is the same."""
    path, seen = Path(path), set()
    for r in rows:
        if r.run_id in seen:
            raise ContractError(f"job {r.run_id} is listed twice")
        seen.add(r.run_id)
    text = "".join(canonical(r.record()) + "\n" for r in rows)
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ContractError(f"{path} exists and differs; a job list is never changed, write a new one")
        return path
    write_atomic(path, text)
    return path


def read_rows(path):
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        d = json.loads(line)
        rid, kind = d.pop("run_id", None), d.pop("kind", None)
        d["depends_on"] = tuple(d["depends_on"])
        row = RunRow(**d)
        if kind != "run" or row.run_id != rid:
            raise ContractError(f"{path} line {n + 1}: the row was changed after it was written")
        out.append(row)
    return out


def set_status(folder, status, **about):
    """Machine-readable state of a job, next to its output."""
    if status not in STATUS:
        raise ContractError(f"unknown status {status!r}")
    if status in ("FAILED", "BLOCKED") and not about.get("reason"):
        raise ContractError(f"{status} needs a reason")
    write_atomic(Path(folder) / "status.json", json.dumps(plain(dict(about, status=status)), indent=1) + "\n")


def get_status(folder):
    p = Path(folder) / "status.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else dict(status="PLANNED")


def protected_manifest(root, patterns):
    """Digests of all files that this work must not change."""
    root, files = Path(root), {}
    for pattern in patterns:
        found = sorted(p for p in root.glob(pattern) if p.is_file())
        if not found:
            raise ContractError(f"no protected file matches {pattern}")
        files |= {p.relative_to(root).as_posix(): file_digest(p) for p in found}
    return dict(kind="protected_manifest", patterns=list(patterns), files=dict(sorted(files.items())), digest=digest(dict(sorted(files.items()))))


def compare_protected(before, after):
    a, b = before["files"], after["files"]
    return dict(changed=sorted(k for k in a.keys() & b.keys() if a[k] != b[k]), missing=sorted(a.keys() - b.keys()), added=sorted(b.keys() - a.keys()))


def event_manifest(records, links, registry):
    """Counts and digests of an event table."""
    from collections import Counter
    modality = Counter(r.acquisition.modality for r in records)
    out = dict(kind="event_manifest", dataset=registry.dataset, registry=plain(registry), registry_digest=registry.digest, events=len(records),
               links=len(links), assets=len({r.acquisition.asset for r in records}), by_modality=dict(sorted(modality.items())),
               roles=dict(sorted(Counter(k.role for k in links).items())),
               records_digest=digest(sorted((plain(r) for r in records), key=lambda r: r["acquisition"]["event_id"])),
               links_digest=digest(sorted([k.child, k.parent, k.role] for k in links)))
    return dict(out, digest=digest(out))


def validate(path):
    """Problems of a stored manifest of any kind; empty when it is sound."""
    path = Path(path)
    if path.suffix == ".jsonl":
        try:
            rows = read_rows(path)
        except (ContractError, TypeError, KeyError, json.JSONDecodeError) as e:
            return [str(e)]
        known = {r.run_id for r in rows}
        return [f"{r.run_id} depends on unknown job {d}" for r in rows for d in r.depends_on if d not in known]
    d = json.loads(path.read_text(encoding="utf-8"))
    kind, body = d.get("kind"), {k: v for k, v in d.items() if k != "digest"}
    if kind == "protected_manifest":
        return [] if d.get("digest") == digest(d["files"]) else ["the digest does not match the file list"]
    if kind == "split_manifest":
        out = [] if d.get("digest") == digest(body) else ["the digest does not match the content"]
        for s in d["splits"]:
            keys = {k: {a["name"] for a in s[k]} for k in ("fit", "predict", "sealed")}
            if keys["fit"] & (keys["predict"] | keys["sealed"]):
                out.append(f"fold {s['fold']}: an asset is fitted and held out")
        return out
    if kind in ("event_manifest", "audit", "fixture"):
        return [] if d.get("digest") == digest(body) else ["the digest does not match the content"]
    return [f"unknown manifest kind {kind!r}"]
