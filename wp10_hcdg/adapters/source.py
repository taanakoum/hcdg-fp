"""Verified, read-only loading of label-free inputs."""

import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HMM = ROOT / "external/HMM-model"
RELEASE = HMM / "artifacts/wp01/releases/ac0d595d6273a04d3004056e5a62db24691516a9fdffbdff752efdd562951c40"
PASS_ID = re.compile(r"(T[1-9]\d*)R([1-9]\d*)B([1-4])(?:/end|/image)?")


def raw_root():
    """Folder with the raw Nonastreda files. Set HCDG_RAW on another machine."""
    return Path(os.environ.get("HCDG_RAW", "D:/Project14/data/raw/nonastreda"))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_verified(path, expected):
    """JSON content of a file whose bytes must match `expected`."""
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")
    return json.loads(data)


def overlay_spec(name):
    """(path, sha256) that WP09 registers for a Nonastreda overlay file."""
    spec = json.loads((HMM / "configs/wp09.json").read_bytes())["release_overlay"]["nonastreda"][name]
    return HMM / spec["file"], spec["sha256"]


def release_file(name):
    """Content of a Nonastreda file from the hash-locked WP01 release."""
    files = json.loads((RELEASE / "release.json").read_bytes())["files"]
    return read_verified(RELEASE / "nonastreda" / name, files[f"nonastreda/{name}"])["content"]


def parse_pass(identifier):
    """'T1R2B3/end' -> ('T1', 2, 3)."""
    m = PASS_ID.fullmatch(identifier)
    if not m:
        raise ValueError(f"Not a Nonastreda pass identifier: {identifier!r}")
    return m[1], int(m[2]), int(m[3])


def tool_order(tool):
    return int(tool[1:])
