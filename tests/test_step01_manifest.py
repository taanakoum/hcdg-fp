"""Step 1: every source file on this machine has the recorded bytes."""

import json

from scripts import build_manifest
from wp10_hcdg.adapters import source


def test_manifest_matches_all_source_files():
    stored = json.loads((source.ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert stored["problems"] == {}
    assert json.loads(json.dumps(build_manifest.build())) == stored


def test_missing_and_altered_files_are_reported(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.write_bytes(b"a"), bad.write_bytes(b"b")
    h = source.sha256(good)
    ok, problems = build_manifest.verify_many([("good", good, h), ("bad", bad, h), ("gone", tmp_path / "x", h)])
    assert ok == ["good"] and problems == {"bad": "checksum differs", "gone": "missing"}
