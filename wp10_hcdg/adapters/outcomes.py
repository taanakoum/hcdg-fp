"""Wear readings and endpoints. For training targets, audits and the evaluator only; never for runtime code."""

import json

from . import source


def _manifest_file(name):
    folder = source.HMM / "labelsets/nonastreda-wear-v1"
    files = json.loads((folder / "MANIFEST.json").read_bytes())
    files = files.get("files", files)
    entry = files[name]
    return source.read_verified(folder / name, entry if isinstance(entry, str) else entry["sha256"])


def wear():
    """{tool: [rows in stored order]} with event_id, tau_s, wear_um (raw reading) and wear_smoothed_um."""
    return dict(sorted(_manifest_file("wear.json")["trajectories"].items(), key=lambda kv: source.tool_order(kv[0])))


def endpoints(threshold_um, kind="power"):
    """{tool: endpoint in cutting seconds} at a registered threshold."""
    field = {"power": "endpoint_s", "isotonic": "endpoint_iso_s"}[kind]
    tails = [t for t in _manifest_file("targets.json")["tails"] if t["threshold_um"] == threshold_um]
    if not tails:
        raise ValueError(f"No registered endpoint at {threshold_um} um")
    return {t["tool"]: t[field] for t in tails}
