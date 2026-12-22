"""Wear readings and endpoints. For training targets, audits and the evaluator only; never for runtime code."""

import json

import pyarrow as pa

from .. import contracts
from . import source

STORE = source.ROOT / "data/outcomes"
_text, _real = pa.string(), pa.float64()
# Rows are keyed by the event IDs of data/events. Smoothed wear is left out: it is never a training target.
SCHEMAS = dict(
    wear=contracts.schema(event_id=(_text, False), tool_id=(_text, False), exposure_s=(_real, False),
                           wear_um=(_real, False)),
    endpoints=contracts.schema(tool_id=(_text, False), threshold_um=(_real, False), rule=(_text, False),
                                status=(_text, False), endpoint_s=(_real, False), registered=(pa.bool_(), False)),
    targets=contracts.schema(event_id=(_text, False), tool_id=(_text, False), exposure_s=(_real, False),
                              rul_s=(_real, True), eligible=(pa.bool_(), False)),
    # one frozen list of scored forecasts per endpoint definition; "power-110" is the primary one
    queries=contracts.schema(protocol=(_text, False), event_id=(_text, False), tool_id=(_text, False),
                             exposure_s=(_real, False), rul_s=(_real, False)))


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


def build_store():
    """{table: rows} for data/outcomes, from the registered label files."""
    clock = {r["event_id"]: r["tau_s"] for r in source.read_verified(*source.overlay_spec("inputs.json"))["content"]}
    name = "nonastreda/{}".format
    readings = [dict(event_id=name(r["event_id"].split("/")[0] + "/tool_photo"), tool_id=name(tool),
                     exposure_s=r["tau_s"], wear_um=r["wear_um"]) for tool, rows in wear().items() for r in rows]
    tails = sorted(_manifest_file("targets.json")["tails"],
                   key=lambda t: (source.tool_order(t["tool"]), t["threshold_um"]))
    ends = [dict(tool_id=name(t["tool"]), threshold_um=t["threshold_um"], rule=rule, status=t["endpoint_kind"],
                 endpoint_s=t[field], registered=t["primary"] and rule == "power")
            for t in tails for rule, field in (("power", "endpoint_s"), ("isotonic", "endpoint_iso_s"))]
    landmarks = source.read_verified(*source.overlay_spec("targets.json"))["content"]["landmarks"]
    targets = [dict(event_id=name(r["event_id"]), tool_id=name(source.parse_pass(r["event_id"])[0]),
                    exposure_s=clock[r["event_id"]], rul_s=r["rul_s"], eligible=r["rul_valid"])
               for r in landmarks if r["event_id"].endswith("/end")]
    return dict(wear=readings, endpoints=ends, targets=targets)


def build_queries():
    """Pass ends before each tool's endpoint. The primary list must equal WP09's registered eligibility."""
    store = build_store()
    out = []
    for e in store["endpoints"]:
        for t in store["targets"]:
            if t["tool_id"] == e["tool_id"] and t["exposure_s"] < e["endpoint_s"]:
                out.append(dict(protocol=f"{e['rule']}-{e['threshold_um']:.0f}", event_id=t["event_id"],
                                tool_id=t["tool_id"], exposure_s=t["exposure_s"],
                                rul_s=e["endpoint_s"] - t["exposure_s"]))
    registered = {t["event_id"] for t in store["targets"] if t["eligible"]}
    if {r["event_id"] for r in out if r["protocol"] == "power-110"} != registered:
        raise ValueError("the primary query list differs from the registered eligibility")
    return out


def read_store(name):
    return contracts.read(STORE / f"{name}.parquet", SCHEMAS[name])
