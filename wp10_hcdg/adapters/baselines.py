"""Stored WP09 forecasts, mapped to our queries. Outer-test forecasts stay sealed until step 10."""

import json

from . import outcomes, source

FILE = source.HMM / "docs/v8/A1rwWF/posthoc_forecasts.json"
SHA256 = "17b000d87f4c660ee267720c2652c16f92994224777966c6da5d481b660c2c73"
METHODS = {"A1rwWF": "M0 raw", "A1rwWF+M3": "M3 constant-gain RUL-clock filter"}
SEAL = source.ROOT / "data/predictions/SEAL.json"  # written when our own outer forecasts are frozen


def stored(method, role="inner"):
    """{(fold, tool): dict(events, mean, median, lo, hi, lo_cal, hi_cal)} in query order.

    The files hold no median, so the mean stands in for it. `lo`/`hi` are the model's own 5% and 95% points, and
    `*_cal` the ones WP09 recalibrated on inner data.
    """
    if role == "outer" and not SEAL.exists():
        raise PermissionError("Outer-test forecasts are sealed until our own predictions are frozen (step 10)")
    queries = {}
    for q in outcomes.read_store("queries"):
        if q["protocol"] == "power-110":
            queries.setdefault(q["tool_id"], []).append(q["event_id"])
    out = {}
    for key, f in source.read_verified(FILE, SHA256)[METHODS[method]][role].items():
        fold, tool = key.split("|")
        events = queries[f"nonastreda/{tool}"]
        if len(events) != len(f["x"]):
            raise ValueError(f"{method} {key}: {len(f['x'])} forecasts for {len(events)} queries")
        out[int(fold), f"nonastreda/{tool}"] = dict(events=events, mean=f["x"], median=f["x"],
                                                    **{k: f[k] for k in ("lo", "hi", "lo_cal", "hi_cal")})
    return out
