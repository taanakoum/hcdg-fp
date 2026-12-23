"""Scoring. The only package module that joins forecasts with outcomes; forecasts never import it.

A forecast for one tool is a dict of equally long lists: events, mean, median, lo, hi (5% and 95% points) and,
where the model gives a full distribution, `survival` with P(remaining life > edge) at each edge of BIN_EDGES.
Point and interval metrics come from WP09's own `recompute.per_tool`, called unchanged.
"""

import hashlib
import json

import numpy as np

from .adapters import hmm, outcomes

PRIMARY = "power-110"
BIN = 60.0  # seconds; predeclared in D-009
BIN_EDGES = np.arange(0.0, 15000.0 + BIN, BIN)
FLOOR = 1e-12  # smallest probability used in a log score; how often it is hit is reported
TINY = 1e-6  # WP09's scorer takes logarithms of the median and limits, which may be zero


def truth(protocol=PRIMARY):
    """{tool: {event: remaining seconds}} for the frozen scored queries."""
    out = {}
    for q in outcomes.read_store("queries"):
        if q["protocol"] == protocol:
            out.setdefault(q["tool_id"], {})[q["event_id"]] = q["rul_s"]
    return out


def tool_scores(f, y):
    """Metrics of one tool. f: forecast dict; y: {event: remaining seconds}. Every query must be forecast."""
    missing = set(y) - set(f["events"])
    if missing:
        raise ValueError(f"{len(missing)} queries have no forecast, e.g. {sorted(missing)[0]}")
    p = dict(f, **{k: np.maximum(f[k], TINY).tolist() for k in ("lo", "median", "hi")})
    base = hmm.module("wp09.recompute").per_tool(p, y, 1.0)
    i = [k for k, e in enumerate(f["events"]) if e in y]
    t = np.array([y[f["events"][k]] for k in i])
    mean, lo, hi = (np.asarray(f[k], float)[i] for k in ("mean", "lo", "hi"))
    out = dict(n=len(i), mae=base["mae"], mae_median=float(np.mean(abs(np.asarray(f["median"], float)[i] - t))),
               bias=float(np.mean(mean - t)), near_end_mae=base["near"], coverage90=base["cov"],
               width=float(np.mean(hi - lo)), interval_score=base["score"])
    if "survival" in f:
        s = np.asarray(f["survival"], float)[i]
        j = np.minimum((t // BIN).astype(int), len(BIN_EDGES) - 2)
        mass = s[np.arange(len(i)), j] - s[np.arange(len(i)), j + 1]
        out |= dict(log_score=float(np.mean(-np.log(np.maximum(mass, FLOOR)))), floored=int(np.sum(mass < FLOOR)))
    return out


def equal_tool(scores):
    """Mean over tools of each tool's mean over the folds that forecast it. scores: {(fold, tool): metrics}."""
    tools = {}
    for (_, tool), m in scores.items():
        tools.setdefault(tool, []).append(m)

    def mean(ms, k):
        v = [m[k] for m in ms if m.get(k) is not None]
        return float(np.mean(v)) if v else None
    keys = [k for k in next(iter(scores.values())) if k not in ("n", "floored")]
    per_tool = {t: {k: mean(ms, k) for k in keys} for t, ms in tools.items()}
    total = {k: mean(per_tool.values(), k) for k in keys}
    if "floored" in next(iter(scores.values())):
        total["floored"] = sum(m["floored"] for m in scores.values())
    return dict(total, tools=len(tools), per_tool=per_tool)


def evaluate(forecasts, protocol=PRIMARY):
    """forecasts: {(fold, tool): forecast}. Equal-tool summary with the per-tool table."""
    y = truth(protocol)
    return equal_tool({k: tool_scores(f, y[k[1]]) for k, f in forecasts.items()})


def paired(a, b, metric="mae"):
    """Per-tool differences a - b with WP09's tool bootstrap. a, b: results of `evaluate` on the same splits."""
    tools = sorted(a["per_tool"])
    if tools != sorted(b["per_tool"]):
        raise ValueError("the two results cover different tools")
    d = {t: a["per_tool"][t][metric] - b["per_tool"][t][metric] for t in tools}
    without = {t: float(np.mean([v for u, v in d.items() if u != t])) for t in tools}
    return dict(hmm.module("wp09.score").boot(list(d.values())), per_tool=d, leave_one_tool_out=without)


def risk(f, horizon):
    """Probability of crossing within `horizon` seconds, a multiple of the bin width, at every forecast."""
    return 1 - np.asarray(f["survival"], float)[:, int(round(horizon / BIN))]


def alarm(events, signal, y, level):
    """First alert of one tool: signal >= level at a scored query. Definitions of WP09 (D-041)."""
    left = [y[e] for e, v in zip(events, signal) if e in y and v >= level]  # in pass order
    if not left:
        return dict(missed=True, lead_s=None, premature=False)
    return dict(missed=False, lead_s=float(left[0]), premature=bool(left[0] > 900))


def alarm_curve(signals, y, levels):
    """signals: {(fold, tool): (events, signal)}. Per level: shares of misses and premature alerts, and the lead."""
    out = []
    for level in levels:
        tools = {}
        for (_, tool), (events, signal) in signals.items():
            tools.setdefault(tool, []).append(alarm(events, signal, y[tool], level))
        lead = [np.mean([a["lead_s"] for a in v if not a["missed"]]) for v in tools.values() if any(not a["missed"] for a in v)]
        out.append(dict(level=float(level), missed=float(np.mean([np.mean([a["missed"] for a in v]) for v in tools.values()])),
                        premature=float(np.mean([np.mean([a["premature"] for a in v]) for v in tools.values()])),
                        mean_lead_s=float(np.mean(lead)) if lead else None))
    return out


def controls(split, protocol=PRIMARY):
    """WP09's constant and elapsed-life controls, fitted on the split's fit tools only."""
    rule, threshold = protocol.split("-")
    ends = {r["tool_id"]: r["endpoint_s"] for r in outcomes.read_store("endpoints")
            if r["rule"] == rule and r["threshold_um"] == float(threshold)}
    queries = [q for q in outcomes.read_store("queries") if q["protocol"] == protocol]
    life = float(np.mean([ends[t] for t in split.fit]))
    rul = float(np.mean([np.mean([q["rul_s"] for q in queries if q["tool_id"] == t]) for t in split.fit]))
    mine = [q for q in queries if q["tool_id"] == split.predict]
    events = [q["event_id"] for q in mine]

    def point(values):
        return dict(events=events, mean=values, median=values, lo=values, hi=values)
    return dict(elapsed=point([max(0.0, life - q["exposure_s"]) for q in mine]), constant=point([rul] * len(mine)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(folder, **about):
    """Freeze the prediction files of a folder: SEAL.json holds their digests. A sealed folder cannot be sealed again."""
    target = folder / "SEAL.json"
    if target.exists():
        raise PermissionError("these predictions are already sealed")
    files = {p.name: digest(p) for p in sorted(folder.glob("*.json"))}
    if not files:
        raise ValueError("nothing to seal")
    target.write_text(json.dumps(dict(about, files=files), indent=1) + "\n", encoding="utf-8", newline="\n")
    return files


def sealed(folder):
    """The predictions of a sealed folder by file name. Any change since sealing is an error."""
    target = folder / "SEAL.json"
    if not target.exists():
        raise PermissionError("predictions are scored only after they are sealed")
    files = json.loads(target.read_text(encoding="utf-8"))["files"]
    if files != {p.name: digest(p) for p in sorted(folder.glob("*.json")) if p.name != "SEAL.json"}:
        raise ValueError("the predictions changed after they were sealed")
    return {n: json.loads((folder / n).read_text(encoding="utf-8")) for n in files}
