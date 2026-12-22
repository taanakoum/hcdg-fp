"""Reproduce the lag-difference table of handbook I.1 from the pinned wear readings, and extend it.

Adds the same table per tool and for readings before each registered endpoint (90, 110, 130 um).
Descriptive only: pairs overlap and all tools were examined before.

    .venv/Scripts/python.exe -B -m scripts.audit_wear_lags
"""

import json
import statistics as st

from wp10_hcdg.adapters import outcomes, source

OUT = source.ROOT / "docs/hcdg/audits/wear_lags.json"
LAGS = range(1, 10)
# lag: (pairs, same B, negative, median gap s, median change um), as printed in handbook I.1
HANDBOOK = {1: (502, 0, 189, 96.95, 2.74), 2: (492, 0, 163, 193.79, 4.28), 3: (482, 0, 122, 290.763, 6.145),
            4: (472, 472, 1, 387.44, 7.63), 5: (462, 0, 73, 484.355, 12.145), 6: (452, 0, 73, 581.091, 14.580),
            7: (442, 0, 38, 677.931, 14.825), 8: (432, 432, 0, 774.83, 16.95), 9: (422, 0, 36, 871.718, 21.075)}


def lag_row(trajectories, lag):
    pairs = [(a, b) for rows in trajectories.values() for a, b in zip(rows, rows[lag:])]
    if not pairs:
        return None
    change = [b["wear_um"] - a["wear_um"] for a, b in pairs]
    gap = [b["tau_s"] - a["tau_s"] for a, b in pairs]
    if min(gap) <= 0:
        raise ValueError("Exposure does not increase along a stored trajectory")
    same = sum(source.parse_pass(a["event_id"])[2] == source.parse_pass(b["event_id"])[2] for a, b in pairs)
    negative = sum(c < 0 for c in change)
    return dict(lag=lag, pairs=len(pairs), same_b=same, negative=negative, negative_fraction=negative / len(pairs),
                median_gap_s=st.median(gap), median_change_um=st.median(change))


def table(trajectories):
    return [r for r in (lag_row(trajectories, lag) for lag in LAGS) if r]


def handbook_differences(rows):
    """Lags whose counts or medians disagree with the handbook beyond its printed rounding."""
    bad = []
    for r in rows:
        pairs, same, negative, gap, change = HANDBOOK[r["lag"]]
        if (r["pairs"], r["same_b"], r["negative"]) != (pairs, same, negative) \
                or abs(r["median_gap_s"] - gap) > 0.0051 or abs(r["median_change_um"] - change) > 0.0051:
            bad.append(r["lag"])
    return bad


def main():
    wear = outcomes.wear()
    full = table(wear)
    result = dict(source="labelsets/nonastreda-wear-v1/wear.json", all_readings=full,
                  handbook_disagreements=handbook_differences(full),
                  negative_same_b_pairs=[[a["event_id"], b["event_id"], round(b["wear_um"] - a["wear_um"], 4)]
                                         for rows in wear.values() for a, b in zip(rows, rows[4:])
                                         if b["wear_um"] < a["wear_um"]],
                  per_tool={u: table({u: rows}) for u, rows in wear.items()}, before_endpoint={})
    for threshold in (90.0, 110.0, 130.0):
        end = outcomes.endpoints(threshold)
        result["before_endpoint"][f"{threshold:.0f}"] = table(
            {u: [r for r in rows if r["tau_s"] < end[u]] for u, rows in wear.items()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("lag pairs same_B negative fraction gap_s change_um")
    for r in full:
        print(f"{r['lag']:3} {r['pairs']:5} {r['same_b']:6} {r['negative']:8} {r['negative_fraction']:8.4f} "
              f"{r['median_gap_s']:7.3f} {r['median_change_um']:7.3f}")
    for w, rows in result["before_endpoint"].items():
        print(f"before {w} um:", " ".join(f"{r['lag']}:{r['negative']}/{r['pairs']}" for r in rows))
    print("disagreements with handbook:", result["handbook_disagreements"] or "none")


if __name__ == "__main__":
    main()
