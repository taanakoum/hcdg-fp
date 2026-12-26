"""Published against measured working conditions, asset by asset. Reads settings and recordings only, no label.

    python -B scripts/research/b/check_conditions.py [--write docs/research/b/support/conditions.csv]

Rotation comes from the comb of lines of a turning cutter (`wp13_evidence/conditions.py`), stroke is the length of one recorded cut. The clock of the MATWI
recorder runs 1.2% off against its published speeds; the factor is estimated here from the sets that agree with the table and is reported, not applied.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def rows(dataset, root):
    from wp13_evidence import data
    c = data.cohort(dataset, root, True)
    found = defaultdict(lambda: defaultdict(list))
    for r in c.records:
        if r.event_id in c.payloads and r.acquisition.view == "raw" and r.acquisition.modality in ("force", "vibration"):
            for k, v in c.payloads.about(r.event_id).items():
                found[r.acquisition.asset][k].append(float(v))
    out = []
    for a in c.assets:
        m = found[a]
        x = np.array(m.get("rotation", []))
        said = c.context.get(a, {}).get("rotation")
        out.append(dict(asset=a.key, published_rpm=said, measured_rpm=float(np.median(x)) if len(x) else None, low=float(np.percentile(x, 5)) if len(x) else None, high=float(np.percentile(x, 95)) if len(x) else None,
                        recordings=len(x), ratio=float(np.median(x) / said) if len(x) and said else None, stroke_seconds=float(np.median(m["stroke_seconds"])) if m.get("stroke_seconds") else None))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="folder of the prepared data; default $P14_STATE/data")
    p.add_argument("--write", default=None)
    args = p.parse_args()
    import os
    from wp13_evidence import report
    root, out = args.root or Path(os.environ["P14_STATE"]) / "data", []
    for d in ("nonastreda", "matwi"):
        out += rows(d, root)
    r = np.array([v["ratio"] for v in out if v["ratio"]])
    factor = float(np.median(r))
    for v in out:
        v["agrees"] = None if v["ratio"] is None else bool(abs(v["ratio"] / factor - 1) < 0.005)
    text = report.table(out)
    if args.write:
        (ROOT / args.write).write_text(text, encoding="utf-8", newline="\n")
    print(text + json.dumps(dict(usual_ratio=factor, agree=sum(v["agrees"] is True for v in out), disagree=[v["asset"] for v in out if v["agrees"] is False])))


if __name__ == "__main__":
    main()
