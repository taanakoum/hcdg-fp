"""Length of the MATWI recordings per tool, in samples, from every twelfth file.

    .venv/Scripts/python.exe -B -m scripts.audit_matwi_passes

Writes docs/hcdg/results/step-11-matwi-passes.json, which wp11_fleet.data uses as exposure per pass.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from scripts.run_heads import RESULTS
from wp11_fleet.data import RAW


def lines(path):
    with open(path, "rb") as f:
        return sum(b.count(b"\n") for b in iter(lambda: f.read(1 << 20), b""))


if __name__ == "__main__":
    with open(RAW / "matwi/sets.csv", encoding="utf-8-sig") as f:
        feed = {int(r[""].split()[1]): r["Vf"] for r in csv.DictReader(f)}
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for k in sorted(feed):
            n = list(pool.map(lines, sorted((RAW / f"matwi/Set{k}").rglob("*.csv"))[5::12]))
            out[k] = dict(files=len(n), samples=float(np.median(n)), lowest=min(n), highest=max(n), feed=feed[k])
            print(k, out[k])
    (RESULTS / "step-11-matwi-passes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
