"""Table of the transfer study (E8) from its stored cohorts.

    python -B scripts/research/a/transfer_table.py      reads $P14_STATE/studies/transfer-*.json, writes docs/research/a/results/transfer.{json,md}
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from p14_common import manifests  # noqa: E402
from wp12_research import run  # noqa: E402

MEANING = dict(local="reference tools only", pooled="reference tools and the other cohorts in one fit", source="other cohorts only", partial="other cohorts, population moved towards the reference tools",
               aligned="other cohorts, population moved onto the reference tools")


def main():
    files = sorted((run.state() / "studies").glob("transfer-*.json"))
    parts = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if len({p["target"] for p in parts}) != len(parts) or len({json.dumps(p["settings"], sort_keys=True) for p in parts}) != 1:
        raise SystemExit("the stored cohorts do not belong to one study")
    body = dict(source={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}, computed_by=[p["code"] for p in parts], settings=parts[0]["settings"],
                fits={p["target"]: p["fit"] for p in parts}, summary=[r for p in parts for r in p["summary"]], code=manifests.code_state(ROOT))
    out = ["# Does the wear law carry over between data sets (E8)?", "", "Written by `scripts/research/a/transfer_table.py`. Wear readings only, no sensors. Score: energy score of the wear changes 200, 400 and 800 s ahead,",
           "lower is better. Gain: score of `local` minus score of the method on the same tools and reference sets, with a 95% interval over tools; positive means that borrowing helps.", "",
           *(f"- `{k}`: {v}" for k, v in MEANING.items()), "- `-neural`: the same with a learned drift", ""]
    for p in parts:
        out += [f"## {p['target']}", "", "| Reference tools | Method | Score | 90% coverage at 400 s | Gain | 95% interval | Tools better |", "|---:|---|---:|---:|---:|---|---:|"]
        for r in p["summary"]:
            gain = "| - | - | - |" if "gain" not in r else f"| {r['gain']:+.3f} | {r['interval'][0]:+.3f} to {r['interval'][1]:+.3f} | {r['improved']}/{r['tools']} |"
            out.append(f"| {r['k']} | `{r['method']}` | {r['energy']:.3f} | {r['covered']:.2f} {gain}")
        out.append("")
    where = ROOT / "docs/research/a/results"
    manifests.write_atomic(where / "transfer.json", json.dumps(body, indent=1) + "\n")
    manifests.write_atomic(where / "transfer.md", "\n".join(out))
    print(where / "transfer.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
