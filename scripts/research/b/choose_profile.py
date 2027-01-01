"""Two profiles were measured, with and without the shared GPU service (MPS). The better one becomes `profile.json`, and its numbers go into the files that a person would fill in by hand.

    python -B -m scripts.research.b.choose_profile <folder of the profiles> [--write]

Better: the larger number of updates per second that several joint fits reach together. `--write` also puts `workers` and `reserve_gb` into hardware.yaml and `flop_layers` into arms.yaml, the
only two files that may change after a passed check. They have to be committed afterwards; nothing is committed here.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FILES = ROOT / "configs" / "research" / "b" / "v5"


def choose(folder, name="b-v5-profile"):
    """(content of the better one, {file: updates per second})"""
    found = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (Path(folder) / f"{name}.json", Path(folder) / f"{name}-mps.json") if p.exists()}
    if not found:
        raise SystemExit(f"no profile in {folder}")
    if len({p["code"] for p in found.values()}) > 1:
        raise SystemExit("the two profiles were measured with different code")
    rate = {n: max(p["raw"].values(), default=0.0) for n, p in found.items()}
    best = max(found, key=lambda n: (rate[n], len(found[n].get("packs", {}))))
    packs = {}
    for n in sorted(found, key=lambda n: n == best):  # what only the other one has measured is better than a guess
        packs |= found[n].get("packs", {})
    return dict(found[best], chosen=best, packs=packs), rate


def fill(text, key, value):
    """The line `key: ...` with another value; the comment behind it stays"""
    new, n = re.subn(rf"^{key}:[^#\n]*?(?=\s*(#|$))", f"{key}: {value}", text, flags=re.M)
    if n != 1:
        raise SystemExit(f"{n} lines with {key}")
    return new


def write(profile, files=FILES):
    hardware, arms = files / "hardware.yaml", files / "arms.yaml"
    text = hardware.read_text(encoding="utf-8")
    if profile.get("workers"):
        text = fill(text, "workers", profile["workers"])
    old = dict(re.findall(r"(\w+): ([\d.]+)", re.search(r"^reserve_gb: \{(.*?)\}", text, re.M)[1]))
    sizes = old | {k: str(v) for k, v in profile["reserve_gb"].items()}
    text = fill(text, "reserve_gb", "{" + ", ".join(f"{k}: {v}" for k, v in sizes.items()) + "}")
    hardware.write_text(text, encoding="utf-8", newline="\n")
    arms.write_text(fill(arms.read_text(encoding="utf-8"), "flop_layers", profile["flop_layers"]), encoding="utf-8", newline="\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    best, rate = choose(a.folder)
    (Path(a.folder) / "profile.json").write_text(json.dumps(best, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(chosen=best["chosen"], updates_per_second=rate, mps=best["mps"], fits_at_once={f"{v['stage']}/{v['size']}": max(v["gain"], key=v["gain"].get) for v in best["packs"].values()},
                          flop_layers=best["flop_layers"], profile=str(Path(a.folder) / "profile.json")), indent=1))
    if a.write:
        write(best)
        print("hardware.yaml and arms.yaml are filled in. Commit them: the jobs run only what was committed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
