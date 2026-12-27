"""Take the results of finished job lists off the cluster: everything that is needed to check them and to write them up, without checkpoints (V4, III.2).

    python -B -m scripts.research.a.pack_results --state $P14_STATE --lists $P14_STATE/v4/now --out $P14_STATE/v4/packed [--seals] [--weights ARM]
    python -B -m scripts.research.a.pack_results --verify p14-a-v4-<commit>-<time>.tar.gz [--unpack FOLDER]

In the archive: the lists, row, status, fit, audit and scores of every row, the reports, the studies, the pilot, the preflight, the summaries of the pools, and
manifest.json with the size and the SHA-256 of every file and the state of every row, unfinished and failed ones too. --seals adds the sealed forecasts, from which
the scores can be computed again. --weights ARM adds the checkpoints that the forecasts of that arm name. An archive is never overwritten.
"""

import argparse
import hashlib
import io
import json
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KEPT = ("row.json", "status.json", "fit.json", "audit.json")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def chosen(state, lists, seals=False, weights=()):
    """({name in the archive: file}, about)."""
    from p14_common import manifests
    state, lists, files, rows = Path(state), Path(lists).resolve(), {}, {}
    for p in sorted(lists.rglob("*")):
        if p.is_file():
            files[f"lists/{p.relative_to(lists).as_posix()}"] = p
            if p.suffix == ".jsonl":
                rows |= {r.run_id: r for r in manifests.read_rows(p)}
    states, named = {}, set()
    for i, r in sorted(rows.items()):
        where = state / "runs" / i
        states[i] = dict(stage=r.stage, arm=r.candidate, seed=r.seed, status=manifests.get_status(where)["status"])
        if not where.exists():
            continue
        take = [where / n for n in KEPT] + sorted((where / "scores").rglob("*")) + sorted(where.glob("*.md")) + sorted(p for p in where.glob("*.json") if p.name not in KEPT)
        if seals:
            take += sorted((where / "sealed").rglob("*"))
        files |= {f"runs/{i}/{p.relative_to(where).as_posix()}": p for p in take if p.is_file()}
        if r.candidate in weights and (where / "fit.json").exists():
            named |= set(strings(json.loads((where / "fit.json").read_text(encoding="utf-8")).get("checkpoints", {})))
    if weights:
        ends = [p.parent for p in sorted((state / "checkpoints").rglob("CHECKPOINT.json")) if json.loads(p.read_text(encoding="utf-8")).get("digest") in named]
        kept = [p for d in ends for p in sorted(d.iterdir()) if p.is_file()]
        if not kept:
            raise SystemExit(f"no checkpoint is named by the forecasts of {', '.join(weights)}")
        files |= {f"checkpoints/{p.relative_to(state / 'checkpoints').as_posix()}": p for p in kept}
    for part in ("v4/report", "v4/pilot", "pools", "studies"):
        files |= {f"{part}/{p.relative_to(state / part).as_posix()}": p for p in sorted((state / part).rglob("*")) if p.is_file() and p.suffix in (".json", ".jsonl", ".md", ".csv", ".txt")}
    files |= {f"v4/{n}": state / "v4" / n for n in ("preflight.json", "partition") if (state / "v4" / n).is_file()}
    return files, dict(rows=states, count=dict(Counter(v["status"] for v in states.values())), code=manifests.code_state(ROOT))


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def pack(state, lists, out, seals=False, weights=()):
    files, about = chosen(state, lists, seals, weights)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    goal = out / f"p14-a-v4-{(about['code'].get('commit') or 'none')[:8]}-{time.strftime('%Y%m%dT%H%M%S')}.tar.gz"
    if goal.exists():
        raise SystemExit(f"{goal} exists")
    part, listed = goal.with_name(goal.name + ".part"), {}
    with tarfile.open(part, "w:gz", compresslevel=6) as t:
        for name, p in files.items():
            data = p.read_bytes()  # what is hashed is what is packed, even if a job writes on
            listed[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            add(t, name, data)
        add(t, "manifest.json", (json.dumps(dict(about, seals=seals, weights=list(weights), files=listed), indent=1) + "\n").encode())
    part.replace(goal)
    digest = sha(goal)
    goal.with_name(goal.name + ".sha256").write_bytes(f"{digest}  {goal.name}\n".encode())
    return goal, about, listed


def add(t, name, data):
    i = tarfile.TarInfo(name)
    i.size, i.mode = len(data), 0o644
    t.addfile(i, io.BytesIO(data))


def verify(archive, unpack=None):
    """Problems of an archive. unpack: a folder that does not exist yet; every file is written only after its digest was right."""
    archive, bad = Path(archive), []
    side = archive.with_name(archive.name + ".sha256")
    if not side.exists():
        bad.append(f"{side.name} is missing")
    elif side.read_text(encoding="utf-8").split()[0] != sha(archive):
        return [f"{archive.name} does not have the digest of {side.name}: copy it again"]
    if unpack is not None and Path(unpack).exists():
        raise SystemExit(f"{unpack} exists; choose a new folder")
    with tarfile.open(archive, "r:gz") as t:
        found = {m.name: m for m in t.getmembers()}
        if "manifest.json" not in found:
            return bad + ["no manifest.json"]
        listed = json.loads(t.extractfile("manifest.json").read())["files"]
        bad += [f"{n}: not in the manifest" for n in sorted(set(found) - set(listed) - {"manifest.json"})] + [f"{n}: missing" for n in sorted(set(listed) - set(found))]
        for n in sorted(set(listed) & set(found)):
            parts = Path(n).parts
            if not found[n].isfile() or Path(n).is_absolute() or ".." in parts or ":" in n:
                bad.append(f"{n}: not a plain file inside the archive")
                continue
            data = t.extractfile(n).read()
            if hashlib.sha256(data).hexdigest() != listed[n]["sha256"]:
                bad.append(f"{n}: another digest")
            elif unpack is not None:
                goal = Path(unpack).joinpath(*parts)
                goal.parent.mkdir(parents=True, exist_ok=True)
                goal.write_bytes(data)
        if unpack is not None and not bad:
            (Path(unpack) / "manifest.json").write_bytes(t.extractfile("manifest.json").read())
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--state"), p.add_argument("--lists"), p.add_argument("--out")
    p.add_argument("--seals", action="store_true")
    p.add_argument("--weights", nargs="+", default=[], metavar="ARM")
    p.add_argument("--verify", metavar="ARCHIVE")
    p.add_argument("--unpack", metavar="FOLDER")
    a = p.parse_args(argv)
    if a.verify:
        bad = verify(a.verify, a.unpack)
        print("\n".join(bad) or f"{a.verify}: every file is as it was packed")
        return 1 if bad else 0
    if not (a.state and a.lists and a.out):
        p.error("--state, --lists and --out are needed")
    goal, about, listed = pack(a.state, a.lists, a.out, a.seals, a.weights)
    print(json.dumps(dict(archive=str(goal), megabytes=round(goal.stat().st_size / 2 ** 20, 1), files=len(listed), rows=about["count"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
