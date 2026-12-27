"""One archive with every file that the training and scoring jobs open, and nothing else.

    python -B -m scripts.research.b.pack_for_ruche --config configs/research/b/tokens.yaml --out <folder>            (laptop: writes p14-b-data.tar and its list)
    python -B -m scripts.research.b.pack_for_ruche --check <folder with the unpacked archive>                         (Ruche: compares sizes and SHA-256)

The list is not written by hand: the loaders run once under an audit hook that notes what they open. Files keep their place below one of five roots, and
`jobs/research/b/env.sh` points the loaders to them (`P14_EXTRACTED`, `P14_WINDOWS`, `P14_COMMON_CACHE`, `HCDG_RAW`, `$P14_STATE/data`). No file is changed and no fit is started.
"""

import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path


OWN = (Path(__file__).resolve().parents[3], Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())  # the clone and the interpreter, which Ruche has itself


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def opened_by(action, roots, watch=()):
    """({file: (name of its root, relative path)} of everything that `action` opens below the roots, files that it opened below `watch` but outside all roots)"""
    seen, strange, active = {}, set(), [True]
    roots = {k: Path(v).resolve() for k, v in roots.items()}

    def hook(event, args):
        if active[0] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            for name, root in roots.items():
                if p.is_relative_to(root) and p.is_file():
                    seen[p] = (name, p.relative_to(root).as_posix())
                    return
            if any(p.is_relative_to(w) for w in watch) and not any(p.is_relative_to(w) for w in OWN) and p.is_file():
                strange.add(str(p))
    sys.addaudithook(hook)
    try:
        action()
    finally:
        active[0] = False
    return seen, sorted(strange)


def everything(config):
    """What the jobs do with data: open the cohorts, one recording of each kind, all label stores, settings and devices"""
    from p14_common import splits
    from wp13_evidence import config as settings
    from wp13_evidence import jobs, registry, targets
    world, read, answers = jobs.World(settings.load(config)), 0, 0
    for d, cohort in world.cohorts.items():
        first = {}
        for r in cohort.records:
            if r.event_id in cohort.payloads:
                first.setdefault((r.acquisition.modality, r.acquisition.view), r.event_id)
        for e in first.values():
            cohort.payloads[e].values
        read += len(first)
        answers += sum(len(list(cohort.load(t.kind, t.definition))) for t in registry.TASKS if t.covers(d))
    whole = targets.Supervision(splits.FitScope("development", world.assets, ()), world.cohorts.values(), None, world.assets)
    return dict(datasets=list(world.cohorts), assets=len(world.assets), kinds=read, answers=answers, labels={k: len(v) for k, v in whole.rows.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--out")
    p.add_argument("--check")
    o = p.parse_args()
    if o.check:
        folder = Path(o.check)
        rows = json.loads((folder / "files.json").read_text(encoding="utf-8"))["files"]
        bad = [r["path"] for r in rows if not (folder / r["path"]).is_file() or (folder / r["path"]).stat().st_size != r["bytes"] or sha256(folder / r["path"]) != r["sha256"]]
        print(f"{len(rows)} files, {len(bad)} missing or different" + "".join(f"\n  {b}" for b in bad[:20]))
        raise SystemExit(1 if bad else 0)
    from wp13_evidence import data
    from wp13_evidence import config as settings
    c = settings.load(o.config)
    roots = dict(data=c.data["root"], extracted=data.EXTRACTED, windows=data.WINDOWED, common=data.FRAMES, raw=os.environ.get("HCDG_RAW", "D:/Project14/data/raw/nonastreda"))
    said = {}
    files, strange = opened_by(lambda: said.update(everything(o.config)), roots, [Path(v).resolve().parents[1] for v in roots.values()])
    if strange:
        raise SystemExit("the loaders also open files that no root covers:\n  " + "\n  ".join(strange[:20]))
    for d in said["datasets"]:  # the arrays are mapped, so every prepared file of a data set goes along, opened or not
        files |= {q.resolve(): ("data", q.relative_to(Path(roots["data"])).as_posix()) for q in (Path(roots["data"]) / d).glob("*") if q.is_file()}
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(path=f"{root}/{rel}", bytes=p.stat().st_size, sha256=sha256(p)) for p, (root, rel) in sorted(files.items(), key=lambda kv: kv[1])]
    (out / "files.json").write_text(json.dumps(dict(about="files of the track B jobs, relative to the unpacked archive", **said, files=rows), indent=1) + "\n", encoding="utf-8")
    part = out / "p14-b-data.tar.part"
    with tarfile.open(part, "w") as t:
        t.add(out / "files.json", "files.json")
        for p, (root, rel) in sorted(files.items(), key=lambda kv: kv[1]):
            t.add(p, f"{root}/{rel}", recursive=False)
    part.replace(out / "p14-b-data.tar")
    digest = sha256(out / "p14-b-data.tar")
    (out / "p14-b-data.tar.sha256").write_text(f"{digest}  p14-b-data.tar\n", encoding="utf-8", newline="\n")
    print(json.dumps(dict(said, files=len(rows), megabytes=round(sum(r["bytes"] for r in rows) / 1e6), archive=str(out / "p14-b-data.tar"), sha256=digest), indent=1))


if __name__ == "__main__":
    main()
