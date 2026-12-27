"""One archive with everything that is read after a campaign, and a list with its digests. Weights stay on the cluster.

    python -B -m scripts.research.b.collect_results --list <jobs.jsonl> --out <folder> [--seals]          (Ruche)
    python -B -m scripts.research.b.collect_results --check <archive.tar.gz> --into <new folder>           (laptop: unpacks and compares)

In the archive: the list and its book, the tables of the report, the scores, status and history of every fit, disagreement of the teachers, audits, what the
forecasts stood on, use of the GPUs and the failures. `--seals` adds the forecasts themselves, which are large.
"""

import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

SMALL = ("status.json", "history.json", "means.json", "disagreement.json", "between.json", "index.json", "gradient_audit.json", "gradient_audit.parquet", "support.json", "records.jsonl", "regions.jsonl")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def wanted(listing, seals=False):
    """Files of a campaign that somebody reads, relative to the folder of its list"""
    listing = Path(listing).resolve()
    root, book = listing.parent, json.loads(listing.with_suffix(".book.json").read_text(encoding="utf-8"))
    base = root / book["name"]
    out = {listing, listing.with_suffix(".book.json"), *root.glob(f"jobs-{book['name']}-*"), *root.glob("*-profile*.json"), *base.glob("*.json")}
    for folder in ("scores", *(p.name for p in base.glob("report-*"))):
        out |= {p for p in (base / folder).rglob("*") if p.is_file()}
    out |= {*base.glob("farm/usage-*.csv"), *base.glob("farm/failed/*/*.json"), *(base / "farm" / "logs" / f"{p.name}.log" for p in base.glob("farm/failed/*"))}
    for line in listing.read_text(encoding="utf-8").splitlines():
        folder = root / json.loads(line)["output"]
        out |= {folder / n for n in SMALL} | {folder / "audit" / n for n in SMALL}
        if seals:
            out |= {p for p in (folder / "seal").rglob("*") if p.is_file()}
    return root, sorted(p for p in out if p.is_file())


def pack(listing, out, seals=False):
    root, files = wanted(listing, seals)
    name = json.loads(Path(listing).with_suffix(".book.json").read_text(encoding="utf-8"))["name"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = {p.relative_to(root).as_posix(): digest(p) for p in files}
    index = out / f"{name}-results.json"
    index.write_text(json.dumps(dict(name=name, files=table), indent=1) + "\n", encoding="utf-8")
    path = out / f"{name}-results.tar.gz"
    with tarfile.open(path, "w:gz", compresslevel=5) as t:
        t.add(index, "FILES.json")
        for p in files:
            t.add(p, p.relative_to(root).as_posix())
    said = digest(path)
    path.with_suffix(".sha256").write_text(f"{said}  {path.name}\n", encoding="utf-8")
    print(json.dumps(dict(archive=str(path), files=len(files), bytes=path.stat().st_size, sha256=said), indent=1))
    return path


def check(archive, into):
    """Unpacks into a new folder and compares every file with the list"""
    archive, into = Path(archive), Path(into)
    said = archive.with_suffix(".sha256")
    if said.exists() and said.read_text(encoding="utf-8").split()[0] != digest(archive):
        raise SystemExit("the archive is not the one that was packed: copy it again")
    into.mkdir(parents=True)
    with tarfile.open(archive) as t:
        t.extractall(into, filter="data")
    table = json.loads((into / "FILES.json").read_text(encoding="utf-8"))["files"]
    wrong = [n for n, d in table.items() if not (into / n).exists() or digest(into / n) != d]
    if wrong:
        raise SystemExit(f"{len(wrong)} files differ, first {wrong[0]}")
    print(f"{len(table)} files are as they were packed; the report is in {next(iter(sorted(into.glob('*/report-*'))), 'no report yet')}")
    return into


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list")
    p.add_argument("--out")
    p.add_argument("--seals", action="store_true")
    p.add_argument("--check")
    p.add_argument("--into")
    a = p.parse_args(argv)
    if a.check and a.into and not (a.list or a.out or a.seals):
        return check(a.check, a.into)
    if a.list and a.out and not (a.check or a.into):
        return pack(a.list, a.out, a.seals)
    p.error("either --list and --out, or --check and --into")


if __name__ == "__main__":
    sys.exit(main() and None)
