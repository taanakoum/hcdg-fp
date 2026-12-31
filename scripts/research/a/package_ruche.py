"""One folder with everything that track A needs on Ruche: code, pinned submodule, raw data, weights, installer, runbook. Nothing is sent anywhere.

    python -B -m scripts.research.a.package_ruche --out D:/Project14/p14-parallel/handoff-a/ruche [--raw FOLDER]

Only committed code is packed. Weights are compared with their registered digests first, and only the registered files are taken. Files that are there already
and have not changed are not packed again. SHA256SUMS is checked by install.sh on the other side.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BRANCH, SUBMODULE = "step-20-a-neural-generative", "external/HMM-model"


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(goal, files):
    """files: {name in the archive: path}. The same files give the same bytes: no times, owners or order of the disk."""
    listed = json.dumps(sorted((n, p.stat().st_size, p.stat().st_mtime_ns) for n, p in files.items()))
    note = goal.with_name(f".{goal.name}.json")
    if goal.exists() and note.exists() and note.read_text(encoding="utf-8") == listed:
        return
    with tarfile.open(goal, "w", format=tarfile.PAX_FORMAT) as t:
        for n in sorted(files):
            info = tarfile.TarInfo(n)
            info.size, info.mode = files[n].stat().st_size, 0o644
            with open(files[n], "rb") as f:
                t.addfile(info, f)
    note.write_text(listed, encoding="utf-8")


def bundle(goal, cwd, ref):
    if goal.exists() and ref in git("bundle", "list-heads", str(goal), cwd=cwd):
        return
    git("bundle", "create", str(goal), *(["HEAD"] if cwd != ROOT else [BRANCH]), cwd=cwd)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--raw", type=Path, default=Path("D:/Project14/data/raw/nonastreda"))
    a = p.parse_args(argv)
    from wp12_research import encoders
    if git("status", "--porcelain") or git("rev-parse", "--abbrev-ref", "HEAD") != BRANCH:
        print(f"commit first, on {BRANCH}: only committed code is packed", file=sys.stderr)
        return 1
    from scripts.research.a import conformance
    if open_ := conformance.problems()[0]:
        print("the plan is not met, or not proven for this code:\n" + "\n".join(open_), file=sys.stderr)
        return 1
    commit, pinned = git("rev-parse", "HEAD"), git("rev-parse", f"HEAD:{SUBMODULE}")
    if git("rev-parse", "HEAD", cwd=ROOT / SUBMODULE) != pinned:
        print(f"{SUBMODULE} is not at {pinned}", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    bundle(a.out / "p14-a.bundle", ROOT, commit)
    bundle(a.out / "hmm-model.bundle", ROOT / SUBMODULE, pinned)
    pack(a.out / "nonastreda.tar", {f"nonastreda/{f.relative_to(a.raw).as_posix()}": f for f in a.raw.rglob("*") if f.is_file()})
    weights = {}
    for name, e in encoders.registry().items():
        folder = encoders.files(name)
        weights |= {f"hub/models--{e['repo'].replace('/', '--')}/snapshots/{e['revision']}/{f}": folder / f for f in e["files"]}
    pack(a.out / "weights.tar", weights)
    for source, name in ((ROOT / "scripts/research/a/ruche_install.sh", "install.sh"), (ROOT / "docs/research/a/v4/RUCHE_RUNBOOK.md", "RUCHE_RUNBOOK.md")):
        (a.out / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    names = ("p14-a.bundle", "hmm-model.bundle", "nonastreda.tar", "weights.tar", "install.sh", "RUCHE_RUNBOOK.md")
    sums = {n: digest(a.out / n) for n in names}
    (a.out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8", newline="\n")
    print(json.dumps(dict(folder=str(a.out), commit=commit, submodule=pinned, megabytes={n: round((a.out / n).stat().st_size / 1e6, 1) for n in names}, files=dict(raw=sum(1 for f in a.raw.rglob("*") if f.is_file()), weights=len(weights))), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
