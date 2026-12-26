"""Command line of the shared layer.

    python -m p14_common.cli audit --config configs/research/common/audit.yaml [--out DIR] [--full]
    python -m p14_common.cli validate --manifest PATH [PATH ...]
    python -m p14_common.cli protect --config configs/research/common/audit.yaml --out FILE | --against FILE
    python -m p14_common.cli boundary --allow p14_common/ docs/research/common/ [--base COMMIT]
    python -m p14_common.cli fixture [--out DIR]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import adapters, manifests, synthetic
from .contracts import SCHEMA_VERSION, ContractError, digest, plain

ROOT = Path(__file__).resolve().parents[1]


def config(path):
    import yaml
    c = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    need = {"schema", "protected", "expected_events", "datasets", "encoders", "caches"}
    if set(c) != need:
        raise ContractError(f"{path}: fields differ: missing {sorted(need - set(c))}, unknown {sorted(set(c) - need)}")
    if c["schema"] != SCHEMA_VERSION:
        raise ContractError(f"{path} is written for {c['schema']}, this is {SCHEMA_VERSION}")
    return c


def place(text, manifest=None):
    """A path in which ${NAME:default} stands for an environment variable."""
    import re
    return Path(re.sub(r"\$\{(\w+):([^}]*)\}", lambda m: os.environ.get(m[1], m[2]), text))


def _files(spec, full):
    """State of the listed files: present, digest as registered or not checked."""
    out = []
    for f in spec:
        path = place(f["path"])
        row = dict(path=str(path), present=path.exists(), needed_for=f.get("needed_for"), made_by=f.get("made_by"))
        if path.is_dir():
            row["files"] = sum(p.is_file() for p in path.rglob("*"))
            row["ok"] = f.get("files") in (None, row["files"])
        elif path.exists():
            row["bytes"] = path.stat().st_size
            small = row["bytes"] < 5e7
            row["sha256"] = manifests.file_digest(path) if small or full else None
            row["ok"] = None if row["sha256"] is None or "sha256" not in f else row["sha256"] == f["sha256"]
        else:
            row["ok"] = False
        out.append(row)
    return out


def _encoders(names, full):
    registered = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["encoders"]
    hub = place("${HF_HUB_CACHE:" + str(Path.home() / ".cache/huggingface/hub") + "}")
    out = {}
    for n in names:
        s = registered[n]
        folder = hub / f"models--{s['repo'].replace('/', '--')}" / "snapshots" / s["revision"]
        files = {f: (manifests.file_digest(folder / f) == d if full or (folder / f).stat().st_size < 5e7 else None) if (folder / f).exists() else False
                 for f, d in s["files"].items()}
        out[n] = dict(repo=s["repo"], revision=s["revision"], folder=str(folder), present=folder.exists(), files=files)
    return out


def _gpu():
    if not shutil.which("nvidia-smi"):
        return None
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip().splitlines() if r.returncode == 0 else None


def audit(c, out, full=False):
    """Inventory of the assets that are really here, and the event and split manifests made from them."""
    from .splits import split_manifest
    out.mkdir(parents=True, exist_ok=True)
    problems, datasets = [], {}
    for name, d in c["datasets"].items():
        files = _files(d["files"], full)
        entry = dict(licence=d["licence"], source=d["source"], units=d["units"], sampling_hz=d["sampling_hz"], labels=d["labels"], identity=d["identity"],
                     clock=d["clock"], missing=d["missing"], files=files)
        problems += [f"{name}: {f['path']} is {'missing' if not f['present'] else 'different'}; needed for {f['needed_for']}, made by {f['made_by']}"
                     for f in files if f["ok"] is False]
        try:
            records, links = adapters.records_of(name)
        except (OSError, ContractError) as e:
            problems.append(f"{name}: no event table: {e}")
            datasets[name] = dict(entry, events=None)
            continue
        from .contracts import check_records
        bad = check_records(records, links)
        problems += [f"{name}: {b}" for b in bad[:20]]
        m = manifests.event_manifest(records, links, adapters.REGISTRIES[name])
        manifests.write_atomic(out / f"events-{name}.json", json.dumps(m, indent=1) + "\n")
        datasets[name] = dict(entry, events=m["by_modality"], assets=m["assets"], manifest=m["digest"])
        want = c["expected_events"].get(name)
        if want and want != m["by_modality"]:
            problems.append(f"{name}: events {m['by_modality']} differ from the registered {want}")
        if name == "nonastreda":
            for role, n in (("outer", 10), ("inner", 90), ("registered_inner", 40)):
                s = split_manifest(adapters.scopes(role), records, "historical development splits; every new result on these tools is exploratory")
                if len(s["splits"]) != n:
                    problems.append(f"{role}: {len(s['splits'])} splits instead of {n}")
                manifests.write_atomic(out / f"splits-{role}.json", json.dumps(s, indent=1) + "\n")
    encoders = _encoders(c["encoders"], full)
    problems += [f"encoder {n}: {f} is {'missing' if v is False and not Path(e['folder'], f).exists() else 'different'}" for n, e in encoders.items()
                 for f, v in e["files"].items() if v is False]
    caches = _files(c["caches"], full)
    problems += [f"cache {f['path']} is {'missing' if not f['present'] else 'different'}; made by {f['made_by']}" for f in caches if f["ok"] is False]
    protected = manifests.protected_manifest(ROOT, c["protected"])
    manifests.write_atomic(out / "protected.json", json.dumps(protected, indent=1) + "\n")
    body = dict(kind="audit", schema=SCHEMA_VERSION, code=manifests.code_state(ROOT), versions=manifests.versions(), gpu=_gpu(), full=full, datasets=datasets,
                encoders=encoders, caches=caches, protected=protected["digest"], problems=problems)
    manifests.write_atomic(out / "manifest.json", json.dumps(plain(dict(body, digest=digest(body))), indent=1) + "\n")
    return body


def fixture(out=None):
    """Canonical digests of the synthetic cohorts and the scores of a plain reference forecast on them."""
    from .testing import reference_run
    body = dict(kind="fixture", schema=SCHEMA_VERSION, synthetic=True, cohorts={e: synthetic.cohort(e).digest for e in ("null", "positive")},
                reference={e: reference_run(e) for e in ("null", "positive")})
    body = dict(body, digest=digest(body))
    if out:
        manifests.write_atomic(Path(out) / "fixture.json", json.dumps(plain(body), indent=1) + "\n")
    return body


def main(argv=None):
    p = argparse.ArgumentParser(prog="p14_common.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--config", required=True)
    a.add_argument("--out", help="default: $P14_STATE/manifests")
    a.add_argument("--full", action="store_true", help="also check files above 50 MB")
    v = sub.add_parser("validate")
    v.add_argument("--manifest", required=True, nargs="+")
    t = sub.add_parser("protect")
    t.add_argument("--config", required=True)
    g = t.add_mutually_exclusive_group(required=True)
    g.add_argument("--out")
    g.add_argument("--against")
    b = sub.add_parser("boundary")
    b.add_argument("--allow", required=True, nargs="+", help="files, or folders ending in /")
    b.add_argument("--base", help="also check everything committed since this commit")
    f = sub.add_parser("fixture")
    f.add_argument("--out")
    o = p.parse_args(argv)
    if o.command == "audit":
        out = o.out or os.environ.get("P14_STATE") and Path(os.environ["P14_STATE"]) / "manifests"
        if not out:
            p.error("give --out or set P14_STATE; results never go into the repository")
        body = audit(config(o.config), Path(out), o.full)
        for n, d in body["datasets"].items():
            print(n, d["events"], d.get("assets"), "assets")
        print("\n".join(["problems:", *body["problems"]]) if body["problems"] else "no problems")
        return 1 if body["problems"] else 0
    if o.command == "validate":
        bad = {m: manifests.validate(m) for m in o.manifest}
        for m, v in bad.items():
            print(m, "sound" if not v else v)
        return int(any(bad.values()))
    if o.command == "protect":
        now = manifests.protected_manifest(ROOT, config(o.config)["protected"])
        if o.out:
            if Path(o.out).exists():
                raise PermissionError(f"{o.out} exists")
            manifests.write_atomic(o.out, json.dumps(now, indent=1) + "\n")
            print(len(now["files"]), "files", now["digest"])
            return 0
        d = manifests.compare_protected(json.loads(Path(o.against).read_text(encoding="utf-8")), now)
        print(json.dumps(d))
        return int(any(d.values()))
    if o.command == "boundary":
        bad, paths = manifests.outside(ROOT, o.allow, o.base)
        print(f"{len(paths)} changed paths, {len(bad)} outside the allowed ones", *bad, sep="\n")
        return int(bool(bad))
    body = fixture(o.out)
    print(json.dumps(plain(body), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
