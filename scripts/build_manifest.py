"""Verify every source file and write manifest.json.

Raw files are checked against the publisher checksums in the dataset's MANIFEST.json, encoder files against the
checksums audited in WP09. Missing or different files are listed, never skipped silently.

    .venv/Scripts/python.exe -B -m scripts.build_manifest           # verify all bytes, then write
    .venv/Scripts/python.exe -B -m scripts.build_manifest --check   # verify all bytes, compare with the stored file
"""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from wp10_hcdg.adapters import source

ROOT, HMM = source.ROOT, source.HMM
COMMIT = "af87d7f4a4918c4976f34bdefe3d2b385c775f8f"
HANDBOOK = "docs/handbook/Project14_HCDG_FP_Complete_Implementation_Handbook.md"
HANDBOOK_SHA256 = "46e6f24ac8164b652973596acf81d5be20fcf0c040e644241230af030a01f953"
TABLES = ("forces_xyz_raw.mat", "labels.csv", "labels_reg.csv")
FOLDERS = ("tool", "chip", "work")


def verify_many(items):
    """items: (label, path, expected sha256). Returns (verified labels, problems)."""
    def one(item):
        label, path, expected = item
        if not Path(path).is_file():
            return label, "missing"
        return label, None if source.sha256(path) == expected else "checksum differs"
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, items))
    return [k for k, p in results if p is None], {k: p for k, p in results if p}


def digest(pairs):
    return hashlib.sha256("".join(f"{k} {v}\n" for k, v in sorted(pairs)).encode()).hexdigest()


def raw_data(problems):
    root = source.raw_root()
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    files = {k: v["sha256"] for k, v in manifest["files"].items() if k in TABLES or k.split("/")[0] in FOLDERS}
    for k in files:
        if manifest["files"][k]["publisher_sha256"] != files[k]:
            problems[k] = "local manifest differs from publisher checksum"
    ok, bad = verify_many([(k, root / k, v) for k, v in files.items()])
    problems.update(bad)
    # the WP01 release was derived from these same tool photos
    for r in source.release_file("native-source-index.json"):
        if files.get(r["image"]) != r["image_hash"]:
            problems[r["image"]] = "differs from the WP01 release index"
    return dict(citation=manifest["citation"], homepage=manifest["homepage"], licence=manifest["licence"],
                local_manifest_sha256=source.sha256(root / "MANIFEST.json"), verified_files=len(ok),
                tables={k: files[k] for k in TABLES},
                folders={d: dict(files=sum(k.startswith(d + "/") for k in files),
                                 digest=digest((k, v) for k, v in files.items() if k.startswith(d + "/")))
                         for d in FOLDERS})


def encoders(problems):
    """Encoders that core steps may use. Mantis is needed only for step 9 variants."""
    spec = json.loads((HMM / "configs/encoders.json").read_bytes())["encoders"]
    hub = Path(os.environ.get("HF_HUB_CACHE") or
               Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    out = {}
    for kind, e in spec.items():
        folder = hub / ("models--" + e["repo"].replace("/", "--")) / "snapshots" / e["revision"]
        ok, bad = verify_many([(f"encoder {kind}/{n}", folder / n, h) for n, h in e["files"].items()])
        state = "verified" if not bad else ("not downloaded" if set(bad.values()) == {"missing"} and not ok else "problem")
        out[kind] = dict(repo=e["repo"], revision=e["revision"], files=e["files"], local=state,
                         needed_from_step=9 if kind == "force" else 7)
        if state == "problem":
            problems.update(bad)
    return out


def labels(problems):
    folder = HMM / "labelsets/nonastreda-wear-v1"
    listed = json.loads((folder / "MANIFEST.json").read_bytes())
    folds, folds_sha = source.overlay_spec("folds.json")
    problems.update(verify_many([(f"label {n}", folder / n, h) for n, h in listed.items()]
                                + [("label folds.json", folds, folds_sha)])[1])
    wear = json.loads((folder / "wear.json").read_bytes())["trajectories"]
    blob = subprocess.run(["git", "rev-parse", "HEAD:labelsets/nonastreda-wear-v1/wear.json"], cwd=HMM, check=True,
                          capture_output=True, text=True).stdout.strip()
    return dict(path="external/HMM-model/labelsets/nonastreda-wear-v1/wear.json", git_blob=blob,
                sha256=listed["wear.json"], structure="trajectories -> tool -> rows in stored order",
                fields=sorted({k for rows in wear.values() for r in rows for k in r}),
                units=dict(tau_s="cutting seconds", wear_um="micrometres, raw reading",
                           wear_smoothed_um="micrometres, fitted curve; never a training target"),
                rows=sum(map(len, wear.values())),
                rows_per_tool={u: len(wear[u]) for u in sorted(wear, key=source.tool_order)},
                files=listed, folds=dict(path=folds.relative_to(ROOT).as_posix(), sha256=folds_sha))


def build():
    problems = {}
    release = json.loads((source.RELEASE / "release.json").read_bytes())["files"]
    problems.update(verify_many([(f"release {n}", source.RELEASE / n, h) for n, h in release.items()
                                 if n.startswith("nonastreda/")])[1])
    if source.sha256(ROOT / HANDBOOK) != HANDBOOK_SHA256:
        problems["handbook"] = "checksum differs"
    m = dict(manifest_version=1,
             handbook=dict(path=HANDBOOK, sha256=HANDBOOK_SHA256),
             submodule=dict(path="external/HMM-model", url="https://github.com/taanakoum/HMM-model", commit=COMMIT,
                            access="read-only", rights="the owner's own project"),
             labels=labels(problems), raw_data=raw_data(problems), encoders=encoders(problems),
             release=dict(path=source.RELEASE.relative_to(ROOT).as_posix(),
                          release_json_sha256=source.sha256(source.RELEASE / "release.json")),
             units=dict(exposure="cutting seconds in stored files; thousand cutting seconds inside the model",
                        wear="micrometres", force="newtons, as stated by WP06; not confirmed by the publisher page",
                        force_sampling_hz=1000),
             extraction=dict(
                 pass_duration="WP01 completed_pass_trim_20_5000_half: 20-sample RMS envelope of the three axes, "
                               "kept from first to last sample at or above half the median of the first 5000",
                 clock="WP01 non-gap-v1: durations summed over B1-B4 of each run; a missing run between recorded runs "
                       "adds four median durations of earlier passes",
                 shared_force="a recording shared by several passes is available only at the latest of them",
                 image_features="step 7", text_features="step 7"),
             missing_inputs=dict(
                 cutting_parameters="speed, feed, depth and material are not published",
                 capture_times="no wall-clock times; order comes from identifiers",
                 independent_operator_notes="none exist; text is generated from sensors",
                 repeated_wear_grades="none, so grading noise cannot be measured directly",
                 a1rww_forecasts="only summaries are stored; per-query forecasts stayed on the cluster",
                 wp09_full_distributions="stored A1rwWF forecasts hold mean, q05 and q95 only"),
             problems=problems)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    m, path = build(), ROOT / "manifest.json"
    text = json.dumps(m, indent=1, ensure_ascii=False) + "\n"
    if check:
        if text != path.read_text(encoding="utf-8"):
            raise SystemExit("manifest.json differs from the files on this machine")
    else:
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"raw files verified: {m['raw_data']['verified_files']}; encoders:",
          {k: v["local"] for k, v in m["encoders"].items()}, "; problems:", m["problems"] or "none")
    raise SystemExit(1 if m["problems"] else 0)


if __name__ == "__main__":
    main()
