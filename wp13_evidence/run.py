"""Command line of track B.

    python -m wp13_evidence.run --config configs/research/b/fixture.yaml --stage preflight
    python -m wp13_evidence.run --config configs/research/b/fixture.yaml --stage train --manifest <jobs.jsonl> --row 1
    python -m wp13_evidence.run --config configs/research/b/fixture.yaml --stage resume --manifest <jobs.jsonl>

A configuration with `version: v5` has the commands of `wp13_evidence.v5.cli`.

`preflight` checks the machine and writes the list of jobs. A row of the list is never changed: other code or settings give another list.
"""

import argparse
import json
import sys
from pathlib import Path

STAGES = ("preflight", "prepare", "simulate", "cache", "pretrain", "train", "teacher", "gain", "calibrate", "predict", "seal", "score", "detect", "ablate", "transfer", "explain", "report", "resume")
ROWS = ("pretrain", "train", "teacher", "gain", "calibrate", "predict", "seal", "score")
ROOT = Path(__file__).resolve().parent.parent


def parser():
    p = argparse.ArgumentParser(prog="python -m wp13_evidence.run", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML file of the campaign")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--manifest", help="list of jobs written by preflight")
    p.add_argument("--row", help="line of the list, counted from 0, or `all` for every line of the stage")
    p.add_argument("--shard", help="with --row all, or for transfer: i/n takes every n-th job, starting at i (array jobs)")
    p.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0")
    p.add_argument("--require-cuda", action="store_true", help="stop unless the job runs on a GPU")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stop-after", type=int, help="leave a fit after this many epochs; the same command goes on from there")
    p.add_argument("--limit", type=int, help="resume: at most this many jobs")
    p.add_argument("--task", help="explain: name of the task whose recordings are localized")
    return p


def code_digest():
    """Identity of the code behind a number: this package with its subpackages (V5 is one) and the foundation. Documents and tests do not enter."""
    from . import common
    files = sorted(p for d in ("wp13_evidence", "p14_common") for p in (ROOT / d).rglob("*.py"))
    return "code:" + common.contracts.digest({p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8").replace("\r\n", "\n") for p in files})[:20]


def preflight(config, device, require_cuda):
    """What is here and what is missing. A missing data set or encoder blocks the jobs that need it; nothing is replaced."""
    import torch
    from . import common, encoders, jobs, optim, registry
    optim.device_of(device, require_cuda)
    problems, found = [], dict(schema=common.contracts.SCHEMA_VERSION, versions=common.manifests.versions(), device=device, cuda=torch.cuda.is_available(), threads=torch.get_num_threads(), code=code_digest())
    if device.startswith("cuda"):
        found |= dict(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda, bf16=torch.cuda.is_bf16_supported())
    specs = registry.encoder_registry(ROOT / config.encoders["registry"])
    for kind in ("signal", "image", "text"):
        s = specs[config.encoders[kind]]
        if s.kind != kind:
            problems.append(f"{s.name} reads {s.kind}, not {kind}")
        if s.files:
            try:
                encoders._verified(s)
            except encoders.EncoderUnavailable as e:
                problems.append(str(e))
    world = jobs.World(config)
    for d in config.data["datasets"]:
        if d != "synthetic" and not (Path(config.data["root"]) / d / "items.json").exists():
            problems.append(f"{d} is not prepared (--stage prepare)")
    found["problems"] = problems
    base = Path(config.output) / config.name
    common.write(base / "preflight.json", json.dumps(found, indent=1) + "\n")
    if problems:
        raise SystemExit("blocked:\n  " + "\n  ".join(problems))
    rows = jobs.plan(config, world, found["code"])
    path = base / f"jobs-{config.digest[:8]}-{found['code'][5:13]}.jsonl"
    common.manifests.write_rows(path, rows)
    records = [r for c in world.cohorts.values() for r in c.records]
    splits = common.splits.split_manifest([jobs.to_scope(r.scope) for r in rows if r.stage in ("pretrain", "train") and not r.candidate and r.seed == config.seeds[0] and r.stage == "train"], records, "track b")
    common.write(base / f"splits-{config.digest[:8]}.json", json.dumps(splits) + "\n")
    if config.split["by"] != "asset":
        g = jobs.group_of(world, config.split["by"])
        common.write(base / "groups.json", json.dumps({str(f): dict(group=n, assets=[a.key for a in world.assets if g.get(a) == n]) for f, n in enumerate(sorted(set(g.values())))}, indent=1) + "\n")
    count = {s: sum(r.stage == s for r in rows) for s in ROWS}
    print(json.dumps(dict(manifest=str(path), jobs=len(rows), by_stage=count), indent=1))
    return path


def prepare(config):
    from . import data
    for d in config.data["datasets"]:
        folder = Path(config.data["root"]) / d
        if d == "synthetic" or (folder / "items.json").exists():
            print(f"{d}: nothing to do")
            continue
        data.PREPARE[d](folder)
        print(f"{d}: prepared in {folder}")


def simulate(config):
    """Writes the synthetic world of the configuration as an event manifest with its digests."""
    from . import common, jobs
    c = jobs.World(config).cohorts
    if "synthetic" not in c:
        raise SystemExit("the configuration has no synthetic data set")
    c = c["synthetic"]
    m = dict(common.manifests.event_manifest(c.records, c.links, c.registry), kind="fixture", world=config.data["world"], synthetic=True)
    m = dict(m, digest=common.contracts.digest({k: v for k, v in m.items() if k != "digest"}))
    path = Path(config.output) / config.name / f"world-{m['digest'][:8]}.json"
    common.write(path, json.dumps(m) + "\n")
    print(path)


def cache(config, device):
    """Native tokens of the pretrained encoders in every version that the campaign can read, computed on `device`"""
    from . import encoders, jobs, registry
    world = jobs.World(config)
    if config.encoders["cache"] is None:
        raise SystemExit("the configuration has no token cache")
    store = encoders.TokenCache(config.encoders["cache"])
    for kind, reader in world.readers.items():
        if reader.raw or reader.spec.name in ("patches", "words"):
            continue
        reader.device, asked = device, device == "cpu"
        for d, c in world.cohorts.items():
            layouts = {}
            for r in c.records:
                m = registry.KIND.get("text" if r.acquisition.view == "clause" else r.acquisition.modality)
                if r.acquisition.view != "clock" and m == kind and r.event_id in c.payloads:
                    layouts.setdefault(encoders.layout_key(c.payloads[r.event_id], reader), []).append(r.event_id)
            for n, (key, ids) in enumerate(sorted(layouts.items(), key=lambda kv: str(kv[0]))):
                if not asked:  # once per encoder. Rounding in bf16 alone moves the tokens of Qwen by 2% of their size, two different texts are 106% apart
                    asked, far = True, encoders.apart(reader, c.payloads[ids[0]])
                    print(f"{reader.spec.name}: tokens on {device} and on the CPU differ by {far:.1e} of their size", flush=True)
                    if not far < 0.1:
                        raise SystemExit(f"{reader.spec.name} computes something else on {device}: no token was written")
                for v in config.variants(kind):
                    store.build(f"{reader.spec.name}-{d}-{n}-{v}", reader, [lambda e=e: c.payloads[e] for e in ids], v)
        reader._net = None  # one encoder in memory at a time
    print("cache complete")


def one(config, rows, i, args, world):
    from . import jobs
    row = rows[i]
    if row.config_digest != config.digest:
        raise SystemExit("this list belongs to another configuration")
    if row.code != code_digest():
        raise SystemExit(f"this list was made with {row.code}; the code is now {code_digest()}. Write a new list with --stage preflight")
    s = jobs.Job(config, rows, row, world, args.device, args.stop_after).run()
    print(json.dumps(dict(row=i, stage=row.stage, arm=row.candidate, run_id=row.run_id, status=s["status"], result=s.get("result"))), flush=True)
    return s["status"]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    which = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    which.add_argument("--config")
    path = which.parse_known_args(argv)[0].config
    if path and Path(path).exists():
        from .v5 import config as fifth
        if fifth.version(path) == "v5":  # another set of stages; files without a version keep the commands of V3
            from .v5 import cli
            return cli.main(argv)
    args = parser().parse_args(argv)
    import torch
    torch.set_num_threads(args.threads)
    from . import common, config as settings, optim
    config = settings.load(args.config)
    optim.device_of(args.device, args.require_cuda)
    if args.stage == "preflight":
        return preflight(config, args.device, args.require_cuda)
    if args.stage in ("prepare", "simulate"):
        return globals()[args.stage](config)
    if args.stage == "cache":
        return cache(config, args.device)
    if not args.manifest:
        raise SystemExit(f"--stage {args.stage} needs --manifest")
    from . import jobs
    rows, world = common.manifests.read_rows(args.manifest), jobs.World(config)
    if args.stage in ROWS:
        if args.row is None:
            raise SystemExit("--row is needed: a number, or `all`")
        wanted = [i for i, r in enumerate(rows) if r.stage == args.stage] if args.row == "all" else [int(args.row)]
        if args.shard:
            part, whole = (int(v) for v in args.shard.split("/"))
            if args.row != "all" or not 0 <= part < whole:
                raise SystemExit("--shard i/n needs --row all and 0 <= i < n")
            wanted = wanted[part::whole]
        if any(rows[i].stage != args.stage for i in wanted):
            raise SystemExit(f"row {args.row} is a {rows[wanted[0]].stage} job, not {args.stage}")
        for i in wanted:
            one(config, rows, i, args, world)
        return None
    if args.stage == "resume":
        done = 0
        for i, r in enumerate(rows):
            if common.manifests.get_status(Path(config.output) / r.output)["status"] == "SUCCEEDED":
                continue
            if args.limit is not None and done >= args.limit:
                break
            if one(config, rows, i, args, world) != "SUCCEEDED":
                break
            done += 1
        return None
    from . import extras
    return getattr(extras, args.stage)(config, rows, world, args)


if __name__ == "__main__":
    sys.exit(main() and None)
