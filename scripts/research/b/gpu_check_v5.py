"""Does a GPU compute the numbers of V5 that a CPU computes? Runs in the first job on a cluster, before anything is trained in mixed precision.

    python -m scripts.research.b.gpu_check_v5 --out <folder>             on a GPU
    python -m scripts.research.b.gpu_check_v5 --out <folder> --rehearse  on a CPU, tiny: says nothing about a GPU, only that this file runs

Plan, III.2: "Pilot small deterministic CPU and CUDA float64 inputs before mixed precision ... Target initial deterministic float64 agreement within 1e-7 absolute and 1e-5 relative ... For
stochastic agreement compare independent replicates with Monte Carlo errors. Investigate discrepancies rather than raising tolerance after seeing results." One network per kind of arithmetic,
random weights, synthetic recordings, the same random draws on both devices: forecasts, laws of the gain, weights of the experts, losses and gradients.
"""

import argparse
import copy
import dataclasses
import json
import os
import platform
import time
from pathlib import Path

import torch

from scripts.research.b.gpu_check import ROOT, build
from wp13_evidence import common, optim
from wp13_evidence.v5 import config, design, model, objectives, train

ABSOLUTE, RELATIVE = 1e-7, 1e-5  # of the plan
HALF = 0.05  # nats: largest difference of the loss of a query between bf16 and float32
SIGMA = 4.0  # standard errors between two sets of independent draws
ARMS = ("v5", "v4", "v5-latent", "v5-cde", "v5-release", "v5-life-flow", "v5-life-grid", "v5-wear-flow", "v5-flow", "v5-hurdle", "v5-rank16")  # one of each kind of arithmetic


def apart(a, b):
    """Largest difference in units of what the plan allows: above 1 the devices disagree. b is the reference"""
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    if a.shape != b.shape or not torch.equal(torch.isfinite(a), torch.isfinite(b)):
        return float("inf")
    ok = torch.isfinite(b)
    return float(((a - b).abs()[ok] / (ABSOLUTE + RELATIVE * b.abs()[ok])).max()) if bool(ok.any()) else 0.0


def numbers(net, study, batch, noise, weights, grad=True):
    """{name: tensor} of everything that a device computes for one batch"""
    masks = torch.arange(-1, 8).expand(len(batch), -1)
    with torch.set_grad_enabled(grad):
        out = net(batch, masks, noise=noise, draws=len(noise[1] if noise[0] is None else noise[0]) if any(v is not None for v in noise) else None)
        found = {f"forecast/{k}": v for k, v in out.params.items()} | ({} if out.mass is None else {"weights/": out.mass})
        if out.predicted is not None:
            found |= {f"gain/{f.name}": v for f in dataclasses.fields(out.predicted) if torch.is_tensor(v := getattr(out.predicted, f.name))}
        per = objectives.task_loss(net, out, batch, study.supervision, weights, reduce=False)
        found |= {f"loss/{k}": l for k, (l, _) in per.items()}
        if grad:
            total = sum((l * w).sum() for l, w in per.values())
            learns = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
            found |= {f"gradient/{n}": g for (n, _), g in zip(learns, torch.autograd.grad(total, [p for _, p in learns], allow_unused=True)) if g is not None}
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--arms", nargs="*", default=ARMS)
    a = p.parse_args()
    device, start = optim.device_of("cpu" if a.rehearse else "cuda", not a.rehearse), time.time()
    cuda = device.type == "cuda"
    study, dims, _ = build(64, 1)
    c = config.load(ROOT / "configs/research/b/v5/full.yaml")
    facts = train.facts_of(study, study.readers)
    asset = study.training[0]
    out = dict(rehearsal=a.rehearse, synthetic=True, host=platform.node() if cuda else None, job=os.environ.get("SLURM_JOB_ID"), device=str(device), gpu=torch.cuda.get_device_name() if cuda else None,
               versions=common.manifests.versions(), cuda=torch.version.cuda, allowed=dict(absolute=ABSOLUTE, relative=RELATIVE), arms={}, checks={})
    numbers_of = [2, 5]
    weights = {(t.name, asset): 1.0 / len(numbers_of) for t in study.supervision.tasks}
    for arm in a.arms:
        began = time.time()
        step = design.chain(arm, dict(c.base(dims, "multiscale"), dropout=0.0), c.losses["weights"])[-1]
        size = dict(dim=32, heads=8, layers=1, expansion=128) if a.rehearse else dict(layers=2)  # the registered widths on a GPU
        torch.manual_seed(17)
        net = model.build_model(dict(step.model, arm=arm, **size), facts, encoders=facts.features, seed=17)
        with torch.no_grad():  # parts that start at zero take part as well
            for v in net.parameters():
                v += 0.02 * torch.randn_like(v)
        net.eval()
        batch, g = study.pack(study.reveals(asset, numbers_of)), torch.Generator().manual_seed(3)
        noise = net.innovations(2, batch, g)
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            twice = [numbers(copy.deepcopy(net).double().to(d), study, batch.to(d, torch.float64), tuple(None if v is None else v.double().to(d) for v in noise), weights) for d in ("cpu", str(device))]
        finally:
            torch.set_default_dtype(old)
        far = {k: apart(twice[1][k], twice[0][k]) for k in twice[0]}
        row = dict(compared=len(far), worst={kind: common.largest(v for k, v in far.items() if k.split("/")[0] == kind) for kind in ("forecast", "weights", "gain", "loss", "gradient")},
                   same_parts=twice[0].keys() == twice[1].keys(), parameters=sum(v.numel() for v in net.parameters()))
        on, there = net.to(device), tuple(None if v is None else v.to(device) for v in noise)
        single = numbers(on, study, batch.to(device), there, weights, False)
        with torch.autocast(device.type, torch.bfloat16):
            half = numbers(on, study, batch.to(device), there, weights, False)
        row["bf16_nats"] = common.largest(torch.nan_to_num(single[k].double() - half[k].double()).abs().max() for k in single if k.startswith("loss/"))
        row["seconds"] = time.time() - began
        out["arms"][arm] = row
        print(f"{arm}: {row['seconds']:.0f} s, {row['compared']} tensors", flush=True)
        out["checks"][f"{arm}: something was compared"] = all(any(k.startswith(kind) for k in far) for kind in ("forecast/", "gain/", "loss/", "gradient/"))
        out["checks"][f"{arm}: float64 agrees"] = bool(row["same_parts"] and common.largest(row["worst"].values()) <= 1)
        out["checks"][f"{arm}: bf16 keeps the losses"] = row["bf16_nats"] <= HALF
        if arm == "v5-latent":  # independent draws on the two devices: means within their Monte Carlo error
            means = []
            for k, d in enumerate(("cpu", str(device))):
                on, v = net.to(d), []
                for r in range(4 if a.rehearse else 24):
                    noise_ = tuple(None if x is None else x.to(d) for x in net.innovations(4, batch, torch.Generator().manual_seed(1000 * (k + 1) + r)))
                    said = numbers(on, study, batch.to(d), noise_, weights, False)
                    v.append(torch.stack([torch.nan_to_num(said[n].double().cpu()).mean() for n in sorted(said) if n.startswith("loss/")]))
                v = torch.stack(v)
                means.append((v.mean(0), v.var(0) / len(v)))
            z = (means[0][0] - means[1][0]).abs() / (means[0][1] + means[1][1]).sqrt().clamp(min=1e-12)
            row["standard_errors"] = float(z.max())
            out["checks"][f"{arm}: independent draws agree"] = row["standard_errors"] <= SIGMA
    out |= dict(seconds=time.time() - start, passed=all(out["checks"].values()))
    common.manifests.write_atomic(Path(a.out) / "check_v5.json", json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(arms=out["arms"], checks=out["checks"]), indent=1), "\nrehearsal on a CPU: says nothing about a GPU" if a.rehearse else "", "\npassed" if out["passed"] else "\nFAILED")
    raise SystemExit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
