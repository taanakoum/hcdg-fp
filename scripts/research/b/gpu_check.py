"""Is the GPU really used, and does it compute the same numbers? Runs before any campaign job on a new machine.

    python -B -m scripts.research.b.gpu_check --out <folder>            on a GPU node
    python -B -m scripts.research.b.gpu_check --out <folder> --rehearse on a laptop: the same steps on the CPU, marked as a rehearsal

SYNTHETIC data, registered network width. Checks: parameters, gradients and optimizer updates on the device for every utility network; float64 on the
CPU against float64 on the GPU; bf16 against float32; all eight masked views against separate passes. Writes check.json; exits with 1 if a check fails.
"""

import argparse
import copy
import json
import os
import platform
import time
from pathlib import Path

import torch

from wp13_evidence import common, encoders, optim, registry, study, synthetic, train, views

ROOT = Path(__file__).resolve().parents[3]

ABSOLUTE, RELATIVE, MIXED = 1e-7, 1e-5, 0.05  # largest difference of a head parameter: float64 on two devices (both limits of the plan together), bf16 against float32


def build(dim, layers):
    c = synthetic.cohort("task", 17, 4, 6)
    specs = registry.encoder_registry(ROOT / "configs/research/b/encoder_registry.yaml")
    readers = {k: encoders.Reader(specs[v]) for k, v in dict(signal="multiscale", image="patches", text="words").items()}
    s = study.Study({"synthetic": c}, common.splits.FitScope("development", c.assets[:3], c.assets[3:]), readers, validation=c.assets[2:3])
    return s, dict(signal=dim, image=588, text=64), dict(dim=dim, heads=8, layers=layers, expansion=4 * dim, native_signal="multiscale", dropout=0.0)


def largest(a, b):
    return common.largest((a[k].double().cpu() - b[k].double().cpu()).abs().max() for k in a)


def double(model, batch, device):
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.no_grad():
            return copy.deepcopy(model).double().to(device)(batch.to(device, torch.float64), torch.arange(-1, 8).expand(len(batch), -1)).params
    finally:
        torch.set_default_dtype(old)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--updates", type=int, default=3)
    a = p.parse_args()
    device = optim.device_of("cpu" if a.rehearse else "cuda", not a.rehearse)
    cuda, start = device.type == "cuda", time.time()
    sync = torch.cuda.synchronize if cuda else lambda: None
    s, dims, size = build(a.dim, a.layers)
    out = dict(rehearsal=a.rehearse, synthetic=True, host=platform.node() if cuda else None, job=os.environ.get("SLURM_JOB_ID"), device=str(device), gpu=torch.cuda.get_device_name() if cuda else None,
               versions=common.manifests.versions(), cuda=torch.version.cuda, bf16=torch.cuda.is_bf16_supported() if cuda else None, checks={}, arms={})
    amp = "bf16" if not cuda or out["bf16"] else "off"
    base, *_ = train.plain(s, dims, optim.Schedule(epochs=1, steps=1, amp=amp), 17, size=size, device=str(device))
    batch = s.pack(s.reveals(s.training[0]))
    for name, utility, more in (("plain", "none", {}), ("v3", "v3", {}), ("field", "field", {}), ("field from the task loss", "field", dict(modifier_grad=True))):
        m = train.arm(base, 17, utility, str(device), **more)
        parts = [(m, "new")]
        before = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        sync()
        t = time.time()
        r, _ = train.supervised(m, s, optim.Schedule(epochs=1, steps=a.updates, amp=amp), 17, "check", parts, device=str(device))
        sync()
        moved = sum(not torch.equal(v, before[k]) for k, v in m.state_dict().items())
        row = dict(seconds_per_update=(time.time() - t) / a.updates, loss=r.history[0]["train"], moved=moved, tensors=len(before), on_device=all(v.device.type == device.type for v in m.state_dict().values()),
                   parameters=sum(v.numel() for v in m.parameters()), peak_bytes=torch.cuda.max_memory_allocated() if cuda else None)
        m.eval()
        here, there = double(m, batch, "cpu"), double(m, batch, device)
        exact = largest(here, there)
        allowed = common.largest(((there[k].cpu() - v).abs() / (ABSOLUTE + RELATIVE * v.abs())).max() for k, v in here.items())
        with torch.no_grad():
            b, masks = batch.to(device), torch.arange(-1, 8).expand(len(batch), -1)
            single = m(b, masks).params
            with torch.autocast(device.type, torch.bfloat16, enabled=amp == "bf16"):
                half = m(b, masks).params
            sync()
            t = time.time()
            for _ in range(5):
                m(b, masks)
            sync()
        row |= dict(float64_cpu_against_device=exact, share_of_the_allowed_difference=allowed, bf16_against_float32=largest(single, half), seconds_per_batch_of_nine_views=(time.time() - t) / 5, queries=len(batch))
        out["arms"][name] = row
        out["checks"][f"{name}: trains on the device"] = bool(row["on_device"] and moved > 0.5 * len(before))
        out["checks"][f"{name}: float64 agrees"] = allowed <= 1
        out["checks"][f"{name}: bf16 is close"] = row["bf16_against_float32"] < MIXED
    # a view inside a batch against a pass in which the concealed recordings were never made
    n, worst, line = 3, 0.0, s.timeline(s.training[0])
    r = s.reveals(s.training[0], [n])[0]
    with torch.no_grad():
        together = m(s.pack([r]).to(device), torch.arange(8)[None]).params
        for mask in range(8):
            if r.valid(mask):
                alone = m(s.pack([views.Reveal(views.exact(line, n, mask), mask, (None,) * 8, None, n)]).to(device)).params
                worst = common.largest([worst, *((alone[k][0, 0] - together[k][0, mask]).abs().max() for k in alone)])
    out["checks"]["masked views equal separate passes"] = worst < 1e-3
    out |= dict(masked_views_difference=worst, seconds=time.time() - start, passed=all(out["checks"].values()))
    common.manifests.write_atomic(Path(a.out) / "check.json", json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["checks"], indent=1), "\nrehearsal on a CPU: says nothing about a GPU" if a.rehearse else "", "\npassed" if out["passed"] else "\nFAILED")
    raise SystemExit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
