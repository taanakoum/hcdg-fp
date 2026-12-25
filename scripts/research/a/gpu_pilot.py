"""Evidence that the model really runs on the GPU (V3.1, F2). Works on real recordings of the training tools of one split; scores nothing.

    python -B scripts/research/a/gpu_pilot.py --part encoders|precision|filter|joint|latency --manifest <job list> --row 4

encoders    one real forward and backward pass and an optimiser step per encoder and tuning mode: devices, gradients, moved and frozen weights,
            memory, speed
precision   the same innovations on CPU and GPU in double precision, then in single and mixed precision
filter      particles on the GPU: time and memory against the CPU
joint       updates of the whole objective through encoder tails, heads, law and filter; recovery from a checkpoint; a profiler trace
latency     cold and warm forecasts, p50, p95, p99

Every part writes a JSON file to $P14_STATE/studies. A missing GPU is an error.
"""

import argparse
import copy
import dataclasses
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from p14_common import adapters  # noqa: E402
from wp12_research import encoders as en  # noqa: E402
from wp12_research import joint, readers, run, studies  # noqa: E402
from wp12_research import train as tr  # noqa: E402
from wp12_research.evaluate import contexts  # noqa: E402
from wp12_research.observations import Proxies, build_timeline  # noqa: E402
from wp12_research.process import HostNoise, Noise  # noqa: E402
from wp12_research.smc import Filter, diagnostics, joined  # noqa: E402
from wp12_research.survival import crossings, survival_from_hits  # noqa: E402

GPU = "cuda"


def hardware():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return run.hardware(GPU) | dict(driver=smi, capability=torch.cuda.get_device_capability(0), bf16=torch.cuda.is_bf16_supported(including_emulation=False))


def timed(f, n):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return out


def one_step(model, forward, x, trained):
    """Two updates (a low-rank map that starts at zero passes a gradient to its first factor only from the second one on)."""
    torch.cuda.reset_peak_memory_stats()
    frozen = {n: p.detach().clone().cpu() for n, p in model.named_parameters() if not p.requires_grad}
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    opt, finite, size = torch.optim.AdamW(trained, lr=1e-3), True, 0.0

    def update():
        nonlocal finite, size
        opt.zero_grad()
        out = forward(x)
        loss = (out.float() - out.detach().float().mean(0, keepdim=True) * 0.9).pow(2).mean()
        loss.backward()
        got = [p.grad for p in trained if p.grad is not None]
        finite, size = finite and bool(got) and all(bool(torch.isfinite(g).all()) for g in got), max(float(g.abs().max()) for g in got)
        opt.step()
    seconds = timed(update, 3)
    params = list(model.parameters())
    out = dict(trained=int(sum(p.numel() for p in trained)), total=int(sum(p.numel() for p in params)), on_gpu=all(p.is_cuda for p in params) and x.is_cuda, gradients_finite=finite, largest_gradient=size,
               parts_that_moved=sum(not torch.equal(p.detach(), before[n]) for n, p in model.named_parameters() if n in before), parts_trained=len(before),
               frozen_unchanged=all(torch.equal(p.detach().cpu(), frozen[n]) for n, p in model.named_parameters() if n in frozen),
               peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20), seconds_per_update=round(min(seconds), 4), readings_per_s=round(len(x) / min(seconds), 1))
    out["passed"] = bool(out["on_gpu"] and finite and out["parts_that_moved"] == out["parts_trained"] and out["frozen_unchanged"])
    return out


def encoders_part(_):
    records, _ = adapters.nonastreda()
    source, by = adapters.NonastredaPayloads(records), {}
    for r in records:
        by.setdefault(r.acquisition.modality, []).append(r.event_id)
    force = [source[e] for e in by["force"][:4]]
    frames = torch.as_tensor(np.stack([adapters.common_frames(x.T, 1000.0) for x in force]), device=GPU)
    photos = torch.stack([en.letterbox(adapters.open_photo(source[e], "nonastreda"))[0] for e in by["tool_photo"][:4]]).to(GPU)
    texts, out = [source[e] for e in by["text_chip"][:4]], {}
    for mode, rank in (("lora", 4), ("lora", 8), ("lora", 16), ("blocks", 0)):
        for name, x, call in (("mantis", frames, en.mantis_tokens), ("dinov2", photos, en.dino_tokens)):
            m = en.load(name, GPU)
            if mode == "lora":
                en.add_lora(m, name, rank)
            else:
                for b in list(joint._blocks(name, m))[joint.FIRST[name]:]:
                    b.requires_grad_(True)
            out[f"{name} {mode} {rank or ''}".strip()] = one_step(m, lambda v, m=m, call=call: call(m, v), x, [p for p in m.parameters() if p.requires_grad])
            del m
            torch.cuda.empty_cache()
    from wp12_research.prepare import raw_windows
    w = torch.as_tensor(np.stack([raw_windows(x) for x in force]), device=GPU).float()
    for name, m, x in (("compact signal", en.SignalEncoder().to(GPU), w.flatten(0, 1) if w.dim() == 4 else w), ("compact image", en.ImageEncoder().to(GPU), photos)):
        first = lambda o: o[0] if isinstance(o, tuple) else o
        out[name] = one_step(m, lambda v, m=m: first(m(v)), x, list(m.parameters()))
        del m
        torch.cuda.empty_cache()
    try:
        m, tok = en.load("qwen3-embedding", GPU, torch.float16)
        en.add_lora(m, "qwen3-embedding", 8)
        ids = tok(texts, padding=True, return_tensors="pt")
        mask = ids["attention_mask"].to(GPU)
        out["qwen3-embedding lora 8"] = one_step(m, lambda v: m(input_ids=v, attention_mask=mask).last_hidden_state[:, -1], ids["input_ids"].to(GPU), [p for p in m.parameters() if p.requires_grad])
    except torch.cuda.OutOfMemoryError as e:
        out["qwen3-embedding lora 8"] = dict(passed=False, reason=f"out of memory: {str(e)[:160]}")
    return dict(results=out, passed=all(v["passed"] for v in out.values()))


def model_of(args):
    row = studies.one_row(args)
    c = run.read_config(args.config)
    m, store, _ = run.fitted(row, c, run.beside(args.config)[0], GPU, strict=True, log=lambda _: None)
    return row, c, m, store


def moved(parts, device, dtype=torch.float64):
    to = lambda m: None if m is None else copy.deepcopy(m).to(device=device, dtype=dtype)
    return to(parts.process), to(parts.observation), to(parts.proposal)


def timeline_of(m, t, device="cpu", dtype=torch.float64):
    d, p = m.data, m.parts
    e = d.events[t]
    prox = Proxies(*(d.fitted_reader[k][e.asset] for k in ("z", "sd", "vector")))
    lo, hi = contexts(p.graph, [e], [prox], d.scaler, p.observation.scale.cpu().numpy())
    return build_timeline([e], [prox], lo, hi, dtype=dtype, device=device)


def answers(m, tl, device, dtype, settings, noise=HostNoise):
    """(risks at 300 and 600 s, median-free summary) after every tenth position with fixed innovations."""
    process, observation, proposal = moved(m.parts, device, dtype)
    f = Filter(process, observation, proposal, dataclasses.replace(settings, keep="all"), baseline=m.parts.baseline)
    n, out = noise(5, device, dtype, stage="parity"), []
    r = f.run(tl, n)
    for g in range(5, tl.positions, 10):
        c = r.checkpoints[g]
        w = Filter.combine(c.logw, c.log_z, r.quadrature, 1)
        x = joined(c.x, 1)
        low, high = crossings(process, x, tl.s[:, g:g + 1], 3.0, n.at(what="life", position=g), (110.0,), None, 0.1)
        hit = 1 - survival_from_hits(low, high, w=torch.exp(w))[0, 0, [5, 10]]
        out.append(torch.cat([hit.double().cpu(), torch.stack([(torch.exp(w) * x.W).sum(), (torch.exp(w) * x.u).sum()]).double().cpu()]))
    return torch.stack(out).numpy(), float(r.log_z)


def precision_part(args):
    row, c, m, _ = model_of(args)
    s, body = dataclasses.replace(m.parts.settings, particles=64, nodes=9), {}
    a, za = answers(m, timeline_of(m, 0), "cpu", torch.float64, s)
    for name, device, dtype in (("GPU double", GPU, torch.float64), ("GPU single", GPU, torch.float32), ("CPU single", "cpu", torch.float32)):
        b, zb = answers(m, timeline_of(m, 0, device, dtype), device, dtype, s)
        body[name] = dict(largest_risk_change=float(np.abs(a - b)[:, :2].max()), largest_wear_change_um=float(np.abs(a - b)[:, 2].max()), log_evidence_change=abs(za - zb))
    # the encoders: half precision on the GPU against single precision on the CPU
    records, _ = adapters.nonastreda()
    source = adapters.NonastredaPayloads(records)
    ids = [r.event_id for r in records if r.acquisition.modality == "tool_photo"][:8]
    x = torch.stack([en.letterbox(adapters.open_photo(source[e], "nonastreda"))[0] for e in ids])
    with torch.inference_mode():
        ref = en.dino_tokens(en.load("dinov2"), x)
        net = en.load("dinov2", GPU)
        plain = en.dino_tokens(net, x.to(GPU)).cpu()
        with torch.autocast("cuda", torch.float16):
            half = en.dino_tokens(net, x.to(GPU)).float().cpu()
    rel = lambda v: float((v - ref).norm() / ref.norm())
    body["photo encoder"] = dict(gpu_single_relative_error=rel(plain), gpu_half_autocast_relative_error=rel(half))
    return dict(row=row.run_id, results=body, tolerance=1e-6, passed=body["GPU double"]["largest_risk_change"] <= 1e-6)


def filter_part(args):
    row, c, m, _ = model_of(args)
    out = []
    for K in (256, 1024, 2048):
        s = dataclasses.replace(m.parts.settings, particles=K, trace=False)
        for device in ("cpu", GPU):
            process, observation, proposal = moved(m.parts, device)
            tl = timeline_of(m, 0, device)
            f = Filter(process, observation, proposal, s, baseline=m.parts.baseline)
            if device == GPU:
                torch.cuda.reset_peak_memory_stats()
            t = timed(lambda: out_.append(f.run(tl, Noise(3, device, stage="speed"))), 2) if (out_ := []) is not None else None
            r = out_[-1]
            out.append(dict(device=device, particles=K, rows=s.nodes, states=K * s.nodes, positions=tl.positions, seconds=round(min(t), 3), on_device=r.last.x.W.device.type == torch.device(device).type and
                            r.last.logw.device.type == torch.device(device).type, peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == GPU else None, log_evidence=float(r.log_z),
                            diagnostics={k: v for k, v in diagnostics(r).items() if k in ("min_ess", "nodes_in_use", "distinct_ancestors")}))
            print(out[-1], flush=True)
    return dict(row=row.run_id, results=out, passed=all(r["on_device"] for r in out))


def joint_part(args):
    row, c, m, store = model_of(args)
    d = m.data
    d.store = joint.TrunkStore(store, "nonastreda")
    s = tr.configure(c["settings"], dict(joint=dict(mode="lora", device=GPU)))["joint"]
    rows, _, _, _, _ = tr.prepared(d, tr.configure(c["settings"])["reader"])
    rd, reader = d.fitted_reader, m.parts.reader
    names = readers.NeuralSettings.__dataclass_fields__
    ns = readers.NeuralSettings(**{k: v for k, v in tr.configure(c["settings"])["reader"].items() if k in names})
    losses, body = readers.Losses(rows, ns, reader.center, reader.spread, np.asarray(reader.width), GPU, readers.scales(rows, np.ones(len(rows.ids), bool))[3]), {}
    prox = [Proxies(*(rd[k][e.asset] for k in ("z", "sd", "vector"))) for e in d.events]
    for mode, rank in (("frozen", 0), ("lora", 4), ("lora", 8), ("lora", 16), ("blocks", 0)):
        torch.manual_seed(0)
        tails = {n: joint.Tail(r, mode, rank or 8, GPU) for n, r in (("force", "mantis"), ("tool_photo", "dinov2"), ("chip_photo", "dinov2"), ("work_photo", "dinov2"))}
        enc = copy.deepcopy(reader.encoder).to(GPU).requires_grad_(True)
        batches = joint.Batches(rows, d.store, d.sources, GPU, tails)
        o = joint.Objective(d, prox, m.parts, rows, losses, batches, rd["calibrator"], s, 17)
        law = tuple(None if v is None else copy.deepcopy(v).requires_grad_(True) for v in (m.parts.process, m.parts.observation, m.parts.graph))
        groups = [[p for t in tails.values() for p in t.trained()], [p for n, p in enc.named_parameters() if not n.startswith(("guess", "next", "hidden"))], [p for v in law if v is not None for p in v.parameters()]]
        opt, rng, ref = torch.optim.AdamW([p for g in groups for p in g], lr=1e-4), np.random.default_rng(1), {}
        old = [[p.detach().clone() for p in g] for g in groups]
        torch.cuda.reset_peak_memory_stats()
        history, times = [], []
        for k in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            history.append(joint.update(o, law, enc, tails, [0, 1], opt, rng, k, ref))
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        body[f"{mode} {rank or ''}".strip()] = dict(terms=[{n: round(v, 4) for n, v in h[0].items()} for h in history], gradient_norms=[h[1] for h in history], seconds_per_update=[round(v, 2) for v in times],
                                                    peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20), native_trained=int(sum(p.numel() for p in groups[0])),
                                                    changed=[float(max((float((p - q).abs().max()) for p, q in zip(g, b)), default=0.0)) for g, b in zip(groups, old)])
        print(mode, rank, body[f"{mode} {rank or ''}".strip()], flush=True)
        if (mode, rank) == ("lora", 8):  # recovery: the next update from a saved state equals the next update without a break
            blob = io.BytesIO()
            torch.save(dict(enc=enc.state_dict(), tails={n: t.state_dict() for n, t in tails.items()}, law=[None if v is None else v.state_dict() for v in law], opt=opt.state_dict(), rng=rng.bit_generator.state,
                            cuda=torch.cuda.get_rng_state(), cpu=torch.get_rng_state()), blob)
            go = lambda: (joint.update(o, law, enc, tails, [0, 1], opt, rng, 9, dict(ref))[0], torch.cat([p.detach().flatten().double().cpu() for g in groups for p in g]))
            first, a = go()
            z = torch.load(io.BytesIO(blob.getvalue()), weights_only=False)
            enc.load_state_dict(z["enc"]), opt.load_state_dict(z["opt"]), torch.cuda.set_rng_state(z["cuda"].cpu()), torch.set_rng_state(z["cpu"].cpu())
            [t.load_state_dict(z["tails"][n]) for n, t in tails.items()], [v.load_state_dict(w) for v, w in zip(law, z["law"]) if v is not None]
            rng.bit_generator.state = z["rng"]
            second, b = go()
            body["recovery"] = dict(largest_term_change=max(abs(first[n] - second[n]) for n in first), largest_weight_change=float((a - b).abs().max()))
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], profile_memory=True) as prof:
                joint.update(o, law, enc, tails, [0, 1], opt, rng, 10, dict(ref))
            where = run.state() / "studies" / "gpu-joint-trace.json.gz"
            where.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(where))
            events = prof.key_averages()
            top = sorted(events, key=lambda e: -e.self_device_time_total)[:12]
            body["profile"] = dict(trace=str(where), gpu_ms=round(sum(e.self_device_time_total for e in events) / 1000, 1), top=[(e.key[:60], round(e.self_device_time_total / 1000, 2), e.count) for e in top],
                                   transfers=[(e.key, e.count, round(e.device_time_total / 1000, 2)) for e in events if "Memcpy" in e.key])
        del tails, enc, batches, o
        torch.cuda.empty_cache()
    ok = all(all(np.isfinite(v).all() for v in b["gradient_norms"]) and min(b["changed"][1:]) > 0 and (b["changed"][0] > 0) == (n != "frozen") for n, b in body.items() if n not in ("recovery", "profile"))
    return dict(row=row.run_id, tools_per_update=2, live_readings_per_source=s["live"], results=body, passed=bool(ok and body["recovery"]["largest_term_change"] < 1e-3))


def latency_part(args):
    from p14_common.replay import visible_prefix
    row, c, m, store = model_of(args)
    mine, link, asked, registry = studies.tool_of(row, c)
    out = {}
    for name, fresh in (("cold: the whole history again", True), ("warm: one more pass", False)):
        f, t, use = m.forecaster(store, quality=store.quality, draws=c["draws"], fresh=fresh), [], asked[1::3] if fresh else asked
        for q in use:
            p = visible_prefix(mine, link, q, None, registry)
            a = time.perf_counter()
            with torch.no_grad():
                f.forecast(p, "natural", None)
            t.append(time.perf_counter() - a)
        out[name] = dict(forecasts=len(t), **{f"p{q}_ms": round(1000 * float(np.quantile(t[1:], q / 100)), 1) for q in (50, 95, 99)}, first_ms=round(1000 * t[0], 1))
    return dict(row=row.run_id, device="cpu, stored encoder tokens", draws=c["draws"], settings=dataclasses.asdict(m.parts.settings), results=out, passed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = dict(encoders=encoders_part, precision=precision_part, filter=filter_part, joint=joint_part, latency=latency_part)
    p.add_argument("--part", required=True, choices=parts)
    p.add_argument("--config", default=str(ROOT / "configs/research/a/full.yaml"))
    p.add_argument("--manifest")
    p.add_argument("--row", type=int)
    p.add_argument("--candidate")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    t = time.perf_counter()
    body = parts[a.part](a)
    studies.save(f"gpu-{a.part}", dict(body, seconds=round(time.perf_counter() - t, 1), hardware=hardware()))
    print(json.dumps(body, indent=1, default=str)[:6000])
    return 0 if body["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
