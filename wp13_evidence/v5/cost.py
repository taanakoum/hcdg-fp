"""How long a campaign takes, from measurements and nothing else.

`profile` runs a short campaign of the real networks on the real recordings, one fit at a time: every kind of fit makes a few updates and says how long an update,
a validation and the rest take, how many updates one pass over the data has, and how much memory was used. Then several copies of one fit run at once, for the
question how many of them a GPU serves best. It also counts how deep the dense control has to be to need as many operations as V5. `estimate` applies the numbers to a
list. How many epochs a fit needs is not known before it has run: there is a lower bound (the patience runs out at once) and an upper one (all epochs), and as soon
as fits of a kind have finished, their median replaces both.
"""

import dataclasses
import heapq
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .. import common
from . import farm

AT_ONCE = (1, 2, 3, 4, 6, 8)
FREE = 1.25  # of the largest peak that was seen


def key_of(row):
    """Fits with the same key cost the same: stage, and what the network is made of"""
    b = row.budget
    if "model" in b:
        return f"{row.stage}/{common.contracts.digest(b['model'])[:12]}"
    if row.stage == "adapt":
        return f"{row.stage}/{row.candidate}/{b['support']}"
    if row.stage in ("predict", "audit", "top", "embed", "explain"):
        return f"{row.stage}/{row.candidate}"
    return f"{row.stage}/{b.get('family') or row.candidate}"


class Model:
    """Expected seconds of a row, alone on the GPU"""

    def __init__(self, profile, config):
        self.kinds, self.sizes, self.together = profile["kinds"], profile["sizes"], {int(k): v for k, v in profile.get("together", {}).items()}
        self.epochs, self.patience, self.fixed = config.losses["epochs"], config.losses["patience"], config.losses["fixed"]
        self.about, self.seen = profile, {}

    def learn(self, rows, root):
        """Durations of fits of this list that have finished replace the bounds"""
        found = defaultdict(list)
        for r in rows:
            s = common.manifests.get_status(Path(root) / r.output)
            if s["status"] == "SUCCEEDED" and s.get("seconds"):
                found[key_of(r)].append(s["seconds"])
        self.seen = {k: statistics.median(v) for k, v in found.items()}

    def bounds(self, row, size=None):
        """(least, most) seconds, or None if nothing like it was measured"""
        k = key_of(row)
        m = self.kinds.get(k) or self.sizes.get(f"{row.stage}/{size}")
        if m is None:
            return None
        if not m["whole"]:
            return m["rest"], m["rest"]
        cap = self.fixed or self.epochs[dict(warm="utility", pretrain="ssl", train="task", gain="utility").get(row.stage, row.stage)]
        one = m["whole"] * m["update"] + m["validation"]
        return m["rest"] + min(cap, self.patience + 1) * one, m["rest"] + cap * one

    def expected(self, row, size=None):
        b = self.bounds(row, size)
        return None if b is None else sum(b) / 2

    def gain(self, workers):
        """Throughput of several fits at once against one alone; between measured numbers the lower neighbour counts"""
        have = [k for k in self.together if k <= workers]
        return self.together[max(have)] if have else 1.0


def makespan(rows, about, seconds, gpus, workers, gain):
    """Hours until all is done on some GPUs, each with `workers` places that slow each other down as measured. Longest chain first, as the farm does."""
    slow, length = workers / gain, farm.paths(rows, lambda r: seconds[r.run_id])
    known, after, open_ = {r.run_id for r in rows}, defaultdict(list), {}
    for r in rows:
        need = [d for d in r.depends_on if d in known]
        open_[r.run_id] = len(need)
        for d in need:
            after[d].append(r.run_id)
    rank = {r.run_id: (about[r.run_id]["wave"], about[r.run_id]["tier"], -length[r.run_id], r.run_id) for r in rows}
    ready = [rank[i] for i, n in open_.items() if not n]
    heapq.heapify(ready)
    now, busy, free, work = 0.0, [], gpus * workers, 0.0
    while ready or busy:
        while ready and free:
            i = heapq.heappop(ready)[-1]
            heapq.heappush(busy, (now + seconds[i] * slow, i))
            free -= 1
        now, i = heapq.heappop(busy)
        free, work = free + 1, work + seconds[i]
        for j in after[i]:
            open_[j] -= 1
            if not open_[j]:
                heapq.heappush(ready, rank[j])
    return dict(hours=now / 3600, gpu_hours=now / 3600 * gpus, solo_hours=work / 3600, filled=0.0 if not now else work * slow / (now * gpus * workers))


def estimate(model, rows, about, config, root):
    """What a list still needs: by stage, by tier, and as time on the wall"""
    model.learn(rows, root)
    left, unknown, low, high = [], defaultdict(int), {}, {}
    for r in rows:
        if r.stage in farm.APART or common.manifests.get_status(Path(root) / r.output)["status"] == "SUCCEEDED":
            continue
        size, seen = about[r.run_id]["size"], model.seen.get(key_of(r))
        b = (seen, seen) if seen else model.bounds(r, size)
        if b is None:
            unknown[f"{r.stage}/{size}"] += 1
            b = (0.0, 0.0)
        left.append(r)
        low[r.run_id], high[r.run_id] = b
    h = config.hardware
    workers = int(h["workers"])
    parts = defaultdict(lambda: [0, 0.0, 0.0])
    for r in left:
        for k in (f"stage {r.stage}", f"wave {about[r.run_id]['wave']} tier {about[r.run_id]['tier']}"):
            parts[k][0] += 1
            parts[k][1] += low[r.run_id] / 3600
            parts[k][2] += high[r.run_id] / 3600
    g = model.gain(workers)
    return dict(fits=len(left), parts={k: dict(fits=n, solo_hours=[a, b]) for k, (n, a, b) in parts.items()}, unmeasured=dict(unknown), gpu=model.about.get("gpu"), mps=bool(model.about.get("mps")), workers=workers, gain=g, measured_kinds=len(model.seen),
                least=makespan(left, about, low, int(h["gpus"]), workers, g), most=makespan(left, about, high, int(h["gpus"]), workers, g), gpus=int(h["gpus"]))


def words(e):
    out = [f"{'':<16}{'fits':>6}{'hours alone on a GPU, least and most':>40}"]
    out += [f"{k:<16}{v['fits']:>6}{v['solo_hours'][0]:>28.1f}{v['solo_hours'][1]:>12.1f}" for k, v in sorted(e["parts"].items())]
    out.append(f"{e['fits']} fits, {e['workers']} at a time {'with' if e['mps'] else 'without'} MPS (measured gain {e['gain']:.2f}) on {e['gpus']} x {e['gpu']}: {e['least']['hours']:.1f} to {e['most']['hours']:.1f} h, "
               f"{e['least']['gpu_hours']:.0f} to {e['most']['gpu_hours']:.0f} GPU hours")
    if e["unmeasured"]:
        out.append(f"NOT COUNTED, never measured: {e['unmeasured']}")
    return "\n".join(out)


# measurements

def measured(row, root):
    """{update, validation, whole, rest, peak} of a finished fit, in seconds and GB"""
    folder = Path(root) / row.output
    s, h = common.manifests.get_status(folder), folder / "history.json"
    if s["status"] != "SUCCEEDED":
        return None
    t = json.loads(h.read_text(encoding="utf-8")).get("result", {}).get("timing") if h.exists() else None
    t = t or dict(updates=0, training=0.0, validations=0, judging=0.0, whole=0)
    return dict(update=t["training"] / max(t["updates"], 1), validation=t["judging"] / max(t["validations"], 1), whole=t["whole"] if t["updates"] else 0,
                rest=max(s["seconds"] - t["training"] - t["judging"], 0.0), peak=(s.get("peak_bytes") or 0) / 2 ** 30, forecasts=(s.get("result") or {}).get("forecasts"))


def profile(config, l, a, supervise):
    """Runs the short campaign one fit after the other, then several copies of one fit at once"""
    from . import jobs
    service = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))  # processes compute at once instead of taking turns: another machine, so to speak, and another file
    path = l.root / f"{config.name}{'-mps' if service else ''}.json"
    world = jobs.world_of(config)
    supervise(config, l, l.rows, world, a, 1, idle=0.0, name="profile")
    kinds, sizes, peaks = {}, defaultdict(list), defaultdict(float)
    for r in l.rows:
        m = measured(r, l.root) if r.stage not in farm.APART else None
        if m is not None:
            size = l.about[r.run_id]["size"]
            kinds[key_of(r)] = m
            sizes[f"{r.stage}/{size}"].append(m)
            peaks[size] = max(peaks[size], m["peak"])
    out = dict(name=config.name, code=l.book["code"], config=config.digest, kinds=kinds, sizes={k: max(v, key=lambda m: m["update"] + m["rest"]) for k, v in sizes.items()},
               reserve_gb={k: round(v * FREE + 0.7, 1) for k, v in peaks.items() if v}, gpu=None, mps=service, together={}, raw={})
    if (a.device or "cpu").startswith("cuda"):
        done = next((common.manifests.get_status(l.root / r.output) for r in l.rows if r.stage == "joint"), {})
        out["gpu"] = done.get("gpu")
        probe = next((r for r in l.rows if r.stage == "joint" and l.about[r.run_id]["size"] == "base"), None)
        if probe is not None:
            need = out["reserve_gb"].get("base", config.hardware["reserve_gb"]["base"])
            out["raw"] = together(config, l, world, probe, [k for k in AT_ONCE if k * need <= config.hardware["memory_gb"] and k <= config.hardware["cpus"]], need, a)
            if out["raw"].get("1"):
                out["together"] = {k: v / out["raw"]["1"] for k, v in out["raw"].items()}
                out["workers"] = int(max(out["together"], key=out["together"].get))
    out["operations"] = matched(config, l, world, a.device or "cpu")
    out["flop_layers"] = out["operations"]["layers"]
    common.write(path, json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(profile=str(path), flop_layers=out["flop_layers"], kinds=len(kinds), reserve_gb=out["reserve_gb"], together=out["together"], workers=out.get("workers")), indent=1))
    return out


def matched(config, l, world, device="cpu"):
    """How deep a plain transformer has to be to need as many operations as V5, counted in the forward pass of a training update (two views, as many draws as training has) on the last queries of
    one training asset per data set. What the encoders cost is the same for both and stays out. The cost is a straight line in the draws and in the layers, so two points of each are enough."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.flop_counter import FlopCounterMode

    from . import design, jobs, train
    from . import model as models
    row = next(r for r in l.rows if r.stage == "joint" and l.about[r.run_id]["size"] == "base")
    job = jobs.Job(config, l.rows, row, world, device)
    s = job.study()
    facts, base = train.facts_of(s, job.readers), config.base(jobs.dims(world), jobs.native(world))
    packs = [s.pack(s.reveals(a, list(range(len(s.timeline(a).queries)))[-config.batch["queries"]:])).to(device) for a in {a.dataset: a for a in reversed(s.training)}.values()]

    def count(arm, draws=1, **more):
        c = config.sized({**design.NEUTRAL, **base, **design.ARMS[arm].model}) | more
        net, total = models.build_model(dict(c, arm=arm), facts, encoders=facts.features, seed=1).to(device).eval().requires_grad_(False), 0
        for b in packs:
            with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):  # the other kernels do not say what they compute
                local = net.backbone.local(b)
                with FlopCounterMode(display=False) as n:
                    net(b, torch.arange(2, device=device).expand(len(b), -1), local=local, draws=draws)
            total += n.get_total_flops()
        return total
    one, two, draws = count("v5"), count("v5", 2), design.NEUTRAL["draws"][0]
    whole, first, second = one + (draws - 1) * (two - one), count("v5-plain", layers=1), count("v5-plain", layers=2)
    return dict(v5=whole, one_layer=first, each_more=second - first, layers=max(1, round(1 + (whole - first) / (second - first))))


def together(config, l, world, probe, numbers, gigabytes, a):
    """{k: updates per second of k copies of a fit at once}"""
    from . import cli
    found = {}
    for k in numbers:
        copies = [dataclasses.replace(probe, seed=probe.seed + 1000 * k + j, output=f"{config.name}/together/{time.time_ns()}-{k}-{j}") for j in range(k)]
        board = farm.Board(l.folder / f"together-{time.time_ns()}")
        rows = [*l.rows, *copies]
        start = farm.starter(cli.runner(config, rows, world, a.device, a.threads or 1, True), rows, board)
        running = [start(r, gigabytes)[0] for r in copies]
        ends = [p.outcome() for p in running]
        if any(e[0] != "finished" for e in ends):
            print(f"{k} at once: {[e[0] for e in ends]}")
            break
        times = [json.loads((l.root / r.output / "history.json").read_text(encoding="utf-8"))["result"]["timing"] for r in copies]
        found[str(k)] = sum(t["updates"] / t["training"] for t in times)
        print(f"{k} at once: {found[str(k)]:.2f} updates per second")
    return found
