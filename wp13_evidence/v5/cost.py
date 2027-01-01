"""How long a campaign takes, from measurements and nothing else.

`profile` runs a short campaign of the real networks on the real recordings, one fit at a time: every kind of fit makes a few updates and says how long an update,
a validation and the rest take, how many updates one pass over the data has, and how much memory was used. Then several copies of one fit run at once, for the
question how many of them a GPU serves best; this is asked for every stage that a campaign has many of, because a forecast, a small teacher and a joint fit load a GPU differently. It also counts how deep the dense control has to be to need as many operations as V5. `estimate` applies the numbers to a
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
ENOUGH = 0.97  # of the best throughput: fewer fits at once end sooner and need less memory
PROBES = (("joint", "base"), ("predict", "base"), ("utility", "base"), ("route", "base"), ("domain", "base"), ("ssl", "base"), ("teacher", "small"), ("joint", "large"))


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


class Loads:
    """row -> farm.Load: what a fit takes of a GPU. Memory: the most that its kind was seen to hold, in the profile or in this campaign, plus a quarter. Share: one over the smallest number of
    its kind that serves the card as well as any other number. A kind without a measurement borrows from its stage, then from the joint stage of its size."""

    def __init__(self, profile, about, workers):
        self.kinds, self.packs, self.about, self.workers = {k: v.get("held") or v["peak"] for k, v in profile["kinds"].items()}, profile.get("packs", {}), about, workers
        self.by, self.held, self.made = {(p["stage"], p["size"]): p["gain"] for p in self.packs.values()}, profile.get("held", {}), {}

    def learn(self, rows, root):
        """Fits of a campaign see longer histories than the few updates of a profile"""
        for r in rows:
            s = common.manifests.get_status(Path(root) / r.output)
            held = (s.get("held_bytes") or s.get("peak_bytes") or 0) / 2 ** 30
            if s["status"] == "SUCCEEDED" and held:
                k = key_of(r)
                self.kinds[k] = max(self.kinds.get(k, 0.0), held)
        self.made = {}
        return self

    def __call__(self, row):
        if row.run_id not in self.made:
            k, size = key_of(row), self.about[row.run_id]["size"]
            held = self.kinds.get(k) or self.held.get(f"{row.stage}/{size}")
            gain = self.packs[k]["gain"] if k in self.packs else self.by.get((row.stage, size)) or self.by.get(("joint", size)) or self.by.get(("joint", "base"))
            n, more = best(gain) if gain else (self.workers, 1.0)
            self.made[row.run_id] = farm.Load(k, promise(held) if held else None, 1 / n, n / more)
        return self.made[row.run_id]


def promise(held):
    """GB for a fit that was seen to hold so much; what the driver itself needs for a process comes on top"""
    return round(held * FREE + 0.7, 1)


def best(gain):
    """(smallest number of fits at once whose throughput is within 3% of the largest, its gain)"""
    gain = {int(k): v for k, v in gain.items()}
    n = min(k for k, v in gain.items() if v >= ENOUGH * max(gain.values()))
    return n, gain[n]


def makespan(rows, about, seconds, gpus, workers, gain, load=None, memory=float("inf"), reserve=None):
    """Hours until all is done on some GPUs, longest chain first, as the farm does. Each GPU has `workers` places that slow each other down as measured; a load says it more exactly."""
    def takes(r):
        size = about[r.run_id].get("size")
        if size == "cpu":
            return 0.0, 0.0, 1.0
        l = None if load is None else load(r)
        gb = (reserve or {}).get(size, 0.0) if l is None or l.gigabytes is None else l.gigabytes
        return (1 / workers, min(gb, memory), workers / gain) if l is None else (l.share, min(gb, memory), l.slow)
    length = farm.paths(rows, lambda r: seconds[r.run_id])
    known, after, open_, need = {r.run_id for r in rows}, defaultdict(list), {}, {r.run_id: takes(r) for r in rows}
    for r in rows:
        waits = [d for d in r.depends_on if d in known]
        open_[r.run_id] = len(waits)
        for d in waits:
            after[d].append(r.run_id)
    rank = {r.run_id: (about[r.run_id]["wave"], about[r.run_id]["tier"], -length[r.run_id], r.run_id) for r in rows}
    ready = [rank[i] for i, n in open_.items() if not n]
    heapq.heapify(ready)
    now, busy, room, work, used = 0.0, [], [[1.0, memory] for _ in range(gpus)], 0.0, 0.0
    while ready or busy:
        kept = []
        while ready and len(kept) < 40:  # what stands far behind would rarely start now
            first = heapq.heappop(ready)
            share, gb, slow = need[first[-1]]
            at = next((g for g in sorted(range(gpus), key=lambda g: room[g], reverse=True) if room[g][0] >= share - 1e-6 and room[g][1] >= gb - 1e-6), None)
            if at is None:
                kept.append(first)
                continue
            room[at][0] -= share
            room[at][1] -= gb
            heapq.heappush(busy, (now + seconds[first[-1]] * slow, first[-1], at))
        for k in kept:
            heapq.heappush(ready, k)
        now, i, at = heapq.heappop(busy)
        share, gb, slow = need[i]
        room[at][0] += share
        room[at][1] += gb
        work, used = work + seconds[i], used + seconds[i] * slow * share
        for j in after[i]:
            open_[j] -= 1
            if not open_[j]:
                heapq.heappush(ready, rank[j])
    return dict(hours=now / 3600, gpu_hours=now / 3600 * gpus, solo_hours=work / 3600, filled=0.0 if not now else used / (now * gpus))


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
    g, load = model.gain(workers), Loads(model.about, about, workers).learn(rows, root)
    room = dict(load=load, memory=float(h["memory_gb"]), reserve=h["reserve_gb"])
    return dict(fits=len(left), parts={k: dict(fits=n, solo_hours=[a, b]) for k, (n, a, b) in parts.items()}, unmeasured=dict(unknown), gpu=model.about.get("gpu"), mps=bool(model.about.get("mps")), workers=workers, gain=g, measured_kinds=len(model.seen),
                least=makespan(left, about, low, int(h["gpus"]), workers, g, **room), most=makespan(left, about, high, int(h["gpus"]), workers, g, **room), gpus=int(h["gpus"]))


def words(e):
    out = [f"{'':<16}{'fits':>6}{'hours alone on a GPU, least and most':>40}"]
    out += [f"{k:<16}{v['fits']:>6}{v['solo_hours'][0]:>28.1f}{v['solo_hours'][1]:>12.1f}" for k, v in sorted(e["parts"].items())]
    out.append(f"{e['fits']} fits, as many at a time as their measured loads allow, {'with' if e['mps'] else 'without'} MPS, GPUs filled to {e['most']['filled']:.0%}, on {e['gpus']} x {e['gpu']}: {e['least']['hours']:.1f} to {e['most']['hours']:.1f} h, "
               f"{e['least']['gpu_hours']:.0f} to {e['most']['gpu_hours']:.0f} GPU hours")
    if e["unmeasured"]:
        out.append(f"NOT COUNTED, never measured: {e['unmeasured']}")
    return "\n".join(out)


# measurements

def measured(row, root):
    """{update, validation, whole, rest, peak, held} of a finished fit, in seconds and GB. held: what the process took from the card, which is more than its tensors need"""
    folder = Path(root) / row.output
    s, h = common.manifests.get_status(folder), folder / "history.json"
    if s["status"] != "SUCCEEDED":
        return None
    t = json.loads(h.read_text(encoding="utf-8")).get("result", {}).get("timing") if h.exists() else None
    t = t or dict(updates=0, training=0.0, validations=0, judging=0.0, whole=0)
    return dict(update=t["training"] / max(t["updates"], 1), validation=t["judging"] / max(t["validations"], 1), whole=t["whole"] if t["updates"] else 0,
                rest=max(s["seconds"] - t["training"] - t["judging"], 0.0), peak=(s.get("peak_bytes") or 0) / 2 ** 30, held=(s.get("held_bytes") or s.get("peak_bytes") or 0) / 2 ** 30,
                forecasts=(s.get("result") or {}).get("forecasts"))


def profile(config, l, a, supervise):
    """Runs the short campaign one fit after the other, then several copies of one fit at once"""
    from . import jobs
    service = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))  # processes compute at once instead of taking turns: another machine, so to speak, and another file
    path = l.root / f"{config.name}{'-mps' if service else ''}.json"
    world = jobs.world_of(config)
    supervise(config, l, l.rows, world, a, 1, idle=0.0, name="profile")
    kinds, sizes, peaks, held = {}, defaultdict(list), defaultdict(float), defaultdict(float)
    for r in l.rows:
        m = measured(r, l.root) if r.stage not in farm.APART else None
        if m is not None:
            size = l.about[r.run_id]["size"]
            kinds[key_of(r)] = m
            sizes[f"{r.stage}/{size}"].append(m)
            peaks[size], held[f"{r.stage}/{size}"] = max(peaks[size], m["held"]), max(held[f"{r.stage}/{size}"], m["held"])
    out = dict(name=config.name, code=l.book["code"], config=config.digest, kinds=kinds, sizes={k: max(v, key=lambda m: m["update"] + m["rest"]) for k, v in sizes.items()},
               reserve_gb={k: promise(v) for k, v in peaks.items() if v}, held={k: v for k, v in held.items() if v}, gpu=None, mps=service, together={}, raw={}, packs={})
    if (a.device or "cpu").startswith("cuda"):
        done = next((common.manifests.get_status(l.root / r.output) for r in l.rows if r.stage == "joint"), {})
        out["gpu"] = done.get("gpu")
        # with the shared service everything was asked already; without it one answer is enough to compare the two machines
        for stage, size in PROBES[:1] if not service and (l.root / f"{config.name}-mps.json").exists() else PROBES:
            probe = next((r for r in l.rows if r.stage == stage and l.about[r.run_id]["size"] == size and key_of(r) in kinds), None)
            if probe is None:
                continue
            need = promise(kinds[key_of(probe)]["held"])
            rates = together(config, l, world, probe, [k for k in AT_ONCE if k * need <= config.hardware["memory_gb"] and k <= config.hardware["cpus"]], need, a, service)
            if rates.get("1"):
                out["packs"][key_of(probe)] = dict(stage=stage, size=size, rates=rates, gain={k: v / rates["1"] for k, v in rates.items()})
        first = next((p for p in out["packs"].values() if (p["stage"], p["size"]) == PROBES[0]), None)
        if first is not None:
            out |= dict(raw=first["rates"], together=first["gain"], workers=best(first["gain"])[0])
    out["operations"] = matched(config, l, world, a.device or "cpu")
    out["flop_layers"] = out["operations"]["layers"]
    common.write(path, json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(profile=str(path), flop_layers=out["flop_layers"], kinds=len(kinds), reserve_gb=out["reserve_gb"], together=out["together"], workers=out.get("workers"),
                          best={f"{p['stage']}/{p['size']}": best(p["gain"]) for p in out["packs"].values()}), indent=1))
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


def together(config, l, world, probe, numbers, gigabytes, a, service=False, copy=None):
    """{k: updates per second of k copies of a fit at once; for a stage without updates, finished copies per second}. It stops where more at once do clearly worse. Every answer is kept in a file,
    so a profile that ran out of time goes on. copy(index of a row in the longer list, log) -> process with `outcome()`"""
    from . import cli
    path = l.folder / f"together-{'mps-' if service else ''}{common.contracts.digest(key_of(probe))[:12]}.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for k in numbers:
        if str(k) not in found:
            copies = [dataclasses.replace(probe, output=f"{config.name}/together/{time.time_ns()}-{k}-{j}") for j in range(k)]  # only the folder differs, so it is the same work
            board, rows = farm.Board(l.folder / f"together-{time.time_ns()}"), [*l.rows, *copies]
            begin = copy or farm.copier(cli.runner(config, rows, world, a.device, a.threads or 1, True), gigabytes)
            ends = [p.outcome() for p in [begin(len(l.rows) + j, board.folder / "logs" / f"{j}.log") for j in range(k)]]
            if any(e[0] != "finished" for e in ends):
                print(f"{probe.stage}: {k} at once: {[e[0] for e in ends]}")
                break
            found[str(k)] = sum(rate(l.root / r.output) for r in copies)
            common.write(path, json.dumps(found) + "\n")
        print(f"{probe.stage}: {k} at once: {found[str(k)]:.3g} per second", flush=True)
        if found[str(k)] < 0.9 * max(found.values()):
            break
    return found


def rate(folder):
    """Updates per second while training, or finished jobs per second"""
    h = folder / "history.json"
    t = json.loads(h.read_text(encoding="utf-8")).get("result", {}).get("timing") if h.exists() else None
    return t["updates"] / t["training"] if t and t["updates"] else 1 / common.manifests.get_status(folder)["seconds"]
