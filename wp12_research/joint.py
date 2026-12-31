"""End-to-end tuning: encoder tails, heads and observation law under the whole predictive objective (V3.1, 4.2 and D2).

    loss = event + energy + 0.5 proxy + 0.1 rank + 0.1 align, each term divided by its mean absolute size on training tools before the first update

The last two blocks of the encoders are the only native weights that can move, so the activations in front of them are stored once (the
trunk) and only the tail runs during training. What is trained in the tail: nothing (`frozen`, the control with the same budget), low-rank
maps on the attention (`lora`) or everything in the two blocks (`blocks`).

Gradients. Event, energy, rank and alignment reach tails, heads and law. The density of the readings reaches the law only: an encoder could
raise it by making all readings the same. The history graph sees readings as data, without gradient. Resampled ancestors are detached.

Cross-fitting. As for the reader: each group of training tools is read by a copy that was tuned on the others, and the number of
updates of that copy is chosen by a further one, which has seen neither the group nor the next one and is stopped by the latter. The law that the tuning starts from has seen all training tools; it is fitted again afterwards.
"""

import copy
import json
import math
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch import nn

from p14_common.artifacts import file_digest
from p14_common.contracts import ContractError, digest

from . import encoders as en
from . import prepare, readers
from . import progression_targets as pt
from .evaluate import contexts
from .observations import build_timeline, slots
from .process import Noise
from .smc import Filter, Settings

FIRST = dict(mantis=4, dinov2=10)  # first tuned block
SKIP = 1  # class token in front of the patches of dinov2


# the trunk

def _blocks(name, model):
    return model.vit_unit.transformer.layers if name == "mantis" else model.encoder.layer


@torch.no_grad()
def trunk(name, model, x):
    """Activations in front of the first tuned block. x: [n, 1, 512] windows or [n, 3, 224, 224] pictures."""
    seen, first = [], _blocks(name, model)[FIRST[name]]
    first = first[0] if name == "mantis" else first
    hook = first.register_forward_pre_hook(lambda m, a, k: seen.append((a[0] if a else k["hidden_states"]).detach()), with_kwargs=True)
    try:
        model(x) if name == "mantis" else model(pixel_values=x)
    finally:
        hook.remove()
    return seen[0]


class Tail(nn.Module):
    """The last two blocks of an encoder. The rest of the network is not kept."""

    def __init__(self, name, mode="lora", rank=8, device="cpu", model=None):
        super().__init__()
        model = model or en.load(name, device)
        if mode == "lora":
            en.add_lora(model, name, rank)
        self.name, self.mode = name, mode
        self.blocks = nn.ModuleList(list(_blocks(name, model))[FIRST[name]:])
        self.norm = nn.Identity() if name == "mantis" else model.layernorm
        if mode == "blocks":
            self.requires_grad_(True)
        self.eval()  # no dropout inside pretrained blocks

    def trained(self):
        return [p for p in self.parameters() if p.requires_grad]

    def forward(self, h):
        """Trunk activations [n, token, width] -> [n, 256] (mantis, the class token) or [n, 256 patches, 384]."""
        for b in self.blocks:
            if self.name == "mantis":
                h = b[0](h) + h
                h = b[1](h) + h
            else:
                h = b(h, None)
                h = h[0] if isinstance(h, tuple) else h
        return h[:, 0] if self.name == "mantis" else self.norm(h)[:, SKIP:]


def build(dataset, names=None, device="cuda", batch=16):
    """Store the trunk activations of all recordings and photos. Returns {source: file}."""
    from p14_common import adapters
    records, _ = adapters.records_of(dataset)
    source, out = adapters.NonastredaPayloads(records), {}
    where = prepare.cache() / "trunk" / dataset
    where.mkdir(parents=True, exist_ok=True)
    for name in names or [n for n, r in prepare.ROUTES.items() if r in FIRST and (prepare.folder(dataset) / f"{n}.json").exists()]:
        route, index = prepare.ROUTES[name], where / f"{name}.json"
        out[name] = index
        if index.exists():
            continue
        ids = json.loads((prepare.folder(dataset) / f"{name}.json").read_text(encoding="utf-8"))["ids"]
        model, rows, seen = en.load(route, device), [], []
        for i in range(0, len(ids), batch):
            if route == "mantis":
                f = torch.as_tensor(np.stack([adapters.common_frames(source[e].T, 1000.0) for e in ids[i:i + batch]]))
                h = trunk(route, model, f.reshape(-1, 1, f.shape[-1]).to(device))
                rows.append(h.reshape(len(f), -1, *h.shape[1:]).cpu().numpy().astype(np.float16))
            else:
                pairs = [en.letterbox(adapters.open_photo(source[e], dataset)) for e in ids[i:i + batch]]
                rows.append(trunk(route, model, torch.stack([p[0] for p in pairs]).to(device)).cpu().numpy().astype(np.float16))
                seen.append(torch.stack([p[1] for p in pairs]).numpy())
        np.save(where / f"{name}-trunk.npy", np.concatenate(rows))
        if seen:
            np.save(where / f"{name}-patches.npy", np.concatenate(seen))
        files = {p.name: file_digest(p) for p in sorted(where.glob(f"{name}-*.npy"))}
        prepare.write_atomic(index, json.dumps(dict(name=name, route=route, first=FIRST[route], ids=ids, files=files, revision=prepare.route_revision(route), key=digest([files, ids]))))
        del model
    return out


class TrunkStore:
    """A feature store whose items also carry the trunk activations. Read only."""

    def __init__(self, store, dataset):
        self.store, self.arrays, self.row, self.keys = store, {}, {}, {}
        where = prepare.cache() / "trunk" / dataset
        for index in sorted(where.glob("*.json")):
            d = json.loads(index.read_text(encoding="utf-8"))
            self.arrays[d["name"]] = {f.removeprefix(d["name"] + "-").removesuffix(".npy"): np.load(where / f, mmap_mode="r") for f in d["files"]}
            self.keys[d["name"]] = d["key"]
            self.row |= {e: (d["name"], i) for i, e in enumerate(d["ids"])}
        if not self.arrays:
            raise FileNotFoundError(f"no trunk store for {dataset}; run the cache stage with a configuration that tunes the encoders")
        self.digest, self.quality, self.image_grid = store.digest, store.quality, store.image_grid

    def __getitem__(self, event_id):
        out = dict(self.store[event_id])
        if event_id in self.row:
            name, i = self.row[event_id]
            out |= {k: v[i] for k, v in self.arrays[name].items()}
        return out

    def __contains__(self, event_id):
        return event_id in self.store

    def widths(self):
        return self.store.widths()


def trunk_digest(data):
    return digest(getattr(data.store, "keys", {}))


def pooled(tokens, patches, grid):
    """Mean of the valid patch tokens in each of grid x grid regions, as in prepare.regions."""
    if grid == 16:
        return tokens
    n, _, d = tokens.shape
    k = 16 // grid
    w = patches.reshape(n, grid, k, grid, k, 1).to(tokens.dtype)
    return ((tokens.reshape(n, grid, k, grid, k, d) * w).sum((2, 4)) / w.sum((2, 4)).clamp_min(1)).reshape(n, grid * grid, d)


def through(tail, h, patches, grid):
    """Model input tokens of n readings from their trunk activations."""
    if tail.name == "mantis":
        n, m = h.shape[:2]
        return tail(h.flatten(0, 1)).reshape(n, m, -1)
    return pooled(tail(h), patches, grid)


class Batches(readers.Tensors):
    """Token batches in which photos and forces pass through the tails. Gradients flow for `live` rows only; the others are read as they are."""

    def __init__(self, rows, store, sources, device, tails, chunk=32):
        super().__init__(rows, store, sources, device)
        self.tails, self.chunk, self.live = tails, chunk, None

    def batch(self, index):
        out = super().batch(index)
        for name, tail in self.tails.items():
            if name not in out:
                continue
            i, x, *rest = out[name]
            items = [self.store[self.rows.ids[j]] for j in i]
            grad = np.zeros(len(i), bool) if self.live is None or not torch.is_grad_enabled() else np.isin(i, self.live)
            x = x.clone()
            for rows, on in ((np.flatnonzero(grad), True), (np.flatnonzero(~grad), False)):
                for a in range(0, len(rows), self.chunk):
                    r = rows[a:a + self.chunk]
                    h = torch.as_tensor(np.stack([items[j]["trunk"] for j in r]), device=self.device).float()
                    p = None if tail.name == "mantis" else torch.as_tensor(np.stack([items[j]["patches"] for j in r]), device=self.device)
                    with torch.set_grad_enabled(on):
                        new = through(tail, h, p, self.store.image_grid)
                    x = x.index_put((torch.as_tensor(r, device=self.device),), new)  # outside, or the graph of the live rows is lost
            out[name] = (i, x, *rest)
        return out


@dataclass
class JointReader(readers.NeuralReader):
    tails: dict = field(default_factory=dict)
    grid: int = 8

    @torch.no_grad()
    def __call__(self, events, tokens):
        device, new = next(self.encoder.parameters()).device, dict(tokens)
        for name, tail in self.tails.items():
            mine = [i for i, k in zip(events.ids, events.src) if self.names[k] == name]
            for a in range(0, len(mine), 32):
                part = mine[a:a + 32]
                h = torch.as_tensor(np.stack([tokens[i]["trunk"] for i in part]), device=device).float()
                p = None if tail.name == "mantis" else torch.as_tensor(np.stack([tokens[i]["patches"] for i in part]), device=device)
                for i, x in zip(part, through(tail, h, p, self.grid).cpu().numpy()):
                    new[i] = dict(tokens[i], tokens=x)
        raw, _ = super().__call__(events, new)
        return raw, super().__call__(events, tokens)[1]  # the description that the graph sees stays the one it was fitted on


# the objective

class Objective:
    """The five terms on a batch of training tools, from trunk activations to paths."""

    def __init__(self, data, prox, first, rows, losses, batches, calibrator, s, seed):
        self.data, self.prox, self.rows, self.losses, self.batches, self.cal, self.s, self.seed = data, prox, rows, losses, batches, calibrator, s, seed
        self.baseline, self.sigma = first.baseline, data.sigma
        self.place = {e: i for i, e in enumerate(rows.ids)}
        self.life = data.remaining()
        self.width = torch.tensor(pt.scale(dict(enumerate(data.targets)), range(len(data.assets))), dtype=torch.float64)

    def readings(self, encoder, tools, rng=None):
        """(z [per tool: events, 4] in calibrated coordinates, [(row numbers, encoder output)] of the live rows). rng None: no gradient anywhere."""
        index = [np.array([self.place.get(n, -1) for n in self.data.events[t].ids]) for t in tools]
        every = np.sort(np.concatenate([i[i >= 0] for i in index]))
        live = np.zeros(0, int)
        if rng is not None:
            by = [every[self.rows.src[every] == k] for k in np.unique(self.rows.src[every])]
            live = np.concatenate([rng.choice(i, min(self.s["live"], len(i)), replace=False) for i in by])
        self.batches.live = live
        z, parts = {}, []
        for name, (i, x, ok, meta, num) in self.batches.batch(every).items():
            on = np.isin(i, live)
            for use, grad in ((on, True), (~on, False)):
                for a in np.array_split(np.flatnonzero(use), max(1, math.ceil(use.sum() / 64))):
                    if not len(a):
                        continue
                    r = torch.as_tensor(a, device=x.device)
                    with torch.set_grad_enabled(grad and rng is not None):
                        o = encoder(name, x[r], ok[r], meta[r], None if num is None else num[r])
                        c = self.cal.table.get(name)
                        level = self.losses.center + self.losses.spread * o["level"]
                        level = level if c is None else c["intercept"] + c["slope"] * level
                        change = o["change"] * torch.as_tensor(self.losses.width, dtype=torch.float32, device=x.device)
                        v = torch.cat([level[:, None], change], 1).double().cpu()
                    z |= dict(zip(i[a].tolist(), v))
                    if grad and rng is not None:
                        parts.append((torch.as_tensor(i[a], device=x.device), o))
        out = []
        for t, own in zip(tools, index):
            old = torch.as_tensor(np.nan_to_num(self.prox[t].z))
            out.append(torch.stack([z[int(r)] if r >= 0 else old[j] for j, r in enumerate(own)]) if len(own) else old)
        return out, parts

    def terms(self, law, encoder, tools, rng, k, grad=True):
        """{energy, event, proxy, rank, align}. law: (process, observation, graph)."""
        from .train import predictive_terms
        process, observation, graph = law
        ev = [self.data.events[t] for t in tools]
        z, parts = self.readings(encoder, tools, rng if grad else None)
        known = [np.isfinite(self.prox[t].z) for t in tools]
        px = [replace(self.prox[t], z=np.where(ok, v.detach().numpy(), np.nan)) for t, v, ok in zip(tools, z, known)]
        lo, _ = contexts(graph, ev, px, self.data.scaler, observation.scale.detach().numpy())
        tl = build_timeline(ev, px, lo)
        full = tl.z
        for a, (e, v, sl) in enumerate(zip(ev, z, slots(ev))):
            if len(e.ids):
                full = full.index_put((torch.full((len(sl),), a), torch.as_tensor(e.at), torch.as_tensor(sl)), v)
        tl = replace(tl, z=torch.where(tl.valid, full, torch.zeros_like(full)))
        noise = Noise(self.seed, stage="joint", update=k)
        out = Filter(process, observation, settings=Settings(self.s["particles"], self.s["nodes"], max_step=0.1), baseline=self.baseline).run(tl, noise)
        got = predictive_terms(self.data, process, out, tl, tools, self.s, noise, self.sigma, self.width, self.life, rng)
        if grad and parts:
            got |= {n: v.cpu().double() for n, v in (("rank", self.losses.ranking(parts)), ("align", self.losses.alignment(parts))) if v is not None}
        return got


WEIGHTS = dict(event="event", energy="energy", proxy="proxy", rank="rank_weight", align="align_weight")


def update(objective, law, encoder, tails, tools, opt, rng, k, reference, clip=1.0):
    """One optimiser step on all parts. Returns the raw terms and the norms of both groups of gradients."""
    s = objective.s
    outer = [p for p in encoder.parameters() if p.requires_grad] + [p for t in tails.values() for p in t.trained()]
    inner = [p for m in law if m is not None for p in m.parameters() if p.requires_grad]
    got = objective.terms(law, encoder, tools, rng, k)
    for n, v in got.items():
        reference.setdefault(n, max(abs(float(v.detach())), 1e-4))
    scaled = {n: s[WEIGHTS[n]] * v / reference[n] for n, v in got.items()}
    predictive = sum(v for n, v in scaled.items() if n != "proxy")
    of_law = torch.autograd.grad(predictive + scaled["proxy"], inner, retain_graph=True, allow_unused=True)
    of_encoder = torch.autograd.grad(predictive, outer, allow_unused=True)
    norms = []
    for params, grads in ((outer, of_encoder), (inner, of_law)):
        for p, g in zip(params, grads):
            p.grad = None if g is None else g
        norms.append(float(nn.utils.clip_grad_norm_([p for p in params if p.grad is not None], clip)))
    if not all(math.isfinite(v) for v in norms):
        raise ArithmeticError(f"update {k}: a gradient is not finite")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return {n: float(v.detach()) for n, v in got.items()}, norms


def tune(objective, first, encoder, tails, tools, held, s, seed, steps=None):
    """Tune copies on `tools`. held: tools to forecast every `every` updates. Returns (history, watch, snapshots of the state)."""
    law = tuple(None if m is None else copy.deepcopy(m).requires_grad_(True) for m in (first.process, first.observation, first.graph))
    encoder.requires_grad_(True)
    for n, p in encoder.named_parameters():
        if n.startswith(("guess", "next", "hidden")):
            p.requires_grad_(False)
    encoder.eval()
    outer = [p for p in encoder.parameters() if p.requires_grad] + [p for t in tails.values() for p in t.trained()]
    opt = torch.optim.AdamW([dict(params=outer, lr=s["lr"], weight_decay=1e-3), dict(params=[p for m in law if m is not None for p in m.parameters()], lr=s["law_lr"], weight_decay=1e-3)])
    rng, reference, history, watch, kept = np.random.default_rng([seed, 61]), {}, [], [], []

    def look(k):
        if held is None:
            return
        with torch.no_grad():
            got = [objective.terms(law, encoder, [t], np.random.default_rng([seed, 62, t]), 10 ** 6, grad=False) for t in held]
        watch.append([float(np.mean([float(g[n]) for g in got if n in g])) for n in ("energy", "event")])
        kept.append((k, copy.deepcopy({n: v.cpu() for n, v in encoder.state_dict().items()}), {a: {n: v.cpu().clone() for n, v in t.state_dict().items()} for a, t in tails.items()}))
    before = np.random.default_rng([seed, 63])
    with torch.no_grad():  # as in the other stages: mean absolute sizes on the training tools before the first update
        some = [sorted(before.choice(tools, min(s["tools"], len(tools)), replace=False).tolist()) for _ in range(s["references"])]
        reference |= readers.sizes([objective.terms(law, encoder, p, before, 10 ** 6 + 1 + j) for j, p in enumerate(some)])
    look(0)
    for k in range(steps if steps is not None else s["steps"]):
        pick = sorted(rng.choice(tools, min(s["tools"], len(tools)), replace=False).tolist())
        terms, norms = update(objective, law, encoder, tails, pick, opt, rng, k, reference)
        history.append({n: round(v, 4) for n, v in terms.items()} | dict(gradient=[round(v, 4) for v in norms]))
        if (k + 1) % s["every"] == 0:
            look(k + 1)
    return history, watch, kept


def fit(data, prox, first, rd, reader_settings, s, seed):
    """The joint stage: out-of-tool readings of all training tools by tuned copies, and one tuned reader for new tools."""
    from .train import exported, groups_of, prepared
    torch.manual_seed(seed)
    rows, _, parts, baseline, damage = prepared(data, reader_settings)
    device, old = s["device"], rd["reader"]
    routes = {n: prepare.ROUTES[n] for n in old.encoder.sources if n in data.store.keys}
    names = {f for f in readers.NeuralSettings.__dataclass_fields__}
    ns = readers.NeuralSettings(**{k: v for k, v in reader_settings.items() if k in names})

    def copies(tools, epochs, *name):
        """Heads trained as in the reader stage on these tools for so many epochs, and untouched tails. name: numbers that name its random numbers."""
        torch.manual_seed(1000 * seed + 100 * name[0] + name[1])
        c, sp, wd, base = readers.scales(rows, np.isin(rows.tool, tools))
        losses = readers.Losses(rows, ns, c, sp, wd, device, base)
        enc = copy.deepcopy(old.describer).requires_grad_(True).to(device)
        readers.supervised(enc, readers.Tensors(rows, data.store, data.sources, device), losses, tools, None, ns, np.random.default_rng([seed, *name]), epochs)
        tails = {n: Tail(r, s["mode"], s["rank"], device) for n, r in routes.items()}
        return enc, tails, losses
    def tuned(tools, held, epochs, *name):
        """A copy of `tools` that is scored on `held` at every look. Returns (encoder, tails, batches, losses, history, scores, snapshots, best look)."""
        enc, tails, losses = copies(tools, epochs, *name)
        batches = Batches(rows, data.store, data.sources, device, tails)
        history, watch, kept = tune(Objective(data, prox, first, rows, losses, batches, rd["calibrator"], s, seed + name[1]), first, enc, tails, tools, held, s, seed + name[1])
        gain = np.array(watch) / np.maximum(np.abs(watch[0]), 1e-4)
        return enc, tails, batches, losses, history, watch, kept, int(np.argmin(gain.mean(1)))
    if len(parts) < 3:
        raise ContractError("the steps behind the readings of a group are chosen by a copy without this group and one more; this needs three groups")
    every, runs, report, raw = np.unique(rows.tool), [], [], np.full((len(rows.ids), 4), np.nan)
    for k, g in enumerate(parts):
        fit_on, stop, epochs = np.array([t for t in every if t not in g]), [int(t) for t in parts[(k + 1) % len(parts)]], rd["report"]["folds"][k]["used"]
        # how long the copy that reads the group was trained is said by one that has not seen the group. Copies of other groups have
        *_, look = tuned(np.array([t for t in fit_on if t not in stop]), stop, epochs, 4, k)
        enc, tails, batches, losses, history, watch, kept, best = tuned(fit_on, list(g), epochs, 2, k)
        held, (at, a, b) = np.flatnonzero(np.isin(rows.tool, g)), kept[look]
        enc.load_state_dict(a)
        for n, t in tails.items():
            t.load_state_dict(b[n])
        raw[held] = readers.predict(enc, batches, losses, held)[0]
        runs.append(best)
        report.append(dict(held=[int(t) for t in g], best=int(kept[best][0]), used=int(at), stopped_by=stop, watch=np.round(watch, 4).tolist(), history=history[::5]))
        del enc, tails, batches
    steps = int(np.median(runs)) * s["every"]
    enc, tails, losses = copies(every, rd["report"]["epochs"], 3, 0)
    o = Objective(data, prox, first, rows, losses, Batches(rows, data.store, data.sources, device, tails), rd["calibrator"], s, seed + 99)
    history, _, _ = tune(o, first, enc, tails, every, None, s, seed + 99, steps)
    trained = sum(p.numel() for t in tails.values() for p in t.trained())
    for m in (enc, *tails.values()):
        m.eval().requires_grad_(False).to("cpu")
    reader = JointReader(enc, old.describer, data.sources.names, None, losses.center, losses.spread, np.asarray(losses.width), ns.rate, old.shown, tails=tails, grid=data.store.image_grid)
    vec = np.zeros((len(rows.ids), en.SHARED + en.PRIVATE), np.float32)
    place = {e: i for i, e in enumerate(rows.ids)}
    for e in data.events:
        for i, n in enumerate(e.ids):
            if n in place:
                vec[place[n]] = rd["vector"][e.asset][i]
    about = dict(mode=s["mode"], rank=s["rank"], steps=steps, native_parameters_trained=trained, folds=report, final=history[::5])
    return exported(data, rows, raw, vec, reader, baseline, dict(epochs=rd["report"]["epochs"], damage_error_um=damage, joint=about))
