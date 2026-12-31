"""Fitting, stage by stage, on the tools of one FitScope (V3.1, 4.2 and D1).

    reader     proxies of damage and progression, cross-fitted over training tools
    dynamics   the wear process from raw training readings alone
    law        the learned observation law and its graph, given reference trajectories, with the process fixed
    forecast   process, law and graph together on joint future wear and the event, from sensor evidence only
    proposal   the learned proposal, with everything else fixed
    bridge     from the latent crossing to the registered smoothed endpoint

Each stage is stored under a key made of its own settings, the scope, the seed and the stages before it. Labels are read through the scoped
registry only; a held-out tool cannot be asked for.
"""

import copy
import dataclasses
import inspect
import io
import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from scipy import special, stats
from torch import nn

from p14_common import adapters
from p14_common.artifacts import load_checkpoint, save_checkpoint
from p14_common.contracts import SCHEMA_VERSION, ContractError, digest
from p14_common.labels import training_targets
from p14_common.replay import Intervention, queries, visible_prefix

from . import availability, claims, histories, matches, mechanisms, readers, sources
from . import progression_targets as pt
from .conditional_innovations import BIAS, ESCALATED, SIZE, ObservationModel, faded
from .evaluate import Forecaster, Parts, contexts, model_digest, without_offsets
from .observations import SOURCES, Calibrator, ChangeBaseline, Proxies, Scaler, build_timeline, compile_events
from .path_scores import energy, student
from .process import Noise, ProcessSpec, State, WearProcess, clipped
from .smc import Filter, Proposal, Settings, joined, log_gamma, pick, standard_log_prob, trajectories
from .survival import EDGES, EndpointBridge, at_floor, crossings, grid_paths, interval_nll, rao_blackwell, survival_from_hits

# configuration

SCHEMA = dict(
    data=dict(dataset="nonastreda", limit=110.0),
    reader=dict(kind="neural", strict_exports=False, groups=2, pretrain_epochs=60, stop=True, epochs=60, warmup=5, patience=10, lr=3e-4, weight_decay=1e-3, clip=1.0, align="conditional", align_weight=0.1,
                rate=True, rank_weight=0.1, nuisance_weight=0.01, proxy_weight=0.5, tolerance=10.0, match_error=0.0, band=1.0, corruption=0.05, sources=None, pairs=True, words=True, encoder="frozen", features="tokens", device="cpu"),
    process=dict(kind="neural", clock=1.0, dispersion="rate", relaxation=1.0, profile=(0.25, 0.5, 1.0, 2.0, 4.0), profile_steps=40, error=0.0, max_step=0.05, steps=80, lr=1e-2, particles=48, nodes=9, individual=True, block_offsets=False,
                 offset_growth=False, memory=0, memory_kind="sde", memory_noise=True, memory_steps=80),
    law=dict(history="graph", rank=4, nu=5.0, progression=True, window=16, steps=200, patience=5, lr=2e-3, paths=16, bias="family", recall=True, foreign=0.0, floor=0.2, device="cpu"),
    forecast=dict(steps=120, lr=3e-4, stop=True, particles=32, nodes=9, paths=64, tools=4, landmarks=8, event=1.0, energy=1.0, proxy=0.5, robust=True, bridge=True, worst=0.0, references=8),  # references: batches before the first update that set what each term is divided by
    proposal=dict(steps=0, lr=1e-3, particles=128, gamma=False),
    filter=dict(particles=256, nodes=30, bank="cells", threshold=0.5, tries=8, evidence=1.0),
    augment=dict(kind="none", tools=8, steps=30),  # none, model, broken, repeat
    mechanism=dict(kind="physical"),  # physical, clock_only, direct, ratio, mixture
    joint=dict(mode="off", rank=8, steps=40, every=5, lr=1e-4, law_lr=5e-4, tools=2, landmarks=8, live=16, paths=64, particles=32, nodes=9, event=1.0, energy=1.0, proxy=0.5, rank_weight=0.1,
               align_weight=0.1, references=8, device="cpu"))  # off, frozen, lora, blocks: what of the encoders' last two blocks is trained with the whole objective

VERSION = dict(static=1, relaxation=1, dynamics=3, memory=2, reader=8, law=9, forecast=7, proposal=3, bridge=3, life=1, gate=1, augment=1, joint=5)  # raised when the code of a stage changes its result; sources.py catches what this forgets


# Settings that came after the first stages were stored. They enter a name only where they are used, so that finished stages keep theirs.
LATER = dict(reader=dict(strict_exports=False, pairs=True, words=True, encoder="frozen", features="tokens", stop=False, match_error=0.0), process=dict(profile=(), profile_steps=40, error=0.0, offset_growth=False, memory=0, memory_kind="sde", memory_noise=True, memory_steps=80), law=dict(bias="family", recall=True, foreign=0.0), forecast=dict(worst=0.0, stop=False), proposal=dict(gamma=False),
             filter=dict(evidence=1.0))
FORMER = dict(data=dict(horizons="nominal", blocks=False), law=dict(shared_bias=True))  # settings that are gone, with the only value they ever had


def identity(config):
    """What decides a result. Where it was computed is recorded beside it, not part of its name; neither is a stage that is off."""
    plain = lambda k, s: {n: v for n, v in s.items() if n != "device" and not (n in LATER.get(k, {}) and v == LATER[k][n])}
    return {k: plain(k, s) | FORMER.get(k, {}) for k, s in config.items() if not (k == "joint" and s["mode"] == "off")}


def configure(*changes):
    """Full settings from the defaults and nested changes. An unknown name or a wrong type is refused."""
    out = {k: dict(v) for k, v in SCHEMA.items()}
    for c in changes:
        for section, values in (c or {}).items():
            if section not in out:
                raise ContractError(f"unknown section {section!r}")
            for k, v in (values or {}).items():
                if k not in SCHEMA[section]:
                    raise ContractError(f"unknown setting {section}.{k}")
                old = SCHEMA[section][k]
                if isinstance(old, bool) != isinstance(v, bool) or (isinstance(old, str) and not isinstance(v, str)) or (isinstance(old, (int, float)) and not isinstance(v, (int, float))):
                    raise ContractError(f"{section}.{k} = {v!r} has the wrong type")
                out[section][k] = tuple(v) if isinstance(v, list) else v
    return out


# training data

class TrainingData:
    """Records, features and scoped labels of the training tools of one split."""

    def __init__(self, scope, dataset, records, links, registry, store, labels, limit=110.0):
        self.scope, self.dataset, self.store, self.labels, self.limit = scope, dataset, store, labels, limit
        self.records, self.links, self.registry = records, links, registry
        self.sources, self.assets = SOURCES[dataset], scope.fit
        self.per_ks = {"cutting_s": 1000.0}.get(registry.exposure_unit, 1000.0)
        self.events, self.other, self.wear, self.query, self.blocks = [], [], [], [], []
        for a in self.assets:
            mine = [r for r in records if r.acquisition.asset == a]
            own = {r.event_id for r in mine}
            link = [k for k in links if k.child in own]
            q = queries(mine, a)
            view = lambda how: compile_events(visible_prefix(mine, link, q[-1], how, registry), self.sources, getattr(store, "quality", None))
            raw = frozenset(r.event_id for r in mine if r.acquisition.view == "raw")
            self.events.append(view(None))
            self.other.append(view(Intervention("raw lost", lost=raw)))  # what is left are the sentences
            t = training_targets(scope, [v.query_id for v in q], labels)
            self.wear.append(np.asarray(t.value, float))
            self.query.append([v.query_id for v in q])
            self.blocks.append([c.acquisition.block for c in sorted((r for r in mine if r.acquisition.modality == "clock"), key=lambda r: r.order_key)])
        self.scaler = Scaler().fit(np.concatenate([e.meta for e in (*self.events, *self.other)]))
        self.targets = [pt.make(1000 * e.s[e.passes], w) for e, w in zip(self.events, self.wear)]
        self.sigma, self.life, self.grades, self.offsets = 8.0, None, self.wear, None  # grades: as read; wear: without the offset of the place
        self.scale = pt.scale(dict(enumerate(self.targets)), range(len(self.assets)))

    def release(self):
        """Whether the machine delivered its signal at a pass, against exposure, the pass before and the wear, on the training tools (B2)."""
        from .scenarios import FEEDS
        of = [availability.deliveries([r for r in self.records if r.acquisition.asset == a], FEEDS["signal"]) for a in self.assets]
        fill = lambda s, w: np.interp(s, s[np.isfinite(w)], w[np.isfinite(w)]) if np.isfinite(w).any() else w
        return availability.fit_release([s for s, _ in of], [c for _, c in of], [fill(s, np.asarray(w, float)) for (s, _), w in zip(of, self.grades)])

    def place(self, growth):
        """From here on `wear` and `targets` are those of the tool: every reading without what its place shows more (C1)."""
        s = [e.s[e.passes] for e in self.events]
        self.offsets = o = pt.fit_offsets(s, self.grades, self.blocks, growth)
        self.wear = [w - np.array([o.of(b, x, t) for b, x in zip(self.blocks[t], s[t])]) for t, w in enumerate(self.grades)]
        self.targets = [pt.make(1000 * x, w) for x, w in zip(s, self.wear)]

    def remaining(self, definition="power-110"):
        """Per tool {pass index: s}: the registered endpoint of the training tools, where it exists."""
        if self.life is not None:
            return self.life
        out = [{} for _ in self.assets]
        place = {q: (t, i) for t, qs in enumerate(self.query) for i, q in enumerate(qs)}
        try:
            rows = self.labels.outcomes(self.scope, "retrospective_rul", definition)
        except (ContractError, KeyError):
            rows = []
        for o in rows:
            if o.query_id in place:
                t, g = place[o.query_id]
                out[t][g] = o.value
        if not rows:  # no registered endpoint: the bracket of the first reading at the limit
            for t, (e, w) in enumerate(zip(self.events, self.wear)):
                hit = np.flatnonzero(w >= self.limit)
                if len(hit):
                    s = 1000 * e.s[e.passes]
                    out[t] = {k: s[hit[0]] - s[k] for k in range(hit[0])}
        return out

    def lives(self):
        """(shortest, longest) life of the training tools in exposure units, or None. Used to flag forecasts beyond them, never to change one."""
        end = [1000 * e.s[e.passes[g]] + left for e, of in zip(self.events, self.remaining()) for g, left in list(of.items())[:1]]
        return [float(min(end)), float(max(end))] if end else None

    def rows(self):
        """All readings, natural ones and stand-in sentences, with their targets."""
        parts = []
        for t, (natural, other) in enumerate(zip(self.events, self.other)):
            top = natural.s[-1]
            names = {b: i for i, b in enumerate(sorted({str(v) for v in self.blocks[t] if v is not None}))}
            for e in (natural, other):
                k = np.array([i for i, n in enumerate(e.ids) if n in self.store], int)
                if not len(k):
                    continue
                at = np.searchsorted(e.passes, e.at[k])  # pass index of each reading
                T, b = self.targets[t], np.array([names.get(str(v), -1) for v in self.blocks[t]])
                s = e.s[e.passes][at]
                parts.append(([e.ids[i] for i in k], e.src[k], np.full(len(k), t), at, s, self.scaler(e.meta[k]), self.grades[t][at], T.change[at], T.gap[at] / 1000, b[at],
                              np.minimum((3 * s / top).astype(int), 2)))
        return readers.Rows([i for p in parts for i in p[0]], *(np.concatenate([p[j] for p in parts]) for j in range(1, 11)), self.sigma)


# stage store

class Stages:
    def __init__(self, root, code, strict=False, wait=True):
        """strict: a missing stage is an error instead of a reason to fit it. wait: a stage that another process is fitting is waited for;
        otherwise claims.Busy is raised, so that a worker can take another job."""
        self.root, self.code, self.strict, self.wait = Path(root), code, strict, wait
        self.used = []  # (stage, digest) of everything that was handed out, for the report of what a result was made from

    def get(self, name, key, about, make):
        """(content, digest, seconds spent now). A finished stage is loaded, never rewritten, and only one that the present code made (sources.py).
        make: function without arguments, or with one: the claims.Part that keeps its unfinished state."""
        made_by = sources.of_stage(name)
        key = digest([key, made_by])
        path = self.root / name / key[:20]
        done, claim = path / "CHECKPOINT.json", claims.Claim(path.with_name(path.name + ".claim"))
        while not done.exists():
            if self.strict:
                raise FileNotFoundError(f"no checkpoint of stage {name} for these settings: {path}")
            try:
                claim.take()
                break
            except claims.Busy:
                if not self.wait:
                    raise
                time.sleep(5)
        try:
            if not done.exists():
                self._make(path, name, key, dict(about, sources=made_by), make)
        finally:
            claim.release()
        blobs, head, d = load_checkpoint(path, dict(key=key, sources=made_by))
        self.used.append((name, d))
        return torch.load(io.BytesIO(blobs["content.pt"]), weights_only=False), d, head.get("seconds")

    def _make(self, path, name, key, about, make):
        part, t, blob = claims.Part(path.with_name(path.name + ".part")), time.perf_counter(), io.BytesIO()
        torch.save(make(part) if "part" in inspect.signature(make).parameters else make(), blob)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            save_checkpoint(path, {"content.pt": blob.getvalue()}, dict(about, stage=name, key=key, schema=SCHEMA_VERSION, code=self.code, seconds=round(time.perf_counter() - t, 1)))
        except (PermissionError, FileExistsError):
            pass  # a job that was thought dead finished the same stage first; its result is used
        part.drop()


# dynamics

def exact_static(data, c, individual=True, error=0.0):
    """Dispersion, reading error and population of the static process by the exact grid sums of step 5, on the training tools' raw readings.
    error: assumed scale of a reading of the wear in um; 0: the most likely one. Without repeated readings the two are not told apart from
    the dispersion by measurement, so several assumptions are compared (D1)."""
    from wp10_hcdg import dynamics
    from wp10_hcdg.train import KAPPAS, NOISES
    NOISES = NOISES if not error else (float(error),)
    g = dynamics.grid(c, spacing=1.0)
    hyper = dynamics.Hyper() if individual else dynamics.Hyper(rate_sd=(0.02, 0.03))
    tables = [dynamics.grade_tables([None if np.isnan(v) else float(v) for v in w], 1000 * e.s[e.passes], c, KAPPAS, NOISES, g) for e, w in zip(data.events, data.wear)]
    fits = {k: dynamics.fit_prior([t[k] for t in tables], dynamics.Process(c, *k), g, hyper) for k in tables[0]}
    (kappa, noise), best = max(fits.items(), key=lambda kv: kv[1].log_evidence)
    s = best.summary
    return dict(kappa=float(kappa), sigma=float(noise), mu=math.log(s["rate_median"] / dynamics.S_REF ** c), sigma_u=max(s["rate_sd"], 0.02), w0_mean=max(s["w0_mean"], 0.5),
                w0_sd=max(s["w0_sd"], 0.5), log_evidence=best.log_evidence)


def grade_timeline(data, prox=None, dtype=torch.float64):
    """The raw readings as evidence, with proxies `prox` beside them if given."""
    empty = prox or [Proxies(np.full((len(e.ids), 4), np.nan), np.full((len(e.ids), 4), np.nan), np.zeros((len(e.ids), 0))) for e in data.events]
    return build_timeline(data.events, empty, grades=[{int(g): v for g, v in zip(e.passes, w) if np.isfinite(v)} for e, w in zip(data.events, data.wear)], dtype=dtype)


def profile_relaxation(data, start, s):
    """How fast the transient part of the wear rate forgets, lambda per ks: profiled on the training tools (C1). For every value the rest of
    the process is fitted four times, each time without a quarter of the tools, and judged on their raw readings.

    The value of `relaxation` stays unless another one is better by more than a standard error over the tools: a lasting offset and a very
    slow transient look alike in the data. What lies within one standard error of the best is reported as equivalent."""
    T, own = len(data.assets), float(s["relaxation"])
    values, loss = sorted({own, *map(float, s["profile"])}), {}
    if len(values) == 1:
        return dict(relaxation=own, table={})
    for lam in values:
        each = np.zeros((s["profile_steps"] // 10 + 1, T))
        for g in (v.tolist() for v in np.array_split(np.arange(T), min(4, T))):
            each[:, g] = steps_on(data, grade_timeline(data), lambda: fresh_process(start, dict(s, relaxation=lam), 0), start["sigma"], s, 0, s["profile_steps"], s["lr"], g, patience=None)[2][:, g]
        loss[lam] = each[int(np.argmin(each.sum(1)))]
    error = lambda a, b: float((loss[a] - loss[b]).std(ddof=1) / math.sqrt(T)) if T > 1 else math.inf
    best = min(values, key=lambda v: (loss[v].sum(), v))
    chosen = best if loss[own].mean() - loss[best].mean() > error(own, best) else own
    return dict(relaxation=chosen, best=best, equivalent=[v for v in values if loss[v].mean() - loss[best].mean() <= error(v, best) or v == best],
                table={v: dict(held_out=round(float(loss[v].mean()), 4), by_tool=loss[v].round(3).tolist()) for v in values})


def fresh_process(start, s, seed):
    kappa = start["kappa"] if s["dispersion"] == "rate" else start["kappa"] * math.exp(start["mu"])
    torch.manual_seed(seed)
    return WearProcess(ProcessSpec(s["kind"], s["clock"], kappa, s["dispersion"], s["relaxation"], 0, s["max_step"], 32, start["w0_mean"]), start["mu"], start["sigma_u"], start["w0_mean"], start["w0_sd"])


def fit_dynamics(data, start, s, seed):
    """The process from raw readings: from the exact static fit, then the transient part by its marginal likelihood."""
    new = lambda: fresh_process(start, s, seed)
    return climb(data, grade_timeline(data), new, start["sigma"], s, seed, 0 if s["kind"] == "static" else s["steps"], s["lr"]) | dict(spec=new().spec, static=start)


def fit_memory(data, prox, dyn, s, seed):
    """The memory (see memory.py) on top of the fitted process, by the same likelihood of the raw readings and with the same two tools left
    out to say when to stop. No step at all leaves the process as it was. A memory that readings drive gets those of the cross-fitted reader;
    here they only drive it and are no evidence."""
    driven = s["memory_kind"] == "cde"
    spec = replace(dyn["spec"], memory=s["memory"], memory_kind=s["memory_kind"], memory_noise=s["memory_noise"], sources=len(data.sources.names) if driven else 0)

    def new():
        torch.manual_seed(seed)
        p = WearProcess(spec)
        lost = p.load_state_dict(dyn["state"], strict=False)
        if lost.unexpected_keys or any(not k.startswith("memory.") for k in lost.missing_keys):
            raise ContractError("the fitted process does not belong to this one")
        return p
    return climb(data, grade_timeline(data, prox if driven else None), new, dyn["sigma"], s, seed, s["memory_steps"], 0.3 * s["lr"]) | dict(spec=spec, static=dyn["static"], before=dyn["steps"])


def steps_on(data, tl, new, sigma, s, seed, steps, lr, held, patience=3):
    """Steps on the marginal likelihood of the raw readings from the process that `new` makes, without the tools `held`. Returns (process,
    history, minus log likelihood of every tool [check, tool], one check in ten steps, that ends once the tools left out got no better)."""
    T, p = len(data.assets), new()
    free = [q for n, q in p.named_parameters() if n not in ("gamma",) and (s["individual"] or n != "raw_sigma_u")]
    opt, use = torch.optim.Adam(free, lr=lr), torch.tensor([t not in held for t in range(T)])
    how, history, curve = Settings(s["particles"], s["nodes"], grades=True, readings=False, max_step=0.1), [], []

    def watch():
        with torch.no_grad():
            curve.append(-torch.stack([Filter(p, settings=how, grade_sigma=sigma).run(tl, Noise(seed, stage="dynamics-watch", draw=j)).log_z for j in range(4)]).mean(0).numpy())
    for k in range(steps):
        if held and k % 10 == 0:
            watch()
            if patience and len(curve) - 1 - int(np.argmin([c[held].sum() for c in curve])) >= patience:
                break
        z = Filter(p, settings=how, grade_sigma=sigma).run(tl, Noise(seed, stage="dynamics", update=k)).log_z
        loss = -z[use].sum() + p.penalty() * float(use.sum()) / T
        opt.zero_grad()
        loss.backward()
        clipped(free, 1.0 * T, f"physical process, update {k}")
        opt.step()
        history.append(round(float(loss.detach()), 3))
    else:
        if held:
            watch()
    return p, history, np.array(curve)


def climb(data, tl, new, sigma, s, seed, most, lr):
    """As many steps as were best for two tools left out. None at all keeps the weak transient of the start."""
    T, run = len(data.assets), lambda *a: steps_on(data, tl, new, sigma, s, seed, *a)
    curve, steps = [], 0
    if most:
        held = sorted(np.random.default_rng([seed, 12]).choice(T, 2 if T > 4 else 1, replace=False).tolist())
        curve = run(most, lr, held)[2][:, held].sum(1).round(3).tolist()
        steps = 10 * int(np.argmin(curve))
    p, history, _ = run(steps, lr, [])
    return dict(state={k: v.detach() for k, v in p.state_dict().items()}, sigma=sigma, history=history, watch=curve, steps=steps)


def process_of(content):
    p = WearProcess(content["spec"])
    p.load_state_dict(content["state"])
    return p


# observation law

def padded(arrays):
    n = max(len(a) for a in arrays)
    return np.stack([np.concatenate([a, np.zeros((n - len(a), *a.shape[1:]), a.dtype)]) for a in arrays])


def make_law(data, prox, s, seed, memory=0):
    torch.manual_seed(seed)
    names, D = data.sources, prox[0].vector.shape[1]
    z = np.concatenate([p.z for p in prox])
    scale = [20.0, *(max(2.0, float(np.nanstd(z[:, j]))) if np.isfinite(z[:, j]).sum() > 5 else 10.0 for j in (1, 2, 3))]
    # which sources share a lasting error (B5): those of one physical origin, none, or all; `none` also leaves out the error itself
    ways = dict(family=names.families, source=tuple(range(len(names.names))), all=(0,) * len(names.names), none=names.families)
    if s["bias"] not in ways:
        raise ContractError(f"unknown structure of the lasting errors {s['bias']!r}")
    families = ways[s["bias"]]
    graph = histories.make(s["history"], len(names.names), 28 + D, window=s["window"]) if s["history"] != "none" else None
    coordinates = (True, *(s["progression"],) * 3)
    if graph is not None:
        graph.levels_only = not s["progression"]  # the control without rate evidence gets none through the history either
    return ObservationModel(names.names, families, rank=s["rank"] if graph else 0, nu=math.inf if s["nu"] <= 0 else s["nu"], scale=scale, coordinates=coordinates, floor=s["floor"], biased=s["bias"] != "none",
                            memory=memory, foreign=anybody(data, prox, scale, s["foreign"]) if s["foreign"] else None), graph


def anybody(data, prox, scale, share):
    """What a force reading looks like that has nothing to do with the tool (E3, contamination): the readings of that source over the training
    tools, every tool counting once. (probability per source, means, covariances) in units of the fixed scale; other sources are never foreign."""
    S = len(data.sources.names)
    p, mean, cov = np.zeros(S), np.zeros((S, 4)), np.tile(np.eye(4), (S, 1, 1))
    for k, name in enumerate(data.sources.names):
        some = [v[np.isfinite(v).any(1)] for v in (q.z[e.src == k] / scale for q, e in zip(prox, data.events))]
        some = [v for v in some if len(v)]
        if "force" not in name or sum(map(len, some)) < 8:
            continue
        z, w = np.concatenate(some), np.concatenate([np.full(len(v), 1 / len(v) / len(some)) for v in some])
        ok = np.isfinite(z)
        z, share_of = np.where(ok, z, 0.0), np.maximum((w[:, None] * ok).sum(0), 1e-9)
        mean[k] = (w[:, None] * z).sum(0) / share_of
        e = np.where(ok, z - mean[k], 0.0)
        cov[k] = np.where(np.eye(4) > 0, (w[:, None] * e ** 2).sum(0) / share_of, (e * w[:, None]).T @ e) + 0.01 * np.eye(4)
        p[k] = share
    return p.tolist(), mean, cov


def reference_paths(data, process, sigma, seed, n, particles=384):
    """Whole wear trajectories of the training tools given their own raw readings: the reference the law is fitted against."""
    with torch.no_grad():
        f = Filter(process, settings=Settings(particles, 9, grades=True, trace=True), grade_sigma=sigma)
        return trajectories(f.run(grade_timeline(data), Noise(seed, stage="reference")), n, Noise(seed, stage="reference", what="paths"))


class LawFit:
    """Density of the proxies of whole tools given reference trajectories, with the biases integrated out and the readings in their order."""

    def __init__(self, data, prox, process, observation, graph, baseline, paths, device="cpu"):
        """device: where the graph runs. The density itself is always computed in double precision on the CPU."""
        self.data, self.prox, self.process, self.obs, self.graph, self.baseline, self.device = data, prox, process, observation, graph, baseline, device
        W, v, u, *more = paths
        T = len(data.events)
        rows = [(t, i) for t, e in enumerate(data.events) for i in np.argsort(e.at, kind="stable") if np.isfinite(prox[t].z[i]).any()]
        t, i = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        pull = lambda f: np.array([f(data.events[a])[b] for a, b in rows])
        self.t, self.i = torch.as_tensor(t), torch.as_tensor(i)
        self.src = torch.as_tensor(pull(lambda e: e.src))
        at, begin, s = pull(lambda e: e.at), pull(lambda e: e.begin), pull(lambda e: e.s[e.at])
        z = np.stack([prox[a].z[b] for a, b in rows])
        self.z, self.valid = torch.as_tensor(np.nan_to_num(z)), torch.as_tensor(np.isfinite(z))
        self.s, self.duration = torch.as_tensor(s)[:, None], torch.as_tensor(s - pull(lambda e: e.s[e.begin]))[:, None]
        g = lambda a, k: a[self.t, :, torch.as_tensor(k)]
        self.W0, self.state = g(W, begin), State(g(W, at), u[self.t], g(v, at), None, *(g(k, at) for k in more))
        self.count = torch.bincount(self.t, minlength=T).double()
        # the readings of one source family on one tool form a chain; chains are independent given the trajectory
        family, chains = self.obs.family[self.src].numpy(), {}
        for r in range(len(rows)):
            chains.setdefault((int(t[r]), int(family[r])), []).append(r)
        L, keys = max(map(len, chains.values())), list(chains)
        self.chain = torch.tensor([c + [-1] * (L - len(c)) for c in chains.values()])
        self.chain_tool, self.chain_family = torch.tensor([k[0] for k in keys]), torch.tensor([k[1] for k in keys])
        place = torch.as_tensor(s)[self.chain.clamp_min(0)]
        self.gap = torch.diff(place, dim=1, prepend=torch.zeros(len(keys), 1, dtype=torch.float64)).clamp_min(0)

    @torch.no_grad()
    def start(self, use):
        """Closed-form start of the law on the tools of `use`: slope and intercept of every source and coordinate by regression on the mean
        reference state (for the rates beside wear and exposure, which move the target along the life of every tool), then the lasting and the passing part of its error, and how long the lasting part lasts, from the correlation of
        readings one and four apart. Gradient steps from slopes of one are far too short to unlearn a reading without content.

        Where readings can be foreign, regression and chance of each reading to be one take turns: a spread measured with the foreign readings
        in it is wide enough to pass them as ordinary, and gradient steps do not come back from there."""
        o = self.obs
        if not o.mixed:
            return self._start(use, np.ones(len(self.t)))
        other, may, own = o.anybody(self.src, self.z, self.valid).numpy(), o.may[self.src].numpy(), np.ones(len(self.t))
        mine = np.isin(self.t.numpy(), use)
        for _ in range(12):
            left = self._start(use, own)
            nu = o.nu if math.isfinite(o.nu) else 200.0
            size = left[1] * math.sqrt((nu - 2) / nu)
            with np.errstate(invalid="ignore"):
                here = np.nansum(stats.t.logpdf(left[0] / size, nu) - np.log(size), axis=1)
            odds = o.odds[self.src].numpy()
            bad = special.expit(odds + other - here)
            own = np.where(may & np.isfinite(left[0]).any(1), 1 - bad, 1.0)
            for k in np.flatnonzero(o.may.numpy()):
                i = np.flatnonzero((self.src.numpy() == k) & mine)
                if len(i):  # share of the foreign ones, every tool counting once; the prior weighs as much as twenty readings
                    share = (np.average(1 - own[i], weights=readers._equal(self.t.numpy()[i])) * len(i) + 20 * float(torch.sigmoid(o.before[k]))) / (len(i) + 20)
                    o.odds[k] = float(special.logit(np.clip(share, 1e-4, 0.5)))

    def _start(self, use, own):
        """One regression, with weight `own` [rows] of every reading. Returns its residuals and their spread [2, rows, D]."""
        o, memory = self.obs, [[[] for _ in range(2)] for _ in range(self.obs.families)]
        left = np.stack([np.full(self.z.shape, np.nan), np.ones(self.z.shape)])
        x = self.state
        base = (o.base(self.process, x, self.s, self.baseline, None).mean(1) / o.scale).numpy()
        W = x.W.mean(1).numpy() / 100
        z, ok, src, tool, s = (self.z / o.scale).numpy(), self.valid.numpy(), self.src.numpy(), self.t.numpy(), self.s[:, 0].numpy()
        for k in np.unique(src):
            for j in np.flatnonzero(o.use.numpy()):
                i = np.flatnonzero((src == k) & ok[:, j] & np.isin(tool, use))
                names, at = np.unique(tool[i], return_inverse=True)
                if len(i) < 8 or len(names) < 2:
                    o.slope[k, j] = 1.0 if j == 0 else 0.0
                    continue
                w, b, y, goal = readers._equal(tool[i]) * len(i) * own[i], base[i, j], z[i, j], 1.0 if j == 0 else 0.0
                A = np.ones((len(i), 1)) if j == 0 else np.stack([np.ones(len(i)), W[i], s[i]], 1)
                H = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([0.0] + [0.1] * (A.shape[1] - 1)), (A * w[:, None]).T)
                cb, cy = H @ b, H @ y
                b, y = b - A @ cb, y - A @ cy
                var = np.average(b ** 2, weights=w)
                # a speed differs between tools only, so its slope rests on as many cases as there are tools
                n = len(i) if j == 0 else len(names)
                slope = goal + (np.average(b * y, weights=w) - goal * var) * n / (var * n + 2 * var + 1e-3)
                r = y - slope * b
                pairs = lambda v, m: v[m:] * v[:-m]
                apart = lambda m: [np.average(pairs(r[at == t], m), weights=pairs(own[i][at == t], m) + 1e-9) for t in range(len(names)) if (at == t).sum() > m + 2]
                whole = float(np.average(r ** 2, weights=w))
                every = np.flatnonzero((src == k) & ok[:, j])  # also the tools left out, for the chance of their readings to be foreign
                B = np.ones((len(every), 1)) if j == 0 else np.stack([np.ones(len(every)), W[every], s[every]], 1)
                left[0, every, j], left[1, every, j] = z[every, j] - B @ cy - slope * (base[every, j] - B @ cb), math.sqrt(max(whole, 1e-6))
                near, far = (float(np.clip(np.mean(apart(m) or [0.0]), 0.02 * whole, 0.98 * whole)) for m in (1, 4))
                step = [np.diff(s[i][at == t]).mean() for t in range(len(names)) if (at == t).sum() > 1]
                f = float(np.clip((far / near) ** (1 / 3), 0.5, 0.99))
                lasting = min(near / f, 0.95 * whole)
                o.slope[k, j], o.b3[k, 0, j] = slope, cy[0] - slope * cb[0]
                if j:
                    o.trend[k, :, j - 1] = torch.as_tensor(cy[1:] - slope * cb[1:])
                o.load[k, j, j] = math.sqrt(max(lasting, 1e-4))
                size = max(math.sqrt((whole - lasting) * (1 if math.isinf(o.nu) else 1 - 2 / o.nu)) - o.floor, 0.03)
                o.raw_diag[k, j] = math.log(math.expm1(size))
                if step:
                    memory[int(o.family[k])][0 if j == 0 else 1].append(math.log(np.clip(-float(np.mean(step)) / math.log(f), 0.05, 20.0)))
        for k, pair in enumerate(memory):
            for j, v in enumerate(pair):
                if v:
                    o.log_memory[k, j] = float(np.mean(v))
        return left

    def density(self, noise):
        """[T] log density per tool, mean over its reference trajectories."""
        lo, _ = contexts(self.graph, self.data.events, self.prox, self.data.scaler, self.obs.scale.numpy(), self.device)
        h, o = None if lo is None else lo.cpu()[self.t, self.i].double(), self.obs
        e, low, count = o.residual(self.process, self.src, self.z, self.valid, self.W0, self.state, self.s, self.duration, self.baseline, h,
                                   torch.zeros(len(self.t), 0, dtype=torch.float64))
        b = o.know_nothing((len(self.chain), self.W0.shape[1]), e.dtype, "cpu")[..., :SIZE]
        memory, total, other = o.memory[self.chain_family], 0.0, o.anybody(self.src, self.z, self.valid)
        for k in range(self.chain.shape[1]):
            r, there = self.chain[:, k].clamp_min(0), self.chain[:, k] >= 0
            f = torch.exp(-self.gap[:, k, None] / memory)[:, None]
            b = torch.where((self.gap[:, k] > 0)[:, None, None], faded(b, f), b)
            ll, b = o.absorb(self.src[r], self.valid[r] & there[:, None], e[r], low[r], count[r] * there, b, noise.at(reading=k), None if other is None else other[r])
            total = total + ll.mean(1)
        return torch.zeros(len(self.count), dtype=torch.float64).index_add(0, self.chain_tool, total)

    @torch.no_grad()
    def innovations(self, noise):
        """What the law leaves unexplained of every reading, mean over the reference trajectories, in units of the fixed scale: with the state
        alone, with the history beside it, and with what the earlier readings of its family said about their lasting error [3, rows, D]."""
        lo, _ = contexts(self.graph, self.data.events, self.prox, self.data.scaler, self.obs.scale.numpy(), self.device)
        h, o = None if lo is None else lo.cpu()[self.t, self.i].double(), self.obs
        given = self.process, self.src, self.z, self.valid, self.W0, self.state, self.s, self.duration, self.baseline
        empty = torch.zeros(len(self.t), 0, dtype=torch.float64)
        alone = o.residual(*given, None if h is None else torch.zeros_like(h), empty)[0]
        e, low, count = o.residual(*given, h, empty)
        left, memory = e.clone(), o.memory[self.chain_family]
        b = o.know_nothing((len(self.chain), self.W0.shape[1]), e.dtype, "cpu")[..., :SIZE]
        for k in range(self.chain.shape[1]):
            r, there = self.chain[:, k].clamp_min(0), self.chain[:, k] >= 0
            b = torch.where((self.gap[:, k] > 0)[:, None, None], faded(b, torch.exp(-self.gap[:, k, None] / memory)[:, None]), b)
            left[r[there]] = (e[r] - b[..., :BIAS] @ o.loading(self.src[r]))[there]
            _, b = o.absorb(self.src[r], self.valid[r] & there[:, None], e[r], low[r], count[r] * there, b, noise.at(reading=k))
        return torch.where(self.valid[None] & o.use, torch.stack([v.mean(1) for v in (alone, e, left)]), torch.nan).numpy()

    def penalty(self):
        g = 0.0 if self.graph is None else 1e-3 * sum((p ** 2).sum() for n, p in self.graph.named_parameters() if n.endswith("weight"))
        return self.obs.penalty() + g


def train_law(data, prox, process, baseline, paths, s, seed, steps, train, watch=False):
    """Gradient steps on the law with the tools `train`. With `watch`, the tools left out say when to stop, and the law and graph that were best
    for them are returned instead of the last ones. Returns (law, graph, their curve, history)."""
    T = len(data.assets)
    obs, graph = make_law(data, prox, s, seed, process.spec.memory if s["recall"] else 0)
    graph = graph and graph.to(s["device"])
    fit = LawFit(data, prox, process, obs, graph, baseline, paths, s["device"])
    fit.start(train)
    body = [*obs.parameters(), *(graph.parameters() if graph else ())]
    odds = [obs.odds] if obs.mixed else []  # one number that has to cover a wide range; at the rate of the weights it would stay where it began
    opt = torch.optim.AdamW([dict(params=[p for p in body if not any(p is o for o in odds)], times=1.0), *(dict(params=[o], times=25.0) for o in odds)], lr=s["lr"], weight_decay=0.0)
    use, n, curve, history, best = torch.tensor([t in train for t in range(T)]), fit.count, [], [], None
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = s["lr"] * g["times"] * min(1.0, (k + 1) / 10)
        if graph:
            graph.train()
        loss = (-(fit.density(Noise(seed, stage="law", update=k))[use]).sum() + fit.penalty()) / n[use].sum()
        opt.zero_grad()
        loss.backward()
        clipped(body, 1.0, f"law of the readings, update {k}", foreach=False)
        opt.step()
        history.append(round(float(loss.detach()), 4))
        if watch and k % 10 == 9:
            if graph:
                graph.eval()
            with torch.no_grad():
                v = torch.stack([fit.density(Noise(seed, stage="law-watch", draw=j)) for j in range(2)]).mean(0)
            curve.append(round(float(-(v[~use]).sum() / n[~use].sum()), 4))
            if best is None or curve[-1] < min(curve[:-1]):
                best = copy.deepcopy((obs, graph))
            if len(curve) - int(np.argmin(curve)) > s["patience"]:
                break
    return *(best or (obs, graph)), curve, history


def fit_law(data, prox, process, sigma, baseline, s, seed):
    """Fit on all training tools for as many steps as was best for two tools left out."""
    paths = reference_paths(data, process, sigma, seed, s["paths"])
    T = len(data.assets)
    held = sorted(np.random.default_rng([seed, 11]).choice(T, 2 if T > 4 else 1, replace=False).tolist())
    run = lambda *a: train_law(data, prox, process, baseline, paths, s, seed, *a)
    *without, curve, _ = run(s["steps"], [t for t in range(T) if t not in held], True)
    steps = 10 * (int(np.argmin(curve)) + 1)
    obs, graph, _, history = run(steps, list(range(T)))
    freeze = lambda m: None if m is None else m.cpu().eval().requires_grad_(False)
    out = dict(observation=freeze(obs), graph=freeze(graph), steps=steps, watch=curve, history=history, held=held, without=[freeze(m) for m in without])  # `without` has not seen `held`
    if obs.mixed:
        out["foreign"] = {n: round(float(torch.sigmoid(obs.odds[k])), 4) for k, n in enumerate(data.sources.names) if bool(obs.may[k])}
    return out


# joint forecast stage

TRAIN_EDGES = np.array([0, 300, 600, 900, 1500, 2100, 3000, 4500, 6000, 9000.0])  # s; coarse bins with enough paths in each


def subset(tl, t):
    f = lambda v: v[t] if torch.is_tensor(v) else v
    return replace(tl, **{k.name: f(getattr(tl, k.name)) for k in dataclasses.fields(tl)})


def predictive_terms(data, process, out, tl, pickd, s, noise, sigma, width, life, rng, tail=None, shown=None):
    """{energy, event, proxy} of forecasts from landmarks of the picked tools, given the filter's result. Tools count equally. tail: a dictionary that takes
    how many event terms there were and how many of them only the numerical floor kept finite. shown: the events as the model sees them; no forecast starts
    where a reading of an earlier pass is still on its way, since the state already holds it."""
    # landmarks: passes of each tool with at least one supported horizon
    rows = []
    for a, t in enumerate(pickd):
        ok = np.flatnonzero((data.targets[t].index >= 0).any(1))
        if shown is not None and len(ok):
            ok = ok[[not availability.waiting(shown[a], data.events[t].passes[k]) for k in ok]]
        rows += [(a, t, int(g)) for g in rng.choice(ok, min(s["landmarks"], len(ok)), replace=False)]
    states, logs, S0 = [], [], []
    for a, t, k_pass in rows:
        g = int(data.events[t].passes[k_pass])
        x, lw = out.early[g]
        one = joined(x, len(pickd)).map(lambda v: v[a:a + 1])
        y, i = pick(one, lw[a:a + 1], s["paths"], noise.at(what="pick", tool=a, position=g))
        w = torch.gather(lw[a:a + 1], 1, i)
        states.append(y), logs.append(w - w.detach()), S0.append(tl.s[a, g])  # value one, gradient of the weight
    x, w, s0 = State.cat(states), torch.softmax(torch.cat(logs), 1), torch.stack(S0)[:, None]
    gap = np.stack([data.targets[t].gap[g] for _, t, g in rows]) / 1000
    change = torch.as_tensor(np.nan_to_num(np.stack([data.targets[t].change[g] for _, t, g in rows])))
    ok = torch.as_tensor(np.isfinite(gap))
    ends = torch.as_tensor(np.where(np.isfinite(gap), gap, np.array([0.2, 0.4, 0.8])))
    path = grid_paths(process, x, s0, [ends[:, j:j + 1] for j in range(3)], noise.at(what="path"))
    n = noise.at(what="readings")
    D = path - x.W[..., None] + student(n, path.shape, 5.0) * sigma - (student(n, x.W.shape, 5.0) * sigma)[..., None]
    tool = torch.as_tensor([t for _, t, _ in rows])

    def mean(e, i):
        """Mean over tools; with `worst`, part of the weight lies on the worse half of them (D1)."""
        v = torch.stack([e[tool[i] == t].mean() for t in torch.unique(tool[i])])
        return v.mean() if not s.get("worst") else (1 - s["worst"]) * v.mean() + s["worst"] * v.topk((len(v) + 1) // 2).values.mean()
    parts = dict(energy=mean(energy(D, change, ok, width, w), torch.arange(len(rows))))
    have = [r for r, (_, t, g) in enumerate(rows) if g in life[t]]
    if have and s["event"]:
        i = torch.as_tensor(have)
        y = np.array([life[rows[r][1]][rows[r][2]] for r in have])
        surv = rao_blackwell(process, x.map(lambda v: v[i]), s0[i], torch.as_tensor(TRAIN_EDGES[1:] / 1000), noise.at(what="life"), (data.limit,), w=w[i], longest=0.3)[:, 0]
        first = (w[i] * torch.sigmoid((data.limit - x.W[i]) / 1.0)).sum(1, keepdim=True)
        surv = torch.cummin(torch.cat([first, surv], 1), 1).values
        b = np.searchsorted(TRAIN_EDGES, y, side="right") - 1
        seen = b < len(TRAIN_EDGES) - 1
        nll = interval_nll(surv, torch.as_tensor(np.minimum(b, len(TRAIN_EDGES) - 1)), torch.as_tensor(seen.astype(int)))
        if tail is not None:
            tail |= dict(events=len(nll), events_floored=at_floor(nll))
        parts["event"] = mean(nll, i)
    parts["proxy"] = -out.log_z.mean()  # the complete sequence (4.2); per reading it is a diagnostic
    if tail is not None:
        tail["proxy_per_reading"] = round(-float((out.log_z.detach() / tl.valid.any(-1).sum((1, 2)).clamp_min(1)).mean()), 4)
    return parts


def forecast_steps(data, prox, models, baseline, sigma, s, seed, steps, train, held=()):
    """`steps` steps on the composite objective with the tools `train`. Warm-up over five rounds of the tools, then a cosine down to the end of
    s["steps"] (4.1). held: tools that are watched every second round, always at the same moments and with the same noise; the steps end once
    these got no better for ten rounds. Clock and dispersion stay as fitted; discrete ancestors carry no gradient."""
    rng = np.random.default_rng([seed, 21])
    torch.manual_seed(seed)  # the graph drops features at random; whatever ran before must not matter
    process, observation, graph = (None if m is None else copy.deepcopy(m).requires_grad_(True) for m in models)
    body = [*process.parameters(), *observation.parameters(), *(graph.parameters() if graph else ())]
    opt = torch.optim.AdamW(body, lr=s["lr"], weight_decay=1e-3)
    width = torch.tensor(pt.scale(dict(enumerate(data.targets)), range(len(data.assets))), dtype=torch.float64)
    life, history, reference, curve, tail, views = data.remaining(), [], {}, [], {}, {}
    anchor = [p.detach().clone() for p in body]
    epoch = max(1, round(len(train) / s["tools"]))
    warm = max(1, min(5 * epoch, s["steps"] // 6))

    def terms(tools, noise, rng, robust, s):
        ev, px = [data.events[t] for t in tools], [prox[t] for t in tools]
        if robust:  # before the graph, so that nothing that was taken away comes back through the history
            ev, px, _ = map(list, zip(*(availability.disturbed(e, p, rng, 0.5, views) for e, p in zip(ev, px))))
        lo, _ = contexts(graph, ev, px, data.scaler, observation.scale.numpy())
        tl = build_timeline(ev, px, lo)
        out = Filter(process, observation, settings=Settings(s["particles"], s["nodes"], max_step=0.1), baseline=baseline).run(tl, noise)
        return predictive_terms(data, process, out, tl, tools, s, noise, sigma, width, life, rng, tail, ev)

    def total(parts):
        return sum(s[a] * b / reference.setdefault(a, max(abs(float(b.detach())), 1e-4)) for a, b in parts.items())

    def watch():
        if graph:
            graph.eval()
        with torch.no_grad():
            curve.append(round(float(total(terms(list(held), Noise(seed, stage="forecast-watch"), np.random.default_rng([seed, 22]), False, dict(s, landmarks=24, worst=0.0)))), 5))
    before = np.random.default_rng([seed, 23])
    with torch.no_grad():
        some = [sorted(before.choice(train, min(s["tools"], len(train)), replace=False).tolist()) for _ in range(s["references"])]
        reference |= readers.sizes([terms(p, Noise(seed, stage="forecast-size", update=j), before, s["robust"], s) for j, p in enumerate(some)])
    views.clear()  # what the training itself was shown is counted, not this
    if held:
        watch()  # before any step
    for k in range(steps):
        if held and k and k % (2 * epoch) == 0:
            watch()
            if len(curve) - 1 - int(np.argmin(curve)) >= 5:
                break
        for g in opt.param_groups:
            g["lr"] = s["lr"] * readers._lr(k, s["steps"], warm)
        pickd = sorted(rng.choice(train, min(s["tools"], len(train)), replace=False).tolist())
        if graph:
            graph.train()
        parts = terms(pickd, Noise(seed, stage="forecast", update=k), rng, s["robust"], s)
        near = sum(((p - q) ** 2).sum() for p, q in zip(body, anchor))  # stay close to the likelihood fit
        loss = total(parts) + 0.05 * near + 1e-3 * process.penalty()
        opt.zero_grad()
        loss.backward()
        norm = clipped(body, 1.0, f"forecast stage, update {k}")
        opt.step()
        history.append({a: round(float(b.detach()), 4) for a, b in parts.items()} | dict(gradient=round(norm, 3)) | tail)
    else:
        if held:
            watch()
    freeze = lambda m: None if m is None else m.eval().requires_grad_(False)
    return dict(process=freeze(process), observation=freeze(observation), graph=freeze(graph), history=history, reference=reference, watch=curve, views=views), 2 * epoch


def fit_forecast(data, prox, process, observation, graph, baseline, sigma, s, seed, without=None):
    """Composite predictive objective on future wear and the event, for as many steps as were best for two tools left out.

    without: (held tools, law, graph) fitted without them, from which the watched steps start; with the law of all tools these two would
    look better before the first step than any new tool does."""
    T, models = len(data.assets), (process, observation, graph)
    if not s.get("stop") or T < 3:
        return forecast_steps(data, prox, models, baseline, sigma, s, seed, s["steps"], list(range(T)))[0] | dict(steps=s["steps"])
    held, law, context = without or (sorted(np.random.default_rng([seed, 11]).choice(T, 2 if T > 4 else 1, replace=False).tolist()), observation, graph)
    seen, every = forecast_steps(data, prox, (process, law, context), baseline, sigma, s, seed, s["steps"], [t for t in range(T) if t not in held], held)
    best = min(every * int(np.argmin(seen["watch"])), s["steps"])
    return forecast_steps(data, prox, models, baseline, sigma, s, seed, best, list(range(T)))[0] | dict(steps=best, watch=seen["watch"], held=held)


# proposal

def simulated(data, prox, process, observation, graph, baseline, seed, k):
    """Proxies drawn from the model itself for the readings of the training tools, with the innovations and the wear that made them."""
    noise, new, truth, wear = Noise(seed, stage="simulate", update=k), [], [], []
    with torch.no_grad():
        lo, _ = contexts(graph, data.events, prox, data.scaler, observation.scale.numpy())
        for t, e in enumerate(data.events):
            n = noise.at(tool=t)
            x = process.initial(n.at(what="w0").uniform((1, 1)), process.sigma_u * n.at(what="u").normal((1, 1)), n.at(what="b").normal((1, 1, observation.biases)))
            memory = observation.memory.flatten()
            path, known = [x], []
            for g in range(1, len(e.s)):
                d, m = float(e.s[g] - e.s[g - 1]), max(1, math.ceil((e.s[g] - e.s[g - 1]) / process.spec.max_step - 1e-9))
                for j in range(m):
                    at, eps = n.at(position=g, step=j), n.at(position=g, step=j, what="eps").normal((1, 1))
                    if j == m - 1:
                        known.append((x, eps, d / m, d, float(e.s[g - 1]) + d * j / m))
                    if d > 0:
                        f = torch.exp(-d / m / memory)
                        x = replace(x, b=f * x.b + torch.sqrt(1 - f * f) * n.at(position=g, step=j, what="b").normal(x.b.shape))
                        x = process.step(x, torch.full((1, 1), float(e.s[g - 1]) + d * j / m, dtype=torch.float64), d / m, at, None, eps)
                known[-1] = (*known[-1], x.W)
                path.append(x)
            wear.append(np.array([float(y.W) for y in path]))
            z = np.full_like(prox[t].z, np.nan)
            for i in range(len(e.ids)):
                src, ok = torch.tensor([e.src[i]]), torch.as_tensor(np.isfinite(prox[t].z[i]))[None] & observation.use
                y, b = path[e.at[i]], path[e.begin[i]].W
                h = None if lo is None else lo[t, i:i + 1].double()
                shift, spread = observation.history(src, h)
                low, _ = observation.scale_cholesky(src, ok, spread)
                s = torch.full((1, 1), float(e.s[e.at[i]]), dtype=torch.float64)
                m = (observation.mean(src, observation.base(process, y, s, baseline, None), b, y, s, s - float(e.s[e.begin[i]]), None) + observation.shift(src, y.b))[0, 0] + (0 if shift is None else shift[0])
                r = n.at(reading=i)
                draw = (m + low[0] @ student(r, (4,), observation.nu)) * observation.scale
                z[i] = np.where(ok[0].numpy(), draw.numpy(), np.nan)
            new.append(replace(prox[t], z=z))
            truth.append(known)
    return new, truth, wear


def fit_proposal(data, prox, process, observation, graph, baseline, s, seed):
    """-E log q, first on simulated tools whose innovations are known, then on weighted innovations of the reference filter."""
    torch.manual_seed(seed)
    q, history = Proposal(gamma=s["gamma"]), []
    opt = torch.optim.AdamW(q.parameters(), lr=s["lr"], weight_decay=1e-3)
    half = max(1, s["steps"] // 2)

    def step(items):
        """items: (h [N, 128], state, d, total, eps [N, K], weights [N, K], (standard Gamma draw, its shape))."""
        num, den = 0.0, 0.0
        for h, x, d, total, eps, w, (y, shape) in items:
            shift, scale = q(h, x, d, total)
            gain = q.log_prob(eps, shift, scale) - standard_log_prob(eps)
            if q.gamma:
                gain = gain + q.log_wear(y, shape, q.wear) - log_gamma(y, shape)
            num, den = num - (w * gain).sum(), den + w.sum()
        loss = num / den
        opt.zero_grad()
        loss.backward()
        clipped(q.parameters(), 1.0, "proposal")
        opt.step()
        history.append(round(float(loss.detach()), 5))
    sets, how = [], Filter(process, observation, settings=Settings(s["particles"], 9), baseline=baseline)
    for k in range(4):
        new, truth, _ = simulated(data, prox, process, observation, graph, baseline, seed, k)
        with torch.no_grad():
            _, hi = contexts(graph, data.events, new, data.scaler, observation.scale.numpy())
        tl = build_timeline(data.events, new, None, hi)
        rows = [(tl.h_plus[t, g, 0], *truth[t][g - 1]) for t, e in enumerate(data.events) for g in range(1, len(e.s)) if bool(tl.valid[t, g].any()) and e.s[g] > e.s[g - 1]]
        cat = lambda f: torch.cat([f(r) for r in rows])
        x = State.cat([r[1] for r in rows])
        d, tot, s0 = (torch.tensor([[r[j]] for r in rows], dtype=torch.float64) for j in (3, 4, 5))
        sets.append([(torch.stack([r[0] for r in rows]), x, d, tot, cat(lambda r: r[2]), torch.ones(len(rows), 1, dtype=torch.float64), how.standard((x, s0, d, None), cat(lambda r: r[6])))])
    for k in range(half):
        step(sets[k % len(sets)])
    with torch.no_grad():
        lo, hi = contexts(graph, data.events, prox, data.scaler, observation.scale.numpy())
        tl = build_timeline(data.events, prox, lo, hi)
        f = how
        f.record = []
        f.run(tl, Noise(seed, stage="proposal"))
    Q, items = 9, []
    for r in f.record:
        g = r["position"]
        use = (tl.valid[:, g].any(-1).any(-1).repeat_interleave(Q) & r["moves"])
        if bool(use.any()):
            w = r["weights"].reshape(len(use), -1)[use]
            y, shape = f.standard((r["before"], r["s"], r["d"], r["C"]), r["after"])
            items.append((tl.h_plus[:, g, 0].repeat_interleave(Q, 0)[use], r["before"].map(lambda v: v[use]), r["d"][use], r["total"][use], r["eps"][use], w, (y[use], shape[use])))
    for k in range(s["steps"] - half):
        step(items)
    return dict(proposal=q.eval().requires_grad_(False), history=history)


# more tools (E9)

def augmented(data, prox, parts, kind, n, seed):
    """(data, proxies) of the real tools and n more: drawn from the fitted model, drawn with readings of another tool, or real ones again."""
    out, rng, T = copy.copy(data), np.random.default_rng([seed, 31]), len(data.events)
    base = [int(v) for v in rng.permutation(np.resize(np.arange(T), n))]
    out.life, px = list(data.remaining()), list(prox)
    more = dict(events=[data.events[t] for t in base], assets=[data.assets[t] for t in base])
    if kind == "repeat":
        more |= dict(targets=[data.targets[t] for t in base], px=[prox[t] for t in base], life=[out.life[t] for t in base])
    elif kind in ("model", "broken"):
        view = copy.copy(data)
        view.events = more["events"]
        new, _, wear = simulated(view, [prox[t] for t in base], parts["process"], parts["observation"], parts["graph"], data.baseline, seed, 100)
        if kind == "broken":  # readings of a tool with another speed: right in distribution, wrong in content
            speed = np.array([w[-1] / e.s[-1] for w, e in zip(wear, view.events)])
            other = np.argsort(speed)[::-1][np.argsort(np.argsort(speed))]
            new = [replace(p, z=np.where(np.isfinite(p.z), _borrow(p, e, new[o], view.events[o]), np.nan)) for p, e, o in zip(new, view.events, other)]
        targets, life = [], []
        for w, e in zip(wear, view.events):
            s = 1000 * e.s[e.passes]
            targets.append(pt.make(s, w[e.passes] + data.sigma * rng.standard_t(5, len(s))))
            hit = np.flatnonzero(w >= data.limit)
            end = None if not len(hit) else 1000 * float(np.interp(data.limit, w[hit[0] - 1:hit[0] + 1], e.s[hit[0] - 1:hit[0] + 1])) if hit[0] else 0.0
            life.append({} if end is None else {g: end - v for g, v in enumerate(s) if v < end})
        more |= dict(targets=targets, px=new, life=life)
    else:
        raise ContractError(f"unknown kind of further tools {kind!r}")
    out.events, out.targets, out.life = [*data.events, *more["events"]], [*data.targets, *more["targets"]], [*out.life, *more["life"]]
    out.assets = (*data.assets, *more["assets"])
    return out, px + more["px"]


def _borrow(p, e, q, f):
    """For every reading of e the reading of the same source of tool f nearest in relative exposure."""
    out = np.zeros_like(p.z)
    for i in range(len(p.z)):
        k = np.flatnonzero(f.src == e.src[i])
        if len(k):
            out[i] = q.z[k[np.argmin(np.abs(f.s[f.at[k]] / f.s[-1] - e.s[e.at[i]] / e.s[-1]))]]
        else:
            out[i] = p.z[i]
    return out


# rival mechanisms

def latent_crossing(data, process, sigma, seed):
    """[tools] ks: median first passage of the latent wear given all raw readings of a training tool; nan where most paths end below."""
    W, *_ = reference_paths(data, process, sigma, seed, 256)
    out = np.full(len(data.events), np.nan)
    for t, e in enumerate(data.events):
        w = W[t][:, :len(e.s)].numpy()
        hit = w >= data.limit
        first = np.where(hit.any(1), hit.argmax(1), -1)
        at = [np.inf if g < 0 else e.s[0] if g == 0 else np.interp(data.limit, w[m, g - 1:g + 1], e.s[g - 1:g + 1]) for m, g in enumerate(first)]
        mid = np.median(at)
        out[t] = mid if np.isfinite(mid) else np.nan
    return out


def nested_gate(data, prox, config, seed, stages, log):
    """The gate, from forecasts for training tools by models that were fitted without them. The readings come from the cross-fitted reader."""
    X, P, tools = [], [], []
    for part in data.scope.nested(2):
        inner = TrainingData(part, data.dataset, data.records, data.links, data.registry, data.store, data.labels, data.limit)
        out = TrainingData(replace(part, role="nested", fit=part.predict, predict=(), sealed=()), data.dataset, data.records, data.links, data.registry, data.store, data.labels, data.limit)
        of = {e.asset: p for e, p in zip(data.events, prox)}
        own = [of[e.asset] for e in inner.events]
        parts, _ = fit_physical(part, inner, own, data.fitted_reader, config, seed, stages, log, "nested ", data.reader_digest)
        curves, y, tool, g = training_forecasts(out, [of[e.asset] for e in out.events], parts, seed)
        crossing = latent_crossing(inner, parts.process, parts.grade_sigma, seed)
        life = mechanisms.fit_life(inner, own, crossing)
        for n in range(len(y)):
            e, p = out.events[tool[n]], of[out.events[tool[n]].asset]
            H, HX, count = life.features(e, p, data.store, int(e.passes[g[n]]))
            s = e.s[e.passes[g[n]]]
            direct = life.direct.survival(HX[None, 3:], [s], EDGES[None] / 1000)[0]
            ratio = curves[n]
            if count:
                R = mechanisms.ratio(life.with_force.bins(HX[None], [s]), life.without.bins(H[None], [s]), life.share)[0]
                ratio = _tilted(curves[n], R)
            every = [curves[n], direct, ratio]
            k = min(int(np.searchsorted(TRAIN_EDGES, y[n], side="right")) - 1, len(TRAIN_EDGES) - 1)
            edge = [np.append(np.interp(TRAIN_EDGES, EDGES, c), 0.0) for c in every]
            X.append(mechanisms.gate_inputs(s, every)), P.append([c[k] - c[k + 1] for c in edge]), tools.append(e.asset)
    return mechanisms.fit_gate(np.array(X), np.array(P), np.array(tools))


def _tilted(survival, R):
    """A survival curve whose mass in each coarse bin is multiplied by R."""
    mass = np.append(survival[:-1] - survival[1:], survival[-1])
    k = np.clip(np.searchsorted(mechanisms.BINS, np.append(EDGES[:-1], 1e9) / 1000, side="right") - 1, 0, len(R) - 1)
    m, now = mass * R[k], 1 - survival[0]
    m = m / max(m.sum(), 1e-12) * (1 - now)
    return np.concatenate([[1 - now], 1 - now - np.cumsum(m[:-1])]).clip(0, 1)


# all stages

def groups_of(n, size):
    return [list(range(i, min(n, i + size))) for i in range(0, n, size)]


def _stage(stages, about, report, log, prefix):
    def run(name, key, make):
        content, d, seconds = stages.get(name, digest([name, VERSION[name], key]), about, make)
        report[prefix + name] = dict(digest=d, seconds=seconds)
        log(f"{prefix}{name} {seconds} s")
        return content, d
    return run


def fit_dynamic_stages(scope, data, config, seed, stages, log, prefix=""):
    report, p = {}, identity(config)["process"]
    stage = _stage(stages, dict(scope=scope.digest, config_digest=digest(identity(config)), dataset=data.dataset, seed=seed, fit=sorted(a.key for a in scope.fit)), report, log, prefix)
    placed = [] if data.offsets is None else ["places", p.get("offset_growth", False)]
    error = p.get("error", 0.0)
    start, d_start = stage("static", [scope.digest, data.dataset, p["clock"], p["individual"], *placed, *([["error", error]] if error else [])], lambda: exact_static(data, p["clock"], p["individual"], error))
    plain, s = {k: v for k, v in p.items() if not k.startswith("memory")}, config["process"]  # the process below a memory is that of the model without one
    if p.get("profile") and p["kind"] != "static" and p["steps"]:  # one profile for all seeds
        lam, d_lam = stage("relaxation", [d_start, plain], lambda: profile_relaxation(data, start, s))
        s, plain, report["relaxation"] = dict(s, relaxation=lam["relaxation"]), dict(plain, profiled=d_lam), lam
    dyn, d_dyn = stage("dynamics", [d_start, seed if p["kind"] != "static" else 0, plain], lambda: fit_dynamics(data, start, s, seed))
    data.sigma = dyn["sigma"]
    return dyn, d_dyn, stage, report


def fit_physical(scope, data, prox, rd, config, seed, stages, log, prefix="", d_reader=""):
    """Everything after the reader: law, forecast stage, further tools, proposal, bridge. Returns (Parts, report)."""
    dyn, d_dyn, stage, report = fit_dynamic_stages(scope, data, config, seed, stages, log, prefix)
    c, sigma = identity(config), dyn["sigma"]
    f_all = {k: v for k, v in config["forecast"].items() if k != "bridge"}
    data.baseline = rd["baseline"]
    if config["process"]["memory"]:
        how = {k: v for k, v in config["process"].items() if k.startswith("memory")}
        dyn, d_dyn = stage("memory", [d_dyn, seed, how, *([d_reader] if how["memory_kind"] == "cde" else [])], lambda below=dyn: fit_memory(data, prox, below, config["process"], seed))
        report["memory_fit"] = dict(steps=dyn["steps"], watch=dyn["watch"])
    process = process_of(dyn).requires_grad_(False)
    law, d_last = stage("law", [d_dyn, d_reader, seed, c["law"]], lambda: fit_law(data, prox, process, sigma, rd["baseline"], config["law"], seed))
    last = dict(process=process, observation=law["observation"], graph=law["graph"])
    if "foreign" in law:
        report["foreign_readings"] = law["foreign"]
    if c["forecast"]["steps"]:
        f = {k: v for k, v in c["forecast"].items() if k != "bridge"}
        last, d_last = stage("forecast", [d_last, seed, f], lambda: fit_forecast(data, prox, process, law["observation"], law["graph"], rd["baseline"], sigma, f_all, seed,
                                                                                               (law["held"], *law["without"])))
        report["forecast_fit"] = dict(steps=last["steps"], watch=last.get("watch"), divided_by=last["reference"], history=last["history"], views=last["views"])  # raw terms, what they were divided by, what the views took away
    if c["augment"]["kind"] != "none":
        def more():
            a = c["augment"]
            wide, px = augmented(data, prox, last, a["kind"], a["tools"], seed)
            return fit_forecast(wide, px, last["process"], last["observation"], last["graph"], rd["baseline"], sigma, dict(config["forecast"], steps=a["steps"], stop=False), seed + 1)  # the same steps for every kind
        last, d_last = stage("augment", [d_last, seed, c["augment"], c["forecast"]], more)
    proposal = None
    if c["proposal"]["steps"]:
        content, d_last = stage("proposal", [d_last, seed, c["proposal"]], lambda: fit_proposal(data, prox, last["process"], last["observation"], last["graph"], rd["baseline"],
                                                                                               config["proposal"], seed))
        proposal = content["proposal"]
    reader = rd["reader"]
    if isinstance(reader, readers.NeuralReader):
        reader.scaler = data.scaler
    f = c["filter"]
    parts = Parts(scope, data.dataset, last["process"], last["observation"], reader, rd["baseline"], rd["calibrator"], data.scaler, last["graph"], proposal, None, sigma, 5.0,
                  settings=Settings(**f), seed=seed, config_digest=digest(c), offsets=data.offsets, release=data.release())
    if c["forecast"]["bridge"] and any(data.remaining()) and not prefix:
        content, d_b = stage("bridge", [d_last, seed, f], lambda: fit_bridge(data, prox, parts, seed))
        parts.bridge, d_last = content["bridge"], digest([d_last, d_b])
    parts.digest = model_digest(parts, [d_last, d_reader, f])
    parts.path_scale = data.scale
    return parts, report


class NoReader:
    def __call__(self, events, tokens):
        return np.full((len(events.ids), 4), np.nan), np.zeros((len(events.ids), 0), np.float32)


@dataclass
class Fitted:
    """What one split and seed gave. `forecaster(store, scenario arguments)` builds the forecaster of the candidate."""
    parts: Parts
    report: dict
    data: TrainingData
    life: object = None
    gate: object = None
    kind: str = "physical"

    def forecaster(self, store, **about):
        p, every = self.parts, tuple(range(len(SOURCES[self.parts.dataset].names)))
        if self.kind in ("physical", "clock_only"):
            return Forecaster(p, store, **about)
        blind = replace(p, absent=tuple(k for k in every if SOURCES[p.dataset].families[k] == SOURCES[p.dataset].families[self.life.source]), digest=digest([p.digest, "ratio"]))
        alone = replace(p, absent=every, observation=None, graph=None, proposal=None, digest=digest([p.digest, "direct"]))
        make = dict(ratio=lambda: mechanisms.Reweighted(blind, store, self.life, "ratio", **about), direct=lambda: mechanisms.Reweighted(alone, store, self.life, "direct", **about))
        if self.kind in make:
            return make[self.kind]()
        return mechanisms.Mixture([Forecaster(p, store, **about), make["direct"](), make["ratio"]()], self.gate)


def fit(scope, config, seed, stages, dataset, store, labels, records=None, links=None, log=print, until=None):
    """All stages for one split and seed. until: "dynamics" stops after the physical process, "reader" after the reader. Returns Fitted."""
    if records is None:
        records, links = adapters.records_of(dataset)
    registry = adapters.REGISTRIES.get(dataset)
    if registry is None:
        from p14_common.synthetic import REGISTRY as registry
    data = TrainingData(scope, dataset, records, links, registry, store, labels, config["data"]["limit"])
    c, kind, tell = identity(config), config["mechanism"]["kind"], lambda m: log(f"{scope.predict[0].key if scope.predict else '-'} seed {seed}: {m}")
    if kind not in ("physical", "clock_only", "direct", "ratio", "mixture"):
        raise ContractError(f"unknown mechanism {kind!r}")
    if config["process"]["memory"] and kind != "physical":
        raise ContractError("the memory belongs to the physical model")
    if config["process"]["block_offsets"]:
        if kind != "physical" or config["joint"]["mode"] != "off":
            raise ContractError("offsets of the places are built for the physical model alone")
        data.place(config["process"]["offset_growth"])
    dyn, d_dyn, stage, report = fit_dynamic_stages(scope, data, config, seed, stages, tell)
    scale = data.scale
    if data.offsets is not None:
        report["offsets"] = dict(places=data.offsets.names, mean=data.offsets.mean.tolist(), between_tools=data.offsets.spread.tolist())
    report |= dict(sigma=data.sigma, kappa=dyn["spec"].kappa, clock=dyn["spec"].clock, dynamics_steps=dyn["steps"], path_scale=scale, lives=data.lives(), support=pt.support(dict(enumerate(data.targets))))
    if until == "dynamics":
        return Fitted(None, report, data)
    if kind == "clock_only":
        f = c["filter"]
        parts = Parts(scope, dataset, process_of(dyn).requires_grad_(False), None, NoReader(), ChangeBaseline(), Calibrator(), data.scaler, grade_sigma=data.sigma,
                      settings=Settings(**f), seed=seed, config_digest=digest(c), name=kind)
        parts.digest, parts.path_scale = model_digest(parts, [d_dyn, f]), scale
        return Fitted(parts, report, data, kind=kind)
    strict = config["reader"]["strict_exports"]
    applied_only = until == "applied_reader"
    placed = [d_dyn, c["process"]] if strict else [] if data.offsets is None else [d_dyn]
    key = [scope.digest, seed, getattr(store, "digest", ""), c["reader"], data.sigma, *placed,
           *([getattr(store, "keys", None)] if {"encoder", "features"} & set(c["reader"]) else [])]
    # A three-tool inner fit still tunes its ridge by leaving whole tools out: two fit the calibration predictors, and each can validate the other's penalty.
    alone = lambda: stage("reader", key, lambda: fit_reader(data, config["reader"], seed, 2 if strict and len(scope.fit) == 3 else 3))
    without = lambda until: lambda own: fit(own, config, seed, stages, dataset, store, labels, records, links, log, until=until)
    if strict and not applied_only:  # the reader itself is a stage of its own: the scope around this one reads its left-out tools with the same fit
        rd, d_reader = stage("reader", key + ["isolated"], lambda: isolated_readings(data, alone, config["reader"]["groups"], without("applied_reader")))
    else:
        rd, d_reader = alone()
    report["reader_fit"] = {k: rd["report"].get(k) for k in ("level_error_um", "damage_error_um", "epochs", "matching", "pretrain", "pretrain_reference")} | dict(
        divided_by=(rd["report"].get("final") or {}).get("reference"), terms=(rd["report"].get("final") or {}).get("history"))
    if "isolated_exports" in rd["report"]:
        report["reader_fit"]["isolated_exports"] = rd["report"]["isolated_exports"]
    data.fitted_reader, data.reader_digest = rd, d_reader
    if until == "reader" or applied_only:
        return Fitted(None, report, data)
    read = lambda: [Proxies(rd["z"][e.asset], rd["sd"][e.asset], rd["vector"][e.asset]) for e in data.events]
    prox = read()
    if config["joint"]["mode"] != "off":  # tune the encoders under the law that was fitted on top of them, then fit the law again on what they say now
        from . import joint
        first, _ = fit_physical(scope, data, prox, rd, config, seed, stages, tell, "", d_reader)
        key = [first.digest, d_reader, seed, c["joint"], joint.trunk_digest(data)]
        tuned = lambda now=rd: stage("joint", key, lambda: joint.fit(data, prox, first, now, config["reader"], config["joint"], seed))
        if strict and until != "applied_joint":
            rd, d_reader = stage("joint", key + ["isolated"], lambda: isolated_readings(data, tuned, config["reader"]["groups"], without("applied_joint"), min_fit=4))
        else:
            rd, d_reader = tuned()
        report["joint_fit"] = {k: rd["report"][k] for k in ("level_error_um", "joint", "isolated_exports") if k in rd["report"]}
        data.fitted_reader, data.reader_digest, prox = rd, d_reader, read()
        if until == "applied_joint":
            return Fitted(None, report, data)
    grown = ESCALATED[0]
    parts, more = fit_physical(scope, data, prox, rd, config, seed, stages, tell, "", d_reader)
    out = Fitted(parts, report | more | dict(larger_jitter=ESCALATED[0] - grown), data, kind=kind)
    if kind in ("direct", "ratio", "mixture"):
        out.life, d_life = stage("life", [parts.digest, seed], lambda: mechanisms.fit_life(data, prox, latent_crossing(data, parts.process, data.sigma, seed)))
        out.report["life_fit"] = out.life.report
    if kind == "mixture":
        out.gate, _ = stage("gate", [parts.digest, d_life, seed], lambda: nested_gate(data, prox, config, seed, stages, tell))
        out.report["gate_fit"] = out.gate.report
    return out


def isolated_readings(data, whole, size, applied, min_fit=3):
    """The fitted reader with the readings of every training tool from a finished reader whose entire fit, calibration included, excludes its group.

    whole: () -> (content of the reader fitted on all, digest). applied: FitScope -> Fitted of the same on fewer tools. The vectors stay those of the
    encoder after self-supervision on all training tools. It uses no label, so nothing of a tool's own wear is in them, and it is the encoder that
    describes the tool to be forecast. One pretrained without the group has another basis: numbers of two such encoders cannot stand in one column."""
    if len(data.assets) <= min_fit:
        raise ContractError(f"isolated feature exports need more than {min_fit} training tools")
    rd, ancestry, errors = whole()[0], [], {}
    for held in groups_of(len(data.assets), min(size, len(data.assets) - min_fit)):
        scope = replace(data.scope, role="nested", fit=tuple(a for i, a in enumerate(data.assets) if i not in held),
                        predict=tuple(data.assets[i] for i in held), sealed=(*data.scope.predict, *data.scope.sealed))
        own = applied(scope).data
        reader, cal = own.fitted_reader["reader"], own.fitted_reader["calibrator"]
        if isinstance(reader, readers.NeuralReader):
            reader.scaler = own.scaler
        for t in held:
            event = data.events[t]
            raw, _ = reader(event, {i: data.store[i] for i in event.ids})
            z, sd = cal(event.src, raw, data.sources)
            rd["z"][event.asset], rd["sd"][event.asset] = without_offsets(z, event, own.offsets, data.sources), sd
            grade = data.grades[t][np.searchsorted(event.passes, event.at)]
            for k in np.unique(event.src):
                valid = (event.src == k) & np.isfinite(grade) & np.isfinite(z[:, 0])
                if valid.any():
                    errors.setdefault(data.sources.names[k], []).append(np.abs(z[valid, 0] - grade[valid]).mean())
        ancestry.append(dict(held=[a.key for a in scope.predict], fit=[a.key for a in scope.fit], reader=own.reader_digest))
    rd["report"].update(isolated_exports=ancestry, level_error_um={k: round(float(np.mean(v)), 3) for k, v in errors.items()})
    return rd


def prepared(data, s, min_tools=3):
    """(rows with residual changes, ridge inputs, parts, baseline, out-of-tool damage error). Ridge supplies the damage behind the change baseline."""
    rows, sources = data.rows(), data.sources
    store = readers.Seen(data.store, s["words"], "described" if s["encoder"] == "compact" else s["features"]) if (s["words"], s["encoder"], s["features"]) != (True, "frozen", "tokens") else data.store
    if s["sources"]:
        rows = rows.take(np.isin(rows.src, [sources.index(n) for n in s["sources"]]))
    n = len(data.assets)
    if n <= min_tools:
        raise ContractError(f"cross-fitted reader needs more than {min_tools} training tools")
    parts = groups_of(n, min(s["groups"], n - min_tools))
    X = {int(k): (i, np.stack([readers.flat(store[rows.ids[j]]) for j in i])) for k in np.unique(rows.src) for i in [np.flatnonzero(rows.src == k)]}
    raw, _ = readers.crossfit(rows, X, parts, sources.names, min_tools)
    est = readers.damage_estimate(rows, raw)
    one = np.unique(rows.tool * 100000 + rows.position, return_index=True)[1]
    names = [a.key for a in data.assets]
    baseline = ChangeBaseline().fit(est[one], rows.s[one], rows.gap[one], rows.change[one], rows.tool[one], names)
    usual = np.full((len(rows.ids), 3), np.nan)
    for t in np.unique(rows.tool):
        own = rows.tool == t
        usual[own] = baseline.without(names[int(t)])(est[own], rows.s[own])
    rows.residual = rows.change - usual * rows.gap / np.array([0.2, 0.4, 0.8])
    return rows, X, parts, baseline, round(float(np.nanmean(np.abs(est - rows.level)[one])), 3)


def fit_reader(data, s, seed, min_tools=3):
    if s["encoder"] not in ("frozen", "compact") or s["features"] not in ("tokens", "described") or (s["kind"] == "neural" and s["features"] != "tokens") or (s["kind"] == "ridge" and s["encoder"] != "frozen"):
        raise ContractError(f"no reader for {s['kind']}, {s['encoder']}, {s['features']}")
    rows, X, parts, baseline, damage = prepared(data, s, min_tools)
    shown = (s["words"], "raw" if s["encoder"] == "compact" else s["features"])
    store = data.store if shown == (True, "tokens") else readers.Seen(data.store, *shown)
    sources, vec, report = data.sources, np.zeros((len(rows.ids), 0), np.float32), {}
    if s["kind"] == "ridge":
        raw, reader = readers.crossfit(rows, X, parts, sources.names, min_tools)
        reader.shown = shown
    elif s["kind"] == "neural":
        names = {f.name for f in dataclasses.fields(readers.NeuralSettings)}
        raw, reader, vec, report = readers.fit_neural(rows, store, sources, data.store.widths(), parts, readers.NeuralSettings(**{k: v for k, v in s.items() if k in names}), seed,
                                                      s["device"], s["encoder"] == "compact")
        reader.shown = shown
        reader.encoder.to("cpu"), reader.describer.to("cpu")
    else:
        raise ContractError(f"unknown reader {s['kind']!r}")
    return exported(data, rows, raw, vec, reader, baseline, report | dict(damage_error_um=damage, matching=matched_support(rows, s)))


def matched_support(rows, s):
    """What the comparisons at the same damage could use on the training tools: pairs, those that are neither alike nor different, readings without a partner and
    effective tools by damage (3.2). Damage vectors and progression use the same pairs, at similar wear and age."""
    one = np.unique(rows.tool * 100000 + rows.position, return_index=True)[1]
    one = one[np.isfinite(rows.level[one])]
    y, tool, same = rows.level[one], rows.tool[one], np.ones(len(one))
    return matches.report(y, tool, *matches.affinity(y, tool, same, same, s["match_error"] * rows.sigma, s["tolerance"], rows.s[one], s["band"] or None))


def exported(data, rows, raw, vec, reader, baseline, report, calibrated=None):
    """Calibration on out-of-tool readings, and the readings of every training tool by its events."""
    sources = data.sources
    cal = Calibrator().fit(rows.src, rows.tool, raw, rows.level, rows.residual, sources)
    z, sd = cal(rows.src, raw, sources) if calibrated is None else calibrated
    out = {k: {} for k in ("z", "sd", "vector")}
    place = {e: i for i, e in enumerate(rows.ids)}
    for e in data.events:
        i = np.array([place.get(n, -1) for n in e.ids], int)
        for k, v in (("z", z), ("sd", sd), ("vector", vec)):
            a = np.full((len(i), v.shape[1]), np.nan if k != "vector" else 0.0, v.dtype)
            a[i >= 0] = v[i[i >= 0]]
            out[k][e.asset] = without_offsets(a, e, data.offsets, sources) if k == "z" else a
    natural = np.array([j for j, n in enumerate(rows.ids) if n in {q for e in data.events for q in e.ids}])
    err = {sources.names[k]: round(float(np.nanmean([np.nanmean(np.abs(z[natural][(rows.src[natural] == k) & (rows.tool[natural] == t), 0] -
                                                                       rows.level[natural][(rows.src[natural] == k) & (rows.tool[natural] == t)])) for t in np.unique(rows.tool)])), 3)
           for k in np.unique(rows.src[natural])}
    return dict(out, reader=reader, baseline=baseline, calibrator=cal, report=report | dict(level_error_um=err))


def training_forecasts(data, prox, parts, seed, draws=256):
    """(survival [n, edge], remaining s [n], tool [n], pass [n]) at every eligible pass of the training tools, from out-of-tool readings.

    Process, graph and law have seen these tools; only the readings have not. The bridge corrects one smooth difference of two definitions
    with three numbers, so it is fitted here; see the model card for this limit.
    """
    with torch.no_grad():
        lo, hi = contexts(parts.graph, data.events, prox, data.scaler, parts.observation.scale.numpy())
        noise, how = Noise(seed, stage="bridge"), replace(parts.settings, particles=min(parts.settings.particles, 64))
        rows, states, S0 = [], [], []
        for t, life in enumerate(data.remaining()):  # one tool at a time: the candidates of all tools together take gigabytes
            if not life:
                continue
            of = lambda h: None if h is None else h[t:t + 1]
            tl = build_timeline(data.events[t:t + 1], prox[t:t + 1], of(lo), of(hi))
            if parts.hidden:
                tl = tl.without(parts.hidden)
            out = Filter(parts.process, parts.observation, parts.proposal, how, baseline=parts.baseline).run(tl, noise.at(tool=t))
            for k, y in sorted(life.items()):
                g = int(data.events[t].passes[k])
                x, lw = out.early[g]
                states.append(pick(joined(x, 1), lw, draws, noise.at(what="pick", tool=t, position=g))[0])
                S0.append(tl.s[0, g]), rows.append((t, k, y))
        if not rows:
            return np.zeros((0, len(EDGES))), np.zeros(0), np.zeros(0, int), np.zeros(0, int)
        x = State.cat(states)
        low, high = crossings(parts.process, x, torch.stack(S0)[:, None], 15.0, noise.at(what="life"), (data.limit,), None, 0.1)
        curves = survival_from_hits(low, high)[0]
    return curves.numpy(), np.array([y for *_, y in rows]), np.array([t for t, *_ in rows]), np.array([g for _, g, _ in rows])


def fit_bridge(data, prox, parts, seed):
    s, y, tool, _ = training_forecasts(data, prox, parts, seed)
    b = EndpointBridge().fit(s, y, readers._equal(tool), EDGES)
    return dict(bridge=b.requires_grad_(False), numbers=[round(float(v), 4) for v in b.raw])
