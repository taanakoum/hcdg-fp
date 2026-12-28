"""Fitting and forecasting of the rivals (V4, II.7): two trajectory models and a direct model of the time to the limit.

They stand on the fitted main arm of the same split and seed: its history, its distribution of the present wear and its reading error. Nothing
of that is trained again, so a difference in the score is one of the law of the future alone. The trajectory rivals are trained in three stages:

    synthetic   on futures of made-up tools, whose paths are known
    imputed     on paths that a fitted model draws for its own training tools from all their readings and grades. They are what that model
                believes and are called imputed everywhere. Behind the last recorded pass it continues them by its own law. Which model imputes is
                a setting, so that the dependence on it is measured (flow_matching_a41, flow_matching_none).
    tuned       on the readings alone: energy score of the wear changes that were read, through differentiable samples

DirectSurvival sees the interval in which the wear of a training tool passed the limit, and never a path. Epochs are chosen on training tools
that are left out, on top of the main arm of that round, in which nothing has seen them; then the rival is trained on the main arm that forecasts.
A trajectory rival answers for 1.6 ks. Its life curve is flat behind that, its life is reported as not supported, and only path scores and
decisions within that time are compared.
"""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

from p14_common.contracts import TaskSupport, digest

from .. import readers
from ..evaluate import GRID, LIMITS
from ..process import LIMIT, Noise, NumericsError
from ..smc import log_grade, systematic
from ..survival import EDGES, EndpointBridge
from . import objectives as O
from .alternatives import LENGTH, STEPS, DirectSurvival, Diffusion, FlowMatching, Trajectory
from .emissions import SCALE
from .history import Inputs, group
from .paths import rollout
from .state import Latent
from .tools import Errors, imagined
from .training import Mark

KINDS = dict(flow_matching=FlowMatching, diffusion=Diffusion, direct_survival=DirectSurvival)
WINDOW = STEPS * LENGTH  # ks
STAGE = dict(synthetic=3, imputed=3, tuned=3, survival=3)  # raised when the code of a stage changes its result


@dataclass
class Scene:
    """What the frozen main arm knows of a set of tools."""
    h: torch.Tensor  # [N, G + 1, 128] context after the last reading at or before every position
    C: torch.Tensor  # [N, G + 1, 64]
    s: torch.Tensor  # [N, G + 1] ks
    tl: object


def latest(tl):
    """[N, G + 1, 128]: h+ of the last position with a reading; zero before the first one."""
    at = torch.where(tl.fresh, torch.arange(tl.s.shape[1], device=tl.s.device), torch.full_like(tl.fresh, -1, dtype=torch.long)).cummax(1).values
    h = torch.gather(tl.h_plus, 1, at.clamp_min(0)[..., None].expand(-1, -1, tl.h_plus.shape[-1]))
    return torch.where((at >= 0)[..., None], h, torch.zeros_like(h))


class Lessons:
    """Training material of one round, all of it from training tools. base: the main arm of that round."""

    def __init__(self, base, seed, device, each):
        self.base, self.model, self.data, self.tools, self.seed, self.device, self.each = base, base.model, base.up.data, base.tools, seed, device, each
        self.train, self.held, self.kept, self._present = base.train, list(base.held), {}, None
        self.errors = Errors.of(self.tools, self.data.baseline, self.train)

    def noise(self, **names):
        return Noise(self.seed, self.device, stage="v4-rival", **names)

    @torch.no_grad()
    def scene(self, model, events, proxies, grades=None):
        dyn = model.dynamics
        dyn.adapt(self.base.support if model is self.model else None)
        lo, hi = model.history(Inputs.of(events, proxies, self.data.scaler, SCALE, self.device, dyn.dtype))
        tl = group(events, proxies, lo, hi, model.sources, grades, device=self.device)
        return Scene(latest(tl), dyn.context(tl.C.to(dyn.dtype)), tl.s, tl)

    @torch.no_grad()
    def synthetic(self, k):
        """(log rates [n, 32], condition [n, c], tool [n]) of the k-th set of made-up tools. Their wear and its future come from the fitted
        physical process of V3.1; what the history says of them comes from the errors that the reader makes on unseen tools."""
        T, process = self.tools, self.base.up.process
        made = imagined(T, self.errors, process, self.data.baseline, self.data.sigma, self.data.limit, Noise(self.seed, stage="v4-rival-tools", part=k))
        S, x, c, t = self.scene(self.model, made.events, made.proxies), [], [], []
        for g in np.unique(np.concatenate([e.passes for e in T.events])):
            on = [a for a, e in enumerate(T.events) if g in e.passes]
            y = made.states[g].map(lambda v: v[on].expand(-1, self.each, *v.shape[2:]))
            s0, W0, r = torch.as_tensor([[T.events[a].s[g]] for a in on], dtype=torch.float64), y.W, []
            for j in range(STEPS):
                z = process.step(y, s0 + j * LENGTH, LENGTH, Noise(self.seed, stage="v4-rival-future", part=k, position=int(g), step=j))
                r.append((z.W - y.W) / LENGTH)
                y = z
            x.append(torch.stack(r, -1).flatten(0, 1).to(self.device))
            c.append(Trajectory.condition(S.h[on, g], S.C[on, g], W0.to(self.device), s0.to(self.device)).flatten(0, 1))
            t.append(torch.as_tensor(on, device=self.device).repeat_interleave(self.each))
        return torch.cat(x).clamp_min(1e-3), torch.cat(c), torch.cat(t)

    @torch.no_grad()
    def imputed(self, by):
        """The same for the training tools themselves: `by`, a fitted arm, draws whole paths from all readings and grades of a tool. A path holds
        the particles that survived the readings after it, so its wear up to 1.6 ks ahead is a draw from what `by` believes afterwards."""
        T, x, c, t = self.tools, [], [], []
        here = self.scene(self.model, T.events, T.proxies)
        for a, e in enumerate(T.events):
            S = self.scene(by.model, [e], [T.proxies[a]], [T.grades(a)])
            n, G = self.noise(tool=a, lesson="imputed"), len(e.s) - 1
            out = by.model.final(512, grades=True, keep="all").run(S.tl, n)
            for g in e.passes:
                end = min(int(np.searchsorted(e.s, e.s[g] + WINDOW)), G)
                last = out.checkpoints[end]
                w = torch.exp(last.logw)
                i = torch.multinomial(w, self.each, replacement=True, generator=n.at(position=int(g), use="path")._generator())
                line = torch.stack([torch.gather(v, 1, i)[0] for v in last.lineage[g:end + 1]], -1)  # [each, positions]
                at = e.s[g:end + 1] - e.s[g]
                if at[-1] < WINDOW - 1e-9:  # behind the last recorded pass, and in it beyond the window, the imputer goes on by its own law
                    y = Latent.map(last.x, lambda v: torch.gather(v, 1, i.reshape(1, -1, *[1] * (v.dim() - 2)).expand(1, -1, *v.shape[2:])))
                    more = np.arange(at[-1] + LENGTH, WINDOW + LENGTH, LENGTH) - at[-1]
                    u = rollout(by.model.dynamics, y, S.C[:, end], S.s[:, end:end + 1], more, n.at(position=int(g), use="tail"))
                    line, at = torch.cat([line, u.wear[0]], -1), np.concatenate([at, at[-1] + more])
                grid = np.arange(STEPS + 1) * LENGTH
                W = np.stack([np.interp(grid, at, v) for v in line.cpu().numpy()])
                x.append(torch.as_tensor(np.diff(W, axis=1) / LENGTH, device=self.device))
                c.append(Trajectory.condition(here.h[a:a + 1, g], here.C[a:a + 1, g], torch.as_tensor(W[:, 0], device=self.device)[None], here.s[a:a + 1, g:g + 1])[0])
                t.append(torch.full((self.each,), a, device=self.device))
        return torch.cat(x).clamp_min(1e-3), torch.cat(c), torch.cat(t)

    @torch.no_grad()
    def present(self, particles=256, paths=512):
        """({(tool, pass): (wear [paths], weighted mean, sd)}, Scene) from sensor evidence alone, for every pass of every training tool."""
        if self._present is not None:
            return self._present
        T, S, out = self.tools, self.scene(self.model, self.tools.events, self.tools.proxies), {}
        n = self.noise(lesson="present")
        got = self.model.final(particles).run(S.tl, n, wanted=sorted({int(g) for e in T.events for g in e.passes}))
        for a, e in enumerate(T.events):
            for k, g in enumerate(e.passes):
                x, lw = got.early[int(g)]
                W, w = x.W[a:a + 1, :, 0], torch.exp(lw[a:a + 1])
                m = float((w * W).sum())
                i = systematic(lw[a:a + 1], n.at(tool=a, position=int(g)).uniform((1, 1)), paths)
                out[a, k] = torch.gather(W, 1, i)[0], m, math.sqrt(max(float((w * (W - m) ** 2).sum()), 1e-6))
        self._present = out, S
        return self._present


@dataclass(frozen=True)
class Stage:
    """One stage of a rival. one(net, L, rng, noise): loss of an update. look(net, L): score on the tools left out."""
    name: str
    epochs: int
    updates: int
    one: object
    look: object


class Fit:
    """Stages of one rival. A stage chooses its number of epochs on the tools left out, then all tools are used for that number."""

    def __init__(self, base, kind, settings, seed, device, log=print):
        self.kind, self.s, self.seed, self.device, self.log, self.base, self.skipped = kind, settings["losses"]["rival"], seed, device, log, base, 0
        self.losses = settings["losses"]
        for b in (base, base.watched):
            if b is not None:
                b.model.to(device).dynamics.adapt(b.support)
        self.final, self.watched = Lessons(base, seed, device, self.s["each"]), None if base.watched is None else Lessons(base.watched, seed, device, self.s["each"])

    def new(self, x=None):
        torch.manual_seed(self.seed)
        if self.kind == "direct_survival":
            return DirectSurvival().to(self.device)
        z = torch.log(x)
        return KINDS[self.kind](float(z.mean()), max(float(z.std()), 0.05)).to(self.device)

    def optimizer(self, net):
        return torch.optim.AdamW(net.parameters(), lr=self.s["lr"], weight_decay=self.losses["weight_decay"])

    def update(self, stage, net, opt, L, k, watch=None):
        """One optimiser step, or None where its loss or gradient is not finite: such a step is left out and counted, and more than ten end the fit. watch:
        called with the loss before the backward pass; the audit looks at the very step that the training makes."""
        rng = np.random.default_rng([self.seed, 90 + list(STAGE).index(stage.name), k])
        opt.zero_grad(set_to_none=True)
        loss = stage.one(net, L, rng, Noise(self.seed, self.device, stage="v4-rival-" + stage.name, update=k))
        if watch is not None:
            watch(loss)
        if bool(torch.isfinite(loss)):
            loss.backward()
            if math.isfinite(float(torch.nn.utils.clip_grad_norm_(net.parameters(), self.losses["clip"]))):
                opt.step()
                return float(loss.detach())
        opt.zero_grad(set_to_none=True)
        self.skipped += 1
        self.log(f"{stage.name}, update {k} left out: its loss or gradient is not finite")
        if self.skipped > 10:
            raise NumericsError(f"{stage.name}: more than ten updates without a finite gradient")
        return None

    def loop(self, stage, net, L, chosen=None, part=None, done=None):
        """Train a copy of net on the lessons L, to the best epoch on the tools left out or for exactly `chosen` epochs. part: claims.Part; every update has
        random numbers of its own, so a round that goes on from there gives what an uninterrupted one gives. done: what the round before this one
        gave, which is kept beside the state. Returns (net, epochs, history)."""
        net, best, kept, history, first, which = copy.deepcopy(net), math.inf, None, [], 0, "watched" if chosen is None else "final"
        opt, self.skipped = self.optimizer(net), 0
        old = part.load() if part is not None else None
        if old is not None and old["round"] == which:
            net.load_state_dict(old["net"])
            opt.load_state_dict(old["optimizer"])
            first, best, kept, history, self.skipped = (old[k] for k in ("epoch", "best", "kept", "history", "skipped"))
            self.log(f"{stage.name} goes on after epoch {first} of the round {which}")
        for epoch in range(first, (stage.epochs if chosen is None else chosen) + 1):
            if chosen is None:
                net.eval()
                with torch.no_grad():
                    v = stage.look(net, L)
                history.append(round(v, 5))
                if v < best:
                    best, kept = v, (epoch, copy.deepcopy(net.state_dict()))
                if kept is None:
                    raise NumericsError(f"{stage.name}: the score on the tools left out is not finite")
                if epoch - kept[0] >= self.losses["patience"] or epoch == stage.epochs:
                    net.load_state_dict(kept[1])
                    return net, kept[0], history
            if epoch == chosen:
                break
            net.train()
            for k in range(epoch * stage.updates, (epoch + 1) * stage.updates):
                loss = self.update(stage, net, opt, L, k)
                if chosen is not None and (k + 1) % stage.updates == 0:
                    history.append(None if loss is None else round(loss, 5))
            if part is not None:
                part.keep(lambda e=epoch + 1: dict(round=which, done=done, net=net.state_dict(), optimizer=opt.state_dict(), epoch=e, best=best, kept=kept, history=history, skipped=self.skipped))
        return net, chosen, history

    def twice(self, stage, start, part=None):
        """({watched, final} networks, report). part: where the unfinished stage is kept, both rounds of it."""
        first, n, a, done, lost = start["watched"], stage.epochs, [], None, {}
        if self.watched is not None:
            old = part.load() if part is not None else None
            if old is not None and old["round"] == "final":  # the first round is behind us
                state, n, a, lost = old["done"]
                first = copy.deepcopy(first)
                first.load_state_dict(state)
            else:
                first, n, a = self.loop(stage, first, self.watched, None, part)
                lost = dict(watched=self.skipped)
                self.log(f"{stage.name}: {n} epochs, {a[0]} -> {min(a)} on the tools left out")
            done = first.state_dict(), n, a, lost
        last, _, b = self.loop(stage, start["final"], self.final, n, part, done)
        return dict(watched=first, final=last), dict(epochs=n, watch=a, history=b, skipped=dict(lost, final=self.skipped))

    def start(self, stage=None):
        """New networks of both rounds. The scale of the rates comes from the made-up tools of the round."""
        net = lambda L: None if L is None else self.new(None if self.kind == "direct_survival" else L.synthetic(-1)[0])
        return dict(watched=net(self.watched), final=net(self.final))

    def stages(self, imputer=None):
        """[Stage] of this rival in their order."""
        if self.kind == "direct_survival":
            return [self.survival()]
        by = lambda L: imputer.watched if L is self.watched else imputer
        return [self.on_paths("synthetic", lambda L, k: L.synthetic(k)), *([self.on_paths("imputed", lambda L, k: L.imputed(by(L)))] if imputer is not None else []), self.tuned()]

    # trajectories

    def on_paths(self, name, bank):
        """bank(L, k): material number k of the lessons L; the made-up tools are new every eighth epoch, imputed paths are drawn once."""
        def rows(L, k):
            if (name, k) not in L.kept:
                L.kept = {key: v for key, v in L.kept.items() if key == (name, -1)}
                L.kept[name, k] = bank(L, k)
            return L.kept[name, k]

        def one(net, L, rng, noise):
            x, c, t = rows(L, noise.names["update"] // (8 * self.s["updates"]) if name == "synthetic" else 0)
            own = [np.flatnonzero((t == a).cpu().numpy()) for a in L.train]
            i = torch.as_tensor(np.concatenate([rng.choice(v, max(1, self.s["batch"] // len(own))) for v in own]), device=x.device)  # every tool the same weight
            return net.loss(net.standard(x[i]), c[i], noise)

        def look(net, L):
            x, c, t = rows(L, -1 if name == "synthetic" else 0)
            i = torch.isin(t, torch.tensor(L.held, device=t.device))
            return float(net.loss(net.standard(x[i]), c[i], Noise(self.seed, self.device, stage="v4-rival-watch")))
        return Stage(name, self.s["epochs"][name], self.s["updates"], one, look)

    def scored(self, net, L, marks, noise, paths, steps):
        """Energy score of the changes read after the marks, from samples that carry a gradient."""
        T, (present, scene) = L.tools, L.present()
        a, g = (torch.tensor([getattr(m, n) for m in marks], device=self.device) for n in ("t", "g"))
        W = torch.stack([present[m.t, m.k][0][:paths] if not m.anchored else self.known(L, present[m.t, m.k][0], float(T.wear[m.t][m.k]), paths, noise.at(anchor=j)) for j, m in enumerate(marks)])
        c = Trajectory.condition(scene.h[a, g], scene.C[a, g], W, scene.s[a, g][:, None]).flatten(0, 1)
        x = net.sample(c, noise.at(use="sample"), steps)
        gap = np.stack([T.targets[m.t].gap[m.k] for m in marks]) / 1000
        y, ok = torch.as_tensor(np.nan_to_num(np.stack([T.targets[m.t].change[m.k] for m in marks])), device=self.device), torch.as_tensor(np.isfinite(gap), device=self.device)
        r = net.rates(x).view(*W.shape, STEPS)
        ends = torch.cat([torch.zeros_like(r[..., :1]), torch.cumsum(r * LENGTH, -1)], -1)
        at = torch.as_tensor(np.nan_to_num(gap, nan=0.2), device=self.device) / LENGTH  # [R, J]
        i = at.floor().long().clamp(0, STEPS - 1)
        take = lambda j: torch.gather(ends, -1, j[:, None].expand(-1, W.shape[1], -1))
        future = W[..., None] + take(i) + (take(i + 1) - take(i)) * (at - i)[:, None]
        n, grade = noise.at(use="grades"), (float(L.data.sigma), 5.0)
        told = torch.tensor([m.anchored for m in marks], device=self.device)
        anchor = torch.as_tensor([np.nan_to_num(T.wear[m.t][m.k]) for m in marks], dtype=torch.float64, device=self.device)
        z = torch.where(told[:, None, None], O.graded(W, future, *grade, n, anchor), O.graded(W, future, *grade, n))
        return O.energy(z, y, ok, torch.tensor(L.data.scale, dtype=torch.float64, device=self.device), a)

    def known(self, L, W, grade, paths, noise):
        """Draws of the present wear given a reading of it."""
        lw = log_grade(torch.full((1, 1), grade, dtype=W.dtype, device=W.device), W[None], float(L.data.sigma), 5.0)
        i = torch.multinomial(torch.softmax(lw, -1), paths, replacement=True, generator=noise._generator())[0]
        return W[i]

    def tuned(self):
        s, steps = self.s["tuned"], STEPS if self.kind == "flow_matching" else self.s["reverse"]["train"]

        def marks(L, tools, rng=None, count=None):
            T, out = L.tools, []
            for t in tools:
                ok = T.supported(t)
                pick = ok[np.unique(np.linspace(0, len(ok) - 1, min(12, len(ok))).round().astype(int))] if rng is None else rng.choice(ok, min(count, len(ok)), replace=False)
                out += [Mark(0, t, int(k), int(T.events[t].passes[k]), bool(j % 2) if rng is None else bool(rng.random() < self.losses["anchored"])) for j, k in enumerate(pick)]
            return out

        def one(net, L, rng, noise):
            some = rng.choice(L.train, min(4, len(L.train)), replace=False)
            return self.scored(net, L, marks(L, some, rng, max(1, s["landmarks"] // len(some))), noise, s["paths"], steps)

        def look(net, L):
            return float(self.scored(net, L, marks(L, L.held), Noise(self.seed, self.device, stage="v4-rival-watch"), 128, steps))
        return Stage("tuned", self.s["epochs"]["tuned"], s["updates"], one, look)

    # the time to the limit

    @staticmethod
    def intervals(L, tools):
        """(tool, position, mean, sd, s, low, high, status) of all passes before the limit."""
        T, present, out = L.tools, L.present()[0], []
        for t in tools:
            low, high, status = T.passage[t]
            for k, g in enumerate(T.events[t].passes):
                s = float(T.events[t].s[g])
                if s < low:
                    out.append((t, int(g), *present[t, k][1:], s, low - s, high - s, status))
        return out

    def survival(self):
        def nll(net, L, tools):
            rows, scene = self.intervals(L, tools), L.present()[1]
            t, g = (torch.tensor([r[j] for r in rows], device=self.device) for j in (0, 1))
            m, sd, s, low, high, status = (torch.tensor([r[j] for r in rows], dtype=torch.float64, device=self.device) for j in range(2, 8))
            H, step = net.hazard(scene.h[t, g], scene.C[t, g], m, sd, s, EDGES / 1000), float(EDGES[1]) / 1000  # [R, edge], minus the log survival
            i = lambda x: (x / step).floor().long().clamp(0, H.shape[1] - 2)[:, None]
            u = lambda x: (x / step)[:, None] - i(x)
            at = lambda x: (torch.gather(H, 1, i(x)) * (1 - u(x)) + torch.gather(H, 1, i(x) + 1) * u(x))[:, 0]
            a, z = at(low), torch.where(status > 0, high, low + 1)
            log_p = -a + torch.where(status > 0, torch.log(-torch.expm1(-(at(z) - a).clamp_min(O.TINY))), torch.zeros_like(a))  # log(S(low) - S(high))
            return O.equal_tools(-log_p, t)
        return Stage("survival", self.s["epochs"]["survival"], self.s["updates"], lambda net, L, rng, noise: nll(net, L, L.train), lambda net, L: float(nll(net, L, L.held)))


def fit_rival(base, imputer, settings, arm, seed, get, device, log=print):
    """base: the fitted main arm. imputer: a fitted arm or None. Returns a pipeline.Fitted that forecasts with the rival."""
    from .pipeline import Fitted
    kind, L = settings["rival"]["kind"], settings["losses"]
    f = Fit(base, kind, settings, seed, device, log)
    key = [base.parts.digest, kind, seed, {k: v for k, v in L["rival"].items() if k != "reverse"}, L["rival"]["reverse"]["train"], *(L[k] for k in ("patience", "clip", "weight_decay", "anchored")), settings["cross"]]
    report, last = {}, ""
    on = lambda nets: {k: v and v.to("cpu") for k, v in nets.items()}
    back = lambda nets: {k: v and v.to(device) for k, v in nets.items()}

    nets = None
    for s in f.stages(imputer):
        def make(part=None, s=s, nets=nets):
            new, r = f.twice(s, nets or f.start(), part)
            return dict(nets=on(new), report=r)
        got, last = get(f"v4-rival-{s.name}", [*key, s.name, STAGE[s.name], last, imputer.parts.digest if s.name == "imputed" else None], make)
        report[s.name], nets = got["report"], back(got["nets"])
    net = nets["final"].requires_grad_(False).eval()
    parts = copy.copy(base.parts)
    parts.name, parts.config_digest = arm, digest(settings)
    parts.digest, parts.bridge = digest([base.parts.digest, last, kind]), None
    out = Fitted(base.model, parts, dict(base.report, rival=report, arm=arm, imputed_by=None if imputer is None else imputer.parts.name, parameters=dict(base.report["parameters"], rival=sum(p.numel() for p in net.parameters())),
                                         protocols=PROTOCOLS[kind]), base.up, base.tools, base.exchange, base.support, (kind, net))
    out.report.pop("bridge", None)
    if kind == "direct_survival" and any(base.up.data.remaining()):
        content, d = get("v4-rival-bridge", [*key, last, "bridge"], lambda: bridge(f, net))
        parts.bridge, out.report["bridge"], parts.digest = content["bridge"], content["numbers"], digest([parts.digest, d])
    return out


PROTOCOLS = dict(flow_matching=["path", "decisions"], diffusion=["path", "decisions"], direct_survival=["event", "registered", "decisions"])  # what a rival can be asked


def bridge(f, net):
    data, (present, scene), curves, rows = f.final.data, f.final.present(), [], []
    for t, life in enumerate(data.remaining()):
        for k, y in sorted(life.items()):
            g = int(f.base.tools.events[t].passes[k])
            _, m, sd = present[t, k]
            v = lambda x: torch.tensor([x], dtype=torch.float64, device=f.device)
            with torch.no_grad():
                curves.append(net(scene.h[t:t + 1, g], scene.C[t:t + 1, g], v(m), v(sd), scene.s[t:t + 1, g], EDGES / 1000).cpu())
            rows.append((t, y))
    b = EndpointBridge().fit(torch.cat(curves), np.array([y for _, y in rows]), readers._equal(np.array([t for t, _ in rows])), EDGES)
    return dict(bridge=b.requires_grad_(False), numbers=[round(float(v), 4) for v in b.raw])


def outlook(fitted, y, lw, x, tl, noise, steps=None, chunk=4096):
    """(times in s, wear there or None, {limit: survival at EDGES}, support notes) of a rival, in place of the paths of the main law."""
    kind, net = fitted.rival
    h, ctx, s = latest(tl)[:, -1], fitted.model.dynamics.context(tl.C[:, -1].to(fitted.model.dynamics.dtype)), tl.s[:, -1:]
    if kind == "direct_survival":
        w = torch.exp(lw)
        m = (w * x.W[..., 0]).sum(-1)
        sd = torch.sqrt((w * (x.W[..., 0] - m[:, None]) ** 2).sum(-1).clamp_min(1e-6))
        return None, None, {LIMIT: net(h, ctx, m, sd, s[:, 0], EDGES / 1000)[0]}, (TaskSupport("wear_path", False, "a direct model of the event has no path"),)
    grid, W = GRID[GRID <= 1000 * WINDOW + 1e-9], y.W[..., 0]
    edges = EDGES[EDGES <= 1000 * WINDOW + 1e-9]
    path, below = [], {b: [] for b in LIMITS}
    for c in range(0, W.shape[1], chunk):
        part = W[:, c:c + chunk]
        z = net.sample(Trajectory.condition(h, ctx, part, s)[0], noise.at(chunk=c, use="sample"), **({} if kind == "flow_matching" else dict(steps=steps or 100)))
        path.append(net.wear(part[0], z, grid[1:] / 1000))
        at = net.wear(part[0], z, edges / 1000)
        for b in LIMITS:
            below[b].append((at < b).double())
    flat = lambda v: torch.cat([v, v[-1:].expand(len(EDGES) - len(v))])
    return grid, torch.cat(path), {b: flat(torch.cat(v).mean(0)) for b, v in below.items()}, (TaskSupport("life", False, "beyond_the_window_of_1600_s"),)
