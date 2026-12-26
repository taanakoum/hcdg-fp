"""Training of one arm, stage by stage (V4, II.6).

    synthetic     made-up lives with known paths: can the model find a process again that made its data
    observation   readings and graded wear of the training tools as joint evidence, and the damage and progression branches of the history
    proposal      cross-entropy of the learned proposal against the weighted particles of a filter that proposes from the transition
    joint         L_gen + L_energy + L_event + 0.5 L_resid + 0.1 L_rank + 0.1 L_align + 0.2 L_ssl + 0.1 L_transfer from sensor evidence alone
    final         the native last blocks of the encoders, in the end-to-end arm only (end_to_end.py)

Graded wear is evidence in the first two stages, where the process is learned. In the joint stage it is the target of the forecast scores and
no longer evidence, so that no reading is charged twice. Every stage has its own optimiser, its own keys for random numbers and its own
checkpoint. How many epochs a stage gets is decided by the trajectory score on two training tools left out; then all training tools are used
for that number of epochs. The tool that is forecast has no part in any of this.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from p14_common.contracts import ContractError, digest

from ..process import Noise, NumericsError
from ..smc import log_grade, systematic
from . import objectives as O
from .emissions import SCALE
from .filter import Settings, sizes
from .history import Inputs, group
from .paths import draws, rollout
from .posterior import How
from .state import Latent
from .tools import HORIZONS, disturbed, imagined, residuals

STAGES = ("synthetic", "observation", "proposal", "joint", "final")
BODY = ("history", "branches", "dynamics", "emission")
PHYSICAL = tuple("emission." + n for n in ("slope", "shift", "log_width", "trend", "load", "raw", "factor", "down", "up")) + ("dynamics.prior.w0_mean", "dynamics.prior.w0_raw_sd")
CALIBRATION = tuple("emission." + n for n in ("slope", "shift", "log_width", "trend"))
FLOORS = dict(gen=1.0)  # smallest size a term is divided by; all others 0.1


@dataclass(frozen=True)
class Plan:
    grades: bool  # graded wear is evidence
    guided: bool  # the learned proposal is used
    terms: tuple
    parts: tuple = BODY
    estimator: str | None = "particle"  # None: that of the arm


PLANS = dict(synthetic=Plan(True, False, ("gen", "energy", "event", "resid", "rank", "align", "ssl")),
             observation=Plan(True, False, ("gen", "resid", "rank", "align", "ssl")),
             joint=Plan(False, True, O.COMPONENTS, (*BODY, "proposal", "critic", "long_step"), None),
             final=Plan(False, True, O.COMPONENTS, (*BODY, "proposal", "critic", "long_step"), None))


@dataclass(frozen=True)
class Mark:
    """A moment from which the future is forecast during training."""
    a: int  # row of the batch
    t: int  # tool
    k: int  # pass
    g: int  # position
    anchored: bool


def rate_at(k, warm, total):
    """Factor on the learning rate after k of `total` updates: a line up, then a cosine down."""
    return (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm)))


class Trainer:
    """model: model.Model. tools: tools.Tools of all training tools. about: baseline, scaler, width [3] um, sigma, limit. source: (errors,
    process) for the made-up lives."""

    def __init__(self, model, tools, settings, seed, baseline, scaler, width, sigma, limit, source=None, device="cpu", recompute=False, log=None):
        self.model, self.tools, self.s, self.arm, self.seed, self.device = model.to(device), tools, settings["losses"], settings, seed, device
        self.baseline, self.scaler, self.sigma, self.limit, self.source, self.recompute, self.log = baseline, scaler, sigma, limit, source, recompute, log or (lambda m: None)
        self.width = torch.tensor(width, dtype=torch.float64, device=device)
        self.grade, self.made = (sigma, 5.0), {}
        self.trainable = {n for n, p in model.named_parameters() if p.requires_grad}  # what an arm fixes stays fixed in every stage
        self.readings = sum(len(e.ids) for e in tools.events)
        self.skipped, self.unsupported = 0, dict(transfer="one data set: cross-domain episodes have no second domain; cross-tool episodes stand under this name")

    # a batch

    def noise(self, stage, **names):
        return Noise(self.seed, self.device, stage="v4-" + stage, **names)

    def lives(self, stage, epoch):
        """The tools of a stage; made-up ones are new in every epoch."""
        if stage != "synthetic":
            return self.tools
        if epoch not in self.made:
            errors, process = self.source
            self.made = {epoch: imagined(self.tools, errors, process, self.baseline, self.sigma, self.limit, Noise(self.seed, stage="v4-imagine", epoch=epoch))}
        return self.made[epoch]

    def see(self, T, picked, rng=None, live=None):
        """(events, proxies, h- and h+ per reading, Released) of the picked tools as the trainer shows them. rng None: undisturbed."""
        views = [disturbed(T.events[t], T.proxies[t], rng, self.s["robust"]) if rng is not None else (T.events[t], T.proxies[t], np.arange(len(T.events[t].ids))) for t in picked]
        ev, px = [v[0] for v in views], [v[1] for v in views]
        inputs, on = Inputs.of(ev, px, self.scaler, SCALE, self.device, self.model.dynamics.dtype), None
        if live is not None:  # readings that carry a gradient, [E, 4] um per picked tool, in the order of the undisturbed events
            E = inputs.features.shape[1]
            on = torch.stack([torch.cat([z[torch.as_tensor(i, device=z.device)], z.new_zeros(E - len(i), 4)]) for z, (_, _, i) in zip(live, views)]).to(self.device)
            there = torch.as_tensor(np.stack([np.concatenate([np.isfinite(p.z), np.zeros((E - len(p.z), 4), bool)]) for p in px]), device=self.device)
            on = torch.where(there, on, torch.zeros_like(on))
            inputs = inputs.with_readings(on, None, SCALE)
        lo, hi = self.model.history(inputs)
        return ev, px, lo, hi, group(ev, px, lo, hi, self.model.sources, [T.grades(t) for t in picked], device=self.device, live=on)

    def lend(self, T, picked, rng=None):
        """The support set of the adapter: training tools that are not in the batch, by the context after their last reading (arm support_adapter)."""
        if self.model.dynamics.adapter is None:
            return
        free = [t for t in self.train if t not in picked]
        if rng is not None and len(free) > 1:
            free = sorted(rng.choice(free, int(rng.integers(1, len(free) + 1)), replace=False).tolist())
        if not free:
            self.model.dynamics.adapt(None)
            return
        ev, *_, hi, _ = self.see(T, free)
        self.model.dynamics.adapt(torch.stack([hi[a, max(len(e.ids) - 1, 0)] for a, e in enumerate(ev)]))

    def marks(self, T, picked, rng, count, anchored):
        out = []
        for a, t in enumerate(picked):
            ok = T.supported(t)
            for k in rng.choice(ok, min(count, len(ok)), replace=False) if len(ok) else ():
                out.append(Mark(a, t, int(k), int(T.events[t].passes[k]), bool(rng.random() < anchored)))
        return out

    def filter(self, guided, particles, **more):
        how = more.pop("how", How(guided=guided))
        return self.model.filter(Settings(particles, self.arm["filter"]["threshold"], how=how, checkpoint_gradients=self.recompute, **more))

    # the terms

    def terms(self, plan, T, picked, rng, noise, tau, particles, marks=None, robust=True, live=None, record=False):
        """({name: loss}, facts). Only terms with support are there. The two estimators of L_gen are never both computed."""
        self.lend(T, picked, rng)
        ev, px, lo, hi, tl = self.see(T, picked, rng if robust else None, live)
        fixed = replace(tl, y=tl.y.detach())  # the density of the readings trains the law of the readings, never the reader (V3.1, 4.2)
        silent = replace(fixed, graded=torch.zeros_like(tl.graded))
        parts, facts = {}, {}
        far = {"energy", "event"} & set(plan.terms)
        if far and marks is None:
            marks = self.marks(T, picked, rng, self.s["landmarks"], self.s["anchored"])
        far = far if marks else set()
        estimator = plan.estimator or self.arm["estimator"]
        one = "gen" in plan.terms and not plan.grades and estimator == "particle" and live is None
        if far or one:
            out = self.filter(plan.guided, particles, record=record).run(replace(tl, graded=silent.graded), noise.at(task="forecast"), wanted=sorted({m.g for m in marks or ()}))
            facts["run"], facts["seen"] = sizes(out), (out, tl)
        if one:
            parts["gen"] = O.per_reading(O.particle(out), silent)
        elif "gen" in plan.terms and estimator == "particle":
            g = self.filter(plan.guided, particles, grades=plan.grades).run(fixed, noise.at(task="gen"))
            parts["gen"] = O.per_reading(O.particle(g), fixed if plan.grades else silent)
        elif "gen" in plan.terms:
            g = self.filter(True, self.s["gen_paths"], resample=False, how=How(self.model.proposal is not None, True, True)).run(silent, noise.at(task="gen"))
            value, facts["critic"] = O.variational(g, self.model.critic)
            parts["gen"] = O.per_reading(value, silent)
        if far:
            parts |= self.futures(T, marks, out, tl, noise, tau, far)
        if {"resid", "rank", "align"} & set(plan.terms):
            parts |= {k: v for k, v in self.branches(T, picked, ev, px, hi).items() if k in plan.terms}
        if "ssl" in plan.terms:
            some = tl.there.any(-1)
            if bool(some.any()):
                tool = torch.as_tensor(picked, device=self.device)[torch.nonzero(some)[:, 0]]
                goal = group(ev, px, None, None, self.model.sources, device=self.device).y if live is not None else fixed.y
                parts["ssl"] = O.next_group(self.model.branches.guess(tl.h_minus[some]), (goal / self.model.emission.scale)[some], tl.there[some], tool)
        if "resolution" in plan.terms and self.model.long_step is not None and marks:
            parts["resolution"] = self.resolution(marks, out, tl, noise)
        return parts, facts

    def states(self, T, marks, out, tl, noise, M):
        """(M equal draws of the state at every mark, [R, M] log weights of value zero that carry the gradient of the filter, rows)."""
        states, logs = [], []
        for m in marks:
            x, lw = out.early[m.g]
            x, lw = replace(x, bias=None).rows(slice(m.a, m.a + 1)), lw[m.a:m.a + 1]
            if m.anchored:  # the measured wear is conditioned on once
                lw = lw + log_grade(torch.full((1, 1), float(T.wear[m.t][m.k]), dtype=lw.dtype, device=lw.device), x.W[..., 0], *self.grade)
                lw = lw - torch.logsumexp(lw, -1, keepdim=True)
            y, i = draws(x, lw.detach(), M, noise.at(use="pick", tool=m.t, position=m.g))
            w = torch.gather(lw, 1, i)
            states.append(y)
            logs.append(w - w.detach())
        a, g = (torch.tensor([getattr(m, n) for m in marks], device=self.device) for n in ("a", "g"))
        return Latent.cat(states), torch.cat(logs), tl.s[a, g][:, None], self.model.dynamics.context(tl.C[a, g].to(self.model.dynamics.dtype))

    def futures(self, T, marks, out, tl, noise, tau, need, paths=None):
        """Energy score of joint future graded changes and the likelihood of the first passage, on simulated paths from the marks."""
        dyn, M = self.model.dynamics, paths or self.s["paths"]
        x, lw, s0, ctx = self.states(T, marks, out, tl, noise, M)
        tool, f = torch.tensor([m.t for m in marks], device=self.device), lambda a: torch.as_tensor(np.asarray(a, float), device=self.device)
        weight = lambda w, u: torch.softmax(w + u.discrete - u.discrete.detach(), 1)
        parts = {}
        if "energy" in need:
            gap = np.stack([T.targets[m.t].gap[m.k] for m in marks]) / 1000
            change, ok = f(np.nan_to_num(np.stack([T.targets[m.t].change[m.k] for m in marks]))), torch.as_tensor(np.isfinite(gap), device=self.device)
            u = rollout(dyn, x, ctx, s0, f(np.where(np.isfinite(gap), gap, HORIZONS)), noise.at(use="path"), recompute=self.recompute)
            n = noise.at(use="grades")
            told, anchor = torch.tensor([m.anchored for m in marks], device=self.device), f([np.nan_to_num(T.wear[m.t][m.k]) for m in marks])
            free, known = O.graded(x.W[..., 0], u.wear, *self.grade, n), O.graded(x.W[..., 0], u.wear, *self.grade, n, anchor)
            parts["energy"] = O.energy(torch.where(told[:, None, None], known, free), change, ok, self.width, tool, weight(lw, u))
        if "event" in need:
            low, high, status = T.passage[[m.t for m in marks]].T
            here = s0[:, 0].cpu().numpy()
            j = torch.as_tensor(np.flatnonzero((here < low) & (np.array([T.wear[m.t][m.k] for m in marks]) < self.limit)), device=self.device)
            if len(j):
                E = min(M, self.s["event_paths"])
                y, w = x.rows(j).map(lambda t: t[:, :E]), lw[j, :E]
                off = torch.stack([f(low - here), f(high - here)], 1)[j]
                u = rollout(dyn, y, ctx[j], s0[j], off, noise.at(use="life"), longest=None if dyn.design.law == "flow" else self.s["event_step"], recompute=self.recompute)
                parts["event"] = O.event(u.wear[..., 0], u.wear[..., 1], y.W[..., 0], self.limit, f(status)[j], tool[j], tau, weight(w, u))
        return parts

    def branches(self, T, picked, ev, px, hi):
        """Terms of the damage and progression branches, on every reading with a level. Graded wear is a target here and never an input."""
        rows = []
        for a, (t, e, p) in enumerate(zip(picked, ev, px)):
            i = np.flatnonzero(np.isfinite(p.z[:, 0]))
            k = np.searchsorted(e.passes, e.at[i])
            view = replace(T, events=[e], proxies=[p], targets=[T.targets[t]])
            rows.append((np.full(len(i), a), i, np.full(len(i), t), p.z[i, 0], e.s[e.at[i]], residuals(view, 0, self.baseline)[i], T.targets[t].change[k, 1], np.asarray(T.wear[t])[k]))
        a, i, t, level, s, residual, later, graded = (np.concatenate([r[j] for r in rows]) for j in range(8))
        if not len(a):
            return {}
        g = lambda v: torch.as_tensor(np.nan_to_num(v), device=self.device)
        tool, ok = g(t).long(), torch.as_tensor(np.isfinite(residual), device=self.device)
        damage, change = self.model.branches(hi[g(a).long(), g(i).long()], g(level), g(s))
        rate = change[:, 1].double() * O.CHANGE[1] + g(self.baseline(level, s)[:, 1])
        known = torch.as_tensor(np.isfinite(graded), device=self.device)
        return dict(resid=O.residual(change, g(residual), ok, self.sigma, tool), rank=O.rank(rate, g(later), g(graded), torch.as_tensor(np.isfinite(later), device=self.device) & known, tool, self.sigma),
                    align=O.align(damage, g(graded), known, tool))

    def resolution(self, marks, out, tl, noise, d=0.4, M=32):
        """One long step against many short ones from states of the fitted model; no gradient through the short ones."""
        dyn, T = self.model.dynamics, self.tools
        plain = [replace(m, anchored=False) for m in marks]
        x, _, s0, ctx = self.states(T, plain, out, tl, noise.at(long=True), M)
        x = x.detach()
        with torch.no_grad():
            u = rollout(dyn, x, ctx, s0, [d], noise.at(use="short"))
        coarse = self.model.long_step(dyn, x, ctx, torch.full((len(marks), 1), d, dtype=torch.float64, device=self.device), noise.at(use="coarse"))
        return O.discrepancy(coarse, (u.end.W[..., 0], u.end.z, u.end.m), (90.0, 110.0, 130.0), dyn.scales)

    # the proposal

    def cross_entropy(self, out, tl, noise, keep=32):
        """-E log q over weighted particles: the start given the first readings, then every step before a reading. Nothing but the proposal gets a
        gradient. keep: equal draws per row that stand for the weighted particles."""
        q, prior = self.model.proposal, self.model.dynamics.prior
        total, n = torch.zeros((), dtype=torch.float64, device=self.device), 0
        x0, k0 = out.start
        for row, (ancestor, logw) in out.first.items():
            i = ancestor[systematic(logw[None], noise.at(first=row).uniform((1, 1)), keep)[0]]
            with torch.no_grad():
                ctx = self.model.dynamics.context(tl.C[row:row + 1, 0].to(self.model.dynamics.dtype))
            total, n = total - q.start.log_prob(x0[row:row + 1, i].detach(), k0[row:row + 1, i], prior, tl.first[row:row + 1].detach(), ctx).mean(), n + 1
        for j, r in enumerate(out.records):
            u = r["use"]
            i = systematic(r["logw"][u], noise.at(record=j).uniform((int(u.sum()), 1)), keep)
            one = lambda v: torch.gather(v[u], 1, i.reshape(*i.shape, *[1] * (v.dim() - 2)).expand(*i.shape, *v.shape[2:]))
            ll = q.path.log_prob(one(r["xi"]), one(r["k"]), one(r["b"]), one(r["log_k"]), tl.h_plus[u, r["position"]].detach(), r["meta"][u])
            total, n = total - ll.mean(1).sum(), n + int(u.sum())
        return total / max(n, 1)

    def lesson(self, T, picked, noise, rng=None):
        """Cross-entropy on the tools of one update, against a reference that proposes from the transition."""
        with torch.no_grad():
            self.lend(T, picked)
            *_, tl = self.see(T, picked, rng)
            tl = replace(tl, graded=torch.zeros_like(tl.graded))
            out = self.filter(False, self.s["reference_particles"], record=True).run(tl, noise)
        return self.cross_entropy(out, tl, noise.at(task="lesson"))

    # cross-tool episodes

    def episode(self, T, picked, rng, noise):
        """(trajectory loss on one tool after the calibration was fitted to others, its first-order gradients). The queries of the episode are of a
        tool that the calibration did not see. The parameters are back to the last bit when this returns."""
        t = self.s["transfer"]
        p = dict(self.model.named_parameters())
        inner = [p[n] for n in CALIBRATION if n in p and p[n].requires_grad]
        if not inner or len(picked) < 2:
            return None
        order = [int(v) for v in rng.permutation(picked)]
        asked, support = order[:1], sorted(order[1:1 + t["support"]])
        before, outer = [v.detach().clone() for v in inner], [v for v in p.values() if v.requires_grad]
        try:
            for j in range(t["steps"]):
                parts, _ = self.terms(Plan(True, False, ("gen",)), T, support, rng, noise.at(inner=j), None, t["particles"], robust=False)
                with torch.no_grad():
                    for v, g in zip(inner, torch.autograd.grad(parts["gen"], inner, allow_unused=True)):
                        if g is not None:
                            v.data.sub_(t["lr"] * g.clamp(-1, 1))
            parts, _ = self.terms(Plan(False, self.model.proposal is not None, ("energy",)), T, asked, rng, noise.at(asked=True), None, t["particles"], robust=False)
            if "energy" not in parts:
                return None
            return parts["energy"].detach(), dict(zip((id(v) for v in outer), torch.autograd.grad(parts["energy"], outer, allow_unused=True)))
        finally:
            for v, b in zip(inner, before):
                v.data.copy_(b)

    # stages

    def groups(self, parts, lr):
        """Parameter groups of the stage: new blocks, and the few numbers with a unit. No weight decay on the latter: they have declared priors."""
        s, named = self.s, [(n, p) for n, p in self.model.named_parameters() if n.split(".")[0] in parts and n in self.trainable]
        units = [p for n, p in named if n in PHYSICAL]
        rest = [p for n, p in named if n not in PHYSICAL]
        for n, p in self.model.named_parameters():
            p.requires_grad_(n in self.trainable and n.split(".")[0] in parts)
        return [g for g in (dict(params=rest, lr=lr, top=lr, weight_decay=s["weight_decay"]), dict(params=units, lr=s["lr_physical"], top=s["lr_physical"], weight_decay=0.0)) if g["params"]]

    def penalty(self):
        return (self.model.emission.penalty() + self.model.dynamics.penalty()) / self.readings

    def update(self, stage, plan, opt, k, epoch, epochs, train, reference, watch=None):
        """One optimiser step. Returns the raw terms, or None where nothing finite came out. watch: called with the terms and the total before
        the backward pass, for the audit."""
        s, w = self.s, self.arm["losses"]["weights"]
        rng = np.random.default_rng([self.seed, 40 + STAGES.index(stage), k])
        torch.manual_seed(int(rng.integers(2 ** 31)))  # dropout of the history
        T, noise = self.lives(stage, epoch), self.noise(stage, update=k)
        picked = sorted(rng.choice(train, min(s["tools"], len(train)), replace=False).tolist())
        body = [p for g in opt.param_groups for p in g["params"]]
        opt.zero_grad(set_to_none=True)
        try:
            if stage == "proposal":
                loss, parts, facts = self.lesson(T, picked, noise, rng), {}, {}
                parts["proposal"] = loss
            else:
                tau = O.temperature(epoch, **s["temperature"])
                first, last = s["particles"]["first"], s["particles"]["last"]
                P = first * 2 ** min(int(3 * epoch / max(epochs, 1)), round(math.log2(last / first))) if stage in ("joint", "final") else first
                parts, facts = self.terms(plan, T, picked, rng, noise, tau, P, record=plan.estimator is None and self.arm["estimator"] == "particle" and self.model.proposal is not None)
                for n, v in parts.items():
                    reference.setdefault(n, max(abs(float(v.detach())), FLOORS.get(n, 0.1)))
                size = lambda n: reference[n] if s["normalise"] else 1.0
                loss = sum(w[n] * v / size(n) for n, v in parts.items() if w[n]) + self.penalty()
                if watch is not None:
                    watch({n: v for n, v in parts.items() if w[n]}, loss)
                if "critic" in facts and facts["critic"].requires_grad:
                    loss = loss + facts["critic"]  # reaches the baseline alone
                if self.arm["estimator"] == "particle" and "seen" in facts and facts["seen"][0].records and stage in ("joint", "final"):
                    loss = loss + self.cross_entropy(*facts["seen"], noise.at(task="lesson"))  # with fixed draws the proposal has no other gradient
            if not bool(torch.isfinite(loss)):
                raise NumericsError("the loss is not finite")
            loss.backward()
            if stage in ("joint", "final") and w["transfer"] and k % s["transfer"]["every"] == 0:
                got = self.episode(T, picked, rng, noise.at(episode=True))
                if got is not None:
                    parts["transfer"] = got[0]
                    reference.setdefault("transfer", max(abs(float(got[0])), 0.1))
                    f = w["transfer"] * s["transfer"]["every"] / (reference["transfer"] if s["normalise"] else 1.0)
                    for p in body:
                        g = got[1].get(id(p))
                        if g is not None:
                            p.grad = f * g if p.grad is None else p.grad + f * g
            norm = float(nn.utils.clip_grad_norm_(body, s["clip"]))
            if not math.isfinite(norm):
                raise NumericsError("a gradient is not finite")
        except NumericsError as e:
            self.skipped += 1
            self.log(f"{stage}, update {k} left out: {e}")
            opt.zero_grad(set_to_none=True)
            if self.skipped > 10:
                raise
            return None
        opt.step()
        return {n: round(float(v.detach()), 4) for n, v in parts.items()} | dict(gradient=round(norm, 4))

    @torch.no_grad()
    def validate(self, held, guided, marks=24, paths=128):
        """Trajectory score, event score and effective sample size on the tools left out, always at the same moments with the same noise."""
        self.model.eval()
        chosen = []
        for a, t in enumerate(held):
            ok = self.tools.supported(t)
            for j, k in enumerate(ok[np.unique(np.linspace(0, len(ok) - 1, min(marks, len(ok))).round().astype(int))]):
                chosen.append(Mark(a, t, int(k), int(self.tools.events[t].passes[k]), j % 2 == 1))
        self.lend(self.tools, held)
        *_, tl = self.see(self.tools, held)
        tl = replace(tl, graded=torch.zeros_like(tl.graded))
        noise = self.noise("watch")
        out = self.filter(guided, self.s["particles"]["last"]).run(tl, noise, wanted=sorted({m.g for m in chosen}))
        parts = self.futures(self.tools, chosen, out, tl, noise, self.s["temperature"]["last"], {"energy", "event"}, paths)
        self.model.train()
        return {n: float(v) for n, v in parts.items()} | sizes(out)

    def run(self, stage, train, held=(), epochs=None):
        """Train one stage on `train`. held: tools that choose the epoch. epochs: exactly so many instead. Returns the report; the model is left
        at the chosen epoch."""
        s, how, self.train = self.s, self.s["stages"][stage], list(train)
        most = how["epochs"]
        plan = PLANS.get(stage)
        if stage == "proposal" and self.model.proposal is None or most == 0 or epochs == 0:
            return dict(stage=stage, epochs=0, history=[], watch=[])
        opt = torch.optim.AdamW(self.groups(("proposal",) if stage == "proposal" else plan.parts, how["lr"]))
        warm = max(1, min(s["warmup"], round(0.1 * most)) * s["updates"])
        history, watch, reference, kept, best = [], [], {}, None, math.inf
        guided = stage in ("joint", "final") and self.model.proposal is not None

        def look():
            if stage != "proposal":
                return self.validate(held, guided)
            self.model.eval()
            with torch.no_grad():
                v = float(self.lesson(self.tools, list(held), self.noise("watch")))
            self.model.train()
            return dict(energy=v)
        self.model.train()
        for epoch in range((most if epochs is None else epochs) + 1):
            if len(held):
                watch.append(look())
                if watch[-1]["energy"] < best:
                    best, kept = watch[-1]["energy"], (epoch, {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()})
                if epoch - kept[0] >= s["patience"]:
                    break
            if epoch == (most if epochs is None else epochs):
                break
            for k in range(epoch * s["updates"], (epoch + 1) * s["updates"]):
                for g in opt.param_groups:
                    g["lr"] = g["top"] * rate_at(k, warm, most * s["updates"])
                got = self.update(stage, plan, opt, k, epoch, most, train, reference)
                if got is not None:
                    history.append(got)
            self.log(f"{stage} epoch {epoch + 1}: {history[-1] if history else None}{' held out ' + str(round(watch[-1]['energy'], 4)) if watch else ''}")
        if kept is not None:
            self.model.load_state_dict(kept[1])
        self.model.requires_grad_(False)
        self.model.eval()
        return dict(stage=stage, epochs=kept[0] if kept else epochs if epochs is not None else most, history=history, watch=watch, reference=reference, skipped=self.skipped)


def held_out(T, monitor, seed):
    """Training tools that choose the number of epochs."""
    return sorted(np.random.default_rng([seed, 11]).choice(T, min(monitor, max(T - 2, 0)), replace=False).tolist()) if monitor and T > 2 else []


def key_of(settings, stage):
    """The settings that a stage depends on beside the stage before it, so that arms share what they have in common."""
    s, late = settings["losses"], ("transfer", "resolution")
    own = dict(model=settings["model"], history=settings["history"], emission=settings["emission"],
               losses={k: v for k, v in s.items() if k not in ("stages", "transfer")} | dict(weights={k: v for k, v in s["weights"].items() if k not in late}, stage=s["stages"][stage]))
    if stage in ("proposal", "joint", "final"):
        own |= dict(posterior=settings["posterior"], filter=settings["filter"])
    if stage in ("joint", "final"):
        own |= dict(estimator=settings["estimator"], transfer=s["transfer"], late={k: s["weights"][k] for k in late})
    return digest(own)


def fit(make, tools, settings, cross, seed, get, log=print, order=STAGES[:4], **about):
    """All stages: with tools left out to find the numbers of epochs, then with all training tools for exactly these.

    make(): a new model. get(name, key parts, make): (content, digest) from the stage store. Returns (model, report)."""
    T, every = len(tools.events), list(range(len(tools.events)))
    held = held_out(T, cross["monitor"], seed)
    report, epochs, last = dict(held=[tools.names[t] for t in held]), {}, None
    rounds = [("watched", [t for t in every if t not in held], held)] if held else []
    if cross["refit"] or not held:
        rounds.append(("refit", every, []))
    for name, train, left in rounds:
        model, last = make(), digest([name, train, left])
        trainer = Trainer(model, tools, settings, seed, log=lambda m, n=name: log(f"{n}: {m}"), **about)
        for stage in order:
            parts = BODY if stage in ("synthetic", "observation") else model.PARTS  # what later stages own is not part of an earlier result

            def work(stage=stage):
                got = trainer.run(stage, train, left, None if left or not held else epochs[stage])
                return dict(state={k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.split(".")[0] in parts}, report=got)
            stored, last = get(f"v4-{stage}", [last, seed, key_of(settings, stage), epochs.get(stage) if name == "refit" else None], work)
            lost = model.load_state_dict(stored["state"], strict=False)
            if lost.unexpected_keys or any(k.split(".")[0] in parts for k in lost.missing_keys):
                raise ContractError(f"the stored stage {stage} belongs to another model")
            got = stored["report"]
            if left:
                epochs[stage] = got["epochs"]
            report[f"{name}/{stage}"] = got
    report["epochs"], report["unsupported"] = epochs, trainer.unsupported
    return model.requires_grad_(False).eval(), report, last
