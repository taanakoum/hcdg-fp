"""Training of one arm, stage by stage (V4, II.6).

    synthetic     made-up lives with known paths: can the model find a process again that made its data
    observation   readings and graded wear of the training tools as joint evidence, and the damage and progression branches of the history
    proposal      cross-entropy of the learned proposal against the weighted particles of a filter that proposes from the transition, and the latent
                  warm-up: L_gen of the readings alone moves dynamics and observation law under that proposal, on a history that stands still
    joint         L_gen + L_energy + L_event + 0.5 L_resid + 0.1 L_rank + 0.1 L_align + 0.2 L_ssl + 0.1 L_transfer from sensor evidence alone
    final         the native last blocks of the encoders, in the end-to-end arm only (end_to_end.py)

Graded wear is evidence in the first two stages, where the process is learned. From the third on it is no longer evidence, and in the joint stage it
is the target of the forecast scores, so that no reading is charged twice. Every stage has its own optimiser, its own keys for random numbers and its own
checkpoint. How many epochs a stage gets, at least those of its warm-up, is decided by the trajectory score on two training tools left out. In that round nothing has seen these two:
readers, scales, physical process and references are fitted without them too (pipeline.nested). Then all training tools are used for that number of
epochs, on what was fitted on all of them. The tool that is forecast has no part in any of this.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from p14_common.contracts import ContractError, digest

from ..observations import CONTENT
from ..process import Noise, NumericsError
from ..smc import log_grade, systematic
from . import objectives as O
from .emissions import SCALE
from .filter import Settings, sizes
from .history import WIDTH, Inputs, group
from .paths import draws, rollout
from .posterior import How, of
from .splines import log_normal
from .state import Latent
from .tools import HORIZONS, disturbed, imagined, residuals, waiting

STAGES = ("synthetic", "observation", "proposal", "joint", "final")
BODY = ("history", "branches", "dynamics", "emission")
PHYSICAL = tuple("emission." + n for n in ("slope", "shift", "log_width", "trend", "load", "raw", "factor", "down", "up")) + ("dynamics.prior.w0_mean", "dynamics.prior.w0_raw_sd")
CALIBRATION = tuple("emission." + n for n in ("slope", "shift", "log_width", "trend"))




@dataclass(frozen=True)
class Plan:
    grades: bool  # graded wear is evidence
    guided: bool  # the learned proposal is used
    terms: tuple
    parts: tuple = BODY
    estimator: str | None = "particle"  # None: that of the arm


OWN = {"branches.damage": ("align",), "branches.progression": ("resid", "rank"), "branches.change": ("resid", "rank"), "branches.guess": ("ssl",), "branches.fill": ("ssl",), "branches.match": ("ssl",),
       "long_step": ("resolution",)}  # parts that only these terms reach; without them a part would move by weight decay alone, so it is left out
PLANS = dict(synthetic=Plan(True, False, ("gen", "energy", "event", "resid", "rank", "align", "ssl")),
             observation=Plan(True, False, ("gen", "resid", "rank", "align", "ssl")),
             proposal=Plan(False, True, ("gen",), ("dynamics", "emission", "proposal", "critic"), None),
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


def hidden(family, at, there, rng, share=0.3, root=0.2):
    """[E] which readings a masked view hides: per family a run of its passes, and with probability `root` one family altogether. A sentence goes with
    the recording it was written from, since both are of one family and pass. Something always stays."""
    gone, kinds = np.zeros(len(at), bool), np.unique(family[there])
    for f in kinds:
        g = np.unique(at[there & (family == f)])
        n = max(1, round(share * len(g))) if len(g) > 1 else 0
        a = int(rng.integers(0, len(g) - n + 1))
        gone |= (family == f) & np.isin(at, g[a:a + n])
    if len(kinds) > 1 and rng.random() < root:
        gone |= family == rng.choice(kinds)
    return gone & there


def aligned(family, at, there):
    """Pairs of readings of two families made at one pass: verified by their record, one reading per family."""
    out = []
    for g in np.unique(at[there]):
        i = np.flatnonzero(there & (at == g))
        i = i[np.unique(family[i], return_index=True)[1]]
        out += [(int(a), int(b)) for n, a in enumerate(i) for b in i[n + 1:]]
    return out


@dataclass
class Round:
    """One pass through the stages: which tools train, which are left out, and everything that was fitted before V4 without the latter."""
    name: str
    make: object  # () -> a new model
    tools: object
    train: list
    left: list
    about: dict  # baseline, scaler, width, sigma, limit, source of the trainer
    key: list  # what the round stands on, for the names of its stages


def rate_at(k, warm, total):
    """Factor on the learning rate after k of `total` updates: a line up, then a cosine down."""
    return (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm)))


class Trainer:
    """model: model.Model. tools: tools.Tools of all training tools. about: baseline, scaler, width [3] um, sigma, limit. source: (errors,
    process) for the made-up lives. recompute: pipeline.recompute."""

    def __init__(self, model, tools, settings, seed, baseline, scaler, width, sigma, limit, source=None, device="cpu", recompute=0, log=None):
        self.model, self.tools, self.s, self.arm, self.seed, self.device = model.to(device), tools, settings["losses"], settings, seed, device
        self.baseline, self.scaler, self.sigma, self.limit, self.source, self.recompute, self.log = baseline, scaler, sigma, limit, source, recompute, log or (lambda m: None)
        self.width = torch.tensor(width, dtype=torch.float64, device=device)
        self.grade, self.made = (sigma, 5.0), {}
        self.trainable = {n for n, p in model.named_parameters() if p.requires_grad}  # what an arm fixes stays fixed in every stage
        self.whole, self.views = self.model, ()  # whole: everything that a stage trains and stores
        self.train, self.taught = list(range(len(tools.events))), None
        self.readings = sum(len(e.ids) for e in tools.events)
        self.tail = {}  # of the last event term: how many of its passages were rare or kept finite by the numerical floor
        self.stage, self.skipped, self.unsupported = "", 0, dict(transfer="one data set, so no cross-domain training; the cross-tool episodes are the term cross_tool")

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
        return self.released(T, picked, [disturbed(T.events[t], T.proxies[t], rng, self.s["robust"]) if rng is not None else (T.events[t], T.proxies[t], np.arange(len(T.events[t].ids))) for t in picked], live)

    def released(self, T, picked, views, live=None):
        """What the model sees of these views (events, proxies, rows of the undisturbed tool)."""
        self.views, ev, px = views, [v[0] for v in views], [v[1] for v in views]
        inputs, on = Inputs.of(ev, px, self.scaler, SCALE, self.device, self.model.dynamics.dtype), None
        if live is not None:  # readings that carry a gradient, [E, 4] um per picked tool, in the order of the undisturbed events
            E = inputs.features.shape[1]
            moved = lambda t, p, i, z: torch.as_tensor(np.nan_to_num(p.z - T.proxies[t].z[i]), device=z.device)  # a level that the view made wrong stays wrong
            on = torch.stack([torch.cat([z[torch.as_tensor(i, device=z.device)] + moved(t, p, i, z), z.new_zeros(E - len(i), 4)]) for t, z, (_, p, i) in zip(picked, live, views)]).to(self.device)
            there = torch.as_tensor(np.stack([np.concatenate([np.isfinite(p.z), np.zeros((E - len(p.z), 4), bool)]) for p in px]), device=self.device)
            on = torch.where(there, on, torch.zeros_like(on))
            inputs = inputs.with_readings(on, None, SCALE)
        lo, hi = self.model.history(inputs)
        tl = group(ev, px, lo, self.model.history.guided(inputs, hi), self.model.sources, [T.grades(t) for t in picked], device=self.device, live=on)
        return ev, px, lo, hi, tl.hide((1, 2, 3)) if self.model.history.levels_only else tl

    def lend(self, T, picked, rng=None, lent=None):
        """The support set of the adapter: training tools that are not in the batch, by the context after their last reading (arm support_adapter).
        lent: exactly these instead, as in an episode; without any the adapter is the identity."""
        if self.model.dynamics.adapter is None:
            return
        free = [t for t in self.train if t not in picked] if lent is None else list(lent)
        if lent is None and rng is not None and len(free) > 1:
            free = sorted(rng.choice(free, int(rng.integers(1, len(free) + 1)), replace=False).tolist())
        if not free:
            self.model.dynamics.adapt(None)
            return
        ev, *_, hi, _ = self.see(T, free)
        self.model.dynamics.adapt(torch.stack([hi[a, max(len(e.ids) - 1, 0)] for a, e in enumerate(ev)]))

    def marks(self, T, picked, rng, count, anchored, shown=None):
        """shown: the events of the picked tools as the model sees them. While a reading is on its way, the state of its tool already holds it at the
        place where it was made, so no forecast starts from such a moment."""
        out = []
        for a, t in enumerate(picked):
            ok = T.supported(t)
            if shown is not None:
                ok = ok[[not waiting(shown[a], T.events[t].passes[k]) for k in ok]] if len(ok) else ok
            for k in rng.choice(ok, min(count, len(ok)), replace=False) if len(ok) else ():
                out.append(Mark(a, t, int(k), int(T.events[t].passes[k]), bool(rng.random() < anchored)))
        return out

    def filter(self, guided, particles, **more):
        how = more.pop("how", How(guided=guided))
        return self.model.filter(Settings(particles, self.arm["filter"]["threshold"], how=how, checkpoint_gradients=self.recompute == 1, **more))

    # the terms

    def terms(self, plan, T, picked, rng, noise, tau, particles, marks=None, robust=True, live=None, record=False, lent=None):
        """({name: loss}, facts). Only terms with support are there. The two estimators of L_gen are never both computed."""
        self.lend(T, picked, rng, lent)
        ev, px, lo, hi, tl = self.see(T, picked, rng if robust else None, live)
        views = self.views
        # the density of the readings trains the law of the readings and the history, never the reader (V3.1, 4.2)
        fixed = replace(tl, y=tl.y.detach()) if live is None else self.released(T, picked, views)[-1]
        silent = replace(fixed, graded=torch.zeros_like(tl.graded))
        parts, facts = {}, {}
        far = {"energy", "event"} & set(plan.terms)
        if far and marks is None:
            marks = self.marks(T, picked, rng, self.s["landmarks"], self.s["anchored"], ev)
        far = far if marks else set()
        estimator = plan.estimator or self.arm["estimator"]
        one = "gen" in plan.terms and not plan.grades and estimator == "particle" and live is None
        if far or one:
            out = self.filter(plan.guided, particles, record=record).run(replace(tl, graded=silent.graded), noise.at(task="forecast"), wanted=sorted({m.g for m in marks or ()}))
            facts["run"], facts["seen"] = sizes(out), (out, tl)
        if one:
            parts["gen"] = O.particle(out)
        elif "gen" in plan.terms and estimator == "particle":
            g = self.filter(plan.guided, particles, grades=plan.grades).run(fixed, noise.at(task="gen"))
            parts["gen"] = O.particle(g)
        elif "gen" in plan.terms:
            g = self.filter(True, particles, resample=False, how=How(self.model.proposal is not None, True, True)).run(silent, noise.at(task="gen"))
            value, facts["critic"] = O.variational(g, self.model.critic)
            parts["gen"] = value
        if far:
            parts |= self.futures(T, marks, out, tl, noise, tau, far)
        if {"resid", "rank", "align"} & set(plan.terms):
            parts |= {k: v for k, v in self.branches(T, picked, ev, px, hi).items() if k in plan.terms}
        if "ssl" in plan.terms:
            goal = fixed.y
            if live is not None:  # the readings before anything trained them: a reader that says the same of everything cannot meet this target
                first = [replace(p, z=np.where(np.isfinite(p.z), self.tools.proxies[t].z[i], np.nan)) for t, (_, p, i) in zip(picked, views)]
                goal = group(ev, first, None, None, self.model.sources, device=self.device).y
            got, facts["pretexts"] = self.pretexts(T, picked, views, tl, goal, rng)
            if got:
                parts["ssl"] = sum(self.s["pretexts"][n] * v for n, v in got.items())
        if "resolution" in plan.terms and self.model.long_step is not None and marks:
            parts["resolution"] = self.resolution(marks, out, tl, noise)
        return parts, facts

    def pretexts(self, T, picked, views, tl, goal, rng):
        """({masked, retrieval, next}, support): the three inherited self-supervised objectives (V3.1, 1.3) on the history of V4. The teacher is frozen:
        its features of a reading are the description by the frozen encoder and the calibrated numbers, undisturbed and standardised per source.

            masked      30 % of the recordings of every family, a run of passes, and in one tool of five everything of one family, are taken out of
                        the input with all that was derived from them; what the graph makes of the gap has to point to their features
            retrieval   force, tool, chip and workpiece of one pass belong together; found among all passes of the batch, without any clock
            next        the next release group from the context before it

        A term without support is left out and counted. Made-up lives have no recordings, so only `next` applies to them."""
        model, parts, tools = self.model, {}, torch.as_tensor(picked, device=self.device)
        some = tl.there.any(-1)
        if bool(some.any()):
            parts["next"] = O.next_group(model.branches.guess(tl.h_minus[some]), (goal / model.emission.scale)[some], tl.there[some], tools[torch.nonzero(some)[:, 0]])
        count = dict(next=int(some.sum()), masked=0, retrieval=0)
        if T.imagined:
            return parts, count
        ev, px = [v[0] for v in views], [v[1] for v in views]
        inputs = model.history.admitted(Inputs.of(ev, px, self.scaler, SCALE, self.device, model.dynamics.dtype))
        family = np.array(model.sources.families)
        gone = np.zeros(inputs.real.shape, bool)
        for a, e in enumerate(ev):
            gone[a, :len(e.ids)] = hidden(family[e.src], e.at, np.isfinite(px[a].z).any(1), rng)
        a, i = np.nonzero(gone)
        if len(a):
            cut = torch.as_tensor(gone, device=self.device)[..., None]
            told = torch.zeros(inputs.features.shape[-1], dtype=torch.bool, device=self.device)  # what a hidden recording would tell: all but the metadata of its delivery
            told[:12], told[[12 + k for k in CONTENT]], told[WIDTH:] = True, True, True
            drop = lambda x, which: torch.where(cut & which, torch.zeros_like(x), x)
            hi = model.history(replace(inputs, features=drop(inputs.features, told), meta=drop(inputs.meta, told[12:WIDTH])))[1]
            parts["masked"], count["masked"] = O.filled(model.branches.fill(hi[a, i]), torch.stack([self.teacher(picked[t], views[t], n) for t, n in zip(a, i)]), tools[torch.as_tensor(a, device=self.device)]), len(a)
        pairs = [(t, p, q) for t, e in enumerate(ev) for p, q in aligned(family[e.src], e.at, np.isfinite(px[t].z).any(1))]
        if len(pairs) > 1:
            plain = inputs.features.clone()
            plain[..., 12:WIDTH] = 0  # without the clock and the metadata, which would find every partner
            x = model.history.encoder.enter(plain)
            t, p, q = (torch.tensor([r[j] for r in pairs], device=self.device) for j in range(3))
            to = lambda j: torch.stack([model.branches.match[family[ev[r[0]].src[r[j]]]](x[r[0], r[j]]) for r in pairs])
            parts["retrieval"], count["retrieval"] = O.retrieved(to(1), to(2), tools[t]), len(pairs)
        return parts, count

    def teacher(self, t, view, n):
        """Standardised features [4 + D] of reading n of a view, from the undisturbed tool."""
        if self.taught is None:
            x = {}
            for u in self.train:
                e, p = self.tools.events[u], self.tools.proxies[u]
                for k in np.unique(e.src):
                    x.setdefault(int(k), []).append(np.concatenate([p.z / SCALE, p.vector], 1)[e.src == k])
            self.taught = {k: (np.nan_to_num(np.nanmean(v, 0)), np.nan_to_num(np.nanstd(v, 0)) + 1e-3) for k, v in ((k, np.concatenate(v)) for k, v in x.items())}
        p, j = self.tools.proxies[t], view[2][n]
        k = int(self.tools.events[t].src[j])
        mean, sd = self.taught.get(k, (0.0, 1.0))
        out = np.nan_to_num((np.concatenate([p.z[j] / SCALE, p.vector[j]]) - mean) / sd)
        if self.model.history.levels_only:
            out[1:] = 0  # nor is it taught what it may not read
        return torch.as_tensor(out, device=self.device)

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
        dyn, M, self.tail = self.model.dynamics, paths or self.s["paths"], {}
        x, lw, s0, ctx = self.states(T, marks, out, tl, noise, M)
        tool, f = torch.tensor([m.t for m in marks], device=self.device), lambda a: torch.as_tensor(np.asarray(a, float), device=self.device)
        weight = lambda w, u: torch.softmax(w + u.discrete - u.discrete.detach(), 1)
        parts = {}
        if "energy" in need:
            gap = np.stack([T.targets[m.t].gap[m.k] for m in marks]) / 1000
            change, ok = f(np.nan_to_num(np.stack([T.targets[m.t].change[m.k] for m in marks]))), torch.as_tensor(np.isfinite(gap), device=self.device)
            u = rollout(dyn, x, ctx, s0, f(np.where(np.isfinite(gap), gap, HORIZONS)), noise.at(use="path"), recompute=self.recompute == 1)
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
                u = rollout(dyn, y, ctx[j], s0[j], off, noise.at(use="life"), recompute=bool(self.recompute))
                parts["event"] = O.event(u.wear[..., 0], u.wear[..., 1], y.W[..., 0], self.limit, f(status)[j], tool[j], tau, weight(w, u), self.tail)
        return parts

    def branches(self, T, picked, ev, px, hi):
        """Terms of the damage and progression branches, on every reading with a level. Graded wear is a target here and never an input."""
        rows = []
        for a, (t, e, p) in enumerate(zip(picked, ev, px)):
            i = np.flatnonzero(np.isfinite(p.z[:, 0]))
            k = np.searchsorted(e.passes, e.at[i])
            view = replace(T, events=[e], proxies=[p], targets=[T.targets[t]])
            b = self.baseline if T.imagined else self.baseline.without(T.names[t])  # cross-fitted (plan, II.6 and 3.1)
            rows.append((np.full(len(i), a), i, np.full(len(i), t), p.z[i, 0], e.s[e.at[i]], residuals(view, 0, b)[i], T.targets[t].change[k, 1], np.asarray(T.wear[t])[k], b(p.z[i, 0], e.s[e.at[i]])[:, 1]))
        a, i, t, level, s, residual, later, graded, usual = (np.concatenate([r[j] for r in rows]) for j in range(9))
        if not len(a):
            return {}
        g = lambda v: torch.as_tensor(np.nan_to_num(v), device=self.device)
        tool, ok = g(t).long(), torch.as_tensor(np.isfinite(residual), device=self.device)
        damage, change = self.model.branches(hi[g(a).long(), g(i).long()], g(level), g(s))
        rate = change[:, 1].double() * O.CHANGE[1] + g(usual)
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
        coarse = self.model.long_step(dyn, x, ctx, torch.full((len(marks), 1), d, dtype=torch.float64, device=self.device), noise.at(use="coarse"), s0)
        return O.discrepancy(coarse, (u.end.W[..., 0], u.end.z, u.end.m), (90.0, 110.0, 130.0), dyn.scales)

    # the proposal

    def cross_entropy(self, out, tl, noise, keep=32, learned=True):
        """-E log q over weighted particles: the start given the first readings, then every step before a reading. Nothing but the proposal gets a
        gradient. keep: equal draws per row that stand for the weighted particles. learned: False puts the transition in the place of q, for the
        same draws, so that the difference is what the proposal knows of the posterior (audit)."""
        q, prior = self.model.proposal, self.model.dynamics.prior
        total, n = torch.zeros((), dtype=torch.float64, device=self.device), 0
        seen = tl.h_plus if self.model.history.other is not None or tl.h_plus is None else tl.h_plus.detach()  # a history of its own belongs to the proposal
        x0, k0 = out.start
        for row, (ancestor, logw) in out.first.items():
            i = ancestor[systematic(logw[None], noise.at(first=row).uniform((1, 1)), keep)[0]]
            with torch.no_grad():
                ctx = self.model.dynamics.context(tl.C[row:row + 1, 0].to(self.model.dynamics.dtype))
            x, k = x0[row:row + 1, i].detach(), k0[row:row + 1, i]
            ll = q.start.log_prob(x, k, prior, tl.first[row:row + 1].detach(), ctx) if learned else prior.log_prob(x, *prior.location(ctx)) + of(prior.regime(ctx)[:, None].expand(*k.shape, -1), k)
            total, n = total - ll.mean(), n + 1
        if out.records:  # all steps at once: the same draws and the same density as one after the other, in one call of the flow instead of a hundred
            rows = [torch.nonzero(r["use"])[:, 0] for r in out.records]
            every = lambda f: torch.cat([f(r, u) for r, u in zip(out.records, rows)])
            i = systematic(every(lambda r, u: r["logw"][u]), torch.cat([noise.at(record=j).uniform((len(u), 1)) for j, u in enumerate(rows)]), keep)
            one = lambda name: (lambda v: torch.gather(v, 1, i.reshape(*i.shape, *[1] * (v.dim() - 2)).expand(*i.shape, *v.shape[2:])))(every(lambda r, u: r[name][u]))
            ll = q.path.log_prob(one("xi"), one("k"), one("b"), one("log_k"), every(lambda r, u: seen[u, r["position"]]), every(lambda r, u: r["meta"][u])) if learned else log_normal(one("xi")) + of(one("log_k"), one("k"))
            total, n = total - ll.mean(1).sum(), n + len(i)
        return total / max(n, 1)

    def lesson(self, T, picked, noise, rng=None):
        """Cross-entropy on the tools of one update, against a reference that proposes from the transition."""
        with torch.no_grad():
            self.lend(T, picked)
            *_, tl = self.see(T, picked, rng)
            tl = replace(tl, graded=torch.zeros_like(tl.graded))
            out = self.filter(False, self.s["reference_particles"], record=True).run(tl, noise)
        if self.model.history.other is not None:  # the same views once more, for the network that only the proposal reads: it learns here, with it
            tl = self.released(T, picked, self.views)[-1]
        return self.cross_entropy(out, tl, noise.at(task="lesson"))

    # cross-tool episodes

    def episode(self, T, picked, rng, noise):
        """(trajectory loss on one tool after the calibration was fitted to others, its first-order gradients). The queries of the episode are of a
        tool that the calibration did not see, and the support adapter, where the arm has one, reads the same support tools and no other (II.6). The
        parameters are back to the last bit when this returns."""
        t = self.s["cross_tool"]
        p = dict(self.model.named_parameters())
        inner = [p[n] for n in CALIBRATION if n in p and p[n].requires_grad]
        if not inner or len(picked) < 2:
            return None
        order = [int(v) for v in rng.permutation(picked)]
        asked, support = order[:1], sorted(order[1:1 + t["support"]])
        before, outer = [v.detach().clone() for v in inner], [v for v in p.values() if v.requires_grad]
        try:
            for j in range(t["steps"]):
                parts, _ = self.terms(Plan(True, False, ("gen",)), T, support, rng, noise.at(inner=j), None, t["particles"], robust=False, lent=())
                with torch.no_grad():
                    for v, g in zip(inner, torch.autograd.grad(parts["gen"], inner, allow_unused=True)):
                        if g is not None:
                            v.data.sub_(t["lr"] * g.clamp(-1, 1))
            parts, _ = self.terms(Plan(False, self.model.proposal is not None, ("energy",)), T, asked, rng, noise.at(asked=True), None, t["particles"], robust=False, lent=support)
            if "energy" not in parts:
                return None
            return parts["energy"].detach(), dict(zip((id(v) for v in outer), torch.autograd.grad(parts["energy"], outer, allow_unused=True)))
        finally:
            for v, b in zip(inner, before):
                v.data.copy_(b)

    # stages

    def groups(self, parts, lr):
        """Parameter groups of the stage: new blocks, and the few numbers with a unit. No weight decay on the latter: they have declared priors."""
        s, w = self.s, self.arm["losses"]["weights"]
        idle = tuple(k + "." for k, terms in OWN.items() if not any(w[t] for t in terms)) + (("branches.fill.", "branches.match.") if self.stage == "synthetic" else ("proposal.path.tilt.",) if self.stage == "proposal" and self.arm["estimator"] == "particle" else ())
        # made-up lives have no recordings, and the cross-entropy of the proposal says nothing about the increment, whose tilt learns from the bound
        part = lambda n: "proposal" if n.startswith("history.other.") else n.split(".")[0]  # another guide is read by the proposal alone
        named = [(n, p) for n, p in self.model.named_parameters() if part(n) in parts and n in self.trainable and not n.startswith(idle)]
        use = {n for n, _ in named}
        units = [p for n, p in named if n in PHYSICAL]
        rest = [p for n, p in named if n not in PHYSICAL]
        for n, p in self.model.named_parameters():
            p.requires_grad_(n in use)
        return [g for g in (dict(params=rest, lr=lr, top=lr, weight_decay=s["weight_decay"]), dict(params=units, lr=s["lr_physical"], top=s["lr_physical"], weight_decay=0.0)) if g["params"]]

    def penalty(self):
        return (self.model.emission.penalty(self.s["shrinkage"], self.s["priors"]) + self.model.dynamics.penalty(self.s["shrinkage"])) / self.readings

    def drawn(self, stage, train, k, stream=40):
        """(random numbers, tools) of batch k of a stage."""
        rng = np.random.default_rng([self.seed, stream + STAGES.index(stage), k])
        torch.manual_seed(int(rng.integers(2 ** 31)))  # dropout of the history
        return rng, sorted(rng.choice(train, min(self.s["tools"], len(train)), replace=False).tolist())

    def scheduled(self, stage, plan, T, picked, rng, noise, epoch, epochs):
        """The terms at the temperature and the number of particles of this epoch: 32 paths of the posterior until the joint stage, where they grow to 128."""
        s = self.s
        first, last, ended = s["particles"]["first"], s["particles"]["last"], stage == "final"  # which goes on where the joint stage ended
        tau = O.temperature(epoch + ended * s["temperature"]["epochs"], **s["temperature"])
        P = last if ended else first * 2 ** min(int(3 * epoch / max(epochs, 1)), round(math.log2(last / first))) if stage == "joint" else first
        record = stage in ("joint", "final") and self.arm["estimator"] == "particle" and self.model.proposal is not None
        return self.terms(plan, T, picked, rng, noise, tau, P, record=record)

    def episodic(self, stage, k):
        return stage in ("joint", "final") and self.arm["losses"]["weights"]["cross_tool"] and k % self.s["cross_tool"]["every"] == 0

    def magnitudes(self, stage, plan, epochs, train, batches=None):
        """{term: mean absolute size over fixed batches of the training tools before the first update of the stage, at least `floor`}: what the term is
        divided by from then on (plan, 4.2). The batches are not those of the updates. A term without support in all of them gets the size of its
        first value later."""
        found, count, T = {}, batches or self.s["reference_batches"], self.lives(stage, 0)
        for j in range(count):
            rng, picked = self.drawn(stage, train, j, 60)
            noise = self.noise(stage, reference=j)
            try:
                with torch.no_grad():
                    parts, _ = self.scheduled(stage, plan, T, picked, rng, noise, 0, epochs)
                got = self.episode(T, picked, rng, noise.at(episode=True)) if self.episodic(stage, j) else None
            except NumericsError as e:
                self.log(f"{stage}, reference batch {j} left out: {e}")
                continue
            for n, v in (parts | (dict(cross_tool=got[0]) if got is not None else {})).items():
                if math.isfinite(float(v)):
                    found.setdefault(n, []).append(abs(float(v)))
        return {n: max(float(np.mean(v)), self.s["floor"]) for n, v in found.items()}

    def update(self, stage, plan, opt, k, epoch, epochs, train, reference, watch=None):
        """One optimiser step. reference: what every term is divided by (magnitudes). Returns the raw terms, or None where nothing finite came out. watch:
        called with every term that is differentiated and the total before the backward pass, and with the gradients of the cross-tool episode after it,
        for the audit."""
        s, w = self.s, self.arm["losses"]["weights"]
        rng, picked = self.drawn(stage, train, k)
        T, noise = self.lives(stage, epoch), self.noise(stage, update=k)
        size = lambda n, v: reference.setdefault(n, max(abs(float(v.detach())), s["floor"])) if s["normalise"] else 1.0
        body = [p for g in opt.param_groups for p in g["params"]]
        opt.zero_grad(set_to_none=True)
        self.tail = {}
        try:
            parts, facts = self.scheduled(stage, plan, T, picked, rng, noise, epoch, epochs)
            loss, extra = sum(w[n] * v / size(n, v) for n, v in parts.items() if w[n]) + self.penalty(), {}
            if "critic" in facts and facts["critic"].requires_grad:
                extra["critic"] = facts["critic"]  # reaches the baseline alone
            if stage == "proposal" and self.model.proposal is not None:
                extra["proposal"] = self.lesson(T, picked, noise, rng)
            elif "seen" in facts and facts["seen"][0].records:
                extra["proposal"] = self.cross_entropy(*facts["seen"], noise.at(task="lesson"))  # with fixed draws the proposal has no other gradient
            loss = loss + sum(extra.values())
            if watch is not None:
                watch({n: v for n, v in parts.items() if w[n]} | extra, loss)
            if not bool(torch.isfinite(loss)):
                raise NumericsError("the loss is not finite")
            loss.backward()
            tail = self.tail  # of the update itself, not of the episode below
            if self.episodic(stage, k):
                got = self.episode(T, picked, rng, noise.at(episode=True))
                if got is not None:
                    if watch is not None:
                        watch(got[1], None)
                    parts["cross_tool"] = got[0]
                    f = w["cross_tool"] * s["cross_tool"]["every"] / size("cross_tool", got[0])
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
        return {n: round(float(v.detach()), 4) for n, v in (parts | extra).items()} | dict(gradient=round(norm, 4)) | tail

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
        return {n: float(v) for n, v in parts.items()} | sizes(out) | self.tail

    def run(self, stage, train, held=(), epochs=None, part=None):
        """Train one stage on `train`. held: tools that choose the epoch. epochs: exactly so many instead. part: claims.Part, where the unfinished
        stage is kept; every update has its own random numbers, so a stage that goes on from there gives what an uninterrupted one gives.
        Returns the report; the model is left at the chosen epoch, which is never one before the warm-up is over: a stage that is not trained is not
        part of the model any more. The report says where its start had the better score."""
        s, how, self.train = self.s, self.s["stages"][stage], list(train)
        self.readings, self.taught = sum(len(self.tools.events[t].ids) for t in train), None
        most, self.stage = how["epochs"], stage
        plan = PLANS[stage]
        if most == 0 or epochs == 0:
            return dict(stage=stage, epochs=0, history=[], watch=[])
        opt = torch.optim.AdamW(self.groups(plan.parts, how["lr"]))
        least = max(1, min(s["warmup"], round(0.1 * most)))
        warm = least * s["updates"]
        history, watch, reference, kept, best = [], [], {}, None, math.inf
        guided = stage in ("proposal", "joint", "final") and self.model.proposal is not None

        def look():
            seen = self.validate(held, guided)
            if stage == "proposal" and guided:  # reported beside the trajectory score, which chooses the epoch of every stage
                self.model.eval()
                with torch.no_grad():
                    seen["proposal"] = float(self.lesson(self.tools, list(held), self.noise("watch")))
                self.model.train()
            return seen
        self.model.train()
        first, last = 0, most if epochs is None else epochs
        old = part.load() if part is not None else None
        if old is not None:
            self.whole.load_state_dict(old["model"])
            opt.load_state_dict(old["optimizer"])
            first, history, watch, reference, kept, best, self.skipped = (old[k] for k in ("epoch", "history", "watch", "reference", "kept", "best", "skipped"))
            self.log(f"{stage} goes on after epoch {first}")
        else:
            reference = self.magnitudes(stage, plan, most, train) if s["normalise"] else {}
        for epoch in range(first, last + 1):
            if len(held) and len(watch) <= epoch:
                watch.append(look())
                if not math.isfinite(watch[-1]["energy"]):
                    raise NumericsError(f"{stage}: nonfinite held-out score at epoch {epoch}")
                if epoch >= least and watch[-1]["energy"] < best:
                    best, kept = watch[-1]["energy"], (epoch, {k: v.detach().cpu().clone() for k, v in self.whole.state_dict().items()})
                if kept is not None and epoch - kept[0] >= s["patience"]:
                    break
            if epoch == last:
                break
            for k in range(epoch * s["updates"], (epoch + 1) * s["updates"]):
                for g in opt.param_groups:
                    g["lr"] = g["top"] * rate_at(k, warm, most * s["updates"])
                got = self.update(stage, plan, opt, k, epoch, most, train, reference)
                if got is not None:
                    history.append(got)
            self.log(f"{stage} epoch {epoch + 1}: {history[-1] if history else None}{' held out ' + str(round(watch[-1]['energy'], 4)) if watch else ''}")
            if part is not None:
                part.keep(lambda e=epoch + 1: dict(model=self.whole.state_dict(), optimizer=opt.state_dict(), epoch=e, history=history, watch=watch, reference=reference, kept=kept, best=best, skipped=self.skipped))
        if last and not history:
            raise NumericsError(f"{stage}: no finite optimizer update completed")
        if kept is not None:
            self.whole.load_state_dict(kept[1])
        self.whole.requires_grad_(False)
        self.model.eval()
        w = self.arm["losses"]["weights"]
        return dict(stage=stage, epochs=kept[0] if kept else epochs if epochs is not None else most, least=least, most=most, better_at_start=bool(kept and watch[0]["energy"] <= best),
                    history=history, watch=watch, reference=reference, coefficients={n: w[n] / v for n, v in reference.items() if w[n]}, support={n: sum(n in h for h in history) for n in reference}, skipped=self.skipped)


def held_out(T, monitor, seed):
    """Training tools that choose the number of epochs: one of the parts that the cross-fitting of the encoders uses too, so that both stand on the same
    fits without them."""
    from ..train import groups_of
    if not monitor or T <= 2:
        return []
    parts = [g for g in groups_of(T, min(monitor, T - 2))]
    return parts[int(np.random.default_rng([seed, 11]).integers(len(parts)))]


def key_of(settings, stage):
    """The settings that a stage depends on beside the stage before it, so that arms share what they have in common."""
    s, late = settings["losses"], ("cross_tool", "resolution")
    own = dict(model=settings["model"], history=settings["history"], emission=settings["emission"],
               losses={k: v for k, v in s.items() if k not in ("stages", "cross_tool", "rival", "adapters", "lr_adapter", "lr_native")} | dict(weights={k: v for k, v in s["weights"].items() if k not in late}, stage=s["stages"][stage]))
    if stage in ("proposal", "joint", "final"):
        own |= dict(posterior=settings["posterior"], filter=settings["filter"], estimator=settings["estimator"])
    if stage in ("joint", "final"):
        own |= dict(cross_tool=s["cross_tool"], late={k: s["weights"][k] for k in late})
    return digest(own)


def fit(rounds, settings, seed, get, log=print, order=STAGES[:4], epochs=None, **about):
    """All stages, round by round: a round with tools left out finds the numbers of epochs, one without uses exactly these.

    rounds: Round. epochs: known numbers of epochs per stage, where no round looks for them. get(name, key parts, make): (content, digest) from the
    stage store. Returns ({round: (model, digest of its last stage)}, report)."""
    report, epochs, out = dict(held=[r.tools.names[t] for r in rounds for t in r.left]), dict(epochs or {}), {}
    for r in rounds:
        model, last = r.make(), digest([r.key, r.train, r.left])
        trainer = Trainer(model, r.tools, settings, seed, log=lambda m, n=r.name: log(f"{n}: {m}"), **r.about, **about)
        for stage in order:
            parts = BODY if stage in ("synthetic", "observation") else model.PARTS  # what later stages own is not part of an earlier result

            def work(part=None, stage=stage):
                got = trainer.run(stage, r.train, r.left, None if r.left else epochs.get(stage), part)
                return dict(state={k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k.split(".")[0] in parts}, report=got)
            stored, last = get(f"v4-{stage}", [last, seed, key_of(settings, stage), None if r.left else epochs.get(stage)], work)
            lost = model.load_state_dict(stored["state"], strict=False)
            if lost.unexpected_keys or any(k.split(".")[0] in parts for k in lost.missing_keys):
                raise ContractError(f"the stored stage {stage} belongs to another model")
            got = stored["report"]
            if r.left:
                epochs[stage] = got["epochs"]
            report[f"{r.name}/{stage}"] = got
        out[r.name] = model.requires_grad_(False).eval(), last
    report["epochs"], report["unsupported"] = epochs, trainer.unsupported
    return out, report
