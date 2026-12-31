"""Proof that every neural part of an arm learns and matters (V4, III.1).

    1. every loss alone: the gradient of each term against each trainable tensor, before the common backward pass
    2. one step of the optimiser: which tensors moved, and that none of the others did. A step that only decays weights is not counted as learning
    3. the forecast distribution before and after, and with one module at a time disturbed and then restored to the last bit
    4. the same distribution from the stored numbers in a new process
    5. nothing flows where it must not: a forecast has no gradient from a reading that is released after it, the density of the readings none
       into the readings themselves
    6. what the proposal is worth: effective sample size and spread of the log normaliser over independent runs, and its density at draws of a
       reference posterior, all against the transition
    7. which arm of the job list was trained again without the part (REMOVED). That comparison is made by the scores, not here
    8. steps 1 to 5 once more for the joint stage of the model from the round that left tools out, read on just these tools: nothing in it has seen them

What may learn is what the design of the arm says, taken from a new model: a number that the arm fixes stays fixed in the audit as in the training, and
the fitted model has to hold it at its first value. The end-to-end arm is audited twice, once as the model that forecasts and once as the copy that
tuned the encoders, with their heads, low-rank maps and native blocks (stages `joint` and `final`). A rival is audited in its own stages, by the very
update that trains it and on its real lessons.

Dropout is off and every comparison repeats the same random numbers. A module that no term reaches is `dormant` and fails the audit, unless the
table of expected zeros below says why. A gradient that is not finite fails it always. The result is gradient_audit.parquet (one line per stage,
module and loss) and audit.json.
"""

import copy
import dataclasses
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from p14_common.contracts import ContractError

from ..process import Noise
from . import objectives as O
from .bounds import watching
from .filter import sizes
from .history import Released
from .model import FitRegistry, build_model, content, restore
from .paths import draws, rollout
from .state import Scales
from .tools import Errors
from .training import OWN, PLANS, STAGES, Mark, Trainer, Plan

HELD = "the draws of the proposal are held fixed under the particle estimator; its lesson is the cross-entropy"
REACH = ("history", "branches", "dynamics", "emission", "proposal", "critic", "long_step")
EXPECTED = {  # (loss, first part of the module) -> why no gradient is right
    **{("critic", p): "the squared error of the baseline reaches the baseline alone" for p in REACH if p != "critic"},
    **{(n, "critic"): "fits its own squared error" for n in (*O.COMPONENTS, "proposal")},
    **{(n, "long_step"): "only the resolution term trains the long step" for n in (*O.COMPONENTS, "proposal") if n != "resolution"},
    **{(n, "proposal"): HELD for n in ("energy", "event", "resolution", "cross_tool")},
    **{(n, "branches"): "reads the history, not the branches" for n in ("gen", "energy", "event", "resolution", "cross_tool")},
    **{(n, "proposal"): "a target of the history branches" for n in ("resid", "rank", "align", "ssl")},
    **{(n, p): "a target of the history branches" for n in ("resid", "rank", "align", "ssl") for p in ("dynamics", "emission")},
    **{("proposal", p): "cross-entropy trains the proposal alone" for p in ("history", "branches", "dynamics", "emission")},
    **{("resolution", p): "the states are drawn from the filter without gradient" for p in ("history", "emission")},
    **{("resolution", f"dynamics.{p}"): "the long step stands in for this part, and the short steps are its target, which is held fixed" for p in ("drift", "spread", "generator", "memory", "increment", "adapter", "prior")},
    **{(n, f"branches.{p}"): "another branch of the history: it has its own loss" for own, ps in ((("align",), ("damage",)), (("resid", "rank"), ("progression", "change")), (("ssl",), ("guess", "fill", "match")))
       for p in ps for n in ("resid", "rank", "align", "ssl") if n not in own},
    **{(n, "history.other"): "context of the proposal alone, which is not used in this stage or whose draws are held" for n in ("gen", "energy", "event", "cross_tool", "resid", "rank", "align", "ssl")},
    ("cross_tool", "dynamics.prior"): "the tool that is asked was resampled before the marks, which ends the gradient through the weights"}


ENCODERS = ("encoder", "tails")  # first part of the modules in front of the readings: heads of the reader, low-rank maps and native blocks
CLOSED = dict(gen="the density of the readings may not train what makes them: it is highest when all readings are the same", proposal="cross-entropy trains the proposal alone",
              critic="the squared error of the baseline reaches the baseline alone", resolution="the states are drawn from the filter without gradient", cross_tool="the cross-tool episode differentiates the model alone")
READINGS = 1e-3  # um by which a reading may differ in a new process: networks of single precision, about a thousandth of the reading error


REMOVED = {  # module -> arm that is trained without it, or with a plain part in its place; the first word of the text says which arm it is compared with
    "history.encoder": ("no_graph", "a43"), "history.other": ("a43", "cde_guide and grud_guide"), "dynamics.regime": ("one_regime", "a43"), "dynamics.spread": ("constant_diffusion", "a43"), "dynamics.memory": ("no_memory", "a43"),
    "dynamics.rate": ("rate_experts", "a43"), "dynamics.intensity": ("a43_continuous", "a43"), "dynamics.generator": ("one_regime", "a43"), "dynamics.adapter": ("a43", "support_adapter"),
    "dynamics.prior": ("no_individual", "a43"), "emission.net": ("gaussian_observation", "a43"), "emission.load": ("no_lasting_error", "a43"),
    **{f"emission.{n}": ("zero_calibration", "a43") for n in ("slope", "shift", "log_width", "trend")},
    **{f"branches.{n}": ("no_branches", "a43") for n in ("damage", "progression", "change")}, **{f"branches.{n}": ("no_ssl", "a43") for n in ("guess", "fill", "match")},
    "proposal.start": ("baseline_posterior", "particle_training"), "proposal.path": ("baseline_posterior", "particle_training"), "critic.net": ("particle_training", "a43"), "long_step.net": ("a43", "long_step")}


def module_of(name):
    """history.encoder, dynamics.drift, emission.slope, ...; encoder.level, tails.tool_photo.maps and tails.tool_photo.native of the end-to-end arm."""
    p = name.removeprefix("model.").split(".")
    if p[0] == "tails":
        return f"tails.{p[1]}.{'maps' if p[-1] in ('up', 'down') else 'native'}"
    return ".".join(p[:2])


def by_module(whole):
    out = {}
    for n, p in whole.named_parameters():
        out.setdefault(module_of(n), []).append((n, p))
    return out


def designed(trainer):
    """Names, in trainer.whole, of all numbers that may learn in some stage."""
    if trainer.whole is trainer.model:
        return set(trainer.trainable)
    from .end_to_end import FROZEN
    closed = tuple(f"encoder.{n}" for n in FROZEN)
    return {"model." + n for n in trainer.trainable} | {n for n, _ in trainer.whole.named_parameters() if n.startswith(("encoder.", "tails.")) and not n.startswith(closed)}


# the fixed fixture of an arm

SIZES = (256, 128)  # particles and paths of the probe


@torch.no_grad()
def probe(model, tl, states=False, seed=5):
    """{name: tensor} that describes the forecast distribution on fixed groups `tl` with fixed random numbers. The proposal enters through the
    weights and the diagnostics, the law through everything. states: return the draws of the present state and the context too."""
    dyn, particles, paths = model.dynamics, *SIZES
    noise = Noise(seed, tl.s.device, stage="v4-audit")
    out = model.final(particles).run(tl, noise)
    x, lw = replace(out.last.x, bias=None), out.last.logw
    y, _ = draws(x, lw, paths, noise.at(use="pick"))
    s, ctx = tl.s[:, -1:], dyn.context(tl.C[:, -1].to(dyn.dtype))
    u = rollout(dyn, y, ctx, s, [0.2, 0.4, 0.8, 1.6], noise.at(use="path"), (110.0,))
    q = torch.linspace(0.05, 0.95, 19, dtype=torch.float64, device=tl.s.device)
    level = torch.quantile(torch.cat([y.W, u.wear], -1), q, dim=1).permute(1, 2, 0)  # [N, 5, 19]
    got = dict(wear=level, crossing=torch.isfinite(u.high[0]).double().mean(1), log_z=out.log_z, ess=torch.stack(out.ess).mean(0))
    return (got, y, ctx) if states else got


def regimes(dyn, x, ctx):
    """Per regime: share of the belief, and the mean wear rate (um/ks) that the same states would have in it. The labels of two fits need not agree, so tables
    over fits go by the order of the rates (V4, II.3: permutation of the labels)."""
    return [dict(share=float((x.k == j).double().mean()), rate=float(dyn.speed(dyn.heads(replace(x, k=torch.full_like(x.k, j)), ctx)).mean())) for j in range(dyn.design.regimes)]


def whole_probe(trainer, T, picked):
    """The probe from raw readings on, so that the history takes part, and the outputs of the branches."""
    model = trainer.model
    model.eval()
    with torch.no_grad():
        trainer.lend(T, picked)
        ev, px, _, hi, tl = trainer.see(T, picked)
        tl = replace(tl, graded=torch.zeros_like(tl.graded))
        out, x, ctx = probe(model, tl, states=True)
        if trainer.whole is not model:
            out["readings"] = torch.as_tensor(np.nan_to_num(np.concatenate([p.z for p in px])))
        damage, change = model.branches(hi, torch.full(hi.shape[:2], 60.0, dtype=torch.float64, device=hi.device), torch.full(hi.shape[:2], 1.0, dtype=torch.float64, device=hi.device))
        out |= dict(damage=damage, change=change, next=model.branches.guess(tl.h_minus), fill=model.branches.fill(hi), match=torch.cat([m(hi) for m in model.branches.match], -1))
        if model.long_step is not None:
            out["long"] = model.long_step(model.dynamics, x, ctx, torch.full((len(x.W), 1), 0.4, dtype=torch.float64, device=hi.device), Noise(7, hi.device, stage="v4-audit-long"), tl.s[:, -1:])[0]
        if model.critic is not None:
            out["critic"] = model.critic(model.dynamics.features(x, ctx))
    return out


def distance(a, b):
    """{quantity: relative root mean square change}."""
    return {k: float(torch.sqrt(((a[k].double() - b[k].double()) ** 2).mean()) / torch.sqrt((a[k].double() ** 2).mean()).clamp_min(1e-12)) for k in a}


def same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


# 1 and 2

def reason(loss, module, arm):
    if module.startswith(ENCODERS):
        return CLOSED.get(loss)
    if loss == "gen" and module.startswith("proposal") and arm["estimator"] == "particle":
        return HELD
    return EXPECTED.get((loss, module)) or EXPECTED.get((loss, module.split(".")[0]))


def gradients(losses, whole, optimizer, stage, about, allowed, why):
    """One line per loss and module, and {tensor: sum of its gradient norms}. losses: {name: scalar with its graph, or {id of a parameter: gradient}}.
    allowed: names that the design lets learn. why(loss, module): the reason for a zero."""
    member, rows, reached = {id(p) for g in optimizer.param_groups for p in g["params"]}, [], {}
    modules = by_module(whole)
    trainable = [(n, p) for ps in modules.values() for n, p in ps if p.requires_grad]
    for name, value in losses.items():
        if isinstance(value, dict):
            of = {n: value.get(id(p)) for n, p in trainable}
        else:
            got = torch.autograd.grad(value, [p for _, p in trainable], retain_graph=True, allow_unused=True) if value.requires_grad else [None] * len(trainable)
            of = {n: g for (n, _), g in zip(trainable, got)}
        size = {n: 0.0 if g is None else float(torch.nan_to_num(g.double(), posinf=1e30, neginf=-1e30).norm()) for n, g in of.items()}
        if name != "total":
            reached |= {n: reached.get(n, 0.0) + v for n, v in size.items()}
        for m, ps in modules.items():
            live = [(n, p) for n, p in ps if p.requires_grad]
            g = [of[n] for n, _ in live if of[n] is not None]
            count, finite = sum(v.numel() for v in g), sum(int(torch.isfinite(v).sum()) for v in g)
            norm = math.sqrt(sum(size[n] ** 2 for n, _ in live))
            idle = "not trained in this stage" if any(n in allowed for n, _ in ps) else "fixed by the design of the arm"
            rows.append(dict(about, stage=stage, module=m, loss=name, trainable=bool(live), parameters=sum(p.numel() for _, p in live), frozen=sum(p.numel() for _, p in ps if not p.requires_grad),
                             in_optimizer=all(id(p) in member for _, p in live) if live else False, tensors=len(live), missing=sum(of[n] is None for n, _ in live), zero=sum(of[n] is not None and size[n] == 0 for n, _ in live),
                             finite_fraction=finite / count if count else None, gradient_norm=norm, reason=None if norm > 0 else idle if not live else why(name, m)))
    return rows, reached


def compared(before, whole, optimizer, lines, reached, allowed, updated=True):
    """What one update did to every tensor; writes the relative update into the lines. updated: False where the update was left out."""
    member = {id(p) for g in optimizer.param_groups for p in g["params"]}
    moved, decayed = {}, {}
    for n, p in whole.named_parameters():
        d = float((p.detach() - before[n]).double().norm()) / max(float(before[n].double().norm()), 1e-12)
        if d > 0 and (p.grad is None or not bool(p.grad.any())):
            decayed[n] = d  # moved by weight decay alone, which is not learning
        moved.setdefault(module_of(n), []).append((n, d, id(p) in member))
    for r in lines:
        r["relative_update"] = max((d for n, d, _ in moved[r["module"]] if n not in decayed), default=0.0)
    on = {n for v in moved.values() for n, _, m in v if m}
    return dict(frozen_moved=[n for v in moved.values() for n, d, m in v if d > 0 and not m], only_decayed=sorted(decayed), silent=sorted(n for n, v in reached.items() if v == 0), member=on, not_allowed=sorted(on - allowed), updated=updated)


def step(trainer, stage, seed, train, number=0):
    """One update of a stage from the present parameters on the tools `train`. Returns (lines, facts)."""
    plan, trainer.stage, whole, allowed = PLANS[stage], stage, trainer.whole, designed(trainer)
    trainer.train = list(train)
    optimizer = torch.optim.AdamW(trainer.groups(plan.parts, trainer.s["stages"][stage]["lr"]))
    most = trainer.s["stages"][stage]["epochs"]
    before, lines, reached = {n: p.detach().clone() for n, p in whole.named_parameters()}, [], {}

    def watch(parts, total):
        got, norms = gradients(parts | dict(total=total) if total is not None else dict(cross_tool=parts), whole, optimizer, stage, dict(seed=seed, step=number), allowed, lambda n, m: reason(n, m, trainer.arm))
        lines.extend(got)
        reached.update({n: reached.get(n, 0.0) + v for n, v in norms.items()})
    reference = trainer.magnitudes(stage, plan, most, trainer.train, 1) if trainer.s["normalise"] else {}
    done = trainer.update(stage, plan, optimizer, number, 0, most, trainer.train, reference, watch)
    return lines, compared(before, whole, optimizer, lines, reached, allowed, done is not None)


def audited_step(trainer, stage, seed, start, base, look):
    """The step of one stage. Where encoders learn, few readings of a batch carry a gradient, so a part may get none by chance: up to five batches are
    taken, each from the same weights. What is wrong in any batch is wrong. Only that a part gets nothing has to hold in all of them, and a part that
    got a gradient and stayed where it was is wrong at once."""
    rows, findings, member, seen, idle = [], {}, set(), {}, dict(dormant=[], not_moved=[])
    silent, decay, change = None, set(), {}
    reader = getattr(trainer, "objective", None)
    old_settings = reader.s if reader is not None else None
    try:
        for index in range(5 if reader is not None else 1):
            trainer.whole.load_state_dict(start)
            if index:
                # Cover sparse numeric clauses at more landmarks with the ordinary gradient path.
                reader.s = dict(old_settings, live=max(old_settings["live"], 32))
            batch, facts = step(trainer, stage, seed, trainer.train, index)
            effect = distance(base, look())
            if not index:
                change = effect
            member |= facts["member"]
            silent = set(facts["silent"]) if silent is None else silent.intersection(facts["silent"])
            decay.update(facts["only_decayed"])
            pushed = {r["module"] for r in batch if r["loss"] == "total" and r["gradient_norm"] > 0}
            for key, failures in judged(batch, facts).items():
                if key in idle:
                    idle[key].append(set(failures))
                    findings.setdefault(key, set()).update(pushed.intersection(failures))
                elif key != "zero_without_reason":
                    findings.setdefault(key, set()).update(failures)
            for row in batch:
                pair = (row["module"], row["loss"])
                if row["gradient_norm"] > 0:
                    seen.setdefault(pair, index)
                rows.append(dict(row, output_change_of_step=max(effect.values())))
            absent = {(r["module"], r["loss"]) for r in rows if r["trainable"] and r["gradient_norm"] == 0 and r["reason"] is None} - seen.keys()
            if not absent:
                break
    finally:
        if reader is not None:
            reader.s = old_settings
    for row in rows:
        key = (row["module"], row["loss"])
        if row["gradient_norm"] == 0 and row["reason"] is None and key in seen:
            row["reason"] = f"zero on this batch, positive gradient measured on step {seen[key]}"
    for key, batches in idle.items():
        findings[key] |= set.intersection(*batches)
    findings["zero_without_reason"] = {f"{m} under {loss}" for m, loss in absent}
    result = {k: sorted(v) for k, v in findings.items()}
    detail = dict(result, losses=sorted({r["loss"] for r in rows}), change=change, silent_tensors=sorted(silent), only_decayed=sorted(decay))
    return rows, member, result, detail


def judged(got, facts):
    """{finding: what} of one stage. Every list has to be empty."""
    total = {r["module"]: r for r in got if r["loss"] == "total" and r["trainable"]}
    alone = {m: [r for r in got if r["module"] == m and r["loss"] != "total"] for m in total}
    under = lambda rows: sorted({f"{r['module']} under {r['loss']}" for r in rows})
    return dict(dormant=[m for m, r in alone.items() if not any(x["gradient_norm"] > 0 for x in r)], not_moved=[m for m, r in total.items() if r["relative_update"] == 0],
                not_finite=under(r for r in got if r["finite_fraction"] is not None and r["finite_fraction"] < 1), update_left_out=[] if facts["updated"] else ["its loss or gradient is not finite"], moved_although_frozen=facts["frozen_moved"],
                trained_although_fixed_by_the_arm=facts["not_allowed"], missing_in_optimizer=[m for m, r in total.items() if not r["in_optimizer"]],
                zero_without_reason=under(r for r in got if r["trainable"] and r["gradient_norm"] == 0 and r["reason"] is None),
                reaches_what_is_closed_to_it=under(r for r in got if r["trainable"] and r["module"].startswith(ENCODERS) and r["loss"] in CLOSED and r["gradient_norm"] > 0))


def disturbed_each(whole, look, base, chosen=None, unused=None):
    """({module: change of the output when it alone is disturbed}, problems). look: () -> outputs. chosen: modules, all if None. unused: {module: why it
    has no effect}. Every module is put back to the last bit."""
    out, problems = {}, []
    for n, (m, ps) in enumerate(by_module(whole).items()):
        if chosen is not None and m not in chosen or m in (unused or {}):
            continue
        g = torch.Generator().manual_seed(1000 + n)
        with torch.no_grad():
            kept = [p.detach().clone() for _, p in ps]
            for _, p in ps:
                p.add_(0.1 * (p.double().pow(2).mean().sqrt() + 1e-3).to(p.dtype) * torch.randn(p.shape, generator=g, dtype=p.dtype).to(p.device))
            out[m] = distance(base, look())
            for (_, p), v in zip(ps, kept):
                p.copy_(v)
        if max(out[m].values()) == 0:
            problems.append(f"{m} can be disturbed without any effect")
    if not same(base, look()):
        problems.append("the parameters were not restored exactly")
    return out, problems


# 5

def withheld(trainer, T, picked, k_share=0.5):
    """Largest gradient of forecasts from one moment on with respect to readings that reach the forecaster after it, and with respect to earlier ones."""
    device = trainer.device
    live = [torch.as_tensor(np.nan_to_num(T.proxies[t].z), device=device).requires_grad_(True) for t in picked]
    marks = []
    for a, t in enumerate(picked):
        ok = T.supported(t)
        k = int(ok[int(k_share * (len(ok) - 1))])
        marks.append(Mark(a, t, k, int(T.events[t].passes[k]), False))
    terms = lambda *a: Trainer.terms(trainer, *a)[0]  # with these readings, also where the trainer has encoders that would make its own
    parts = terms(Plan(False, trainer.model.proposal is not None, ("energy", "event")), T, picked, np.random.default_rng(3), Noise(trainer.seed, device, stage="v4-audit-leak"), 1.0, 32, marks, False, live)
    grads, future, past = torch.autograd.grad(sum(parts.values()), live, allow_unused=True), 0.0, 0.0
    for m, t, g in zip(marks, picked, grads):
        if g is None:
            continue
        e = T.events[t]
        late = torch.as_tensor(~((e.at < m.g) | ((e.at == m.g) & e.early)), device=device)
        future = max(future, float(g[late].abs().max()) if bool(late.any()) else 0.0)
        past = max(past, float(g[~late].abs().max()) if bool((~late).any()) else 0.0)
    silent = terms(Plan(True, False, ("gen",)), T, picked, np.random.default_rng(3), Noise(trainer.seed, device, stage="v4-audit-density"), None, 32, None, False, live)
    own = torch.autograd.grad(silent["gen"], live, allow_unused=True)
    return dict(from_later_readings=future, from_earlier_readings=past, density_into_readings=max((float(g.abs().max()) for g in own if g is not None), default=0.0))


# 6

@torch.no_grad()
def worth(trainer, tl, runs=8, particles=256):
    """Learned proposal against the transition on the same groups: effective share of the particles, spread of the log normaliser over runs, and the
    mean negative log density of a start or step at draws of one reference posterior, which only proposed from the transition."""
    model = trainer.model
    from .filter import Settings
    from .posterior import How
    out = {}
    for name, how in (("learned", How(guided=True)), ("transition", How(guided=False))):
        got = [model.filter(Settings(particles, model.settings["filter"]["threshold"], how=how)).run(tl, Noise(100 + r, tl.s.device, stage="v4-audit-worth")) for r in range(runs)]
        z = torch.stack([g.log_z for g in got])
        out[name] = dict(ess_mean=float(np.mean([sizes(g)["ess_mean"] for g in got])), ess_min=float(np.min([sizes(g)["ess_min"] for g in got])), log_normaliser=float(z.mean()), spread_of_it=float(z.std(0).mean()))
        if model.proposal is None:
            return dict(transition=out["learned"])
    noise = Noise(trainer.seed, tl.s.device, stage="v4-audit-density-of-the-proposal")
    ref = model.filter(Settings(particles, model.settings["filter"]["threshold"], how=How(guided=False), record=True)).run(tl, noise)
    for name in out:
        out[name]["minus_log_density"] = float(trainer.cross_entropy(ref, tl, noise.at(task="lesson"), learned=name == "learned"))
    return out


# 4

def store(path, model, arm, seed, tl, expected, reader=None):
    """Everything a new process needs to give the same distribution: numbers, settings and released groups. No tool is looked up again. reader: (tuned
    reader, [(events, recordings)]) of the end-to-end arm, whose readings are to come out again too."""
    d = dict(content=content(model, arm, "joint", seed), settings=model.settings, film=model.dynamics.film, dtype=str(model.dynamics.dtype).removeprefix("torch."),
             tl={f.name: getattr(tl, f.name) for f in dataclasses.fields(tl)}, expected={k: v.cpu() for k, v in expected.items()}, device=str(tl.s.device), sizes=SIZES)
    if reader is not None:
        d["reader"] = reader + ([reader[0](*a)[0] for a in reader[1]],)
    torch.save(d, path)


def reload(path):
    """Run in a new process: 0 if the stored distribution comes out again to the last bit, and the readings of tuned encoders within READINGS."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    torch.set_num_threads(1)
    if "rival" in d:
        device = d["device"]
        got = rival_probe(d["kind"], d["rival"].to(device).eval(), {k: v.to(device) for k, v in d["given"].items()}, d["seed"], d["steps"])
    else:
        f = d["content"]["registry"]
        if not isinstance(f, FitRegistry) or not isinstance(f.scales, Scales):
            raise ContractError("the stored registry is of another version")
        model = build_model(d["settings"], f, dtype=getattr(torch, d["dtype"]))
        restore(model, d["content"], d["content"]["arm"], "joint")
        model.requires_grad_(False).eval().to(d["device"])
        model.dynamics.film = d["film"]
        global SIZES
        SIZES = d["sizes"]
        got = probe(model, Released(**d["tl"]).to(d["device"]))
    worst = {k: float((got[k].cpu().double() - v.double()).abs().max()) for k, v in d["expected"].items()}
    ok = max(worst.values()) == 0
    if "reader" in d:
        reader, asked, expected = d["reader"]
        for m in (reader.encoder, reader.describer, *reader.tails.values()):
            m.to(d["device"])
        there = [(reader(*a)[0], e) for a, e in zip(asked, expected)]
        worst["readings"] = max(float(np.nanmax(np.abs(a - e))) for a, e in there)
        ok &= worst["readings"] <= READINGS and all(np.array_equal(np.isfinite(a), np.isfinite(e)) for a, e in there)
    print(json.dumps(worst))
    return 0 if ok else 1


def elsewhere(path):
    """The same distribution from the stored file in a new process. Returns ({code, largest difference}, problems)."""
    out = subprocess.run([sys.executable, "-B", "-m", "wp12_research.v4.audit", str(path)], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], env=dict(os.environ))
    path.unlink()
    return dict(code=out.returncode, largest_difference=json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else out.stderr[-600:]), ["a new process does not give the same distribution"] if out.returncode else []


# all of it

FIELDS = ("arm", "fold", "seed", "stage", "step", "module", "loss", "trainable", "parameters", "frozen", "in_optimizer", "tensors", "missing", "zero", "finite_fraction", "gradient_norm", "relative_update", "output_change_of_step", "output_perturbation", "most_changed", "reason")


def written(report, lines, about, where):
    """gradient_audit.parquet and audit.json."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    for r in lines:
        d = report["perturbation"].get(r["module"])
        if d:
            r["output_perturbation"], r["most_changed"] = max(d.values()), max(d, key=d.get)
    where.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{k: (about | r).get(k) for k in FIELDS} for r in lines]), where / "gradient_audit.parquet")
    report["passed"] = not report["problems"]
    (where / "audit.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return report


def audit(model, tools, settings, seed, about, where, log=print, stages=None, disturb=None, **data):
    """Audit of one fitted model. disturb: modules for part 3, all of them if None. data: what Trainer takes beside (baseline, scaler, width, sigma, limit, source, device). Returns a report and writes the table."""
    fresh = build_model(model.settings, model.fit_registry)
    learns = {n for n, p in fresh.named_parameters() if p.requires_grad}
    first, model = dict(fresh.named_parameters()), copy.deepcopy(model).eval()
    for n, p in model.named_parameters():
        p.requires_grad_(n in learns)
    off = sorted(n for n, p in model.named_parameters() if n not in learns and not torch.equal(p.detach().cpu(), first[n].detach().to(p.dtype)))
    trainer = Trainer(model, tools, settings, seed, recompute=False, log=log, **data)
    return examine(trainer, about, where, log, stages or STAGES[:4], disturb, [f"fixed by the design of the arm, but the fitted model has moved it: {off}"] if off else [], whole=stages is None)


def examine(trainer, about, where, log, stages, disturb=None, problems=(), whole=True, unseen=()):
    """The audit of what a trainer trains. whole: the stages are all that it goes through, so everything has to learn in one of them. unseen: numbers of the
    tools on which the effect is read, which nothing in the model has seen; without them two of the training tools take that place."""
    where, seed, tools, model, every = Path(where), trainer.seed, trainer.tools, trainer.model, list(range(len(trainer.tools.events)))
    where.mkdir(parents=True, exist_ok=True)
    chosen = list(unseen) or every[:2]  # the step learns on some tools, its effect is read on others
    trainer.train = [t for t in every if t not in chosen]
    trainer.readings = sum(len(tools.events[t].ids) for t in trainer.train)
    start, allowed = {k: v.detach().clone() for k, v in trainer.whole.state_dict().items()}, designed(trainer)
    lines, member, report = [], set(), dict(about, stages={}, problems=list(problems), tools=dict(trained_on=len(every) - len(chosen), compared_on=len(chosen), seen_by_the_model=not len(unseen)))
    look = lambda: whole_probe(trainer, tools, chosen)
    base = look()
    if not same(base, look()):
        report["problems"].append("the same random numbers do not give the same forecast twice")
    for stage in stages:
        got, members, found, detail = audited_step(trainer, stage, seed, start, base, look)
        lines.extend(got)
        member |= members
        report["stages"][stage] = detail
        report["problems"] += [f"{stage}: {k.replace('_', ' ')}: {v}" for k, v in found.items() if v]
        log(f"{stage}: {len(got)} lines, problems {[k for k, v in found.items() if v]}, tensors without any gradient {detail['silent_tensors']}")
    trainer.whole.load_state_dict(start)
    never = {}
    for n in sorted(allowed - member) if whole else ():
        part = n.removeprefix("model.")
        terms = next((v for k, v in OWN.items() if part.startswith(k + ".")), None)
        never[module_of(n)] = f"only {' and '.join(terms)} would train it, which this arm does not use" if terms and not any(trainer.arm["losses"]["weights"][k] for k in terms) else None
    report["never_trained"] = never
    report["problems"] += [f"{m} may learn, but no stage trains it" for m, v in never.items() if v is None]
    unused = {m: "a head of the earlier stages; no reading depends on it" for m, ps in by_module(trainer.whole).items() if m.startswith("encoder.") and not any(n in allowed for n, _ in ps)}
    if not model.emission.rate_evidence:
        unused["emission.trend"] = "it belongs to the predicted changes, which this arm does not read"
    if not model.emission.lasting:
        unused["emission.load"] = "the lasting error, which this arm does not have"
    report["perturbation"], bad = disturbed_each(trainer.whole, look, base, disturb, unused)
    report["unused"], report["problems"] = unused, report["problems"] + bad
    flow = report["flow"] = withheld(trainer, tools, chosen)
    if flow["from_later_readings"] > 0 or flow["density_into_readings"] > 0 or not all(math.isfinite(v) for v in flow.values()):
        report["problems"].append(f"a gradient reaches what it may not: {flow}")
    if flow["from_earlier_readings"] == 0:
        report["problems"].append("forecasts carry no gradient from the readings before them")
    trainer.whole.requires_grad_(False)
    with torch.no_grad():
        trainer.lend(tools, chosen)
        *_, tl = trainer.see(tools, chosen)
        tl = replace(tl, graded=torch.zeros_like(tl.graded))
        report["proposal"] = worth(trainer, tl)
        with watching() as at_bound:
            got, x, ctx = probe(model, tl, states=True)
        report["saturation"], report["bounds"] = model.dynamics.saturation(x, ctx), at_bound  # at states that the model believes in
        report["regimes"] = regimes(model.dynamics, x, ctx)
        reader = None
        if trainer.whole is not model:
            reader, data = trainer.packaged(), trainer.objective.data
            reader.scaler = data.scaler
            reader = reader, [(data.events[t], {i: {k: np.array(v) for k, v in data.store[i].items()} for i in data.events[t].ids}) for t in chosen]
        store(where / "reload.pt", model, about["arm"], seed, tl, got, reader)
    report["removed_in"] = {m: dict(zip(("arm", "against"), REMOVED[m] if m in REMOVED else ("a43", "end_to_end"))) if m in REMOVED or m.startswith(ENCODERS) else "part of every arm of V4; V3.1 is the model without it" for m in by_module(trainer.whole)}
    report["new_process"], bad = elsewhere(where / "reload.pt")
    report["problems"] += bad
    report["parameters"] = {k: sum(p.numel() for n, p in trainer.whole.named_parameters() if (n in allowed) == v) for k, v in (("trainable", True), ("fixed", False))}
    return written(report, lines, about, where)


def audit_arm(row, world, device, log, wait, where):
    """The audit of a fitted arm on the real training tools of its split."""
    where, settings, about = Path(where), world.config.arm(row.candidate), dict(arm=row.candidate, fold=row.scope["fold"], seed=row.seed)
    fitted = world.fit(row, row.candidate, device, log, wait)
    if fitted.rival is not None:
        by = settings["rival"].get("imputer", world.config.main)
        imputer = None if settings["rival"]["kind"] == "direct_survival" or by is None else world.fit(row, by, device, log, wait)
        return dict(audit=short(rival(fitted, imputer, settings, row.seed, about, where, log, device)))
    beside = lambda f: dict(baseline=f.up.data.baseline, scaler=f.up.data.scaler, width=f.up.data.scale, sigma=f.up.data.sigma, limit=f.up.data.limit,
                            source=(Errors.of(f.tools, f.up.data.baseline, f.train), f.up.process), device=device)
    got = audit(fitted.model, fitted.tools, settings, row.seed, about, where, log, **beside(fitted))
    f = fitted.watched
    if f is not None and f.held:
        with torch.enable_grad():
            trainer = Trainer(learning(copy.deepcopy(f.model), build_model(f.model.settings, f.model.fit_registry)), f.tools, settings, row.seed, recompute=False, log=log, **beside(f))
            got = both(got, examine(trainer, about, where / "unseen", log, ["joint"], whole=False, unseen=f.held), where, "unseen")
    if settings["route"] == "end_to_end":
        trainer = world.fit(row, row.candidate, device, log, wait, until="copies")["copies"].ready("all")
        got = both(got, examine(trainer, about, where / "encoders", log, ["joint", "final"]), where, "encoders")
    return dict(audit=short(got))


def learning(model, fresh):
    """The model with those numbers trainable that a new model of its design trains."""
    learns = {n for n, p in fresh.named_parameters() if p.requires_grad}
    for n, p in model.eval().named_parameters():
        p.requires_grad_(n in learns)
    return model


def both(model, other, where, name):
    """One result, one table and one audit.json from the audit of the model that forecasts and another one beside it: `unseen`, the model of the round without
    some tools, read on these, or `encoders`, the copy that tuned the encoders."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    a, b = (pq.read_table(p / "gradient_audit.parquet") for p in (where, where / name))
    if "part" not in a.column_names:
        a = a.append_column("part", pa.array(["model"] * len(a)))
    pq.write_table(pa.concat_tables([a, b.append_column("part", pa.array([name] * len(b)))]), where / "gradient_audit.parquet")
    out = dict(model, problems=model["problems"] + [f"{name}: {p}" for p in other["problems"]], passed=model["passed"] and other["passed"], removed_in=model["removed_in"] | other["removed_in"], **{name: other})
    out["new_process"] = dict(model["new_process"], code=model["new_process"]["code"] or other["new_process"]["code"], **{name: other["new_process"]["largest_difference"]})
    (where / "audit.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return out


def short(got):
    return {k: got[k] for k in ("passed", "problems", "flow", "proposal", "new_process", "saturation", "bounds", "regimes", "removed_in", "never_trained", "stages") if k in got} | {k: short(got[k]) for k in ("unseen", "encoders") if k in got}


# rivals

def rival_given(fit, L):
    """What the network of a rival is asked about the tools left out: conditions at some of their passes."""
    present, scene = L.present()
    if fit.kind == "direct_survival":
        r = fit.intervals(L, L.held)
        t, g = (torch.tensor([v[j] for v in r], device=fit.device) for j in (0, 1))
        m, sd, s = (torch.tensor([v[j] for v in r], dtype=torch.float64, device=fit.device) for j in (2, 3, 4))
        return dict(h=scene.h[t, g], ctx=scene.C[t, g], wear=m, sd=sd, s=s)
    at = [(t, k, int(g)) for t in L.held for k, g in list(enumerate(L.tools.events[t].passes))[::4]]
    t, g = (torch.tensor([v[j] for v in at], device=fit.device) for j in (0, 2))
    return dict(c=type(fit.final_net).condition(scene.h[t, g], scene.C[t, g], torch.stack([present[a, k][0][:8] for a, k, _ in at]), scene.s[t, g][:, None]).flatten(0, 1))


@torch.no_grad()
def rival_probe(kind, net, given, seed, steps):
    """{name: tensor} of the forecast distribution of a rival with fixed random numbers."""
    from ..survival import EDGES
    if kind == "direct_survival":
        return dict(survival=net(*(given[k] for k in ("h", "ctx", "wear", "sd", "s")), EDGES / 1000))
    c = given["c"]
    return dict(rates=net.rates(net.sample(c, Noise(seed, c.device, stage="v4-audit-rival"), steps)))


def rival(fitted, imputer, settings, seed, about, where, log=print, device="cpu", stages=None):
    """The audit of a rival in every stage of its training: real lessons, its own update, two tools left out for the comparison, and the main arm it stands
    on, which has to stay as it is and may not get a gradient."""
    from . import rivals
    where, (kind, net) = Path(where), fitted.rival
    where.mkdir(parents=True, exist_ok=True)
    base = replace(fitted, model=copy.deepcopy(fitted.model), rival=None, watched=None)
    fit = rivals.Fit(base, kind, settings, seed, device, log)
    L, every = fit.final, list(range(len(fitted.tools.events)))
    L.held, L.train = every[:2], every[2:]
    net = fit.final_net = copy.deepcopy(net).to(device).requires_grad_(True).eval()
    base.model.requires_grad_(True)  # so that a way from the loss of the rival into it would show
    main, start = {k: v.detach().clone() for k, v in base.model.state_dict().items()}, {k: v.detach().clone() for k, v in net.state_dict().items()}
    given, steps = rival_given(fit, L), 32 if kind == "flow_matching" else fit.s["reverse"]["train"]
    look, allowed = lambda: rival_probe(kind, net, given, seed, steps), {n for n, _ in net.named_parameters()}
    expected = look()
    lines, report, into = [], dict(about, stages={}, problems=[], tools=dict(trained_on=len(L.train), compared_on=len(L.held)), flow=dict(into_the_main_arm=0.0)), []
    if not same(expected, look()):
        report["problems"].append("the same random numbers do not give the same forecast twice")
    for stage in fit.stages(imputer):
        if stages is not None and stage.name not in stages:
            continue
        net.load_state_dict(start)
        opt, own, reached, before = fit.optimizer(net), [], {}, {n: p.detach().clone() for n, p in net.named_parameters()}

        def watch(loss):
            got, norms = gradients({stage.name: loss, "total": loss}, net, opt, stage.name, dict(seed=seed, step=0), allowed, lambda n, m: None)
            own.extend(got)
            reached.update(norms)
            if loss.requires_grad:
                into.extend(float(g.abs().max()) for g in torch.autograd.grad(loss, list(base.model.parameters()), retain_graph=True, allow_unused=True) if g is not None)
        done = fit.update(stage, net, opt, L, 0, watch)
        facts = compared(before, net, opt, own, reached, allowed, done is not None)
        change, found = distance(expected, look()), judged(own, facts)
        lines += [dict(r, output_change_of_step=max(change.values())) for r in own]
        report["stages"][stage.name] = dict(found, losses=[stage.name], change=change, silent_tensors=facts["silent"], only_decayed=facts["only_decayed"])
        report["problems"] += [f"{stage.name}: {k.replace('_', ' ')}: {v}" for k, v in found.items() if v]
        log(f"{stage.name}: {len(own)} lines, problems {[k for k, v in found.items() if v]}")
    net.load_state_dict(start)
    report["flow"]["into_the_main_arm"] = max(into, default=0.0)
    if into:
        report["problems"].append("the loss of the rival has a gradient into the main arm it stands on")
    if not all(torch.equal(v, main[k]) for k, v in base.model.state_dict().items()):
        report["problems"].append("the main arm under the rival has changed")
    report["perturbation"], bad = disturbed_each(net, look, expected)
    report["problems"] += bad
    torch.save(dict(rival=net, kind=kind, given=given, seed=seed, steps=steps, device=str(device), expected={k: v.cpu() for k, v in expected.items()}), where / "reload.pt")
    report["new_process"], bad = elsewhere(where / "reload.pt")
    report["problems"] += bad
    report["removed_in"] = {m: dict(arm=about["arm"], against="a43") for m in by_module(net)}
    report["parameters"] = dict(trainable=sum(p.numel() for p in net.parameters()), fixed=sum(p.numel() for p in base.model.parameters()))
    return written(report, lines, about, where)


if __name__ == "__main__":
    sys.exit(reload(sys.argv[1]))
