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

Dropout is off and every comparison repeats the same random numbers. A module that no term reaches is `dormant` and fails the audit, unless the
table of expected zeros below says why. The result is gradient_audit.parquet (one line per stage, module and loss) and audit.json.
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
from .filter import sizes
from .history import Released
from .model import FitRegistry, build_model, content, restore
from .paths import draws, rollout
from .state import Scales
from .tools import Errors
from .training import PLANS, STAGES, Mark, Trainer, Plan

HELD = "the draws of the proposal are held fixed under the particle estimator; its lesson is the cross-entropy"
REACH = ("history", "branches", "dynamics", "emission", "proposal", "critic", "long_step")
EXPECTED = {  # (loss, first part of the module) -> why no gradient is right
    **{("critic", p): "the squared error of the baseline reaches the baseline alone" for p in REACH if p != "critic"},
    **{(n, "critic"): "fits its own squared error" for n in (*O.COMPONENTS, "proposal")},
    **{(n, "long_step"): "only the resolution term trains the long step" for n in (*O.COMPONENTS, "proposal") if n != "resolution"},
    **{(n, "proposal"): HELD for n in ("energy", "event", "resolution", "transfer")},
    **{(n, "branches"): "reads the history, not the branches" for n in ("gen", "energy", "event", "resolution", "transfer")},
    **{(n, "proposal"): "a target of the history branches" for n in ("resid", "rank", "align", "ssl")},
    **{(n, p): "a target of the history branches" for n in ("resid", "rank", "align", "ssl") for p in ("dynamics", "emission")},
    **{("proposal", p): "cross-entropy trains the proposal alone" for p in ("history", "branches", "dynamics", "emission")},
    **{("resolution", p): "the states are drawn from the filter without gradient" for p in ("history", "emission")},
    **{("resolution", f"dynamics.{p}"): "the long step stands in for this part, and the short steps are its target, which is held fixed" for p in ("drift", "spread", "generator", "memory", "increment", "adapter", "prior")},
    **{(n, f"branches.{p}"): "another branch of the history: it has its own loss" for own, ps in ((("align",), ("damage",)), (("resid", "rank"), ("progression", "change")), (("ssl",), ("guess", "fill", "match")))
       for p in ps for n in ("resid", "rank", "align", "ssl") if n not in own},
    **{(n, "history.other"): "context of the proposal alone, which is not used in this stage or whose draws are held" for n in ("gen", "energy", "event", "transfer", "ssl")},
    ("transfer", "dynamics.prior"): "the tool that is asked was resampled before the marks, which ends the gradient through the weights"}


REMOVED = {  # module -> arm that is trained without it, or with a plain part in its place; the first word of the text says which arm it is compared with
    "history.encoder": ("no_graph", "a43"), "history.other": ("a43", "cde_guide and grud_guide"), "dynamics.regime": ("one_regime", "a43"), "dynamics.spread": ("constant_diffusion", "a43"), "dynamics.memory": ("no_memory", "a43"),
    "dynamics.rate": ("rate_experts", "a43"), "dynamics.intensity": ("a43_continuous", "a43"), "dynamics.generator": ("one_regime", "a43"), "dynamics.adapter": ("a43", "support_adapter"),
    "dynamics.prior": ("no_individual", "a43"), "emission.net": ("gaussian_observation", "a43"), "emission.load": ("no_lasting_error", "a43"),
    **{f"emission.{n}": ("zero_calibration", "a43") for n in ("slope", "shift", "log_width", "trend")},
    **{f"branches.{n}": ("no_branches", "a43") for n in ("damage", "progression", "change")}, **{f"branches.{n}": ("no_ssl", "a43") for n in ("guess", "fill", "match")},
    "proposal.start": ("baseline_posterior", "particle_training"), "proposal.path": ("baseline_posterior", "particle_training"), "critic.net": ("particle_training", "a43"), "long_step.net": ("a43", "long_step")}


def module_of(name):
    """history.encoder, dynamics.drift, emission.slope, ..."""
    return ".".join(name.split(".")[:2])


def by_module(model):
    out = {}
    for n, p in model.named_parameters():
        out.setdefault(module_of(n), []).append((n, p))
    return out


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


def whole_probe(trainer, T, picked):
    """The probe from raw readings on, so that the history takes part, and the outputs of the branches."""
    model = trainer.model
    model.eval()
    with torch.no_grad():
        trainer.lend(T, picked)
        ev, px, _, hi, tl = trainer.see(T, picked)
        tl = replace(tl, graded=torch.zeros_like(tl.graded))
        out, x, ctx = probe(model, tl, states=True)
        damage, change = model.branches(hi, torch.full(hi.shape[:2], 60.0, dtype=torch.float64, device=hi.device), torch.full(hi.shape[:2], 1.0, dtype=torch.float64, device=hi.device))
        out |= dict(damage=damage, change=change, next=model.branches.guess(tl.h_minus), fill=model.branches.fill(hi), match=torch.cat([m(hi) for m in model.branches.match], -1))
        if model.long_step is not None:
            out["long"] = model.long_step(model.dynamics, x, ctx, torch.full((len(x.W), 1), 0.4, dtype=torch.float64, device=hi.device), Noise(7, hi.device, stage="v4-audit-long"))[0]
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
    if loss == "gen" and module.startswith("proposal") and arm["estimator"] == "particle":
        return HELD
    return EXPECTED.get((loss, module)) or EXPECTED.get((loss, module.split(".")[0]))


def gradients(losses, model, optimizer, stage, about, arm):
    """One line per loss and module, and {tensor: sum of its gradient norms}. losses: {name: scalar with its graph, or {id of a parameter: gradient}}."""
    member, rows, reached = {id(p) for g in optimizer.param_groups for p in g["params"]}, [], {}
    modules = by_module(model)
    trainable = [(n, p) for ps in modules.values() for n, p in ps if p.requires_grad]
    for name, value in losses.items():
        if isinstance(value, dict):
            of = {n: value.get(id(p)) for n, p in trainable}
        else:
            got = torch.autograd.grad(value, [p for _, p in trainable], retain_graph=True, allow_unused=True) if value.requires_grad else [None] * len(trainable)
            of = {n: g for (n, _), g in zip(trainable, got)}
        size = {n: 0.0 if g is None else float(torch.nan_to_num(g.double()).norm()) for n, g in of.items()}
        if name != "total":
            reached |= {n: reached.get(n, 0.0) + v for n, v in size.items()}
        for m, ps in modules.items():
            live = [(n, p) for n, p in ps if p.requires_grad]
            g = [of[n] for n, _ in live if of[n] is not None]
            count, finite = sum(v.numel() for v in g), sum(int(torch.isfinite(v).sum()) for v in g)
            norm = math.sqrt(sum(size[n] ** 2 for n, _ in live))
            rows.append(dict(about, stage=stage, module=m, loss=name, trainable=bool(live), parameters=sum(p.numel() for _, p in live), frozen=sum(p.numel() for _, p in ps if not p.requires_grad),
                             in_optimizer=all(id(p) in member for _, p in live) if live else False, tensors=len(live), missing=sum(of[n] is None for n, _ in live), zero=sum(of[n] is not None and size[n] == 0 for n, _ in live),
                             finite_fraction=finite / count if count else None, gradient_norm=norm, reason=None if norm > 0 else "not trained in this stage" if not live else reason(name, m, arm)))
    return rows, reached


def step(trainer, stage, seed, train):
    """One update of a stage from the present parameters on the tools `train`. Returns (lines, facts)."""
    model, plan, trainer.stage = trainer.model, PLANS.get(stage), stage
    trainer.train = list(train)
    optimizer = torch.optim.AdamW(trainer.groups(("proposal",) if stage == "proposal" else plan.parts, trainer.s["stages"][stage]["lr"]))
    before, lines, reached = {n: p.detach().clone() for n, p in model.named_parameters()}, [], {}
    member = {id(p) for g in optimizer.param_groups for p in g["params"]}

    def watch(parts, total):
        got, norms = gradients(parts | dict(total=total) if total is not None else dict(transfer=parts), model, optimizer, stage, dict(seed=seed, step=0), trainer.arm)
        lines.extend(got)
        reached.update({n: reached.get(n, 0.0) + v for n, v in norms.items()})
    if trainer.update(stage, plan, optimizer, 0, 0, trainer.s["stages"][stage]["epochs"], trainer.train, {}, watch) is None:
        raise ArithmeticError(f"the update of stage {stage} was not finite")
    moved, decayed = {}, {}
    for n, p in model.named_parameters():
        d = float((p.detach() - before[n]).double().norm()) / max(float(before[n].double().norm()), 1e-12)
        if d > 0 and (p.grad is None or not bool(p.grad.any())):
            decayed[n] = d  # moved by weight decay alone, which is not learning
        moved.setdefault(module_of(n), []).append((n, d, id(p) in member))
    for r in lines:
        r["relative_update"] = max((d for n, d, _ in moved[r["module"]] if n not in decayed), default=0.0)
    return lines, dict(frozen_moved=[n for v in moved.values() for n, d, on in v if d > 0 and not on], only_decayed=sorted(decayed), silent=sorted(n for n, v in reached.items() if v == 0))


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
    parts, _ = trainer.terms(Plan(False, trainer.model.proposal is not None, ("energy", "event")), T, picked, np.random.default_rng(3), Noise(trainer.seed, device, stage="v4-audit-leak"), 1.0, 32, marks, False, live)
    grads, future, past = torch.autograd.grad(sum(parts.values()), live, allow_unused=True), 0.0, 0.0
    for m, t, g in zip(marks, picked, grads):
        if g is None:
            continue
        e = T.events[t]
        late = torch.as_tensor(~((e.at < m.g) | ((e.at == m.g) & e.early)), device=device)
        future = max(future, float(g[late].abs().max()) if bool(late.any()) else 0.0)
        past = max(past, float(g[~late].abs().max()) if bool((~late).any()) else 0.0)
    silent, _ = trainer.terms(Plan(True, False, ("gen",)), T, picked, np.random.default_rng(3), Noise(trainer.seed, device, stage="v4-audit-density"), None, 32, None, False, live)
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

def store(path, model, arm, seed, tl, expected):
    """Everything a new process needs to give the same distribution: numbers, settings and released groups. No tool is looked up again."""
    torch.save(dict(content=content(model, arm, "joint", seed), settings=model.settings, film=model.dynamics.film, dtype=str(model.dynamics.dtype).removeprefix("torch."),
                    tl={f.name: getattr(tl, f.name) for f in dataclasses.fields(tl)}, expected={k: v.cpu() for k, v in expected.items()}, device=str(tl.s.device), sizes=SIZES), path)


def reload(path):
    """Run in a new process: 0 if the stored distribution comes out again to the last bit."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    torch.set_num_threads(1)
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
    print(json.dumps(worst))
    return 0 if max(worst.values()) == 0 else 1


# all of it

def audit(model, tools, settings, seed, about, where, log=print, stages=None, disturb=None, **data):
    """Audit of one arm. disturb: modules for part 3, all of them if None. data: what Trainer takes beside (baseline, scaler, width, sigma, limit, source, device). Returns a report and writes the table."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    where = Path(where)
    where.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(model).requires_grad_(True).eval()
    trainer = Trainer(model, tools, settings, seed, recompute=False, log=log, **data)
    every = list(range(len(tools.events)))
    chosen, trainer.train = every[:2], every[2:]  # the step learns on some tools, its effect is read on two others
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lines, report = [], dict(about, stages={}, problems=[], tools=dict(trained_on=len(every) - len(chosen), compared_on=len(chosen)))
    base = whole_probe(trainer, tools, chosen)
    if not same(base, whole_probe(trainer, tools, chosen)):
        report["problems"].append("the same random numbers do not give the same forecast twice")
    for stage in stages or [s for s in STAGES[:4] if s != "proposal" or model.proposal is not None]:
        model.load_state_dict(start)
        got, facts = step(trainer, stage, seed, trainer.train)
        change = distance(base, whole_probe(trainer, tools, chosen))
        lines += [dict(r, output_change_of_step=max(change.values())) for r in got]
        total = {r["module"]: r for r in got if r["loss"] == "total" and r["trainable"]}
        alone = {m: [r for r in got if r["module"] == m and r["loss"] != "total"] for m in total}
        found = dict(dormant=[m for m, r in alone.items() if not any(x["gradient_norm"] > 0 for x in r)], not_moved=[m for m, r in total.items() if r["relative_update"] == 0],
                     not_finite=sorted({f"{r['module']} under {r['loss']}" for r in got if r["finite_fraction"] is not None and r["finite_fraction"] < 1}), moved_although_frozen=facts["frozen_moved"],
                     missing_in_optimizer=[m for m, r in total.items() if not r["in_optimizer"]], zero_without_reason=sorted({f"{r['module']} under {r['loss']}" for r in got if r["trainable"] and r["gradient_norm"] == 0 and r["reason"] is None}))
        report["stages"][stage] = dict(found, losses=sorted({r["loss"] for r in got}), change=change, silent_tensors=facts["silent"], only_decayed=facts["only_decayed"])
        report["problems"] += [f"{stage}: {k.replace('_', ' ')}: {v}" for k, v in found.items() if v]
        log(f"{stage}: {len(got)} lines, problems {[k for k, v in found.items() if v]}, tensors without any gradient {facts['silent']}")
    model.load_state_dict(start)
    modules, report["perturbation"] = by_module(model), {}
    for n, (m, ps) in enumerate(modules.items()):
        if disturb is not None and m not in disturb:
            continue
        g = torch.Generator().manual_seed(1000 + n)
        with torch.no_grad():
            kept = [p.detach().clone() for _, p in ps]
            for _, p in ps:
                p.add_(0.1 * (p.double().pow(2).mean().sqrt() + 1e-3).to(p.dtype) * torch.randn(p.shape, generator=g, dtype=p.dtype).to(p.device))
            d = distance(base, whole_probe(trainer, tools, chosen))
            for (_, p), v in zip(ps, kept):
                p.copy_(v)
        report["perturbation"][m] = d
        if max(d.values()) == 0:
            report["problems"].append(f"{m} can be disturbed without any effect")
    if not same(base, whole_probe(trainer, tools, chosen)):
        report["problems"].append("the parameters were not restored exactly")
    for r in lines:
        d = report["perturbation"].get(r["module"])
        if d:
            r["output_perturbation"], r["most_changed"] = max(d.values()), max(d, key=d.get)
    model.requires_grad_(True)
    trainer.trainable = {n for n, _ in model.named_parameters()}
    flow = report["flow"] = withheld(trainer, tools, chosen)
    if flow["from_later_readings"] > 0 or flow["density_into_readings"] > 0:
        report["problems"].append(f"a gradient reaches what it may not: {flow}")
    if flow["from_earlier_readings"] == 0:
        report["problems"].append("forecasts carry no gradient from the readings before them")
    model.requires_grad_(False)
    with torch.no_grad():
        trainer.lend(tools, chosen)
        *_, tl = trainer.see(tools, chosen)
        tl = replace(tl, graded=torch.zeros_like(tl.graded))
        report["proposal"] = worth(trainer, tl)
        got, x, ctx = probe(model, tl, states=True)
        report["saturation"] = model.dynamics.saturation(x, ctx)  # at states that the model believes in
        store(where / "reload.pt", model, about["arm"], seed, tl, got)
    report["removed_in"] = {m: dict(zip(("arm", "against"), REMOVED[m])) if m in REMOVED else "part of every arm of V4; V3.1 is the model without it" for m in modules}
    out = subprocess.run([sys.executable, "-B", "-m", "wp12_research.v4.audit", str(where / "reload.pt")], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[2], env=dict(os.environ))
    report["new_process"] = dict(code=out.returncode, largest_difference=json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else out.stderr[-600:])
    if out.returncode:
        report["problems"].append("a new process does not give the same distribution")
    (where / "reload.pt").unlink()
    fields = ("arm", "fold", "seed", "stage", "step", "module", "loss", "trainable", "parameters", "frozen", "in_optimizer", "tensors", "missing", "zero", "finite_fraction", "gradient_norm", "relative_update", "output_change_of_step", "output_perturbation", "most_changed", "reason")
    lines = [{k: (about | r).get(k) for k in fields} for r in lines]
    pq.write_table(pa.Table.from_pylist(lines), where / "gradient_audit.parquet")
    report["passed"] = not report["problems"]
    report["parameters"] = model.count()
    (where / "audit.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    return report


def audit_arm(row, world, device, log, wait, where):
    """The audit of a fitted arm on the real training tools of its split. Rivals are networks of their own and are audited by their losses."""
    fitted = world.fit(row, row.candidate, device, log, wait)
    if fitted.rival is not None:
        return dict(audit=rival(fitted, row, where))
    data, settings = fitted.up.data, world.config.arm(row.candidate)
    got = audit(fitted.model, fitted.tools, settings, row.seed, dict(arm=row.candidate, fold=row.scope["fold"]), where, log, baseline=data.baseline, scaler=data.scaler, width=data.scale, sigma=data.sigma, limit=data.limit,
                source=(Errors.of(fitted.tools, data.baseline, fitted.train), fitted.up.process), device=device)
    return dict(audit={k: got[k] for k in ("passed", "problems", "flow", "proposal", "new_process", "saturation", "removed_in", "stages")})


def rival(fitted, row, where):
    """Gradient of the loss of a rival against each of its layers, on random conditions of the right shape."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    kind, net = fitted.rival
    net = copy.deepcopy(net).requires_grad_(True)
    device, noise = next(net.parameters()).device, Noise(row.seed, next(net.parameters()).device, stage="v4-audit")
    if kind == "direct_survival":
        n = lambda *s: noise.at(part=str(s)).normal(s)
        S = net(n(32, 128).float(), n(32, 64).float(), 60 + n(32), 5 + n(32).abs(), 2 + n(32).abs(), np.arange(0, 15001, 60) / 1000)
        loss = -torch.log((S[:, 20] - S[:, 40]).clamp_min(1e-9)).mean()
    else:
        loss = net.loss(noise.at(part="x").normal((64, 32)).float(), noise.at(part="c").normal((64, net.CONDITION)).float(), noise.at(part="loss"))
    ps = [(n, p) for n, p in net.named_parameters()]
    g = torch.autograd.grad(loss, [p for _, p in ps], allow_unused=True)
    lines = [dict(arm=row.candidate, fold=row.scope["fold"], seed=row.seed, stage="rival", step=0, module=n, loss=kind, trainable=True, parameters=p.numel(), finite_fraction=None if v is None else float(torch.isfinite(v).double().mean()),
                  gradient_norm=0.0 if v is None else float(v.double().norm())) for (n, p), v in zip(ps, g)]
    pq.write_table(pa.Table.from_pylist(lines), Path(where) / "gradient_audit.parquet")
    dead = [r["module"] for r in lines if r["gradient_norm"] == 0]
    return dict(passed=not dead, problems=[f"no gradient: {dead}"] if dead else [])


if __name__ == "__main__":
    sys.exit(reload(sys.argv[1]))
