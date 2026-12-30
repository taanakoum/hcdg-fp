"""One training loop for every stage: AdamW, warmup, cosine, clipping, early stopping, and a state from which a stopped job goes on bit by bit.

Every random choice is keyed by (seed, stage, epoch, step), so a resumed job repeats nothing and skips nothing.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn

from . import common

BETAS, EPS, DECAY, CLIP = (0.9, 0.999), 1e-8, 0.01, 1.0
RATES = dict(new=3e-4, adapter=3e-5, native=1e-5)
WARMUP, LAST = 0.05, 0.01
SEEDS = (17, 43, 101)


class Pace:
    """How a machine wants the loop to run. Nothing here changes a number.

    leave: asked after every epoch; True ends the call with a saved state, from which the next one goes on (a time limit, a signal).
    every: seconds between saved states; 0 saves after every epoch. A state is always saved before leaving.
    """
    leave = None
    every = 0.0


@dataclass(frozen=True)
class Schedule:
    epochs: int
    patience: int = 8
    rates: tuple = tuple(RATES.items())
    clip: float = CLIP
    fixed: int | None = None  # stop after this many epochs, chosen elsewhere; no validation
    steps: int | None = None  # steps per epoch instead of one pass over the eligible queries (pilots only; written into the result)
    amp: str = "off"  # or bf16


def groups(modules, rates=None, literal=False):
    """[(module, name of the rate)] -> AdamW groups without decay on biases, normalization, embeddings and single vectors. A parameter enters once.
    literal: V5 spares biases and normalization only, as its plan says; the cutpoints of a grade are biases too."""
    rates, out, seen = dict(RATES | dict(rates or {})), [], set()
    for module, kind in modules:
        plain = {id(p) for m in module.modules() if isinstance(m, nn.LayerNorm if literal else (nn.LayerNorm, nn.Embedding)) for p in m.parameters(recurse=False)}
        plain |= {id(p) for n, p in module.named_parameters() if literal and n.split(".")[-1].endswith(("bias", "cut"))}
        new = [p for p in module.parameters() if p.requires_grad and id(p) not in seen]
        seen |= {id(p) for p in new}
        for decay in (True, False):
            own = [p for p in new if ((literal or p.dim() > 1) and id(p) not in plain) == decay]
            if own:
                out.append(dict(params=own, lr=rates[kind], initial_lr=rates[kind], weight_decay=DECAY if decay else 0.0, name=f"{kind}{'' if decay else ' without decay'}"))
    if not out:
        raise ValueError("nothing to train")
    return out


def factor(step, total):
    """Linear warmup over 5%, then a cosine down to 1% of the rate"""
    warm = max(1, round(WARMUP * total))
    if step < warm:
        return (step + 1) / warm
    return LAST + (1 - LAST) * 0.5 * (1 + math.cos(math.pi * min((step - warm) / max(total - warm, 1), 1)))


def device_of(name, require_cuda=False):
    """No silent fallback: a job that asks for a GPU stops when there is none."""
    if name.startswith("cuda") and not torch.cuda.is_available() or require_cuda and not name.startswith("cuda"):
        raise RuntimeError(f"CUDA was asked for (device {name}, require {require_cuda}) and is not available")
    return torch.device(name)


@dataclass
class Result:
    best: float | None  # lowest validation loss; None if there was no asset to judge
    epoch: int  # epoch of the restored weights, counted from 1
    ran: int
    history: list
    seconds: float
    timing: dict = field(default_factory=dict)  # for the estimate of a campaign: updates, their seconds, validations, their seconds, updates of a whole pass


def _broken(net):
    return [n for n, p in net.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]


def _atomic(state, path):
    part = path.with_name(path.name + ".part")
    torch.save(state, part)
    common.patient(part.replace, path)


def mixed(losses, device, on):
    """The losses of a step, computed under bf16 autocast if `on`. Backward passes stay outside, heads and utility networks leave it by themselves
    (`encoders.full`), and every loss is reduced in float64."""
    if on and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("amp: bf16 was asked for and this GPU has no bf16")
    losses = iter(losses)
    while True:
        # no cache of cast weights: one that was filled without gradients would silence them for the rest of the step
        with torch.autocast(device.type, torch.bfloat16, enabled=on, cache_enabled=False):
            try:
                loss = next(losses)
            except StopIteration:
                return
        yield loss


def loop(net, parameter_groups, step, validate, schedule, steps, seed, stage, folder=None, about=None, after=None, trained=None, stop_after=None):
    """Train `net` and leave the weights of the best epoch in it (ties: the earlier one).

    step(epoch, i, rng) yields losses whose sum is the objective of one update; each is differentiated at once, so microbatches cost no memory.
    validate(epoch) -> loss, or None without validation assets: then `fixed` or the cap decides. after(): runs after every successful update (EMA).
    trained: modules whose training mode is switched; everything else stays in evaluation mode. stop_after: leave after that many epochs of this
    call, to be resumed.
    """
    timing = dict(updates=0, training=0.0, validations=0, judging=0.0, whole=steps)
    steps = schedule.steps or steps
    epochs = schedule.fixed or schedule.epochs
    kind = dict(fused=True) if parameter_groups[0]["params"][0].is_cuda else dict(foreach=False)
    opt, total = torch.optim.AdamW(parameter_groups, betas=BETAS, eps=EPS, **kind), epochs * steps
    params = [p for g in opt.param_groups for p in g["params"]]
    first, best, history, wait, clock = 0, (math.inf, 0, None), [], 0, time.time()
    identity = dict(seed=seed, stage=stage, steps=steps, schedule=json.loads(json.dumps(asdict(schedule))), about=about or {})
    last = None if folder is None else Path(folder) / "resume.pt"
    used = 0.0
    if last is not None and last.exists():
        state = torch.load(last, map_location=next(net.parameters()).device, weights_only=False)
        if state["identity"] != identity:
            raise common.contracts.ContractError([f"{last} belongs to another job"])
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        first, best, history, wait, used = state["epoch"], state["best"], state["history"], state["wait"], state["seconds"]
        timing = state.get("timing", timing)
    device, saved = params[0].device, time.time()
    for epoch in range(first, epochs):
        if history and wait >= schedule.patience and not schedule.fixed:
            break
        net.eval()
        for m in trained or [net]:
            m.train()
        sums, norms, skipped, began = 0.0, 0.0, 0, time.time()
        for i in range(steps):
            at = epoch * steps + i
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * factor(at, total)
            torch.manual_seed(common.manifests.stream_seed(seed, stage=stage, epoch=epoch, step=i))
            opt.zero_grad(set_to_none=True)
            value, any_ = 0.0, False
            for loss in mixed(step(epoch, i, common.manifests.stream(seed, stage=stage, epoch=epoch, step=i, what="draw")), device, schedule.amp == "bf16"):
                if loss is None or not loss.requires_grad:
                    continue
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{stage}: loss {float(loss)} in epoch {epoch + 1}, step {i + 1}")
                loss.backward()
                value, any_ = value + float(loss.detach()), True
            if not any_:  # an update without any supported term is never made
                skipped += 1
                continue
            before = [] if opt.param_groups[0]["params"][0].is_cuda else _broken(net)
            norm = 0.0 if before else float(nn.utils.clip_grad_norm_(params, schedule.clip))  # on a GPU one number is read per update, not one per tensor
            if before or not math.isfinite(norm):
                bad = before or _broken(net)
                raise FloatingPointError(f"{stage}: gradient of {len(bad)} parameters is not finite in epoch {epoch + 1}, step {i + 1}, first {bad[0] if bad else 'the norm itself'}")
            opt.step()
            if after is not None:
                after()
            sums, norms = sums + value, norms + norm
        net.eval()
        between = time.time()
        with torch.no_grad():
            score = None if validate is None else validate(epoch)
        timing |= dict(updates=timing["updates"] + steps - skipped, training=timing["training"] + between - began, validations=timing["validations"] + 1, judging=timing["judging"] + time.time() - between)
        done = max(steps - skipped, 1)
        history.append(dict(epoch=epoch + 1, train=sums / done, gradient=norms / done, skipped=skipped, validation=score, rate=opt.param_groups[0]["lr"]))
        compare = -float(epoch) if score is None else score  # without validation the last epoch counts
        if score is not None and not math.isfinite(score):
            raise FloatingPointError(f"{stage}: validation {score} after epoch {epoch + 1}")
        if compare < best[0]:
            best, wait = (compare, epoch + 1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}), 0
        else:
            wait += 1
        leaving = stop_after is not None and epoch + 1 - first >= stop_after or Pace.leave is not None and bool(Pace.leave())
        if last is not None and (leaving or time.time() - saved >= Pace.every):
            saved = time.time()
            last.parent.mkdir(parents=True, exist_ok=True)
            _atomic(dict(identity=identity, net=net.state_dict(), optimizer=opt.state_dict(), epoch=epoch + 1, best=best, history=history, wait=wait, timing=timing,
                         seconds=used + time.time() - clock), last)
        if leaving and (last is not None or stop_after is not None and epoch + 1 - first >= stop_after):
            return None  # without a folder nothing could go on from here, so only an explicit wish ends such a fit
    net.load_state_dict({k: v.to(device) for k, v in best[2].items()})
    net.eval()
    result = Result(best[0] if history and history[best[1] - 1]["validation"] is not None else None, best[1], len(history), history, used + time.time() - clock, timing)
    if last is not None:
        last.unlink(missing_ok=True)  # the stage writes its own final checkpoint; what is left here is only for going on
    return result
