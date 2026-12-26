"""Configuration of a campaign: one YAML file, checked key by key. An unknown key is an error, because a misspelt one would silently do nothing."""

import os
import re
from pathlib import Path

import yaml

from . import common
from .history import SCENARIOS, TESTED
from .optim import RATES, SEEDS, Schedule

ARMS = {  # the registered comparisons (AMENDMENT-1 section 6). Everything not named is the default of ModelConfig
    "plain": dict(utility="none"),
    "contextual": dict(utility="none", contextual=True),
    "quality": dict(utility="quality", modifier_grad=True),
    "unsupervised": dict(utility="field", modifier_grad=True),
    "unsupervised-v3": dict(utility="v3", modifier_grad=True),
    "v3": dict(utility="v3"),
    "v3-expansion": dict(utility="v3", modifier="expansion"),
    "v3-singleton": dict(utility="v3", modifier="expansion", pair_weight=0.0),
    "v3-squared": dict(utility="v3", squared=True),
    "v3-shuffled": dict(utility="v3", shuffled=True),
    "field": dict(utility="field"),
    "field-damped": dict(utility="field", lam=1.0),
    "field-inform": dict(utility="field", inform=0.5),
    "field-shuffled": dict(utility="field", shuffled=True),
    "field-joint": dict(utility="field", joint=True, inputs_grad=True),
    "field-free": dict(utility="field", joint=True, inputs_grad=True, modifier_grad=True),
}
TRAINING = ("squared", "shuffled", "joint", "pair_weight")  # options of an arm that belong to its training, not to the network
CONTROLS = ("constant", "elapsed")
# ways to use the labelled target assets: (what is trained, rank, start). `local` and `random` never see the source: the whole network from scratch, or heads on random features
TUNED = {"frozen": ("frozen", None, "pretrained"), "lora8": ("lora", 8, "pretrained"), "lora16": ("lora", 16, "pretrained"), "final": ("final", None, "pretrained"),
         "full": ("full", None, "pretrained"), "local": ("full", None, "scratch"), "random": ("frozen", None, "scratch")}

DEFAULT = dict(
    name=None,
    seeds=list(SEEDS),
    data=dict(root="${P14_STATE}/data", datasets=[], measured=True, derived="proxy", world="task", assets=8, passes=10, awkward=True, world_seed=17),
    encoders=dict(registry="configs/research/b/encoder_registry.yaml", signal="mantis", image="dinov2", text="qwen3", cache="${P14_STATE}/cache/tokens"),
    model=dict(dim=256, heads=8, layers=6, expansion=1024, slots=4, dropout=0.1, inputs="full", beta=1.0, tau=1.0, checkpointing=False),
    split=dict(role="development", by="asset", folds=None, only=None, held=2, validation=1, strict=True),
    tasks=None,
    batch=dict(assets=4, queries=8),
    mix=dict(SCENARIOS),
    pretrain=dict(epochs=100, patience=8, steps=None, fixed=None, terms=["mask", "retrieval", "next"], patterns=4, controls=[]),
    plain=dict(epochs=40, patience=8, steps=None, fixed=None, tune="frozen"),
    teacher=dict(held=1, groups=None, replays=[0, 1, 2, -1], epochs=None, seeds=1),  # replay 0: what happened, 1..: the training mix, -1..: silent stretches
    gain=dict(epochs=30, patience=8, steps=None, fixed=None),
    routing=dict(betas=[0, 0.5, 1, 2], taus=[0.25, 1, 2], epochs=2),  # every pair is refined this long before the choice; 0: keep model.beta and model.tau
    refine=dict(epochs=20, patience=8, steps=None, fixed=None),
    rates=dict(RATES),
    arms=["plain", "contextual", "quality", "unsupervised", "v3", "v3-shuffled", "field", "field-damped", "field-shuffled"],
    controls=list(CONTROLS),
    calibrate=True,
    scenarios=["natural"],
    transfer=dict(targets=[], budgets=[0, 1, 2, 4, 8], draws=10, epochs=20, methods=["prototypes", "linear"], tuned=[]),
    explain=dict(queries=4, older=4, random=32),
    primary=["life.nonastreda", "wear.nonastreda", "wear.matwi", "damage.matwi", "fault.bearing"],
    comparisons=[["unsupervised", "field"], ["unsupervised-v3", "v3"], ["v3", "field"]],
    amp="off",
    output="${P14_STATE}/runs",
)
FREE = ("mix", "rates")  # maps whose keys are data


def _merge(default, given, path=""):
    out = dict(default)
    for k, v in (given or {}).items():
        if k not in default:
            raise ValueError(f"unknown setting {path}{k}")
        out[k] = _merge(default[k], v, f"{path}{k}.") if isinstance(default[k], dict) and k not in FREE else v
    return out


def _expand(v):
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    if isinstance(v, str) and "${" in v:
        def value(m):
            if m[1] not in os.environ:
                raise ValueError(f"the environment variable {m[1]} is not set (source state-b/env.sh first)")
            return os.environ[m[1]]
        return re.sub(r"\$\{(\w+)\}", value, v)
    return v


class Config:
    """`c.pretrain["epochs"]`; `digest` identifies everything that can change a number, so not the places on this machine."""

    def __init__(self, given):
        raw = _merge(DEFAULT, given)
        problems = [f"{k} is needed" for k in ("name",) if not raw[k]] + ([] if raw["data"]["datasets"] else ["data.datasets is empty"])
        problems += [f"unknown arm {a}" for a in raw["arms"] if a not in ARMS] + [f"unknown control {a}" for a in raw["controls"] if a not in CONTROLS]
        problems += [f"comparison {c} needs two arms" for c in raw["comparisons"] if len(c) != 2]
        problems += [f"unknown scenario {v}" for v in raw["scenarios"] if not TESTED.fullmatch(v)]
        if not 1 <= raw["pretrain"]["patterns"] <= 4:
            problems.append("pretrain.patterns is 1 to 4")
        if raw["amp"] not in ("off", "bf16"):
            problems.append("amp is off or bf16")
        problems += [f"unknown way to adapt {v}" for v in raw["transfer"]["tuned"] if v not in TUNED] + [f"unknown probe {v}" for v in raw["transfer"]["methods"] if v not in ("prototypes", "linear")]
        s = raw["split"]
        if s["by"] not in ("asset", "device", "setting", "dataset"):
            problems.append("split.by is asset, device, setting or dataset")
        if s["by"] != "asset" and s["folds"] is not None:
            problems.append("split.folds belongs to split.by: asset; otherwise every group is one fold")
        if s["folds"] is None and s["role"] == "outer":
            problems.append("an outer split needs folds")
        if problems:
            raise ValueError("; ".join(problems))
        self.raw = raw
        body = {k: v for k, v in raw.items() if k != "output"}
        body = dict(body, data={k: v for k, v in raw["data"].items() if k != "root"}, encoders={k: v for k, v in raw["encoders"].items() if k != "cache"})
        self.digest = common.contracts.digest(body)
        self.values = _expand(raw)

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("values", {}):
            raise AttributeError(name)
        return self.values[name]

    def variants(self, kind):
        """Versions of a recording that this campaign can read: as it is, with hidden parts for pretraining, and damaged ones where a scenario uses them"""
        hidden = [f"hide{i + 1}" for i in range(self.values["pretrain"]["patterns"])] if self.values["pretrain"]["epochs"] else []
        ways = dict(signal=("noise10", "noise20"), image=("blur1", "blur3"), text=())[kind]
        always, named = self.values["mix"].get("corruption", 0) > 0, {s.split("_")[-1] for s in self.values["scenarios"] if s.startswith("corrupt")}
        return ["clean", *hidden, *(v for v in ways if always or v in named)]

    def schedule(self, stage, epochs=None):
        v = self.values[stage]
        return Schedule(epochs=epochs or v["epochs"], patience=v["patience"], rates=tuple(self.values["rates"].items()), fixed=v["fixed"], steps=v["steps"], amp=self.values["amp"])


def load(path):
    with open(Path(path), encoding="utf-8") as f:
        return Config(yaml.safe_load(f))
