"""The versioned settings of V4 and their schema (V4, table of part I).

Five files are read as one: full, arms, folds, losses, hardware. A field that the schema does not know, a missing one, a wrong type or an arm
that does not exist is an error. An arm is the full configuration with one named change; that it is one change is checked here.
"""

import copy
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from p14_common.contracts import ContractError, digest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "configs/research/a/v4/schema.json"
KINDS = dict(object=dict, array=list, string=str, boolean=bool, null=type(None))


BRANCHES = tuple(("losses", "weights", n) for n in ("resid", "rank", "align"))


@lru_cache(maxsize=1)
def schema():
    return json.loads(SCHEMA.read_text(encoding="utf-8"))


def check(value, rule, where):
    """Raise ContractError at the first disagreement with the schema."""
    def bad(why):
        raise ContractError(f"{where}: {why}")
    if "enum" in rule:
        if value not in rule["enum"] or isinstance(value, bool) != any(isinstance(v, bool) for v in rule["enum"] if v == value):
            bad(f"{value!r} is none of {rule['enum']}")
        return
    kinds = rule.get("type")
    if kinds is None:
        return
    for kind in kinds if isinstance(kinds, list) else [kinds]:
        if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool) or kind == "integer" and isinstance(value, int) and not isinstance(value, bool) or kind in KINDS and isinstance(value, KINDS[kind]):
            break
    else:
        bad(f"{value!r} is not of type {kinds}")
    if "minimum" in rule and value < rule["minimum"] or "above" in rule and value <= rule["above"]:
        bad(f"{value!r} is too small")
    if isinstance(value, dict):
        known = rule.get("properties", {})
        lost, extra = [k for k in rule.get("required", ()) if k not in value], [k for k in value if k not in known and "values" not in rule]
        if lost or extra:
            bad(f"missing {lost}, unknown {extra}")
        for k, v in value.items():
            check(v, known.get(k, rule.get("values", {})), f"{where}.{k}")
    if isinstance(value, list):
        for i, v in enumerate(value):
            check(v, rule.get("items", {}), f"{where}[{i}]")


def merged(base, change, where="change"):
    """base with the given leaves replaced. A leaf that base does not have is an error, apart from a rival."""
    out = copy.deepcopy(base)
    for k, v in change.items():
        if k not in out and k != "rival":
            raise ContractError(f"{where}: there is no setting {k!r}")
        out[k] = merged(out[k], v, f"{where}.{k}") if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def leaves(change, prefix=()):
    return [p for k, v in change.items() for p in (leaves(v, (*prefix, k)) if isinstance(v, dict) else [(*prefix, k)])]


@dataclass(frozen=True)
class Config:
    path: Path
    full: dict
    arms: dict
    folds: dict
    losses: dict
    hardware: dict

    @property
    def main(self):
        return self.arms["main"]

    def arm(self, name):
        """The complete settings of an arm: {model, history, emission, posterior, route, estimator, filter, losses, folds, rival, version}."""
        if not name or name not in self.arms["arms"]:
            raise ContractError(f"unknown arm {name!r}; known are {', '.join(self.arms['arms'])}")
        a = self.arms["arms"][name]
        if a["version"] != "4":
            return dict(version=a["version"], change=copy.deepcopy(a["change"]), upstream=self.full["upstream"])
        base = {k: self.full[k] for k in ("model", "history", "emission", "posterior", "route", "estimator", "filter")} | dict(losses={k: v for k, v in self.losses.items() if k != "schema"},
                                                                                                                              cross={k: self.folds[k] for k in ("nested", "monitor", "refit")})
        out = merged(base, a["change"], f"arm {name}")
        check(dict(self.full, **{k: out[k] for k in out if k not in ("losses", "cross")}), schema()["full"], f"arm {name}")
        check(dict(out["losses"], schema=self.losses["schema"]), schema()["losses"], f"arm {name}: losses")
        return dict(out, version="4")

    def identity(self, name):
        """Digest of everything that determines the fitted arm. The device and the size of the chunks are no part of it."""
        return digest([self.arm(name), self.hardware["networks"], upstream(self)])


SHORT = dict(synthetic=1, observation=1, proposal=1, joint=1, final=1)


def fixture(config):
    """The same arms on made-up tools with next to no training: every stage runs in minutes on a processor. Its results say nothing about a tool. The
    digests of its rows differ from those of the real settings, so the two can never be mixed up."""
    out = copy.deepcopy(config)
    out.full.update(dataset="synthetic-positive", upstream="../v4-fixture.yaml", seeds=[17], draws=64, filter=dict(particles=48, threshold=0.5))
    out.folds.update(monitor=1, splits="fixture", folds={})
    out.losses.update(updates=2, paths=12, event_paths=6, reference_batches=1, reference_particles=24, tools=2, landmarks=2, particles=dict(first=12, last=12), stages={k: dict(v, epochs=SHORT[k]) for k, v in out.losses["stages"].items()})
    out.losses["rival"].update(epochs=dict(synthetic=1, imputed=1, tuned=1, survival=2), updates=2, batch=8, each=2, tuned=dict(landmarks=2, paths=4, updates=1), reverse=dict(train=2, forecast=2))
    out.hardware.update(device="cpu", checkpoint_gradients=False)
    return out


def upstream(config):
    """The V3.1 configuration behind the readers."""
    return yaml.safe_load((config.path.parent / config.full["upstream"]).read_text(encoding="utf-8"))


def read(path):
    """Config from the main file and the four beside it."""
    path = Path(path).resolve()
    load = lambda p: yaml.safe_load(Path(p).read_text(encoding="utf-8"))
    full = load(path)
    check(full, schema()["full"], path.name)
    if "rival" in full:
        raise ContractError("a rival is an arm, not the main model")
    rest = {k: load(path.parent / full["files"][k]) for k in ("arms", "folds", "losses", "hardware")}
    for k, v in rest.items():
        check(v, schema()[k], full["files"][k])
    out = Config(path, full, **rest)
    arms = rest["arms"]["arms"]
    if out.main not in arms or arms[out.main]["change"] or arms[out.main]["version"] != "4" or full["name"] != out.main:
        raise ContractError("the main arm has to be the full configuration itself")
    for n, a in arms.items():
        if a["against"] is not None and a["against"] not in arms:
            raise ContractError(f"arm {n} is compared with an unknown arm")
        if a["version"] == "4":
            out.arm(n)
            base = arms[a["against"]]["change"] if a["against"] and arms[a["against"]]["version"] == "4" else {}
            part = lambda k: ("losses", "weights", "branches") if k in BRANCHES else k  # the three terms of the history branches are one part of the model
            new = {part(k) for k in set(leaves(a["change"])) - set(leaves(base))}
            if n != out.main and len(new - {("model", "max_step")}) != 1:
                raise ContractError(f"arm {n} changes {sorted(new)}; a comparison changes one thing")
    return out
