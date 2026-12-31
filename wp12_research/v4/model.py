"""The assembled model of one arm and the factory that builds it (V4, I.1).

    build_model(settings, fit)       a model of a named arm for one fitted scope; anything incomplete is refused
    warm_start(model, state, ...)    named tensors of another version, by an explicit list, with a report; never silent
    restore(model, content, ...)     strict resume of the same version, scope and settings

`fit` is a FitRegistry: everything that was fitted on the training tools before V4 starts, with its units and the digest of the features. The
labels never reach this module.
"""

import dataclasses
from dataclasses import dataclass, field

import torch
from torch import nn

from p14_common.contracts import ContractError, digest

from ..observations import SOURCES
from . import VERSION
from .dynamics import Design, Dynamics
from .emissions import SCALE, Emission
from .filter import Filter, Settings
from .history import WIDTH, Branches, History
from .objectives import Baseline, LongStep
from .posterior import How, Proposal
from .state import Scales

UNITS = dict(wear="um", exposure="ks", rate="um/ks")


@dataclass(frozen=True)
class FitRegistry:
    """What the training tools gave before V4: references and scales, all from the fit scope alone."""
    dataset: str
    scope: str  # digest of the FitScope
    assets: tuple  # names of the training tools
    features: str  # digest of the reader stage whose readings the model sees
    store: str  # digest of the raw feature store
    width: int  # numbers per reading that the graph takes
    contexts: int = 0
    scales: Scales = Scales()
    w0: tuple = (15.0, 6.0)
    grade: tuple = (8.0, 5.0)  # sd in um and degrees of freedom of a raw wear reading
    baseline: tuple = ((0.0,) * 3,) * 3
    units: dict = field(default_factory=lambda: dict(UNITS))

    @property
    def digest(self):
        return digest(dataclasses.asdict(self))


class Model(nn.Module):
    """history (graph and guide), branches, dynamics, emission, proposal, critic; `long_step` only where an arm trains it."""

    PARTS = ("history", "branches", "dynamics", "emission", "proposal", "critic", "long_step")

    def __init__(self, settings, fit):
        super().__init__()
        self.settings, self.fit_registry = settings, fit
        s, e, h = SOURCES[fit.dataset], settings["emission"], settings["history"]
        self.sources, self.scale = s, SCALE
        self.history = History(fit.dataset, fit.width, fit.contexts, h["encoder"], h["guide"], h["window"], h["dropout"], levels_only=not e["rate_evidence"])
        self.dynamics = Dynamics(Design(contexts=fit.contexts, **settings["model"]), fit.scales, fit.w0)
        self.emission = Emission(e["kind"], len(s.names), s.families, fit.baseline, e["components"], e["rank"], e["nu"], e["floor"], e["lasting"], e["rate_evidence"], e["calibration"])
        self.branches = Branches(self.emission.size, fit.width - WIDTH + 4, self.emission.families)
        self.proposal = Proposal(self.dynamics, settings["posterior"]["tilt"]) if settings["posterior"]["kind"] == "learned" else None
        self.critic = Baseline() if settings["estimator"] == "variational" else None
        self.long_step = LongStep() if settings["losses"]["weights"]["resolution"] else None

    def filter(self, settings=Settings()):
        if self.proposal is None:
            settings = dataclasses.replace(settings, how=dataclasses.replace(settings.how, guided=False))
        return Filter(self.dynamics, self.emission, self.proposal, settings, self.fit_registry.grade)

    def final(self, particles=None, **more):
        """The filter of a forecast: joint mixture proposal, resampling, no gradient."""
        f = self.settings["filter"]
        return self.filter(Settings(particles or f["particles"], f["threshold"], **dict(how=How()) | more))

    def parts(self):
        return {n: m for n in self.PARTS if (m := getattr(self, n)) is not None}

    def count(self):
        """Parameters of every part, trainable and not."""
        return {n: dict(trainable=sum(p.numel() for p in m.parameters() if p.requires_grad), frozen=sum(p.numel() for p in m.parameters() if not p.requires_grad)) for n, m in self.parts().items()}


REQUIRED = ("model", "history", "emission", "posterior", "route", "estimator", "filter", "losses", "version")


def build_model(settings, fit, features=None, scope=None, seed=17, dtype=torch.float32):
    """A new model. settings: config.Config.arm(name). features, scope: digests that the caller expects; the registry has to agree with them."""
    if not isinstance(settings, dict) or settings.get("version") != VERSION:
        raise ContractError(f"build_model makes arms of version {VERSION}; arms of V3 run through wp12_research.train")
    lost = [k for k in REQUIRED if k not in settings]
    if lost:
        raise ContractError(f"the settings of the arm lack {lost}; name an arm of arms.yaml")
    if not isinstance(fit, FitRegistry):
        raise ContractError("build_model needs what was fitted on the training tools")
    if fit.units != UNITS:
        raise ContractError(f"units {fit.units} are not {UNITS}; convert before fitting, never inside a model")
    if not fit.features or features is not None and fit.features != features:
        raise ContractError("the readings behind the registry are not the ones that were verified")
    if scope is not None and fit.scope != scope:
        raise ContractError("the registry was fitted on other tools")
    torch.manual_seed(seed)
    model = Model(settings, fit)
    return model.double() if dtype == torch.float64 else model


# checkpoints

def content(model, arm, stage, seed, optimizer=None, **about):
    """What is stored of a stage."""
    return dict(version=VERSION, arm=arm, stage=stage, seed=seed, settings=digest(model.settings), registry=model.fit_registry, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                optimizer=None if optimizer is None else optimizer.state_dict(), units=dict(UNITS), about=about)


def restore(model, stored, arm, stage=None, optimizer=None):
    """Strict resume: the same version, arm, settings, scope and every tensor. Anything else is a transfer and goes through warm_start."""
    for name, want, got in (("version", VERSION, stored.get("version")), ("arm", arm, stored.get("arm")), ("settings", digest(model.settings), stored.get("settings")),
                            ("units", UNITS, stored.get("units")), ("registry", model.fit_registry.digest, getattr(stored.get("registry"), "digest", None)), *([("stage", stage, stored.get("stage"))] if stage else [])):
        if want != got:
            raise ContractError(f"the checkpoint has another {name}")
    mine, theirs = model.state_dict(), stored["state"]
    lost, extra = sorted(set(mine) - set(theirs)), sorted(set(theirs) - set(mine))
    if lost or extra or any(mine[k].shape != v.shape for k, v in theirs.items()):
        raise ContractError(f"a partial checkpoint: missing {lost[:3]}, unknown {extra[:3]}, or other shapes")
    model.load_state_dict(theirs, strict=True)
    if optimizer is not None:
        if stored["optimizer"] is None:
            raise ContractError("the checkpoint holds no optimiser")
        optimizer.load_state_dict(stored["optimizer"])
    return model


GRAPH = tuple(("history.encoder." + n, n) for n in ("enter.0", "enter.2", "source", "time", "questions", "context", "trust", "layers", "leave"))


def warm_start(model, state, allowed, assets):
    """Copy named tensors of an older model. allowed: pairs (prefix here, prefix there); nothing else is taken, whatever fits. assets: names of
    the tools behind the old weights; they have to be training tools of this fit. The optimiser of the caller starts anew.

    Returns the initialisation report."""
    own = set(model.fit_registry.assets)
    if not set(assets) <= own:
        raise ContractError(f"the old weights have seen {sorted(set(assets) - own)}, which this model may not have seen")
    mine, report = model.state_dict(), dict(copied=[], shape=[], absent=[], untouched=0)
    taken = set()
    with torch.no_grad():
        for here, there in allowed:
            found = {k: v for k, v in state.items() if k == there or k.startswith(there + ".")}
            if not found:
                report["absent"].append(there)
            for k, v in found.items():
                target = here + k[len(there):]
                if target not in mine or mine[target].shape != v.shape:
                    report["shape"].append(dict(tensor=k, target=target, there=list(v.shape), here=list(mine[target].shape) if target in mine else None))
                    continue
                mine[target].copy_(v)
                taken.add(target)
                report["copied"].append(dict(tensor=k, target=target, numbers=int(v.numel())))
    report["untouched"] = len(mine) - len(taken)
    if not taken:
        raise ContractError("nothing was copied; a warm start without a tensor is a cold one")
    return report
