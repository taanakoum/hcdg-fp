"""Configuration of a V5 campaign: one main file that names four others (arms, folds, losses, hardware). Every key is checked; an unknown one is an error.

Two digests. `digest` covers what can change the number of any single fit: data, encoders, sizes, objective, folds. The lists of arms, seeds, waves and scenarios
and everything about the machine stay outside, so a longer list or another partition finds the finished fits again.
"""

import copy
from pathlib import Path

import yaml

from .. import common
from ..config import _expand, _merge
from ..history import SCENARIOS, TESTED
from ..optim import RATES, SEEDS, Schedule
from . import design
from .explain import OPTIONS
from .objectives import WEIGHTS
from .train import EPOCHS, GRID

PARTS = ("arms", "folds", "losses", "hardware")
MAIN = dict(
    version="v5",
    name=None,
    fixture=False,  # a tiny run that shows that everything works; its numbers mean nothing and its networks are not the registered ones
    include={k: f"{k}.yaml" for k in PARTS},
    data=dict(root="${P14_STATE}/data", datasets=[], measured=True, derived="proxy", world="task", assets=8, passes=10, awkward=True, world_seed=17),
    encoders=dict(registry="configs/research/b/encoder_registry.yaml", signal="mantis", image="dinov2", text="qwen3", cache="${P14_STATE}/cache/tokens"),
    model=dict(dropout=0.1, slots=4, inputs="full", shrink=None),  # shrink: sizes that replace those of every arm, for fixtures only
    tasks=None,
    batch=dict(assets=4, queries=8),
    mix=dict(SCENARIOS),
    scenarios=["natural"],  # of every arm
    robustness=[],  # further scenarios of the arms of the first tier
    primary=["life.nonastreda", "wear.nonastreda", "wear.matwi", "damage.matwi", "fault.bearing"],
    output="${P14_STATE}/runs",
)
OTHER = dict(
    arms=dict(run=[], flop_layers=None, waves=[dict(seeds=list(SEEDS), tiers=[1, 2, 3])], controls=["constant", "elapsed"], audit=True, transfer=None, explain=None),  # run: names, or `all` of design.ARMS. flop_layers: depth of `v5-dense-flops`, counted by the stage profile. transfer: `TRANSFER`, for folds that hold out a whole group. explain: `explain.OPTIONS`
    folds=dict(role="outer", by="asset", folds=10, only=None, held=2, validation=1, strict=True, domains="dataset",
               teachers=dict(design="triples", parts=10, groups=None, held=2, seeds=list(SEEDS), concat=1, replays=[0, 1, 2, -1], domains=True)),
    losses=dict(weights=dict(WEIGHTS), epochs=dict(EPOCHS, teacher=40, top=200), patience=8, steps=None, fixed=None, rates=dict(RATES), drawn=8, censoring=False, grid={k: list(v) for k, v in GRID.items()},
                terms=["mask", "retrieval", "next"], patterns=4),
    hardware=dict(amp="bf16", partition="gpua100", gpus=4, cpus=8, hours=24, workers=6, memory_gb=40, reserve_gb=dict(base=5.0, large=10.0, small=3.0), save_every=300, checkpointing=False, cpu_partition="cpu_med"),
)
TRANSFER = dict(arms=["v5"], ways=["zero", "shared", "code", "adapter", "lora8", "lora16", "lora", "final", "full", "local", "twin", "embed"], budgets=[0, 1, 2, 4, 8], draws=5, epochs=30, steps=10)
FREE = ("mix", "rates", "include", "shrink")
SCHEDULED = ("arms", "hardware")  # sections outside the digest
LISTS = ("name", "scenarios", "robustness", "primary", "output", "include")


def _checked(default, given, where):
    try:
        return _merge(default, given, f"{where}.")
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None


class Config:
    """`c.data`, `c.losses["weights"]`, `c.split` (what the splits of V3 read)"""

    def __init__(self, main, parts=None):
        self.raw = _checked(MAIN, main, "main")
        parts = parts or {}
        strange = set(parts) - set(PARTS)
        if strange:
            raise ValueError(f"unknown parts {sorted(strange)}")
        for k in PARTS:
            given = dict(parts.get(k) or {})
            if k == "arms" and given.get("run") == "all":
                given["run"] = list(design.ARMS)
            more, shown = (given.pop("transfer", None), given.pop("explain", None)) if k == "arms" else (None, None)
            self.raw[k] = _checked(OTHER[k], given, k)
            if more is not None:
                self.raw[k]["transfer"] = _checked(TRANSFER, more, "arms.transfer")
            if shown is not None:
                self.raw[k]["explain"] = _checked(OPTIONS, shown, "arms.explain")
        self._check()
        body = {k: v for k, v in copy.deepcopy(self.raw).items() if k not in SCHEDULED + LISTS}
        body["data"].pop("root"), body["encoders"].pop("cache"), body["folds"].pop("only")
        body["amp"] = self.raw["hardware"]["amp"]
        self.digest = common.contracts.digest(body)
        self.values = _expand(self.raw)

    def _check(self):
        r, bad = self.raw, []
        if r["version"] != "v5":
            bad.append("version is v5")
        bad += [f"{k} is needed" for k in ("name",) if not r[k]] + ([] if r["data"]["datasets"] else ["data.datasets is empty"])
        a, f, l, h = (r[k] for k in PARTS)
        bad += [f"unknown arm {n}" for n in a["run"] if n not in design.ARMS] + ([] if a["run"] else ["arms.run is empty"])
        bad += [f"{n} needs the arm {design.ARMS[n].after}" for n in a["run"] if n in design.ARMS and design.ARMS[n].after and design.ARMS[n].after not in a["run"]]
        if a["flop_layers"] is not None and (not isinstance(a["flop_layers"], int) or a["flop_layers"] < 1):
            bad.append("arms.flop_layers is the number that the stage profile counted, or null")
        for w in a["waves"]:
            if set(w) - {"robustness", "only"} != {"seeds", "tiers"} or not w["seeds"] or not w["tiers"] or not isinstance(w.get("robustness", True), bool):
                bad.append(f"a wave has seeds and tiers, and `robustness: false` if the disturbances of the first tier come later; not {w}")
            bad += [f"a wave names {n}, which is not among its tiers" for n in w.get("only", ()) if n not in design.ARMS or design.ARMS[n].tier not in w.get("tiers", ())]
        bad += [f"unknown control {n}" for n in a["controls"] if n not in ("constant", "elapsed")]
        bad += [f"unknown scenario {v}" for v in r["scenarios"] + r["robustness"] if not TESTED.fullmatch(v)]
        if "natural" not in r["scenarios"]:
            bad.append("the scenario natural is needed: everything else is compared with it")
        if f["by"] not in ("asset", "device", "setting", "dataset") or f["domains"] not in ("device", "setting", "dataset"):
            bad.append("folds.by is asset, device, setting or dataset, and folds.domains one of the last three")
        if a["transfer"]:
            from .transfer import CHOICE, NAMES
            t, ways = a["transfer"], a["transfer"]["ways"]
            bad += [f"unknown way to use a support {w}" for w in ways if w not in NAMES] + [f"transfer needs the arm {n}" for n in t["arms"] if n not in a["run"] or design.ARMS[n].legacy or design.ARMS[n].after]
            bad += [f"{n} reads recordings through encoders of its own; a transfer works on the cached tokens" for n in t["arms"] if n in design.ARMS and ("native" in design.ARMS[n].model or design.ARMS[n].readers)]
            if f["by"] == "asset":
                bad.append("a transfer needs folds that hold out a whole data set, device or setting")
            if set(ways) & set(CHOICE) and not set(CHOICE) <= set(ways):
                bad.append(f"the choice between borrowing and not needs both of {CHOICE}")
        if a["explain"]:
            o = a["explain"]
            bad += [f"explain knows no V5 network {n}" for n in o["arms"] if n not in design.ARMS or design.ARMS[n].legacy or design.ARMS[n].after]
            bad += [f"arms.explain.{k} is a number from {least}" for k, least in dict(queries=1, older=0, regions=0, random=1).items() if not isinstance(o[k], int) or o[k] < least]
        t = f["teachers"]
        if t["design"] not in ("triples", "nested"):
            bad.append("teachers.design is triples or nested")
        if t["design"] == "triples" and (f["by"] != "asset" or f["folds"] != t["parts"] or t["parts"] not in (4, 10)):
            bad.append("the triples of teachers need folds by asset and as many parts as folds, 4 or 10")
        if not t["seeds"] or not 0 <= t["concat"] <= len(t["seeds"]):
            bad.append("teachers.seeds is empty or teachers.concat is no number of them")
        if 0 not in t["replays"]:
            bad.append("teachers.replays needs 0, what really happened")
        bad += [f"unknown weight {k}" for k in l["weights"] if k not in WEIGHTS]
        if set(l["epochs"]) != set(OTHER["losses"]["epochs"]):
            bad.append("losses.epochs names other stages")
        if set(l["grid"]) != set(GRID):
            bad.append("losses.grid has beta, lam and tau")
        if h["amp"] not in ("off", "bf16"):
            bad.append("hardware.amp is off or bf16")
        if h["partition"] == "gpu" and h["amp"] == "bf16":
            bad.append("the V100 of the partition gpu have no bf16")
        s = r["model"]["shrink"]
        if s is not None and (not r["fixture"] or set(s) - {"dim", "heads", "layers", "expansion", "draws"}):
            bad.append("model.shrink holds dim, heads, layers, expansion and draws, and only a fixture may use it")
        if bad:
            raise ValueError("; ".join(bad))

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("values", {}):
            raise AttributeError(name)
        return self.values[name]

    @property
    def fixture_run(self):
        """True for a tiny run whose numbers mean nothing"""
        return bool(self.raw["fixture"])

    # what the code of V3 reads

    @property
    def split(self):
        return {k: self.values["folds"][k] for k in ("role", "by", "folds", "only", "held", "validation", "strict")}

    @property
    def replays(self):
        return self.values["folds"]["teachers"]["replays"]

    def schedule(self, stage, steps=None):
        """A control stage has the epochs of the stage that it stands for"""
        l = self.values["losses"]
        return Schedule(epochs=l["epochs"][dict(warm="utility").get(stage, stage)], patience=l["patience"], rates=tuple(l["rates"].items()), fixed=l["fixed"], steps=steps or l["steps"], amp=self.values["hardware"]["amp"])

    def base(self, dims, native):
        """Settings that all arms of the campaign share"""
        m = self.values["model"]
        out = dict(dims=dims, native_signal=native, dropout=m["dropout"], slots=m["slots"], inputs=m["inputs"])
        return out

    def sized(self, model):
        """Sizes of a fixture, if this is one"""
        s = self.values["model"]["shrink"]
        if not s or "dim" not in model:
            return model
        out = dict(model, **{k: v for k, v in s.items() if k in model})
        return dict(out, draws=tuple(out["draws"])) if "draws" in out else out

    def fixture(self, arms=None, amp="off"):
        """The same campaign on tiny synthetic assets: four folds, one seed, one update per fit. It shows that every part runs, and nothing else."""
        r = copy.deepcopy(self.raw)
        names = arms or [n for n in r["arms"]["run"] if design.ARMS[n].tier == 1]
        e = {k: 1 for k in r["losses"]["epochs"]}
        main = {k: r[k] for k in MAIN if k in r} | dict(
            name=f"{r['name']}-fixture", fixture=True, data=dict(r["data"], datasets=["synthetic"], world="task", assets=8, passes=5, awkward=True), scenarios=["natural"], robustness=["silent_2"], tasks=None,
            encoders=dict(r["encoders"], signal="multiscale", image="patches", text="words", cache=None), model=dict(r["model"], dropout=0.0, shrink=dict(dim=32, heads=4, layers=2, expansion=64, draws=[1, 2])),
            batch=dict(assets=2, queries=3), primary=["life.synthetic", "wear.synthetic", "damage.synthetic"])
        teachers = dict(r["folds"]["teachers"], design="triples", parts=4, seeds=r["folds"]["teachers"]["seeds"][:1], concat=1, replays=[0, 1])
        transfer, folds = r["arms"]["transfer"], dict(by="asset", folds=4)
        if r["folds"]["by"] != "asset":  # one of the two machines is the target
            folds, teachers = dict(by="device", folds=None), dict(teachers, design="nested", groups=2, held=1)
            transfer = transfer and dict(transfer, arms=[n for n in transfer["arms"] if n in names], budgets=[0, 1, 2], draws=1, epochs=2, steps=1)
        shown = r["arms"]["explain"]
        shown = shown and dict(shown, arms=[n for n in shown["arms"] if n in names], queries=2, older=1, regions=1, random=4)
        return Config(main, dict(arms=dict(r["arms"], run=names, waves=[dict(seeds=SEEDS[:1], tiers=[1, 2, 3, 4])], flop_layers=2, transfer=transfer, explain=shown),
                                 folds=dict(r["folds"], role="development", only=[0], validation=1, domains="device", teachers=teachers, **folds),
                                 losses=dict(r["losses"], epochs=e, steps=1, fixed=None, drawn=2, grid=dict(beta=[0.0, 1.0], lam=[0.25], tau=[1.0])),
                                 hardware=dict(r["hardware"], amp=amp, workers=1)))

    def legacy(self):
        """The same campaign in the form that V3 reads: its sizes, its stages, these data, folds and schedules"""
        from ..config import Config as Old
        r, l, s = self.raw, self.raw["losses"], self.raw["model"]["shrink"] or {}
        stage = lambda n: dict(epochs=l["epochs"][n], patience=l["patience"], steps=l["steps"], fixed=l["fixed"])
        t = r["folds"]["teachers"]
        old = Old(dict(name=r["name"], data=r["data"], encoders=r["encoders"], tasks=r["tasks"], batch=r["batch"], mix=r["mix"], split={k: r["folds"][k] for k in ("role", "by", "folds", "only", "held", "validation", "strict")},
                       model=dict({k: r["model"][k] for k in ("dropout", "slots", "inputs")}, **{k: v for k, v in s.items() if k != "draws"}), rates=l["rates"],
                       pretrain=dict(stage("ssl"), terms=l["terms"], patterns=l["patterns"]), plain=stage("task"), gain=stage("utility"), refine=stage("route"),
                       teacher=dict(replays=t["replays"], epochs=l["epochs"]["teacher"]), arms=["plain", "v3", "field"], calibrate=False, amp=r["hardware"]["amp"], scenarios=r["scenarios"], output=r["output"]))
        old.values["output"] = self.values["output"]  # the folder may have been given on the command line
        return old

    def variants(self, kind):
        """Versions of the recordings that the campaign can ask for"""
        old = self.legacy()
        old.values["scenarios"] = [*self.values["scenarios"], *self.values["robustness"]]
        return old.variants(kind)


def load(path):
    path = Path(path)
    main = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    include = dict(MAIN["include"], **(main.get("include") or {}))
    strange = set(include) - set(PARTS)
    if strange:
        raise ValueError(f"unknown parts {sorted(strange)}")
    parts = {}
    for k, name in include.items():
        p = path.parent / name
        if not p.exists():
            raise ValueError(f"{p} is missing")
        parts[k] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return Config(main, parts)


def version(path):
    """`v5`, or `v3` for every file without a version: old configurations keep their meaning"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return (raw or {}).get("version", "v3")
