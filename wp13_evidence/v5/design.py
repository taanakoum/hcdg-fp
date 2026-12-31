"""What is compared, and which fits the comparisons share.

An arm is a chain of stages. A stage is identified by the settings that can change its result and by the stage before it, so two arms that differ only later
use the same fit. `chain` writes a setting that has no influence yet with its neutral value; that is what makes the sharing visible to a digest.
"""

import dataclasses
from dataclasses import dataclass, field

from .model import Config
from .objectives import WEIGHTS

V4 = dict(dim=256, layers=6, expansion=1024, decoder=2, graph=3, experts=1, routing="attention")
LARGE = dict(dim=512, layers=12, expansion=2048, decoder=4, graph=4, experts=8)
SILENT = dict(signal="none", local=False)
BARE = dict(SILENT, routing="none", experts=1, graph=0, decoder=2, domain=False)
STAGES = ("ssl", "task", "utility", "route", "domain", "joint")
OFF = {k: 0.0 for k in ("balance", "diversity")}
LOST = ("feed_without_0", "feed_without_1", "feed_without_2")  # only a recording whose feed was lost has a clause in its place, so only here can text matter


@dataclass(frozen=True)
class Arm:
    question: str
    tier: int  # 1: the registered comparisons; 2: the comparisons that the specification demands; 3: further checks; 4: comparisons of encoders and pretraining, with one seed
    model: dict = field(default_factory=dict)  # what differs from V5 Base
    labels: str | None = "teachers"  # shuffled, one (a single teacher), family (attention teachers only), shapley; None: the utility learns from the task loss alone
    weights: dict = field(default_factory=dict)  # of the objective, where they differ
    stages: tuple = STAGES
    legacy: str | None = None  # an arm of V3, run by the code of V3
    tasks: tuple = ()  # the only tasks it learns; none: all
    tune: str = "full"  # how much of the history the joint step may change
    censoring: bool = False  # labels at a horizon count by the inverse chance of still being observed
    readers: dict = field(default_factory=dict)  # kind -> (encoder that replaces the registered one, width of its tokens); teachers and labels stay the same
    pretext: dict = field(default_factory=dict)  # of the pretraining and of its share in the joint step. terms: the only tasks; apart: every source learns from its own recordings alone; sources: only these are read; shuffled: partners of other passes
    text: str | None = None  # what is left of a clause: none (it never arrives), settings (that it is there and under which conditions), numbers (these and its numbers with their units)
    matched: bool = False  # its depth gives it as many operations as V5 needs; the stage profile counts them (`arms.flop_layers`), and no farm starts its wave without the number
    scenarios: tuple = ()  # further scenarios, where the question of the arm shows only there
    after: str | None = None  # no fit of its own: a small network on top of the finished arm of this name
    against: str = "v5"


ARMS = {
    # controls and candidates
    "plain": Arm("the network of V3 with ordinary attention", 1, legacy="plain", against="v5"),
    "v3": Arm("V3 as it was registered", 1, legacy="v3", against="v5"),
    "field": Arm("the evidence field of Amendment 1", 1, legacy="field", against="v5"),
    "v4": Arm("graph, three-way decomposition and a bounded change of the attention", 1, V4),
    "v5": Arm("the primary candidate", 1, against="v5-free"),
    "v5-free": Arm("the same network and as many updates, but no gain label", 1, dict(faithful=False), labels=None),
    "v5-plain": Arm("V5 history with ordinary attention and one law: nothing is said about a source", 1, BARE, labels=None),
    "v5-dense": Arm("the same as v5-plain with the number of parameters of V5", 1, dict(BARE, layers=17), labels=None),
    "v5-dense-flops": Arm("the same as v5-plain with the number of operations of V5", 2, BARE, labels=None, matched=True),
    "v5-large": Arm("scaling", 1, LARGE),
    # what the labels are worth
    "v5-shuffled": Arm("gains of other queries as labels", 2, labels="shuffled"),
    "v5-one-teacher": Arm("labels of one teacher", 2, labels="one"),
    "v5-one-family": Arm("labels of the attention teachers only", 2, labels="family"),
    "v5-shapley": Arm("a source is worth its Shapley share of the whole benefit, whatever else is known", 2, dict(effects="none"), labels="shapley", weights=dict(interaction=0.0, reconstruction=0.0)),
    "v5-quality": Arm("one number per source and task from its quality, by the task loss", 2, dict(signal="quality", local=False), labels=None),
    "v5-reliability": Arm("one number per source for all tasks", 2, dict(signal="reliability", local=False), labels=None),
    "v5-silent": Arm("experts and router that hear nothing about the sources", 2, SILENT, labels=None),
    "v5-censored": Arm("sensitivity: labels at a horizon weighted by the inverse chance of still being observed, at most 10", 2, censoring=True),
    # the law of the gain
    "v5-gaussian": Arm("one normal law", 2, dict(law="gaussian")),
    "v5-mse": Arm("a point forecast", 2, dict(law="mse")),
    "v5-flow": Arm("a spline flow", 2, dict(law="flow")),
    "v5-hurdle": Arm("a mass at zero for ties", 2, dict(law="hurdle")),
    # terms and graph
    "v5-nograph": Arm("no evidence graph", 2, dict(graph=0, decoder=2)),
    "v5-noeffects": Arm("no terms of pairs and triples", 2, dict(effects="none")),
    "v5-pairs": Arm("pairs without the triple", 3, dict(highest=2)),
    "v5-rank16": Arm("the pair network of V3 on the new nodes", 2, dict(effects="rank16", highest=2)),
    "v5-exact-graph": Arm("every recording is a node", 3, dict(latest=None)),
    # fusion
    "v5-frozen": Arm("the utility stays as the teachers left it and nothing is trained jointly", 2, stages=STAGES[:4]),
    "v5-open": Arm("the task loss may change the utility", 2, dict(faithful=False)),
    "v5-history-frozen": Arm("the joint step leaves the history as pretraining made it", 2, tune="frozen"),
    "v5-history-final": Arm("the joint step changes its last block only", 2, tune="final"),
    "v5-history-lora8": Arm("maps of rank 8 in its attention", 2, tune="lora8"),
    "v5-history-lora16": Arm("maps of rank 16 in its attention", 2, tune="lora16"),
    "v5-native-final": Arm("the joint step also changes the last block of the pretrained encoders of signals, images and clauses", 2, dict(native="final")),
    "v5-native-lora8": Arm("maps of rank 8 in the attention of these encoders", 2, dict(native="lora8")),
    "v5-native-lora16": Arm("maps of rank 16 in the attention of these encoders", 2, dict(native="lora16")),
    "v5-equal": Arm("all experts weigh the same", 2, dict(weights="equal")),
    "v5-top2": Arm("the two best experts, gradient of all", 2, dict(weights="top2")),
    "v5-top2-hard": Arm("the two best experts, gradient of the two", 2, dict(weights="top2-hard")),
    "v5-one-expert": Arm("one law", 2, dict(experts=1)),
    "v5-unkeyed": Arm("the utility reaches the router but not the keys of the experts", 3, dict(keyed=False)),
    "v5-nobalance": Arm("without the penalty on unequal use", 3, weights=dict(balance=0.0)),
    "v5-nodiversity": Arm("without the penalty on alike experts", 3, weights=dict(diversity=0.0)),
    "v5-nopenalty": Arm("without both", 3, weights=OFF),
    "v4-inform": Arm("informativeness as another input of the bounded modifier", 3, dict(V4, inform=0.5), against="v4"),
    # domains
    "v5-nodomain": Arm("no domain code", 2, dict(domain=False, local=False)),
    "v5-nolocal": Arm("a code without the local correction", 3, dict(local=False)),
    # history and evidence
    "v5-release": Arm("order of release instead of time", 2, dict(history="release")),
    "v5-latent": Arm("stochastic evidence", 2, dict(evidence=True)),
    "v5-cde": Arm("a neural controlled differential equation instead of the blocks", 3, dict(history="cde")),
    # encoders
    "v5-nossl": Arm("no pretraining and no pretext losses: the history learns from the first task losses on", 2, weights=dict(ssl=0.0), stages=STAGES[1:]),
    "v5-ssl-apart": Arm("source-specific pretraining: what was hidden in a recording, from recordings of the same source alone", 4, pretext=dict(terms=["mask"], apart=True)),
    "v5-ssl-shuffled": Arm("control: partners of other passes in the pretext task of pairs", 4, pretext=dict(shuffled=True)),
    **{f"v5-ssl-source{i}": Arm(f"control: the pretext tasks read source {i} alone; assets without it teach nothing there", 4, pretext=dict(sources=[i])) for i in range(3)},
    # what a forecast could know without looking at a recording
    "v5-clock": Arm("control: only the clocks of the recordings", 2, dict(inputs="clock")),
    "v5-metadata": Arm("control: only settings, kind and quality of the recordings", 4, dict(inputs="metadata")),
    "v5-no-exposure": Arm("control: without the exposure so far", 2, dict(inputs="no_exposure")),
    "v5-multiscale": Arm("signals through patches of 32, 128 and 512 ms that are trained here, instead of Mantis", 2, readers=dict(signal=("multiscale", 256))),
    "v5-patches": Arm("images through plain pixel patches that are trained here, instead of DINOv2", 4, readers=dict(image=("patches", 588))),
    "v5-words": Arm("text through hashed words that are trained here, instead of Qwen3", 4, readers=dict(text=("words", 64)), scenarios=LOST),
    "v5-text-none": Arm("no clause ever arrives", 4, text="none", scenarios=LOST),
    "v5-text-settings": Arm("of a clause only its settings: neither words nor numbers", 4, text="settings", scenarios=LOST),
    "v5-text-numbers": Arm("of a clause only its settings and its numbers with their units: no words", 4, text="numbers", scenarios=LOST),
    # decoders
    "v5-life-grid": Arm("hazards on bins of 60 s", 2, dict(decoder_life="grid")),
    "v5-life-flow": Arm("a spline flow of log life", 2, dict(decoder_life="flow")),
    "v5-long-clock": Arm("time features of the hazard at 10 to 10,000 s instead of 1 to 1000 s", 3, dict(long_clock=True)),
    "v5-wear-flow": Arm("a spline flow of wear", 3, dict(wear="flow")),
    # on top of a finished network
    "subset-loss": Arm("adapted from COVA-MTL: the cheapest subset whose predicted loss is near that of all", 2, after="v5-plain", against="v5"),
    "impute-diffusion": Arm("missing embeddings by diffusion", 2, after="v5", against="v5"),
    "impute-matching": Arm("missing embeddings by flow matching", 2, after="v5", against="v5"),
    "life-matching": Arm("lifetime by flow matching on complete lives only", 2, after="v5", against="v5"),
}

SINGLE = ("life.nonastreda", "wear.nonastreda", "wear.matwi", "damage.matwi", "fault.bearing")
ARMS |= {f"single-{t.replace('.', '-')}": Arm(f"v5-plain that learns nothing but {t}, on the same pretraining", 2, BARE, labels=None, tasks=(t,), against="v5-plain") for t in SINGLE}

SHARED = "shared"  # name of the network of a step that several arms may use
NAMES = (*ARMS, SHARED)
VARIANTS = {  # another use of a finished arm, without a fit of its own: name -> (arm, options of the forecast)
    "v5-code": ("v5", dict(code="training")),  # the domain code of the training assets of the same data set instead of the prior
    "v5-silenced": ("v5", dict(beta=0.0)),  # nothing is said about the sources any more and all experts weigh the same
    "v5-draws64": ("v5", dict(draws=64)),  # twice the draws of the code: is 32 enough?
    "v5-latent-draws64": ("v5-latent", dict(draws=64)),  # the same for the stochastic evidence
}

# settings that can change the result of a stage; a later stage adds to those of the earlier ones
HISTORY = ("dims", "dim", "heads", "layers", "expansion", "slots", "dropout", "native_signal", "inputs", "history")
TASK = HISTORY + ("decoder", "graph", "latest", "experts", "decoder_life", "long_clock", "wear")
UTILITY = TASK + ("effects", "highest", "signal", "law", "evidence")
ROUTE = UTILITY + ("routing", "weights", "temperature", "keyed", "expert_dropout", "beta", "lam", "tau", "inform", "draws")
DOMAIN = ROUTE + ("domain", "local")
JOINT = DOMAIN + ("faithful", "native")
RUNTIME = ("arm", "checkpointing", "inputs_grad")  # a name, a saving of memory, and what the joint stage sets itself
KEYS = dict(ssl=HISTORY, task=TASK, utility=UTILITY, route=ROUTE, domain=DOMAIN, joint=JOINT)
PARTS = dict(ssl=("ssl",), task=("tasks",), utility=("gain", "interaction", "reconstruction", "info", "variance", "latent"), route=("tasks", "balance", "diversity"),
             domain=("tasks", "gain", "latent"), joint=tuple(WEIGHTS))  # weights of the objective that a stage reads
NEUTRAL = {f.name: f.default for f in dataclasses.fields(Config) if f.name not in ("arm", "dims")}


def check():
    """Every setting belongs to a stage, and every arm can be built"""
    known = {f.name for f in dataclasses.fields(Config)}
    lost = known - set(JOINT) - set(RUNTIME)
    if lost:
        raise ValueError(f"no stage knows of {sorted(lost)}")
    for n, a in ARMS.items():
        if not a.legacy:
            Config(arm=n, **a.model)
        if a.after and a.after not in ARMS or a.against not in ARMS or any(v in ARMS or of not in ARMS for v, (of, _) in VARIANTS.items()):
            raise ValueError(f"{n} names an arm that does not exist")


def settings(model, stage):
    """The model section of a stage: settings without influence have their neutral value"""
    full = dict(NEUTRAL, **model)
    out = dict(NEUTRAL, dims=model["dims"], **{k: full[k] for k in KEYS[stage] if k != "dims"})
    silent = full["signal"] == "none"
    out["domain"], out["local"] = (full["domain"], full["local"]) if stage in ("domain", "joint") else (False, False)
    if stage == "ssl":
        return {k: out[k] for k in HISTORY}
    if stage == "task":
        # all experts weigh the same and nothing is said about a source, except where that is all the arm ever does: then its router learns here
        out["routing"] = "experts" if full["routing"] == "experts" else "none"
        if silent:
            out |= {k: full[k] for k in ("weights", "temperature", "expert_dropout")} | dict(signal="none")
    if stage == "utility" and full["routing"] != "experts":
        out["routing"] = full["routing"]
    if stage in ("task", "utility") and not silent:
        out["expert_dropout"] = full["expert_dropout"] if stage == "task" else 0.0
    if stage in ("utility", "route", "domain") and not full["faithful"] and full["signal"] != "none":
        out["faithful"] = "joint only"  # resolved by `chain`, which knows whether there are labels
    if stage == "utility" and full["evidence"]:
        out["draws"] = full["draws"]
    if stage != "joint" and full["weights"].startswith("top2"):
        out["weights"] = "learned"  # dense routing first; only the last step is sparse
    return out


@dataclass(frozen=True)
class Step:
    """One fit: what it needs to be, not where it is"""
    stage: str
    model: dict
    labels: str | None
    weights: dict
    tasks: tuple = ()
    tune: str = "full"
    text: str | None = None
    pretext: dict = field(default_factory=dict)

    @property
    def more(self):
        """What a row says only where it is not the usual"""
        return (dict(tasks=list(self.tasks)) if self.tasks else {}) | (dict(tune=self.tune) if self.tune != "full" else {}) | (dict(text=self.text) if self.text else {}) | self.pretext


def chain(name, base, weights=None, layers=None):
    """[Step] of an arm. base: settings that hold for the whole campaign (dims, native_signal, dropout, ...); weights: the objective of the campaign; layers: the counted depth of an arm that is matched by its operations"""
    a = ARMS[name]
    if a.legacy or a.after:
        raise ValueError(f"{name} is not a chain of V5 stages")
    model, weights, out = {**NEUTRAL, **base, **a.model}, dict(weights or WEIGHTS, **a.weights), []
    if a.matched:
        if not layers:
            raise ValueError(f"nobody has counted how deep {name} has to be: `flop_layers` in the profile belongs into arms.flop_layers")
        model["layers"] = int(layers)
    for k, (n, width) in a.readers.items():
        if n != model["native_signal"]:  # in a fixture everything is read this way already
            model |= dict(dims=dict(model["dims"], **{k: width})) | (dict(native_signal=n) if k == "signal" else {})
    free, silent = a.labels is None and model["signal"] != "none", model["signal"] == "none"
    for stage in a.stages:
        if stage == "utility" and silent and not model["graph"] or stage == "domain" and not model["domain"]:
            continue  # nothing there to train
        m = settings(model, stage if not (free or silent) or stage != "utility" else "route")  # a utility that learns from the task loss sees the router as well
        if stage != "ssl":
            m["faithful"] = model["faithful"] if stage == "joint" or free else True
        kind = "warm" if stage == "utility" and (free or silent) else stage
        labels = a.labels if stage in ("utility", "domain", "joint") else None
        out.append(Step(kind, m, labels, {k: float(weights[k]) for k in PARTS["route" if kind == "warm" else stage]},
                        a.tasks if stage != "ssl" else (), a.tune if stage == "joint" else "full", a.text, a.pretext if stage == "ssl" else {}))
    return out


check()
