"""SYNTHETIC tools whose truth is declared, and what the pipeline has to find in them (D2, step 2; validation of the memory).

A world is the plain one with one thing changed. In the plain world every tool keeps a speed of its own, the force signal shows wear and the
present speed, the photo shows the wear, sentences repeat both. The changes: wear speeds itself up; the speed follows, late, what the tool went
through; half of the tools are seen by a camera that reads more; tools that wear fast are withdrawn early; recordings get lost more often on a
worn tool; the signal says nothing; the tools to forecast live longer than any tool of the training set. A loan has two data sets: does the wear
law of the other one help where it is similar, and how much harm does it do where it is foreign?

Every check names two treatments, the world, the score and what must come out: `found` where the change is there, `not found` where it is not.
One cohort is ten tools to learn from and eight others to forecast; a treatment is found better if the 95% interval of the paired gain over
the eight lies above zero. The share of cohorts in which that happens is the recovery, or the false-positive rate.

No number made here is evidence about a real tool."""

from dataclasses import dataclass, field, replace

import numpy as np

from p14_common.contracts import Acquisition, Asset, Interval, Link, Outcome, Quality, Record, Release, array_digest, digest
from p14_common.manifests import stream
from p14_common.synthetic import DATASET, FS, LIMIT, REGISTRY, Cohort, photo

VERSION = 3  # raised when the code changes a cohort or a result
KAPPA, BASE, STEP = 0.1, 50.0, 0.005  # dispersion [1/ks], usual speed [um/ks], integration step [ks]
EARLY = 1.0  # ks
SLOW = 0.6  # ks, both relaxation times of the hidden past


@dataclass(frozen=True)
class World:
    name: str = "plain"
    speed: float = 0.4  # sd of the lasting log speed of a tool
    accelerate: float = 0.0  # change of the log speed per 100 um of wear above 60 um
    history: float = 0.0  # largest change of the log speed by what the tool went through
    shown: bool = True  # whether the signal shows the load that makes up this past
    camera: float = 0.0  # um that every second tool's camera reads more
    retire: float = 0.0  # um; a training tool that is there within EARLY ks is withdrawn (up to four of them), 0: never
    lost: float = 0.0  # change of the log odds of a recording of the force per 100 um of wear above 60 um; not 0: some are lost
    silent: tuple = ()  # modalities whose recordings belong to a random other state
    slow: float = 0.0  # lasting log speed of the tools to forecast, moved by this many sd
    passes: int = 30
    noise: float = 4.0  # um, of a wear reading
    # sudden wear and what may be taken for it (V4, II.4). Their random numbers are streams of their own, so a world without them stays what it was
    smooth: bool = False  # integrate the continuous speed exactly on each grid cell in the fast-smooth control
    jumps: float = 0.0  # per ks: a compound Poisson process beside the smooth wear
    jump: tuple = (10.0, 8.0)  # um, smallest jump and mean of what comes on top of it
    spikes: float = 0.0  # share of the passes at which the wear reading, and apart from it the photo, is far off
    spike: float = 25.0  # um, by which they are off, up or down, give or take a fifth
    spells: tuple = ()  # (how many, ks, factor on the speed) per kind of spell


PLAIN = World()


@dataclass(frozen=True)
class Loan:
    """Two data sets instead of one: tools of the first lend their wear law, of the second only a few are graded (E8, "a setting where transfer
    is harmful"). Wear readings only, as in the transfer study."""
    name: str
    shift: float = 0.0  # usual log speed of the lender minus that of the borrower
    known: int = 2  # graded tools of the borrower
    passes: int = 20


def sudden(rng, w, end):
    """What a tool goes through beside the plain course until `end` ks: ({grid step: um of jumps}, [(ks, um)], factor on the speed per grid step)."""
    n = int(np.ceil(end / STEP)) + 1
    at = np.sort(rng.uniform(0, end, rng.poisson(w.jumps * end)))
    size, factor, steps = w.jump[0] + rng.exponential(w.jump[1], len(at)), np.ones(n), {}
    for t, v in zip(at, size):
        steps[int(t / STEP)] = steps.get(int(t / STEP), 0.0) + v
    for many, length, by in w.spells:
        for t in rng.uniform(0.1, max(end - length, 0.2), many):
            factor[int(t / STEP):int((t + length) / STEP)] = by
    return steps, [(float(t), float(v)) for t, v in zip(at, size)], factor


def course(rng, w, u, s, extra=None):
    """(wear, log speed, load, past) at exposures s [ks], from a fine grid. The load wanders with a memory of SLOW; the past follows it with the
    same delay again and sets the speed. Two tools with equal wear, speed and past can still differ in the load, and so in what comes next."""
    n = int(np.ceil(s[-1] / STEP)) + 1
    keep, shock = np.exp(-STEP / SLOW), rng.normal(size=n)
    W, load, past, out = 15.0 + rng.normal(0, 2), 0.0, 0.0, []
    jumps_at_left = 0.0
    for k in range(n):
        log_speed = np.log(BASE) + u + w.accelerate * (min(W + jumps_at_left, 160.0) - 60) / 100 + w.history * np.tanh(1.4 * past)
        factor = 1.0 if extra is None else extra[2][k]
        out.append((k * STEP, W, log_speed, load, past))
        speed = np.exp(log_speed)
        W += factor * (STEP * speed if w.smooth else rng.gamma(STEP / KAPPA, KAPPA * speed))
        if extra is not None:
            jumps_at_left += extra[0].get(k, 0.0)
        load, past = keep * load + np.sqrt(1 - keep ** 2) * shock[k], past + (1 - keep) * (load - past)
    grid = np.array(out)
    wear, log_speed, load, past = [np.interp(s, grid[:, 0], grid[:, j]) for j in range(1, 5)]
    if extra is not None:
        for at, amount in extra[1]:
            wear += np.where(s >= at, amount, 0.0)
        factors = extra[2][np.searchsorted(grid[:, 0], s, side="right") - 1]
        with np.errstate(divide="ignore"):
            log_speed += np.log(factors)
    return wear, log_speed, load, past


def signal(rng, wear, speed, load, samples=512):
    """Three axes: 20 Hz grows with wear, 60 Hz with the present speed, 120 Hz with the load."""
    t = np.arange(samples) / FS
    wave = lambda hz: np.sin(2 * np.pi * hz * t + rng.uniform(0, 6))
    return np.round(np.array([g * ((5 + 0.05 * wear) * wave(20) + 0.15 * speed * wave(60) + 3 * np.exp(0.5 * load) * wave(120)) + rng.normal(0, 0.3, samples) for g in (1.0, 0.7, 0.4)]), 6)


def build(w, seed, tools=10, asked=8, truth_horizons=()):
    """The cohort of a world. The last `asked` tools are the ones to forecast."""
    records, links, payloads, grades, crossing, changes, truth, withdrawn = [], [], {}, [], [], {h: [] for h in (200, 400, 800)}, {}, 0
    for i in range(tools + asked):
        name, rng = f"{DATASET}/S{i + 1:02d}", stream(seed, world=w.name, tool=i)
        asset, new = Asset(DATASET, name), i >= tools
        u = w.speed * (rng.normal() + (w.slow if new else 0.0))
        end = np.round(np.cumsum(np.where(np.arange(w.passes) % 5 == 3, 60.0, 100.0) + np.round(rng.uniform(-5, 5, w.passes), 3)), 3)
        own = stream(seed, world=w.name, tool=i, part="sudden")
        extra = sudden(own, w, end[-1] / 1000) if w.jumps or w.spells else None
        query_times = np.unique(np.concatenate([end + h for h in (0, *truth_horizons)]))
        query_times = query_times[query_times <= end[-1]]
        path = course(rng, w, u, query_times / 1000, extra)
        places = np.searchsorted(query_times, end)
        wear, log_speed, load, past = (v[places] for v in path)
        off = lambda: (own.random(w.passes) < w.spikes) * own.choice([-1.0, 1.0], w.passes) * w.spike * own.uniform(0.8, 1.2, w.passes) if w.spikes else np.zeros(w.passes)
        off_grade, off_photo = off(), off()
        n = w.passes
        out = w.retire and not new and withdrawn < 4 and (wear[end <= 1000 * EARLY] >= w.retire).any()
        if out:
            n, withdrawn = max(int(np.flatnonzero(wear >= w.retire)[0]) + 1, 5), withdrawn + 1
        came = rng.random(n) < 1 / (1 + np.exp(-(1.5 + w.lost * (wear[:n] - 60) / 100))) if w.lost else np.ones(n, bool)
        grade, camera = np.round(wear + rng.normal(0, w.noise, len(wear)) + off_grade, 2), w.camera if i % 2 else 0.0
        truth[name] = dict(u=float(u), wear=wear[:n].tolist(), log_speed=[float(v) if np.isfinite(v) else None for v in log_speed[:n]], speed=np.exp(log_speed[:n]).tolist(), load=load[:n].tolist(), past=past[:n].tolist(), exposure=end[:n].tolist(), camera=camera, withdrawn=bool(out),
                           jumps=[(1000 * t, v) for t, v in (extra[1] if extra else ()) if 1000 * t <= end[n - 1]], spikes=np.flatnonzero(off_grade[:n] + off_photo[:n]).tolist())

        if truth_horizons:
            supported = query_times <= end[n - 1]
            truth[name].update(path_times=query_times[supported].tolist(), path_wear=path[0][supported].tolist())

        def add(event, modality, view, k, order, tie, origin, payload=None, roots=None, **more):
            e = f"{name}/{event}"
            if payload is not None:
                payloads[e] = payload
            d = None if payload is None else digest(payload) if isinstance(payload, str) else array_digest(payload)
            records.append(Record(Acquisition(e, asset, modality, view, Interval(*map(float, origin)), f"P{k + 1}", (f"P{k + 1}",), roots or (e,), payload_digest=d,
                                              payload_unit=REGISTRY.get(modality).unit if view != "clock" else None, quality=Quality(True, True), version="worlds-1", **more),
                                  Release(e, order, tie, f"{name}/{order}")))
            return e

        for k in range(n):
            span = (end[k - 1] if k else 0.0, end[k])
            add(f"P{k + 1}/end", "clock", "clock", k, 2 * k, 0, span, clock_quality="recorded", imputed_gap=0.0)
            seen = {m: (rng.uniform(15, 120), BASE * np.exp(rng.normal(0, w.speed)), rng.normal()) if m in w.silent else (wear[k], np.exp(log_speed[k]), load[k] if w.shown else 0.0) for m in ("force", "tool_photo")}
            if came[k]:
                f = add(f"P{k + 1}/force", "force", "raw", k, 2 * k, 1, span, signal(rng, *seen["force"]))
                c = add(f"P{k + 1}/log_force", "text_force", "clause", k, 2 * k, 2, span, f"Measured force level {5 + 0.05 * seen['force'][0]:.1f}.", roots=(f,))
                links.append(Link(c, f, "content"))
            read = seen["tool_photo"][0] + camera + rng.normal(0, 2) + off_photo[k]
            p = add(f"P{k + 1}/photo", "tool_photo", "raw", k, 2 * k + 1, 0, (end[k], end[k]), photo(rng, read), device=f"camera {1 + bool(camera)}")
            c = add(f"P{k + 1}/log_photo", "text_photo", "clause", k, 2 * k + 1, 1, (end[k], end[k]), f"Band height {0.25 * read:.1f} pixels.", roots=(p,))
            links.append(Link(c, p, "content"))
        q = [f"{name}/P{k + 1}/end" for k in range(n)]
        grades += [Outcome(q[k], asset, "raw_wear", float(grade[k]), "um", at=float(end[k])) for k in range(n)]
        for h, rows in changes.items():
            for k in range(n):
                j = [m for m in range(k + 1, n) if abs(end[m] - end[k] - h) <= min(0.2 * h, 75.0)]
                if j:
                    m = min(j, key=lambda m: (abs(end[m] - end[k] - h), m))
                    rows.append(Outcome(q[k], asset, "wear_change", float(round(grade[m] - grade[k], 2)), "um", definition=f"{h}s", at=float(end[m])))
        hit = np.flatnonzero(wear[:n] >= LIMIT)
        for k in range(n if not len(hit) else hit[0]):
            if len(hit):
                crossing.append(Outcome(q[k], asset, "latent_crossing", None, "cutting_s", float(end[hit[0] - 1] - end[k]) if hit[0] else 0.0, float(end[hit[0]] - end[k]), "interval", "limit-110"))
            elif k < n - 1:
                crossing.append(Outcome(q[k], asset, "latent_crossing", None, "cutting_s", float(end[n - 1] - end[k]), None, "right_censored", "limit-110"))
    outcomes = {("raw_wear", ""): tuple(grades), ("latent_crossing", "limit-110"): tuple(crossing)} | {("wear_change", f"{h}s"): tuple(v) for h, v in changes.items()}
    return Cohort(w.name, tuple(records), tuple(links), payloads, outcomes, truth)


# what has to come out

@dataclass(frozen=True)
class Check:
    world: World | Loan
    control: tuple  # (settings, circumstances), for a loan the name of a method of domains.py
    candidate: tuple
    score: str  # path: energy of the wear changes; event: log score of the crossing; wear: interval score of the 90% band of the present wear against the true wear [um]
    found: bool  # whether the candidate has to be found better
    about: str = ""


SETTINGS = dict(full={}, level_only=dict(law=dict(progression=False)), static=dict(process=dict(kind="static")), bias_none=dict(law=dict(bias="none")), complete={}, broad={},
                memory=dict(process=dict(memory=32)), memory_forgetful=dict(process=dict(memory=32, memory_kind="forgetful")), memory_no_diffusion=dict(process=dict(memory=32, memory_noise=False)),
                memory_cde=dict(process=dict(memory=32, memory_kind="cde")))
FAST, PAST, CAMERA = World("accelerating", accelerate=1.0), World("past", history=0.8), World("cameras", camera=15.0)
CHECKS = {
    "speed": Check(PLAIN, ("level_only", "anchored"), ("full", "anchored"), "path", True, "the signals show how fast a tool wears"),
    "no-speed": Check(World("one-speed", speed=0.0), ("level_only", "anchored"), ("full", "anchored"), "path", False, "all tools wear at one speed"),
    "acceleration": Check(FAST, ("static", "anchored"), ("full", "anchored"), "path", True, "wear speeds itself up"),
    "no-acceleration": Check(PLAIN, ("static", "anchored"), ("full", "anchored"), "path", False, "every tool keeps its speed"),
    "past": Check(PAST, ("full", "anchored"), ("memory", "anchored"), "path", True, "the speed follows a hidden past"),
    "past-forgetful": Check(PAST, ("memory_forgetful", "anchored"), ("memory", "anchored"), "path", True, "the same, against as large a network without a past"),
    "past-hidden": Check(replace(PAST, name="past-hidden", shown=False), ("full", "anchored"), ("memory", "anchored"), "path", True, "the past acts and no signal shows it"),
    "no-past": Check(PLAIN, ("full", "anchored"), ("memory", "anchored"), "path", False, "there is no past to find"),
    "no-past-accelerating": Check(FAST, ("full", "anchored"), ("memory", "anchored"), "path", False, "wear alone explains the speed"),
    "cameras": Check(CAMERA, ("bias_none", "natural"), ("full", "natural"), "event", True, "a lasting error of the camera"),
    "retired": Check(World("retired", retire=80.0), ("complete", "natural"), ("full", "natural"), "event", True, "fast tools are withdrawn early; control: they are left out, as if only complete records counted"),
    "worn-and-lost": Check(World("lost", lost=-4.0), ("full", "natural"), ("full", "severity--4"), "event", True, "recordings of worn tools get lost; the candidate knows how much"),
    "lost-at-random": Check(World("random-loss", lost=1e-9), ("full", "natural"), ("full", "severity--4"), "event", False, "the same assumption where it is wrong"),
    "late": Check(PLAIN, ("full", "late-3-arrival"), ("full", "late-3"), "event", True, "late photos belong where they were made"),
    "twice": Check(PLAIN, ("full", "copies-twice"), ("full", "natural"), "wear", True, "a copy is no new evidence"),
    "signal": Check(PLAIN, ("full", "feeds-010"), ("full", "feeds-110"), "path", True, "the force signal adds the speed"),
    "silent-signal": Check(World("silent", silent=("force",)), ("full", "feeds-010"), ("full", "feeds-110"), "path", False, "the force signal belongs to a random state"),
    "long-lived": Check(World("long-lived", slow=-2.5), ("full", "natural"), ("broad", "natural"), "event", True, "tools slower than all before; the candidate assumes 1.5 times the spread"),
    "lent": Check(Loan("similar-lender"), ("local",), ("partial",), "path", True, "the other data set wears by the same law; two graded tools of the own one"),
    "lent-foreign": Check(Loan("foreign-lender", shift=1.5), ("source",), ("local",), "path", True, "the other data set wears 4.5 times as fast: its law as it is does harm"),
    "lent-guarded": Check(Loan("foreign-lender", shift=1.5), ("source",), ("partial",), "path", True, "the same; a law moved toward the own tools limits the harm"),
    "lent-not-better": Check(Loan("foreign-lender", shift=1.5), ("local",), ("partial",), "path", False, "the same; nothing to gain over the own tools"),
}


def broader(parts, factor=1.5):
    """The fitted model with a wider population of lasting speeds."""
    import copy

    import torch

    from .process import inverse_softplus
    p = copy.deepcopy(parts.process)
    with torch.no_grad():
        p.raw_sigma_u.fill_(inverse_softplus(factor * float(p.sigma_u)))
    return replace(parts, process=p, digest=f"{parts.digest}/broad")


@dataclass
class Lending:
    """One cohort of a loan: `tools` lenders, a few graded borrowers, eight borrowers to forecast. Same interface as Setting."""
    world: Loan
    seed: int
    where: object = None
    small: dict = None
    tools: int = 10
    laws: dict = field(default_factory=dict)

    def __post_init__(self):
        from . import domains as D
        self.tables = D.Tables()
        self.lenders, self.graded, self.ask = (self.make(part, n, shift) for part, n, shift in (("lender", self.tools, self.world.shift), ("graded", self.world.known, 0.0), ("asked", 8, 0.0)))

    def make(self, part, n, shift):
        from . import domains as D
        out = []
        for i in range(n):
            rng = stream(self.seed, world=self.world.name, part=part, tool=i)
            s = np.cumsum(np.round(rng.uniform(0.07, 0.11, self.world.passes), 3))
            wear = course(rng, PLAIN, PLAIN.speed * rng.normal() + shift, s)[0]
            grade, n = np.round(wear + rng.normal(0, PLAIN.noise, len(s)), 2), max(int((wear < 250).sum()), 4)  # retired well inside the wear grid of the exact tables
            out.append(D.History(Asset(DATASET, f"{DATASET}/{part}-{i + 1}"), s[:n], grade[:n]))
        return out

    def law(self, method):
        from . import domains as D
        if method not in self.laws:
            own, lent = (lambda: self.law("local")), (lambda: self.law("source"))
            self.laws[method] = {"local": lambda: D.static(self.tables.fit(self.graded)), "source": lambda: D.static(self.tables.fit(self.lenders)),
                                 "partial": lambda: D.recentred(*lent(), self.graded, own()[1], "partial", self.seed)}[method]()
        return self.laws[method]

    def check(self, name):
        from p14_common.metrics import paired

        from . import domains as D
        c = CHECKS[name]
        if c.world != self.world:
            raise ValueError(f"{name} belongs to the world {c.world.name}")
        a, b = ({h.asset.key: float(e) for h, e in zip(self.ask, D.scores(*self.law(m[0]), self.ask, self.seed)[0]) if np.isfinite(e)} for m in (c.control, c.candidate))
        return result(c, name, self, a, b, paired)


def interval_score(low, high, truth, share=0.9):
    """Width of a band plus, where it misses, the distance times 2 / (1 - share). Lower is better; false certainty and needless width both cost."""
    return high - low + 2 / (1 - share) * (max(low - truth, 0.0) + max(truth - high, 0.0))


def result(c, name, cohort, a, b, paired):
    both = sorted(set(a) & set(b))
    p = paired({t: a[t] for t in both}, {t: b[t] for t in both})
    return dict(check=name, world=c.world.name, cohort=cohort.seed, tools=cohort.tools, expected=c.found, control=float(np.mean([a[t] for t in both])), candidate=float(np.mean([b[t] for t in both])), gain=p.improvement,
                interval=list(p.interval), better=p.improved, of=len(both), found=p.interval[0] > 0, worse=p.interval[1] < 0)


def cohort_of(world, seed, where, small, tools=10):
    return (Lending if isinstance(world, Loan) else Setting)(world, seed, where, small, tools=tools)


@dataclass
class Setting:
    """One cohort with its stores. Every fitted model is kept, so checks of one world share it."""
    world: World
    seed: int
    where: object
    small: dict
    every: int = 4
    tools: int = 10
    models: dict = field(default_factory=dict)

    def __post_init__(self):
        from p14_common.labels import LabelRegistry, OutcomeStore
        from p14_common.replay import queries
        from p14_common.splits import FitScope

        from . import progression_targets as pt
        from . import train as tr
        from .fixture import FixtureStore
        c = self.cohort = build(self.world, self.seed, self.tools)
        self.fit_on, self.ask = c.assets[:self.tools], c.assets[self.tools:]
        self.scope = FitScope("development", self.fit_on, self.ask)
        self.store, self.labels = FixtureStore(c), LabelRegistry(c.load)
        self.stages = tr.Stages(self.where / "checkpoints", "synthetic")
        self.outcomes = OutcomeStore(c.load, c.assets)
        self.outcomes._load = pt.loader(self.outcomes._load)
        self.queries = {a: queries(c.records, a) for a in self.ask}
        self.points = {a: q[2:-1:self.every] for a, q in self.queries.items()}

    def model(self, name):
        from p14_common.splits import FitScope

        from . import train as tr
        if name not in self.models:
            scope = self.scope
            if name == "complete":
                scope = FitScope("development", tuple(a for a in self.fit_on if not self.cohort.truth[a.key]["withdrawn"]), self.ask)
            m = tr.fit(scope, tr.configure(self.small, SETTINGS[name]), 17, self.stages, DATASET, self.store, self.labels, self.cohort.records, self.cohort.links, log=lambda _: None)
            if name == "broad":
                m.parts = broader(m.parts)
            self.models[name] = m
        return self.models[name]

    def score(self, treatment, score, draws=512):
        """{tool: mean score, lower is better}."""
        import torch

        from p14_common import api, manifests
        from p14_common import artifacts as art
        from p14_common.replay import visible_prefix

        from . import scenarios
        from .evaluate import event_protocol, path_protocol
        name, how = treatment
        goal = self.where / "sealed" / f"{name}-{how}"
        m, P = self.model(name), []
        if not goal.exists():
            for a in self.ask:
                mine = [r for r in self.cohort.records if r.acquisition.asset == a]
                own = {r.event_id for r in mine}
                link = [k for k in self.cohort.links if k.child in own]
                f = scenarios.forecaster(m.parts, self.store, how, self.labels if how == "anchored" else None, self.queries[a], draws=draws)
                with torch.no_grad():
                    P += [api.predict(visible_prefix(mine, link, q, scenarios.intervention(how, mine), REGISTRY), f, how, None) for q in self.points[a]]
            goal.parent.mkdir(parents=True, exist_ok=True)
            api.seal(P, manifests.RunRow("a", "synthetic", m.parts.config_digest, dict(world=self.world.name, cohort=self.seed), 17, how, name), goal)
        if score == "wear":  # the truth is known here
            rows, s = {}, art.open_seal(goal)
            for p in s.predictions:
                t, q = self.cohort.truth[p["asset"]], s.arrays(p)["wear_quantiles"]
                rows.setdefault(p["asset"], []).append(interval_score(float(q[1]), float(q[7]), float(np.interp(p["exposure"], t["exposure"], t["wear"]))))
            return {a: float(np.mean(v)) for a, v in rows.items()}
        about = {"path": dict(kind="wear_change", make=lambda e: path_protocol(self.model("full").report["path_scale"], e)),
                 "event": dict(kind="latent_crossing", make=lambda e: event_protocol(e, "latent_crossing", "limit-110"))}[score]
        have = {o.query_id for (k, d), v in self.cohort.outcomes.items() if k == about["kind"] for o in v}
        asked = tuple(q.query_id for v in self.points.values() for q in v if q.query_id in have)
        rows = art.score(goal, self.outcomes, about["make"](asked))["rows"]
        key, out = {"path": "energy", "event": "log_score"}[score], {}
        for r in rows:
            if r["scores"] is None:
                raise RuntimeError(f"{r['query_id']}: {name} {how} failed")
            if r["scores"].get(key) is not None:
                out.setdefault(r["asset"], []).append(r["scores"][key])
        return {a: float(np.mean(v)) for a, v in out.items()}

    def recovery(self, treatment):
        """Whether the hidden state is found, beside whether the forecast is right (4.2): correlation of the estimated with the true log speed over
        all forecasts, mean error of the present wear in um, and the share of later readings inside the 90% band of the forecast. A model can
        forecast well with a wrong state, and the other way round; both are shown."""
        from p14_common import artifacts as art
        s = art.open_seal(self.where / "sealed" / "-".join(treatment))
        read = {o.query_id: o.value for o in self.cohort.outcomes["raw_wear", ""]} if treatment[1] == "anchored" else {}  # there, changes count from the reading
        rates, wear, inside = [], [], {h: [] for h in (200, 400, 800)}
        for p in s.predictions:
            t, a = self.cohort.truth[p["asset"]], s.arrays(p)
            at = lambda name: float(np.interp(p["exposure"], t["exposure"], t[name]))
            rates.append((np.log(max(p["point"]["rate"], 1e-6)), at("log_speed")))
            wear.append(abs(p["point"]["wear"] - at("wear")))
            now = read.get(p["query_id"], at("wear"))
            for j, h in enumerate(inside):
                if p["exposure"] + h <= t["exposure"][-1]:
                    x = a["change"][:, int(np.flatnonzero(a["grid"] == h)[0])]
                    lo, hi = np.quantile(x, [0.05, 0.95])
                    inside[h].append(float(lo <= float(np.interp(p["exposure"] + h, t["exposure"], t["wear"])) - now <= hi))
        r = np.array(rates)
        return dict(rate_correlation=float(np.corrcoef(r.T)[0, 1]) if r.std(0).min() > 1e-9 else None, wear_error=float(np.mean(wear)), **{f"covered_{h}": float(np.mean(v)) if v else None for h, v in inside.items()})

    def check(self, name):
        from p14_common.metrics import paired
        c = CHECKS[name]
        if replace(c.world) != self.world:
            raise ValueError(f"{name} belongs to the world {c.world.name}")
        out = result(c, name, self, self.score(c.control, c.score), self.score(c.candidate, c.score), paired)
        return out | dict(recovery=dict(control=self.recovery(c.control), candidate=self.recovery(c.candidate)))


__all__ = ["CHECKS", "Check", "Lending", "Loan", "Setting", "World", "broader", "build", "cohort_of"]
