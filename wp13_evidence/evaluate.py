"""Frozen models behind the wall of the foundation, and scores made from what was sealed.

A forecast stores the parameters of every head for the full view and for all eight masks of the reveal. The scorer turns them into losses with the
same functions that training used, so nothing is recomputed by the model once outcomes are open.
"""

import dataclasses
import math
from collections import defaultdict

import numpy as np
import torch

from . import common, registry, scores
from .calibration import apply as correct
from .calibration import tempered, whole_view
from .heads import _ordinal, divergence, law, losses
from .model import FULL
from .registry import QUERY_TYPES
from .targets import CODE, NONE, Target, TaskFit
from .views import EDGES, FACES, MASKS

BETA_PROTOCOL = "track-b/1"
PREDICTED = ("gain", "logvar", "inform", "transfer", "positive", "adverse", "q10", "q50", "q90")  # the last five from the gain laws of V5
BEFORE, AFTER = ([1 + v[i] for v in EDGES] for i in (1, 2))  # rows of the stored views
FIELDS = ("mean", "sd", "bins", "landmarks_free", "tail_events", "reference")


class Frozen:
    """What `p14_common.predict` calls. One object serves one asset under one intervention; the timeline knows only its past at every query."""

    def __init__(self, model, study, scope, seed, digest, config_digest, asset, replay=None, device="cpu", beta=None, override=None, streaming=False, calibration=None, constant=None, alphas=None):
        """calibration {task: numbers} is applied to every view alike. constant {data set: [G, 12]}: mean gains of the training assets, stored beside the predicted ones.
        alphas {task: {source: a}}: tempering that the teachers' forecasts asked for, tested by the scorer and never used in the forecast"""
        self.calibration, self.constant, self.alphas = calibration or {}, constant or {}, alphas or {}
        self.model, self.study, self.scope, self.seed, self.digest, self.config_digest = model.eval(), study, scope, seed, digest, config_digest
        self.timeline, self.device, self.beta, self.override, self.streaming = study.timeline(asset, replay), device, beta, override, streaming
        self.numbers = {q.query_id: i for i, q in enumerate(self.timeline.queries)}
        self._ready = {}

    def compute(self, numbers):
        """Outputs of several queries at once. The network is causal, so they equal those of one query at a time."""
        from . import views
        reveals = [views.reveal(self.timeline, n, self.streaming) for n in numbers]
        batch = self.study.pack(reveals).to(self.device)
        masks = torch.tensor([FULL, *range(MASKS)]).expand(len(batch), -1)
        with torch.no_grad():
            out = self.model(batch, masks, beta=self.beta, override=None if self.override is None else self.override(batch, self.model))
        for k in out.params:
            out.params[k] = correct(registry.task(k), out.params[k], self.calibration.get(k, ()))
        p, asks = self.model.plan(batch.dataset), None
        for i, n in enumerate(numbers):
            arrays = {f"p/{k}": np.nan_to_num(v[i].double().cpu().numpy()) for k, v in out.params.items()}
            arrays |= dict(valid=batch.mask_valid[i].cpu().numpy(), edge=batch.edge_valid[i].cpu().numpy(), face=batch.face_valid[i].cpu().numpy(), mass=out.mass[i, 0].double().cpu().numpy())
            looks = n - reveals[i].boundary
            arrays["age"] = np.array([looks, self.timeline.sight(n).exposure - reveals[i].fresh[0].released if reveals[i].fresh else -1.0], float)
            for k in out.params:
                if k in self.alphas:
                    arrays[f"alpha/{k}"] = np.array([float(self.alphas[k].get(str(m), 1.0)) for m in range(3)])
                f = self.model.fits[k]
                arrays[f"fit/{k}"] = np.array([float(getattr(f, name)) for name in FIELDS])
                arrays[f"horizons/{k}"] = np.array([[h, r] for h, r in sorted(f.horizon_reference.items())]).reshape(-1, 2)
            if out.predicted is not None:
                asks = asks or [p.asks[j] for j in p.gain]
                for k in out.params:
                    at = [g for g, a in enumerate(asks) if a.task == k]
                    arrays[f"ask/{k}"] = np.array([asks[g].horizon or 0.0 for g in at])
                    for name in (*PREDICTED, "interaction"):
                        v = getattr(out.predicted, name, None)
                        if v is not None:
                            arrays[f"u/{k}/{name}"] = v[i, at].double().cpu().numpy()
                    if batch.dataset in self.constant:
                        arrays[f"u/{k}/constant"] = np.nan_to_num(np.array(self.constant[batch.dataset], float)[at])
            events = reveals[i].sight.events
            self._ready[n] = arrays, dict(evidence=len(events), fresh=len(reveals[i].fresh), present=reveals[i].present, problem=reveals[i].problem,
                                          groups=sorted({e.group for e in events})[-1:] or None)

    def forecast(self, prefix, scenario, rng):
        q = prefix.query
        n = self.numbers[q.query_id]
        if n not in self._ready:
            self.compute([n])
        arrays, info = self._ready.pop(n)
        dataset, point, support = q.asset.dataset, {}, []
        nothing = info["evidence"] == 0
        for k in self.model.fits:
            t = registry.task(k)
            if f"p/{k}" not in arrays:
                continue
            # without any reading a named finding would be a guess from the training frequencies
            if nothing and t.type in ("damage", "fault", "status"):
                point[k] = None
                support.append(common.contracts.TaskSupport(k, False, "insufficient_evidence"))
                continue
            value = summary(t, self.model.fits[k], torch.from_numpy(arrays[f"p/{k}"][:1]))
            point |= {f"{k}/{name}": v for name, v in value.items()}
            support += [common.contracts.TaskSupport(f"{k}/{name}", False, "beyond_the_supported_range") for name, v in value.items() if v is None]
            support.append(common.contracts.TaskSupport(k, True))
        have = {registry.task(k).type for k in self.model.fits if registry.task(k).covers(dataset)}
        support += [common.contracts.TaskSupport(t, False, registry.reason(dataset, t)) for t in QUERY_TYPES[:7] if t not in have]
        support.append(common.contracts.TaskSupport("evidence", not nothing, "insufficient_evidence" if nothing else None))
        return common.contracts.Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, self.digest, self.config_digest, self.scope.digest, self.seed, prefix.intervention, point,
                                           tuple(support), prefix.lineage, q.clock_quality, arrays, {k: v for k, v in info.items() if v is not None and k != "groups"})


def summary(task, fit, p):
    """Numbers for a reader from parameters [1, D]. None where the law does not reach far enough."""
    one = lambda v: float(v.reshape(-1)[0])
    if task.head == "survival":
        l = law(task, fit, p)
        end, out = fit.bins * task.width, dict(restricted_mean=one(l.restricted_mean()), tail=one(l.tail_mass()))
        for name, level in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
            v = one(l.quantile(level))
            out[name] = v if math.isfinite(v) and (v <= end or fit.tail_events) else None
        return out | {f"risk_{h:g}": one(l.risk(h)) for h in task.horizons}
    if task.head == "student" and p.shape[-1] != 2:
        w, m, _ = scores.student_parts(p.reshape(-1))
        return dict(mean=float((torch.exp(w) * m).sum()) * fit.sd + fit.mean) | {n: scores.student_mixture_quantile(p.reshape(-1), q) * fit.sd + fit.mean for n, q in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))}
    if task.head == "student":
        m, s = p[..., 0].double(), scores.student_scale(p[..., 1])
        return dict(mean=one(m) * fit.sd + fit.mean) | {n: one(scores.student_quantile(m, s, q)) * fit.sd + fit.mean for n, q in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95))}
    if task.head == "ordinal":
        return {f"p_{c}": one(v) for c, v in zip(task.classes, torch.exp(_ordinal(p.double())).unbind(-1))}
    if task.head == "categorical":
        return {f"p_{c}": one(v) for c, v in zip(task.classes, torch.softmax(p.double(), -1).unbind(-1))}
    if task.head == "multilabel":
        return {f"p_{c}": one(v) for c, v in zip(task.classes, torch.sigmoid(p.double()).unbind(-1))}
    if task.head == "status":
        return dict(p_abnormal=one(torch.sigmoid(p.double())))
    return dict(rate_per_minute=one(torch.nn.functional.softplus(p.double())))


def forecast_asset(frozen, scenario="natural", rng=None, numbers=None, chunk=32):
    """Predictions of all queries of one asset through the foundation's `predict`"""
    numbers, out = list(range(len(frozen.timeline.queries))) if numbers is None else list(numbers), []
    for i in range(0, len(numbers), chunk):
        with common.labels.inference():
            frozen.compute(numbers[i:i + chunk])
        out += [common.predict(frozen.timeline.prefix(n), frozen, scenario, rng) for n in numbers[i:i + chunk]]
    return out


# scoring

def _fit(arrays, task):
    v = dict(zip(FIELDS, arrays[f"fit/{task}"]))
    return TaskFit(mean=v["mean"], sd=v["sd"], bins=int(v["bins"]), landmarks_free=bool(v["landmarks_free"]), tail_events=int(v["tail_events"]), reference=v["reference"],
                   horizon_reference={float(h): float(r) for h, r in arrays[f"horizons/{task}"]})


def _target(o):
    f = lambda v: torch.tensor([math.nan if v is None else float(v)], dtype=torch.float64)
    value, lower = o.value, o.value if o.lower is None else o.lower
    upper = math.inf if o.status == "right_censored" else o.value if o.upper is None else o.upper
    return Target(torch.tensor([CODE.get(o.status, NONE)]), f(value), f(lower), f(upper), f(None))


def metric_of(task, gains=True):
    """Function for `Protocol.metric`: the proper loss of the full view, readable errors, and the realized gain of every edge beside the predicted one"""
    def metric(p, arrays, outcome, protocol):
        if f"p/{task.name}" not in arrays or outcome.status == "unsupported":
            return {}
        fit, y, x = _fit(arrays, task.name), _target(outcome), torch.from_numpy(arrays[f"p/{task.name}"])[None]
        l = losses(task, fit, x, y)[0].numpy()
        out = dict(loss=float(l[0]), normalized=float(l[0] / fit.reference), **errors(task, fit, x[0, :1], outcome), **agreement(task, fit, arrays, outcome))
        if gains:
            valid, edge = arrays["valid"].astype(bool), arrays["edge"].astype(bool)
            out |= {f"loss_view{s}": float(l[1 + s]) if valid[s] else None for s in range(MASKS)}
            asks = arrays.get(f"ask/{task.name}", np.array([0.0]))
            out |= {"age/looks": float(arrays["age"][0]), "age/seconds": float(arrays["age"][1])} if "age" in arrays else {}
            out |= tempering(task, fit, x[0], y, arrays)
            for g, h in enumerate(asks):
                belief = divergence(task, fit, x[0][AFTER], x[0][BEFORE], float(h) or None, 60.0).numpy() / (fit.reference if h == 0 else fit.horizon_reference.get(float(h), math.nan))
                r = l[1:] / fit.reference if h == 0 else losses(task, fit, x, y, float(h))[0].numpy()[1:] / fit.horizon_reference.get(float(h), math.nan)
                for e, (_, before, after) in enumerate(EDGES):
                    v = r[before] - r[after] if edge[e] else math.nan
                    if math.isfinite(v):
                        out[f"gain/{h:g}/{e}"], out[f"belief/{h:g}/{e}"] = float(v), float(belief[e])
                        for name in (*PREDICTED, "constant"):
                            u = arrays.get(f"u/{task.name}/{name}")
                            if u is not None:
                                out[f"{name}_hat/{h:g}/{e}"] = float(u[g, e])
                for f, (_, _, s, sm, sn, smn) in enumerate(FACES):
                    if arrays["face"][f] and np.isfinite(r[[s, sm, sn, smn]]).all():
                        out[f"pair/{h:g}/{f}"] = float(r[sm] + r[sn] - r[smn] - r[s])
                        u = arrays.get(f"u/{task.name}/interaction")
                        if u is not None:
                            out[f"pair_hat/{h:g}/{f}"] = float(u[g, f])
        return out
    return metric


def errors(task, fit, p, o):
    """What an engineer would ask for: error in the unit of the task, coverage with width, risks at the reported horizons"""
    s = summary(task, fit, p)
    if task.head == "survival":
        out = {}
        for h in task.horizons:
            y = scores.horizon_status(o.status, o.value if o.lower is None else o.lower, o.upper, h)
            out[f"brier_{h:g}"] = None if y is None else (s[f"risk_{h:g}"] - y) ** 2
        if o.status == "observed":
            out |= dict(absolute_error=abs(s["restricted_mean"] - o.value), signed_error=s["restricted_mean"] - o.value)
            lo, hi = s["q05"], s["q95"] if s["q95"] is not None else fit.bins * task.width
            out |= dict(covered=float((lo or 0) <= o.value and (s["q95"] is None or o.value <= hi)), width=hi - (lo or 0), open_interval=float(s["q95"] is None))
        return dict(out, tail=s["tail"])
    if task.head == "student":
        return dict(absolute_error=abs(s["mean"] - o.value), signed_error=s["mean"] - o.value, covered=float(s["q05"] <= o.value <= s["q95"]), width=s["q95"] - s["q05"])
    if task.head in ("ordinal", "categorical"):
        q = np.array(list(s.values()))
        return dict(correct=float(int(q.argmax()) == int(o.value)), probability=float(q[int(o.value)]))
    if task.head == "multilabel":
        bits = [(int(o.value) >> j) & 1 for j in range(len(task.classes))]
        q = list(s.values())
        return {f"loss_{c}": -math.log(max(v if b else 1 - v, 1e-300)) for c, v, b in zip(task.classes, q, bits)} | dict(correct=float(all((v > 0.5) == bool(b) for v, b in zip(q, bits))))
    if task.head == "status":
        return dict(brier=(s["p_abnormal"] - o.value) ** 2)
    return {}


def tempering(task, fit, p, y, arrays):
    """{"temper/<m>": cell score as forecast minus the one with source m damped (or strengthened) by the exponent that the teachers asked for}. Positive: it helps."""
    valid = arrays["valid"].astype(bool)
    if f"alpha/{task.name}" not in arrays or not valid.any():
        return {}
    whole, out = int(whole_view(valid[None])[0]), {}
    for m, a in enumerate(arrays[f"alpha/{task.name}"]):
        if whole >> m & 1:
            v = tempered(task, fit, p[1 + (whole & ~(1 << m))][None], p[1 + whole][None], y, (1.0, float(a)))[0]
            out[f"temper/{m}"] = float(v[0] - v[1])
    return out


def agreement(task, fit, arrays, o):
    """The same endpoint read from the wear forecast. loss_from_wear: log score of a grade by the wear law over the published limits of the grades.
    threshold_gap: |P(crossed already) - P(wear > limit)|. Diagnostics only; a grade that repeats the wear reading is no second outcome."""
    name = f"wear.{task.dataset}"
    if not task.limits or f"p/{name}" not in arrays:
        return {}
    f, wear = _fit(arrays, name), torch.from_numpy(arrays[f"p/{name}"][0])
    x = [-math.inf, *((v - f.mean) / f.sd for v in task.limits), math.inf]
    if len(wear) == 2:
        m, s = float(wear[0]), scores.student_scale(wear[1])
        between = lambda lo, hi: scores.student_between(m, s, lo, hi)
    else:
        def between(lo, hi):
            (a, up), (b, down) = scores.student_mixture_cdf(wear, lo), scores.student_mixture_cdf(wear, hi)
            return b - a if a < 0.5 else up - down
    if task.head == "ordinal":
        p = between(x[int(o.value)], x[int(o.value) + 1])
        return dict(loss_from_wear=-math.log(p) if p > 0 else None)
    if fit.landmarks_free:
        return {}
    return dict(threshold_gap=abs(float(torch.sigmoid(torch.tensor(arrays[f"p/{task.name}"][0, 0]))) - between(x[1], x[2])))


def protocol_of(task, gains=True):
    if task.head == "onset":
        raise ValueError("an onset is scored once per episode: use onset_scores")
    return common.artifacts.Protocol(f"{BETA_PROTOCOL}/{task.name}", task.kind, (task.definition,), metric_of(task, gains), horizons=task.horizons or ())


def score_task(seal, store, task, gains=True):
    return common.score(seal, store, protocol_of(task, gains))


# onset

def bracket(outcome):
    """(lower, upper) of an onset outcome in seconds from its look, upper = inf if it was never seen. None without a verified state."""
    if outcome is None or outcome.status not in ("interval", "right_censored"):
        return None
    return float(outcome.lower), math.inf if outcome.status == "right_censored" else float(outcome.upper)


def episodes(seconds, brackets):
    """Episodes of one asset. seconds [n] of its looks; brackets: `bracket` of every look, None where the state is not verified normal.

    An episode starts at a look that is verified free of it. All looks of an episode name the same bracket on the clock of the asset; another bracket
    means that the asset was verified normal again, so a new episode starts there. -> [dict(start, end, lower, upper)], looks start <= i < end
    """
    out = []
    for i, (t, b) in enumerate(zip(seconds, brackets)):
        if b is None:
            continue
        same = out and abs(out[-1]["lower"] - t - b[0]) < 0.01 and (math.isinf(b[1]) and math.isinf(out[-1]["upper"]) or abs(out[-1]["upper"] - t - b[1]) < 0.01)
        if not same:
            if out:
                out[-1]["end"] = i
            out.append(dict(start=i, end=len(seconds), lower=t + b[0], upper=t + b[1]))
    return out


def onset_scores(sealed, outcomes, task, dataset_seconds=1.0):
    """{asset: negative log score, every episode once, mean over its episodes}. outcomes {query ID: Outcome} of the store, opened after the seal."""
    by, out = defaultdict(list), {}
    for p in sealed.predictions:
        by[p["asset"]].append(p)
    for a, ps in by.items():
        ps.sort(key=lambda p: p["exposure"])
        times, found = [p["exposure"] * dataset_seconds for p in ps], []
        for e in episodes(times, [bracket(outcomes.get(p["query_id"])) for p in ps]):
            t = torch.tensor(times[e["start"]:e["end"]], dtype=torch.float64)
            if len(t) < 2:  # one look has nothing after it that could be foretold
                continue
            z = torch.tensor([sealed.arrays(p)[f"p/{task.name}"][0, 0] for p in ps[e["start"]:e["end"] - 1]], dtype=torch.float64)
            A = scores.onset_log_survival(z, t.diff())
            lower, upper = int((t <= e["lower"] + 1e-6).sum()) - 1, int((t < e["upper"] - 1e-6).sum())
            found.append(float(scores.onset_nll(A, "interval", lower, upper) if upper < len(t) else scores.onset_nll(A, "right", lower)))
        if found:
            out[a] = float(np.mean(found))
    return out


def alarms(times, value, threshold, onset=None, hours=None):
    """One asset: the first alarm above the threshold; later ones belong to it until a reset. onset (l, u] or None for an episode without one.

    -> dict(alarm, false, delay (lower, upper), missed)
    """
    at = next((float(t) for t, v in zip(times, value) if v >= threshold), None)
    if onset is None:
        return dict(alarm=at, false=at is not None, delay=None, missed=False)
    l, u = onset
    if at is None:
        return dict(alarm=None, false=False, delay=None, missed=True)
    return dict(alarm=at, false=at <= l, delay=(at - u, at - l), missed=False)


def threshold_for(cases, budget=0.1):
    """Smallest threshold whose false alarms stay within `budget` per cutting hour on validation episodes, and the whole operating curve.

    cases: [(times in seconds, values, onset or None)]
    """
    hours = sum((min(t[-1], o[0]) if o else t[-1]) / 3600 for t, _, o in cases)  # only time before the onset can give a false alarm
    levels, curve = sorted({float(v) for _, x, _ in cases for v in x if math.isfinite(v)}) + [math.inf], []
    for c in levels:
        r = [alarms(t, x, c, o) for t, x, o in cases]
        with_onset = [v for v, (_, _, o) in zip(r, cases) if o]
        curve.append(dict(threshold=c, false_per_hour=sum(v["false"] for v in r) / hours if hours else math.nan, missed=sum(v["missed"] for v in with_onset),
                          episodes=len(with_onset)))
    return next(c["threshold"] for c in curve if c["false_per_hour"] <= budget), curve


# utility on unseen assets

def utility_rows(scored):
    """[{asset, query, horizon, edge, source, before, realized, predicted, ...}] from the rows of `score`"""
    out = []
    for r in scored["rows"]:
        v = r["scores"] or {}
        for k, x in v.items():
            if k.startswith("gain/") and x is not None:
                _, h, e = k.split("/")
                m, before, _ = EDGES[int(e)]
                out.append(dict(asset=r["asset"], query=r["query_id"], seed=r["seed"], horizon=float(h), edge=int(e), source=m, before=before, realized=x,
                                belief=v.get(f"belief/{h}/{e}"), looks=v.get("age/looks"), age=v.get("age/seconds"),
                                **{n: v.get(f"{n}_hat/{h}/{e}") for n in (*PREDICTED, "constant")}))
    return out


def face_rows(scored):
    """[{asset, query, horizon, face, realized, predicted, third, third_hat, order_gap}]: interactions of two sources, what is left for three, and how much
    the predicted gains of a pair depend on the order in which the two are added (0 for any network that predicts one value per view)"""
    from .gains import third_order
    out, edge = [], {e: i for i, e in enumerate(EDGES)}
    for r in scored["rows"]:
        v = r["scores"] or {}
        for h in sorted({k.split("/")[1] for k in v if k.startswith("pair/")}):
            get = lambda name, n: torch.tensor([math.nan if v.get(f"{name}/{h}/{i}") is None else v[f"{name}/{h}/{i}"] for i in range(n)], dtype=torch.float64)
            i, j, g = get("pair", len(FACES)), get("pair_hat", len(FACES)), get("gain_hat", len(EDGES))
            for f, (m, n, s, sm, sn, smn) in enumerate(FACES):
                if math.isfinite(i[f]):
                    gap = float(g[edge[m, s, sm]] + g[edge[n, sm, smn]] - g[edge[n, s, sn]] - g[edge[m, sn, smn]])
                    out.append(dict(asset=r["asset"], query=r["query_id"], seed=r["seed"], horizon=float(h), face=f, realized=float(i[f]), predicted=float(j[f]), order_gap=gap,
                                    third=float(third_order(i)) if f == 0 else math.nan, third_hat=float(third_order(j)) if f == 0 else math.nan))
    return out


def utility_quality(rows):
    """How well predicted gains describe realized ones on unseen assets, each asset with the same weight.

    explained: 1 - squared error over that of the constant guess (`constant`: mean gain of the same source on the training assets; 0 where a model has
    none). rank: Spearman within asset.
    slope: regression of realized on predicted. z2: squared error over the predicted variance, 1 if calibrated. regret: how often a negative
    prediction went with a positive gain, weighted by the gain lost.
    """
    from scipy.stats import spearmanr
    by = defaultdict(list)
    for r in rows:
        if r["gain"] is not None:
            by[r["asset"]].append(r)
    if not by:
        return None
    out = {}
    for a, v in by.items():
        g, u, s = (np.array([r[k] if r[k] is not None else np.nan for r in v], float) for k in ("realized", "gain", "logvar"))
        ref = np.array([r.get("constant") or 0.0 for r in v], float)
        rho = spearmanr(g, u).statistic if len(g) > 2 and g.std() > 0 and u.std() > 0 else math.nan
        out[a] = dict(edges=len(g), mse=float(((g - u) ** 2).mean()), mse_reference=float(((g - ref) ** 2).mean()), rank=float(rho), z2=float(((g - u) ** 2 / np.exp(s)).mean()),
                      sign=float((np.sign(g) == np.sign(u)).mean()), regret=float(np.where((u < 0) & (g > 0), g, 0).mean()), mean_realized=float(g.mean()), mean_predicted=float(u.mean()))
    mean = lambda k: float(np.nanmean([v[k] for v in out.values()])) if not all(math.isnan(v[k]) for v in out.values()) else math.nan
    return dict(per_asset=out, explained=1 - mean("mse") / mean("mse_reference"), **{k: mean(k) for k in ("rank", "z2", "sign", "regret", "mean_realized", "mean_predicted")})


# comparisons

def compare(control, candidate, seed=0):
    """Paired improvement per asset, control minus candidate, from two results of `score_task` (or {asset: value})."""
    take = lambda s: s if "summary" not in s else s["summary"]["loss"]["per_asset"]
    a, b = take(control), take(candidate)
    if any(v is None for v in (*a.values(), *b.values())):
        raise common.contracts.ContractError(["a failed forecast has no loss; compare the failures first"])
    return dataclasses.asdict(common.metrics.paired(a, b, seed))


def merge(scored):
    """Results of several folds or seeds as one: per-asset means with seeds averaged first"""
    rows = [r for s in scored for r in s["rows"]]
    names = dict.fromkeys(k for r in rows for k in (r["scores"] or {}) if "/" not in k and not k.startswith("loss_view"))
    summary = {}
    for n in names:
        use = [dict(asset=r["asset"], seed=r["seed"], value=None if r["scores"] is None else r["scores"][n]) for r in rows if r["scores"] is None or r["scores"].get(n) is not None]
        summary[n] = dict(common.metrics.average(use), queries=len(use))
    return dict(rows=rows, summary=summary, queries=len(rows), failed=sum(r["scores"] is None for r in rows))
