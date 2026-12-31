"""What a forecast is worth to somebody who has to act (E3): complete first-alarm policies, calibration, the last ten minutes, and whether
the flags that a forecast carries pick out the bad ones. Works on scored rows alone; no model and no outcome store is opened here.

Costs of an early or a missed change are unknown, so nothing is called optimal. Every alarm threshold t is shown with the cost ratio at which
it would be the one-step best answer: early / (early + missed) = t. The records are replayed; nobody acted on these alarms, so no savings
follow from them."""

import numpy as np


LEVELS = (0.5, 0.8, 0.9, 0.95)
THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FOLLOWED = 3000.0  # s, the part of the future over which the Brier score is integrated
LAST = 600.0  # s
BINS = (0.0, 0.02, 0.1, 0.25, 0.5, 0.75, 1.0)


def quantile(survival, edges, p):
    """Time by which the event has happened with probability p; nan where the grid does not hold it."""
    F = 1 - np.minimum.accumulate(survival)
    return float(np.interp(p, F, edges)) if F[-1] >= p > F[0] else (0.0 if p <= F[0] else np.nan)


def metric(p, arrays, outcome, protocol):
    """Everything about one forecast that the tables below need, on the curve of the registered endpoint where there is one."""
    s, e = np.asarray(arrays.get("survival_registered", arrays["survival"]), float), np.asarray(arrays["survival_edges"], float)
    if outcome.status != "observed":
        return dict(remaining=None)
    y, t = float(outcome.value), np.arange(0, FOLLOWED + 1, 60.0)
    F = 1 - np.interp(t, e, s)
    out = dict(remaining=y, risk_300=float(1 - np.interp(300, e, s)), risk_600=float(1 - np.interp(600, e, s)), integrated_brier=float(np.mean((F - (y <= t)) ** 2)))
    for q in LEVELS:
        lo, hi = quantile(s, e, (1 - q) / 2), quantile(s, e, (1 + q) / 2)
        known = np.isfinite(lo) and np.isfinite(hi)
        out |= {f"covered_{100 * q:g}": float(lo <= y <= hi) if known else None, f"width_{100 * q:g}": hi - lo if known else None}
    mean = float(np.sum(0.5 * (s[1:] + s[:-1]) * np.diff(e)))
    out |= dict(signed_error=mean - y, absolute_error=abs(mean - y), life=p["exposure"] + mean, disagreement=(p.get("numerics") or {}).get("disagreement"), copied_clock=float(p.get("clock_quality") == "copied"))
    return out


def protocol(eligible=None):
    from p14_common.artifacts import Protocol
    return Protocol("decisions on the registered endpoint", "retrospective_rul", ("power-110",), metric, eligible)


# tables from the rows of scored files: [{asset, seed, exposure, scores}]

def history_key(row):
    key = (row["asset"], row["seed"])
    return (*key, row["fold"]) if row.get("fold") is not None else key


def history_label(key):
    label = f"{key[0]} seed {key[1]}"
    return f"{label} fold {key[2]}" if len(key) == 3 else label


def history_weights(keys):
    """Equal mass per asset, then seed, then fold, for the histories present."""
    folds, seeds = {}, {}
    for key in keys:
        asset, seed = key[:2]
        seeds.setdefault(asset, set()).add(seed)
        folds[asset, seed] = folds.get((asset, seed), 0) + 1
    return {k: 1.0 / (len(seeds[k[0]]) * folds[k[:2]]) for k in keys}


def by_tool(rows):
    """{(asset, seed): rows in the order of use}; failed forecasts stay in as rows without scores."""
    out = {}
    for r in sorted(rows, key=lambda r: r["exposure"]):
        out.setdefault(history_key(r), []).append(r)
    return out


def alarm(rows, horizon, threshold, runs=1, delay=0.0):
    """The first alarm of one tool. An alarm needs `runs` forecasts in a row at or above the threshold; the tool is changed `delay` s later.
    A failed forecast raises no alarm and breaks a row."""
    n = 0
    last = [r for r in rows if r["scores"] and r["scores"]["remaining"] is not None]
    end = last[-1]["exposure"] + last[-1]["scores"]["remaining"]
    for r in rows:
        s = r["scores"]
        n = n + 1 if s and s.get(f"risk_{horizon:g}") is not None and s[f"risk_{horizon:g}"] >= threshold else 0
        if n == runs:
            left = end - r["exposure"] - delay
            return dict(alarm=r["exposure"], left=left, missed=left <= 0, early=left > horizon, discarded=max(0.0, left))
    return dict(alarm=None, left=None, missed=True, early=False, discarded=0.0)


def frontier(rows, horizons=(300.0, 600.0), runs=(1, 2), delays=(0.0, 100.0, 300.0), thresholds=THRESHOLDS):
    """One line per complete policy, tools counted equally: how many are changed too late, how many more than the horizon too early, and the
    cutting time thrown away. Tools whose life is not known cannot be judged; without any tool there is no table."""
    tools, out = {k: v for k, v in by_tool(rows).items() if any(r["scores"] and r["scores"]["remaining"] is not None for r in v)}, []
    if not tools:
        return out
    for h in horizons:
        for k in runs:
            for d in delays:
                for t in thresholds:
                    a = [alarm(v, h, t, k, d) for v in tools.values()]
                    weights = list(history_weights(tools).values())
                    mean = lambda values: float(np.average(values, weights=weights))
                    left = sorted((v["left"], w) for v, w in zip(a, weights) if not v["missed"])
                    lead = None
                    if left:
                        times, w = np.asarray(left).T
                        cdf = np.cumsum(w)
                        middle = cdf[-1] / 2
                        lead = float((times[np.searchsorted(cdf, middle)] + times[np.searchsorted(cdf, middle, side="right")]) / 2)
                    out.append(dict(horizon=h, consecutive=k, delay=d, threshold=t, cost_ratio=t / (1 - t), tools=len({key[0] for key in tools}), missed=mean([v["missed"] for v in a]), never=mean([v["alarm"] is None for v in a]),
                                    early=mean([v["early"] for v in a]), discarded_s=mean([v["discarded"] for v in a]), lead_s=lead))
    return out


def equal(rows, value):
    """Mean over tools (and seeds) of a value of their forecasts; None if no forecast has it."""
    per = {}
    for key, history in by_tool(rows).items():
        values = [x for x in map(value, history) if x is not None and np.isfinite(x)]
        if values:
            per[key] = np.mean(values)
    return float(np.average(list(per.values()), weights=list(history_weights(per).values()))) if per else None


def reliability(rows, horizon, bins=BINS):
    """Predicted against observed share of tools at the limit within the horizon, by predicted risk. Every tool has equal weight."""
    p, y, w = [], [], []
    histories = by_tool(rows)
    weights = history_weights(histories)
    for key, v in histories.items():
        ok = [r["scores"] for r in v if r["scores"] and r["scores"]["remaining"] is not None]
        p += [s[f"risk_{horizon:g}"] for s in ok]
        y += [float(s["remaining"] <= horizon) for s in ok]
        if ok:
            w += [weights[key] / len(ok)] * len(ok)
    p, y, w = map(np.array, (p, y, w))
    k = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, len(bins) - 2)
    return [dict(low=bins[j], high=bins[j + 1], forecasts=int((k == j).sum()), predicted=float(np.average(p[k == j], weights=w[k == j])), observed=float(np.average(y[k == j], weights=w[k == j])))
            for j in range(len(bins) - 1) if (k == j).any()]


def selective(rows, flag, shares=(1.0, 0.8, 0.6, 0.4)):
    """Error and width where only the forecasts with the smallest flag value are kept and the others are sent to an inspection. A flag is worth
    having if the error falls faster than when forecasts are sent away at random, for which it stays as in the first line."""
    out = []
    for q in shares:
        kept = []
        inspected = {}
        for key, v in by_tool(rows).items():
            ok = [r for r in v if r["scores"] and flag(r) is not None]
            selected = sorted(ok, key=flag)[:max(1, round(q * len(ok)))] if ok else []
            kept.extend(selected)
            inspected[key] = len(v) - len(selected)
        if kept:
            out.append(dict(kept=q, forecasts=len(kept), inspections_per_tool=float(np.average(list(inspected.values()), weights=list(history_weights(inspected).values()))),
                            absolute_error=equal(kept, lambda r: r["scores"]["absolute_error"]), width_90=equal(kept, lambda r: r["scores"]["width_90"]), covered_90=equal(kept, lambda r: r["scores"]["covered_90"])))
    return out


def summary(rows, lives=None):
    """All tables of one candidate under one set of circumstances. lives: (shortest, longest) registered life of the training tools per
    (asset, seed)."""
    good = [r for r in rows if r["scores"] and r["scores"]["remaining"] is not None]
    late = [r for r in good if r["scores"]["remaining"] <= LAST]
    get = lambda k: lambda r: r["scores"][k]
    out = dict(forecasts=len(rows), failed=sum(r["scores"] is None for r in rows), integrated_brier=equal(good, get("integrated_brier")),
               coverage={f"{100 * q:g}%": dict(covered=equal(good, get(f"covered_{100 * q:g}")), width=equal(good, get(f"width_{100 * q:g}"))) for q in LEVELS},
               last_600_s=dict(forecasts=len(late), absolute_error=equal(late, get("absolute_error")), signed_error=equal(late, get("signed_error"))) if late else None,
               reliability={f"{h:g} s": reliability(good, h) for h in (300.0, 600.0)}, frontier=frontier(rows),
               signed_error={history_label(key): [[round(r["exposure"]), round(r["scores"]["signed_error"])] for r in v if r["scores"]] for key, v in by_tool(good).items()},
               selective=dict(disagreement=selective(good, get("disagreement"))))
    # the worst tool, and how many forecasts have no such interval because it ends beyond the horizon of the forecast: these are in no average
    assets = {a: [r for r in good if r["asset"] == a] for a in sorted({r["asset"] for r in good})}
    for q in LEVELS:
        k, line = f"{100 * q:g}", out["coverage"][f"{100 * q:g}%"]
        each = {a: [r["scores"][f"covered_{k}"] for r in v if r["scores"][f"covered_{k}"] is not None] for a, v in assets.items()}
        wide = {a: [r["scores"][f"width_{k}"] for r in v if r["scores"][f"width_{k}"] is not None] for a, v in assets.items()}
        line |= dict(unbounded=sum(r["scores"][f"covered_{k}"] is None for r in good), worst=min(((float(np.mean(v)), a) for a, v in each.items() if v), default=(None, None)), widest=max(((float(np.mean(v)), a) for a, v in wide.items() if v), default=(None, None)))
    if lives:
        def outside(r):
            lo, hi = lives[history_key(r)]
            return max(lo - r["scores"]["life"], r["scores"]["life"] - hi, 0.0)
        flagged = [r for r in good if outside(r) > 0]
        out["selective"]["life outside those of the training tools"] = dict(
            flagged=len(flagged), share=len(flagged) / max(len(good), 1), error_flagged=equal(flagged, get("absolute_error")) if flagged else None,
            error_kept=equal([r for r in good if outside(r) == 0], get("absolute_error")))
    return out


def strata(rows, group):
    """{group: {score: value}} of the same forecasts split by something known at the cutoff, tools equal inside each group."""
    names = sorted({group(r) for r in rows if r["scores"]})
    return {g: dict(forecasts=sum(group(r) == g for r in rows), **{k: equal([r for r in rows if r["scores"] and group(r) == g], lambda r, k=k: r["scores"].get(k)) for k in ("absolute_error", "covered_90", "integrated_brier")})
            for g in names}


def cohort(differences, level, effect=0.1, sizes=(5, 8, 10, 15, 20, 30, 45, 60), spreads=(0.5, 1.0, 1.5, 2.0), draws=4000, seed=17):
    """How many new tools a confirmation would need (E3, E10). The paired differences between two models are drawn with the spread seen on
    the present tools times `spreads` and heavy tails; the smallest effect worth having is a share `effect` of the control's score, `level`, fixed
    beforehand. Given is the share of cohorts whose 95% t interval excludes zero. The spread of ten reused tools is itself a guess, hence the range."""
    from scipy.stats import t as student
    rng, sd, out = np.random.default_rng(seed), float(np.std(list(differences), ddof=1)), []
    for k in spreads:
        power = {}
        for n in sizes:
            x = effect * level + k * sd * rng.standard_t(5, (draws, n)) / np.sqrt(5 / 3)
            power[n] = float(np.mean(x.mean(1) - student.ppf(0.975, n - 1) * x.std(1, ddof=1) / np.sqrt(n) > 0))
        out.append(dict(spread=k * sd, power=power, tools_for_80_percent=next((n for n in sizes if power[n] >= 0.8), None)))
    return dict(smallest_effect=effect * level, rows=out)


__all__ = ["cohort", "metric", "protocol", "summary", "frontier", "alarm", "reliability", "selective", "strata"]
