"""Speed, feed and depth of Nonastreda are not in its files. What can be said about them, and does it matter? (B2, E2)

A. Was the setting really the same for all ten tools, as the data paper says? From the raw force: the lowest line of the cut (one turn of the
   tool, whatever its number of teeth), the share of a turn in which it cuts, and the time it cuts per pass. No wear reading is used.
B. Can a hidden setting be read off the signal? In NASA and MATWI, where it is known, it is hidden for one tool at a time and estimated from the
   load of that tool's first three passes and the settings of the other tools.
C. Does it cost anything not to know it? The log wear rate of a tool left out is predicted with its setting known, estimated by B with its
   error carried along, and hidden, in which case the spread between tools has to cover it.

    python -B scripts/research/a/conditions.py [--part A|BC]        writes docs/research/a/results/conditions-*.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
FRESH = 3  # passes
PHASES = 12  # of a turn. One turn is very nearly 15 samples long, so that finer phases would stay empty
FEATURES = (0, 2, 3, 5)  # of wp11_fleet.signals: size, two bands and peakedness of the load


def turn(x, fs=1000.0):
    """(frequency of the lowest line of the cut [Hz], power at 1/2, 1/3 and 1/4 of it over the noise beside them, share of a turn in the cut).

    x [sample, 2]: in-plane force of the cutting part. The frequency is refined on the whole recording, a few thousandths of a hertz."""
    n = 1 << 17
    x = x - x.mean(0)
    P = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], 2 * n, axis=0)) ** 2).sum(1)
    f = np.fft.rfftfreq(2 * n, 1 / fs)
    near = lambda c, w: np.flatnonzero(np.abs(f - c) <= w)
    coarse = np.arange(20.0, 120.0, 0.05)
    each = np.log(np.stack([P[np.clip(np.round(k * coarse / f[1]).astype(int)[:, None] + np.arange(-6, 7), 0, len(P) - 1)].max(1) for k in range(1, 5)]))
    c = coarse[each.sum(0).argmax()]
    fine = np.arange(c - 0.06, c + 0.06, 0.0005)
    f0 = fine[np.stack([np.log(P[np.round(k * fine / f[1]).astype(int)]) for k in range(1, 7)]).sum(0).argmax()]
    line = lambda c: P[near(c, 0.03)].max() / np.median(P[near(c, 1.5)])
    phase = np.arange(len(x)) / fs * f0
    size = np.hypot(*x.T)
    # the frequency is not known well enough for the whole recording: fold two seconds at a time
    share = []
    for i in range(0, len(x) - 2000, 2000):
        k = ((phase[i:i + 2000] % 1) * PHASES).astype(int)
        v = np.array([size[i:i + 2000][k == j].mean() for j in range(PHASES)])
        share.append(np.mean(v > (v.min() + v.max()) / 2))
    return dict(hz=float(f0), below={f"1/{k}": float(line(f0 / k)) for k in (2, 3, 4)}, line=float(line(f0)), in_cut=float(np.median(share)))


def part_a():
    from scipy.io import loadmat

    from scripts.extract_features import events
    from wp10_hcdg.adapters import source
    from wp11_fleet.signals import cutting
    stored = loadmat(source.raw_root() / "forces_xyz_raw.mat", variable_names=["baseDatastore"], simplify_cells=True)["baseDatastore"]
    where, rows = {Path(str(r[0])).stem: r[3] for r in stored}, []
    for e in events("force"):
        rid, span = e["payload_ref"].split("#")[1].rstrip("]").split("[")
        a, b = map(int, span.split(":"))
        x = np.asarray(where[rid][:, a:b], float).T
        cut = cutting(x, 1000.0)
        inside = x[:len(cut) * 1000].reshape(len(cut), 1000, -1)[cut].reshape(-1, x.shape[1])[:, :2]
        rows.append(dict(tool=e["tool_id"], end=e["origin_end"], cutting_s=int(cut.sum()), load=float(np.log2(inside.std(0).mean())), **turn(inside)))
    tools = sorted({r["tool"] for r in rows}, key=lambda t: int(t.split("T")[1]))
    of = lambda k: [[r[k] for r in rows if r["tool"] == t] for t in tools]
    out = dict(recordings=len(rows), tools={t: dict(hz=float(np.median(h)), hz_range=[min(h), max(h)], in_cut=float(np.median(c)), cutting_s=float(np.median(s)), fresh_load_log2=float(np.mean(l[:FRESH])))
                                            for t, h, c, s, l in zip(tools, of("hz"), of("in_cut"), of("cutting_s"), of("load"))})
    hz = np.array([v["hz"] for v in out["tools"].values()])
    out |= dict(hz=dict(median=float(np.median(hz)), between_tools_ppm=float(1e6 * np.std(hz) / np.median(hz)), all_recordings=[min(r["hz"] for r in rows), max(r["hz"] for r in rows)], within_005_hz=int(sum(abs(r["hz"] - np.median(hz)) < 0.05 for r in rows))),
                turns_per_minute=float(60 * np.median(hz)), strength={k: float(np.median([r["below"][k] for r in rows])) for k in ("1/2", "1/3", "1/4")} | {"line itself": float(np.median([r["line"] for r in rows]))},
                in_cut=dict(median=float(np.median([r["in_cut"] for r in rows])), between_tools=float(np.std([v["in_cut"] for v in out["tools"].values()]))),
                duration=dict(between_tools_log2=float(np.std(np.log2([v["cutting_s"] for v in out["tools"].values()]), ddof=1)),
                              correlation_with_fresh_load=float(np.corrcoef(np.log2([v["cutting_s"] for v in out["tools"].values()]), [v["fresh_load_log2"] for v in out["tools"].values()])[0, 1])),
                fresh_load=dict(between_tools_log2=float(np.std([v["fresh_load_log2"] for v in out["tools"].values()], ddof=1))))
    return out


def rates(dataset, seed=17):
    """{tool: (posterior mean log wear rate, its standard deviation)} on the common scale of domains.py, from the readings up to the limit."""
    import torch

    from wp12_research import domains as D
    from wp12_research.process import Noise
    from wp12_research.smc import Filter, Settings, joined
    from wp12_research.train import grade_timeline
    tools = D.histories(dataset)
    law, sigma = D.static(D.Tables().fit(tools))
    wide = D.moved(law, float(law.mu), 1.5, float(law.w0_mean), 12.0)
    with torch.no_grad():
        out = Filter(wide, settings=Settings(128, 25, grades=True), grade_sigma=sigma).run(grade_timeline(D.cohort(tools)), Noise(seed, stage="conditions"))
        c, T = out.last, len(tools)
        w, u = torch.exp(Filter.combine(c.logw, c.log_z, out.quadrature, T)), joined(c.x, T).u
        m = (w * u).sum(1, keepdim=True)
        sd = torch.sqrt((w * (u - m) ** 2).sum(1))
    # a wide normal prior went in; what the readings alone say is needed for a regression
    p = (1 / sd ** 2 - 1 / 1.5 ** 2).clamp_min(1e-3)
    return {h.asset.key.split("/")[1]: (float(m[i] / sd[i] ** 2 / p[i]), float(p[i] ** -0.5)) for i, h in enumerate(tools)}


def regress(X, y, v, ridge, prior_sd=None):
    """Posterior (mean, covariance) of the coefficients (constant first) of y ~ N(X b, v + s2), and s2, by a small grid on s2."""
    A, best = np.column_stack([np.ones(len(y)), X]), None
    P = np.diag([1e-4] + [1 / ridge ** 2] * X.shape[1])
    for s2 in np.geomspace(0.01, 2.0, 24):
        w = 1 / (v + s2)
        C = np.linalg.inv((A * w[:, None]).T @ A + P)
        b = C @ (A * w[:, None]).T @ y
        ev = -0.5 * (np.sum(w * (y - A @ b) ** 2) + b @ P @ b - np.log(w).sum() - np.linalg.slogdet(C)[1]) - 0.5 * np.log(s2) ** 2 / 4
        if best is None or ev > best[0]:
            best = ev, b, C, s2
    return best[1:]


def predict(fit, x, vx=None):
    """(mean, variance) at x; vx: covariance of x itself."""
    b, C, s2 = fit
    a = np.concatenate([[1.0], x])
    more = 0.0 if vx is None else b[1:] @ vx @ b[1:] + np.trace(vx @ C[1:, 1:])
    return a @ b, a @ C @ a + s2 + more


def score(y, v, m, s2):
    return float(-0.5 * np.log(2 * np.pi * (s2 + v)) - 0.5 * (y - m) ** 2 / (s2 + v))


def part_bc(common):
    from wp11_fleet.data import CONDITIONS, load
    out = {}
    for d, use in (("nasa", (0, 1, 3)), ("matwi", (0, 1, 2, 3))):
        with np.load(Path(common) / f"{d}-series.npz") as f:
            tool, values = f["tool"], f["values"]
        got, known = rates(d), {t.name: np.array(t.x)[list(use)] for t in load(d)}
        at = {n: next((k for k in dict.fromkeys(tool) if k.lower().replace(" ", "") == n.lower()), None) for n in got}
        there = [j for j in FEATURES if np.isfinite(values[:, 0, j]).any()]  # NASA has no high bands: its signals are sampled too slowly
        fresh = {n: np.array([np.nanmean(values[tool == k, 0, j][:FRESH]) if np.isfinite(values[tool == k, 0, j][:FRESH]).any() else np.nan for j in there]) for n, k in at.items() if k is not None}
        names = [n for n in got if n in known and n in fresh and np.isfinite(fresh[n]).all()]
        X, S = np.stack([known[n] for n in names]), np.stack([fresh[n] for n in names])
        y, v = np.array([got[n][0] for n in names]), np.array([got[n][1] ** 2 for n in names])
        rows = []
        for i, n in enumerate(names):
            o = np.arange(len(names)) != i
            mS, sS, mX = S[o].mean(0), S[o].std(0) + 1e-6, X[o].mean(0)
            Z = (S - mS) / sS
            guess, err = np.zeros(X.shape[1]), np.zeros(X.shape[1])
            for j in range(X.shape[1]):
                f = regress(Z[o], X[o, j], np.full(o.sum(), 1e-4), 1.0)
                guess[j], err[j] = predict(f, Z[i])
            law = regress(X[o] - mX, y[o], v[o], 1.0)
            none = regress(np.zeros((o.sum(), 1)), y[o], v[o], 1.0)
            rows.append(dict(tool=n, setting=X[i].tolist(), guess=guess.tolist(), guess_sd=np.sqrt(err).tolist(), average=mX.tolist(), rate=float(y[i]),
                             log_score=dict(known=score(y[i], v[i], *predict(law, X[i] - mX)), estimated=score(y[i], v[i], *predict(law, guess - mX, np.diag(err))), hidden=score(y[i], v[i], *predict(none, np.zeros(1))),
                                            average_setting=score(y[i], v[i], *predict(law, np.zeros(X.shape[1]))))))
        err = lambda k: np.abs(np.array([np.array(r[k]) - r["setting"] for r in rows])).mean(0).tolist()
        z = np.array([(np.array(r["guess"]) - r["setting"]) / r["guess_sd"] for r in rows])
        mean = {k: float(np.mean([r["log_score"][k] for r in rows])) for k in rows[0]["log_score"]}
        rng = np.random.default_rng(0)
        diff = {k: np.array([r["log_score"][k] - r["log_score"]["hidden"] for r in rows]) for k in ("known", "estimated", "average_setting")}
        ci = {k: np.quantile(w[rng.integers(0, len(w), (10000, len(w)))].mean(1), [0.025, 0.975]).tolist() for k, w in diff.items()}
        out[d] = dict(tools=len(rows), left_out=sorted(set(got) - set(names)), signal_features=there, settings=[CONDITIONS[j] for j in use], error_from_signal=err("guess"), error_of_the_average=err("average"), inside_two_sd=float(np.mean(np.abs(z) < 2)),
                      log_score=mean, against_hidden={k: dict(mean=float(w.mean()), interval=ci[k], better=int((w > 0).sum())) for k, w in diff.items()}, rows=rows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("A", "BC"))
    p.add_argument("--common", default="D:/Project14/hcdg-fp/data/common")
    a = p.parse_args()
    from p14_common import manifests
    for name, make in (("A", part_a), ("BC", lambda: part_bc(a.common))):
        if a.part in (None, name):
            body = make()
            where = ROOT / f"docs/research/a/results/conditions-{name}.json"
            manifests.write_atomic(where, json.dumps(dict(body, code=manifests.code_state(ROOT), written_by="scripts/research/a/conditions.py"), indent=1, default=float) + "\n")
            print(where)
            print(json.dumps({k: v for k, v in body.items() if k not in ("tools",)}, indent=1, default=float)[:3500] if name == "A" else
                  json.dumps({d: {k: v for k, v in b.items() if k != "rows"} for d, b in body.items()}, indent=1, default=float))
