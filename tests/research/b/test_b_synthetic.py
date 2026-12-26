"""The synthetic worlds: the stated truth is what a reader who knows the rules really gains. SYNTHETIC."""

import numpy as np
import pytest

from wp13_evidence import common, history, registry, report, synthetic, views


@pytest.fixture(scope="module", params=synthetic.WORLDS)
def played(request):
    c = synthetic.cohort(request.param, 5, 60, 6)
    return request.param, c, synthetic.known(request.param, 5, 6, c, c.assets)


def _losses(world, c, a, r, wear, kind):
    """Loss of the knowing reader in every view, against what really happened"""
    out = {"wear.synthetic": [], "damage.synthetic": []}
    for law in synthetic.reader(world, 5, 6, c, a, r):
        out["wear.synthetic"].append(np.nan if law is None else 0.5 * (np.log(2 * np.pi * law["wear"][1]) + (wear - law["wear"][0]) ** 2 / law["wear"][1]))
        out["damage.synthetic"].append(np.nan if law is None else -np.log(max(law["damage"][int(kind)], 1e-12)))
    return out


def test_the_stated_worth_of_a_source_is_what_the_reader_gains(played):
    world, c, known = played
    label = {k: {o.query_id: o.value for o in c.load(*v)} for k, v in dict(wear=("raw_wear", ""), kind=("event_type", "mechanism")).items()}
    got = {t: [] for t in known}
    for a in c.assets:
        t = history.Timeline(c, a)
        for n, q in enumerate(t.queries):
            r = views.reveal(t, n)
            for task, l in _losses(world, c, a, r, label["wear"][q.query_id], label["kind"][q.query_id]).items():
                g = np.array([l[b] - l[e] if r.edge((m, b, e)) else np.nan for m, b, e in views.EDGES])
                assert np.array_equal(np.isfinite(g), np.isfinite(known[task][q.query_id][0]))
                got[task].append((g, known[task][q.query_id][0], l[r.present], known[task][q.query_id][1]))
    for task, rows in got.items():
        g, k, loss, least = (np.array([v[i] for v in rows], float) for i in range(4))
        for e in range(12):
            d = (g - k)[:, e][np.isfinite(g[:, e])]
            assert abs(d.mean()) <= 3.5 * d.std() / np.sqrt(len(d)) + 1e-9, (world, task, views.EDGES[e])
        assert loss.mean() == pytest.approx(least.mean(), abs=0.08)


def test_every_world_keeps_its_promise(played):
    world, _, known = played
    w, d = ({(m, b): x for (m, b, _), x in zip(views.EDGES, np.nanmean([v[0] for v in known[t].values()], 0))} for t in ("wear.synthetic", "damage.synthetic"))
    if world == "task":  # force and photo help the wear, vibration the diagnosis, and neither the other
        assert min(w[0, 0], w[2, 0]) > 0.15 and w[1, 0] == 0 and d[1, 0] > 0.4 and d[0, 0] == d[2, 0] == 0
    elif world == "redundant":  # either is enough
        assert min(w[0, 0], w[2, 0]) > 0.25 and abs(w[0, 4]) < 1e-9 and abs(w[2, 1]) < 0.02
    elif world == "xor":  # only both
        assert d[1, 0] == d[2, 0] == 0 and d[1, 4] == pytest.approx(np.log(2)) and d[2, 2] > 0.6
    else:
        assert all(v == 0 for v in (*w.values(), *d.values()))


def test_a_wrong_prediction_does_not_pass_as_recovery(played):
    """Tables of the recovery study: predictions equal to the truth score 1, shuffled ones do not, and the least possible loss is the reader's own"""
    world, c, known = played
    if world != "task":
        return
    rng, results = np.random.default_rng(0), {}
    for arm in ("right", "shuffled"):
        rows = []
        for q, (g, h) in known["wear.synthetic"].items():
            ok = [e for e in range(12) if np.isfinite(g[e])]
            u = dict(zip(ok, g[ok] if arm == "right" else rng.permutation(g[ok])))
            s = {f"gain/0/{e}": g[e] / 2 for e in ok} | {f"gain_hat/0/{e}": u[e] / 2 for e in ok} | {f"logvar_hat/0/{e}": 0.0 for e in ok} | {f"constant_hat/0/{e}": 0.0 for e in ok}
            rows.append(dict(asset="/".join(q.split("/")[:2]), query_id=q, seed=17, scores=dict(s, loss=h, normalized=h / 2)))
        results["wear.synthetic", arm, "natural"] = dict(rows=rows)
    t = {(r["arm"], r["source"], r.get("given")): r for r in report.recoveries(results, known)}
    right, wrong = t["right", "all", None], t["shuffled", "all", None]
    assert right["rank"] == pytest.approx(1) and right["explained"] == pytest.approx(1) and right["loss"] == pytest.approx(right["least_loss"])
    assert wrong["rank"] < 0.3 and wrong["explained"] < 0.5 and t["right", 1, 0]["truth"] == 0 and t["right", 0, 0]["predicted"] > 0.07
    assert registry.task("wear.synthetic").covers("synthetic") and common.SCHEMA
