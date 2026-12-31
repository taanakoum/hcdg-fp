"""From a scope to a fitted arm, and from a visible prefix to its forecast."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
from p14_common import api
from p14_common.replay import queries, visible_prefix
from p14_common.synthetic import REGISTRY
from wp12_research import train
from wp12_research.process import Noise
from wp12_research.v4 import pipeline, tools, training
from wp12_research.v4.model import build_model


class Other:
    """Labels in which the wear of one tool is another one."""

    def __init__(self, labels, asset, add):
        self.labels, self.asset, self.add = labels, asset, add

    def __getattr__(self, name):
        got = getattr(self.labels, name)
        if name != "outcomes":
            return got

        def changed(scope, *a, **k):
            return [replace(o, value=o.value + self.add) if o.asset == self.asset and o.value is not None else o for o in got(scope, *a, **k)]
        return changed


def upstream(small, labels, root):
    return pipeline.upstream(small.scope, small.v31, 17, train.Stages(root, "x"), "synthetic", small.store, labels, small.records.records, small.records.links, lambda m: None)


def test_tools_that_choose_the_epochs_leave_no_trace_in_what_is_watched(small, tmp_path):
    s = small.config.arm("a43")
    held = training.held_out(len(small.scope.fit), 1, 17)
    states = []
    for n, labels in enumerate((small.labels, Other(small.labels, small.scope.fit[held[0]], 25.0))):
        up = upstream(small, labels, tmp_path / str(n))
        watched, refit = pipeline.rounds_of(s, up, 17, small.store, small.config.hardware)
        assert watched.round.left == held and refit.round.left == [] and watched.up.data.scope.role == "nested"
        t = training.Trainer(watched.round.make(), watched.tools, s, 17, **watched.round.about)
        t.train = watched.round.train
        plan, opt = training.PLANS["observation"], None
        opt = torch.optim.AdamW(t.groups(plan.parts, 1e-3))
        assert t.update("observation", plan, opt, 0, 0, 1, t.train, {}) is not None
        states.append((watched, refit, {k: v.clone() for k, v in t.model.state_dict().items()}))
    (a, ra, x), (b, rb, y) = states
    assert all(torch.equal(x[k], y[k]) for k in x), "the wear of a tool that was left out moved the watched model"
    assert a.up.data.scale == b.up.data.scale and a.up.data.sigma == b.up.data.sigma
    for t in range(len(small.scope.fit)):  # its readings come from a reader that has not seen it either
        assert np.array_equal(a.tools.proxies[t].z, b.tools.proxies[t].z, equal_nan=True)
    assert not np.array_equal(ra.tools.wear[held[0]], rb.tools.wear[held[0]]) 
    assert any(not np.array_equal(p.z, q.z, equal_nan=True) for p, q in zip(ra.tools.proxies, rb.tools.proxies))  # the final round did learn from it


def test_a_tool_left_out_is_read_like_one_to_be_forecast(small):
    held = [1]
    up = pipeline.nested(small.up, held)
    own = small.up.again(pipeline.inner_scope(small.scope, held))
    e = small.up.data.events[1]
    raw, vector = own.data.fitted_reader["reader"](e, {i: small.store[i] for i in e.ids})
    z, _ = own.data.fitted_reader["calibrator"](e.src, raw, small.up.data.sources)
    assert np.array_equal(up.data.fitted_reader["z"][e.asset], z, equal_nan=True) and up.registry(small.store).digest != small.up.registry(small.store).digest
    assert small.scope.fit[1].key not in repr(up.registry(small.store)) and small.scope.fit[1].key in repr(small.up.registry(small.store))


def test_the_event_target_comes_from_the_readings_alone(small):
    e = small.up.data.events[0]
    s, n = e.s[e.passes], len(e.passes)
    w = np.linspace(60, 130, n)
    low, high, seen = tools.brackets([e], [w], 110.0, 4.0)[0]
    margin = 1.476 * 4.0
    assert seen == 1 and w[s <= low].max() <= 110 - margin < w[s > low].min() and w[s >= high].min() >= 110 + margin > w[s < high].max()
    assert tuple(tools.brackets([e], [np.minimum(w, 112.0)], 110.0, 4.0)[0]) == (low, low, 0)  # nothing clearly above: open, not filled in
    late = w.copy()
    late[2] = 160.0  # one wrong reading early on does not end the life
    assert tuple(tools.brackets([e], [late], 110.0, 4.0)[0]) == (low, high, 1)
    a, b = (tools.real(small.up.data, small.up.process, 17, k).passage for k in ("readings", "imputed"))
    assert not np.array_equal(a, b)
    again = tools.real(small.up.data, None, 17).passage  # no process is asked
    assert np.array_equal(a, again)


def test_the_pretexts_hide_what_they_ask_for(small, monkeypatch):
    t = small.trainer()
    T, picked, rng = t.tools, [0, 1, 2], np.random.default_rng(0)
    seen, first = [], t.model.history.forward
    ev, px, lo, hi, tl = t.see(T, picked)
    monkeypatch.setattr(t.model.history, "forward", lambda x, *a, **k: seen.append(x) or first(x, *a, **k))
    parts, count = t.pretexts(T, picked, t.views, tl, tl.y.detach(), rng)
    assert set(parts) == {"masked", "retrieval", "next"} and min(count.values()) > 0
    whole = pipeline.Inputs.of(ev, px, t.scaler, training.SCALE)
    clean, cut = whole.features, seen[0].features
    gone = (cut[..., :12] == 0).all(-1) & (clean[..., :12] != 0).any(-1)
    assert int(gone.sum()) == count["masked"] and bool((cut[gone][:, training.WIDTH:] == 0).all())
    for m, was in ((cut[gone][:, 12:training.WIDTH], clean[gone][:, 12:training.WIDTH]), (seen[0].meta[gone], whole.meta[gone])):  # of a hidden recording the delivery is
        assert torch.equal(m[:, :8], was[:, :8].to(m)) and bool((was[:, 8:] != 0).any()) and bool((m[:, 8:] == 0).all())  # known, its blur and clipping are not (plan 1416)
    assert torch.equal(seen[0].meta[~gone], whole.meta[~gone].to(cut))
    assert torch.equal(cut[~gone], clean[~gone].to(cut))
    family = np.array(t.model.sources.families)
    for a, e in enumerate(ev):  # nothing of the same family and pass is left beside a hidden recording: a sentence would tell it
        g = gone[a, :len(e.ids)].numpy()
        told = {(family[k], p) for k, p in zip(e.src[g], e.at[g])}
        assert not any((family[k], p) in told for k, p in zip(e.src[~g], e.at[~g]) if np.isfinite(px[a].z[(e.src == k) & (e.at == p)]).any())
    for n in parts:
        g = torch.autograd.grad(parts[n], [p for p in t.model.history.parameters()], retain_graph=True, allow_unused=True)
        assert any(v is not None and float(v.abs().sum()) > 0 for v in g), n


def test_forecasts_of_the_matched_regime_share_their_wear(small, fitted):
    a, b = fitted("a43"), fitted("no_rate_evidence")
    q = a.asked[len(a.asked) // 2]
    told = {v.query_id: 40.0 for v in a.asked}
    base = lambda: b.fitted.forecaster(small.store, draws=32, anchors=told)
    out = {}
    for name, f in (("a43", a.fitted), ("no_rate_evidence", b.fitted)):
        g = f.forecaster(small.store, draws=32, anchors=told, damage=base(), match=dict(step=0.5, rate=False))
        P = api.predict(a.prefix(q), g, "matched", None)
        assert P.failed is None or not P.failed
        out[name] = (P, g.present(a.prefix(q))[2], g.overlap)
    (P, x, m), (Q, y, n) = out.values()
    assert torch.equal(x.W, y.W) and not torch.equal(x.z, y.z)
    assert np.array_equal(P.arrays["wear_quantiles"], Q.arrays["wear_quantiles"]) and not np.array_equal(P.arrays["change"], Q.arrays["change"])
    assert np.isclose(P.point["wear"], float(x.W.mean())) and {"lost", "thin", "least", "particles"} <= set(m)
    said = {s.task: s.supported for s in P.support}
    assert said["matched"] == (m["empty"] == 0)


def test_a_matched_forecast_of_the_mesh_law_starts_at_the_matched_wear_and_never_falls(small, fitted):
    a, b = fitted("a42"), fitted("no_rate_evidence")
    told = {v.query_id: 40.0 for v in a.asked}
    inside = 0
    for q in a.asked[2:-1:2]:
        g = a.fitted.forecaster(small.store, draws=32, anchors=told, damage=b.fitted.forecaster(small.store, draws=32, anchors=told), match=dict(step=0.5, rate=False))
        _, _, y, _, (_, tl, *_) = g.present(a.prefix(q))
        w, *_ = g.future(y, tl, Noise(1))
        inside += abs(float(tl.s[0, -1]) / 0.05 - round(float(tl.s[0, -1]) / 0.05)) > 1e-3
        assert (w[:, 0] >= y.W[0, :, 0] - 1e-9).all() and (w.diff(dim=-1) >= -1e-9).all()
    assert inside  # at least one cutoff lies inside a cell


def test_what_comes_later_changes_no_forecast_and_replay_agrees(small, fitted):
    """The networks run in single precision, where a longer history rounds its sums in another order: 1e-6 um there. The next test asks for more."""
    a = fitted("a43")
    q = a.asked[4]
    same = lambda x, y: all(np.allclose(np.asarray(x.arrays[k], float), np.asarray(y.arrays[k], float), rtol=0, atol=1e-6, equal_nan=True) for k in x.arrays)
    one = api.predict(a.prefix(q), a.fitted.forecaster(small.store, draws=32), "natural", None)
    f = a.fitted.forecaster(small.store, draws=32)
    for v in a.asked[:7]:  # step by step, and past the query
        got = api.predict(a.prefix(v), f, "natural", None)
        assert v.query_id != q.query_id or same(one, got)
    assert same(one, api.predict(a.prefix(q), f, "natural", None))


def test_in_double_precision_the_replay_is_the_fresh_run(small):
    """V4, III.2: 1e-7 absolute and 1e-5 relative for deterministic double precision."""
    torch.manual_seed(0)
    s = small.config.arm("a43")
    model = build_model(s, small.up.registry(small.store), small.up.data.reader_digest, small.scope.digest, 17, torch.float64).eval()
    b = pipeline.Basis(small.up, small.tools, None, SimpleNamespace(left=[]), model, "untrained")
    f = pipeline.assembled(s, "a43", b, small.scope, 17, {})
    asset = small.scope.predict[0]
    mine = [r for r in small.records.records if r.acquisition.asset == asset]
    link, asked = [k for k in small.records.links if k.child in {r.event_id for r in mine}], queries(mine, asset)
    step = f.forecaster(small.store, draws=16)
    for q in asked[:8]:
        p = visible_prefix(mine, link, q, None, REGISTRY)
        x, y = (api.predict(p, g, "natural", None) for g in (step, f.forecaster(small.store, draws=16)))
        assert not x.failed and all(np.allclose(np.asarray(x.arrays[k], float), np.asarray(y.arrays[k], float), rtol=1e-5, atol=1e-7, equal_nan=True) for k in x.arrays)
    a, b = step.sessions[asset.key, 1], f.forecaster(small.store, draws=16)
    b.state(p)
    assert all(float((a.states[g].x.W - b.sessions[asset.key, 1].states[g].x.W).abs().max()) < 1e-9 for g in a.states)
