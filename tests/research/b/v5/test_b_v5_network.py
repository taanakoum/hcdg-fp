"""The V5 network: exact views, no leak through graph, utility or experts, coherent mixtures, and a factory that refuses."""

import dataclasses
import math

import pytest
import torch

from wp13_evidence import common, history, registry, views
from wp13_evidence import study as studies
from wp13_evidence.v5 import backbone, domain, evidence_graph, experts, latent, lifetime, model
from wp13_evidence.v5 import views as seen_views

HISTORY = ("continuous", "cde", "release")


@pytest.fixture
def double():
    """The clock features of V3 follow the default type"""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def alone(study, asset, n, s):
    """A replay in which the sources outside the view were never recorded"""
    r = study.reveals(asset, [n])[0]
    sight = views.exact(study.timeline(asset), n, s)
    present = r.present & s
    members = tuple(tuple(e.event_id for e in sight.fresh if e.source is None or v >> e.source & 1) if not v & ~present else None for v in range(8))
    return views.Reveal(sight, present, members, None, n)


@pytest.mark.parametrize("history", HISTORY)
def test_every_view_of_a_batch_equals_a_replay_of_its_own(small, double, history):
    """History, graph, utility, router and laws of all eight views from one batch, against a separate replay per view, in float64 within 1e-7"""
    a, numbers = small.cohort.assets[0], [3, 6]
    net = small.net(stir=0.05, history=history, latest=3, decoder_life="grid").double().eval()
    reveals = small.study.reveals(a, numbers)
    with torch.no_grad():
        out = net(small.pack(numbers, double=True), torch.arange(8).expand(2, -1))
        for i, n in enumerate(numbers):
            for s in range(8):
                if not reveals[i].valid(s):
                    continue
                one = net(small.study.pack([alone(small.study, a, n, s)]).to("cpu", torch.float64))
                for k in out.params:
                    assert torch.allclose(out.params[k][i, s], one.params[k][0, 0], atol=1e-7, rtol=1e-5), (n, s, k)
                assert torch.allclose(out.draws[0].log_weight[i, s], one.draws[0].log_weight[0, 0], atol=1e-7)


@pytest.mark.parametrize("more", [dict(), dict(evidence=True), dict(routing="attention", experts=1, decoder=2), dict(decoder_life="flow", law="flow")])
def test_a_concealed_source_changes_nothing_in_a_view_without_it(small, more):
    """The content of source 0 of the reveal is replaced by noise after packing. Views without it stay bit-identical, and so does what is said about the others."""
    net = small.net(stir=0.05, **more).eval()
    batch = small.pack([5])  # one query: what is fresh for one is lawful history for the next
    without, with_ = [s for s in range(8) if not s & 1], [s for s in range(8) if s & 1]
    masks = torch.arange(8).expand(1, -1)
    with torch.no_grad():
        x = net(batch, masks)
        local = net.backbone.local(batch)
        hit = batch.f_event[batch.f_source == 0]
        tokens = local.tokens.clone()
        tokens[hit] += 5.0
        other = dataclasses.replace(batch, ev_quality=batch.ev_quality.clone())
        other.ev_quality[hit] += 3.0
        y = net(other, masks, local=dataclasses.replace(local, tokens=tokens))
    ok = batch.mask_valid
    for k in x.params:
        a, b = x.params[k], y.params[k]
        assert torch.equal(a[:, without][ok[:, without]], b[:, without][ok[:, without]]), k
    assert any(not torch.allclose(x.params[k][:, with_], y.params[k][:, with_]) for k in x.params)
    unaffected = [i for i, (m, s, _) in enumerate(views.EDGES) if m != 0 and not s & 1]
    assert torch.equal(x.draws[0].stats[:, :, unaffected], y.draws[0].stats[:, :, unaffected])
    assert torch.equal(x.draws[0].effects[:, :, without], y.draws[0].effects[:, :, without])


def test_the_future_cannot_change_an_earlier_forecast_and_no_label_is_read(small):
    a = small.cohort.assets[0]
    order, c, changed = small.study.timeline(a).queries[3].order, small.cohort, {}
    for r in c.by_asset[a]:
        if r.release.order > order and r.event_id in c.payloads:
            p = c.payloads[r.event_id]
            changed[r.event_id] = dataclasses.replace(p, values="Mutated 9.99 V." if p.kind == "text" else p.values[..., ::-1].copy())

    def load(kind, definition):
        raise AssertionError("a forecast read a label")
    other = dataclasses.replace(c, payloads=c.payloads.with_changes(changed), load=load)
    s = studies.Study({"synthetic": other}, small.world.scope, small.world.readers, validation=small.study.validation, fitted=small.study.fitted)
    net = small.net(stir=0.05).eval()
    with torch.no_grad(), common.labels.inference():
        x, y = (net(v.pack(v.reveals(a, [0, 1, 2, 3]))) for v in (small.study, s))
    assert changed and all(torch.equal(x.params[k], y.params[k]) for k in x.params)


@pytest.mark.parametrize("history", HISTORY)
def test_recordings_that_arrive_together_have_no_order(small, double, history):
    net = small.net(stir=0.05, history=history, decoder_life="grid").double().eval()
    batch = small.pack([5], double=True)
    f = batch.f_event.shape[1]
    turn = torch.arange(f).flip(0)
    other = dataclasses.replace(batch, f_event=batch.f_event[:, turn], f_source=batch.f_source[:, turn], f_member=batch.f_member[:, :, turn], f_offset=batch.f_offset[:, turn],
                                f_root=torch.cat([batch.f_root[:, turn][:, :, turn], batch.f_root[:, turn][:, :, f:]], 2))
    with torch.no_grad():
        x, y = net(batch), net(other)
    assert all(torch.allclose(x.params[k], y.params[k], atol=1e-9) for k in x.params)


def test_a_message_needs_a_sender_that_was_there(small):
    """No edge from a later node to an earlier one, none from an empty place, none to itself; the pooled node is as late as its latest member"""
    batch = small.pack()
    for latest in (None, 2):
        s = seen_views.see(batch, latest)
        n = len(batch)
        for i in range(n):
            row, group = batch.row_event[batch.q_row[i]], batch.row_group[batch.q_row[i]]
            of = {int(e): int(g) for e, g in zip(row, group) if e >= 0}
            when = [max((of[int(e)] for e in s.weight[i, j].nonzero()[:, 0]), default=-1) for j in range(s.weight.shape[1])]
            assert all(w < int(batch.q_group[i]) for w in when)
            for a in range(len(when)):
                for b in range(len(when)):
                    assert bool(s.old_edge[i, a, b]) == (when[a] >= 0 and when[b] >= 0 and when[b] <= when[a] and a != b)
            assert sorted(set(int(e) for e in s.weight[i].nonzero()[:, 1])) == sorted(e for e, g in of.items() if g < int(batch.q_group[i]))  # nothing is dropped
        assert bool(s.old_pooled.any()) == (latest == 2)
    net = small.net(stir=0.05).eval()
    with torch.no_grad():
        all_, some = net(batch), None
        net.config = dataclasses.replace(net.config, latest=None)
        some = net(batch)
    assert all(torch.equal(all_.params[k], some.params[k]) for k in some.params)  # short histories: the limit of 16 is not reached


def test_a_domain_code_is_neutral_at_the_start_and_an_empty_support_corrects_nothing(small):
    net = small.net(draws=(1, 3)).eval()
    batch = small.pack([4])
    with torch.no_grad():
        x = net(batch)
        assert x.code.count == 0 and all(torch.allclose(a.stats, b.stats) for a, b in zip(x.draws, x.draws[1:]))  # FiLM starts as the identity
        net = small.net(stir=0.1, draws=(1, 3)).eval()
        z = torch.randn(2, 128)
        assert net.local(z, torch.randn(32), 0) is None and bool((net.local(z, torch.randn(32), 2) != 0).any())
        state = net.encode(batch)
        support = net.domain.infer(net.represent(state), batch.q_context)
        y0, y1 = net(batch), net(batch, code=support)
        assert support.count == 1 and any(not torch.allclose(y0.params[k], y1.params[k]) for k in y0.params)
        assert net.domain.infer(net.represent(state)[:0], batch.q_context[:0]).count == 0
        assert float(net.domain.prior().kl()) == 0 and float(support.kl()) > 0
        again = net(batch)
        assert all(torch.equal(y0.params[k], again.params[k]) for k in y0.params)  # the draws of a forecast are fixed numbers
    assert domain.choose(dict(shared=1.0, local=0.9)) == "local" and domain.choose(dict(shared=1.0, local=1.0)) == "shared" and domain.choose(dict(shared=1.0)) == "shared"


def test_a_missing_source_has_no_latent_draw():
    e = latent.Evidence(8)
    x, h, q, there = torch.zeros(2, 8), torch.randn(2, 8), torch.randn(2, 8), torch.tensor([True, False])
    out, kl, info = e(x, h, q, there, torch.randn(2, 64))
    assert bool((out[1] == 0).all()) and bool((out[0] != 0).any()) and float(kl[1].detach()) == 0 and float(kl[0].detach()) > 0
    assert latent.ramp(0) == 0 and latent.ramp(5) == pytest.approx(5e-4) and latent.ramp(30) == 1e-3
    m, s = torch.randn(5, 64), torch.randn(5, 64)
    p = torch.distributions.kl_divergence(torch.distributions.Normal(m, torch.exp(s)), torch.distributions.Normal(0, 1)).sum()
    assert torch.allclose(domain.Code(m, s, 5).kl().float(), p)


def test_one_set_of_weights_per_lifetime_keeps_survival_falling(small):
    net = small.net(stir=0.1).eval()
    with torch.no_grad():
        y = net(small.pack())
    f = y.forecasts["life.synthetic"]
    m = lifetime.Mixture(f.life, f.log_weight)
    s = torch.stack([m.log_survival(30.0 * i) for i in range(40)], -1)
    assert f.log_weight.shape[-1] == 4 and bool((s.diff(dim=-1) <= 0).all())
    for v in y.forecasts.values():
        assert torch.allclose(torch.logsumexp(v.log_weight, -1), torch.zeros_like(v.log_weight[..., 0]), atol=1e-6)


def test_sparse_routing_uses_two_experts_and_still_teaches_all():
    torch.manual_seed(0)
    r = experts.Router(8, 5, "top2")
    pooled, q, g = torch.randn(3, 1, 2, 256), torch.randn(3, 1, 2, 8), torch.randn(3, 1, 2, 8)
    w = r(pooled, q, g, torch.zeros(32), torch.zeros(3, 1, dtype=torch.bool))
    p = torch.exp(w)
    assert bool(((p > 1e-9).sum(-1) == 2).all()) and torch.allclose(p.sum(-1), torch.ones(3, 1, 2, dtype=torch.float64), atol=1e-9)
    l = torch.randn(3, 1, 2, 5, dtype=torch.float64, requires_grad=True)
    torch.logsumexp(w + l, -1).sum().backward()
    assert bool((r.net[-1].weight.grad.abs().sum(1) > 0).all()) and bool(torch.isfinite(r.net[-1].weight.grad).all())
    off = experts.dropped((4000, 4), 0.9, torch.Generator().manual_seed(0))
    assert bool((~off).any(-1).all()) and float(off.float().mean()) > 0.6
    assert torch.equal(experts.Router(8, 4, "equal")(pooled, q, g, torch.zeros(32), torch.zeros(3, 1, dtype=torch.bool)), torch.full((3, 1, 2, 4), -math.log(4), dtype=torch.float64))


def test_without_evidence_only_the_clock_speaks(small):
    """All three sources concealed at the first query: the null key takes the whole attention and every law stays proper"""
    net = small.net(stir=0.05).eval()
    batch = small.pack([0])
    with torch.no_grad():
        y = net(batch, torch.zeros(1, 1, dtype=torch.int64))
    assert float(y.mass[..., -1].min()) == pytest.approx(1) and all(bool(torch.isfinite(v).all()) for v in y.params.values())


def test_the_registered_capacities():
    """Widths, blocks, decoder, graph and experts of the table; the blocks alone are 4.74, 14.2 and 37.8 million parameters"""
    dims = dict(signal=512, image=768, text=1024)
    from wp13_evidence import targets
    fits = {"wear.nonastreda": targets.TaskFit(mean=80, sd=20), "life.nonastreda": targets.TaskFit(bins=60)}
    facts, rows = model.Registry(fits, "s"), {}
    with torch.device("meta"):
        for name, more in dict(v4=dict(dim=256, layers=6, expansion=1024, decoder=2, routing="attention", experts=1), v5=dict(), large=dict(dim=512, layers=12, expansion=2048, decoder=4, graph=4, experts=8)).items():
            net = model.Model(model.Config(arm=name, dims=dims, **more), facts)
            rows[name] = model.count(net)
            attention = sum(p.numel() for n, p in net.backbone.blocks.named_parameters() if ".bias.net" not in n)
            assert attention == pytest.approx(dict(v4=4.74e6, v5=14.2e6, large=37.8e6)[name], rel=0.01)
    assert rows["v4"]["total"] < rows["v5"]["total"] < rows["large"]["total"]


def test_every_tensor_belongs_to_one_part(small):
    for more in (dict(), dict(routing="attention", experts=1, decoder=2), dict(evidence=True), dict(signal="quality", local=False), dict(graph=0, decoder=2)):
        net = small.net(**more)
        ids = [id(p) for v in net.groups().values() for m in v for p in m.parameters()]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in net.parameters()}


def test_the_factory_refuses_what_it_cannot_vouch_for(small):
    base = dict(arm="v5", dims=dict(signal=32, image=588, text=64), dim=32, heads=4, layers=1, expansion=64, native_signal="multiscale")
    build = lambda c=None, f=None, **k: model.build_model(dict(base, **(c or {})), f or small.registry, **k)
    change = lambda **k: dataclasses.replace(small.registry, **k)
    native = change(features=dict(signal="abc", image="def"))
    bad = {n: dataclasses.replace(f, bins=0) if n == "life.synthetic" else f for n, f in small.registry.fits.items()}
    for call in (lambda: build(dict(arm="")), lambda: build(arms=("v4",)), lambda: build(dict(depth=3)), lambda: build(f=change(fits={})), lambda: build(f=change(fits=bad)),
                 lambda: build(f=change(units=("furlongs",))), lambda: build(encoders=dict(signal="abc")), lambda: build(dict(arm="test")), lambda: build(dict(arm="v6")),
                 lambda: build(f=native), lambda: build(f=native, encoders=dict(signal="abc")), lambda: build(f=native, encoders=dict(signal="abc", image="xyz")), lambda: build(dict(dims=dict(signal=32)))):
        with pytest.raises(model.Refused):
            call()
    with pytest.raises(ValueError):
        build(dict(experts=4, routing="attention"))
    with pytest.raises(ValueError, match="decoder"):  # a third decoder layer reads the graph; without one it was silently left out
        build(dict(graph=0))
    assert build(arms=("v5",)).config.arm == "v5" and build().config.arm == "v5" and build(f=native, encoders=dict(image="def", signal="abc")).config.arm == "v5"


def test_an_older_checkpoint_starts_only_what_is_listed(small):
    a, b = small.net(seed=1), small.net(seed=2)
    names = [k for k in a.state_dict() if k.startswith("backbone.local.")]
    report = model.start_from(b, a.state_dict(), names, "s", "s")
    assert report["copied"] == sorted(names) and "ask.kind.weight" in report["fresh"]
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in names) and not torch.equal(a.ask.kind.weight, b.ask.kind.weight)
    with pytest.raises(model.Refused):
        model.start_from(b, a.state_dict(), names, "s", "other")
    with pytest.raises(model.Refused):
        model.start_from(b, a.state_dict(), ["backbone.nothing"], "s", "s")


def test_shapley_shares_add_up_to_the_whole_benefit():
    f = torch.cat([torch.zeros(5, 1), torch.randn(5, 7)], 1).double()
    s = evidence_graph.shapley(f)
    assert torch.allclose(s.sum(-1), f[:, 7])
    parity = torch.tensor([[0.0] * 7 + [math.log(2)]], dtype=torch.float64)
    assert torch.allclose(evidence_graph.shapley(parity), torch.full((1, 3), math.log(2) / 3, dtype=torch.float64))
    c = evidence_graph.coefficients(f)
    assert torch.allclose(evidence_graph.faces_of(c), evidence_graph.faces(f)) and torch.allclose(evidence_graph.benefits_of_gains(evidence_graph.edges(f)), f)


assert registry.TASKS


@pytest.mark.parametrize("life", ["hazard", "flow", "grid"])
def test_a_forecast_over_several_draws_is_the_mean_of_their_laws(small, life):
    """Every decoder has to be joined over the draws of the domain code. The grid once lost its mass at zero here and stopped the training."""
    net = small.net(stir=0.1, decoder_life=life, draws=(3, 3)).eval()
    batch = small.pack([4])
    noise = net.innovations(3, batch, torch.Generator().manual_seed(1))
    with torch.no_grad():
        whole = net(batch, noise=noise)
        parts = [net(batch, noise=(noise[0][i:i + 1], None), draws=1) for i in range(3)]
        f, g = whole.forecasts["life.synthetic"], [p.forecasts["life.synthetic"] for p in parts]
        y = small.study.supervision.batch(batch.query_ids)["life.synthetic"]
        assert torch.allclose(torch.exp(-f.loss(y)), torch.stack([torch.exp(-v.loss(y)) for v in g]).mean(0), rtol=1e-9)
        assert torch.isfinite(whole.params["life.synthetic"]).all()


def test_equal_views_are_computed_once_and_say_the_same(small):
    """What a seal holds does not depend on how it was computed. A view with a source that never arrived has no members of its own; it is answered by the view without that source."""
    net = small.net(stir=0.05, experts=2, draws=(1, 3)).eval()
    masks = torch.tensor([model.FULL, *range(8)])
    seen = []
    forward = net.draw

    def counted(state, p, q, asked, code, count, noise, masks, *a, **k):
        seen.append(masks.shape[1])
        return forward(state, p, q, asked, code, count, noise, masks, *a, **k)
    net.draw = counted
    for numbers in ([0], [2, 5], None):
        b = small.pack(numbers)
        with torch.no_grad():
            y, z = net(b, masks.expand(len(b), -1)), model.sparing(net, b, masks.expand(len(b), -1))
        assert set(y.params) == set(z.params) and seen[0] == 9 and seen[-1] <= 8
        ok = studies.view_valid(b, masks.expand(len(b), -1))
        less = 1 + (masks[1:] & net.present(b)[:, None])  # the column of the view that is left without the absent sources
        assert ok[:, 0].all() and (~ok).any() == bool((less != 1 + masks[1:]).any())
        for k in y.params:
            assert torch.allclose(y.params[k][ok], z.params[k][ok], atol=1e-5), k
            assert torch.equal(z.params[k][:, 1:], z.params[k].gather(1, less[..., None].expand(-1, -1, z.params[k].shape[-1]))), k
        assert torch.allclose(y.mass[ok], z.mass[ok], atol=1e-5) and all(torch.allclose(y.extra[k], z.extra[k], atol=1e-5) for k in y.extra) and y.extra


# what the audit of 30 December found

def test_probabilities_and_small_differences_are_computed_outside_mixed_precision():
    """The campaign trains in bf16. Effects, router, stochastic evidence, domain code, local correction and the integral of the CDE must not notice"""
    torch.manual_seed(0)
    d, code, there = 32, torch.randn(domain.SIZE), torch.tensor([[[True] * 12] * 2] * 3)
    n = lambda *s: torch.randn(*s)
    router, home, local, said = experts.Router(d, 4), domain.Domain(d), domain.Local(15), latent.Evidence(d)
    for m in (router, home, local):
        for p in m.parameters():
            p.data += 0.1 * torch.randn_like(p)
    given = n(3, 2, 8, 3, d), n(3, 2, d), n(3, d)
    calls = dict(effects=(evidence_graph.Effects(d), given), rank16=(evidence_graph.Rank16(d), given), inputs=(router.inputs, (n(3, 3, d), n(3, 1, 2, 3, 14), torch.ones(3, 1, 3, dtype=torch.bool), n(3, 2, 10))),
                 router=(router, (n(3, 1, 2, 256), n(3, 1, 2, d), n(3, 1, 2, d), code, torch.zeros(3, 1, dtype=torch.bool))), infer=(lambda *a: home.infer(*a).mean, (n(2, d), n(2, 24))), film=(home.film, (code,)),
                 local=(local, (n(5, 128), code, 2)), equation=(backbone.CDE(d).knot, (n(3, 128), n(3, 32), n(3, 2), n(3, 32), n(3, 2))), evidence=(said, (n(3, 2, 12, d), n(3, 2, 12, d), n(3, 2, 12, d), there, n(3, 1, 12, 64))))
    flat = lambda y: [y] if isinstance(y, torch.Tensor) else list(y.values()) if isinstance(y, dict) else [v for x in y for v in flat(x)]
    for name, (f, args) in calls.items():
        with torch.no_grad():
            want = flat(f(*args))
            with torch.autocast("cpu", torch.bfloat16):
                got = flat(f(*args))
        assert all(torch.equal(a, b) and a.dtype == b.dtype for a, b in zip(got, want)), name


def test_a_graph_that_says_nothing_changes_no_law_of_a_gain(small):
    """B5-003: the map from the graph to the utility starts at zero"""
    net = small.net(draws=(1, 1)).eval()
    b = small.pack([4])
    with torch.no_grad():
        x = net(b).draws[0].stats
        for p in net.graph.parameters():
            p += 0.1
        assert torch.equal(x, net(b).draws[0].stats)


def test_a_draw_of_the_evidence_reaches_the_router_and_its_use_is_reported(small):
    """II.2: the draw is concatenated to the source, and the source that the router weighs is the one that the utility read"""
    net = small.net(stir=0.05, evidence=True, domain=False, local=False, draws=(2, 4)).eval()
    d = net.config.dim
    assert [(m.in_features, m.out_features) for m in net.evidence.back] == [(64, d), (2 * d, d)]
    b = small.pack([5])
    with torch.no_grad():
        net.router.source[0].weight[:, d:] = 0  # the router now hears nothing about the utility, only the source itself
        y = net(b, torch.arange(8).expand(1, -1))
        first, second = (v.log_weight[:, b.mask_valid[0]] for v in y.draws[:2])
        assert torch.equal(first[:, 0], second[:, 0]) and not torch.equal(first[:, 1:], second[:, 1:])  # without a source there is nothing to draw
        assert y.extra["latent/nats"].shape == (1, 64) and float(y.extra["latent/nats"].min()) >= 0 and float(y.extra["latent/spread"]) > 0
        for p in net.evidence.back.parameters():
            p.zero_()
        assert float(net(b).extra["latent/spread"]) == pytest.approx(0, abs=1e-9)
    assert latent.collapse(torch.tensor([0.0, 0.5, 0.002, 1.0])) == 0.5


def test_an_effect_that_is_not_learned_is_not_called_supported(small):
    b = small.pack([5])
    assert int(small.net().present(b)) == 7
    for more, want in ((dict(), (1, 1)), (dict(highest=2), (1, 0)), (dict(highest=1), (0, 0)), (dict(effects="rank16", highest=2), (1, 0)), (dict(effects="none"), (0, 0))):
        net = small.net(stir=0.05, **more).eval()
        with torch.no_grad():
            state = net.encode(b)
            x = net.features(net(b, state=state).draws[0], state.evidence.there)
        assert tuple(x[0, 0, 7, 0, 12:].tolist()) == want and (want[1] or not x[0, 0, 7, :, 10].any()), more


def test_every_source_group_is_an_independent_witness(small):
    """A clause belongs to the group of the recording that it was made from, so the number of groups that arrived is the number of independent ones, and a view that shows nothing new is no
    observation of its own"""
    c, w, seen = small.cohort, small.world, set()
    lost = frozenset(r.event_id for r in c.by_asset[c.assets[0]] if r.acquisition.view == "raw" and registry.source_of(c.dataset, r.acquisition.modality) == 0)
    for derived in ("proxy", "all"):
        for replay in (None, common.replay.Intervention("feed", lost=lost)):
            t = history.Timeline(c, c.assets[0], replay, derived)
            for n in range(len(t.queries)):
                r = views.reveal(t, n)
                assert seen_views.independent_groups(r) == r.present.bit_count()
                same = seen_views.effective(r)
                assert all(r.edge(e) == (same[e[2]] != same[e[1]] and same[e[2]] >= 0) for e in views.EDGES if r.problem is None)
                seen.add((derived, r.present))
    assert w.study.derived == "proxy" and len(seen) > 2


@pytest.mark.parametrize("inputs,hidden", [("full", ()), ("clock", ("contents", "quality", "settings")), ("metadata", ("contents", "clocks", "exposure")), ("no_exposure", ("exposure",)),
                                           ("content", ("clocks", "exposure", "quality", "settings"))])
def test_a_control_of_the_inputs_is_blind_behind_the_history_too(small, inputs, hidden):
    """Plan 433 and B-002: what a control must not know reaches neither the graph nor the experts, the utility, the router or the domain code. What it may know does."""
    net, b = small.net(stir=0.05, inputs=inputs).eval(), small.pack([5])
    away = torch.tensor([500.0, 0.0, 0.0], dtype=torch.float64)
    late = dict(ev_time=b.ev_time * 1.5 + 60, q_time=b.q_time * 1.5 + 60, f_offset=b.f_offset + 0.5, r_offset=b.r_offset + 0.5, ev_start=b.ev_start * 1.5)
    others = dict(contents=dict(items=[dataclasses.replace(i, values=i.values + torch.randn_like(i.values), numbers=None if i.numbers is None else i.numbers + 1) for i in b.items]),
                  quality=dict(ev_quality=b.ev_quality + 1), settings=dict(q_context=b.q_context + 1, ev_context=b.ev_context + 1), clocks=late,
                  exposure=dict(ev_time=b.ev_time + away, q_time=b.q_time + away, ev_start=b.ev_start + 500))  # the asset is older, and everything on it is as old as before
    code = lambda c: net.domain.infer(torch.ones(2, net.config.dim), c.q_context.expand(2, -1))
    with torch.no_grad():
        x, z = net(b, torch.arange(8).expand(1, -1), code=code(b)), net.encode(b)
        assert bool(z.evidence.there.any()) and x.draws[0].stats is not None
        for k, more in others.items():
            c = dataclasses.replace(b, **more)
            y = net(c, torch.arange(8).expand(1, -1), code=code(c))
            seen = [*((x.params[n], y.params[n]) for n in x.params), (x.draws[0].stats, y.draws[0].stats), (x.draws[0].log_weight, y.draws[0].log_weight)]
            assert all(torch.equal(p.nan_to_num(), q.nan_to_num()) for p, q in seen) == (k in hidden), k
