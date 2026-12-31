"""Out-of-tool rate readings must not carry the average of the tools that a reader was fitted on.

A reader fitted without a fast tool has seen slower tools, so its average is too low exactly for the fast one. Readings with no content then
seem to say the opposite of the truth, and a law fitted on them learns a rule that does not hold for a new tool.
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from wp12_research import readers


def cohort(seed, tools=8, n=25, content=0.0):
    """Random features; residual changes that differ between tools. `content`: how much of the tool's own rate the features show."""
    rng = np.random.default_rng(seed)
    tool, own = np.repeat(np.arange(tools), n), rng.normal(0, 6, tools)
    N = len(tool)
    residual = own[tool][:, None] * [0.5, 1, 2] + rng.normal(0, 6, (N, 3))
    level = rng.uniform(10, 110, N)
    rows = readers.Rows([str(i) for i in range(N)], np.zeros(N, int), tool, np.tile(np.arange(n), tools), np.zeros(N), np.zeros((N, 16)), level, residual, np.tile([0.2, 0.4, 0.8], (N, 1)), np.zeros(N, int), np.zeros(N, int),
                        3.0, residual)
    X = rng.normal(0, 1, (N, 30))
    X[:, 0] += level / 30
    X[:, 1] += content * own[tool]
    return rows, {0: (np.arange(N), X)}, own


def between(raw, own):
    m = raw.reshape(len(own), -1, 4).mean(1)[:, 2]
    return 0.0 if m.std() < 1e-9 else float(np.corrcoef(m, own)[0, 1])


GROUPS = [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_readings_without_content_do_not_point_away_from_the_truth():
    r = [between(readers.crossfit(rows, X, GROUPS, ("force",))[0], own) for rows, X, own in (cohort(k) for k in range(40))]
    assert abs(np.mean(r)) < 3 * np.std(r) / np.sqrt(len(r)) + 0.05


def test_readings_with_content_keep_it():
    r = [between(readers.crossfit(rows, X, GROUPS, ("force",))[0], own) for rows, X, own in (cohort(k, content=1.0) for k in range(10))]
    assert np.mean(r) > 0.9


def test_registered_reader_exports_exclude_each_tools_grade_from_all_fitted_steps(tmp_path, monkeypatch):
    from p14_common.labels import LabelRegistry
    from wp12_research import fixture, run, train

    cohort, scope, store, _, _ = fixture.setting(tools=5)
    held = scope.fit[0]
    settings = run.settings(run.read_config("configs/research/a/fixture.yaml"))
    settings["reader"].update(kind="neural", strict_exports=True, epochs=1, pretrain_epochs=1, stop=False)
    assert run.settings(run.read_config("configs/research/a/registered.yaml"))["reader"]["strict_exports"]

    def exported(changed, until="reader"):
        def load(kind, definition):
            rows = cohort.load(kind, definition)
            return tuple(replace(v, value=v.value + 11) if changed and v.asset == held and kind == "raw_wear" else v for v in rows)
        return train.fit(scope, settings, 17, train.Stages(tmp_path / str(changed), "fixture"), "synthetic", store,
                         LabelRegistry(load), cohort.records, cohort.links, log=lambda m: None, until=until).data

    data = exported(False)
    before, after = data.fitted_reader, exported(True).fitted_reader
    for name in ("z", "sd", "vector"):
        np.testing.assert_equal(before[name][held.key], after[name][held.key])
    assert np.isfinite(before["z"][held.key]).any()
    assert any(held.key in group["held"] for group in before["report"]["isolated_exports"])
    assert all(set(g["held"]).isdisjoint(g["fit"]) for g in before["report"]["isolated_exports"])
    # The history network sees one basis: what stands beside a training tool is what the reader of the forecast says of the same recording.
    reader = before["reader"]
    reader.scaler = data.scaler
    for e in data.events:
        np.testing.assert_allclose(before["vector"][e.asset], reader(e, {i: data.store[i] for i in e.ids})[1], atol=1e-5)
    assert np.std(before["vector"][held.key]) > 0.01
    # A scope around this one asks for the same reader without the exports: it is taken from the store.
    monkeypatch.setattr(train, "fit_reader", lambda *a: pytest.fail("an equal reader was fitted twice"))
    assert exported(False, "applied_reader").fitted_reader["report"]["epochs"] == before["report"]["epochs"]


def best_constant(rows, use, base):
    """The constant rate in um that the change loss of the neural heads likes best."""
    c, sp, wd, _ = readers.scales(rows, use)
    losses = readers.Losses(rows, readers.NeuralSettings(), c, sp, wd, "cpu", base)
    i, b = torch.as_tensor(np.flatnonzero(use)), torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=50)

    def closure():
        opt.zero_grad()
        v = losses.change_nll(dict(change=b.expand(len(i), 3), change_log_sd=torch.zeros(len(i), 3)), i)
        v.backward()
        return v
    opt.step(closure)
    return b.detach().numpy() * wd


def test_neural_heads_learn_deviations_from_their_own_training_tools():
    with_mean, without = [], []
    for k in range(12):
        rows, _, own = cohort(k)
        use = np.isin(rows.tool, [0, 1, 2, 3, 4, 5])
        base = readers.scales(rows, use)[3]
        assert base == pytest.approx([np.mean([rows.residual[rows.tool == t, j].mean() for t in range(6)]) for j in range(3)])
        with_mean.append(best_constant(rows, use, np.zeros(3))), without.append(best_constant(rows, use, base))
    size = lambda v: np.sqrt(np.mean(np.square(v), 0))
    assert (size(without) < 0.35 * size(with_mean)).all()  # not exactly zero: the density is heavy-tailed, the mean is not its best constant


def test_what_wear_and_context_explain_is_removed_by_a_fit_on_the_other_tools():
    """B4: the covariance penalty sees the nuisance and the damage part only after both lost what wear and context explain."""
    rng = np.random.default_rng(5)
    tool = torch.as_tensor(np.repeat(np.arange(4), 40))
    A = torch.as_tensor(np.column_stack([np.ones(160), rng.normal(size=(160, 4))]))
    left = torch.as_tensor(rng.normal(size=(160, 3)))
    v = (A @ torch.as_tensor(rng.normal(size=(5, 3))) * 3 + 0.1 * left).float()
    out = readers.beyond(A, v, tool, torch.unique(tool), pull=1e-6)
    assert float((out - 0.1 * left).abs().mean()) < 0.03  # the rest stays
    odd = v.clone()
    odd[:40] += 100.0  # a tool of its own kind does not explain itself away
    assert float(readers.beyond(A, odd, tool, torch.unique(tool), pull=1e-6)[:40].mean()) == pytest.approx(100, abs=1)


def test_pairs_can_be_weighed_by_the_error_of_the_wear_readings(monkeypatch):
    rows, _, _ = cohort(0)
    seen = []
    monkeypatch.setattr(readers.matches, "affinity", lambda y, t, a, b, sigma, tol, age, band: seen.append((sigma, tol, band)) or (np.zeros((len(y),) * 2),) * 3)
    monkeypatch.setattr(readers.matches, "contrastive", lambda *a: (0.0, 0))
    i = torch.arange(20)
    for error in (0.0, 1.0):
        losses = readers.Losses(rows, readers.NeuralSettings(match_error=error), 60.0, 30.0, np.ones(3), "cpu", np.zeros(3))
        losses.alignment([(i, dict(damage=torch.randn(20, 32)))])
    band = readers.NeuralSettings().band
    assert band and seen == [(0.0, 10.0, band), (3.0, 10.0, band)]  # 3 um is the estimated error of these rows; pairs share their age too


def test_self_supervision_ends_where_two_tools_left_out_were_best(monkeypatch):
    """The watched run decides on the number of epochs only; the run that is kept starts afresh and uses all training tools."""
    calls = []

    class Stop(Exception):
        pass

    def pretrain(encoder, data, tools, s, rng, held=(), epochs=None):
        calls.append((tuple(tools), tuple(np.sort(held)), epochs, float(sum(p.sum() for p in encoder.parameters()))))
        if len(calls) == 2:
            raise Stop
        for p in encoder.parameters():
            p.data += 1.0  # must not reach the second run
        return [], [[0, 0, 0, v] for v in (3.0, 2.0, 1.5, 1.7, 1.9)], 5
    rows, _, _ = cohort(0)
    store = {i: dict(tokens=np.zeros((4, 8), np.float32), valid=np.ones(4, bool)) for i in rows.ids}

    class Sources:
        names = ("force",)
        index = staticmethod(("force",).index)
    monkeypatch.setattr(readers, "pretrain", pretrain)
    with pytest.raises(Stop):
        readers.fit_neural(rows, store, Sources, dict(force=("signal", 8)), GROUPS, readers.NeuralSettings(), 17, "cpu")
    (a, held, none, first), (b, no, epochs, second) = calls
    assert len(held) == 2 and not set(a) & set(held) and set(a) | set(held) == set(range(8)) == set(b)
    assert none is None and no == () and epochs == 3 and first == second


def test_the_labels_of_a_group_have_no_say_in_its_own_readings():
    """Neither through weights nor through scales, stopping times or random numbers: with other labels of one group, the readings of that group stay what they
    were to the last bit, and those of the others change."""
    from wp12_research import encoders as en
    rows, _, _ = cohort(1, tools=4, n=8)
    rng = np.random.default_rng(0)
    store = {i: dict(tokens=(rng.normal(size=(4, 8)) + v / 40).astype(np.float32), valid=np.ones(4, bool)) for i, v in zip(rows.ids, rows.level)}
    sources = type("S", (), dict(names=("force",), index=staticmethod(("force",).index)))
    s, groups = readers.NeuralSettings(pretrain_epochs=1, epochs=6, warmup=1, patience=1, lr=3e-3), [[0], [1], [2], [3]]
    fit = lambda r: readers.fit_neural(r, store, sources, dict(force=("signal", 8)), groups, s, 17, "cpu")
    first, _, _, a = fit(rows)
    own = rows.tool == 2
    other = replace(rows, level=np.where(own, 130.0 - 2 * rows.level, rows.level), residual=None if rows.residual is None else np.where(own[:, None], -3 * rows.residual, rows.residual))
    second, _, _, b = fit(other)
    assert np.array_equal(first[own], second[own], equal_nan=True) and not np.array_equal(first[~own], second[~own], equal_nan=True)
    assert [f["used"] for f in a["folds"]][2] == [f["used"] for f in b["folds"]][2] and all(not set(f["held"]) & set(f["stopped_by"]) for f in a["folds"])
    assert a["folds"][2]["watch"] != b["folds"][2]["watch"]  # what the group itself says is kept for the reader of new tools only


def test_watching_does_not_change_the_epochs_that_are_watched():
    from wp12_research import encoders as en
    rows, _, _ = cohort(1, tools=5, n=8)
    rng = np.random.default_rng(0)
    store = {i: dict(tokens=rng.normal(size=(4, 8)).astype(np.float32), valid=np.ones(4, bool)) for i in rows.ids}
    data = readers.Tensors(rows, store, type("S", (), dict(names=("force",), index=staticmethod(("force",).index))), "cpu")
    out = []
    for held in ((), (4,)):
        torch.manual_seed(0)
        e = en.EventEncoder(dict(force=("signal", 8)))
        h, watch, steps, size = readers.pretrain(e, data, np.arange(4), readers.NeuralSettings(pretrain_epochs=3), np.random.default_rng(1), held)
        out.append((h, steps, [p.detach().clone() for p in e.parameters()]))
        assert len(watch) == (3 if held else 0) and set(size) == {0, 2} and all(v > 1e-4 for v in size.values())  # one source: no pair of sources
        assert all(np.isclose(total, 1.0 * masked / size[0] + 0.5 * following / size[2], atol=1e-3) and np.isnan(pair) for masked, pair, following, total in watch)
    assert np.allclose(out[0][0], out[1][0], equal_nan=True) and out[0][1] == out[1][1] == 3 and all(torch.equal(a, b) for a, b in zip(out[0][2], out[1][2]))
