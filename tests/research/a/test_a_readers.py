"""Out-of-tool rate readings must not carry the average of the tools that a reader was fitted on.

A reader fitted without a fast tool has seen slower tools, so its average is too low exactly for the fast one. Readings with no content then
seem to say the opposite of the truth, and a law fitted on them learns a rule that does not hold for a new tool.
"""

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
