"""Fresh probes on frozen features (B4): what is there is found on other tools, what is not there is not. SYNTHETIC numbers and tools."""

import numpy as np
import pytest
import torch

from test_a_joint import Store, network, started  # noqa: F401  (a fitted neural reader)
from wp12_research import studies

torch.set_num_threads(2)


def sample(tools=6, n=60, seed=0):
    rng = np.random.default_rng(seed)
    X, tool = rng.normal(size=(tools * n, 5)), np.repeat(np.arange(tools), n)
    return rng, X, tool


def test_a_probe_reads_what_only_a_curved_rule_can_read_and_does_so_on_tools_it_has_not_seen():
    rng, X, tool = sample()
    y = np.where(X[:, 0] * X[:, 1] > 0, "a", "b")  # no straight line separates these
    p, q = studies.probe(X, y, tool, X[:50], 0)
    assert p.shape == (360, 2) and q.shape == (50, 2) and np.allclose(p.sum(1), 1)
    assert studies.balanced(p, y, np.unique(y)) > 0.85 and studies.balanced(q, y[:50], np.unique(y)) > 0.85


def test_a_probe_finds_nothing_in_noise_nor_in_what_only_marks_a_tool():
    rng, X, tool = sample(tools=8)
    y = rng.integers(0, 2, len(X))
    assert abs(studies.balanced(studies.probe(X, y, tool)[0], y, np.arange(2)) - 0.5) < 0.1
    X[:, 2] = 5 * tool  # recognises the tool, and with it the class it mostly has
    y = (tool % 2 == 0).astype(int) ^ (rng.random(len(X)) < 0.1)
    assert studies.balanced(studies.probe(X, y, tool)[0], y, np.arange(2)) < 0.75  # tested on a tool that was left out


def test_a_rare_class_counts_as_much_as_a_common_one():
    y = np.array([0] * 90 + [1] * 10)
    always_common = np.tile([0.9, 0.1], (100, 1))
    assert studies.balanced(always_common, y, np.arange(2)) == pytest.approx(0.5)


def test_features_are_those_of_the_fitted_reader_and_noise_changes_them(started):  # noqa: F811
    _, _, _, first = started
    data, reader = first.data, first.parts.reader
    reader.scaler = data.scaler
    e = data.events[0]
    clean, again = (studies.features(reader, e, data.store) for _ in range(2))
    noisy = studies.features(reader, e, data.store, np.random.default_rng(1))
    assert set(clean) == set(noisy) and "force" in clean
    for name, (i, damage, rate, nuisance) in clean.items():
        assert len(i) == len(damage) == len(rate) == len(nuisance) and np.isfinite(damage).all()
        assert np.array_equal(damage, again[name][1]) and not np.allclose(damage, noisy[name][1])
