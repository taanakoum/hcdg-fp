"""Reading wear with the labels of a few tools and of other datasets (D-103)."""

import numpy as np
import pytest

from wp11_fleet import sensors


def world(rng, tools=6, passes=30, weights=None, level=(4.0, 4.6), noise=0.1, photos=True):
    """Two datasets in which the same change of the inputs means the same change of log wear."""
    beta = np.array([0.5, -0.3, 0.0]) if weights is None else weights
    parts, wear = [], []
    for d, base in zip(("new", "old"), level):
        for i in range(tools):
            t = np.linspace(0, 1, passes)[:, None]
            x = t * rng.normal(1, 0.3, len(beta)) * 2 + rng.normal(0, noise, (passes, len(beta)))
            parts.append((np.full(passes, d), np.full(passes, f"{d}/t{i}"), np.arange(passes), x))
            wear.append(np.exp(base + x @ beta + rng.normal(0, 0.05)))
    dataset, tool, order, x = (np.concatenate([p[j] for p in parts]) for j in range(4))
    token = x @ rng.normal(size=(len(beta), 40))
    has = np.full(len(x), photos)
    level = x + np.repeat(np.log(np.concatenate(wear).reshape(-1, passes)[:, 0]), passes)[:, None]  # shows how worn a tool is
    plain = {"series level": level, "surfaces level": np.full((len(x), 7), np.nan)} | dict(series=x, surfaces=np.full((len(x), 7), np.nan), figures=np.full((len(x), 12), np.nan), exposure=np.stack([order, order ** 2.0], 1))
    rows = sensors.Rows(dataset, tool, order, order.astype(float), order >= 3, plain, {k: token @ token.T for k in sensors.TOKENS},
                        {k: has for k in sensors.TOKENS})
    return rows, np.concatenate(wear), token


def tools(d, n=6):
    return [f"{d}/t{i}" for i in range(n)]


def test_components_are_those_of_the_training_rows():
    rows, _, token = world(np.random.default_rng(0))
    train = np.flatnonzero(rows.dataset == "old")
    z = sensors.components(rows, "vision", train)
    pick = np.concatenate([np.flatnonzero(rows.tool == t)[np.unique(np.linspace(0, 29, sensors.PCA_ROWS).astype(int))] for t in tools("old")])
    _, s, v = np.linalg.svd(token[pick] / np.sqrt(len(pick) / 6), full_matrices=False)
    direct = token @ v[:3].T
    assert z.shape[1] == 3  # the tokens have rank three
    assert np.allclose(np.abs(z[:, ::-1]), np.abs(direct), atol=1e-6)


def test_the_tool_that_is_read_never_gives_its_label():
    rows, y, _ = world(np.random.default_rng(1))
    changed = y.copy()
    changed[rows.tool == "new/t0"] *= 7
    for arm in ("own", "zero", "pooled", "shared"):
        a, b = (sensors.read(rows, v, "all", arm, "new", ["new/t1", "new/t2"] if arm != "zero" else (), tools("old"), 1.0) for v in (y, changed))
        assert np.array_equal(a.log_wear, b.log_wear) and np.array_equal(a.left_out, b.left_out, equal_nan=True) and a.alpha == b.alpha


def test_zero_shot_uses_no_row_of_the_new_dataset():
    rows, y, token = world(np.random.default_rng(2))
    x = rows.plain["series"].copy()
    x[rows.tool == "new/t3"] += 5  # another tool of the new dataset changes, inputs and labels
    other = sensors.Rows(rows.dataset, rows.tool, rows.order, rows.exposure, rows.use, rows.plain | dict(series=x), rows.gram, rows.has)
    i = rows.tool == "new/t0"
    a = sensors.read(rows, y, "series", "zero", "new", (), tools("old"), 1.0).log_wear[i]
    b = sensors.read(other, np.where(rows.dataset == "new", np.nan, y), "series", "zero", "new", (), tools("old"), 1.0).log_wear[i]
    assert np.array_equal(a, b)


def test_shared_weights_help_when_labels_are_few_and_tools_differ():
    e = {arm: [] for arm in ("own", "pooled", "shared")}
    for seed in range(10):
        rng = np.random.default_rng(seed)
        rows, y, _ = world(rng, noise=0.25, weights=rng.normal(size=12) * 0.25)  # many inputs, two labelled tools
        t = rows.order / 29
        for name in dict.fromkeys(rows.tool):  # every tool drifts away from its inputs in its own way
            y = np.where(rows.tool == name, y * np.exp(t * rng.normal(0, 0.4) + rng.normal(0, 0.15)), y)
        test = sensors.labelled(rows, y, tools("new")[2:])
        for arm in e:
            e[arm].append(sensors.error_by_tool(rows, y, sensors.read(rows, y, "series", arm, "new", tools("new")[:2], tools("old"), 1.0).log_wear, test).mean())
    assert np.mean(e["shared"]) < 0.97 * np.mean(e["own"])
    assert np.mean(e["shared"]) < 1.1 * np.mean(e["pooled"])  # equal weights are the truth here, so pooling is hard to beat


def test_a_free_correction_is_the_own_fit_and_a_stiff_one_is_pooling(monkeypatch):
    rows, y, _ = world(np.random.default_rng(4))
    train = sensors.labelled(rows, y, tools("old") + tools("new")[:3])
    monkeypatch.setattr(sensors, "ALPHAS", np.array([1e-9, 1e9]))
    free, stiff = sensors.fit_predict(rows, y, "series", train, "new", 1.0)
    new = rows.dataset == "new"
    alone = sensors.fit_predict(rows, y, "series", train[new[train]])[0]
    assert np.allclose(free[new], alone[new], atol=1e-3)
    monkeypatch.setattr(sensors, "ALPHAS", np.array([1.0]))
    assert np.allclose(stiff, sensors.fit_predict(rows, y, "series", train, "new")[0], atol=1e-3)


def test_the_absolute_look_shows_the_level_of_a_tool():
    gain = []
    for seed in range(5):
        rng = np.random.default_rng(20 + seed)
        rows, y, _ = world(rng)
        start = {t: rng.normal(0, 0.5) for t in tools("new")}
        shift = np.array([start.get(t, 0.0) for t in rows.tool])
        y = y * np.exp(shift)
        rows.plain["series level"][:] = rows.plain["series"] + shift[:, None]
        test = sensors.labelled(rows, y, tools("new")[4:])
        e = [sensors.error_by_tool(rows, y, sensors.read(rows, y, k, "own", "new", tools("new")[:4], ()).log_wear, test).mean() for k in ("all", "all + look")]
        gain.append(e[1] / e[0])
    assert np.mean(gain) < 0.7


def test_absolute_inputs_of_other_datasets_are_never_used():
    rows, y, _ = world(np.random.default_rng(5))
    train = sensors.labelled(rows, y, tools("old") + tools("new")[:3])
    a = sensors.fit_predict(rows, y, "all + look", train, "new", 1.0)
    rows.plain["series level"][rows.dataset == "old"] += 50
    assert np.array_equal(a, sensors.fit_predict(rows, y, "all + look", train, "new", 1.0))


def test_the_guard_rejects_harmful_sources():
    used = []
    for seed in range(5):
        rows, y, _ = world(np.random.default_rng(30 + seed))
        y = np.where(rows.dataset == "old", np.exp(9.2 - np.log(y)), y)  # wear falls where it should rise
        r = {arm: sensors.read(rows, y, "series", arm, "new", tools("new")[:3], tools("old"), 0.1).log_wear for arm in ("own", "guarded")}
        used.append(not np.array_equal(r["own"], r["guarded"]))
    assert np.mean(used) <= 0.2


def test_missing_photos_leave_the_other_inputs_in_use():
    rows, y, _ = world(np.random.default_rng(3), photos=False)
    train = sensors.labelled(rows, y, tools("old"))
    a, b = (sensors.fit_predict(rows, y, k, train) for k in ("all", "series"))
    assert np.allclose(a, b)
    assert np.isfinite(sensors.fit_predict(rows, y, "vision", train)).all()  # no input at all: the level only


def test_a_tool_weighs_one_whatever_its_length():
    w = sensors.tool_weights(np.array(["a"] * 3 + ["b"]))
    assert w.tolist() == pytest.approx([1 / 3] * 3 + [1])


def test_a_measured_start_is_kept_when_the_other_inputs_say_nothing():
    """The band height gives the level of a tool; inputs that carry no information must not spoil it (D-123)."""
    rng = np.random.default_rng(8)
    tools, n = [f"a/t{i}" for i in range(6)], 30
    tool = np.repeat(tools, n)
    y = np.concatenate([np.exp(rng.uniform(3, 4) + np.linspace(0, 1, n)) for _ in tools])
    height = y / 24 * np.exp(0.05 * rng.standard_normal(len(y)))
    height[::7] = np.nan
    plain = {k: rng.standard_normal((len(y), 3)) for k in ("series", "surfaces", "figures", "series level", "surfaces level")}
    gram = {k: (lambda v: v @ v.T)(rng.standard_normal((len(y), 4)).astype(np.float32)) for k in sensors.TOKENS}
    rows = sensors.Rows(np.full(len(y), "a"), tool, np.tile(np.arange(n), 6), np.tile(np.arange(n) + 1.0, 6), np.tile(np.arange(n) >= 4, 6), plain, gram, {k: np.ones(len(y), bool) for k in sensors.TOKENS})
    h = sensors.carried_forward(rows, height)
    assert np.isnan(h[0]) and h[7] == height[6] and h[8] == height[8]
    layer = lambda names: np.where(np.isfinite(height), np.log(y) + 0.1, np.nan)
    alone, both = sensors.read_measured(rows, y, "three", sensors.photo_reading(rows, y, height, layer), tools[:4])
    i = np.flatnonzero(np.isin(tool, tools[4:]) & rows.use)
    e = [np.abs(r.log_wear[i] - np.log(y[i])).mean() for r in (alone, both)]
    assert e[0] < 0.12 and e[1] < e[0] + 0.05
    changed = np.where(np.isin(tool, tools[4:]), 7 * y, y)  # grades of the tools that are read change nothing
    assert np.array_equal(sensors.read_measured(rows, changed, "three", sensors.photo_reading(rows, changed, height, layer), tools[:4])[1].log_wear[i], both.log_wear[i])
