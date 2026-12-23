"""Readings outside the range of the training rows are masked, with a reason (D-070, D-076)."""

import numpy as np
import pytest

from scripts.run_heads import CHIP_WORK
from scripts.run_robustness import CORRUPT_FROM, STORE
from wp10_hcdg import train
from wp10_hcdg.heads import Spec

SPLITS = [s for s in train.splits("inner") if s.fold == 1]
HEADS = [Spec("chip+work", (CHIP_WORK,), 2.0), Spec("tool photo", (("photo", 16),), 2.0)]
TOOL = "nonastreda/T8"


@pytest.mark.parametrize("spec, missed", [(HEADS[0], 0.1), (HEADS[1], 0.25)], ids=["surface", "tool photo"])
def test_clean_photos_pass_and_dark_blurred_ones_do_not(spec, missed):
    """The guard is not perfect: about one in five dark tool photos still looks like a training photo."""
    kept, trusted = [], []
    for s in SPLITS:
        head = train.fit_head(spec, s.fit)
        clean, valid, _, early, _ = train.head_rows(spec, s.predict)
        dark = train.head_rows(spec, s.predict, STORE)[0]
        kept.append(head.supported(clean)[valid & early].mean())
        trusted.append(head.supported(dark)[CORRUPT_FROM:][valid[CORRUPT_FROM:]].mean())
        assert (head.supported(dark)[:CORRUPT_FROM] == head.supported(clean)[:CORRUPT_FROM]).all()
    assert np.mean(kept) > 0.9
    assert np.mean(trusted) < missed


def test_the_range_comes_from_fit_tools_only():
    split = SPLITS[0]
    head = train.fit_head(HEADS[0], split.fit)
    far = [train._ridge(HEADS[0], tuple(u for u in split.fit if u != t), head.rows).distance(
        [b[early & valid & np.isfinite(grade)] for b in blocks], head.alpha).max()
        for t in split.fit for blocks, valid, grade, early, _ in [train.head_rows(HEADS[0], t)]]
    assert head.reach == max(far)


def test_a_masked_reading_is_not_used_and_says_why():
    split = next(s for s in SPLITS if s.predict == TOOL)
    process, prior = train.fit_process(split.fit, 1.5, "all passes")
    engine, head = train.Forecaster(process), train.fit_head(HEADS[0], split.fit)
    f = {}
    for guard in (True, False):
        run = train.Online(engine, prior, [head], TOOL, store=STORE, guard=guard)
        f[guard] = run.run()
        table = train.evidence(head, TOOL, engine.grid.wear, STORE, guard)
        batch = engine(prior, TOOL, after=table, scenarios=head.calibration.weights)
        np.testing.assert_allclose(f[guard]["survival"], batch["survival"], atol=1e-12)
        reasons = set(run.trace[-1].excluded.values())
        assert ("outside the range of the training data" in reasons) == guard
        assert len(run.trace[-1].factors) == sum(k < len(run.exposure) - 1 for k in table)
    assert (f[True]["survival"][:CORRUPT_FROM] == f[False]["survival"][:CORRUPT_FROM]).all()
    assert (f[True]["survival"] != f[False]["survival"]).any()
