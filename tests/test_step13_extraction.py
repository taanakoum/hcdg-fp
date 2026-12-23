"""The extracted inputs of the three datasets (D-101, D-102). Rebuild them with scripts.extract_common if they are missing."""

import re

import numpy as np
import pytest

from scripts import extract_common as common
from wp10_hcdg.adapters import hmm
from wp11_fleet import signals

pytestmark = pytest.mark.skipif(not (common.OUT / "matwi-text.npz").exists(), reason="data/common has not been built")


@pytest.mark.parametrize("dataset", common.DATASETS)
def test_text_states_no_clock_no_wear_and_only_what_the_sensors_said(dataset):
    t, s = common.load(dataset, "text"), common.load(dataset, "series")
    change, _ = signals.relative(s["values"][:, :, 0], s["tool"], common.FIRST[dataset])
    banned = (*hmm.module("wp09.maintenance_log").FORBIDDEN, "cumulative", "pass number", "set1", "case")
    for text, row in zip(t["text"], change):
        assert not [w for w in banned if w in text.lower()]
        found = [re.search(n, text) is not None for n in ("cutting load", "thrust force", "vibration", "sound")]
        assert not text or found == np.isfinite(row).tolist()
    shown = np.isfinite(t["numbers"][:, :4])
    exact = 100 * np.expm1(change)
    assert np.abs(t["numbers"][:, :4] - exact)[shown].max() <= 0.51  # rounded to whole percent
    assert np.isfinite(t["vectors"]).all(axis=1).tolist() == [bool(v) for v in t["text"]]


def test_modalities_are_what_the_datasets_contain():
    assert not (common.OUT / "nasa-photos.npz").exists()  # NASA has no photos and none are made up
    for d, least in (("nonastreda", 0.99), ("matwi", 0.9)):
        assert np.isfinite(common.load(d, "photos")["tokens"]).all(axis=(1, 2)).mean() >= least
    series = {d: np.isfinite(common.load(d, "series")["values"][:, :, 0]).mean(axis=0) for d in common.DATASETS}
    assert series["nonastreda"][2:].max() == 0 and series["nasa"][1] == 0
    assert series["matwi"][2:].min() > 0.9 and series["nasa"][[0, 2, 3]].min() > 0.9


def test_rows_follow_the_passes():
    for d in common.DATASETS:
        s = common.load(d, "series")
        assert np.array_equal(s["tool"], common.keys(d)[0]) and np.array_equal(s["name"], common.keys(d)[1])
        if d != "nonastreda":
            for t in dict.fromkeys(s["tool"]):
                assert (np.diff(s["name"][s["tool"] == t].astype(int)) >= 0).all()


def test_settings_sentences_carry_the_settings():
    c = common.matwi_settings()[5]
    text = common.settings_sentence("matwi", "set5")
    assert all(v in text for v in (c["Vc"], c["fz"], f"depth of cut {c['Ap']} mm", "C45"))
    assert "not recorded" in common.settings_sentence("matwi", "set1")
    assert "depth of cut 1.5 mm" in common.settings_sentence("nasa", "case1")
    assert not re.search(r"\d+(\.\d+)? (mm|m/min)", common.settings_sentence("nonastreda", "T1"))  # its values are not published
