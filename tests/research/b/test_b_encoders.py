"""The pretrained encoders themselves, where their weights are on this machine: shapes, identity, and that a hidden part cannot be read."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from wp13_evidence import data, encoders, registry

SPECS = Path(__file__).resolve().parents[3] / "configs/research/b/encoder_registry.yaml"


@pytest.fixture(scope="module")
def reader():
    made = {}

    def get(name):
        if name not in made:
            spec = registry.encoder_registry(SPECS)[name]
            try:
                encoders._verified(spec)
            except encoders.EncoderUnavailable as e:
                pytest.skip(str(e))
            made.clear()  # one network in memory at a time
            made[name] = encoders.Reader(spec)
        return made[name]
    return get


def signal(seed=0, windows=16):
    x = np.random.default_rng(seed).normal(size=(windows, 2, 512)).astype(np.float32)
    return data.Payload("signal", x, *data.signal_quality(x), 1000.0, np.arange(windows, dtype=np.float32), ("force_x", "force_y"), np.ones(2, bool))


def photo(seed=0):
    x = np.random.default_rng(seed).integers(0, 255, (3, 224, 224)).astype(np.uint8)
    valid = np.ones((16, 16), bool)
    valid[:3] = False
    return data.Payload("image", x, *data.image_quality(x.mean(0)), valid=valid)


def test_mantis_reads_every_version_and_no_hidden_sample(reader):
    r, p = reader("mantis"), signal()
    clean = r.read(p)
    assert clean.values.shape == (16 * 2 * 8, 256) and clean.values.dtype == np.float32 and clean.valid.all() and np.isfinite(clean.values).all()
    hidden = r.hide(p, "hide1", encoders.content_digest(p))
    n = r.read(p, "hide1")
    assert (n.hidden == np.repeat(hidden[:, None], 2, 1).reshape(-1)).all() and not (n.valid & n.hidden).any() and 0.2 < n.hidden.mean() < 0.4
    x = p.values.copy()
    x[np.repeat(np.repeat(hidden, 64, 1)[:, None], 2, 1)] += 5.0  # other content in the hidden parts only
    other = r.read(dataclasses.replace(p, values=x), hidden=hidden)
    same = r.read(p, hidden=hidden)
    assert np.allclose(other.values, same.values, atol=1e-5) and not np.allclose(r.read(dataclasses.replace(p, values=x)).values, clean.values, atol=1e-2)
    noisy = r.read(p, "noise10")
    assert noisy.values.dtype == np.float32 and noisy.valid.all() and not np.allclose(noisy.values, clean.values, atol=1e-2)


def test_dinov2_reads_every_version_and_no_hidden_patch(reader):
    r, p = reader("dinov2"), photo()
    clean = r.read(p)
    assert clean.values.shape == (256, 384) and clean.values.dtype == np.float32 and (clean.valid == p.valid.reshape(-1)).all()
    hidden = r.hide(p, "hide1", encoders.content_digest(p))
    n = r.read(p, "hide1")
    assert (n.hidden == (hidden & p.valid).reshape(-1)).all() and not (n.valid & n.hidden).any()
    x = p.values.copy()
    x[:, np.repeat(np.repeat(hidden & p.valid, 14, 0), 14, 1)] = 0
    other = r.read(dataclasses.replace(p, values=x), hidden=hidden)
    assert np.allclose(other.values, r.read(p, hidden=hidden).values, atol=1e-4)
    assert not np.allclose(r.read(p, "blur3").values, clean.values, atol=1e-2)


def test_the_cache_returns_what_the_encoder_computed(reader, tmp_path):
    r, p = reader("mantis"), signal(1)
    store = encoders.TokenCache(tmp_path / "tokens")
    store.build("some", r, [lambda: p, lambda: signal(2), lambda: p], "hide1")
    again = encoders.TokenCache(tmp_path / "tokens")
    found, now = again.get(encoders.content_digest(p), "hide1"), r.read(p, "hide1")
    assert np.allclose(found.values, now.values, atol=2e-2) and all((getattr(found, k) == getattr(now, k)).all() for k in ("valid", "hidden", "channel"))
    assert again.get(encoders.content_digest(p), "clean") is None and len(again.index) == 2  # a recording that repeats is stored once


def test_a_recorder_that_failed_breaks_the_recording_and_a_dead_channel_only_itself():
    """On made-up numbers in the form of NASA. The channels share one recorder; judging each alone let a plainly broken sound channel into training"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 3))
    frames = np.stack([x[i:i + 512].T for i in (0, 700, 1400)])
    assert data._usable(x, frames) == [True, True, True]
    still = frames.copy()
    still[:, 0] = 3.0  # a dead channel
    assert data._usable(x, still) == [False, True, True]
    x[1950, 2] = 1e34  # outside every window, and still a recorder that failed
    assert data._usable(x, frames) == [False, False, False]
