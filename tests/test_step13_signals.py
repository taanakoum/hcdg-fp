"""One description of time series, photos and text for every dataset (D-102)."""

import numpy as np
import pytest

from wp11_fleet import signals

ROLES = dict(load=(0, 1), thrust=(2,))


def cut(fs, seconds=30, gain=1.0, offset=0.0, wear=1.0, seed=0):
    """Five idle seconds, a cut with lines at 40, 80, 150 and 300 Hz, five idle seconds; three channels."""
    t = np.arange(int(seconds * fs)) / fs
    on = ((t > 5) & (t < seconds - 5)).astype(float)
    lines = sum(a * wear * np.sin(2 * np.pi * f * t[:, None] + p) for a, f, p in
                ((1.0, 40, [0, 1, 2]), (0.5, 80, [1, 2, 0]), (0.3, 150, [2, 0, 1]), (0.2, 300, [0, 2, 1])))
    noise = np.random.default_rng(seed).normal(size=(len(t), 3)) * 0.01
    return gain * (on[:, None] * lines + noise) + offset


def test_description_does_not_depend_on_the_sampling_rate():
    a, b = (signals.describe(cut(fs), fs, ROLES) for fs in (1000.0, 1631.0))
    assert np.allclose(a[:2], b[:2], atol=0.05)
    assert np.isnan(a[2:]).all()  # absent sensors stay missing


def test_gain_and_offset_disappear_from_changes():
    changes = []
    for gain, offset in ((1.0, 0.0), (0.02, -5.0)):
        v = np.stack([signals.describe(cut(1000.0, gain=gain, offset=offset, wear=w, seed=i), 1000.0, ROLES).ravel()
                      for i, w in enumerate((1.0, 1.0, 1.0, 1.5))])
        changes.append(signals.relative(v, np.array(["a"] * 4), 2)[0][3])
    assert np.allclose(changes[0], changes[1], atol=1e-6, equal_nan=True)
    assert changes[0][0] == pytest.approx(np.log(1.5), abs=0.01)


def test_idle_time_does_not_count():
    long = np.concatenate([cut(1000.0)[:4000]] * 6 + [cut(1000.0)])
    assert np.allclose(signals.describe(long, 1000.0, ROLES)[:2], signals.describe(cut(1000.0), 1000.0, ROLES)[:2], atol=0.02)


def test_dead_coarse_and_clipped_channels_are_masked():
    x = cut(1000.0)
    ok = lambda v: signals.usable(v, 1000.0, signals.cutting(v, 1000.0)).tolist()
    assert ok(x) == [True] * 3
    dead, coarse, clipped = x.copy(), x.copy(), x.copy()
    dead[:, 0] = np.random.default_rng(1).normal(size=len(x)) * 0.01  # does not respond to cutting
    coarse[:, 1] = np.round(x[:, 1] / 3) * 3
    clipped[:, 2] = np.minimum(x[:, 2], 0.5)
    assert ok(dead)[0] is False and ok(coarse)[1] is False and ok(clipped)[2] is False
    v = signals.describe(dead, 1000.0, ROLES)
    assert np.isnan(v[0]).all() and np.isfinite(v[1]).all()


def test_uneven_cutting_is_not_taken_for_a_dead_channel():
    x = cut(1000.0)[5500:24500]
    x[10000:] *= 0.45  # weaker, but still cutting: no idle second to compare with
    assert signals.usable(x, 1000.0, signals.cutting(x, 1000.0)).all()


def test_bands_above_the_recording_are_masked():
    v = signals.describe(cut(250.0), 250.0, ROLES)
    assert np.isfinite(v[0, [0, 1, 2]]).all() and np.isnan(v[0, [3, 4]]).all()


def test_frames_share_one_clock_and_band():
    for fs in (1000.0, 1631.0):
        t = np.arange(int(30 * fs)) / fs
        x = np.stack([np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * (480 if fs < 1500 else 700) * t)], axis=1)
        f = signals.frames(x, fs)
        assert f.shape == (signals.FRAMES, 2, signals.FRAME)
        power = np.abs(np.fft.rfft(f[8] * np.hanning(signals.FRAME), axis=1)) ** 2
        assert np.fft.rfftfreq(signals.FRAME, 1e-3)[power[0].argmax()] == pytest.approx(100, abs=2)
        assert power[1].sum() < 1e-3 * power[0].sum()  # above 400 Hz


def test_later_passes_never_change_earlier_inputs():
    rng = np.random.default_rng(0)
    v, tool = rng.normal(size=(12, 3)), np.repeat(["a", "b"], 6)
    v[1, 0] = np.nan  # a missing recording among the first passes
    full, after = signals.relative(v, tool, 3)
    assert after.tolist() == ([False] * 3 + [True] * 3) * 2
    assert np.isnan(full[2, 0]) and np.isfinite(full[3, 0])  # the reference needs three recordings
    for n in range(1, 6):
        short = signals.relative(v[:n], tool[:n], 3)[0]
        assert np.array_equal(short, full[:n], equal_nan=True)
