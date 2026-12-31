"""SYNTHETIC tools through the real pipeline. Fixed, simple tokens stand where the pretrained encoders stand for real recordings; every later
part is the real one. Nothing measured here says anything about a real tool."""

import hashlib

import numpy as np
import torch

from p14_common.contracts import digest
from p14_common.labels import LabelRegistry, OutcomeStore
from p14_common.splits import FitScope
from p14_common.synthetic import cohort

from .encoders import SignalEncoder, numbers

WIDTHS = dict(force=("signal", 64), tool_photo=("image", 49), text_force=("text", 32), text_photo=("text", 32))


def tokens(payload, raw=False):
    if isinstance(payload, str):
        words = payload.split()[:24]
        out = np.zeros((24, 32), np.float32)
        for i, w in enumerate(words):
            out[i] = np.frombuffer(hashlib.sha256(w.encode()).digest(), np.uint8) / 127.5 - 1
        return dict(tokens=out, valid=np.arange(24) < len(words), numbers=numbers(payload))
    x = np.asarray(payload, np.float32)
    if raw:
        if x.shape[0] == 3:
            return tokens(payload) | dict(raw=x[None], raw_valid=SignalEncoder.seen(torch.ones(1, 1, *x.shape, dtype=torch.bool)).numpy()[0], described=x.std(1))
        g = x.transpose(2, 0, 1)
        return tokens(payload) | dict(raw=np.round(255 * g).astype(np.uint8), raw_valid=np.ones(16, bool), described=(x.mean((1, 2)) > 0.5).sum(keepdims=True).astype(np.float32))
    if x.shape[0] == 3:  # signal [3, 512]: size of 64 bins in four windows per axis
        f = np.abs(np.fft.rfft(x.reshape(3, 4, 128), axis=-1))[..., 1:] / 64
        return dict(tokens=f.reshape(12, 64).astype(np.float32), valid=np.ones(12, bool))
    g = x.mean(2).reshape(28, 2, 28, 2).mean((1, 3)).reshape(4, 7, 4, 7).transpose(0, 2, 1, 3)
    return dict(tokens=g.reshape(16, 49).astype(np.float32), valid=np.ones(16, bool))


class FixtureStore:
    quality = None

    def __init__(self, c, raw=False):
        """raw: with the recordings and plain measurements, as prepare.Extras."""
        self.items = {k: dict(v, tokens=v["tokens"].astype(np.float16)) for k, v in ((k, tokens(v, raw)) for k, v in c.payloads.items())}  # half precision, as in the caches
        content = hashlib.sha256()
        for k in sorted(self.items):  # cohorts name their tools alike, so the names say nothing
            content.update(k.encode())
            [content.update(np.ascontiguousarray(v).tobytes()) for v in self.items[k].values() if v is not None]
        self.digest = digest([c.effect, content.hexdigest()])

    def __getitem__(self, k):
        return self.items[k]

    def __contains__(self, k):
        return k in self.items

    def widths(self):
        return WIDTHS


def setting(effect="positive", held=0, tools=6, seed=17):
    """(cohort, scope, store, training labels, scoring store)."""
    c = cohort(effect, seed=seed, tools=tools)
    a = c.assets[held]
    return c, FitScope("development", tuple(b for b in c.assets if b != a), (a,)), FixtureStore(c), LabelRegistry(c.load), OutcomeStore(c.load, c.assets)


__all__ = ["FixtureStore", "setting", "tokens"]
