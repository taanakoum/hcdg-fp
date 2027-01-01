"""Native encoders and the source-local pooling behind them.

A native encoder turns one recording into tokens [P, d_native]. The pretrained ones are loaded from the local cache at a pinned revision and
checked file by file; one that cannot be loaded raises `EncoderUnavailable` and is never replaced by something else. Hiding part of an input
always happens before the encoder sees it.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .registry import CHANNELS, KINDS, SLOTS

PLACE = 4  # numbers that say where a native token sits in its recording
NUMBERS = 8  # numbers read from one clause
UNITS = ("", "%", "N", "um", "s", "points", "pixels", "Hz", "kHz", "mm", "V", "g")
CORRUPTIONS = ("noise10", "noise20", "blur1", "blur3")
VARIANTS = ("clean", "hide1", "hide2", "hide3", "hide4", *CORRUPTIONS)


class EncoderUnavailable(RuntimeError):
    """Pretrained weights are missing or differ from the registry."""


# text before tokenization

_NUMBER = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*(%|kHz|Hz|N\b|um\b|µm|mm\b|points\b|pixels\b|s\b|V\b|g\b)?")
_FORBIDDEN = (  # statements about the clock, identity, outcome or the future
    (r"\bpass(?:es)?\s*(?:no\.?|number|#)?\s*\d+|\bcumulative\b|\bcutting time\b|\belapsed\b", "states_the_clock"),
    (r"\bT\d+R\d+B\d+\b|\btool\s*(?:id\s*)?[A-Z]?\d+\b|\bset\s*\d+\b|\bcase\s*\d+\b|\bbearing\s*\d+_\d+\b", "names_the_asset"),
    (r"[\\/]\S+\.\w{2,4}\b|\.(?:jpg|png|csv|mat)\b", "file_path"),
    (r"\bflank wear\b|\bwear (?:grade|level|class)\b|\bremaining\b|\bend of life\b|\bfail(?:ed|ure|s)?\b|\bwill\b", "states_an_outcome"))


def sanitize(text):
    """(sentences that may be read, reasons of those that may not). Runs before tokenization."""
    keep, dropped = [], []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        why = next((name for pattern, name in _FORBIDDEN if re.search(pattern, s, re.IGNORECASE)), None)
        (dropped.append(why) if why else keep.append(s))
    return " ".join(keep), tuple(dropped)


def parse_numbers(text):
    """[(value, unit)] in reading order, at most NUMBERS."""
    return [(float(v), {"µm": "um"}.get(u, u)) for v, u in _NUMBER.findall(text)][:NUMBERS]


def number_features(text):
    """[NUMBERS, 2 + units] and mask: signed log, value over 100, unit"""
    x, m = np.zeros((NUMBERS, 2 + len(UNITS)), np.float32), np.zeros(NUMBERS, bool)
    for i, (v, u) in enumerate(parse_numbers(text)):
        x[i, :2] = math.copysign(math.log1p(abs(v)), v), max(min(v / 100, 10), -10)
        x[i, 2 + UNITS.index(u)], m[i] = 1, True
    return x, m


# payload -> encoder input

@dataclass(frozen=True, eq=False)
class Native:
    """Tokens (or raw input) of one recording. `raw` marks inputs that a trainable encoder inside the model still has to read."""
    values: np.ndarray
    valid: np.ndarray  # [P]
    place: np.ndarray  # [P, PLACE]
    channel: np.ndarray  # [P] index in registry.CHANNELS, 0 where it does not apply
    hidden: np.ndarray  # [P] input positions that were hidden before encoding; never valid
    numbers: np.ndarray | None = None
    numbers_valid: np.ndarray | None = None
    raw: bool = False


def content_digest(payload):
    """Of what the recording says. A payload that nobody can change keeps its own"""
    fixed = payload.__dict__.get("fixed")
    if fixed is None:
        return _content_digest(payload)
    if "digest" not in fixed:
        fixed["digest"] = _content_digest(payload)
    return fixed["digest"]


def _content_digest(payload):
    v = payload.values
    h = hashlib.sha256(payload.kind.encode())
    h.update(v.encode() if isinstance(v, str) else np.ascontiguousarray(v).tobytes())
    if payload.kind == "signal":
        h.update(np.float64(payload.rate).tobytes() + np.ascontiguousarray(payload.starts, np.float64).tobytes() + ",".join(payload.channels).encode())
    if payload.valid is not None:
        h.update(np.ascontiguousarray(payload.valid).tobytes())
    return h.hexdigest()


def _generator(key, variant):
    return np.random.Generator(np.random.Philox(key=[int(hashlib.sha256(f"{key}|{variant}".encode()).hexdigest()[:16], 16), 0]))


def hide_spans(valid, share, rng):
    """Contiguous spans along the first axis covering about `share` of the valid steps; at least one step stays visible. valid [T]"""
    steps, out = np.flatnonzero(valid), np.zeros(len(valid), bool)
    want = min(int(round(share * len(steps))), len(steps) - 1)
    while out.sum() < want:
        n = int(min(want - out.sum(), max(1, rng.integers(1, max(2, want // 2 + 1)))))
        s = int(rng.integers(0, len(steps)))
        out[steps[s:s + n]] = True
    return out


def hide_blocks(valid, share, rng):
    """Rectangles covering about `share` of the valid patches; at least one patch stays visible. valid [H, W]"""
    out, want = np.zeros_like(valid), min(int(round(share * valid.sum())), int(valid.sum()) - 1)
    h, w = valid.shape
    while (out & valid).sum() < want:
        a = max(1, (want - (out & valid).sum()))
        height = int(np.clip(round(math.sqrt(a) * math.exp(rng.uniform(-0.5, 0.5))), 1, h))
        width = int(np.clip(round(a / height), 1, w))
        r, c = int(rng.integers(0, h - height + 1)), int(rng.integers(0, w - width + 1))
        block = np.zeros_like(valid)
        block[r:r + height, c:c + width] = True
        extra = np.argwhere(block & valid & ~out)[:want - int((out & valid).sum())]
        out[tuple(extra.T)] = True
    return out


def corrupt(payload, variant, key):
    """Gaussian noise at 10 or 20 dB, or image blur of 1 or 3 pixels. Clauses are omitted as a whole elsewhere."""
    import dataclasses
    if variant not in CORRUPTIONS or payload.kind == "text":
        return payload
    if payload.kind == "signal" and variant.startswith("noise"):
        x = payload.values
        sd = x.std(axis=2, keepdims=True) * 10 ** (-float(variant[5:]) / 20)
        return dataclasses.replace(payload, values=(x + _generator(key, variant).normal(0, 1, x.shape) * sd).astype(np.float32))
    if payload.kind == "image" and variant.startswith("blur"):
        from scipy.ndimage import gaussian_filter
        s = float(variant[4:])
        return dataclasses.replace(payload, values=np.clip(np.round(gaussian_filter(payload.values.astype(np.float32), (0, s, s))), 0, 255).astype(np.uint8))
    return payload


def signal_places(payload, offsets, durations):
    """Place features and channels of tokens ordered [window, channel, offset]. offsets, durations [n] in seconds within a window"""
    w, c, n = len(payload.starts), len(payload.channels), len(offsets)
    place = np.zeros((w, c, n, PLACE), np.float32)
    place[..., 0] = np.log1p(np.maximum(payload.starts, 0))[:, None, None]
    place[..., 1], place[..., 2], place[..., 3] = offsets, durations, math.log10(payload.rate) / 4
    channel = np.broadcast_to(np.array([CHANNELS.index(v) for v in payload.channels])[None, :, None], (w, c, n))
    return place.reshape(-1, PLACE), channel.reshape(-1).copy()


# pretrained encoders

def _verified(spec):
    from huggingface_hub import snapshot_download
    try:
        folder = Path(snapshot_download(spec.source, revision=spec.revision, local_files_only=True))
    except Exception as e:
        raise EncoderUnavailable(f"{spec.source} at {spec.revision} is not in the local cache") from e
    for name, want in spec.files.items():
        h = hashlib.sha256()
        try:
            with open(folder / name, "rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
        except OSError as e:
            raise EncoderUnavailable(f"{name} of {spec.source} cannot be read") from e
        if h.hexdigest() != want:
            raise EncoderUnavailable(f"{name} of {spec.source} differs from encoder_registry.yaml")
    return folder


class Mantis(nn.Module):
    """[I, 16, C, 512] -> [I, 16 C 8, 256]: patch tokens, averaged in fours (64 samples each)."""
    GROUPS = 8

    def __init__(self, spec):
        super().__init__()
        from mantis.architecture.version1 import Mantis8M
        from safetensors.torch import load_file
        folder = _verified(spec)
        cfg = json.loads((folder / "config.json").read_bytes())
        cfg.pop("debugging", None)
        cfg["device"] = "cpu"
        self.net, state = Mantis8M(**cfg), load_file(str(folder / "model.safetensors"))
        for i in (0, 1):  # fixed constants that the older checkpoint does not carry
            state.setdefault(f"tokgen_unit.scalar_encoders.{i}.scales", torch.tensor(cfg["scalar_scales"] or [10.0 ** k for k in range(-4, 5)]))
        self.net.load_state_dict(state, strict=True)
        self.net.prj.requires_grad_(False)
        if self.net.num_patches != spec.tokens or self.net.hidden_dim != spec.dim:
            raise EncoderUnavailable("Mantis has another shape than the registry says")

    @staticmethod
    def input(payload, hidden):
        """hidden [16, 8] or None: these eighths of a window are replaced by the mean of what stays visible in it."""
        x = np.nan_to_num(np.array(payload.values, np.float32))
        if hidden is not None:
            h = np.repeat(hidden, x.shape[2] // Mantis.GROUPS, axis=1)[:, None, :]
            mean = (x * ~h).sum(2, keepdims=True) / np.maximum((~h).sum(2, keepdims=True), 1)
            x = np.where(h, mean, x).astype(np.float32)
        return x

    @staticmethod
    def layout(payload, hidden):
        n = payload.values.shape[2] / payload.rate / Mantis.GROUPS
        place, channel = signal_places(payload, np.arange(Mantis.GROUPS) * n, np.full(Mantis.GROUPS, n))
        ok = np.ones(len(payload.channels), bool) if payload.valid is None else payload.valid
        valid = np.broadcast_to(ok[None, :, None], (len(payload.starts), len(ok), Mantis.GROUPS)).reshape(-1).copy()
        h = np.zeros_like(valid) if hidden is None else np.broadcast_to(hidden[:, None, :], (len(payload.starts), len(ok), Mantis.GROUPS)).reshape(-1) & valid
        return valid, place, channel, h

    def forward(self, x):
        i, w, c, n = x.shape
        net = self.net
        t = net.tokgen_unit(x.reshape(-1, 1, n))
        t = torch.cat([net.vit_unit.cls_token.expand(len(t), 1, -1), t], 1)
        t = net.vit_unit.pos_encoder(t.transpose(0, 1)).transpose(0, 1)
        t = net.vit_unit.transformer(t)[:, 1:]
        return t.reshape(len(t), self.GROUPS, -1, t.shape[-1]).mean(2).reshape(i, w * c * self.GROUPS, -1)


MEAN, SD = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None], np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def image_layout(payload, hidden, scale=1.0):
    side = int(payload.valid.shape[0])
    r, c = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    place = np.stack([r / side, c / side, np.full_like(r, scale, float), np.zeros_like(r, float)], -1).reshape(-1, PLACE).astype(np.float32)
    valid = payload.valid.reshape(-1).copy()
    return valid, place, np.zeros(side * side, np.int64), np.zeros_like(valid) if hidden is None else hidden.reshape(-1) & valid


class Dino(nn.Module):
    """[I, 3, 224, 224] normalized pixels -> [I, 256, 384]; hidden patches are replaced by the mask token before the first block."""

    def __init__(self, spec):
        super().__init__()
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained(_verified(spec), local_files_only=True)
        if self.net.config.hidden_size != spec.dim or self.net.config.patch_size != 14:
            raise EncoderUnavailable("DINOv2 has another shape than the registry says")

    @staticmethod
    def input(payload, hidden=None):
        return (payload.values.astype(np.float32) / 255 - MEAN) / SD

    layout = staticmethod(image_layout)

    def forward(self, x, hidden=None):
        return self.net(pixel_values=x, bool_masked_pos=hidden).last_hidden_state[:, 1:]


class Qwen(nn.Module):
    """Token states of the last layer [I, 128, 1024]. Hidden tokens are taken out of the attention, so nothing can read them."""
    LENGTH = 128

    def __init__(self, spec, dtype=torch.bfloat16):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        folder = _verified(spec)
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.net = AutoModel.from_pretrained(folder, local_files_only=True, dtype=dtype)
        if self.net.config.hidden_size != spec.dim:
            raise EncoderUnavailable("Qwen3 has another width than the registry says")

    @staticmethod
    def seen(m):
        """[I, 128]: what a chunk may read. One without a readable token reads its first; nobody reads its states"""
        first = torch.zeros_like(m)
        first[:, 0] = True
        return m | first & ~m.any(1, keepdim=True)

    def tokens(self, text):
        """Token IDs of consecutive chunks of at most 128: [chunk, 128], mask"""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] or [self.tokenizer.eos_token_id]
        n = math.ceil(len(ids) / self.LENGTH)
        out, m = np.full((n, self.LENGTH), self.tokenizer.eos_token_id, np.int64), np.zeros((n, self.LENGTH), bool)
        for i in range(n):
            part = ids[i * self.LENGTH:(i + 1) * self.LENGTH]
            out[i, :len(part)], m[i, :len(part)] = part, True
        return out, m

    def forward(self, ids, seen):
        return self.net(input_ids=ids, attention_mask=seen.long()).last_hidden_state.float()


def word_vectors(text, dim=64, length=128):
    """Signed hashing of lower-case words and numbers; the text control without pretraining. [length, dim], mask"""
    x, m = np.zeros((length, dim), np.float32), np.zeros(length, bool)
    for i, w in enumerate(re.findall(r"[a-z]+|\d+(?:\.\d+)?|%", text.lower())[:length]):
        h = hashlib.sha256(w.encode()).digest()
        for j in range(0, 8, 2):
            x[i, h[j] % dim] += 1.0 if h[j + 1] % 2 else -1.0
        m[i] = True
    return x, m


def pixel_patches(payload, patch=14):
    x = (payload.values.astype(np.float32) / 255 - MEAN) / SD
    s = x.shape[1] // patch
    return x.reshape(3, s, patch, s, patch).transpose(1, 3, 0, 2, 4).reshape(s * s, -1)


class Tokens:
    """The clauses of `Qwen` as numbers of its vocabulary, without its network: what a loader needs when the network sits inside the model"""

    def __init__(self, spec):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(_verified(spec), local_files_only=True)

    tokens = Qwen.tokens
    LENGTH = Qwen.LENGTH


# one object per kind that answers `native(payload, variant)`

class Reader:
    """Payload -> Native for one encoder. Pretrained tokens come from the cache on disk if they are there, else from the loaded network, which computes on `device`. The methods that need the
    network are generators: they yield its inputs and get its output, so that many recordings can share one pass."""
    device = "cpu"

    def __init__(self, spec, cache=None, live=False):
        self.spec, self.cache, self.live, self._net = spec, cache, live, None  # live: keep raw inputs, the network sits inside the model

    @property
    def net(self):
        if self._net is None:
            self._net = Tokens(self.spec) if self.live and self.spec.name == "qwen3" else dict(mantis=Mantis, dinov2=Dino, qwen3=Qwen)[self.spec.name](self.spec).eval().requires_grad_(False)
        return self._net

    @property
    def raw(self):
        return self.live or self.spec.name == "multiscale"

    def hide(self, payload, variant, key):
        """Which parts of the input the variant hides, or None."""
        if not variant.startswith("hide"):
            return None
        rng = _generator(key, variant)
        if payload.kind == "signal":
            w = len(payload.starts)
            return hide_spans(np.ones(w * Mantis.GROUPS, bool), 0.3, rng).reshape(w, Mantis.GROUPS)
        if payload.kind == "image":
            return hide_blocks(payload.valid, 0.3, rng)
        return rng  # decided on the tokens

    def read(self, payload, variant="clean", hidden=None):
        """variant: one of VARIANTS. hidden: explicit positions to hide (used for localization); signals [16, 8], images [16, 16]"""
        if payload.kind != self.spec.kind:
            raise ValueError(f"{self.spec.name} cannot read a {payload.kind}")
        key = content_digest(payload)
        if self.cache is not None and hidden is None and not self.raw:
            found = self.cache.get(key, variant)
            if found is not None:
                return found
        return self._compute([(payload, hidden)], variant)[0]

    def read_many(self, payloads, variant="clean"):
        """The same as `read` for each, without the cache. Recordings of one layout (`layout_key`) go through the network together."""
        return self._compute([(p, None) for p in payloads], variant)

    def _compute(self, asked, variant):
        waiting, out = [], []
        for payload, hidden in asked:
            key = content_digest(payload)
            payload = corrupt(payload, variant, key)
            made = getattr(self, "_" + self.spec.name)(payload, self.hide(payload, variant, key) if hidden is None else hidden)
            out.append(made)
            if not isinstance(made, Native):
                try:
                    waiting.append((len(out) - 1, made, next(made)))
                except StopIteration as e:  # it needed no network
                    out[-1] = e.value
        if waiting:
            sizes = [len(x[0]) for *_, x in waiting]
            with torch.inference_mode(), torch.autocast(torch.device(self.device).type, enabled=False):
                y = self.net.to(self.device)(*(torch.cat([torch.from_numpy(x) for x in column]).to(self.device) for column in zip(*(x for *_, x in waiting))))
            for (i, made, _), v in zip(waiting, y.cpu().split(sizes)):
                try:
                    made.send(v.numpy())
                except StopIteration as e:
                    out[i] = e.value
        return out

    def _mantis(self, p, hidden):
        x = Mantis.input(p, hidden)
        valid, place, channel, h = Mantis.layout(p, hidden)
        v = x if self.live else (yield (x[None],))[0]
        return Native(v, valid & ~h, place, channel, h, raw=self.live)

    def _multiscale(self, p, hidden):
        valid, place, channel, h = MultiScale.layout(p, hidden)
        return Native(Mantis.input(p, None), valid & ~h, place, channel, h, raw=True)

    def _dinov2(self, p, hidden):
        valid, place, channel, h = image_layout(p, hidden)
        x = Dino.input(p)
        v = x if self.live else (yield x[None], h[None])[0]
        return Native(v, valid & ~h, place, channel, h, raw=self.live)

    def _patches(self, p, hidden):
        valid, place, channel, h = image_layout(p, hidden)
        x = pixel_patches(p, p.values.shape[1] // p.valid.shape[0])
        x[h] = 0
        return Native(x, valid & ~h, place, channel, h)

    def _text(self, p, tokens, valid, rng, encode):
        """Common part of both text encoders. Numbers are hidden together with the first hidden token, so they cannot give it away."""
        h = np.zeros_like(valid)
        if isinstance(rng, np.ndarray):
            h = rng & valid
        elif rng is not None and valid.sum() > 1:
            n = max(1, int(round(0.2 * valid.sum())))
            h[rng.permutation(np.flatnonzero(valid))[:n]] = True
        numbers, known = number_features(sanitize(p.values)[0])
        if h.any():
            known[:] = False
        place = np.zeros((len(valid), PLACE), np.float32)
        place[:, 0] = np.arange(len(valid)) / 128
        v = yield from encode(tokens, valid & ~h)
        return Native(v, valid & ~h, place, np.zeros(len(valid), np.int64), h, numbers, known, raw=self.live)

    def _qwen3(self, p, hidden):
        ids, m = self.net.tokens(sanitize(p.values)[0])

        def encode(ids, seen):
            if self.live:  # numbers of tokens, [P, 1]; float32 holds them exactly
                return ids.reshape(-1, 1).astype(np.float32)
            return (yield ids, Qwen.seen(torch.from_numpy(seen.reshape(ids.shape))).numpy()).reshape(-1, self.spec.dim)
        return (yield from self._text(p, ids, m.reshape(-1), hidden, encode))

    def _words(self, p, hidden):
        x, m = word_vectors(sanitize(p.values)[0])

        def encode(x, seen):
            return np.where(seen[:, None], x, 0)
            yield  # no network
        return (yield from self._text(p, x, m, hidden, encode))


def on(readers, device):
    """The same readers. A version that no cache holds, such as a recording with one region hidden, is computed where the fit is"""
    for r in readers.values():
        r.device = device
    return readers


def apart(reader, payload, variant="clean"):
    """Distance between the tokens of this reader and those of the same encoder on the CPU, relative to their size"""
    a, b = reader.read_many([payload], variant)[0].values, Reader(reader.spec).read_many([payload], variant)[0].values
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class TokenCache:
    """Native tokens on disk, addressed by the content of the payload. They depend on no split: nothing in them is fitted here."""

    def __init__(self, folder):
        self.folder, self.index, self._maps = Path(folder), {}, {}
        for p in sorted(self.folder.glob("*.json")) if self.folder.exists() else ():
            head = json.loads(p.read_text(encoding="utf-8"))
            for i, key in enumerate(head["keys"]):
                self.index[key, head["variant"]] = (p.stem, i)

    def _open(self, name):
        if name not in self._maps:
            z = np.load(self.folder / f"{name}.npz")
            self._maps[name] = (np.load(self.folder / f"{name}.npy", mmap_mode="r"), {k: z[k] for k in z.files})
        return self._maps[name]

    def warm(self):
        """Opens every file now, for all processes that are forked from this one. The tokens themselves stay on the disk."""
        for name in sorted({name for name, _ in self.index.values()}):
            self._open(name)

    def get(self, key, variant):
        """The values stay as they lie on the disk, in half precision: `LocalEncoder.values` widens them, which changes no number, where the network is and not one recording at a time here"""
        at = self.index.get((key, variant))
        if at is None:
            return None
        values, rest = self._open(at[0])
        i, r = at[1], {k: v[at[1]] for k, v in rest.items()}
        return Native(np.asarray(values[i]), r["valid"], r["place"], r["channel"], r["hidden"], r.get("numbers"), r.get("numbers_valid"))

    def build(self, name, reader, payloads, variant, progress=100, batch=64):
        """payloads: functions that return a Payload each. One set of files per name; an existing one is kept. batch: recordings that go through the network together"""
        if (self.folder / f"{name}.json").exists():
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        payloads = list(payloads)
        keys, rows, values, seen, waiting, said = [], [], None, set(), {}, 0
        for i, read in enumerate(payloads):
            p = read()
            key = content_digest(p)
            if key not in seen:
                seen.add(key)
                waiting[key] = p
            if len(waiting) < batch and i + 1 < len(payloads):
                continue
            for key, n in zip(waiting, reader.read_many(waiting.values(), variant)):
                if values is None:
                    values = np.lib.format.open_memmap(self.folder / f"{name}.npy", "w+", np.float16, (len(payloads), *n.values.shape))
                if n.values.shape != values.shape[1:] or not np.isfinite(n.values).all():
                    raise ValueError(f"{name}: tokens {n.values.shape} do not fit {values.shape[1:]} or are not finite")
                values[len(keys)] = n.values
                keys.append(key)
                rows.append({k: getattr(n, k) for k in ("valid", "place", "channel", "hidden", "numbers", "numbers_valid") if getattr(n, k) is not None})
            waiting = {}
            if i >= said:
                print(f"{name}: {i + 1} of {len(payloads)}", flush=True)
                said = i + progress
        values.flush()
        np.savez_compressed(self.folder / f"{name}.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        (self.folder / f"{name}.json").write_text(json.dumps(dict(variant=variant, encoder=reader.spec.digest, keys=keys)), encoding="utf-8")


# trainable parts

def full(x):
    """Out of mixed precision: half precision becomes float32, everything else stays"""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


class Block(nn.Module):
    """Pre-LN transformer block, or cross-attention when `memory` is given. mask: True where attention is allowed [.., Q, K]."""

    def __init__(self, dim, heads, expansion, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm, self.q, self.kv, self.out = nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, expansion), nn.GELU(), nn.Dropout(dropout), nn.Linear(expansion, dim), nn.Dropout(dropout))

    def split(self, x):
        return x.reshape(*x.shape[:-1], self.heads, -1).transpose(-3, -2)

    def keys(self, x):
        k, v = self.kv(self.norm(x)).chunk(2, -1)
        return self.split(k), self.split(v)

    def attend(self, x, k, v, mask):
        y = F.scaled_dot_product_attention(self.split(self.q(self.norm(x))), k, v, None if mask is None else mask.unsqueeze(-3), self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(y.transpose(-3, -2).flatten(-2)), self.dropout, self.training)
        return x + self.ff(x)

    def forward(self, x, mask=None):
        return self.attend(x, *self.keys(x), mask)


class CrossBlock(Block):
    """Queries read a memory that has its own normalization."""

    def __init__(self, dim, heads, expansion, dropout):
        super().__init__(dim, heads, expansion, dropout)
        self.memory_norm = nn.LayerNorm(dim)

    def forward(self, x, memory, mask):
        k, v = self.kv(self.memory_norm(memory)).chunk(2, -1)
        return self.attend(x, self.split(k), self.split(v), mask)


class MultiScale(nn.Module):
    """Patches of 32, 128 and 512 ms with half overlap (shorter at rates where a window is shorter), from twice the patch length: samples and validity."""
    SECONDS = (0.032, 0.128, 0.512)
    RATES = {1000.0: ("force_x", "force_y", "force_z", "vibration", "sound"), 250.0: ("current", "vibration_level", "sound_level"),
             12000.0: ("vibration_h", "vibration_v", "vibration_de", "vibration_fe"), 500.0: ("synthetic_a", "synthetic_b")}

    def __init__(self, dim, heads=4, depth=4, dropout=0.1):
        super().__init__()
        self.maps = nn.ModuleDict({self.key(c, r, n): nn.Linear(2 * n, dim) for r, names in self.RATES.items() for n in self.lengths(r) for c in names})
        self.scale, self.missing = nn.Embedding(3, dim), nn.Parameter(torch.randn(dim) * 0.02)
        self.channel = nn.Embedding(len(CHANNELS), dim)
        self.blocks = nn.ModuleList(Block(dim, heads, 4 * dim, dropout) for _ in range(depth))
        self.norm, self.dim = nn.LayerNorm(dim), dim
        self.register_buffer("level", torch.ones(len(CHANNELS)))  # usual size of a channel, from training assets only

    @staticmethod
    def key(channel, rate, n):
        return f"{channel}-{int(rate)}-{n}"

    @classmethod
    def lengths(cls, rate, window=512):
        """Samples of the three scales. At 12 kHz a window of 512 samples lasts 43 ms; there the scales are 32, 128 and 512 samples."""
        n = [int(round(s * rate)) for s in cls.SECONDS]
        return tuple(n) if n[-1] <= window else (32, 128, 512)

    @classmethod
    def grid(cls, rate, window):
        """[(scale, start, length)]: half-overlapping patches; a last patch may run past the window and is padded."""
        return [(i, s, n) for i, n in enumerate(cls.lengths(rate)) for s in range(0, max(window - n // 2, 1), max(n // 2, 1))]

    @classmethod
    def layout(cls, payload, hidden):
        """Tokens ordered [window, channel, patch]. A patch is hidden if it touches a hidden eighth of its window."""
        window = payload.values.shape[2]
        g = cls.grid(payload.rate, window)
        place, channel = signal_places(payload, np.array([s / payload.rate for _, s, _ in g]), np.array([n / payload.rate for *_, n in g]))
        ok = np.ones(len(payload.channels), bool) if payload.valid is None else payload.valid
        w, c = len(payload.starts), len(ok)
        valid = np.broadcast_to(ok[None, :, None], (w, c, len(g))).reshape(-1).copy()
        if hidden is None:
            return valid, place, channel, np.zeros_like(valid)
        eighth = window // Mantis.GROUPS
        touch = np.stack([hidden[:, s // eighth:(min(s + n, window) - 1) // eighth + 1].any(1) for _, s, n in g], 1)
        return valid, place, channel, np.broadcast_to(touch[:, None], (w, c, len(g))).reshape(-1) & valid

    def forward(self, x, channels, rate, hidden):
        """x [I, W, C, N] of one rate and one set of channels; channels [C]; hidden [I, W C P] -> [I, W C P, dim]. Attention stays inside a window."""
        i, w, c, n = x.shape
        x = x / self.level[channels][None, None, :, None]
        out = []
        for s, length in enumerate(self.lengths(rate)):
            starts = [a for k, a, _ in self.grid(rate, n) if k == s]
            pad = max(0, starts[-1] + length - n)
            y, m = F.pad(x, (0, pad)), F.pad(torch.ones_like(x), (0, pad))
            y, m = (torch.stack([v[..., a:a + length] for a in starts], -2) for v in (y, m))
            z = torch.stack([self.maps[self.key(CHANNELS[int(ch)], rate, length)](torch.cat([y[:, :, j], m[:, :, j]], -1)) for j, ch in enumerate(channels)], 2)
            out.append(z + self.scale.weight[s])
        z = torch.cat(out, -2)  # [I, W, C, P, dim]
        h = hidden.reshape(z.shape[:-1])
        z = torch.where(h[..., None], self.missing, z) + self.channel(channels)[None, None, :, None]
        z = z.flatten(2, 3).flatten(0, 1)
        for b in self.blocks:
            z = b(z)
        return self.norm(z).reshape(i, -1, self.dim)


class Place(nn.Module):
    """Where a native token comes from, as Fourier features."""

    def __init__(self, dim):
        super().__init__()
        self.register_buffer("rates", math.pi * 2.0 ** torch.arange(4), persistent=False)
        self.lin = nn.Linear(PLACE * 9, dim)

    def forward(self, p):
        a = p[..., None] * self.rates
        return self.lin(torch.cat([p, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1))


class SourcePool(nn.Module):
    """Native tokens of one recording -> `slots` tokens of width `dim`: projection, residual bottleneck, learned queries."""

    def __init__(self, native, dim, slots, heads, dropout, numbers=False):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(native), nn.Linear(native, dim))
        self.bottleneck = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, dim))
        self.place, self.channel = Place(dim), nn.Embedding(len(CHANNELS), dim)
        self.numbers = nn.Sequential(nn.Linear(2 + len(UNITS), 64), nn.GELU(), nn.Linear(64, dim)) if numbers else None
        self.queries, self.read = nn.Parameter(torch.randn(slots, dim) * 0.02), CrossBlock(dim, heads, 4 * dim, dropout)

    def features(self, values):
        """[I, P, native] -> [I, P, dim], token by token: no information moves between positions"""
        x = self.project(values)
        return x + self.bottleneck(x)

    def where(self, place, channel):
        return self.place(place) + self.channel(channel)

    def forward(self, values, valid, place, channel, numbers=None, numbers_valid=None):
        """-> tokens [I, slots, dim], mask [I]: False where a recording had nothing to read"""
        x, m = self.features(values) + self.where(place, channel), valid
        if self.numbers is not None and numbers is not None:
            x, m = torch.cat([x, self.numbers(numbers)], 1), torch.cat([m, numbers_valid], 1)
        some = m.any(1)
        out = x.new_zeros(len(x), len(self.queries), x.shape[-1])
        if bool(some.any()):  # attention never sees a row without a valid key
            q = self.queries.expand(int(some.sum()), -1, -1)
            out = out.masked_scatter(some[:, None, None], self.read(q, x[some], m[some][:, None, :].expand(-1, q.shape[1], -1)).to(out.dtype))
        return out, some

    def merge(self, tokens, valid):
        """Second pooling over several items of one source: tokens [V, R, slots, dim], valid [V, R]"""
        x, m = tokens.flatten(1, 2), valid.repeat_interleave(tokens.shape[2], 1)
        return self.read(self.queries.expand(len(x), -1, -1), x, m[:, None, :].expand(-1, tokens.shape[2], -1))


def slots(kind):
    return SLOTS[kind]


assert set(KINDS) == set(SLOTS)


def layout_key(payload, reader):
    """Payloads with the same key give tokens of the same shape; the cache keeps one file per key."""
    if payload.kind == "signal":
        return ("signal", *payload.values.shape)
    if payload.kind == "image":
        return ("image", *payload.values.shape)
    return ("text", len(reader.net.tokens(sanitize(payload.values)[0])[0]) if reader.spec.name == "qwen3" else 1)
