"""Signals, photos and sentences to 128-wide tokens, and one description per reading (V3.1, B3 and 2.1).

Pretrained backbones are loaded from the local cache only, at a fixed revision and with every file checked. If one is missing, the run stops
with EncoderUnavailable; a small random network never takes its place. Compact encoders trained from scratch are a separate, named choice.
"""

import copy
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import functional as F

from p14_common.contracts import Unsupported
from p14_common.manifests import file_digest

REGISTRY = Path(__file__).resolve().parent.parent / "configs/research/a/encoder_registry.yaml"
WIDTH, SHARED, PRIVATE = 128, 64, 32
QUERIES = dict(signal=8, image=8, text=4)
PATCHES = (32, 128, 512)  # samples at 1 kHz


class EncoderUnavailable(Unsupported):
    pass


# pretrained backbones

@lru_cache(maxsize=1)
def registry(path=REGISTRY):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def files(name, entries=None):
    """Folder of the verified files of an encoder."""
    entries = entries or registry()
    if name not in entries:
        raise EncoderUnavailable("encoder_not_registered", name)
    e = entries[name]
    try:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(e["repo"], revision=e["revision"], local_files_only=True))
    except ImportError as err:
        raise EncoderUnavailable("loader_missing", str(err)) from err
    except Exception as err:  # the hub raises its own types for a missing snapshot
        raise EncoderUnavailable("weights_missing", f"{e['repo']} at {e['revision']}: {type(err).__name__}") from err
    for f, d in e["files"].items():
        if not (folder / f).exists():
            raise EncoderUnavailable("weights_missing", f"{e['repo']}: {f}")
        if file_digest(folder / f) != d:
            raise EncoderUnavailable("weights_differ", f"{e['repo']}: {f} is not the registered file")
    return folder


def load(name, device="cpu", dtype=torch.float32):
    """The original network with its original weights, frozen. Text encoders come with their tokenizer."""
    folder = files(name)
    try:
        if name == "mantis":
            from mantis.architecture.version1 import Mantis8M
            from safetensors.torch import load_file
            cfg = json.loads((folder / "config.json").read_bytes())
            cfg.pop("debugging", None)
            model, state = Mantis8M(**cfg | dict(device=str(device))), load_file(str(folder / "model.safetensors"))
            for i in (0, 1):  # fixed constants that the published file does not carry
                state.setdefault(f"tokgen_unit.scalar_encoders.{i}.scales", torch.tensor(cfg["scalar_scales"] or [10.0 ** k for k in range(-4, 5)]))
            model.load_state_dict(state, strict=True)
        else:
            from transformers import AutoModel, AutoTokenizer
            model = AutoModel.from_pretrained(folder, local_files_only=True, dtype=dtype)
    except ImportError as err:
        raise EncoderUnavailable("loader_missing", str(err)) from err
    model.to(device)  # one argument at a time: Mantis defines its own `to`
    model = (model if dtype == torch.float32 else model.to(dtype)).eval().requires_grad_(False)
    return (model, AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")) if name.startswith("qwen") else model


def mantis_tokens(model, frames):
    """frames [N, frame, channel, 512] at 1 kHz -> [N, frame * channel, 256], channel by channel."""
    n, f, c, length = frames.shape
    return model(frames.reshape(-1, 1, length)).reshape(n, f * c, -1)


def letterbox(image, size=224, patch=14):
    """(normalised [3, size, size], valid [patches]) of an RGB image in 0..1. The aspect ratio is kept; the border is no evidence."""
    x = torch.as_tensor(np.asarray(image, np.float32)).permute(2, 0, 1)[None]
    h, w = x.shape[-2:]
    k = size / max(h, w)
    nh, nw = max(1, round(h * k)), max(1, round(w * k))
    x = F.interpolate(x, (nh, nw), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)[0]
    top, left = (size - nh) // 2, (size - nw) // 2
    mean, sd = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    out, seen = torch.zeros(3, size, size), torch.zeros(size, size)
    out[:, top:top + nh, left:left + nw] = (x - mean) / sd
    seen[top:top + nh, left:left + nw] = 1
    return out, F.avg_pool2d(seen[None, None], patch)[0, 0].flatten() > 0.5


def dino_tokens(model, pixels):
    """[N, 3, 224, 224] -> [N, 256, 384]: the patch outputs without the class and register tokens."""
    skip = 1 + getattr(model.config, "num_register_tokens", 0)
    return model(pixel_values=pixels).last_hidden_state[:, skip:]


def text_tokens(model, tokenizer, texts, longest=128):
    """(hidden [N, L, 1024], valid [N, L]) of clauses; padding on the left."""
    t = tokenizer(list(texts), padding=True, truncation=False, return_tensors="pt")
    if t["input_ids"].shape[1] > longest:
        raise ValueError(f"a clause has more than {longest} tokens; split it, do not cut it off")
    device = next(model.parameters()).device
    out = model(input_ids=t["input_ids"].to(device), attention_mask=t["attention_mask"].to(device)).last_hidden_state
    return out, t["attention_mask"].bool()


UNITS = ("%", "points", "n", "um", "mm", "s", "hz", "")
NUMBER = re.compile(r"([-+]?\d+(?:\.\d+)?)\s*(%|points|N|um|mm|s|Hz)?(?![\w.])")


def numbers(text, most=8):
    """[most, 1 + units] parsed numbers: signed log size and a unit code; rows of zeros where there are fewer."""
    out = np.zeros((most, 1 + len(UNITS)), np.float32)
    for i, (v, u) in enumerate(NUMBER.findall(text)[:most]):
        out[i, 0] = np.sign(float(v)) * np.log1p(abs(float(v)))
        out[i, 1 + UNITS.index((u or "").lower())] = 1
    return out


def signal_quality(x):
    """(clipping, missing) shares of a recording [channel, sample]."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    ends = [np.mean((c[o] == c[o].min()) | (c[o] == c[o].max())) if o.any() else 0.0 for c, o in zip(x, ok)]
    return float(max(ends)), float(1 - ok.mean())


def image_quality(x):
    """(blur, saturation) of an image in 0..1. Blur is one over the edge energy, so that large means blurred."""
    g = np.asarray(x, float).mean(axis=2)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(-np.log(lap.var() + 1e-8)), float((np.asarray(x) >= 0.98).all(axis=2).mean())


# low-rank tuning

class LoRA(nn.Module):
    """A frozen linear map plus a trainable product of rank r, zero at the start."""

    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x.to(self.down.dtype) @ self.down.T @ self.up.T).to(x.dtype)


TARGETS = {"mantis": (("vit_unit.transformer.layers.4.0.fn", "vit_unit.transformer.layers.5.0.fn"), ("to_qkv",)),
           "dinov2": (("encoder.layer.10.attention", "encoder.layer.11.attention"), ("q_proj", "v_proj")),
           "qwen3-embedding": (("layers.26.self_attn", "layers.27.self_attn"), ("q_proj", "v_proj"))}


def add_lora(model, name, rank=8, places=None):
    """Put low-rank maps on the attention of the last two blocks. Returns (trainable, total) parameter counts."""
    blocks, maps = places or TARGETS[name]
    for b in blocks:
        parent = model.get_submodule(b)
        for m in maps:
            setattr(parent, m, LoRA(getattr(parent, m), rank))
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())


# compact encoders

class Block(nn.Module):
    def __init__(self, width=WIDTH, heads=4, expansion=4, dropout=0.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.att = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, expansion * width), nn.GELU(), nn.Linear(expansion * width, width))

    def forward(self, x, valid=None):
        y = self.n1(x)
        x = x + self.att(y, y, y, key_padding_mask=None if valid is None else ~valid, need_weights=False)[0]
        return x + self.ffn(self.n2(x))


def sinusoid(t, width=WIDTH, longest=100.0):
    """Position code of times t [...] in seconds."""
    f = torch.exp(torch.linspace(0, -math.log(longest * 1000), width // 2, device=t.device)) * 1000
    a = t[..., None] * f
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


def _through(blocks, h, valid=None):
    """All blocks in turn; in training their activations are computed twice instead of kept, for a small GPU."""
    for b in blocks:
        h = torch.utils.checkpoint.checkpoint(b, h, valid, use_reentrant=False) if torch.is_grad_enabled() and h.requires_grad else b(h, valid)
    return h


class SignalEncoder(nn.Module):
    """Patches of 32, 128 and 512 samples with half overlap at 1 kHz, one linear map per channel and length, and four attention blocks inside
    each window (1.3)."""

    def __init__(self, channels=3, patches=PATCHES, blocks=4, fs=1000.0):
        super().__init__()
        self.patches, self.fs = patches, fs
        self.enter = nn.ModuleList(nn.ModuleList(nn.Linear(2 * p, WIDTH) for _ in range(channels)) for p in patches)
        self.scale, self.channel = nn.Embedding(len(patches), WIDTH), nn.Embedding(channels, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(blocks))

    @staticmethod
    def seen(valid, patches=PATCHES):
        """[N, window * token] whether any sample of a patch is there; the map sees which ones (1.3). valid [N, window, channel, sample], bool."""
        n, k, c, length = valid.shape
        parts = [SignalEncoder.cut(valid.reshape(n * k, c, length).float(), p).amax(-1).flatten(1) > 0 for p in patches]
        return torch.cat(parts, 1).reshape(n, -1)

    @staticmethod
    def cut(x, p):
        """Patches of p samples with half overlap; the last one is filled up with zeros on the right."""
        length = x.shape[-1]
        return F.pad(x, (0, max(p, p + -(-(length - p) // (p // 2)) * (p // 2)) - length)).unfold(-1, p, p // 2)

    def forward(self, x, valid=None, hide=None):
        """x [N, window, channel, sample], valid the same shape or None -> (tokens [N, window * P, 128], valid). hide [N, window * P]: tokens
        whose content no other token may see."""
        n, k, c, length = x.shape
        valid = torch.isfinite(x) if valid is None else valid & torch.isfinite(x)
        x, w = torch.where(valid, x, torch.zeros_like(x)).reshape(n * k, c, length), valid.to(x.dtype).reshape(n * k, c, length)
        tokens = []
        for i, (p, maps) in enumerate(zip(self.patches, self.enter)):
            u = torch.cat([self.cut(x, p), self.cut(w, p)], -1)  # [N k, c, P, 2 p]
            t = (torch.arange(u.shape[2], device=x.device) * (p // 2) + p / 2) / self.fs
            tokens += [m(u[:, j]) + sinusoid(t) + self.scale.weight[i] + self.channel.weight[j] for j, m in enumerate(maps)]
        h, ok = torch.cat(tokens, dim=1), self.seen(valid, self.patches).reshape(n * k, -1)
        if hide is not None:
            h = torch.where(hide.reshape(n * k, -1)[..., None], torch.zeros_like(h), h)
        some = ok.any(1)
        ok = ok | ~some[:, None]  # a window without a valid patch is computed and then dropped
        return _through(self.blocks, h, ok).reshape(n, -1, WIDTH), (ok & some[:, None]).reshape(n, -1)


class ImageEncoder(nn.Module):
    """A small patch transformer on pixels: the control without pretraining."""

    def __init__(self, patch=14, blocks=4):
        super().__init__()
        self.patch = patch
        self.enter = nn.Conv2d(3, WIDTH, patch, patch)
        self.blocks = nn.ModuleList(Block() for _ in range(blocks))

    def forward(self, x, valid=None, hide=None):
        h = self.enter(x)
        r, c = h.shape[-2:]
        pos = torch.cat([sinusoid(torch.arange(r, device=x.device) / 10, WIDTH // 2)[:, None].expand(r, c, -1), sinusoid(torch.arange(c, device=x.device) / 10, WIDTH // 2)[None].expand(r, c, -1)], -1)
        h = h.flatten(2).transpose(1, 2) + pos.reshape(1, r * c, WIDTH)
        if hide is not None:
            h = torch.where(hide[..., None], torch.zeros_like(h), h)
        return _through(self.blocks, h), torch.ones(h.shape[:2], dtype=torch.bool, device=x.device) if valid is None else valid


# tokens to one description per reading

class Pool(nn.Module):
    """Layer norm, projection to 128, a residual bottleneck of 32 and learned questions. A learned null key takes what no valid token answers."""

    def __init__(self, width, queries, heads=4):
        super().__init__()
        self.heads = heads
        self.norm, self.enter = nn.LayerNorm(width), nn.Linear(width, WIDTH)
        self.narrow, self.down, self.up = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH // 4), nn.Linear(WIDTH // 4, WIDTH)
        self.q = nn.Parameter(torch.randn(queries, WIDTH) / math.sqrt(WIDTH))
        self.key, self.value, self.out = (nn.Linear(WIDTH, WIDTH) for _ in range(3))
        self.null_key, self.null_value = nn.Parameter(torch.zeros(1, 1, WIDTH)), nn.Parameter(torch.zeros(1, 1, WIDTH))

    def tokens(self, x):
        h = self.enter(self.norm(x))
        return h + self.up(F.gelu(self.down(self.narrow(h))))

    def forward(self, x, valid, projected=False):
        h = x if projected else self.tokens(x)
        n, p = valid.shape
        split = lambda t: t.reshape(t.shape[0], t.shape[1], self.heads, -1).transpose(1, 2)
        k, v = torch.cat([self.key(h), self.null_key.expand(n, 1, WIDTH)], 1), torch.cat([self.value(h), self.null_value.expand(n, 1, WIDTH)], 1)
        ok = torch.cat([valid, torch.ones(n, 1, dtype=torch.bool, device=valid.device)], 1)  # so no row is masked entirely
        a = F.scaled_dot_product_attention(split(self.q[None].expand(n, -1, -1)), split(k), split(v), attn_mask=ok[:, None, None])
        return self.out(a.transpose(1, 2).flatten(2))  # [N, Q, 128]


class EventEncoder(nn.Module):
    """One reading -> 64 shared and 32 private numbers -> damage, progression and nuisance. No name, no pass number, no clock goes in."""

    def __init__(self, modalities, blocks=4, phases=3):
        """modalities: {source: (kind, token width)}."""
        super().__init__()
        self.sources = tuple(modalities)
        self.kinds = {s: k for s, (k, _) in modalities.items()}
        self.pool = nn.ModuleDict({s: Pool(w, QUERIES[k]) for s, (k, w) in modalities.items()})
        self.number = nn.Sequential(nn.Linear(1 + len(UNITS), 32), nn.GELU(), nn.Linear(32, WIDTH))
        self.meta = nn.Linear(16, 32)
        self.merge = nn.Sequential(nn.Linear(WIDTH + 32, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))
        self.shared = nn.Linear(WIDTH, SHARED)
        self.private = nn.ModuleDict({s: nn.Linear(WIDTH, PRIVATE) for s in modalities})
        head = lambda width, out: nn.Sequential(nn.Linear(SHARED + PRIVATE, width), nn.GELU(), nn.Linear(width, out))
        self.damage, self.progression, self.nuisance = head(64, 32), head(64, 32), head(32, 16)
        self.level = nn.ModuleDict({s: nn.Linear(32, 2) for s in modalities})  # location and log scale
        self.change = nn.ModuleDict({s: nn.Linear(32, 6) for s in modalities})
        self.block, self.phase, self.corrupt = nn.Linear(16, blocks), nn.Linear(16, phases), nn.Linear(16, 1)
        self.hidden = nn.Parameter(torch.zeros(WIDTH))  # stands for a masked token
        self.guess = nn.Sequential(nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.next = nn.Sequential(nn.Linear(SHARED + PRIVATE, 64), nn.GELU(), nn.Linear(64, SHARED))
        for m in (*self.level.values(), *self.change.values()):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def project(self, source, x, numbers=None, hidden=None):
        """hidden: tokens that are about to be masked. Frozen tokens are masked afterwards; see CompactEvents."""
        h = self.pool[source].tokens(x)
        return h if numbers is None else torch.cat([h, self.number(numbers)], dim=1)

    def vector(self, source, tokens, valid, meta):
        """[N, 96] from projected tokens."""
        e = self.pool[source](tokens, valid, projected=True).mean(1)
        e = self.merge(torch.cat([e, self.meta(meta)], dim=-1))
        return torch.cat([self.shared(e), self.private[source](e)], dim=-1)

    def heads(self, source, vector):
        d, r, n = self.damage(vector), self.progression(vector), self.nuisance(vector)
        level, change = self.level[source](d), self.change[source](r)
        return dict(damage=d, rate=r, nuisance=n, level=level[:, 0], level_log_sd=level[:, 1].clamp(-3, 3), change=change[:, :3], change_log_sd=change[:, 3:].clamp(-3, 3),
                    block=self.block(n), phase=self.phase(n), corrupt=self.corrupt(n)[:, 0])

    def forward(self, source, x, valid, meta, numbers=None):
        h = self.project(source, x, numbers)
        if numbers is not None:
            valid = torch.cat([valid, numbers.abs().sum(-1) > 0], dim=1)
        return self.heads(source, self.vector(source, h, valid, meta))


class CompactEvents(EventEncoder):
    """The same with signal and image encoders trained from scratch on the same recordings, in place of the pretrained ones (1.3)."""

    def __init__(self, modalities, blocks=4, phases=3):
        """modalities: {source: (kind, token width)}; the widths of signals and images are those of the compact encoders."""
        raw = {s: k for s, (k, _) in modalities.items() if k != "text"}
        super().__init__({s: (k, WIDTH if s in raw else w) for s, (k, w) in modalities.items()}, blocks, phases)
        self.raw = nn.ModuleDict({s: SignalEncoder() if k == "signal" else ImageEncoder() for s, k in raw.items()})
        for s, k in raw.items():  # one size per channel, from the training recordings
            self.register_buffer(f"size_{s}", torch.ones(3))

    def measure(self, source, x):
        """Set the unit of a source from its training recordings: root mean square per channel [N, window, channel, sample]."""
        if self.kinds[source] == "signal":
            x = x.float()
            getattr(self, f"size_{source}").copy_(torch.sqrt((x ** 2).mean((0, 1, 3)) / (x != 0).float().mean((0, 1, 3)).clamp_min(1e-6)).clamp_min(1e-6))

    def project(self, source, x, numbers=None, hidden=None):
        if source in self.raw:  # what is hidden must not reach its neighbours through the attention
            if self.kinds[source] == "signal":
                live = (x != 0).any(-1, keepdim=True).expand_as(x)
                x = self.raw[source](x / getattr(self, f"size_{source}")[:, None], live, hidden)[0]
            else:
                x = self.raw[source]((x / 255 - 0.45) / 0.23, None, hidden)[0]
        return super().project(source, x, numbers)


# self-supervision

def hide_blocks(kind, valid, rng, grid=None):
    """Tokens to hide: a contiguous 30% of a signal, a rectangle of 30% of an image, 20% of a sentence. valid [N, P] -> [N, P]."""
    n, p = valid.shape
    out = torch.zeros_like(valid)
    u = rng.random((n, 3))
    for i in range(n):
        if kind == "image" and grid:
            r, c = grid
            h = max(1, round(r * math.sqrt(0.3) * (0.8 + 0.4 * u[i, 2])))
            w = max(1, min(c, round(0.3 * r * c / h)))
            a, b = int(u[i, 0] * (r - h + 1)), int(u[i, 1] * (c - w + 1))
            m = torch.zeros(r, c, dtype=torch.bool)
            m[a:a + h, b:b + w] = True
            out[i, :r * c] = m.flatten().to(out.device)
        elif kind == "text":
            out[i] = torch.as_tensor(rng.random(p) < 0.2, device=out.device)
        else:
            k = max(1, round(0.3 * p))
            a = int(u[i, 0] * (p - k + 1))
            out[i, a:a + k] = True
    return out & valid


class Teacher:
    """A slow average of the student. It gives targets and receives no gradient."""

    def __init__(self, student, decay=0.996):
        self.net, self.decay = copy.deepcopy(student).eval().requires_grad_(False), decay

    @torch.no_grad()
    def follow(self, student):
        for a, b in zip(self.net.parameters(), student.parameters()):
            a.lerp_(b.to(a.dtype), 1 - self.decay)


def token_code(p, device):
    return sinusoid(torch.arange(p, device=device) / 100.0)


def masked_loss(student, teacher, source, x, valid, meta, numbers, hidden):
    """1 - cosine between the guess for each hidden token and what the teacher sees there."""
    h = student.project(source, x, numbers, hidden)
    if numbers is not None:
        valid = torch.cat([valid, numbers.abs().sum(-1) > 0], dim=1)
        hidden = torch.cat([hidden, torch.zeros_like(valid[:, hidden.shape[1]:])], dim=1)
    if not bool(hidden.any()):
        return h.sum() * 0
    seen = torch.where(hidden[..., None], student.hidden.expand_as(h), h)
    pooled = student.pool[source](seen, valid & ~hidden, projected=True).mean(1)
    guess = student.guess(torch.cat([pooled[:, None].expand_as(h), token_code(h.shape[1], h.device)[None].expand_as(h)], dim=-1))
    with torch.no_grad():
        goal = teacher.net.project(source, x, numbers)
        goal = goal - goal.mean((0, 1), keepdim=True)
    per = 1 - F.cosine_similarity(guess, goal, dim=-1)
    return (per * hidden).sum() / hidden.sum()


def pair_loss(a, b, tau=0.1):
    """Symmetric cross entropy between two views of the same moments [N, D]; other moments are the contrast."""
    if len(a) < 2:
        return a.sum() * 0
    s = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / tau
    t = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(s, t) + F.cross_entropy(s.T, t))
