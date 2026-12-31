"""A pretrained encoder that goes on learning inside the network.

As long as an encoder is frozen its tokens come from the cache. Here it reads the recording itself, and a part of it learns with the joint step:
`final` opens its last block (with the normalization behind it, where there is one), `lora8` and `lora16` put maps of low rank into the attention of all its
blocks. The rest stays the file that the encoder registry names: it is checked by its digest when it is opened, never trained, and not written into checkpoints.

Signals, images and clauses. The network for clauses is large (28 blocks of 15.7 million parameters), so with maps of low rank in all of them it runs in pieces that are computed again
for their gradient.
"""

import copy
import dataclasses
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .. import common, encoders, registry
from ..adaptation import LoRA, add_lora, attention_only, native_blocks

HOW = ("frozen", "final", "lora8", "lora16")
PRETRAINED = {"mantis": encoders.Mantis, "dinov2": encoders.Dino, "qwen3": encoders.Qwen}
PIECE = 16  # chunks of 128 tokens
FILE = Path(__file__).resolve().parents[2] / "configs" / "research" / "b" / "encoder_registry.yaml"


class Native(nn.Module):
    """One encoder. Its state holds what learns and nothing else; loading a state fills in the rest from the encoder that is already there."""

    def __init__(self, net, how):
        super().__init__()
        self.net, self.how = net.requires_grad_(False), how
        if how == "final":
            mine = [native_blocks(net)[-1], *([net.net.layernorm] if isinstance(net, encoders.Dino) else [net.net.norm] if isinstance(net, encoders.Qwen) else [])]
            own = {id(p) for m in mine for p in m.parameters()}
        else:
            add_lora(net, int(how[4:]), attention_only)
            own = {id(p) for m in net.modules() if isinstance(m, LoRA) for p in (m.down, m.up)}
        self.learns = tuple(n for n, p in self.named_parameters() if id(p) in own)
        self.requires_grad_(False)
        self.train(False)

    def forward(self, *x):
        return self.words(*x) if isinstance(self.net, encoders.Qwen) else self.net(*x)

    def words(self, ids, valid):
        """ids [I, 128 k, 1] numbers of tokens, valid [I, 128 k] what may be read -> [I, 128 k, d]"""
        n, p = valid.shape
        ids, seen = ids.long().reshape(-1, self.net.LENGTH), encoders.Qwen.seen(valid.reshape(-1, self.net.LENGTH))
        again = torch.is_grad_enabled() and self.how != "final" and len(ids) > PIECE
        out = [checkpoint(self.net, a, b, use_reentrant=False) if again else self.net(a, b) for a, b in zip(ids.split(PIECE), seen.split(PIECE))]
        return torch.cat(out).reshape(n, p, -1)

    def open(self):
        """Lets the chosen part learn. Returns the name of its rate."""
        for n, p in self.named_parameters():
            p.requires_grad_(n in self.learns)
        return "native" if self.how == "final" else "adapter"

    def train(self, mode=True):
        """The encoder stays in evaluation mode: its frozen part gives the same tokens as the cache"""
        super().train(mode)
        self.net.eval()
        return self

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        out = {} if destination is None else destination
        own = dict(self.named_parameters())
        out.update({prefix + n: own[n] if keep_vars else own[n].detach() for n in self.learns})
        return out

    def _load_from_state_dict(self, state, prefix, *rest):
        mine = {prefix + n for n in self.learns}
        for k, v in self.net.state_dict(prefix=f"{prefix}net.").items():
            if k not in mine:
                state.setdefault(k, v)
        super()._load_from_state_dict(state, prefix, *rest)


def attach(net, how, seed=None):
    """Puts the encoders that made the native features of `net` into it, open as `how` says. Its forecasts stay what they were with the cache."""
    if how not in HOW[1:]:
        raise ValueError(f"unknown tuning of a native encoder {how!r}")
    specs = {s.digest: s for s in registry.encoder_registry(FILE).values() if s.name in PRETRAINED}
    found = {k: specs[d] for k, d in sorted(net.facts.features.items()) if d in specs}
    if not found:
        raise common.contracts.Unsupported("no_pretrained_encoder", "no recording is read by a pretrained encoder")
    if seed is not None:
        torch.manual_seed(common.manifests.stream_seed(seed, stage="v5 joint", what="maps in the native encoders"))
    some = net.backbone.local.view.weight
    for k, spec in found.items():
        net.backbone.local.native[k] = Native(PRETRAINED[spec.name](spec), how).to(some.device, some.dtype)
    net.config = dataclasses.replace(net.config, native=how)
    return net


def inside(net):
    """{kind: Native} of a network"""
    return {k: m for k, m in net.backbone.local.native.items() if isinstance(m, Native)}


def readers(given, how):
    """Readers for a network: where the encoder is inside, the recording itself is handed over"""
    return given if how == "frozen" else {k: encoders.Reader(r.spec, live=True) if r.spec.name in PRETRAINED else r for k, r in given.items()}


def follow(teacher, net):
    """The averaged copy of the local encoder gets encoders of its own, which follow those of the network"""
    if inside(net):
        teacher.native = copy.deepcopy(net.backbone.local.native).requires_grad_(False)


def check(net, batch):
    """Tokens from the cache would silently pass by the encoder that has learned, so they are refused"""
    own = inside(net)
    if own and any(g.kind in own and not g.raw for g in batch.items):
        raise ValueError("this network reads the recordings itself, but it was given tokens from the cache")
