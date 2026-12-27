"""How much of a pretrained history encoder a later fit may change.

    full      every weight, at the small rate of a pretrained part           frozen    nothing
    final     the last block and the normalization after it                  lora8, lora16    maps of low rank in the attention of all blocks
    lora      the same with a rank that gives as many new numbers as somebody else has, for a comparison at equal size

Maps of low rank exist only while a fit runs: `merge` adds them to the weights, so a checkpoint always has the tensors of the plain network.
"""

import torch
from torch import nn

from ..adaptation import LoRA, attention_only
from .model import Refused
from .native import Native

HOW = ("full", "frozen", "final", "lora8", "lora16", "lora")


def blocks(net):
    found = getattr(net.backbone, "blocks", None)
    if found is None or not len(found):
        raise Refused(f"the history {net.config.history!r} has no blocks of attention to tune")
    return found


def maps(net):
    """[(block, name, linear map)] of the attention over the history"""
    return [(parent, key, child) for parent in blocks(net).modules() if not isinstance(parent, LoRA) for key, child in parent.named_children() if type(child) in (nn.Linear, LoRA) and attention_only(key)]


def matched(net, numbers):
    """The rank whose maps come closest to `numbers` new parameters, at most the full rank of the smallest map"""
    found = [m for _, _, m in maps(net)]
    return min(max(1, round(numbers / sum(m.in_features + m.out_features for m in found))), min(min(m.in_features, m.out_features) for m in found))


def rank_of(net, how, numbers=None):
    if how == "lora":
        if not numbers:
            raise ValueError("lora without a rank needs the number of parameters that it has to match")
        return matched(net, numbers)
    return int(how[4:]) if how.startswith("lora") else None


def prepare(net, how, numbers=None, seed=0):
    """Puts the maps into the network. Returns their rank, None if there are none. The network computes what it computed before."""
    if how not in HOW:
        raise ValueError(f"unknown tuning {how!r}")
    rank = rank_of(net, how, numbers)
    if rank is not None:
        torch.manual_seed(seed)
        for parent, key, child in maps(net):
            setattr(parent, key, LoRA(child, rank).to(child.weight.device))
    return rank


def parts(net, how, rate="adapter"):
    """[(module, name of the rate)] of the history that learn under this tuning; everything else has been frozen before"""
    b = net.backbone
    if how == "frozen":
        return []
    if how == "final":
        blocks(net)[-1].requires_grad_(True), b.norm.requires_grad_(True)
        return [(blocks(net)[-1], rate), (b.norm, rate)]
    if how == "full":
        b.requires_grad_(True)
        first = [(m, m.open()) if isinstance(m, Native) else (m, "native" if rate == "adapter" else rate) for m in b.local.native.values()]
        return [*first, (b, rate)]  # a tensor enters once: the native blocks at their own rate first
    found = [m for _, _, m in maps(net) if isinstance(m, LoRA)]
    if not found:
        raise RuntimeError("prepare the network before its parts are asked for")
    for m in found:
        m.down.requires_grad_(True), m.up.requires_grad_(True)
    return [(m, rate) for m in found]


def merge(net):
    """Adds the maps to the weights and takes them out. Returns how many there were."""
    found = [v for v in maps(net) if isinstance(v[2], LoRA)]
    with torch.no_grad():
        for parent, key, m in found:
            m.base.weight += (m.up @ m.down) * m.scale
            setattr(parent, key, m.base)
    return len(found)
