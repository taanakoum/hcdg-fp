"""A GPU that is none: tensors compute on the CPU, but say `cuda:0` and refuse what a real card refuses. TEST DOUBLE.

It finds, on a machine without a GPU, tensors that were left on the CPU, indices, masks and generators of the wrong device, types that autocast does not bring together on CUDA (its lists differ
from those of the CPU), and conversions to numpy without `.cpu()`. It says nothing about numbers (the gradients are made up), speed, memory, or operations that a card computes differently.

    with pretend_gpu.card() as seen:
        net.to("cuda:0")(batch.to("cuda:0"))        # always with its number
    seen["ops"]: how many operations ran on the pretended card
"""

import contextlib
import ctypes
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

CARD, CPU = torch.device("cuda:0"), torch.device("cpu")
SEEN = Counter()


class WrongDevice(RuntimeError):
    pass


class Card(torch.Tensor):
    """`held` has the numbers"""

    @staticmethod
    def __new__(cls, held):
        return torch.Tensor._make_wrapper_subclass(cls, held.shape, strides=held.stride(), storage_offset=held.storage_offset(), dtype=held.dtype, layout=held.layout, device=CARD, requires_grad=held.requires_grad)

    def __init__(self, held):
        self.held = held

    __torch_function__ = torch._C._disabled_torch_function_impl

    def __repr__(self):
        return f"Card({self.held!r})"

    def tolist(self):
        return self.held.tolist()

    def numpy(self, *args, **kwargs):
        raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")

    __array__ = numpy

    def __reduce_ex__(self, protocol):
        return again, (self.held.detach(),)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        return compute(func, args, kwargs or {})


def again(held):
    """A saved tensor remembers its device"""
    return Card(held)


class Pretend(TorchDispatchMode):
    """Sees also what makes a tensor out of nothing"""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return compute(func, args, kwargs or {})


ANYWHERE = ("copy_", "_to_copy", "to", "_has_compatible_shallow_copy_type")  # the only operations that may see two devices
BY_INDEX = ("index", "index_put_", "index_put", "_index_put_impl_", "_unsafe_index_put")  # a card takes indices from the CPU, the CPU takes none from a card


def device_of(func, name, flat, kwargs):
    """Where the result lies, after a look at where the inputs lie"""
    tensors = [v for v in flat if isinstance(v, torch.Tensor)]
    cards, others = [v for v in tensors if isinstance(v, Card)], [v for v in tensors if not isinstance(v, Card)]
    asked = kwargs.get("device")
    if name in ANYWHERE:
        return torch.device(asked) if asked is not None else CARD if isinstance(flat[0], Card) else CPU
    if cards:
        strict = name in ("cat", "stack", "_foreach_add_")
        wrong = [v for v in others if v.dim() or strict]  # a single number of the CPU may be mixed in, but not joined
        if name in BY_INDEX and isinstance(flat[0], Card):
            wrong = [v for v in wrong if v.dtype not in (torch.long, torch.int, torch.bool, torch.uint8)]
        if wrong:
            raise WrongDevice(f"{func}: {len(cards)} tensors on {CARD} and {len(wrong)} on the CPU, the first of shape {tuple(wrong[0].shape)} and type {wrong[0].dtype}")
    out = torch.device(asked) if asked is not None else CARD if cards else CPU
    for g in flat:
        if isinstance(g, torch.Generator) and g.device.type != out.type:
            raise WrongDevice(f"{func}: a generator of {g.device} for a tensor on {out}")
    return out


def compute(func, args, kwargs):
    name = func._schema.name.split("::")[1]
    if name == "_fused_sdp_choice":
        return 0  # attention written out: the fused kernels of a card have no counterpart here
    flat, spec = tree_flatten((args, kwargs))
    out = device_of(func, name, flat, kwargs)
    if out.type == "cuda":
        SEEN["ops"] += 1
    inner_args, inner = tree_unflatten([v.held if isinstance(v, Card) else v for v in flat], spec)
    if inner.get("device") is not None:
        inner["device"] = CPU
    if inner.get("pin_memory"):
        inner["pin_memory"] = False
    found = func(*inner_args, **inner)
    if name == "_to_copy" and found is inner_args[0]:
        found = found.clone()
    written = [a for a, s in zip([*args, *kwargs.values()], func._schema.arguments) if s.alias_info is not None and s.alias_info.is_write]
    if func._schema.is_mutable:
        returns = [r for r in func._schema.returns]
        if not returns:
            return None
        if all(r.alias_info is not None and r.alias_info.is_write for r in returns):
            return written[0] if len(returns) == 1 else tuple(written[:len(returns)])
    return tree_map(lambda v: Card(v) if isinstance(v, torch.Tensor) and not isinstance(v, Card) else v, found) if out.type == "cuda" else found


def guarded():
    """A build of torch without CUDA has no guard for its tensors, and indexing asks for one. The guard of the device `meta`, which does nothing, is entered for CUDA too, in the memory of this
    process and for as long as it lives. False if that is not possible here, or if there is a real card."""
    if torch.backends.cuda.is_built():
        return False
    name, table = ("c10.dll", "?device_guard_impl_registry@impl@c10@@3V?$array@U?$atomic@PEBUDeviceGuardImplInterface@impl@c10@@@std@@$0BF@@std@@A") if os.name == "nt" else ("libc10.so", "_ZN3c104impl26device_guard_impl_registryE")
    try:
        entries = (ctypes.c_void_p * 15).in_dll(ctypes.CDLL(str(Path(torch.__file__).parent / "lib" / name)), table)
    except (OSError, ValueError):
        return False
    cuda, meta = 1, 14  # numbers of the devices in c10/core/DeviceType.h
    if not entries[cuda]:
        entries[cuda] = entries[meta]
    return bool(entries[cuda])


def reached(*outputs):
    """Every tensor that a gradient of these outputs would arrive at"""
    todo, seen, out = [v.grad_fn for v in outputs], set(), {}
    while todo:
        n = todo.pop()
        if n is None or n in seen:
            continue
        seen.add(n)
        if hasattr(n, "variable"):
            out[id(n.variable)] = n.variable
        todo += [m for m, _ in n.next_functions]
    return list(out.values())


def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
    """The engine refuses cards that are none. What a gradient would reach gets a small one that is NOT the derivative: enough for clipping, the optimizer and averages to have something to do."""
    if not self.requires_grad:
        raise RuntimeError("element 0 of tensors does not require grad")
    with torch.no_grad():
        for v in reached(self) if inputs is None else inputs:
            v.grad = torch.full_like(v, 1e-3) if v.grad is None else v.grad + 1e-3


def gradient(outputs, inputs, *args, allow_unused=None, **kwargs):
    one = isinstance(inputs, torch.Tensor)
    with torch.no_grad():
        return tuple(torch.full_like(v, 1e-3) for v in ([inputs] if one else inputs))


def fresh(self, data, *, dtype=None, device=None, requires_grad=False):
    """`x.new_tensor` lies where x lies. Its own code looks for the device in a place that a pretended tensor cannot fill."""
    return torch.tensor(data, dtype=dtype or self.dtype, device=device or self.device, requires_grad=requires_grad)


LOAD = torch.load


def load(f, map_location=None, **more):
    """What was saved on a card comes back to it, unless `map_location` names one place for everything"""
    with torch.serialization.safe_globals([again]):
        found = LOAD(f, map_location="cpu", **more)
    if map_location is None:
        return found
    there = torch.device(map_location).type == "cuda"
    return tree_map(lambda v: v if not isinstance(v, torch.Tensor) or isinstance(v, Card) == there else Card(v) if there else v.held, found)


@contextlib.contextmanager
def card(bf16=True):
    """`cuda` is there, for as long as this lasts"""
    if not guarded():
        raise RuntimeError("no pretended card on this machine")
    SEEN.clear()
    more = dict(_lazy_init=lambda: None, is_available=lambda: True, device_count=lambda: 1, current_device=lambda: 0, get_device_name=lambda *a: "pretended", synchronize=lambda *a: None, reset_peak_memory_stats=lambda *a: None,
                max_memory_allocated=lambda *a: 0, is_bf16_supported=lambda *a, **k: bf16, set_per_process_memory_fraction=lambda *a: None, manual_seed_all=lambda s: None, manual_seed=lambda s: None,
                get_device_properties=lambda *a: SimpleNamespace(total_memory=40 * 2 ** 30))
    was = torch.__future__.get_overwrite_module_params_on_conversion()
    lifted = torch._C._only_lift_cpu_tensors()
    torch._C._set_only_lift_cpu_tensors(True)  # `torch.tensor(..., device=...)` is made on the CPU and then moved where we can see it
    torch.__future__.set_overwrite_module_params_on_conversion(True)  # `net.to` makes new parameters: the old objects cannot become another type
    try:
        with mock.patch.multiple(torch.cuda, **more), mock.patch.object(torch.Tensor, "backward", backward), mock.patch.object(torch.autograd, "grad", gradient), mock.patch.object(torch.Tensor, "new_tensor", fresh), \
                mock.patch.object(torch, "load", load), Pretend():
            yield SEEN
    finally:
        torch._C._set_only_lift_cpu_tensors(lifted)
        torch.__future__.set_overwrite_module_params_on_conversion(was)
